"""Ahead-of-time compilation and an on-disk cache of compiled AlphaFold programs.

A cached program is deserialized only if it passes checksum and permission checks.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import os
import sys
import threading
import time
from typing import Callable, Optional, Tuple

FORMAT = "af2ig-program/1"
SUFFIX, META_SUFFIX = ".xser", ".json"
DIGEST_HEAD = b"sha256:"  # First line of a stored program: sha256 of the bytes after it.
TRACE_LOCK = threading.Lock()  # Trace one program at a time, since tracing updates global call counters.
# Arguments that never affect a compiled program.
IO_ARGS = (
    "pdbdir", "outpdbdir", "scorefilename", "checkpoint_name", "af2_dir", "timers", "program_cache", "precompile",
    "sort_by_length", "prefetch", "overlap_output", "host_outputs", "device_params", "debug", "fast", "seed", "runlist",
)
ENV_SKIP_PREFIXES = (
    "MODEL_OPT_VERBOSE", "XLA_PYTHON_CLIENT_", "JAX_COMPILATION_CACHE_DIR", "JAX_PERSISTENT_CACHE_", "JAX_PLATFORMS",
    "JAX_DEBUG_LOG", "JAX_LOG_COMPILES", "JAX_TRACEBACK",
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_digest(root: str, suffixes=(".py",)) -> Tuple[str, int]:
    """Return (sha256, n_files) over the files under `root` ending in `suffixes`."""
    items = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        for f in sorted(files):
            if f.endswith(tuple(suffixes)):
                p = os.path.join(base, f)
                with open(p, "rb") as fh:
                    items.append(f"{os.path.relpath(p, root)}={_sha(fh.read())}")
    return _sha("\n".join(items).encode()), len(items)


def signature(args) -> str:
    """Return a hash of the pytree structure and each leaf's shape, dtype and weak type."""
    import jax

    leaves, treedef = jax.tree_util.tree_flatten(args)
    parts = [str(treedef)]
    for x in leaves:
        shape, dtype = getattr(x, "shape", None), getattr(x, "dtype", None)
        if shape is not None and dtype is not None:
            parts.append(f"{tuple(int(d) for d in shape)}:{dtype}:{int(bool(getattr(x, 'weak_type', False)))}")
        elif isinstance(x, (bool, int, float, complex)):
            parts.append(f"():{type(x).__name__}:1")
        else:
            parts.append(f"{type(x).__module__}.{type(x).__name__}:{x!r}"[:200])
    return _sha("|".join(parts).encode())


def static_key(args_ns: dict, code_root: str) -> Tuple[str, dict]:
    """Return (key, components) for the input-independent part of the cache key."""
    import importlib.metadata as md
    import jax
    import numpy

    facts = {}
    facts["code"], facts["n_code_files"] = tree_digest(code_root)
    here = os.path.dirname(os.path.abspath(__file__))
    facts["af2ig_opt"], facts["n_pkg_files"] = tree_digest(here)
    try:
        import opt_core

        facts["opt_core"], facts["n_core_files"] = tree_digest(os.path.dirname(os.path.abspath(opt_core.__file__)))
        facts["opt_core_version"] = getattr(opt_core, "__version__", "?")
    except ImportError:
        facts["opt_core"] = "absent"

    def ver(d):
        try:
            return md.version(d)
        except md.PackageNotFoundError:
            return "absent"

    facts["stack"] = {
        d: ver(d)
        for d in (
            "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "dm-haiku", "numpy",
            "nvidia-cudnn-cu12", "nvidia-cublas-cu12",
        )
    }
    facts["python"] = sys.version.split()[0]
    try:
        dev = jax.devices()[0]
        facts["device"] = f"{dev.platform}:{getattr(dev, 'device_kind', '?')}"
        cc = getattr(dev, "compute_capability", None)
        if cc:
            facts["device"] += f":cc{cc}"
    except Exception as e:  # noqa: BLE001
        facts["device"] = f"unknown:{type(e).__name__}"
    facts["args"] = {
        k: (v if isinstance(v, (int, float, str, bool)) or v is None else repr(v))
        for k, v in sorted(dict(args_ns).items())
        if k not in IO_ARGS
    }
    facts["env"] = {
        k: _env_word(k, v)
        for k, v in sorted(os.environ.items())
        if (
            k.startswith(("XLA_", "JAX_", "MODEL_OPT_", "AF2IG_OPT_"))
            or k in ("AF2_SUBBATCH_SIZE", "NVIDIA_TF32_OVERRIDE")
        )
        and not k.startswith(ENV_SKIP_PREFIXES)
        and not k.endswith(ENV_SKIP_SUFFIXES)
    }
    # Processes with different modes or kernel settings get different keys.
    facts["providers"] = provider_facts(facts.get("device", ""))
    key = _sha(json.dumps({k: facts[k] for k in KEY_FACTS}, sort_keys=True).encode())
    return key, facts


KEY_FACTS = ("code", "af2ig_opt", "opt_core", "stack", "python", "device", "args", "env", "providers")
ENV_SKIP_SUFFIXES = ("_JIT_ROOT", "_CACHE_DIR", "_ROOT", "_DIR")


def _env_word(k: str, v: str) -> str:
    if k == "MODEL_OPT_LEVERS_OFF":
        return ",".join(sorted({w for w in re.split(r"[,\s]+", v or "") if w}))
    return v


def provider_facts(device_word: str = "") -> dict:
    """Return the mode and kernel settings that decide what gets traced."""
    try:
        from af2ig_opt import modes, triattn
        from opt_core.kernels.triattn_xla import old_driver

        return {
            "tier": modes.tier_word(),
            "core_dtype": triattn.core_dtype(),
            "binding": "opt_core.kernels.pallas.serve",
            "old_driver": os.environ.get(modes.ENV_TIER) != "exact" and bool(old_driver()),
        }
    except Exception as e:  # noqa: BLE001
        return {"tier": "unknown", "reason": type(e).__name__}


class Refused(Exception):
    """Raised for a cached program that must not be deserialized."""


def refusal(path: str, st) -> Optional[str]:
    """Return why the cached file `path` must not be unpickled, or None."""
    uid, d = os.geteuid(), os.path.dirname(os.path.abspath(path))
    for what, p, s in (("directory", d, os.stat(d)), ("file", path, st)):
        if s.st_mode & 0o022:
            return (
                f"{what} {p} is writable by group or other (mode {s.st_mode & 0o7777:04o}). Run chmod go-w on it, or "
                "set AF2IG_OPT_JIT_ROOT to a folder that only you can write"
            )
        if uid != 0 and s.st_uid not in (uid, 0):
            return (
                f"{what} {p} belongs to uid {s.st_uid}, not to you (uid {uid}) or root. Set "
                "AF2IG_OPT_JIT_ROOT to a folder of your own"
            )
    return None


def load_failed_word(e: BaseException) -> str:
    txt = str(e)
    if "No registered implementation" in txt or "custom call" in txt.lower() and "not found" in txt.lower():
        return "load_failed:custom_call_unregistered"
    return f"load_failed:{type(e).__name__}"


def _skel(x):
    if isinstance(x, dict):
        return {
            "__d__": {str(k): _skel(v) for k, v in x.items()},
            "__k__": [[str(k), type(k).__name__] for k in x.keys()],
        }
    if isinstance(x, tuple):
        return {"__t__": [_skel(v) for v in x]}
    if isinstance(x, list):
        return {"__l__": [_skel(v) for v in x]}
    if x is None:
        return {"__n__": 1}
    return 0


def _unskel(s):
    if isinstance(s, dict):
        if "__d__" in s:
            keys = {k: (int(k) if t == "int" else k) for k, t in s["__k__"]}
            return {keys[k]: _unskel(v) for k, v in s["__d__"].items()}
        if "__t__" in s:
            return tuple(_unskel(v) for v in s["__t__"])
        if "__l__" in s:
            return [_unskel(v) for v in s["__l__"]]
        if "__n__" in s:
            return None
    return 0


# Set after the first program is compiled or loaded. Later failures raise instead of exiting, since
# outputs may already be written.
_PREPARED = threading.Event()


def _or_without_kernels(prepare: Callable) -> Callable:
    """Exit to retry without kernels if compiling fails before any program is ready."""

    @functools.wraps(prepare)
    def call(*args, **kwargs):
        try:
            result = prepare(*args, **kwargs)
        except Exception as e:
            from opt_core.oom import is_oom
            from . import TAG, modes

            if (
                _PREPARED.is_set()
                or (is_oom(e) and "Shared memory" not in str(e))
                or not os.environ.get(modes.ENV_TIER)
                or {modes.FLAG_FLASH, modes.FLAG_FUSED, modes.FLAG_FTRIMUL}.isdisjoint(sys.argv)
            ):
                raise
            print(
                f"[{TAG}] WARNING: the model could not be compiled ({type(e).__name__}: {str(e)[:500]}). "
                "Trying again without the attention and triangle kernels, which is slower and may need more memory.",
                file=sys.stderr,
                flush=True,
            )
            # Works from a background thread, and the design must not be recorded as failed.
            os._exit(modes.EXIT_NO_KERNELS)
        _PREPARED.set()
        return result

    return call


@_or_without_kernels
def aot_compile(
    apply_fn: Callable, args: tuple, snapshot: Optional[Callable[[], dict]] = None
) -> Tuple[Callable, dict]:
    """Trace, lower and compile `apply_fn` for `args` ahead of time."""
    rec = {"source": "traced"}
    t0 = time.time()
    with TRACE_LOCK:
        t1 = time.time()
        rec["census_before"] = snapshot() if snapshot else {}
        tr = getattr(apply_fn, "trace", None)
        if tr is not None:
            traced = tr(*args)
            t2 = time.time()
            lowered = traced.lower()
        else:
            traced = None
            lowered = apply_fn.lower(*args)
            t2 = time.time()
        t3 = time.time()
        rec["census_after"] = snapshot() if snapshot else {}
    rec["t_trace_wait"], rec["t_trace"], rec["t_lower"] = (
        round(t1 - t0, 3),
        round(t2 - t1, 3),
        round(t3 - t2, 3) if traced is not None else None,
    )
    t4 = time.time()
    compiled = lowered.compile()
    rec["t_compile"] = round(time.time() - t4, 3)
    return compiled, rec


def failed_kernels() -> list:
    """Return opt_core's fallback log lines for kernels that failed in this process."""
    from opt_core import cell_census

    failure = (
        "_failed|missing_on_disk|cannot_load|cannot_be_used|digest:|payload:|loadcheck|members:_none|:carry |:error:"
    )
    return [line for line in cell_census.exit_lines() if re.match(f"NAMED_FALLBACK:.*({failure})", line)]


@functools.lru_cache(maxsize=None)
def _warn_of_stored_failures(*lines: str) -> None:
    print(
        "[af2ig-opt] WARNING: these GPU kernels had failed when the cached model was compiled, so it may use slower "
        "ones. If you have since fixed the cause, set AF2IG_OPT_JIT_ROOT to a new private folder.",
        *lines,
        sep="\n",
        file=sys.stderr,
        flush=True,
    )


class Store:
    """On-disk cache of serialized programs."""

    def __init__(
        self,
        directory: str,
        args_ns: dict,
        code_root: str,
        census_snapshot: Optional[Callable[[], dict]] = None,
        census_replay: Optional[Callable[[dict, int, str], None]] = None,
        process_local: Optional[str] = None,
    ):
        self.dir = os.path.abspath(directory)
        # Use 0o755 because loading rejects group- or world-writable directories.
        os.makedirs(self.dir, mode=0o755, exist_ok=True)
        t = time.time()
        self.key, self.facts = static_key(args_ns, code_root)
        self.t_key = round(time.time() - t, 3)
        self.snapshot, self.replay = census_snapshot, census_replay
        self.lock = threading.Lock()
        self.counts = {"loaded": 0, "traced": 0, "stored": 0, "load_failed": 0, "store_failed": 0, "store_skipped": 0}
        self.events = []
        self.process_local = process_local  # If set, programs are valid only in this process and bypass the cache.
        self.bytes_loaded = self.bytes_stored = 0

    def probe(self) -> dict:
        return {
            "dir": self.dir,
            "static_key": self.key,
            "t_key": self.t_key,
            "n_code_files": self.facts.get("n_code_files"),
            "jax": self.facts["stack"].get("jax"),
            "device": self.facts.get("device"),
            "entries": len([f for f in os.listdir(self.dir) if f.endswith(SUFFIX)]),
        }

    def census(self) -> dict:
        with self.lock:
            return dict(
                self.counts,
                events=list(self.events),
                dir=self.dir,
                static_key=self.key[:16],
                bytes_loaded=self.bytes_loaded,
                bytes_stored=self.bytes_stored,
                entries=len([f for f in os.listdir(self.dir) if f.endswith(SUFFIX)]),
            )

    def _paths(self, sig: str):
        k = _sha((self.key + ":" + sig).encode())
        return k, os.path.join(self.dir, k + SUFFIX), os.path.join(self.dir, k + META_SUFFIX)

    @_or_without_kernels
    def program(self, apply_fn: Callable, args: tuple, sig: str, L: int) -> Tuple[Callable, dict]:
        """Return (callable, record), loading from the store or compiling and storing."""
        import jax

        k, path, meta_path = self._paths(sig)
        rec = {"key": k[:16], "L_compiled": int(L)}
        if self.process_local:
            rec["event"] = f"process_local:{self.process_local}"
        if not self.process_local and os.path.isfile(path) and os.path.isfile(meta_path):
            t = time.time()
            try:
                from jax.experimental.serialize_executable import deserialize_and_load

                with open(meta_path, encoding="utf-8") as fh:
                    meta = json.load(fh)
                if meta.get("format") != FORMAT:
                    raise ValueError(f"format {meta.get('format')!r} is not {FORMAT}")
                with open(path, "rb") as fh:  # Check ownership, mode and checksum before deserializing.
                    why = refusal(path, os.fstat(fh.fileno()))
                    head, payload = (b"", b"") if why else (fh.readline(80), fh.read())
                if why is None and head != DIGEST_HEAD + _sha(payload).encode() + b"\n":
                    why = "its sha256 checksum is missing or does not match. The file will be replaced"
                if why is not None:
                    raise Refused(why)
                in_tree = jax.tree_util.tree_structure((tuple(args), {}))
                out_tree = jax.tree_util.tree_structure(_unskel(meta["out_skeleton"]))
                compiled = deserialize_and_load(payload, in_tree, out_tree)
                rec.update(
                    source="loaded",
                    t_load=round(time.time() - t, 3),
                    bytes=len(payload),
                    file=os.path.basename(path),
                    traced_by=meta.get("traced_by"),
                    census_replayed=meta.get("census") or {},
                )
                if meta.get("failed_kernels"):
                    _warn_of_stored_failures(*meta["failed_kernels"])
                if self.replay is not None and meta.get("census"):
                    self.replay(meta["census"], int(L), k[:16])
                with self.lock:
                    self.counts["loaded"] += 1
                    self.bytes_loaded += len(payload)
                return compiled, rec
            except Refused as e:
                with self.lock:
                    self.events.append("load_refused")
                rec["event"] = f"load_refused: {e}"
                print(
                    f"[af2ig-opt] program_cache: REFUSED cache file {path}: {e}. Recompiling the model.",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001  # If loading fails, fall back to compiling.
                word = load_failed_word(e)
                with self.lock:
                    self.counts["load_failed"] += 1
                    self.events.append(word)
                rec["event"] = f"{word}: {str(e)[:160]}"
                print(
                    f"program_cache: could not load {os.path.basename(path)} ({rec['event']}). Recompiling the model.",
                    flush=True,
                )
        compiled, arec = aot_compile(apply_fn, args, self.snapshot)
        before, after = arec.pop("census_before", {}), arec.pop("census_after", {})
        rec.update(arec)
        rec["census"] = census_delta(before, after)
        with self.lock:
            self.counts["traced"] += 1
        t = time.time()
        if self.process_local:
            with self.lock:
                self.counts["store_skipped"] += 1
                if f"store_skipped:{self.process_local}" not in self.events:
                    self.events.append(f"store_skipped:{self.process_local}")
            return compiled, rec
        try:
            from jax.experimental.serialize_executable import serialize

            payload, in_tree, out_tree = serialize(compiled)
            skel = _skel(jax.tree_util.tree_unflatten(out_tree, [0] * out_tree.num_leaves))
            meta = {
                "format": FORMAT,
                "L_compiled": int(L),
                "signature": sig,
                "static_key": self.key,
                "stack": self.facts["stack"],
                "device": self.facts.get("device"),
                "args": self.facts["args"],
                "env": self.facts["env"],
                "bytes": len(payload),
                "out_skeleton": skel,
                "census": rec["census"],
                "failed_kernels": failed_kernels(),
                "traced_by": {
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "t_trace": arec.get("t_trace"),
                    "t_lower": arec.get("t_lower"),
                    "t_compile": arec.get("t_compile"),
                },
            }
            tmp = path + f".tmp{os.getpid()}"
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644), "wb") as fh:
                fh.write(DIGEST_HEAD + _sha(payload).encode() + b"\n")
                fh.write(payload)
            os.replace(tmp, path)
            tmpm = meta_path + f".tmp{os.getpid()}"
            with open(tmpm, "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            os.replace(tmpm, meta_path)
            rec.update(t_store=round(time.time() - t, 3), bytes=len(payload), file=os.path.basename(path))
            with self.lock:
                self.counts["stored"] += 1
                self.bytes_stored += len(payload)
        except Exception as e:  # noqa: BLE001  # If storing fails, keep using the in-memory program.
            word = f"store_failed:{type(e).__name__}"
            with self.lock:
                self.counts["store_failed"] += 1
                self.events.append(word)
            rec["event"] = f"{word}: {str(e)[:160]}"
            print(f"program_cache: {rec['event']}", flush=True)
        return compiled, rec


def census_delta(before: dict, after: dict) -> dict:
    """Return the kernel counter changes that one trace added."""
    out = {}
    for kind, a in (after or {}).items():
        b = (before or {}).get(kind) or {}
        d = {
            "served": int(a.get("served") or 0) - int(b.get("served") or 0),
            "fallback": int(a.get("fallback") or 0) - int(b.get("fallback") or 0),
            "errors": int(a.get("errors") or 0) - int(b.get("errors") or 0),
        }
        fa, fb = a.get("fallback_by") or {}, b.get("fallback_by") or {}
        d["fallback_by"] = {
            r: int(fa.get(r) or 0) - int(fb.get(r) or 0) for r in fa if int(fa.get(r) or 0) - int(fb.get(r) or 0)
        }
        ea, eb = a.get("errors_by") or {}, b.get("errors_by") or {}
        d["errors_by"] = {
            r: int(ea.get(r) or 0) - int(eb.get(r) or 0) for r in ea if int(ea.get(r) or 0) - int(eb.get(r) or 0)
        }
        out[kind] = d
    return out


def line(store: Optional["Store"], tag: str = "af2ig-opt") -> str:
    if store is None:
        return f"[{tag}] LEVER name=L13 state=off reason=not_requested flag=-program_cache"
    c = store.census()
    ev = ",".join(c["events"]) or "none"
    return (
        f"[{tag}] LEVER name=L13 state=on impl=serialize_executable origin=kit flag=-program_cache dir={c['dir']} "
        f"key={c['static_key']} loaded={c['loaded']} traced={c['traced']} stored={c['stored']} "
        f"load_failed={c['load_failed']} store_failed={c['store_failed']} store_skipped={c.get('store_skipped', 0)} "
        f"process_local={getattr(store, 'process_local', None) or 'none'} events={ev} "
        f"bytes_loaded={c['bytes_loaded']} bytes_stored={c['bytes_stored']} entries={c['entries']}"
    )
