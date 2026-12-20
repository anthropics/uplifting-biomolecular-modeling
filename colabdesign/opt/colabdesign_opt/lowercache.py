"""Persist compiled ColabDesign design-step executables across model builds and processes.

The key includes versions, code hashes, environment, a trace of the program with the network stubbed
out, and the argument signature. Pickled files start with a sha256 line and are loaded only if they
and their directory pass owner and permission checks.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import hashlib
import itertools
import json
import os
import pickle
import random
import re
import resource
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, MutableMapping, Optional

import opt_core
from opt_core import gates as _gates
from opt_core import report as _report

from . import compilecache_jax as _cc
from .names import TAG
from .outline import NoKey, Unrepeatable, described, watch

LEVER = "lowercache"
NUMERICS = "exact"
IMPL = "serialize_executable@kit"
SUBDIR = "lowered"
ENV_MODE = "COLABDESIGN_OPT_LOWERCACHE"
ENV_PREFIXES = ("JAX_", "XLA_", "MODEL_OPT_", "COLABDESIGN_OPT_", "AF_PALLAS_", "NVIDIA_TF32_OVERRIDE", "CUDA_VISIBLE_DEVICES")
# Path-valued variables, excluded from the key because paths don't change the program.
ENV_PATH_NAMES = (
    "MODEL_OPT_JIT_ROOT",
    "MODEL_OPT_JIT_IMAGE",
    "MODEL_OPT_HOME",
    "MODEL_OPT_TREE",
    "MODEL_OPT_VERBOSE",
    "COLABDESIGN_OPT_HOME",
    "JAX_COMPILATION_CACHE_DIR",
)
ENV_PATH_SUFFIXES = ("_DIR", "_ROOT", "_HOME", "_PATH", "_FILE")


def env_in_key(name: str) -> bool:
    """Return whether an environment variable is part of the cache key."""
    if not name.startswith(ENV_PREFIXES) or name == ENV_MODE:
        return False
    if name in ENV_PATH_NAMES or name.endswith(ENV_PATH_SUFFIXES):
        return False
    return True


PROGRAMS = ("fn", "grad_fn")
SPARE_BYTES = 8 * 10**9  # With less free host memory than this, _MEMO holds at most MOST_HELD executables.
MOST_HELD = 32
LAST_BYTES = 4 * 10**9  # With less free host memory than this, _MEMO holds even fewer executables than MOST_HELD.
# Batch schedulers that may limit a job's memory without a cgroup.
JOB_VARIABLES = ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID")
JAX_SETTINGS = (
    "jax_default_matmul_precision",
    "jax_enable_x64",
    "jax_disable_jit",
    "jax_debug_nans",
    "jax_numpy_rank_promotion",
    "jax_default_dtype_bits",
    "jax_threefry_partitionable",
    "jax_default_prng_impl",
    "jax_default_device",
    "jax_softmax_custom_jvp",
    "jax_disable_most_optimizations",
    "jax_exec_time_optimization_effort",
    "jax_memory_fitting_effort",
    "jax_optimization_level",
    "jax_memory_fitting_level",
)
# Custom-call targets must be registered before loading an executable that uses them.
FFI_REGISTRARS = {"txla": "opt_core.kernels.triattn_xla._launch:load"}
FILES = {"exe": "executable.bin", "trees": "trees.pkl", "meta": "meta.json"}
DIGEST_HEAD = b"sha256:"  # First line of each pickle file: sha256 of the rest.

_LOCK = threading.Lock()
_ZERO = {
    "calls": 0, "memo_hits": 0, "loads": 0, "stores": 0, "traced": 0, "fallbacks": 0, "store_errors": 0, "load_s": 0.0,
    "retrace_s": 0.0, "traced_s": 0.0, "store_s": 0.0, "relower_same": 0, "relower_diff": 0, "bytes_stored": 0,
}
_STATE: dict = {
    "installed": False,
    "info": None,
    "orig": None,
    "surface": None,
    "counts": dict(_ZERO),
    "static": None,
    "relower": False,
    "reasons": [],
}
_MEMO: Dict[str, Any] = {}
_TRACED_TAGS: set = set()


class LowerCacheError(RuntimeError):
    """Raised when the executable cache cannot be enabled in this process."""

    cannot_run = True


REFUSALS = (LowerCacheError, *_cc.REFUSALS)


def resolve_dir(environ: Optional[MutableMapping[str, str]] = None) -> str:
    where = _cc.resolve_dir(os.environ if environ is None else environ)
    return os.path.join(os.path.dirname(where["dir"].rstrip(os.sep)), SUBDIR)


def _writable_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.TemporaryFile(dir=path) as fh:
            fh.write(b"x")
    except OSError as e:
        raise _gates.cannot_run(LowerCacheError(f"{LEVER}: directory {path!r} is not writable ({e})")) from e


def _entries(path: str) -> int:
    try:
        return sum(1 for n in os.listdir(path) if os.path.isfile(os.path.join(path, n, FILES["meta"])))
    except OSError:
        return 0


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _code_id() -> Dict[str, str]:
    """Return a content hash of each package's .py files."""
    out = {}
    for name in ("colabdesign", "colabdesign_opt", "opt_core"):
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = __import__(name)
            except Exception:  # noqa: BLE001
                out[name] = "absent"
                continue
        root = os.path.dirname(getattr(mod, "__file__", "") or "")
        h = hashlib.sha256()
        n = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in ("tests", "__pycache__"))
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    try:
                        with open(p, "rb") as fh:
                            h.update(os.path.relpath(p, root).encode())
                            h.update(hashlib.sha256(fh.read()).digest())
                            n += 1
                    except OSError:
                        h.update(b"unreadable:" + p.encode())
        out[name] = f"{h.hexdigest()[:16]}:{n}"
    return out


def _static_context() -> Dict[str, Any]:
    """Return the process-wide part of the cache key, computed once."""
    if _STATE["static"] is not None:
        return _STATE["static"]
    import jax  # noqa: PLC0415

    try:
        import jaxlib  # noqa: PLC0415

        jaxlib_v = getattr(jaxlib, "__version__", "?")
    except Exception:  # noqa: BLE001
        jaxlib_v = "?"
    try:
        dev = jax.devices()[0]
        device = f"{dev.platform}:{getattr(dev, 'device_kind', '?')}"
    except Exception:  # noqa: BLE001
        device = "?"
    env = {k: v for k, v in sorted(os.environ.items()) if env_in_key(k) and k != _cc.ENV_DIR}
    try:
        from . import levers as _levers  # noqa: PLC0415

        lever_state = {
            "mode": (_levers._STATE.get("mode") if hasattr(_levers, "_STATE") else None),
            "installed": list(_levers.installed()),
        }
    except Exception:  # noqa: BLE001
        lever_state = {"mode": None, "installed": "?"}
    from . import __version__ as kit_version  # noqa: PLC0415

    driver = ctypes.c_int()  # Some kernels need a CUDA 13 driver, so the key includes the major driver version.
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(driver))
    ctx = {
        "cuda_driver": driver.value // 1000,
        "jax": jax.__version__,
        "jaxlib": jaxlib_v,
        "stack_key": (_STATE["info"] or {}).get("key"),
        "device": device,
        "env": env,
        "opt_core": opt_core.__version__,
        "colabdesign_opt": kit_version,
        "code_id": _code_id(),
        "levers": lever_state,
    }
    _STATE["static"] = ctx
    return ctx


def _signature(args) -> str:
    """Return the abstract signature that jit specializes on."""
    import jax  # noqa: PLC0415

    leaves, tree = jax.tree_util.tree_flatten(args)
    parts = [str(list(map(jax.config.values.get, JAX_SETTINGS))), str(tree)]
    for x in leaves:
        try:
            a = jax.core.get_aval(x)
            parts.append(f"{a.dtype.name}{list(a.shape)}{'~' if getattr(a, 'weak_type', False) else ''}")
        except Exception:  # noqa: BLE001
            parts.append(f"{type(x).__name__}:{x!r}")
    return "|".join(parts)


def key_of(model_ctx: Dict[str, Any], signature: str) -> Dict[str, Any]:
    material = {"static": _static_context(), "model": model_ctx, "signature_sha": _sha(signature)}
    text = json.dumps(material, sort_keys=True, default=str)
    return {"key": _sha(text), "material": material}


def _output_shapes(key: str, network: Callable, *args):
    """Return the network's output dtypes and shapes, cached on disk to avoid a trace."""
    import jax

    path = os.path.join(_entry_dir(key), FILES["trees"])
    with contextlib.suppress(OSError, Refused):
        return pickle.loads(_checked(path))
    shapes = jax.tree_util.tree_map(lambda x: " ".join(map(str, (x.dtype, *x.shape))), jax.eval_shape(network, *args))
    with contextlib.suppress(OSError):
        os.makedirs(_entry_dir(key), mode=0o755, exist_ok=True)
        _write(tmp := f"{path}.{os.urandom(8).hex()}", pickle.dumps(shapes))
        os.replace(tmp, path)
    return shapes


def _stand_in(runner, config: Callable, multimer, weights, *inputs):
    """Stand in for the network when tracing a program to compute its cache key.

    The outputs differ from each other and depend on the inputs and config.
    """
    import jax
    import numpy as np

    key = key_of(
        {"config": config(), "multimer": multimer, "recycle_mode": runner.mode}, _signature((weights, inputs))
    )["key"]
    outputs, tree = jax.tree_util.tree_flatten(_output_shapes(key, runner.apply, weights, *inputs))
    total = sum(
        jax.numpy.sum(x, dtype="float32")
        for x in jax.tree_util.tree_leaves((np.frombuffer(key.encode(), np.uint8), inputs))
    )
    return tree.unflatten(
        jax.numpy.full(tuple(map(int, shape)), total + i, dtype)
        for i, (dtype, *shape) in enumerate(map(str.split, outputs))
    )


def _entry_dir(key: str) -> str:
    return os.path.join(_STATE["info"]["dir"], key)


def _register_ffi_targets() -> None:
    """Register custom-call targets of installed kernels once, before any load."""
    if _STATE.get("ffi_done"):
        return
    _STATE["ffi_done"] = True
    if _static_context()["device"].startswith("cpu"):  # Loaded executables need LAPACK initialized first.
        with contextlib.suppress(ImportError, AttributeError):
            from jaxlib.cpu import _lapack

            _lapack.initialize()
    try:
        from . import levers as _levers  # noqa: PLC0415

        live = set(_levers.installed())
    except Exception:  # noqa: BLE001
        live = set(FFI_REGISTRARS)
    for lever, spec in FFI_REGISTRARS.items():
        if lever not in live:
            continue
        mod, fn = spec.split(":")
        try:
            getattr(__import__(mod, fromlist=[fn]), fn)()
            _STATE.setdefault("ffi_registered", []).append(lever)
        except Exception as e:  # noqa: BLE001
            with _LOCK:
                if len(_STATE["reasons"]) < 8:
                    _STATE["reasons"].append(f"ffi/{lever}:{type(e).__name__}:{str(e)[:80]}")


class Refused(Exception):
    def __init__(self, why: str, rewrite: bool = False):
        super().__init__(why)
        self.rewrite = rewrite


def _checked(path: str) -> bytes:
    """Return the bytes after the checksum line, or raise if checksum, owner or mode is wrong."""
    uid, d = os.geteuid(), os.path.dirname(os.path.abspath(path))
    with open(path, "rb") as fh:
        for what, p, s in (("directory", d, os.stat(d)), ("file", path, os.fstat(fh.fileno()))):
            if s.st_mode & 0o022:
                raise Refused(
                    f"{what} {p} is writable by other users (mode {s.st_mode & 0o7777:04o}); run chmod go-w {p}, or "
                    "set MODEL_OPT_JIT_ROOT to a directory that only you can write to"
                )
            if uid != 0 and s.st_uid not in (uid, 0):
                raise Refused(
                    f"{what} {p} belongs to uid {s.st_uid}, not to you (uid {uid}) or root; set MODEL_OPT_JIT_ROOT to "
                    f"a directory that you own, or chown {p}"
                )
        head, body = fh.readline(80), fh.read()
    if head != DIGEST_HEAD + hashlib.sha256(body).hexdigest().encode() + b"\n":
        raise Refused(
            f"file {path} has a missing or incorrect checksum; it will be replaced automatically", rewrite=True
        )
    return body


def _remove(d: str) -> None:
    """Remove only the entry's own files, without following symlinks."""
    with contextlib.suppress(OSError):
        folder = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        for name in FILES.values():
            with contextlib.suppress(OSError):
                os.remove(name, dir_fd=folder)
        os.close(folder)
        os.rmdir(d)


def _load(key: str):
    """Return (compiled, meta) from disk, or (None, None) if absent.

    Raise if an entry fails its checksum, owner or permission checks.
    """
    d = _entry_dir(key)
    meta_p, exe_p, trees_p = (os.path.join(d, FILES[k]) for k in ("meta", "exe", "trees"))
    if not (os.path.isfile(meta_p) and os.path.isfile(exe_p) and os.path.isfile(trees_p)):
        return None, None
    from jax.experimental.serialize_executable import deserialize_and_load  # noqa: PLC0415

    try:
        blob, trees = _checked(exe_p), _checked(trees_p)  # Verify both pickles before unpickling either.
    except Refused as e:
        if e.rewrite:  # Remove the bad entry, since os.replace in _store cannot overwrite it.
            _remove(d)
        raise
    _register_ffi_targets()
    if b"cuhybrid_" in blob:  # Executables that use GPU eig or pivoted QR need the hybrid LAPACK kernels initialized.
        from jaxlib import gpu_solver

        gpu_solver.initialize_hybrid_kernels()
    with open(meta_p) as fh:
        meta = json.load(fh)
    in_tree, out_tree = pickle.loads(trees)
    return deserialize_and_load(blob, in_tree, out_tree), meta


def _write(path: str, body: bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "wb") as fh:
        fh.write(DIGEST_HEAD + hashlib.sha256(body).hexdigest().encode() + b"\n")
        fh.write(body)


def _store(key: str, compiled, meta: Dict[str, Any]) -> int:
    from jax.experimental.serialize_executable import serialize  # noqa: PLC0415

    blob, in_tree, out_tree = serialize(compiled)
    d = _entry_dir(key)
    tmp = f"{d}.tmp.{os.urandom(8).hex()}"
    os.makedirs(tmp, mode=0o755, exist_ok=True)
    for name, body in (
        (FILES["exe"], blob),
        (FILES["trees"], pickle.dumps((in_tree, out_tree), protocol=pickle.HIGHEST_PROTOCOL)),
    ):
        _write(os.path.join(tmp, name), body)
    with open(os.path.join(tmp, FILES["meta"]), "x") as fh:
        json.dump(meta, fh, sort_keys=True, default=str, indent=1)
    try:
        os.replace(tmp, d)  # If another writer got there first, keep its entry.
    except OSError:
        for n in FILES.values():
            try:
                os.remove(os.path.join(tmp, n))
            except OSError:
                pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass
    return len(blob)


def _same_outputs(a, b) -> bool:
    import jax  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    la, ta = jax.tree_util.tree_flatten(a)
    lb, tb = jax.tree_util.tree_flatten(b)
    if ta != tb or len(la) != len(lb):
        return False
    return all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(np.asarray(x), np.asarray(y))
        for x, y in zip(la, lb)
    )


def _note_fallback(where: str, exc: BaseException) -> None:
    with _LOCK:
        _STATE["counts"]["fallbacks"] += 1
        if len(_STATE["reasons"]) < 8:
            _STATE["reasons"].append(
                f"{where}:{type(exc).__name__}:{str(exc).strip().splitlines()[0][:120] if str(exc).strip() else ''}"
            )


@functools.lru_cache(maxsize=None)
def _say_once(text: str) -> None:
    print(f"[{TAG}] {text}", file=sys.stderr, flush=True)


def _hlo_sha(lowered) -> str:
    try:
        return _sha(lowered.as_text())
    except Exception:  # noqa: BLE001
        return "unavailable"


def _memory_left(root: str = "") -> int:
    """Estimate free host memory in bytes, taking cgroup limits into account."""

    def found(pattern, path):
        with contextlib.suppress(OSError), open(root + path) as fh:
            return re.findall(pattern, fh.read(), re.MULTILINE)
        return []

    visible, left = False, []
    for version_1, group in found(r"^\d+:(memory)?:(.*)", "/proc/self/cgroup"):
        parts = group.rstrip("/").split("/")
        for folder in (f"/sys/fs/cgroup/{version_1}{'/'.join(parts[: i + 1])}" for i in range(len(parts))):
            used = found(
                r"^total_(?:rss|shmem) (\d+)" if version_1 else r"^(?:anon|shmem) (\d+)", f"{folder}/memory.stat"
            )
            # A limit of "max" or 19 digits means unlimited.
            limits = found(r"^\d{1,18}$", f"{folder}/memory.{'limit_in_bytes' if version_1 else 'max'}")
            visible, left = visible or bool(used), left + [int(limit) - sum(map(int, used)) for limit in limits]
    if len(_MEMO) >= MOST_HELD and (not visible or not left and any(name in os.environ for name in JOB_VARIABLES)):
        _say_once(
            "WARNING: each new binder length keeps up to 0.8 GB of host memory. If this job has a memory limit, it "
            "can't be read, so restart the run before it gets there."
        )
    if not left:  # A scheduler can also enforce its limit by watching the job's processes.
        number = lambda name: int(value) if (value := os.environ.get(f"SLURM_{name}", "")).isdigit() else 0
        limit = 2**20 * (number("MEM_PER_NODE") or number("MEM_PER_CPU") * number("CPUS_ON_NODE"))
        used = 1024 * sum(map(int, found(r"^VmRSS:\s+(\d+)", "/proc/self/status")))
        limit = limit or resource.getrlimit(resource.RLIMIT_RSS)[0]
        if limit > used:  # A limit that we have already passed isn't enforced.
            left = [limit - used]
    return min(left + [1024 * int(kb) for kb in found(r"^MemAvailable: +(\d+)", "/proc/meminfo")], default=LAST_BYTES)


def _with_random_bytes(drawn: dict, function: Callable, *args):
    """Call the function, recording in `drawn` the system's random bytes that it takes, or replaying them from there."""
    stock, thread, count = random._urandom, threading.get_ident(), collections.defaultdict(itertools.count)
    random._urandom = lambda size: (
        drawn.setdefault((next(count[size]), size), stock(size)) if threading.get_ident() == thread else stock(size)
    )
    seed = random.Random.seed  # Left unseeded, it would bypass random._urandom.
    random.Random.seed = lambda self, a=None, version=2: seed(self, random._urandom(32) if a is None else a, version)
    try:
        return function(*args)
    finally:
        random._urandom, random.Random.seed = stock, seed


def _make_room() -> None:
    """Evict the oldest cached executables while host memory is low.

    Keep at least four, since one binder length needs four.
    """
    while len(_MEMO) > 4 and _memory_left() < (SPARE_BYTES if len(_MEMO) >= MOST_HELD else LAST_BYTES):
        _MEMO.pop(next(iter(_MEMO)), None)
        with contextlib.suppress(AttributeError):  # glibc keeps freed memory unless it is asked to release it.
            ctypes.CDLL(None).malloc_trim(0)


class Persisted:
    """Wrap a jitted program, loading or storing its executable per call signature."""

    def __init__(self, jitted: Callable, tag: str, outline: Callable):
        self._jitted, self._tag, self._outline = jitted, tag, outline
        self._by_sig: Dict[str, Any] = {}  # Compiled executable per signature, or False to call the jitted function.
        self._keys: Dict[str, str] = {}

    def __getattr__(self, name):
        return getattr(self._jitted, name)

    def __deepcopy__(self, memo):  # Without this, deepcopy would recurse endlessly through __getattr__.
        return self

    def __call__(self, *args):
        sig = _signature(args)
        exe = self._by_sig.get(sig)
        if exe is None:
            exe = self._first_call(sig, args)
            self._by_sig[sig] = exe
        if exe is False:
            return self._jitted(*args)
        try:
            return exe(*args)
        except TypeError as e:  # The executable rejects these arguments, so use jit for this signature.
            _note_fallback(f"call/{self._tag}", e)
            _MEMO.pop(self._keys.get(sig, ""), None)
            self._by_sig[sig] = False
            return self._jitted(*args)

    def _key(self, sig: str, args) -> Dict[str, Any]:
        try:
            text, doubts = described(self._outline.__wrapped__, args)
        except Exception as e:  # noqa: BLE001
            text, doubts = "", [str(e) if isinstance(e, NoKey) else f"tracing it raised {type(e).__name__}"]
        return {**key_of({"program": self._tag, "outline_sha": _sha(text)}, sig), "doubts": doubts}

    def _require_same(self, key: str, sig: str, args, drawn: dict) -> bool:
        """Raise if the model's callbacks produce a different key when traced again.

        Compiling runs them again, so they must behave as they did when the key was computed.
        Return False instead if they use an unseeded generator, whose every draw is equally valid.
        """
        same = self._key(sig, args)["key"] == key
        if not same and (not drawn or _with_random_bytes(drawn, self._key, sig, args)["key"] != key):
            raise Unrepeatable(
                f"[{TAG}] A loss or callback behaved differently on its second call. It may use up an iterator, draw "
                "random numbers, or keep a jax array from its first call. Change that, or add -no-lowercache to the "
                "mode, as in exact-no-lowercache."
            )
        return same

    def _first_call(self, sig: str, args):
        k = _with_random_bytes(drawn := {}, self._key, sig, args)
        key = k["key"]
        self._keys[sig] = key
        with _LOCK:
            _STATE["counts"]["calls"] += 1
            memo = _MEMO.get(key)
        if k["doubts"]:
            self._require_same(key, sig, args, drawn)
            _note_fallback(f"key/{self._tag}", NoKey(k["doubts"][0]))
            if not k["doubts"][0].startswith("tracing it raised"):
                _say_once(f"WARNING: this model is slower than usual and is not cached, because {k['doubts'][0]}")
            return False
        # Reuse an executable from an earlier model build in this process.
        if memo is not None and not _STATE["relower"]:
            with _LOCK:
                _STATE["counts"]["memo_hits"] += 1
            return memo
        _make_room()
        t0 = time.perf_counter()
        try:
            exe, meta = _load(key)
        except Refused as e:
            exe, meta = None, None
            with _LOCK:
                if len(_STATE["reasons"]) < 8:
                    _STATE["reasons"].append(f"refused/{self._tag}:{str(e).split(';')[0][:120]}")
            print(f"[{TAG}] {LEVER}: REFUSED cache entry: {e}. Recompiling instead.", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            exe, meta = None, None
            _note_fallback(f"load/{self._tag}", e)
            _say_once(f"WARNING: a stored program could not be loaded ({type(e).__name__}), so it is compiled again")
        if exe is not None:
            if meta.get("kernel_failed"):
                _say_once(
                    "WARNING: a GPU kernel had failed when this cached program was compiled, so it may use a slower "
                    "one. If you have fixed the cause, use a new private cache directory."
                )
            dt = time.perf_counter() - t0
            t1 = time.perf_counter()
            if _STATE["relower"]:
                try:
                    ref = self._jitted.lower(*args).compile()
                    same = _same_outputs(exe(*args), ref(*args))
                    with _LOCK:
                        _STATE["counts"]["relower_same" if same else "relower_diff"] += 1
                    if not same:
                        with _LOCK:
                            if len(_STATE["reasons"]) < 8:
                                _STATE["reasons"].append(
                                    f"relower/{self._tag}:outputs_differ:the_fresh_executable_serves"
                                )
                        exe = ref
                except Exception as e:  # noqa: BLE001
                    _note_fallback(f"relower/{self._tag}", e)
                    exe = None
            elif self._tag not in _TRACED_TAGS:
                # Kernel calls are counted during tracing, so trace once even on a cache hit.
                try:
                    if hasattr(self._jitted, "trace"):
                        self._jitted.trace(*args)
                    _TRACED_TAGS.add(self._tag)
                except Exception as e:  # noqa: BLE001
                    with _LOCK:
                        if len(_STATE["reasons"]) < 8:
                            _STATE["reasons"].append(f"retrace/{self._tag}:{type(e).__name__}:{str(e)[:80]}")
            with _LOCK:
                _STATE["counts"]["retrace_s"] += time.perf_counter() - t1
            if exe is not None:
                with _LOCK:
                    _STATE["counts"]["loads"] += 1
                    _STATE["counts"]["load_s"] += dt
                    _MEMO[key] = exe
                return exe
        t1 = time.perf_counter()
        if not self._require_same(key, sig, args, drawn):
            _say_once("WARNING: this model is not cached, because a callback draws unseeded random numbers")
            return False
        try:
            self._jitted.clear_cache()  # Drop earlier traces, which may not match the cache key.
            lowered = _with_random_bytes(drawn, self._jitted.lower, *args)
            compiled = lowered.compile()
        except Exception as e:  # noqa: BLE001  # Let the jitted call raise upstream's error.
            _note_fallback(f"trace/{self._tag}", e)
            return False
        dt = time.perf_counter() - t1
        with _LOCK:
            _STATE["counts"]["traced"] += 1
            _STATE["counts"]["traced_s"] += dt
        meta = {
            "key": key,
            "program": self._tag,
            "hlo_sha": _hlo_sha(lowered),
            "traced_s": round(dt, 2),
            "signature": sig[:4000],
            "material": k["material"],
            "pid": os.getpid(),
            "stored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        t2 = time.perf_counter()
        try:
            from opt_core import cell_census
            from .report import FAILED_KERNEL

            meta["kernel_failed"] = any(re.match(FAILED_KERNEL, line) for line in cell_census.exit_lines())
            n = _store(key, compiled, meta)
            with _LOCK:
                _STATE["counts"]["stores"] += 1
                _STATE["counts"]["bytes_stored"] += n
                _STATE["counts"]["store_s"] += time.perf_counter() - t2
        except Exception as e:  # noqa: BLE001
            _say_once(
                "WARNING: a compiled program could not be stored "
                f"({getattr(e, 'strerror', None) or type(e).__name__}), so later runs start more slowly"
            )
            with _LOCK:
                _STATE["counts"]["store_errors"] += 1
                if len(_STATE["reasons"]) < 8:
                    _STATE["reasons"].append(f"store/{self._tag}:{type(e).__name__}:{str(e)[:120]}")
        with _LOCK:
            _MEMO[key] = compiled
        return compiled


def _wrap_get_model(orig):
    def _get_model(self, cfg, callback=None, *a, **kw):
        # Handle a `_get_model` that has no `callback` parameter.
        make = lambda: orig(self, cfg, callback, *a, **kw) if (callback is not None or a or kw) else orig(self, cfg)
        out = make()
        try:
            outlines = make()
            if outlines["runner"] is out["runner"]:
                raise NoKey("_get_model returns the same network every time")
            outlines["runner"].apply = functools.partial(
                _stand_in, out["runner"], watch(out["runner"]), self._args.get("use_multimer")
            )
            for tag in PROGRAMS:
                if tag in out and not isinstance(out[tag], Persisted):
                    out[tag] = Persisted(out[tag], tag, outlines[tag])
        except Exception as e:  # noqa: BLE001  # Keep the plain jitted programs rather than fail the model build.
            _note_fallback("wrap", e)
        return out

    _get_model._lowercache_orig = orig
    return _get_model


def install(environ: Optional[MutableMapping[str, str]] = None, *, surface: Optional[type] = None) -> dict:
    """Wrap `_get_model` so that design programs built afterward use the executable cache.

    Idempotent. Call before the first model is built.
    """
    with _LOCK:
        if _STATE["installed"]:
            return dict(_STATE["info"])
        environ = os.environ if environ is None else environ
        try:
            import jax  # noqa: F401, PLC0415
            from jax.experimental import serialize_executable as _se  # noqa: F401, PLC0415
        except Exception as e:  # noqa: BLE001
            raise _gates.cannot_run(
                LowerCacheError(f"{LEVER}: jax's serialize_executable is not importable ({e!r})")
            ) from e
        if surface is None:
            try:
                from colabdesign.af import model as _afm  # noqa: PLC0415
            except Exception as e:  # noqa: BLE001
                raise _gates.cannot_run(
                    LowerCacheError(f"{LEVER}: colabdesign.af.model is not importable ({e!r})")
                ) from e
            surface = _afm.mk_af_model
        if not callable(getattr(surface, "_get_model", None)):
            raise _gates.cannot_run(
                LowerCacheError(f"{LEVER}: {getattr(surface, '__name__', surface)!r} defines no `_get_model` to wrap")
            )
        d = resolve_dir(environ)
        _writable_dir(d)
        key = None
        try:
            key = _cc.resolve_dir(environ).get("key")
        except Exception:  # noqa: BLE001
            pass
        orig = surface._get_model
        if getattr(orig, "_lowercache_orig", None) is None:
            surface._get_model = _wrap_get_model(orig)
        _STATE["orig"] = orig
        _STATE["surface"] = surface
        info = {
            "dir": d,
            "entries_install": _entries(d),
            "relower": (environ.get(ENV_MODE, "").strip().lower() == "relower"),
            "patched": f"{getattr(surface, '__name__', 'surface')}._get_model",
            "key": key,
        }
        _STATE.update(installed=True, info=info, relower=info["relower"])
        _register_exit_line()
        return dict(info)


def _register_exit_line() -> None:
    try:
        from .kernels import register_exit_line  # noqa: PLC0415

        register_exit_line(LEVER, exit_line)
    except (ImportError, ValueError):
        _report.register_exit_tally(TAG + "." + LEVER, exit_line)


def installed() -> bool:
    return bool(_STATE["installed"])


def uninstall() -> None:
    with _LOCK:
        if not _STATE["installed"]:
            return
        surface = _STATE.get("surface")
        try:
            cur = surface._get_model if surface is not None else None
            orig = getattr(cur, "_lowercache_orig", None)
            if orig is not None:
                surface._get_model = orig
        except Exception:  # noqa: BLE001
            pass
        _STATE.update(installed=False, info=None, orig=None, surface=None)


def off_line(reason: str) -> str:
    return _report.lever_line(TAG, LEVER, "off", reason=reason, impl=IMPL, origin="kit", numerics=NUMERICS)


def evidence() -> dict:
    info = _STATE["info"] or {}
    out = {"installed": bool(_STATE["installed"]), **info, **_STATE["counts"]}
    out["entries_now"] = _entries(info["dir"]) if info.get("dir") else 0
    out["reasons"] = list(_STATE.get("reasons") or [])
    return out


def _relower_word(ev: dict) -> str:
    if ev.get("relower_diff"):
        return f"DIFFERENT:{ev['relower_diff']}"
    if ev.get("relower"):
        return f"same:{ev.get('relower_same', 0)}"
    return "off"


def line_of(ev: Optional[dict] = None) -> str:
    ev = evidence() if ev is None else ev
    if not ev.get("installed"):
        return _report.lever_line(TAG, LEVER, "off", impl=IMPL, origin="kit", numerics=NUMERICS)
    return _report.lever_line(
        TAG,
        LEVER,
        "on",
        impl=IMPL,
        origin="kit",
        numerics=NUMERICS,
        dir=_cc._blank_free(ev["dir"]),
        calls=ev["calls"],
        memo_hits=ev.get("memo_hits", 0),
        loads=ev["loads"],
        stores=ev["stores"],
        traced=ev["traced"],
        fallbacks=ev["fallbacks"] + ev.get("store_errors", 0),
        load_s=f"{ev['load_s']:.1f}",
        retrace_s=f"{ev.get('retrace_s', 0.0):.1f}",
        traced_s=f"{ev['traced_s']:.1f}",
        store_s=f"{ev['store_s']:.1f}",
        mb_stored=f"{ev.get('bytes_stored', 0) / 1e6:.0f}",
        entries=f"{ev['entries_install']}->{ev['entries_now']}",
        relower=_relower_word(ev),
        why=_cc._blank_free(";".join(ev.get("reasons") or []) or "none"),
        source="exit",
        pid=os.getpid(),
    )


def exit_line() -> str:
    return line_of()


def reset_for_tests() -> None:
    uninstall()
    with _LOCK:
        _STATE.update(
            installed=False,
            info=None,
            orig=None,
            counts=dict(_ZERO),
            static=None,
            relower=False,
            reasons=[],
            ffi_done=False,
            ffi_registered=[],
        )
        _MEMO.clear()
        _TRACED_TAGS.clear()
