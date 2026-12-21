"""Persistent XLA executables for JAX models, one per shape bucket and configuration.

Keys include the jax version and device kind, so changing either is a cache miss. A stored file
begins with a sha256 line that is checked before unpickling.

jax is imported inside functions so this module imports without jax installed.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import pickle
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .. import report
from ..oom import is_oom


def _canonical(config) -> str:
    import json  # noqa: PLC0415

    def enc(v):
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        if isinstance(v, (list, tuple)):
            return [enc(x) for x in v]
        if isinstance(v, dict):
            return {str(k): enc(v[k]) for k in sorted(v, key=str)}
        return {"__repr__": repr(v), "__type__": type(v).__name__}

    return json.dumps(enc(dict(config)), sort_keys=True, separators=(",", ":"))


PERSISTENT_CACHE_ENV = {
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
}
DIGEST_HEAD = b"sha256:"  # Prefix of the checksum line that starts a stored file.


def cache_refusal(path: str, st=None) -> Optional[str]:
    """Return why `path` must not be unpickled, or None.

    The file and its directory must not be writable by group or other, and must belong to this user
    or root unless the process runs as root.
    """
    # Don't normalize the path, so stat resolves links and ".." as open does.
    uid, d = os.geteuid(), os.path.dirname(path) or "."
    for what, p, s in (("directory", d, os.stat(d)), ("file", path, st if st is not None else os.stat(path))):
        if s.st_mode & 0o022:
            return f"{what} {p} is writable by group or other (mode {s.st_mode & 0o7777:04o}); fix: chmod go-w {p}"
        if uid != 0 and s.st_uid not in (uid, 0):
            return (
                f"{what} {p} belongs to uid {s.st_uid}, not to this process (uid {uid}) or root; fix: use a cache "
                f"directory you own, or chown {p}"
            )
    return None


class XlaCacheUnavailable(RuntimeError):
    """Raised when jax or a needed feature is missing, or when a load or store fails with `exact=True`."""

    cannot_run = True


def _jax():
    try:
        import jax  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise XlaCacheUnavailable(f"XLA executable cache unavailable: jax import failed ({e!r})") from None
    return jax


def stack_identity(device=None) -> Dict[str, str]:
    """Return the jax and jaxlib versions, device kind and platform version for cache keys."""
    jax = _jax()
    try:
        import jaxlib  # noqa: PLC0415

        jaxlib_v = getattr(jaxlib, "__version__", None) or getattr(getattr(jax, "lib", None), "__version__", "unknown")
    except Exception:  # noqa: BLE001
        jaxlib_v = getattr(getattr(jax, "lib", None), "__version__", "unknown")
    dev = device if device is not None else jax.devices()[0]
    try:
        pv = str(getattr(dev.client, "platform_version", "unknown"))
    except Exception:  # noqa: BLE001
        pv = "unknown"
    return {
        "jax": str(jax.__version__),
        "jaxlib": str(jaxlib_v),
        "device_kind": str(getattr(dev, "device_kind", "unknown")),
        "platform_version": pv,
    }


def config_hash(config: Mapping[str, Any], stack: Mapping[str, str]) -> str:
    text = _canonical(config) + "|" + _canonical(stack)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def persistent_cache_env(root: str, cache_key: str, sub: str = "jax") -> Dict[str, str]:
    env = {"JAX_COMPILATION_CACHE_DIR": os.path.join(root, cache_key, sub)}
    env.update(PERSISTENT_CACHE_ENV)
    return env


def enable_persistent_cache(directory: str) -> Dict[str, Any]:
    jax = _jax()
    os.makedirs(directory, exist_ok=True)
    applied: Dict[str, Any] = {}
    for opt, val in (
        ("jax_compilation_cache_dir", directory),
        ("jax_persistent_cache_min_compile_time_secs", 0.0),
        ("jax_persistent_cache_min_entry_size_bytes", -1),
    ):
        try:
            jax.config.update(opt, val)
            applied[opt] = val
        except Exception as e:  # noqa: BLE001
            if opt == "jax_compilation_cache_dir":
                raise XlaCacheUnavailable(f"jax {jax.__version__} has no config option {opt!r} ({e!r})") from None
            applied[opt] = f"unavailable ({e!r})"
    return applied


class ExecutableCache:
    """Serialized XLA executables, one file per shape bucket.

    `config` is part of the cache key, so it must include everything the executable depends on
    besides argument shapes.
    """

    def __init__(
        self,
        name: str,
        directory: str,
        config: Mapping[str, Any],
        *,
        device=None,
        reload_after_store: bool = True,
        log: Optional[Callable[[str], None]] = None,
        verbose: bool = True,
        exact: bool = True,
    ):
        self.name = str(name)
        self.directory = str(directory)
        self.config = dict(config)
        self.exact = bool(exact)
        self._device = device
        self.reload_after_store = bool(reload_after_store)
        self._log = log
        self.verbose = bool(verbose)
        self._stack: Optional[Dict[str, str]] = None
        self._hash: Optional[str] = None
        self._mem: Dict[str, Any] = {}
        self.records: List[dict] = []
        self.stats_ = {
            "loads": 0,
            "stores": 0,
            "compiles": 0,
            "unstored": 0,
            "stale": 0,
            "load_failures": 0,
            "load_s": 0.0,
            "compile_s": 0.0,
            "hits_mem": 0,
            "refused": 0,
        }

    def _say(self, line: str) -> None:
        text = f"[opt_core.xla_cache:{self.name}] {line}"
        if self._log is not None:
            self._log(text)
        else:
            print(text, file=sys.stderr, flush=True)

    @property
    def device(self):
        if self._device is None:
            self._device = _jax().devices()[0]
        return self._device

    @property
    def stack(self) -> Dict[str, str]:
        if self._stack is None:
            self._stack = stack_identity(self.device)
        return self._stack

    @property
    def key(self) -> str:
        if self._hash is None:
            self._hash = config_hash(self.config, self.stack)
        return self._hash

    def path(self, tag: str) -> str:
        return os.path.join(self.directory, self.key, f"{tag}.xla_exe")

    def _miss(self, counter: str, tag: str, text: str) -> None:
        """Count and log a failed load or store, and raise if `exact` is set."""
        self.stats_[counter] += 1
        self._say(text)
        if self.exact:
            raise XlaCacheUnavailable(
                f"{self.name}: {text}. Exact mode cannot run because the executable must be loaded from the stored "
                f"cache file ({counter}={self.stats_[counter]})."
            )

    @staticmethod
    def _ser():
        try:
            from jax.experimental import serialize_executable  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001
            raise XlaCacheUnavailable(f"jax.experimental.serialize_executable unavailable ({e!r})") from None
        return serialize_executable

    def _load_kwargs(self, ser) -> dict:
        kw = {}
        params = inspect.signature(ser.deserialize_and_load).parameters
        if "backend" in params:
            kw["backend"] = self.device.client
        if "execution_devices" in params:
            kw["execution_devices"] = [self.device]
        return kw

    def load(self, tag: str):
        """Return the stored executable for `tag`, or None if it is missing or unusable.

        A stale file, or one that fails the checks before unpickling, gives None. Any other load
        failure raises when `exact` is set.
        """
        p = self.path(tag)
        if not os.path.exists(p):
            return None
        ser = self._ser()
        t0 = time.perf_counter()
        try:
            with open(p, "rb") as f:
                why = cache_refusal(p, os.fstat(f.fileno()))
                head, body = (b"", b"") if why else (f.readline(80), f.read())
            if why is None and head != DIGEST_HEAD + hashlib.sha256(body).hexdigest().encode() + b"\n":
                why = (
                    "its checksum line does not match the contents (the file is truncated, "
                    "corrupted or has no checksum)"
                )
            if why is not None:
                self.stats_["refused"] += 1
                self.records.append({"tag": tag, "event": "refused", "path": p, "why": why})
                print(
                    f"[opt_core.xla_cache:{self.name}] Cache file {p} not loaded: {why}. Falling back to "
                    "compiling and storing it again.",
                    file=sys.stderr,
                    flush=True,
                )
                return None
            payload = pickle.loads(body)
            rec_stack = payload.get("stack", {})
            if rec_stack and rec_stack != self.stack:
                self.stats_["stale"] += 1
                self._say(
                    f"stale({tag}): cached executable was built with {rec_stack} but this process uses "
                    f"{self.stack}. Recompiling."
                )
                return None
            if hashlib.sha256(payload["serialized"]).hexdigest() != payload.get("sha256"):
                raise ValueError(
                    "sha256 of the serialized bytes does not match the record (truncated or corrupted file)"
                )
            compiled = ser.deserialize_and_load(
                payload["serialized"], payload["in_tree"], payload["out_tree"], **self._load_kwargs(ser)
            )
        except XlaCacheUnavailable:
            raise
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            self._miss("load_failures", tag, f"reloaded-failed({tag}): {e!r}; recompiling")
            return None
        dt = time.perf_counter() - t0
        self.stats_["loads"] += 1
        self.stats_["load_s"] += dt
        self.records.append(
            {
                "tag": tag,
                "event": "loaded",
                "seconds": round(dt, 3),
                "path": p,
                "sha256": payload.get("sha256", "")[:16],
            }
        )
        if self.verbose:
            self._say(f"loaded {tag} from {p} in {dt:.1f} s (sha256 {payload.get('sha256', '')[:16]})")
        return compiled

    def store(self, tag: str, compiled) -> Tuple[Optional[Any], str]:
        """Write `compiled` to disk atomically and return (reloaded executable or None, event)."""
        ser = self._ser()
        p = self.path(tag)
        try:
            serialized, in_tree, out_tree = ser.serialize(compiled)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            self._miss(
                "unstored",
                tag,
                f"compiled(unstored:{tag}): serialization failed ({e!r}); using the in-memory executable",
            )
            return None, f"compiled(unstored: {e!r})"
        # Create the directory without group or other write access, as `cache_refusal` requires.
        os.makedirs(os.path.dirname(p), mode=0o755, exist_ok=True)
        tmp = f"{p}.tmp{os.getpid()}-{int(time.time() * 1e6)}-{os.urandom(4).hex()}"
        digest = hashlib.sha256(serialized).hexdigest()
        try:
            body = pickle.dumps(
                {
                    "serialized": serialized,
                    "in_tree": in_tree,
                    "out_tree": out_tree,
                    "sha256": digest,
                    "tag": tag,
                    "config": _canonical(self.config),
                    "stack": dict(self.stack),
                    "written_unix": time.time(),
                }
            )
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644), "wb") as f:
                f.write(DIGEST_HEAD + hashlib.sha256(body).hexdigest().encode() + b"\n")
                f.write(body)
            os.replace(tmp, p)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            try:
                os.unlink(tmp)
            except OSError:
                pass
            self.records.append({"tag": tag, "event": f"compiled(unstored: store failed {e!r})"})
            self._miss("unstored", tag, f"compiled(unstored:{tag}): store failed {e!r}; using the in-memory executable")
            return None, f"compiled(unstored: store failed {e!r})"
        self.stats_["stores"] += 1
        self.records.append({"tag": tag, "event": "stored", "path": p, "sha256": digest[:16], "bytes": len(serialized)})
        if not self.reload_after_store:
            return None, "compiled+stored"
        try:
            re = ser.deserialize_and_load(serialized, in_tree, out_tree, **self._load_kwargs(ser))
            return re, "compiled+stored"
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            self._miss(
                "load_failures", tag, f"reloaded-failed({tag}) after store: {e!r}; using the in-memory executable"
            )
            return None, f"compiled+stored(reload failed: {e!r})"

    def load_or_compile(self, tag: str, lower: Callable[[], Any]):
        """Return (executable, event) from memory, disk or a new compile."""
        if tag in self._mem:
            self.stats_["hits_mem"] += 1
            return self._mem[tag], "memory"
        exe = self.load(tag)
        if exe is not None:
            self._mem[tag] = exe
            return exe, "loaded"
        t0 = time.perf_counter()
        lowered = lower()
        compiled = lowered.compile() if hasattr(lowered, "compile") else lowered
        dt = time.perf_counter() - t0
        self.stats_["compiles"] += 1
        self.stats_["compile_s"] += dt
        re, event = self.store(tag, compiled)
        exe = re if re is not None else compiled
        self._mem[tag] = exe
        self.records.append({"tag": tag, "event": event, "compile_s": round(dt, 2)})
        if self.verbose:
            self._say(f"{event} {tag} in {dt:.1f} s -> {self.path(tag)}")
        return exe, event

    def warm(self, tags_and_lowers: Mapping[str, Callable[[], Any]]) -> Dict[str, str]:
        return {tag: self.load_or_compile(tag, lower)[1] for tag, lower in tags_and_lowers.items()}

    def stats(self) -> dict:
        d = dict(self.stats_)
        d.update(
            name=self.name,
            directory=self.directory,
            key=self._hash,
            stack=self._stack,
            in_memory=sorted(self._mem),
            state=self.state(),
        )
        return d

    def state(self) -> str:
        s = self.stats_
        if s["loads"]:
            return "loaded"
        if s["stores"]:
            return "stored"
        if s["compiles"]:
            return "compiled"
        return "idle"

    def evidence_fields(self) -> List[Tuple[str, Any]]:
        s = self.stats_
        return [
            ("lever", self.name),
            ("state", self.state()),
            ("loads", s["loads"]),
            ("stores", s["stores"]),
            ("compiles", s["compiles"]),
            ("unstored", s["unstored"]),
            ("stale", s["stale"]),
            ("load_failures", s["load_failures"]),
            ("key", self._hash),
            ("load_s", round(s["load_s"], 1)),
            ("compile_s", round(s["compile_s"], 1)),
        ]

    def evidence_line(self, tag: str, name: Optional[str] = None) -> str:
        fields = self.evidence_fields()
        detail = [(k, v) for k, v in fields if k not in ("lever", "state")]
        head = [
            ("name", name or self.name),
            ("state", "on"),
            ("impl", "xla_exec_cache"),
            ("origin", "core"),
            ("cache", self.state()),
        ]
        return report.with_words(f"{report.prefix(tag)} LEVER {report.kv(*(head + detail))}", self.words())

    def misses(self) -> int:
        return int(self.stats_["unstored"]) + int(self.stats_["load_failures"])

    def words(self) -> List[str]:
        n = self.misses()
        return [report.word("cache", "miss", n)] if n else []
