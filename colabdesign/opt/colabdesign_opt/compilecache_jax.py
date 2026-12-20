"""Reuse ColabDesign's compiled design step across processes via JAX's persistent cache.

The cache is stored in `JAX_COMPILATION_CACHE_DIR` if set, else under `XDG_CACHE_HOME` or ~/.cache.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from typing import Mapping, MutableMapping, Optional

import opt_core
from opt_core import gates as _gates
from opt_core import report as _report
from opt_core.jax_design import pcc as _pcc

from .names import TAG, absolute

LEVER = "compilecache"
NUMERICS = "exact"
IMPL = f"jax_design.pcc@{opt_core.__version__}"
ENV_DIR = _pcc.CACHE_DIR_VAR
ENV_XDG = "XDG_CACHE_HOME"
DEFAULT_CACHE_HOME = os.path.join("~", ".cache")
SUBDIR = os.path.join("colabdesign_opt", "pcc")
AUTOTUNE_WORD = "jax_xla_cache"
EVENT_REQUESTS = "/jax/compilation_cache/compile_requests_use_cache"
EVENT_HITS = "/jax/compilation_cache/cache_hits"
EVENT_MISSES = "/jax/compilation_cache/cache_misses"
DURATION_COMPILE = "/jax/core/compile/backend_compile_duration"
DURATION_SAVED = "/jax/compilation_cache/compile_time_saved_sec"

_LOCK = threading.Lock()
_STATE: dict = {
    "installed": False,
    "info": None,
    "exports": None,
    "counts": {"requests": 0, "hits": 0, "misses": 0, "compiled_s": 0.0, "saved_s": 0.0},
    "listener": False,
}


class CompileCacheError(RuntimeError):
    """Raised when the compilation cache can't be enabled in this process."""

    cannot_run = True


REFUSALS = (CompileCacheError,)
# JAX 0.6.0 defaults, restored by uninstall().
_JAX_DEFAULTS = {
    "jax_compilation_cache_dir": None,
    "jax_persistent_cache_min_compile_time_secs": 1.0,
    "jax_persistent_cache_min_entry_size_bytes": 0,
}


def resolve_dir(environ: Optional[Mapping[str, str]] = None, *, key: Optional[str] = None) -> dict:
    """Return the cache directory and how it was chosen."""
    environ = os.environ if environ is None else environ
    adopted = (environ.get(ENV_DIR) or "").strip()
    if adopted:
        d = absolute(os.path.expanduser(adopted))
        return {"dir": d, "dir_source": ENV_DIR, "key": "adopted", "root": None}
    home = (environ.get(ENV_XDG) or "").strip() or DEFAULT_CACHE_HOME
    root = absolute(os.path.expanduser(os.path.join(home, SUBDIR)))
    try:
        k = key or _pcc.key()
    except _pcc.PccError as e:
        raise _gates.cannot_run(CompileCacheError(f"{LEVER}: {e}")) from e
    return {"dir": _pcc.cache_dir(root, k), "dir_source": "default", "key": k, "root": root}


def _writable_dir(path: str) -> None:
    """Create `path` and check that it is writable."""
    try:
        os.makedirs(path, exist_ok=True)
        with tempfile.TemporaryFile(dir=path) as fh:
            fh.write(b"ok")
    except OSError as e:
        raise _gates.cannot_run(
            CompileCacheError(
                f"{LEVER}: cache directory {path} is not writable ({e.__class__.__name__}: {e}); set {ENV_DIR} (or "
                f"{ENV_XDG}) to a private directory"
            )
        ) from e


def _entries(path: str) -> int:
    return int(_pcc.identity_key(path)["n_cache_entries"])


def _listen() -> None:
    """Count JAX persistent-cache events, registering listeners once per process."""
    if _STATE["listener"]:
        return
    from jax import monitoring  # noqa: PLC0415

    def on_event(event: str, **_kw) -> None:
        c = _STATE["counts"]
        if event == EVENT_REQUESTS:
            c["requests"] += 1
        elif event == EVENT_HITS:
            c["hits"] += 1
        elif event == EVENT_MISSES:
            c["misses"] += 1

    def on_duration(event: str, seconds, **_kw) -> None:
        c = _STATE["counts"]
        if event == DURATION_COMPILE:
            c["compiled_s"] += float(seconds)
        elif event == DURATION_SAVED:
            c["saved_s"] += float(seconds)

    monitoring.register_event_listener(on_event)
    monitoring.register_event_duration_secs_listener(on_duration)
    _STATE["listener"] = True


def install(environ: Optional[MutableMapping[str, str]] = None, *, key: Optional[str] = None) -> dict:
    """Enable the persistent compilation cache for this process.

    Call before the first JIT compile.
    """
    with _LOCK:
        if _STATE["installed"]:
            return dict(_STATE["info"])
        environ = os.environ if environ is None else environ
        try:
            import jax  # noqa: PLC0415
            from jax._src import compilation_cache as _cc  # noqa: PLC0415
        except Exception as e:  # noqa: BLE001
            raise _gates.cannot_run(CompileCacheError(f"{LEVER}: jax is not importable ({e!r})")) from e
        where = resolve_dir(environ, key=key)
        _writable_dir(where["dir"])
        exports = _pcc.plan(where["dir"], autotune="off", environ=environ, exact=True)["exports"]
        for k, v in exports.items():
            if k != _pcc.XLA_FLAGS_VAR:
                environ[k] = v
        for name, value in _pcc.JAX_CONFIG.items():
            jax.config.update(name, where["dir"] if value is None else value)
        reinit = 0
        # Reset the cache if JAX already initialized it without a directory.
        if getattr(_cc, "_cache_initialized", False) and getattr(_cc, "_cache", None) is None:
            _cc.reset_cache()
            reinit = 1
        if hasattr(keys := getattr(_cc, "cache_key", None), "_hash_serialized_compile_options"):
            keys._hash_serialized_compile_options = (
                lambda digest, options, _stock=keys._hash_serialized_compile_options, **_: _stock(digest, options)
            )
        _listen()
        info = {
            "dir": where["dir"],
            "dir_source": where["dir_source"],
            "key": where["key"],
            "entries_install": _entries(where["dir"]),
            "reinit": reinit,
            "via": "jax.config+environ",
            "autotune": AUTOTUNE_WORD,
        }
        _STATE.update(installed=True, info=info, exports=dict(exports))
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


def uninstall(environ: Optional[MutableMapping[str, str]] = None) -> None:
    """Disable the cache for later compiles, keeping entries on disk."""
    with _LOCK:
        if not _STATE["installed"]:
            return
        environ = os.environ if environ is None else environ
        try:
            import jax  # noqa: PLC0415
            from jax._src import compilation_cache as _cc  # noqa: PLC0415

            for name, value in _JAX_DEFAULTS.items():
                jax.config.update(name, value)
            _cc.reset_cache()
        except Exception:  # noqa: BLE001
            pass
        for k in _STATE.get("exports") or {}:
            if k != _pcc.XLA_FLAGS_VAR:
                environ.pop(k, None)
        _STATE.update(installed=False, info=None, exports=None)


def off_line(reason: str) -> str:
    """Return the log line for this optimization when it is off."""
    return _report.lever_line(TAG, LEVER, "off", reason=reason, impl=IMPL, origin="core", numerics=NUMERICS)


def evidence() -> dict:
    info = _STATE["info"] or {}
    out = {"installed": bool(_STATE["installed"]), **info, **_STATE["counts"]}
    out["entries_now"] = _entries(info["dir"]) if info.get("dir") else 0
    return out


def line_of(ev: Optional[dict] = None) -> str:
    """Return the log line built from `evidence()`."""
    ev = evidence() if ev is None else ev
    if not ev.get("installed"):
        return _report.lever_line(TAG, LEVER, "off", impl=IMPL, origin="core", numerics=NUMERICS)
    return _report.lever_line(
        TAG,
        LEVER,
        "on",
        impl=IMPL,
        origin="core",
        numerics=NUMERICS,
        dir=_blank_free(ev["dir"]),
        dir_source=ev["dir_source"],
        key=ev["key"],
        autotune=ev.get("autotune", AUTOTUNE_WORD),
        requests=ev["requests"],
        hits=ev["hits"],
        misses=ev["misses"],
        compiled_s=f"{ev.get('compiled_s', 0.0):.1f}",
        saved_s=f"{ev.get('saved_s', 0.0):.1f}",
        entries=f"{ev['entries_install']}->{ev['entries_now']}",
        reinit=ev["reinit"],
        source="exit",
        pid=os.getpid(),
    )


def exit_line() -> str:
    return line_of()


def _blank_free(text) -> str:
    """Make a path a single whitespace-free token for the log line."""
    return re.sub(r"\s+", "_", str(text)) or "none"


def reset_for_tests() -> None:
    with _LOCK:
        _STATE.update(
            installed=False,
            info=None,
            exports=None,
            counts={"requests": 0, "hits": 0, "misses": 0, "compiled_s": 0.0, "saved_s": 0.0},
        )
