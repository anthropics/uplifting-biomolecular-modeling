"""Set up JAX's persistent compilation cache for the model subprocess.

Unless JAX_COMPILATION_CACHE_DIR is already set, cache directories are keyed by JAX versions, GPU
compute capability, determinism level and XLA flags.
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional, Tuple

from . import modes, registry

NAME = registry.CCACHE
PRESET_ENV = modes.DEPLOYMENT_SWITCH
ROOT_ENV, COMMON_ROOT_ENV = modes.ENV_JIT_ROOT, modes.ENV_JIT_ROOT_COMMON
SUBDIR = "jax"
DEFAULT_SUBDIR = "jit"


def stack_key(upstream: Optional[dict], gpu: Optional[dict]) -> str:
    """Return a cache key from jax versions and GPU compute capability."""

    def v(name):
        return (upstream or {}).get(name) or "absent"

    cc = (gpu or {}).get("cc")
    return (
        f"jax{v('jax')}-jaxlib{v('jaxlib')}-cuda12plugin{v('jax-cuda12-plugin')}-sm"
        f"{str(cc).replace('.', '') if cc else 'none'}"
    )


def entries(directory) -> Optional[int]:
    if not directory or not os.path.isdir(str(directory)):
        return None
    return sum(len(files) for _, _, files in os.walk(str(directory)))


def root_of(environ, default_root: str) -> Tuple[str, str, Optional[str]]:
    own, common = (environ.get(ROOT_ENV) or "").strip(), (environ.get(COMMON_ROOT_ENV) or "").strip()
    if own:
        note = (
            f"both {COMMON_ROOT_ENV}={common} and {ROOT_ENV}={own} are set. Using {ROOT_ENV}"
            if common and os.path.abspath(common) != os.path.abspath(own)
            else None
        )
        return own, ROOT_ENV, note
    if common:
        return common, COMMON_ROOT_ENV, None
    return default_root, "default", None


XLA_CACHES_ENV, XLA_CACHES_FENCE = "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "none"


def recipe_key(xla_flags: Optional[str], det_level: Optional[int]) -> str:
    """Return a cache subdirectory name from the determinism level and XLA flags.

    Separate directories keep autotune results from being shared across flag settings.
    """
    words = sorted(w for w in (xla_flags or "").split() if w)
    tag = f"det{int(det_level)}" if det_level else "default"
    return f"{tag}-{hashlib.sha256(' '.join(words).encode()).hexdigest()[:8]}" if words else tag


def place(
    planned: bool,
    environ,
    upstream: Optional[dict],
    gpu: Optional[dict],
    default_root: str,
    det_level: Optional[int] = None,
    child_xla_flags: Optional[str] = None,
) -> dict:
    """Create the cache directory and return its state."""
    st = {
        "name": NAME,
        "state": "off",
        "reason": None,
        "source": None,
        "root": None,
        "key": stack_key(upstream, gpu),
        "dir": None,
        "env": {},
        "entries_before": None,
        "note": None,
        "recipe": recipe_key(child_xla_flags if child_xla_flags is not None else environ.get("XLA_FLAGS"), det_level),
        "xla_caches": XLA_CACHES_FENCE if det_level else "jax_default",
    }
    if not planned:
        st["reason"] = "levers_off"
        return st
    try:
        from opt_core.capture import xla_cache as _core_xla_cache
    except ImportError:
        st.update(state="skipped", reason="opt_core.capture_unavailable")
        return st
    preset = (environ.get(PRESET_ENV) or "").strip()
    if preset:
        env = {PRESET_ENV: preset}
        env.update(_core_xla_cache.PERSISTENT_CACHE_ENV)
        directory, source, root, note = preset, "kept", None, None
    else:
        root, source, note = root_of(environ, default_root)
        root = os.path.abspath(os.path.expanduser(root))
        env = _core_xla_cache.persistent_cache_env(root, st["key"], os.path.join(st["recipe"], SUBDIR))
        directory = env[PRESET_ENV]
    st.update(source=source, root=root, dir=directory, note=note)
    try:
        os.makedirs(directory, exist_ok=True)
        writable = os.path.isdir(directory) and os.access(directory, os.W_OK | os.X_OK)
    except OSError as e:
        st.update(
            state="skipped",
            reason=f"cache_dir_unwritable:{directory}",
            note=f"cannot write to the compilation cache ({type(e).__name__}: {e})",
        )
        return st
    if not writable:
        st.update(
            state="skipped",
            reason=f"cache_dir_unwritable:{directory}",
            note=f"cannot write to the compilation cache ({directory} is not writable)",
        )
        return st
    if det_level:  # Keep `--det` runs from loading cached XLA autotune results.
        env[XLA_CACHES_ENV] = XLA_CACHES_FENCE
    st.update(state="on", env=env, entries_before=entries(directory))
    return st


def word(st: dict) -> str:
    if st.get("state") == "on":
        return f"{'kept' if st.get('source') == 'kept' else 'on'}:{st.get('dir')}"
    return f"{st.get('state')}:{st.get('reason')}"


def evidence(st: dict) -> str:
    before, after = st.get("entries_before"), entries(st.get("dir"))
    stored = (after - before) if isinstance(after, int) and isinstance(before, int) else "unknown"
    key = "adopted" if st.get("source") == "kept" else st.get("key")
    return (
        f"child_env: {PRESET_ENV}={st.get('dir')} source={st.get('source')} key={key} recipe={st.get('recipe')} "
        f"xla_caches={st.get('xla_caches')} entries={before}->{after} stored={stored}"
    )


PROGRAMS_SUBDIR = "programs"


def programs_dir(st: dict, default_root: str) -> Tuple[Optional[str], Optional[str]]:
    """Create the compiled-program cache directory and return (path, None) or (None, error)."""
    root = st.get("root") if st.get("state") == "on" and st.get("source") not in (None, "kept") else None
    root = os.path.abspath(os.path.expanduser(root or default_root))
    d = os.path.join(root, st.get("key") or "nokey", st.get("recipe") or "default", PROGRAMS_SUBDIR)
    try:
        os.makedirs(d, mode=0o755, exist_ok=True)  # The `programs` cache rejects group- or other-writable directories.
        ok = os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK)
    except OSError:
        ok = False
    return (d, None) if ok else (None, f"cache_dir_unwritable:{d}")
