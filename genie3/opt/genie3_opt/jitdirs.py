"""Choose directories for compile caches.

Caches are loaded as code, so the default directory is private.
"""

import os
import tempfile

PER_USER_ROOT = "model_opt_jit-uid%d"


def jit_root() -> str:
    """Return MODEL_OPT_JIT_ROOT, else a private per-user temp directory."""
    root = os.environ.get("MODEL_OPT_JIT_ROOT")
    if root:
        return root
    from opt_core.kernels.triattn_exact._paths import _private_cache_dir

    root = os.path.join(tempfile.gettempdir(), PER_USER_ROOT % os.getuid())
    try:
        return _private_cache_dir(root, "genie3_opt_jit", own_only=True)
    except OSError as error:
        from .report import PREFIX, emit

        emit(f"{PREFIX} WARNING: Can't use the compile cache ({error}). Set MODEL_OPT_JIT_ROOT to a private folder.")
        return tempfile.mkdtemp(prefix="genie3_opt_jit-")


def inductor_cache_dir() -> str:
    return os.path.join(jit_root(), "inductor")
