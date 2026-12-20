"""Tests for the Mosaic kit."""

import os
import sys

# Clear inherited kit, JAX and XLA variables, since tests set their own.
AMBIENT_KIT_ENV = (
    "MOSAIC_OPT",
    "MOSAIC_OPT_FORCE",
    "MOSAIC_OPT_CACHE_ROOT",
    "MOSAIC_OPT_CACHE_DIR",
    "MODEL_OPT_JIT_ROOT",
    "MODEL_OPT_LEVERS_OFF",
    "MODEL_OPT_TARGET_GPU",
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    "XLA_FLAGS",
)
for _k in AMBIENT_KIT_ENV:
    os.environ.pop(_k, None)

OPT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # mosaic/opt


def core_src() -> str:
    path = None
    with open(os.path.join(OPT_DIR, "pyproject.toml"), "r", encoding="utf-8") as fh:
        inside = False
        for ln in fh:
            s = ln.strip()
            if s.startswith("["):
                inside = s.startswith("[tool.opt_core]")
            elif inside and s.startswith("path") and "=" in s:
                path = s.split("=", 1)[1].split("#", 1)[0].strip().strip('"')
    if not path:
        raise RuntimeError(f"{OPT_DIR}/pyproject.toml: [tool.opt_core] path missing")
    return os.path.normpath(os.path.join(OPT_DIR, path))


try:
    import opt_core  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, core_src())
os.environ["MODEL_OPT_VERBOSE"] = "1"
