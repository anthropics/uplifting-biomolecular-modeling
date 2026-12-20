"""Fused Pallas kernels for AlphaFold 3 triangle multiplication and triangle attention.

Installed on import unless `AF3_FLASHPAIRFORMER=off`. Outputs differ slightly from upstream.
"""

import os as _os
from .patch import install, uninstall, status, MODES, served_report  # noqa: F401

__version__ = "1.2.0"
_mode = _os.environ.get("AF3_FLASHPAIRFORMER", "both").strip().lower()
if _mode not in ("off", "0", "none", "false", ""):
    install(_mode)


def install_hoist():
    from . import diffusion_hoist

    return diffusion_hoist.install()


if _os.environ.get("AF3_DIFFUSION_HOIST", "0").strip().lower() in ("1", "true", "on", "yes"):
    install_hoist()
