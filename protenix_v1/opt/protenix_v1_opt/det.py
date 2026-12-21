"""Run Protenix deterministically by patching modules and settings in this process.

Call install() before importing the Protenix model package. Mode `exact` matches upstream bit for
bit only when both use this setup, which changes the default numerics.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Optional

from . import kit as K

ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PROTENIX_DET_SCATTER": "1"}
# In load order, matching K.DETPATCH_RELPATHS.
MODULES = ("protenix.utils.det_segment_reduce", "protenix.utils.scatter_utils")
STOCK_MODULE = "protenix.utils.scatter_utils"
_REPORT: Optional[dict] = None


def _load_as(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    pkg = sys.modules.get(name.rpartition(".")[0])
    if pkg is not None:
        setattr(pkg, name.rpartition(".")[2], mod)
    return mod


def installed() -> Optional[dict]:
    return _REPORT


def install(kit_dir: Optional[str] = None) -> dict:
    """Apply the deterministic setup once and return a report of what was applied."""
    global _REPORT
    if _REPORT is not None:
        return _REPORT
    kit_dir = kit_dir or K.kit_home()
    if STOCK_MODULE in sys.modules:
        raise RuntimeError(
            f"det: {STOCK_MODULE} is already imported. Enable deterministic mode before the Protenix "
            "model package is imported"
        )
    for k, v in ENV.items():
        os.environ[k] = v
    importlib.import_module("protenix.utils")
    for name, rel in zip(MODULES, K.DETPATCH_RELPATHS):
        _load_as(name, os.path.join(kit_dir, rel))
    active = bool(getattr(sys.modules[STOCK_MODULE], "_DET_SCATTER", False))
    if not active:
        raise RuntimeError("det: the detpatch scatter_utils module reports _DET_SCATTER=False after loading")
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    _REPORT = {"installed": True, "env": dict(ENV), "det_scatter_active": active, "warn_only": True}
    return _REPORT
