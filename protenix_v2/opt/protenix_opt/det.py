"""Deterministic mode (`--det 1`) for Protenix.

Sets PTX_DET=1, which makes the kit's sitecustomize.py enable deterministic algorithms and swap in a
deterministic scatter.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from . import _core  # noqa: F401
from . import stack
from opt_core import det as _core_det

LEVELS = (0, 1)
DEFAULT = 0
DET_ENV: Dict[str, str] = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PTX_DET": "1"}
RECIPE = _core_det.Recipe(level=1, env=DET_ENV)
DETREF_RELDIR = os.path.join("src", "detref")
DETREF_FILES: Tuple[str, ...] = ("scatter_utils.py", "det_segment_reduce.py")
STOCK_PYTHONPATH_REL = "src"
DET_SWITCH = "PTX_DET"  # Must match the variable that the kit's src/sitecustomize.py checks.


def is_det(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return environ.get(DET_SWITCH, "0") == "1"


def detref_dir(fpf_home: Optional[str] = None) -> str:
    return os.path.join(fpf_home or stack.kit_home(), DETREF_RELDIR)


def stock_pythonpath(fpf_home: Optional[str] = None) -> str:
    return os.path.join(fpf_home or stack.kit_home(), STOCK_PYTHONPATH_REL)


def plan(fpf_home: Optional[str] = None) -> dict:
    """Return what `--det 1` would set and any problems that block it."""
    from . import kits

    missing = kits.missing_kit_files([kits.kit_rel("flashpairformer", f"{DETREF_RELDIR}/{f}") for f in DETREF_FILES])
    return {
        "level": 1,
        "env": dict(DET_ENV),
        "stock_pythonpath": stock_pythonpath(fpf_home),
        "problems": [f"detref {p}" for p in missing],
    }


def apply_env(environ=None) -> Dict[str, Optional[str]]:
    return _core_det.apply_env(RECIPE, environ)


def stock_exception(fpf_home: Optional[str] = None) -> dict:
    """Describe the deterministic settings used by the upstream (`off`) run."""
    h = fpf_home or stack.kit_home()
    src = stock_pythonpath(h)
    return dict(
        _core_det.stock_exception(_core_det.Recipe(level=1, env=DET_ENV, pythonpath=(src,))),
        sitecustomize=os.path.join(src, "sitecustomize.py"),
        modules=["sitecustomize"],
    )


def lines(plan_: dict, prefix: str) -> List[str]:
    out = [
        (
            f"{prefix} DET env {' '.join(f'{k}={v}' for k, v in plan_['env'].items())}; --mode off uses "
            f"PYTHONPATH={plan_['stock_pythonpath']}"
        )
    ]
    if plan_["problems"]:
        out.append(f"{prefix} DET PROBLEMS {len(plan_['problems'])}")
        out += [f"{prefix} DET   {p}" for p in plan_["problems"]]
    else:
        out.append(f"{prefix} DET ok: deterministic scatter files (detref) found")
    return out
