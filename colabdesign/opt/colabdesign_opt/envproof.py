"""Check that the process environment is clean before jax or colabdesign is imported."""

from __future__ import annotations

import os
import sys
from typing import Iterable

from opt_core import stock_proof as _core_proof

from .names import KIT_MODULES

UPSTREAM_ROOTS = ("colabdesign", "jax", "jaxlib", "haiku")
ARMS = ("stock", "kit")


def _upstream_loaded(modules: Iterable[str]) -> list:
    return sorted(m for m in modules if m.split(".")[0] in UPSTREAM_ROOTS)


def kit_dirs(tree: str) -> list:
    """Return the directories forbidden on `sys.path` (none for this kit)."""
    return []


def prove(pins: dict, arm: str, tree: str, environ=None, modules=None, path=None) -> dict:
    """Return the environment check result for an upstream or kit run."""
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r} is not one of {ARMS}")
    environ = os.environ if environ is None else environ
    modules = sys.modules if modules is None else modules
    path = sys.path if path is None else path
    se = pins.get("stock_environment") or {}
    prefixes = list(se.get("must_be_absent_prefixes") or [])
    if arm == "stock":  # Upstream runs must also not set jax's persistent-cache variables.
        prefixes += [x for x in (se.get("stock_arm_absent_prefixes") or []) if x not in prefixes]
    core = _core_proof.env_proof(
        env_absent=prefixes,
        kit_dirs=kit_dirs(tree),
        module_prefixes=KIT_MODULES,
        environ=environ,
        modules=modules,
        path=path,
    )
    upstream = _upstream_loaded(modules)
    if arm == "stock":
        clean = bool(core["ok"]) and not upstream
    else:  # Kit runs may have additional opt_core modules loaded.
        clean = not (
            core["forbidden_present"]
            or core["kit_modules_loaded"]
            or core["kit_dirs_on_path"]
            or core["kit_sitecustomize"]
            or upstream
        )
    return {
        "arm": arm,
        "prefixes_must_be_absent": prefixes,
        "forbidden_present": list(core["forbidden_present"]),
        "kit_modules_loaded": list(core["kit_modules_loaded"]),
        "upstream_modules_loaded": upstream,
        "kit_dirs_on_sys_path": list(core["kit_dirs_on_path"]),
        "core": core,
        "reads": sorted((se.get("reads") or {}).keys()),
        "values": {k: environ[k] for k in (se.get("reads") or {}) if k in environ},
        "python": sys.executable,
        "sys_path": list(path),
        "clean": clean,
    }


def line(prefix: str, proof: dict) -> str:
    core = proof["core"]
    return (
        f"{prefix} ENV-CLEAN {'ok' if proof['clean'] else 'FAIL'}: {_core_proof.clean_sentence(core)} "
        f"forbidden_present={','.join(proof['forbidden_present']) or 'none'} "
        f"upstream_loaded={','.join(proof['upstream_modules_loaded']) or 'none'} "
        f"kit_dirs_on_path={','.join(proof['kit_dirs_on_sys_path']) or 'none'} "
        f"core_modules={','.join(core['core_modules_loaded']) or 'none'} "
        f"autoload_armed={','.join(core['autoload_armed']) or 'none'}"
    )
