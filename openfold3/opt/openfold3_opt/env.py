"""Build and verify a clean environment for running upstream OpenFold3 in mode `off`."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

from opt_core import stock_proof

from . import modes

# Class names of the import finders that kit hooks install.
HOOK_FINDER_CLASSES = ("_LeverFinder", "_Finder", "_PostImportFinder", "_TPFinder")


def tree_home(environ: Optional[dict] = None) -> str:
    from opt_core.home import tree_home as _tree_home

    return _tree_home(__file__, env_tree="MODEL_OPT", env_home="OPENFOLD3_OPT_HOME", levels=2, environ=environ)


_CHECK_PINS: dict = {}


def check_pins(home: Optional[str] = None):
    """Import stock/check_pins.py from `home`, caching one module per directory."""
    home = home or tree_home()
    if home not in _CHECK_PINS:
        import importlib.util

        path = os.path.join(home, "stock", "check_pins.py")
        spec = importlib.util.spec_from_file_location("openfold3_stock_check_pins", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CHECK_PINS[home] = mod
    return _CHECK_PINS[home]


def pins(home: Optional[str] = None) -> dict:
    home = home or tree_home()
    return check_pins(home).read_pins(os.path.join(home, "stock", "PINS.json"))


def must_be_absent(home: Optional[str] = None) -> List[str]:
    return list(pins(home)["stock_environment"]["must_be_absent_prefixes"])


def reads(home: Optional[str] = None) -> List[str]:
    return list(pins(home)["stock_environment"]["reads"])


def forbidden_present(prefixes: List[str], environ: Optional[dict] = None) -> List[str]:
    return stock_proof.forbidden(os.environ if environ is None else environ, prefixes)


def strip(prefixes: List[str], environ: Optional[dict] = None) -> Dict[str, str]:
    """Return a copy of the environment without forbidden variables or kit dirs on PYTHONPATH."""
    out, _ = stock_proof.strip_env(os.environ if environ is None else environ, prefixes)
    pp, _ = stock_proof.strip_pythonpath(out.get("PYTHONPATH"), [os.path.abspath(d) for d in kit_dirs()])
    if pp:
        out["PYTHONPATH"] = pp
    else:
        out.pop("PYTHONPATH", None)
    return out


def kit_dirs(home: Optional[str] = None) -> List[str]:
    """Return the kit directories that contain sitecustomize.py hooks."""
    home = home or tree_home()
    return [os.path.join(home, rel) for rel in list(modes.KITS.values()) + list(modes.PACKAGE_HOOKS.values())]


def _under(path: str, dirs: List[str]) -> bool:
    return stock_proof._under(path, [os.path.realpath(d) for d in dirs if d])


def kit_modules_loaded(dirs: Optional[List[str]] = None) -> List[str]:
    return sorted(stock_proof.kit_modules_loaded([os.path.abspath(d) for d in (dirs or kit_dirs())], ()))


def kit_dirs_on_path(dirs: Optional[List[str]] = None) -> List[str]:
    dirs = [os.path.abspath(d) for d in (dirs or kit_dirs())]
    return [p for p in sys.path if p and _under(p, dirs)]


def kit_hooks_installed() -> List[str]:
    """Return the class names of kit import finders on sys.meta_path."""
    return [
        type(f).__name__
        for f in sys.meta_path
        if type(f).__name__ in HOOK_FINDER_CLASSES and type(f).__module__ != "_virtualenv"
    ]  # uv's and virtualenv's own finder is also named _Finder.


def env_proof(
    prefixes: List[str], dirs: Optional[List[str]] = None, environ: Optional[dict] = None, home: Optional[str] = None
) -> dict:
    """Report whether this process is clean and has not yet imported torch or openfold3."""
    environ = os.environ if environ is None else environ
    autoload = stock_proof.armed_finders()
    proof = {
        "forbidden_present": forbidden_present(prefixes, environ),
        "kit_modules_loaded": kit_modules_loaded(dirs),
        "kit_dirs_on_path": kit_dirs_on_path(dirs),
        "kit_hooks_installed": kit_hooks_installed(),
        "autoload_armed": autoload,
        "torch_loaded_before_proof": "torch" in sys.modules,
        "openfold3_loaded_before_proof": "openfold3" in sys.modules,
        "no_user_site": bool(sys.flags.no_user_site),
        "must_be_absent_prefixes": list(prefixes),
        "core_modules_loaded": stock_proof.core_modules_loaded(),
        "reads_present": {k: environ.get(k) for k in reads(home) if environ.get(k) is not None},
    }
    proof["ok"] = not (
        proof["forbidden_present"]
        or proof["kit_modules_loaded"]
        or proof["kit_dirs_on_path"]
        or proof["kit_hooks_installed"]
        or proof["autoload_armed"]
        or proof["core_modules_loaded"]
        or proof["torch_loaded_before_proof"]
        or proof["openfold3_loaded_before_proof"]
    )
    return proof
