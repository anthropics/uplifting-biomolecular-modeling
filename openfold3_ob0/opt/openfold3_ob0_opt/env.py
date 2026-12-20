"""Environment checks for running upstream OpenFold3 in mode `off`."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

from opt_core import stock_proof

from . import modes

STOCK_ENVIRONMENT_KEYS = ("must_be_absent_prefixes", "reads", "upstream_reads")


def stock_environment(home: Optional[str] = None) -> dict:
    """Return the "stock_environment" block of stock/PINS.json."""
    block = pins(home).get("stock_environment")
    if not isinstance(block, dict) or any(k not in block for k in STOCK_ENVIRONMENT_KEYS):
        raise ValueError(
            f'stock/PINS.json "stock_environment" must contain the keys {STOCK_ENVIRONMENT_KEYS}, got '
            f'{sorted(block) if isinstance(block, dict) else block!r}'
        )
    return block


def must_be_absent(home: Optional[str] = None) -> List[str]:
    return [str(p) for p in stock_environment(home)["must_be_absent_prefixes"]]


def upstream_reads(home: Optional[str] = None) -> Dict[str, str]:
    return {str(k): str(v) for k, v in dict(stock_environment(home)["upstream_reads"]).items()}


def reads(home: Optional[str] = None) -> List[str]:
    return [str(r) for r in stock_environment(home)["reads"]]


# opt_core modules allowed in the upstream process in deterministic runs.
DET_CORE_MODULES: tuple = (
    "opt_core.det",
    "opt_core.gates",
    "opt_core.precision",
    "opt_core.precision.recipe",
    "opt_core.precision.policy",
)
USER_RUNNER_YML = "runner.yml"  # Upstream merges --runner-yaml on top of $OPENFOLD_CACHE/runner.yml.


def tree_home(environ: Optional[dict] = None) -> str:
    from opt_core.home import tree_home as _tree_home

    return _tree_home(__file__, env_tree="MODEL_OPT", env_home="OPENFOLD3_OB0_OPT_HOME", levels=2, environ=environ)


_CHECK_PINS: dict = {}


def check_pins(home: Optional[str] = None):
    """Load and cache stock/check_pins.py as a module for each `home`."""
    home = home or tree_home()
    if home not in _CHECK_PINS:
        import importlib.util

        path = os.path.join(home, "stock", "check_pins.py")
        spec = importlib.util.spec_from_file_location("openfold3_ob0_stock_check_pins", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CHECK_PINS[home] = mod
    return _CHECK_PINS[home]


def pins(home: Optional[str] = None) -> dict:
    home = home or tree_home()
    return check_pins(home).read_pins(os.path.join(home, "stock", "PINS.json"))


def _without_upstream(environ, home: Optional[str] = None) -> Dict[str, str]:
    ups = upstream_reads(home)
    return {k: v for k, v in environ.items() if k not in ups}


def forbidden_present(prefixes: List[str], environ: Optional[dict] = None, home: Optional[str] = None) -> List[str]:
    return stock_proof.forbidden(_without_upstream(os.environ if environ is None else environ, home), prefixes)


def strip(prefixes: List[str], environ: Optional[dict] = None, home: Optional[str] = None) -> Dict[str, str]:
    """Return a copy of `environ` with forbidden variables and kit paths removed."""
    environ = os.environ if environ is None else environ
    out, _ = stock_proof.strip_env(_without_upstream(environ, home), prefixes)
    # Keep upstream's own environment variables, such as its Triton settings, unchanged.
    out.update({k: environ[k] for k in upstream_reads(home) if k in environ})
    pp, _ = stock_proof.strip_pythonpath(out.get("PYTHONPATH"), [os.path.abspath(d) for d in kit_dirs(home)])
    if pp:
        out["PYTHONPATH"] = pp
    else:
        out.pop("PYTHONPATH", None)
    return out


def kit_dirs(home: Optional[str] = None, det: int = 0) -> List[str]:
    """Return kit directories that may install import hooks, plus `det_site(home)` if `det` >= 1."""
    home = home or tree_home()
    dirs = [os.path.join(home, rel) for rel in list(modes.KITS.values()) + list(modes.PACKAGE_HOOKS.values())]
    if int(det or 0) >= 1:
        from . import det as _det

        dirs.append(_det.det_site(home))
    return dirs


def _under(path: str, dirs: List[str]) -> bool:
    return stock_proof._under(path, [os.path.realpath(d) for d in dirs if d])


def kit_modules_loaded(dirs: Optional[List[str]] = None) -> List[str]:
    return sorted(stock_proof.kit_modules_loaded([os.path.abspath(d) for d in (dirs or kit_dirs())], ()))


def kit_dirs_on_path(dirs: Optional[List[str]] = None) -> List[str]:
    dirs = [os.path.abspath(d) for d in (dirs or kit_dirs())]
    return [p for p in sys.path if p and _under(p, dirs)]


def finder_file(f) -> Optional[str]:
    """Return the file defining a finder's class, or None.

    Code objects are checked first, as runpy-loaded hooks are missing from sys.modules.
    """
    cls = type(f)
    for attr in ("find_spec", "find_module", "__init__"):
        code = getattr(getattr(cls, attr, None), "__code__", None)
        if code is not None and code.co_filename and os.path.isfile(code.co_filename):
            return os.path.abspath(code.co_filename)
    mod = sys.modules.get(getattr(cls, "__module__", None) or "")
    file = getattr(mod, "__file__", None) if mod is not None else None
    if not file:
        try:
            import inspect

            file = inspect.getfile(cls)
        except (TypeError, OSError):
            return None
    return os.path.abspath(file) if os.path.exists(file) else None


def finder_words(f) -> str:
    return f"{type(f).__name__}@{finder_file(f) or 'builtin'}"


def kit_hooks_installed(dirs: Optional[List[str]] = None, home: Optional[str] = None, meta_path=None) -> List[str]:
    """Return kit import hooks on sys.meta_path, matched by defining file."""
    dirs = list(dirs) if dirs else kit_dirs(home)
    meta_path = sys.meta_path if meta_path is None else meta_path
    out = []
    for f in meta_path:
        file = finder_file(f)
        if file and _under(file, dirs):
            out.append(finder_words(f))
    return out


def interpreter_facts(environ: Optional[dict] = None) -> dict:
    environ = os.environ if environ is None else environ
    flags = {
        k: int(getattr(sys.flags, k))
        for k in ("isolated", "ignore_environment", "no_user_site", "no_site")
        if hasattr(sys.flags, k)
    }
    if hasattr(sys.flags, "safe_path"):
        flags["safe_path"] = int(sys.flags.safe_path)
    pp = [p for p in (environ.get("PYTHONPATH") or "").split(os.pathsep) if p]
    census = sorted(
        m for m in sys.modules if m.split(".")[0] in ("openfold3_ob0_opt", "opt_core", "openfold3", "torch")
    )
    return {
        "sys_flags": flags,
        "pythonpath_entries": pp,
        "meta_path": [finder_words(f) for f in sys.meta_path],
        "module_census": census,
    }


def openfold_cache(environ: Optional[dict] = None) -> dict:
    """Return the OpenFold cache directory and any user runner.yml in it.

    The default `~/.openfold3` follows upstream's entry_points/parameters.py:26.
    """
    environ = os.environ if environ is None else environ
    d = environ.get("OPENFOLD_CACHE") or os.path.join(os.path.expanduser("~"), ".openfold3")
    yml = os.path.join(d, USER_RUNNER_YML)
    return {
        "dir": d,
        "from_env": bool(environ.get("OPENFOLD_CACHE")),
        "user_runner_yml": yml if os.path.isfile(yml) else None,
    }


def env_proof(
    prefixes: List[str],
    dirs: Optional[List[str]] = None,
    environ: Optional[dict] = None,
    home: Optional[str] = None,
    det_exception: Optional[dict] = None,
) -> dict:
    """Check the environment of the upstream process and return the results."""
    environ = os.environ if environ is None else environ
    dirs = list(dirs or kit_dirs(home))
    proof = stock_proof.env_proof(
        env_absent=list(prefixes), kit_dirs=dirs, environ=_without_upstream(environ, home), det_exception=det_exception
    )
    allowed_core = stock_proof.CORE_ALLOWED_IN_STOCK + (DET_CORE_MODULES if det_exception else ())
    proof.update(
        {
            "must_be_absent_prefixes": list(prefixes),
            "kit_hooks_installed": kit_hooks_installed(dirs),
            "openfold3_loaded_before_proof": "openfold3" in sys.modules,
            "core_modules_loaded": stock_proof.core_modules_loaded(allowed=allowed_core),
            "core_modules_allowed": list(allowed_core),
            "upstream_reads_present": {k: environ[k] for k in upstream_reads(home) if k in environ},
            "reads_present": {k: environ.get(k) for k in reads(home) if environ.get(k) is not None},
            "openfold_cache": openfold_cache(environ),
            "interpreter": interpreter_facts(environ),
        }
    )
    if det_exception is None and proof["torch_loaded_before_proof"]:
        pass
    proof["ok"] = bool(proof["ok"]) and not (
        proof["kit_hooks_installed"] or proof["openfold3_loaded_before_proof"] or proof["core_modules_loaded"]
    )
    return proof


def after_call(dirs: List[str], det_exception: Optional[dict] = None, upstream_fix: bool = False) -> dict:
    """Check for kit modules, kit hooks or opt_core modules loaded during the upstream call."""
    rec = stock_proof.after_call_check(dirs, (), det_exception=det_exception)
    allowed_core = (
        stock_proof.CORE_ALLOWED_IN_STOCK
        + (DET_CORE_MODULES if det_exception else ())
        + ((stock_proof.UPSTREAM_FIX_MODULE,) if upstream_fix else ())
    )
    rec["kit_hooks_installed_after"] = kit_hooks_installed(dirs)
    rec["core_modules_loaded_after"] = stock_proof.core_modules_loaded(allowed=allowed_core)
    rec["after_ok"] = bool(rec["after_ok"]) and not (
        rec["kit_hooks_installed_after"] or rec["core_modules_loaded_after"]
    )
    return rec
