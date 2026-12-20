"""Import opt_core from the environment or the path pinned in pyproject.toml."""

import importlib
import importlib.util
import os
import sys

PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
_STATE = {"origin": None}


class CoreError(ImportError):
    """Raised when opt_core cannot be imported from the environment or the pinned path."""


def pin_path() -> str:
    import tomllib

    with open(PYPROJECT, "rb") as fh:
        table = tomllib.load(fh).get("tool", {}).get("opt_core", {})
    if not table.get("path"):
        raise CoreError(f"{PYPROJECT}: [tool.opt_core] is missing path")
    return os.path.normpath(os.path.join(os.path.dirname(PYPROJECT), table["path"]))


MIN_CORE = "0.5.10.4"  # Version shown in the error message for missing modules.
REQUIRED = (  # opt_core modules that must be present at startup.
    "opt_core", "opt_core.gates", "opt_core.report", "opt_core.home", "opt_core.kernels", "opt_core.process",
    "opt_core.jit_cache", "opt_core.modes", "opt_core.stock_proof", "opt_core.attn.size_gate", "opt_core.mem",
    "opt_core.mem.mode", "opt_core.mem.compose", "opt_core.mem.record", "opt_core.mem.torch_alloc",
    "opt_core.mem.registry", "opt_core.mem.patchset", "opt_core.mem.chunk", "opt_core.mem.offload", "opt_core.autoload",
    "opt_core.changes", "opt_core.mem.ngpu", "opt_core.mem.rowpair", "opt_core.mem.rowpair.launch",
    "opt_core.attn.pair_fused", "opt_core.kernels.transition", "opt_core.oom", "opt_core.attn.sdpa_bias",
    "opt_core.lost",
)


class ProducersMissing(CoreError):
    """Raised when opt_core is missing or lacks modules that this package loads."""


def pin_version() -> str:
    import tomllib

    with open(PYPROJECT, "rb") as fh:
        return str(tomllib.load(fh).get("tool", {}).get("opt_core", {}).get("version") or "?")


def missing_producers() -> list:
    """Return the missing REQUIRED modules, or ["opt_core"] if opt_core cannot be imported."""
    import importlib.util

    try:
        _import()
    except (ImportError, OSError):
        return ["opt_core"]
    missing = []
    for name in REQUIRED[1:]:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            # find_spec raises instead of returning None when a parent package is missing.
            missing.append(name)
    return missing


def producers_reason(missing) -> str:
    try:
        pinned = pin_version()
    except Exception:  # noqa: BLE001
        pinned = "?"
    if list(missing) == ["opt_core"]:
        head = "core_missing:opt_core"
        why = f"opt_core is not importable on {sys.executable}"
    else:
        head = "producer_missing:" + ",".join(missing)
        why = f"the installed opt_core is missing {len(missing)} module(s) that this package needs"
    return (
        f"{head} ({why}). This package requires opt_core >= {MIN_CORE} (required version in [tool.opt_core]: "
        f"{pinned}). Install it in this Python environment with pip install -e <checkout>/common/opt_core"
    )


def require() -> None:
    missing = missing_producers()
    if missing:
        raise ProducersMissing(producers_reason(missing))


def _import():
    try:
        mod = importlib.import_module("opt_core")
        _STATE["origin"] = _STATE["origin"] or "installed"
        return mod
    except ImportError:
        pass
    root = pin_path()
    if not os.path.isdir(os.path.join(root, "opt_core")):
        raise CoreError(
            f"opt_core is not installed for {sys.executable}, and no opt_core/ package was found in {root}. Run pip "
            f"install -e {root}"
        )
    if root not in sys.path:
        sys.path.append(root)
    mod = importlib.import_module("opt_core")
    _STATE["origin"] = "pin_path"
    return mod


def load(name: str):
    _import()
    return importlib.import_module(f"opt_core.{name}")


def origin():
    return _STATE["origin"]


def not_active_reason(exc: BaseException) -> str:
    if isinstance(exc, ProducersMissing):
        return f"reason={exc}"
    if isinstance(exc, ImportError):
        name = getattr(exc, "name", None) or ""
        if isinstance(exc, CoreError) or name.startswith("opt_core") or "opt_core" in str(exc):
            return f"reason=core_missing:{name or 'opt_core'} ({exc})"
        return f"reason=import_error:{name or 'unknown'} ({exc})"
    return f"reason=activation_error:{type(exc).__name__} ({exc})"


NOT_ACTIVE_PREFIX = "[rosettafold3-opt] NOT ACTIVE:"
EXIT_NOT_ACTIVE = 3


def require_or_exit() -> None:
    """Exit with status 3 and print the reason if required modules are missing."""
    try:
        require()
    except CoreError as e:
        sys.stderr.write(f"{NOT_ACTIVE_PREFIX} {not_active_reason(e)}\n")
        sys.stderr.flush()
        raise SystemExit(EXIT_NOT_ACTIVE) from None


def expose_pin_path() -> bool:
    """Append the pinned opt_core path to sys.path if opt_core is not importable."""
    try:
        if importlib.util.find_spec("opt_core") is not None:
            return False
        root = pin_path()
    except Exception:  # noqa: BLE001
        return False
    if os.path.isdir(os.path.join(root, "opt_core")) and root not in sys.path:
        sys.path.append(root)
        return True
    return False


expose_pin_path()
