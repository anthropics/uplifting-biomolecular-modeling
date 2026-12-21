"""Enable OpenFold3 inference optimizations in the current process.

    import openfold3_opt
    openfold3_opt.enable("fast")
"""

__version__ = "0.8.20.1"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def _entry_gate(mode, strict):
    """Return None if opt_core is usable, else a failure report (or raise if `strict`)."""
    from ._autoload import TAG, core_refusal
    from ._core_gate import gate
    from ._core_gate import CoreGateRefused
    import sys

    try:
        gate(__file__, tag=TAG)
        reason = core_refusal()
        if reason is None:
            return None
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: reason={reason}\n")
    except CoreGateRefused as e:
        reason = e.reason + (
            e.line.split("reason=" + e.reason, 1)[1].rstrip() if ("reason=" + e.reason) in e.line else ""
        )
    if strict:
        raise ActivationError(reason)
    return {"active": False, "mode": mode, "reason": reason, "package_version": __version__}


def enable(mode: str, *, strict: bool = False, trigger: str = None, n_tokens: int = None, n_gpu=None) -> dict:
    """Activate `mode` in this process and return the activation report.

    Call before importing the openfold3 modules that the optimizations patch.
    """
    # Modes other than `off` require opt_core, since it contains the public-server check.
    refusal = _entry_gate(mode, strict or mode != "off")  # Reject a missing or outdated opt_core.
    if refusal is not None:
        return refusal
    if mode != "off":
        warm_core_imports()
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger, n_tokens=n_tokens, n_gpu=n_gpu)


# Import torch first, since it loads CUDA libraries that cuEquivariance ops need.
WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def warm_core_imports(core=None):
    if core is None:
        try:
            import opt_core as core
        except ImportError:
            return None
    fn = getattr(core, "warm_imports", None)
    if fn is None:
        return None
    try:
        import torch  # noqa: F401  # Import torch before any cuEquivariance library.
    except ImportError:
        pass
    import inspect

    try:
        takes_libraries = "libraries" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_libraries = False
    return fn(libraries=WARM_LIBRARIES) if takes_libraries else fn()


def status() -> dict:
    refusal = _entry_gate(None, False)
    if refusal is not None:
        return refusal
    from . import stack

    return stack.status()


UPSTREAM_ISSUES_DIR = "upstream_issues"
UPSTREAM_ISSUES_MODULES = "openfold3_opt_upstream_issues"


def upstream_fix_registry(home: str):
    import glob
    import os
    from opt_core import upstream_fix

    reg = upstream_fix.Registry(where=f" (one file per issue under {UPSTREAM_ISSUES_DIR}/)")
    for path in sorted(glob.glob(os.path.join(home, UPSTREAM_ISSUES_DIR, "*_*.py"))):
        name = os.path.basename(path)
        fid = name.split("_", 1)[0]
        reg.register_file(
            fid,
            path,
            module_name=f"{UPSTREAM_ISSUES_MODULES}.{fid}",
            file=f"{UPSTREAM_ISSUES_DIR}/{name}",
            summary=name[len(fid) + 1 : -3],
            extra=lambda mod: {"consumes_templates": bool(getattr(mod, "CONSUMES_TEMPLATES", False))},
        )
    return reg


def __getattr__(name):  # Import submodules lazily, since the .pth file imports this package at startup.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "manifest", "report", "env", "hooks", "det", "inputs",
        "stock_pred", "warm", "_autoload",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
