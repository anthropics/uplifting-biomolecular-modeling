"""Interface to the Protenix v2 inference optimizations."""

__version__ = "0.3.63"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest", "kits", "det"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def _refuse_without_core() -> None:
    """Exit unless a compatible version of `opt_core` is available.

    Call this before importing `opt_core` modules, since it may add `opt_core` to sys.path.
    """
    import sys
    from . import _core

    _core.gate()
    why = _core.producer_refusal()
    if why:
        sys.stderr.write(f"[protenix-opt] NOT ACTIVE: {why}\n")
        sys.stderr.flush()
        raise SystemExit(3)


def enable(mode: str, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report.

    Optimizations are applied at most once per process.
    """
    _refuse_without_core()
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger)


def status() -> dict:
    _refuse_without_core()
    from . import stack

    return stack.status()


def __getattr__(name):  # Lazy attributes keep `import protenix_opt` free of other imports.
    if name == "MODES":
        _refuse_without_core()
        from .modes import MODES

        return MODES
    if name in ("registry", "modes", "stack", "manifest", "kits", "det", "_autoload"):
        import importlib

        if name != "_autoload":
            _refuse_without_core()
        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
