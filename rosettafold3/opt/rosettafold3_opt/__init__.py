"""Entry point for RoseTTAFold3 inference optimizations."""

__version__ = "0.2.12.0"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "tree", "manifest", "settings"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(mode: str, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report.

    Call before rf3.graph_flags is imported.
    """
    from . import _core
    from ._core_gate import gate

    gate(__file__)  # Check the pinned opt_core version before importing any opt_core module.
    _core.require_or_exit()
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # A .pth file imports this package at interpreter startup, so load submodules lazily.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "tree", "manifest", "settings", "inputs", "report", "stock_fold", "install",
        "warm", "fold", "_autoload",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
