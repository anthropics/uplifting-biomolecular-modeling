"""Interface to the ChromBPNet `pred_bw` optimizations.

The optimizations run in a child process started by `chrombpnet-opt` or `CHROMBPNET_OPT=fast
chrombpnet pred_bw`. `enable()` only resolves and reports the mode.
"""

__version__ = "0.2.0"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest", "det", "report"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(mode: str, det: bool = False, *, strict: bool = False, trigger: str = None) -> dict:
    """Resolve `mode` for this machine and return the activation report."""
    from . import stack

    return stack.activate(mode, det=det, strict=strict, trigger=trigger)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # Load submodules lazily, since a .pth file imports this package at every interpreter start.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in ("registry", "modes", "stack", "manifest", "det", "report", "warm", "cli", "_autoload"):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
