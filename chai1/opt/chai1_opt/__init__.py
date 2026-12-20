"""Optimizations for Chai-1 inference.

Set `CHAI1_OPT=<mode>` to enable them when `chai_lab.chai1` is imported.
"""

__version__ = "0.4.33"

__all__ = ["enable", "status", "ActivationError", "__version__"]


class ActivationError(RuntimeError):
    """Raised when `enable(strict=True)` fails."""


def enable(
    mode: str, *, strict: bool = False, trigger: str = None, det: int = 0, allow_partial: bool = False, n_gpu=None
) -> dict:
    """Activate `mode` in this process and return the activation report.

    If `mode` is already active, return the existing report. The optimizations load at the first
    prediction. If loading fails, the original code runs with a warning, even with `strict=True`.
    With weights other than Chai Discovery's, the prediction raises instead.
    """
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger, det=det, allow_partial=allow_partial, n_gpu=n_gpu)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # Import submodules lazily, since a .pth file imports this package at interpreter startup.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "settings", "inputs", "outputs", "report", "det", "precision", "alloc", "hoist",
        "stock_fold", "driver", "warm", "cli", "ngpu", "big", "_autoload",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
