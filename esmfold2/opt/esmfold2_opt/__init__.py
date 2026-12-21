"""Public interface to the ESMFold2 inference optimizations."""

__version__ = "0.3.27"
__all__ = ["enable", "status", "MODES", "VARIANTS", "ActivationError", "registry", "modes", "stack", "settings"]


class ActivationError(RuntimeError):
    """Raised when a mode cannot be activated."""


def enable(mode: str, variant: str = None, *, strict: bool = False, trigger: str = None, line: str = None) -> dict:
    """Activate `mode` for `variant` and return the activation report.

    Call before any ESMFold2Model is built. Once the optimizations are active, later calls cannot
    change the mode or variant.
    """
    from . import stack

    return stack.activate(mode, variant, strict=strict, trigger=trigger, line=line)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # Keep `import esmfold2_opt` free of other imports.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name == "VARIANTS":
        from .modes import VARIANTS

        return VARIANTS
    if name in ("registry", "modes", "stack", "settings", "inputs", "outputs", "report", "stock_fold", "_autoload"):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
