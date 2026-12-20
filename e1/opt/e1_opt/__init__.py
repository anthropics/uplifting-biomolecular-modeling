"""Public interface to the E1 inference optimizations."""

__version__ = "0.2.1"
__all__ = ["enable", "apply", "status", "check", "MODES", "ActivationError", "registry", "modes", "stack"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(mode: str, variant: str = None, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` for `variant` in this process and return the activation report."""
    from . import stack

    return stack.activate(mode, variant, strict=strict, trigger=trigger, arm=True)


def apply(model, variant: str = None, det: bool = None) -> dict:
    """Apply the optimizations, once per process, to an `E1ForMaskedLM` already on the GPU.

    Use this if you call the model directly, since `enable()` only covers `E1Predictor` and `E1Scorer`.
    """
    from . import stack

    rep = enable("exact", variant=variant, strict=True)
    rec = stack.apply_kit_once(model, rep["variant"], rep, det=det)
    return rec if rec is not None else (stack.status() or {}).get("applied")


def status() -> dict:
    from . import stack

    return stack.status()


def check(mode: str, variant: str = None) -> dict:
    from . import stack

    return stack.activate(mode, variant, dry_run=True)


def __getattr__(name):  # Import submodules lazily (PEP 562) so importing the package stays cheap.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "outputs", "report", "det", "stock_score", "kit_score",
        "warm", "cli", "_autoload",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
