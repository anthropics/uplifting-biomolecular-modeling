"""Optimizations for AF2 initial-guess (dl_binder_design) inference."""

__version__ = "0.8.2"
TAG = "af2ig-opt"
__all__ = ["MODES", "ActivationError", "registry", "modes", "stack", "manifest", "det"]


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def __getattr__(name):
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "manifest", "det", "report", "stock_cli", "warm", "cli", "ccache", "programs",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
