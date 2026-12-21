"""Entry point for the Flashzoi (borzoi-pytorch) inference optimizations."""

__version__ = "0.1.1"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest", "settings"]


class ActivationError(RuntimeError):
    """Raised when `enable(strict=True)` fails."""


def enable(mode: str = None, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report.

    Once a mode is set, even `off`, later calls in the same process can't change it.
    """
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # Load submodules lazily so that `import flashzoi_opt` imports nothing else.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "registry", "modes", "stack", "manifest", "settings", "inputs", "outputs", "report", "weights", "det",
        "cli", "warm", "_autoload", "loop", "multi",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
