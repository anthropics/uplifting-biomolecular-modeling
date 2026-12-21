"""Entry points for the mosaic (Boltz-2 binder hallucination) optimization kit.

`tools/recipe.py` contains the notebook recipe's literals and calls.
"""

__version__ = "0.3.24"
__all__ = [
    "enable", "status", "core_gate", "MODES", "TAG", "ActivationError", "registry", "modes", "levers", "stack",
    "settings", "inputs", "recipe",
]
TAG = "mosaic-opt"


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def core_gate() -> dict:
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def enable(mode: str, *, cache_dir: str = None, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report."""
    core_gate()
    from . import stack

    return stack.activate(mode, cache_dir=cache_dir, strict=strict, trigger=trigger)


def status() -> dict:
    core_gate()
    from . import stack

    return stack.status()


CORE_BACKED = ("stack", "report", "det", "warm", "levers")
CORE_FREE = ("registry", "modes", "settings", "inputs", "outputs", "stock_design", "recipe", "_autoload")


def __getattr__(name):
    # Import submodules lazily, because the .pth file imports this package at every interpreter start.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in CORE_BACKED or name in CORE_FREE:
        if name in CORE_BACKED:
            core_gate()  # Exit with an error, not a traceback, if opt_core is missing or too old.
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
