"""Public interface to the PXDesign inference optimizations."""

__version__ = "0.7.2"
__all__ = [
    "enable", "status", "core_gate", "TAG", "MODES", "DEFAULT_MODE", "ActivationError", "registry", "modes",
    "stack", "manifest", "options",
]
TAG = "pxdesign-opt"


class ActivationError(RuntimeError):
    """Error for a requested mode that cannot be activated."""


def core_gate() -> dict:
    """Check the installed `opt_core` against the pinned version."""
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def enable(mode: str, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report.

    Call before any ProtenixDesign model is built. Once a mode is set, later calls in the same
    process cannot change it.
    """
    core_gate()
    from . import infer_loop, stack

    infer_loop.warn_of_failed_weights()
    return stack.activate(mode, strict=strict, trigger=trigger)


def status() -> dict:
    core_gate()
    from . import stack

    return stack.status()


CORE_FREE_ATTRS = ("registry", "options", "outputs", "infer_loop", "det", "warm", "_autoload", "stamps")
CORE_ATTRS = ("MODES", "DEFAULT_MODE", "modes", "stack", "manifest", "report", "stock_infer")


def __getattr__(name):
    # Load submodules lazily. A .pth file imports this package at interpreter startup, so keep this
    # module free of other imports.
    if name in CORE_ATTRS:
        core_gate()  # Check the `opt_core` version before importing any module that depends on it.
        if name in ("MODES", "DEFAULT_MODE"):
            from . import modes as _modes

            return getattr(_modes, name)
    if name in CORE_ATTRS or name in CORE_FREE_ATTRS:
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
