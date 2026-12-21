"""Interface to the RFdiffusion3 inference optimizations.

    import rfdiffusion3_opt
    rfdiffusion3_opt.enable("exact")  # before rfd3.model.hoist is imported

Or set RFDIFFUSION3_OPT=exact when running `rfd3 design`.
"""

__version__ = "0.6.2"
__all__ = [
    "enable", "status", "MODES", "VARIANTS", "ActivationError", "modes", "registry", "stack", "manifest", "settings",
]


class ActivationError(RuntimeError):
    """Raised when `strict=True` and a mode cannot be activated."""


def enable(mode: str, *, strict: bool = False, trigger: str = None, hook: bool = True) -> dict:
    """Activate `mode` in this process and return the activation report.

    Call before `rfd3.model.hoist` is imported. A second, different mode is rejected.
    """
    from ._autoload import core_gate

    core_gate()  # Check the opt_core version before anything imports opt_core.
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger, hook=hook)


def status() -> dict:
    from ._autoload import core_gate

    core_gate()
    from . import stack

    return stack.status()


_LAZY = (
    "modes", "registry", "stack", "manifest", "settings", "install", "det", "report", "stock_design",
    "warm", "_autoload", "cli",
)
# These attributes import opt_core, so check its version before loading them.
_CORE_NAMES = ("MODES", "VARIANTS", "cli", "modes", "report", "stack", "warm")


def __getattr__(name):  # PEP 562 lazy attributes keep `import rfdiffusion3_opt` free of other imports.
    if name in _CORE_NAMES:
        from ._autoload import core_gate

        core_gate()
    if name in ("MODES", "VARIANTS"):
        from . import modes as _modes

        return getattr(_modes, name)
    if name in _LAZY:
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
