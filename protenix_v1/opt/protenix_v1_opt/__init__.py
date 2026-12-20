"""Interface to the Protenix v1 inference optimizations.

Call `enable(mode)` before any model is built, or set PROTENIX_V1_OPT=<mode> when running `protenix pred`.
"""

__version__ = "0.2.49"
__all__ = ["enable", "status", "MODES", "ActivationError", "modes", "kit", "stack", "det"]


class ActivationError(RuntimeError):
    """A requested mode could not be activated."""


def enable(
    mode: str,
    *,
    strict: bool = False,
    trigger: str = None,
    det: bool = False,
    allow_partial: bool = None,
    n_gpu: int = None,
) -> dict:
    """Activate `mode` in this process and return the activation report.

    Later calls return the current report without changing the mode.
    """
    _producers_gate()
    from . import stack

    return stack.activate(mode, strict=strict, trigger=trigger, det=det, allow_partial=allow_partial, n_gpu=n_gpu)


def status() -> dict:
    _producers_gate()
    from . import stack

    return stack.status()


def _producers_gate():
    import sys
    from ._core_gate import gate

    gate(__file__, tag="protenix-v1-opt")
    from ._producers import refuse_if_missing

    refuse_if_missing(exit=sys.exit)


def __getattr__(name):  # PEP 562 lazy attributes keep `import protenix_v1_opt` free of other imports.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in ("modes", "kit", "stack", "det", "report", "_autoload"):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
