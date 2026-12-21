"""Inference optimizations for GPN-Star, with one mode, `exact`.

Levers (all eight, always; `gpnstar_opt.accel`): `devconst` (phylogenetic constants resident on the
GPU), `constcache` (per-shape
constants computed once), `srcgather` (device-side species gather), `unifiedkv` + `dedup` (the
column cross-attention's clade K/V
projected once per layer over the distinct alignment rows), `colattn` (that attention run as the
same op sequence on operands built
once in the layout its matmuls read), `fusedattn` (the same attention read straight from the
distinct rows in cuBLAS's own summation order where
the batch shape's first forward proves it equal) and `graph` (small batch shapes replayed from one
whole-forward CUDA graph per shape).
"""

__version__ = "0.2.0"
__all__ = ["enable", "disable", "apply", "check", "status", "ActivationError", "PREFIX", "__version__"]

from ._core_gate import gate as _gate
from ._names import MODE as _MODE, TAG as _TAG

PREFIX = f"[{_TAG}]"


class ActivationError(RuntimeError):
    """Raised when the requested mode cannot be activated."""


def _stack():
    _gate(__file__, _TAG)
    from . import stack

    stack.ActivationError = ActivationError
    return stack


def _mode(mode) -> None:
    w = _MODE if mode is None or not str(mode).strip() else str(mode).strip().lower()
    if w != _MODE:
        raise ActivationError(f"unknown mode {w!r}: gpnstar_opt has only one mode, {_MODE}")


def enable(mode: str = None, *, strict: bool = False, trigger: str = None) -> dict:
    """Optimize models that upstream's inference wrappers build after this call, once on the GPU."""
    try:
        _mode(mode)
    except ActivationError as e:
        from . import report

        report.emit(report.not_active_line(str(e)))
        if strict:
            raise
        return {"active": False, "reason": str(e)}
    return _stack().activate(strict=strict, trigger=trigger, arm=True)


def apply(model, mode: str = None) -> dict:
    """Optimize a GPN-Star model in place.

    The model must already be on the GPU.
    """
    _mode(mode)
    stack = _stack()
    rep = stack.activate(strict=True, arm=False)
    return stack.apply(model, rep=rep)


def disable() -> dict:
    return _stack().disable()


def status() -> dict:
    return _stack().status()


def check(mode: str = None) -> dict:
    """Report whether the kit can be enabled, without enabling it."""
    _mode(mode)
    return _stack().activate(dry_run=True)


def __getattr__(name):  # Import submodules lazily, since a .pth file imports this package at startup.
    if name in ("registry", "stack", "report", "weights", "_autoload"):
        import importlib

        _gate(__file__, _TAG)
        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
