"""Optimized Proteina-Complexa binder generation with modes `off`, `exact`, `fast` and `big`.

Keep this file's imports lazy so that the opt_core version check runs first.
"""

from __future__ import annotations

__version__ = "0.3.1"
TAG = "complexa-opt"


class ActivationError(RuntimeError):
    """Raised when a mode is unknown, unsupported, or fails a check."""


def enable(mode=None, *, strict: bool = True, trigger=None) -> dict:
    from .activate import enable as _enable

    return _enable(mode, strict=strict, trigger=trigger)


def core_gate() -> dict:
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


__all__ = ["__version__", "TAG", "ActivationError", "core_gate", "enable"]
