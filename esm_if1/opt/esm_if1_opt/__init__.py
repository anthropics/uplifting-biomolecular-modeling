"""Optimizations for the ESM-IF1 inverse-folding model.

Submodules are imported lazily so that importing this package does not load `opt_core`.
"""

from __future__ import annotations

__version__ = "0.4.2"
TAG = "esm_if1-opt"


class ActivationError(RuntimeError):
    """Raised when a mode is unknown or cannot run in this process."""


def core_gate() -> dict:
    """Exit unless the installed `opt_core` meets this kit's minimum version.

    Call this before importing modules that use `opt_core`.
    """
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def enable(mode: str | None = None) -> dict:
    core_gate()
    from . import stack

    stack._REPORT = dict(
        stack.enable(mode),
        active=False,
        levers_applied=[],
        reason="only the 'esm_if1-opt design' command is sped up, not fair-esm's Python API",
    )
    return stack.status()


def status() -> dict:
    core_gate()
    from . import stack

    return stack.status()


__all__ = ["__version__", "TAG", "ActivationError", "core_gate", "enable", "status"]
