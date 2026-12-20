"""ProteinMPNN inference optimizations, with modes `off` and `exact`.

Keep imports inside functions so the opt_core version check runs before any opt_core import.
"""

from __future__ import annotations

__version__ = "0.4.2"
TAG = "proteinmpnn-opt"  # Log line prefix, also passed to the opt_core version check.


class ActivationError(RuntimeError):
    """Raised when a mode cannot be activated in this process."""


def core_gate() -> dict:
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def enable(mode: str | None = None, variant: str | None = None) -> dict:
    core_gate()
    from . import stack

    return stack.enable(mode, variant)


def status() -> dict:
    core_gate()
    from . import stack

    return stack.status()


__all__ = ["__version__", "TAG", "ActivationError", "core_gate", "enable", "status"]
