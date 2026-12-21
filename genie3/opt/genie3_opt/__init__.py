"""Public interface to the Genie 3 inference optimizations.

    import genie3_opt
    genie3_opt.run_design("experiment.yaml", "out/", mode="exact")

enable() only sets the mode for run_design(), and does not speed up upstream code that you run directly.
"""

from __future__ import annotations

__version__ = "0.8.4"
__all__ = ["enable", "status", "run_design", "check", "ActivationError", "__version__"]


class ActivationError(RuntimeError):
    """Raised by enable(strict=True) when a mode cannot be activated."""


def enable(mode=None, *, strict=False, dry_run=False):
    """Validate and record `mode`, then return the activation report."""
    from ._core import core_gate

    core_gate()
    from . import stack

    return stack.activate(mode, dry_run=dry_run, strict=strict, trigger="enable()")


def status():
    from . import stack

    return stack.status()


def check(mode=None):
    from ._core import core_gate

    core_gate()
    from . import stack

    return stack.activate(mode, dry_run=True, trigger="check()")


def run_design(request_path, out_dir, mode=None, **kw):
    """Run a design request and return (exit_code, manifest)."""
    from ._core import core_gate

    core_gate()
    from . import design

    return design.run(request_path, out_dir, mode, **kw)
