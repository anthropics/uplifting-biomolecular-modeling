"""Entry point that enables the OpenDDE inference optimizations.

The main optimizations apply only to runners built by `runner.batch_inference.get_default_runner`,
which `opendde pred` uses.
"""

__version__ = "0.2.72"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest"]
ENV_MODE = "OPENDDE_OPT"
MODES = ("off", "exact", "fast", "big")


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(mode: str, *, strict: bool = False, trigger: str = None) -> dict:
    """Activate `mode` in this process and return the activation report."""
    from ._core_gate import gate

    gate(__file__, "opendde-opt")  # Exit if opt_core is missing or too old.
    from ._producers import refusal

    r = refusal()
    if r:
        import sys

        sys.stderr.write(r + "\n")
        sys.stderr.flush()
        if strict:
            raise ActivationError(r)
        return {"active": False, "mode": mode, "reason": r.split(" NOT ACTIVE ", 1)[1], "exit_code": 3}
    from . import nostdin, stack

    nostdin.detach_kalign()  # Keep kalign from blocking on stdin, but leave the caller's stdin open.
    return stack.activate(mode, strict=strict, trigger=trigger)


def status() -> dict:
    from . import stack

    return stack.status()


def __getattr__(name):  # Load submodules lazily so that `import opendde_opt` imports nothing else.
    if name in (
        "registry", "modes", "stack", "manifest", "_autoload", "settings", "det", "inputs", "outputs", "warm", "cli",
        "report", "stock_pred",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
