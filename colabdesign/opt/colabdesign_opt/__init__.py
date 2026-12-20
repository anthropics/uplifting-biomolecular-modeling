"""Optimizations for the ColabDesign AF-Multimer design step.

Call `enable(mode)` before building any models.
"""

__version__ = "0.12.0"


TAG = "colabdesign-opt"


class ActivationError(RuntimeError):
    """Raised by `enable(strict=True)` when the mode cannot be activated."""


def enable(mode: str, *, strict: bool = False, trigger: str = None, route: str = "api") -> dict:
    """Activate `mode` in this process and return the activation report.

    Once a mode is active, later calls return its report and reject other modes.
    """
    from ._core_gate import gate

    gate(__file__, tag=TAG)  # Check the opt_core pin before anything imports opt_core.
    from . import report, stack

    try:
        rep = stack.activate(mode, route=route, strict=strict, trigger=trigger)
    except stack.ActivationError as e:
        raise ActivationError(str(e)) from e
    report.log(report.active_line(rep))
    return rep


def status() -> dict:
    from ._core_gate import gate

    gate(__file__, tag=TAG)
    from . import stack

    return stack.status()


def __getattr__(name):  # Import submodules lazily so that importing this package from a .pth file imports nothing else.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in (
        "modes", "registry", "stack", "report", "evidence", "settings", "inputs", "outputs", "driver", "units",
        "envproof", "launch", "levers", "nosub", "pallas", "cli", "_autoload",
    ):
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
