"""Public interface to the RFdiffusion-1 inference optimizations."""

__version__ = "0.7.3"
__all__ = ["enable", "status", "run_design", "MODES", "ActivationError", "__version__"]
_SUBMODULES = (
    "registry", "modes", "stack", "det", "manifest", "outputs", "report", "stock_cli", "warm", "_autoload", "cli",
)
_CORE_BOUND = ("stack", "warm")  # These submodules import opt_core, so __getattr__ checks the opt_core pin first.


class ActivationError(RuntimeError):
    """Raised when a requested mode cannot be activated."""


def enable(mode: str = None, overrides=None, *, strict: bool = False, trigger: str = None) -> dict:
    """Check and record `mode`, and return the activation report.

    The optimizations run in a subprocess started by run_design().
    """
    from ._core_gate import gate
    from .report import TAG

    gate(__file__, tag=TAG)  # Check the opt_core pin before anything imports opt_core.
    from . import stack

    stack.keep_weights(overrides)
    report = stack.activate(mode, overrides, strict=strict, trigger=trigger)
    if overrides is not None and report is stack.status():  # A rejected call doesn't change an active mode's settings.
        stack.ENABLED_SETTINGS[:] = map(str, overrides)
    return report


def status() -> dict:
    from ._core_gate import gate
    from .report import TAG

    gate(__file__, tag=TAG)
    from . import stack

    return stack.status()


def run_design(mode: str = None, overrides=None, **kw) -> dict:
    """Run the `design` subcommand and return its manifest dict."""
    from ._core_gate import gate
    from .report import TAG

    gate(__file__, tag=TAG)
    from . import design as _design, edits, fallback, schedules, stack
    from .modes import TARGET_KEYS

    if overrides is None and kw.get("cases"):
        # Use the settings given to enable(). A case with a prefix takes its target from them, so it must match them.
        overrides = list(stack.ENABLED_SETTINGS)
        if not any(case.get("prefix") for case in kw["cases"]):
            overrides = [o for o in overrides if o.lstrip("+").split("=")[0] not in TARGET_KEYS]
        elif not overrides or list(kw["cases"]) != [_design.case_from_overrides(overrides)]:
            raise _design.UsageError("instead of a case with a 'prefix', pass its Hydra overrides to run_design().")
    if kw.get("cases"):
        kw["apart"] = True
    if cache := schedules.override(overrides, dry_run=bool(kw.get("dry_run"))):
        overrides = [*(overrides or ()), *cache]
    if edits.need_stock(mode, edits.edited_in_run):
        with stack.mode_set_aside():
            return _design.run("off", overrides, **kw)[1]
    _rc, man = fallback.run(mode, overrides, **kw)
    return man


def __getattr__(name):  # Lazy attributes keep `import rfdiffusion1_opt` free of other imports.
    if name == "MODES":
        from .modes import MODES

        return MODES
    if name in _SUBMODULES:
        if name in _CORE_BOUND:
            from ._core_gate import gate
            from .report import TAG

            gate(__file__, tag=TAG)
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
