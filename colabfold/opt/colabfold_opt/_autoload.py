"""Hook `colabfold.batch.run` on import when COLABFOLD_OPT selects a mode other than `off`.

Loaded at startup by a .pth file, so it defers other imports and repeats constants defined in
other modules.
"""

import os
import sys

if "colabfold_opt" in getattr(sys, "orig_argv", ()):
    import runpy  # noqa: F401  Import this before `python -m` adds the current directory to the path.

ENV = "COLABFOLD_OPT"
ENV_NAMES = (
    ENV, ENV + "_DATA_DIR", ENV + "_HOME", ENV + "_KIT", ENV + "_LAUNCH_ID", ENV + "_WORK_DIR", ENV + "_JIT_ROOT",
    ENV + "_N_GPU",
)
LEVERS_OFF_ENV = "MODEL_OPT_LEVERS_OFF"
PREFIX = "[colabfold-opt]"
TAG = PREFIX[1:-1]
EXIT_NOT_ACTIVE = 3
TRIGGERS = ("colabfold.batch",)


def gate_core() -> dict:
    """Exit unless the installed opt_core meets the minimum version in pyproject.toml."""
    from ._core_gate import gate

    return gate(os.path.abspath(__file__), tag=TAG)


def core_missing(e: BaseException) -> int:
    sys.stderr.write(
        f"{PREFIX} NOT ACTIVE: core_missing:{getattr(e, 'name', None) or e} (a required module could not be imported. "
        "From the top-level folder, run: pip install -e common/opt_core -e colabfold/opt)\n"
    )
    sys.stderr.flush()
    return EXIT_NOT_ACTIVE


def undeclared(environ=None):
    """Return the names of COLABFOLD_OPT* environment variables that the kit does not read."""
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k.startswith(ENV) and k not in ENV_NAMES)


class Finder:
    def __init__(self, mode, undeclared_names=(), levers_off=""):
        self.mode = mode
        self.undeclared_names = tuple(undeclared_names)
        self.levers_off = levers_off
        self.fired = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (*TRIGGERS, "colabfold.colabfold") or self.fired:
            return None
        try:
            sys.meta_path.remove(self)
            import importlib.util

            spec = importlib.util.find_spec(fullname)
        finally:
            if self not in sys.meta_path and not self.fired:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        orig_exec = loader.exec_module
        # Also run the version and server checks for code that imports only `colabfold.colabfold`.
        if fullname not in TRIGGERS:
            loader.exec_module = lambda module: (
                orig_exec(module),
                gate_core(),
                importlib.import_module("colabfold_opt.stack").gate_servers(self.mode or "off"),
            )
            return spec

        def exec_module(module):
            vars(loader).pop("get_code", None)
            orig_exec(module)
            self._fire(module)

        loader.exec_module = exec_module
        # Make `python -m` import the module, so the hook runs.
        loader.get_code = lambda name: compile(
            f"import {name}\nif __name__ == '__main__': {name}.main()", "<python -m>", "exec"
        )
        return spec

    def _fire(self, module):
        self.fired = module.__name__
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        gate_core()  # Check the opt_core version before importing it.
        try:
            from colabfold_opt import modes as _modes, report as _report, stack as _stack
        except ImportError as e:
            sys.exit(core_missing(e))
        if self.undeclared_names:
            _report.emit(
                _report.NOT_ACTIVE_FMT.format(
                    prefix=_report.PREFIX,
                    reason=(
                        f"unknown environment variable(s) {', '.join(self.undeclared_names)} (valid "
                        f"names: {', '.join(ENV_NAMES)})"
                    ),
                )
            )
            sys.exit(_report.EXIT_NOT_ACTIVE)
        if self.levers_off:
            _report.emit(
                _report.NOT_ACTIVE_FMT.format(
                    prefix=_report.PREFIX,
                    reason=(
                        f"{LEVERS_OFF_ENV}={self.levers_off}: {ENV} is {self.mode or 'unset'}, so there are no "
                        f"optimizations to turn off. Unset {LEVERS_OFF_ENV}"
                    ),
                )
            )
            sys.exit(_report.EXIT_NOT_ACTIVE)
        try:
            _modes.resolve(self.mode)
        except _modes.UnsupportedMode as e:
            _report.emit(_report.NOT_ACTIVE_FMT.format(prefix=_report.PREFIX, reason=e))
            sys.exit(_report.EXIT_NOT_ACTIVE)
        _stack.hook_run(self.mode, strict=True, trigger=module.__name__, module=module)


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    bad = undeclared(environ)
    off = not mode or mode == "off"
    levers_off = (environ.get(LEVERS_OFF_ENV) or "").replace(" ", "").strip(",") if off else ""
    if off and not bad and not levers_off:
        return None
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode, bad, levers_off)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
