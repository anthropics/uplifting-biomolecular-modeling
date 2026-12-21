"""Enable caliby_opt when `caliby` is first imported, if CALIBY_OPT is set and not `off`."""

import os
import sys

ENV, ENV_VARIANT = "CALIBY_OPT", "CALIBY_VARIANT"
EXIT_NOT_ACTIVE = 3  # Same as report.EXIT_NOT_ACTIVE, restated to avoid imports at startup.
TRIGGERS = ("caliby",)
MODES = ("exact", "fast", "off")  # Same as modes.MODES.


class Finder:
    def __init__(self, mode):
        self.at_start = mode
        self.fired = None

    @property
    def mode(self):  # A script or notebook may set the variable itself, until it imports caliby.
        return os.environ.get(ENV, self.at_start).strip().lower()

    @property
    def armed(self):  # Other kits' off mode reads this too.
        return not self.fired and self.mode not in ("", "off")

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("caliby.") and self.armed and "caliby_opt.activate" not in sys.modules:
            self.fired = fullname
            sys.stderr.write(f"\n[caliby-opt] WARNING: {ENV} was set after caliby was imported, so it is ignored.\n")
        if fullname not in TRIGGERS or not self.armed:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            # Activate before the package body runs, because that body imports caliby.api, which the kit replaces.
            self._fire(module.__name__)
            _orig(module)

        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        if self.at_start in ("", "off"):
            import caliby_opt

            # Here a refusal raises, since exiting would end a notebook's kernel. The next import tries again.
            if caliby_opt.status().get("would_refuse") is not False:
                caliby_opt.enable(self.mode, trigger=trigger)
            self.fired = trigger
            return
        self.fired = trigger  # Set this here rather than in find_spec, which can run without an import.
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        from .stack import TAG, core_gate

        # Validate the mode here, not at startup, so processes that never import caliby are unaffected.
        if self.mode not in MODES:
            sys.stderr.write(
                f"[{TAG}] NOT ACTIVE: unknown {ENV}={self.mode!r} (expected {'|'.join(MODES)}); "
                f"exit {EXIT_NOT_ACTIVE}\n"
            )
            _leave(EXIT_NOT_ACTIVE)
        try:  # Check the opt_core version before importing any of it.
            core_gate()
        except SystemExit as x:
            _leave(x.code)
        import caliby_opt

        if caliby_opt.status().get("would_refuse") is False:
            return
        variant = (os.environ.get(ENV_VARIANT) or "").strip().lower() or None
        try:
            caliby_opt.enable(self.mode, variant, strict=True, trigger=trigger)
        except caliby_opt.ActivationError:
            _leave(EXIT_NOT_ACTIVE)


def _leave(code) -> None:
    """Flush output and hard-exit, since a caller could catch SystemExit and continue unoptimized."""
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code if isinstance(code, int) else EXIT_NOT_ACTIVE)


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
