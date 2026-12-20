"""Enable flashzoi_opt when `borzoi_pytorch` is first imported, if FLASHZOI_OPT=exact.

Exits with code 3 if the mode is unknown or enable() raises ActivationError.
"""

import os
import sys

ENV = "FLASHZOI_OPT"
TRIGGERS = ("borzoi_pytorch",)
MODES = ("off", "exact")


class Finder:
    """Meta-path finder that runs enable() after the trigger package loads."""

    def __init__(self, mode, refuse=None):
        self.mode = mode
        self.refuse = refuse
        self.armed = True
        self.fired = None

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname not in TRIGGERS:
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
        # Keep the hook installed until exec_module(), since importlib.util.find_spec() calls this without importing.
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            self._fire(module.__name__)

        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        self.armed, self.fired = False, trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        if self.refuse:
            sys.stderr.write(f"[flashzoi-opt] NOT ACTIVE: {self.refuse}\n")
            # Use os._exit, since the importer could swallow a SystemExit.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        import flashzoi_opt

        try:
            flashzoi_opt.enable(self.mode, strict=True, trigger=trigger)
        except flashzoi_opt.ActivationError:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    refuse = None
    if mode not in MODES:
        refuse = f"unknown {ENV}={mode!r} (expected {'|'.join(MODES)})"
        sys.stderr.write(f"[flashzoi-opt] NOT ACTIVE: {refuse}\n")
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode, refuse=refuse)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
