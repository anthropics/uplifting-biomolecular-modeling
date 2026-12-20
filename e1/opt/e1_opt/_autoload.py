"""Enable e1_opt on first import of E1.predictor or E1.scorer if E1_OPT is set and not `off`.

Installed at startup by `e1_opt_autoload.pth`.
"""

import os
import sys

from ._names import ENV, ENV_VARIANT, ENV_DET

TRIGGERS = ("E1.predictor", "E1.scorer")


class Finder:
    def __init__(self, mode, on_fire=None, triggers=TRIGGERS):
        self.mode = mode
        self.on_fire = on_fire
        self.triggers = tuple(triggers)
        self.armed = True
        self.fired = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "E1.modeling" and self.on_fire is None:
            from . import stack

            stack.use_own_login()
            stack.use_own_kernel()
        if not self.armed or fullname not in self.triggers:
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
            armed, self.armed = self.armed, False  # Disarm at exec time, since find_spec may run without an import.
            try:
                _orig(module)
            except BaseException:
                self.armed = armed
                raise
            if armed:
                self._fire(module.__name__)

        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        self.fired = trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        if self.on_fire is not None:
            self.on_fire(trigger)
            return
        import e1_opt

        variant = (os.environ.get(ENV_VARIANT) or "").strip().lower() or None
        try:
            e1_opt.enable(self.mode, variant, strict=True, trigger=trigger)
        except e1_opt.ActivationError:
            sys.exit(3)


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    # Unknown modes are not checked here. e1_opt.enable() rejects them later.
    for f in sys.meta_path:
        if isinstance(f, Finder) and f.on_fire is None:
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    _export_recipe_env(environ)
    return f


def _die(code: int) -> None:
    """Exit immediately during interpreter startup."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _export_recipe_env(environ) -> None:
    """Export the environment variables for deterministic runs when E1_OPT_DET=1.

    This runs at interpreter start, before numpy or torch is imported.
    """
    if not (environ.get(ENV_DET) or "").strip():
        return
    from . import stack

    try:
        level = stack.det_level(environ)
    except stack.ActivationError as e:
        print(f"[e1-opt] NOT ACTIVE: {e}", flush=True)
        _die(3)
    if level != 1:
        return
    try:
        from . import det

        det.apply_env(stack.load_pins(), 1, environ)
    except Exception:  # noqa: BLE001
        return


FINDER = install()
