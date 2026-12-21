"""Enable the ROSETTAFOLD3_OPT mode just before the `rf3` package first executes.

Loaded at interpreter start by rosettafold3_opt_autoload.pth.
"""

import os
import sys

# Keep the working directory off sys.path for `python -m` of this package or its `weights` module. Python adds it
# to sys.path after this hook runs, so a one-time profile callback removes it. Other modules follow their caller.
try:
    _module = sys.argv[0] == "-m" and sys.orig_argv[-len(sys.argv)].removeprefix("-m").removesuffix(".weights")
except (AttributeError, LookupError, TypeError):  # A script changed its arguments before it loaded this hook.
    _module = False
if _module == __package__:
    os.environ["PYTHONSAFEPATH"] = "1"  # For child processes.
    if not getattr(sys.flags, "safe_path", sys.flags.isolated) and os.getcwd() not in sys.path:
        sys.setprofile(lambda *_, cwd=os.getcwd(): sys.path[0] == cwd and (sys.setprofile(None), sys.path.pop(0)))
        for _name in ("rf3", "foundry"):
            if os.path.isfile(f"{_name}/__init__.py"):
                sys.stderr.write(
                    f"[rosettafold3-opt] WARNING: this run uses the installed {_name}, which may not be ./{_name}\n"
                )

ENV = "ROSETTAFOLD3_OPT"
TRIGGERS = ("rf3",)
MODES = ("off", "exact", "fast", "big")
# Must match stack.ENV_NAMES, which this module can't import at startup.
ENV_NAMES = (
    "ROSETTAFOLD3_OPT_STOCK_PYTHON",
    "ROSETTAFOLD3_OPT_PYTHON",
    "ROSETTAFOLD3_OPT_CKPT",
    "ROSETTAFOLD3_OPT_TALLY_FILE",
    "ROSETTAFOLD3_OPT_N_GPU",
    "ROSETTAFOLD3_OPT_DIGEST_DIR",
)


class Finder:
    def __init__(self, mode):
        self.mode = mode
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
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            if self.armed:
                self._fire(module.__name__)
            _orig(module)

        # Activate when rf3 executes, not on lookup, so a bare find_spec probe does not enable the mode.
        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        self.armed = False
        self.fired = trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        try:
            import rosettafold3_opt

            rosettafold3_opt.enable(self.mode, strict=True, trigger=trigger)
        except Exception as e:  # noqa: BLE001
            act = getattr(sys.modules.get("rosettafold3_opt"), "ActivationError", None)
            if act is None or not isinstance(e, act):
                from rosettafold3_opt import _core

                sys.stderr.write(f"{_core.NOT_ACTIVE_PREFIX} {_core.not_active_reason(e)}\n")
            _stop()


def _stop():
    sys.stderr.flush()
    os._exit(3)


BIG_PREFIX = "ROSETTAFOLD3_BIG_"
BIG_NAMES = ("ROSETTAFOLD3_BIG_ALLOW_PARTIAL",)


def undeclared(environ=None):
    """Return ROSETTAFOLD3_OPT_* and ROSETTAFOLD3_BIG_* variables that this kit does not read."""
    environ = os.environ if environ is None else environ
    return {
        k: environ[k]
        for k in sorted(environ)
        if (k.startswith(ENV + "_") and k not in ENV_NAMES) or (k.startswith(BIG_PREFIX) and k not in BIG_NAMES)
    }


def install(environ=None):
    environ = os.environ if environ is None else environ
    bad = undeclared(environ)
    if bad:
        sys.stderr.write(
            "[rosettafold3-opt] NOT ACTIVE: unknown ROSETTAFOLD3_OPT_* / ROSETTAFOLD3_BIG_* variables in the "
            f"environment (misspelled? supported: {', '.join(ENV_NAMES)}): "
            + ", ".join(f"{k}={v!r}" for k, v in bad.items())
            + "\n"
        )
        _stop()
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    if mode not in MODES:
        sys.stderr.write(f"[rosettafold3-opt] NOT ACTIVE: unknown {ENV}={mode!r} (expected {'|'.join(MODES)})\n")
        _stop()
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
