"""Import hook that enables the mode named by CHAI1_OPT after chai_lab.chai1 loads.

This runs at interpreter startup, so keep imports minimal. `MODES` must match modes.KIT_MODE_NAMES.
"""

import os
import sys

# Python before 3.11 ignores PYTHONSAFEPATH, so remove the working directory from sys.path once it is added.
if (
    sys.version_info < (3, 11)
    and os.environ.get("PYTHONSAFEPATH")
    and sys.argv[0] in ("-m", "-c")
    and not sys.flags.isolated
    and os.getcwd() not in sys.path
):
    sys.setprofile(lambda *_, added=("", os.getcwd()): sys.path[0] in added and (sys.setprofile(None), sys.path.pop(0)))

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
        if os.path.isfile("chai_lab/__init__.py"):
            sys.stderr.write(
                "[chai1-opt] WARNING: this run uses the installed chai_lab, which may not be ./chai_lab. "
                "To use that copy, rerun with '.' in PYTHONPATH\n"
            )

ENV = "CHAI1_OPT"
TRIGGERS = ("chai_lab.chai1",)
MODES = ("exact", "fast", "big")
EXIT_NOT_ACTIVE = 3  # Must match cli.EXIT_NOT_ACTIVE.
DECLARED_ENV = (
    "CHAI1_OPT", "CHAI1_OPT_HOME", "CHAI1_OPT_KIT", "CHAI1_OPT_EAGER", "CHAI1_OPT_DSTEP", "CHAI1_OPT_WORKER",
    "CHAI1_OPT_ESM_MEMO_SCOPE", "CHAI1_OPT_STRICT_STACK", "CHAI1_OPT_ALLOW_PARTIAL", "CHAI1_OPT_AOTI_HOST_ISA",
)  # Must match stack.DECLARED_ENV.
# Must match big.GATE_WORDS.
DECLARED_BIG_ENV = (
    "CHAI1_BIG_MSA_CHUNK_MIN_N",
    "CHAI1_BIG_NOGRAPH_MIN_N",
    "CHAI1_BIG_TRUNK_CHUNK_MIN_N",
    "CHAI1_BIG_OPM_CHUNK_MIN_N",
    "CHAI1_BIG_HOIST2_MAX_N",
)
BIG_PREFIX = "CHAI1_BIG_"


def undeclared(environ) -> list:
    """Return CHAI1_OPT* and CHAI1_BIG_* variables that this package does not declare."""
    return sorted(
        k
        for k in environ
        if (k.startswith(DECLARED_ENV[0]) and k not in DECLARED_ENV)
        or (k.startswith(BIG_PREFIX) and k not in DECLARED_BIG_ENV)
    )


class Finder:
    def __init__(self, mode):
        self.mode = mode
        self.fired = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TRIGGERS or self.fired:
            return None
        try:
            sys.meta_path.remove(self)  # Let the real finders resolve the spec.
            import importlib.util

            spec = importlib.util.find_spec(fullname)
        finally:
            if self not in sys.meta_path and not self.fired:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        if getattr(loader, "_chai1_opt_hooked", False):
            return spec
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            if not self.fired:
                self._fire(module.__name__)

        loader.exec_module = exec_module
        loader._chai1_opt_hooked = True
        return spec

    def _fire(self, trigger):
        self.fired = trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        try:
            from chai1_opt import _core

            _core.entry_gate()  # Exit if opt_core is missing or out of date.
            import chai1_opt
            from chai1_opt import det as _det
        except ImportError as e:
            sys.stderr.write(f"[chai1-opt] NOT ACTIVE: reason=core_missing:{getattr(e, 'name', None) or e} ({e})\n")
            sys.stderr.flush()
            sys.exit(EXIT_NOT_ACTIVE)
        try:
            lv = _det.level_from_env()
            allow_partial = chai1_opt.stack.allow_partial_from_env()
        except ValueError as e:
            sys.stderr.write(f"[chai1-opt] NOT ACTIVE: {e}\n")
            sys.stderr.flush()
            sys.exit(EXIT_NOT_ACTIVE)
        try:
            chai1_opt.enable(self.mode, strict=True, trigger=trigger, det=lv, allow_partial=allow_partial)
        except chai1_opt.ActivationError:
            sys.exit(EXIT_NOT_ACTIVE)
        except ImportError as e:
            sys.stderr.write(f"[chai1-opt] NOT ACTIVE: reason=core_missing:{getattr(e, 'name', None) or e} ({e})\n")
            sys.stderr.flush()
            sys.exit(EXIT_NOT_ACTIVE)


def install(environ=None):
    environ = os.environ if environ is None else environ
    bad = undeclared(environ)
    if bad:
        sys.stderr.write(
            f"[chai1-opt] NOT ACTIVE: unknown variable(s) {', '.join(bad)} (supported: "
            f"{', '.join(DECLARED_ENV + DECLARED_BIG_ENV)})\n"
        )
        sys.stderr.flush()
        sys.exit(EXIT_NOT_ACTIVE)
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    if mode not in MODES:
        sys.stderr.write(f"[chai1-opt] NOT ACTIVE: unknown {ENV}={mode!r} (expected {'|'.join(MODES)}|off)\n")
        sys.stderr.flush()
        sys.exit(EXIT_NOT_ACTIVE)  # Exit rather than silently run without the optimizations.
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


try:  # Install the server check even when CHAI1_OPT is unset or `off`.
    from . import _core, _servers

    _core.ensure_importable(), _servers.gate()
except ImportError:  # If opt_core is missing, a selected mode fails later.
    pass
try:
    install()
except SystemExit as _e:  # site.py would turn SystemExit from a .pth file into exit 1.
    sys.stderr.flush()
    os._exit(_e.code if isinstance(_e.code, int) else EXIT_NOT_ACTIVE)
