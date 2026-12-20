"""Enable the BOLTZGEN_OPT mode on the first import of `boltzgen`.

Loaded at startup by `boltzgen_opt_autoload.pth`.
"""

import os
import sys

from . import TAG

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
        if os.path.isfile("boltzgen/__init__.py"):
            sys.stderr.write(
                "[boltzgen-opt] WARNING: this run uses the installed boltzgen, which may not be ./boltzgen\n"
            )

ENV = "BOLTZGEN_OPT"
TRIGGER = "boltzgen"
SITECUSTOMIZE = "sitecustomize"
MODES = ("off", "exact", "fast", "big")  # Must match modes.MODES. Copied here to avoid imports at startup.
CPU_STEPS = ("analysis", "filtering")
STEP_ENV = "BOLTZGEN_PIPELINE_STEP"
EXIT_NOT_ACTIVE = 3  # Must match codes.EXIT_NOT_ACTIVE.
CORE_PACKAGE = "opt_core"
MP_CHILD_FLAG = "--multiprocessing-fork"


def _real_spec(finder, fullname, path, target):
    for other in sys.meta_path:
        if other is finder:
            continue
        try:
            spec = other.find_spec(fullname, path, target)
        except Exception:
            spec = None
        if spec is not None:
            return spec
    return None


class Finder:
    def __init__(self, mode):
        self.mode = mode
        self.armed = True
        self.fired = None
        self.in_sitecustomize = False

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed:
            return None
        if fullname == SITECUSTOMIZE and not self.in_sitecustomize:
            spec = _real_spec(self, fullname, path, target)
            if spec is None or spec.loader is None:
                return None
            spec.loader = _SiteLoader(spec.loader, self)
            return spec
        if fullname != TRIGGER or self.in_sitecustomize:
            return None
        spec = _real_spec(self, fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self)
        return spec

    def retire(self):
        self.armed = False
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


class _Loader:
    """Run the `boltzgen` package body, then enable the mode."""

    def __init__(self, inner, finder):
        self.inner = inner
        self.finder = finder

    def create_module(self, spec):
        return self.inner.create_module(spec) if hasattr(self.inner, "create_module") else None

    def exec_module(self, module):
        self.inner.exec_module(module)
        if not self.finder.armed:
            return
        self.finder.fired = module.__name__
        self.finder.retire()
        _activate(self.finder.mode)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _SiteLoader:
    """Enable the mode after `sitecustomize` if it imported `boltzgen`."""

    def __init__(self, inner, finder):
        self.inner = inner
        self.finder = finder

    def create_module(self, spec):
        return self.inner.create_module(spec) if hasattr(self.inner, "create_module") else None

    def exec_module(self, module):
        self.finder.in_sitecustomize = True
        try:
            self.inner.exec_module(module)
        finally:
            self.finder.in_sitecustomize = False
        if self.finder.armed and TRIGGER in sys.modules:
            self.finder.fired = SITECUSTOMIZE
            self.finder.retire()
            _activate(self.finder.mode, in_site=True)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _multiprocessing_child() -> bool:
    """Return True in a multiprocessing spawn worker or resource tracker."""
    argv = tuple(getattr(sys, "orig_argv", ()))
    return MP_CHILD_FLAG in argv or any(a.startswith("from multiprocessing.") for a in argv)


def _say(msg):
    sys.stderr.write(f"[{TAG}] NOT ACTIVE: {msg}\n")
    sys.stderr.flush()


def _note(msg):
    sys.stderr.write(f"[{TAG}] NOTE {msg}\n")
    sys.stderr.flush()


def _refuse(msg, in_site):
    _say(msg)
    if in_site:  # Inside `site`, exceptions are swallowed and sys.exit causes a fatal error.
        os._exit(EXIT_NOT_ACTIVE)
    sys.exit(EXIT_NOT_ACTIVE)


def _run_core_gate(in_site):
    import boltzgen_opt

    try:
        boltzgen_opt.core_gate()
    except SystemExit as x:
        if in_site:
            sys.stderr.flush()
            os._exit(x.code if isinstance(x.code, int) else EXIT_NOT_ACTIVE)
        raise


def _activate(mode, in_site=False):
    _run_core_gate(in_site)
    if mode not in MODES:
        _refuse(f"invalid {ENV}={mode!r}, expected one of {'|'.join(MODES)}", in_site)
    step = os.environ.get(STEP_ENV)
    if step in CPU_STEPS:
        if not _multiprocessing_child():
            _note(f"CPU step {step!r} runs the original BoltzGen code without optimizations.")
        return
    import boltzgen_opt

    try:
        boltzgen_opt.enable(mode, strict=True)
    except ImportError as e:
        # Catch ImportError first, since evaluating `boltzgen_opt.ActivationError` would import opt_core.
        if (getattr(e, "name", None) or "").split(".")[0] != CORE_PACKAGE and not in_site:
            raise
        _refuse(
            f"{e.name or CORE_PACKAGE} cannot be imported ({e}). This kit requires the shared opt_core library. "
            "Install it with: bash boltzgen/run.sh install (same as pip install -e common/opt_core -e "
            "boltzgen/opt)",
            in_site,
        )
    except (boltzgen_opt.ActivationError, ValueError) as e:
        _refuse(str(e), in_site)
    except Exception as e:  # noqa: BLE001
        # Inside `site` the error would be swallowed, leaving the step half-activated.
        if not in_site:
            raise
        _refuse(f"activation failed after sitecustomize ran: {type(e).__name__}: {e}", in_site)


ENV_KERNELS = "BOLTZGEN_OPT_KERNELS"  # Must match census.ENV_KERNELS.


def arm_census(in_site=False):
    """Count cuEquivariance kernel calls in GPU steps if BOLTZGEN_OPT_KERNELS is set."""
    text = os.environ.get(ENV_KERNELS)
    if not text or _multiprocessing_child() or os.environ.get(STEP_ENV) in CPU_STEPS:
        return None
    from . import census, print_fresh

    def refuse_early():
        from . import kernels

        refusal = kernels.refuse_if_absent()
        if refusal and "BG_TIMING_FILE" in os.environ:  # Set by design and warm, which rerun without the kernels.
            print_fresh(refusal)
            census.print_line()
            os._exit(EXIT_NOT_ACTIVE)

    try:
        return census.arm(text, early=True, on_early=refuse_early)
    except ValueError as e:
        print_fresh(f"[boltzgen-opt] {ENV_KERNELS}: {e}")
        return None


def install():
    arm_census(in_site=True)
    mode = os.environ.get(ENV)
    if not mode or mode == "off":
        return None
    if any(isinstance(f, Finder) for f in sys.meta_path):
        return None
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


install()
