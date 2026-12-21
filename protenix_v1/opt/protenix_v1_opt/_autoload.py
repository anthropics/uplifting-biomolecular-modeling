"""Enable the mode in PROTENIX_V1_OPT when protenix.model or `runner` is first imported.

Until then, this module imports neither torch nor protenix. It is loaded at interpreter start by
`protenix_v1_opt_autoload.pth`.
"""

import os
import sys

# Keep the working directory off sys.path for `python -m` of this package or its `weights` module. Python adds it
# to sys.path after this hook runs, so a one-time profile callback removes it. Other modules follow their caller.
try:
    _module = sys.orig_argv[-len(sys.argv)].removeprefix("-m").removesuffix(".weights")
    if sys.argv[:1] == ["-m"] and _module == __package__:
        os.environ["PYTHONSAFEPATH"] = "1"  # For child processes.
        if not getattr(sys.flags, "safe_path", sys.flags.isolated) and os.getcwd() not in sys.path:
            sys.setprofile(lambda *_, cwd=os.getcwd(): sys.path[0] == cwd and (sys.setprofile(None), sys.path.pop(0)))
            if os.path.isfile("protenix/__init__.py"):
                sys.stderr.write(
                    "[protenix-v1-opt] WARNING: this run uses the installed protenix, which may not be ./protenix. "
                    "To use that copy, rerun with '.' in PYTHONPATH\n"
                )
except Exception:  # A script may have changed its arguments, and `server_gate` must still load.
    pass

ENV = "PROTENIX_V1_OPT"
ENV_DET = "PROTENIX_V1_OPT_DET"
ENV_ALLOW_PARTIAL = "PROTENIX_V1_OPT_ALLOW_PARTIAL"
# BIG_DECLARED must match big.GATE_SETTINGS. Any other PROTENIX_V1_BIG_* variable is rejected.
BIG_PREFIX = "PROTENIX_V1_BIG_"
BIG_DECLARED = ("PROTENIX_V1_BIG_SIZE_N_TOKEN", "PROTENIX_V1_BIG_TRIMUL_TORCH_TOKENS")
DECLARED = (
    ENV,
    ENV_DET,
    ENV_ALLOW_PARTIAL,
    "PROTENIX_V1_OPT_KIT",
    "PROTENIX_V1_OPT_N_GPU",
    "PROTENIX_V1_OPT_WEIGHTS_MEMO",
)  # Must match stack.PACKAGE_ENV.
TRIGGERS = ("runner", "protenix.model")
MODES = ("exact", "fast", "big", "off")
TAG = "protenix-v1-opt"
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE.


def _protenix_family(fullname, spec):
    """Accept `runner` only when a `protenix` package is next to it."""
    if fullname != "runner":
        return True
    origin = getattr(spec, "origin", None) or ""
    return os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(origin)), "protenix", "__init__.py"))


class Finder:
    def __init__(self, mode, det=False, allow_partial=False):
        self.mode = mode
        self.det = det
        self.allow_partial = allow_partial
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
        if spec is None or spec.loader is None or not _protenix_family(fullname, spec):
            return None
        # Enable when the module body runs, since find_spec can be called without importing the module.
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            self._fire(module.__name__)

        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        if self.fired is not None:  # Enable only once per process.
            return
        self.fired = trigger
        self.armed = False
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        from ._core_gate import gate

        gate(__file__, tag=TAG)
        from . import _producers

        _producers.refuse_if_missing(exit=sys.exit)
        from . import remote_msa

        why = remote_msa.check(os.environ, sys.argv[1:])
        if why:
            _refuse_process(f"[protenix-v1-opt] NOT ACTIVE: {why}", exit=sys.exit)
            return
        try:
            import protenix_v1_opt

            enable, refused = protenix_v1_opt.enable, protenix_v1_opt.ActivationError
            import protenix_v1_opt.stack  # noqa: F401
        except ImportError as e:
            missing = getattr(e, "name", None) or str(e)
            kind = "core_missing" if str(missing).split(".")[0] == "opt_core" else "import_error"
            _refuse_process(
                f"[protenix-v1-opt] NOT ACTIVE: reason={kind}:{missing} ({ENV}={self.mode} requires this module. "
                f"Install it with: pip install -e common/opt_core -e opt); exit {EXIT_NOT_ACTIVE}",
                exit=sys.exit,
            )
            return
        try:
            enable(self.mode, strict=True, trigger=trigger, det=self.det, allow_partial=self.allow_partial)
        except refused:
            sys.exit(EXIT_NOT_ACTIVE)


def _refuse_process(line, exit=os._exit):
    """Print `line` and exit.

    Defaults to os._exit because this can run during interpreter startup.
    """
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    exit(EXIT_NOT_ACTIVE)


def install(environ=None, exit=os._exit):
    """Install the finder for PROTENIX_V1_OPT, exiting on unknown variables or modes."""
    environ = os.environ if environ is None else environ
    undeclared = sorted(
        k
        for k in environ
        if (k.startswith(ENV if environ[k].strip().lower() in MODES else ENV + "_") and k not in DECLARED)
        or (k.startswith(BIG_PREFIX) and k not in BIG_DECLARED)
    )
    if undeclared:
        reads = DECLARED + (BIG_DECLARED if any(k.startswith(BIG_PREFIX) for k in undeclared) else ())
        _refuse_process(
            f"[protenix-v1-opt] NOT ACTIVE: undeclared environment variable(s) {','.join(undeclared)} (supported: "
            f"{', '.join(reads)}); exit {EXIT_NOT_ACTIVE}",
            exit,
        )
        return None
    mode = (environ.get(ENV) or "").strip().lower()
    if mode == "off":
        from . import fused_norm

        fused_norm.guard()
    if not mode or mode == "off":
        return None
    if mode not in MODES:
        _refuse_process(
            f"[protenix-v1-opt] NOT ACTIVE: unknown {ENV}={mode!r} (expected "
            f"exact|fast|big|off); exit {EXIT_NOT_ACTIVE}",
            exit,
        )
        return None
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(
        mode,
        det=(environ.get(ENV_DET) or "").strip() == "1",
        allow_partial=(environ.get(ENV_ALLOW_PARTIAL) or "").strip() == "1",
    )
    sys.meta_path.insert(0, f)
    return f


try:
    # Import in every mode so that upstream's own commands also load `server_gate`.
    from . import server_gate  # noqa: F401
except ImportError:  # opt_core is missing or too old.
    pass
else:
    # Remote MSA needs checking even when no mode is set.
    if (
        sys.argv
        and os.path.basename(sys.argv[0]) == "protenix"
        and os.environ.get("PROTENIX_REMOTE_MSA", "").strip() == "1"
    ):
        from . import remote_msa

        if _why := remote_msa.check(os.environ, sys.argv[1:]):
            _refuse_process(f"[protenix-v1-opt] NOT ACTIVE: {_why}")
FINDER = install()
