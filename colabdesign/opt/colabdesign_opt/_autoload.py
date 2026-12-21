"""Import hook that enables COLABDESIGN_OPT optimizations on first import of colabdesign.

Exits with code 3 if the mode cannot be activated.
"""

import os
import sys

ENV = "COLABDESIGN_OPT"  # Must match modes.ENV. Duplicated so nothing else is imported when the hook is disabled.
TRIGGERS = ("colabdesign",)


class Finder:
    def __init__(self, mode, refusal=None):
        self.mode = mode
        self.refusal = refusal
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
            _orig(module)
            # Disarm only after import, since importlib.util.find_spec() can request a spec without importing.
            self.armed = False
            now_or_before_jax_starts(lambda: self._fire(module.__name__))

        spec.loader.exec_module = exec_module
        return spec

    def _fire(self, trigger):
        self.fired = trigger
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        why = self.refusal or driver_process_refusal()
        if why:
            sys.stderr.write(f"[colabdesign-opt] NOT ACTIVE reason={why}\n")
            sys.stderr.flush()
            sys.exit(3)
        from ._core_gate import gate

        gate(__file__, tag="colabdesign-opt")  # Check the opt_core version pin before anything imports opt_core.
        try:
            from . import report, stack
        except ImportError as e:
            sys.stderr.write(
                f"[colabdesign-opt] NOT ACTIVE: core_missing:{getattr(e, 'name', None) or e} ({e}); reinstall with: "
                "pip install -e <repo>/common/opt_core -e <repo>/colabdesign/opt\n"
            )
            sys.stderr.flush()
            sys.exit(3)
        try:
            rep = stack.activate(self.mode, route="env", strict=True, trigger=trigger)
        except stack.ActivationError as e:
            report.log(f"NOT ACTIVE reason={e}")
            sys.exit(3)
        report.log(report.active_line(rep))
        warn_of_late_variables(report.log)


def now_or_before_jax_starts(activate):
    """Run `activate`, or defer it if the importing script later mentions GPU environment variables.

    The GPU optimizations start jax, so deferred activation waits for the script's first model or
    use of jax.
    """
    import functools, linecache, re, traceback  # noqa: E401

    rest = "".join(
        line
        for frame, at in traceback.walk_stack(sys._getframe())
        if frame.f_code.co_name == "<module>"
        for line in linecache.getlines(frame.f_code.co_filename)[at:]
    )
    if "jax._src.xla_bridge" not in sys.modules or not re.search(r"CUDA_VISIBLE_DEVICES|XLA_(PYTHON_)?CLIENT_", rest):
        return activate()
    from colabdesign.af.model import mk_af_model

    waiting, bridge = [activate], sys.modules["jax._src.xla_bridge"]

    def after_activation(stock, *arguments):
        enabling = lambda: any(
            frame.f_globals.get("__name__") == f"{__package__}.stack"
            for frame, _ in traceback.walk_stack(sys._getframe())
        )
        if waiting and waiting.pop() and not enabling():  # Skip if the user's code calls enable() itself.
            activate()
        return stock(*arguments)

    bridge.backends = functools.partial(after_activation, bridge.backends)
    # Also activate before the first model is created.
    mk_af_model.__new__ = staticmethod(lambda cls, *_, **__: after_activation(object.__new__, cls))


def warn_of_late_variables(log):
    """Warn if the environment variables that jax reads at startup change after it has started."""
    import functools
    from colabdesign.af.model import mk_af_model
    from .launchpad_parcompile import _backends_initialized

    read = lambda: {item for item in os.environ.items() if item[0].startswith(("CUDA_VISIBLE_DEVICES", "XLA_"))}
    seen, stock = read(), mk_af_model.__init__

    @functools.wraps(stock)
    def init(*arguments, **keywords):
        for name, _ in sorted(read() - seen):
            log(
                f"WARNING: {name} was set after `import colabdesign` had started jax, so it has no effect. "
                f"Instead of using {ENV}, call colabdesign_opt.enable('<mode>') after setting {name}."
            )
        seen.update(read())
        stock(*arguments, **keywords)

    if _backends_initialized():
        mk_af_model.__init__ = init


def driver_process_refusal(argv=None):
    """Return the reason the hook should not run in this process, or None."""
    from .names import NEVER_LEVERED

    argv = sys.argv if argv is None else argv
    a0 = str(argv[0]) if argv else ""
    base = os.path.basename(a0)
    if base in NEVER_LEVERED:
        return (
            f"{ENV} is set, but {base} chooses its own mode. Unset {ENV} to run it directly, or use "
            "`colabdesign-opt design`."
        )
    return None


def install(environ=None):
    """Install the import hook once and return it, unless COLABDESIGN_OPT is unset or `off`."""
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    from .names import MODE_NAMES as MODES, split_mode_word

    refusal = None
    if split_mode_word(mode)[0] not in MODES:
        refusal = f"unknown {ENV}={mode!r} (expected {'|'.join(MODES)}, or <mode>-no-<lever>[-no-<lever>...])"
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode, refusal)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
