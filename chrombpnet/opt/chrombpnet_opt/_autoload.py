"""Hook the `chrombpnet` import to run the kit when CHROMBPNET_OPT is set and not `off`.

Loaded at interpreter start by `chrombpnet_opt_autoload.pth`. For `chrombpnet pred_bw`, the kit runs
as a child process instead of upstream's main.

The child's environment must omit CHROMBPNET_OPT so that the hook does not fire in the child.
"""

import os
import subprocess
import sys

ENV = "CHROMBPNET_OPT"
RUN = None
TRIGGERS = ("chrombpnet",)
STOCK_CONSOLE_SCRIPT = "chrombpnet"
SUBCOMMAND = "pred_bw"


class Finder(object):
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
        # Wrap exec_module so that importlib.util.find_spec() alone does not trigger the hook.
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
        act(self.mode, trigger)


def entry(argv=None):
    """Return (is_chrombpnet, subcommand, script_name) for the command line."""
    argv = sys.argv if argv is None else argv
    name = os.path.basename(argv[0]) if argv else ""
    sub = argv[1] if len(argv) > 1 else None
    return name == STOCK_CONSOLE_SCRIPT, sub, name


def act(mode, trigger, environ=None, run=None):
    """Run `chrombpnet pred_bw` through the kit and exit, leaving other commands to upstream."""
    import chrombpnet_opt
    from chrombpnet_opt import cli, det, manifest, modes, report as _report, stack

    environ = os.environ if environ is None else environ
    run = run or RUN or subprocess.run
    is_stock, sub, name = entry()
    if mode not in modes.MODES or mode == "off":  # Exit on an unknown mode instead of falling back to upstream.
        _report.print_mode_line(
            {
                "active": False,
                "mode": mode,
                "reason": "unknown {}={!r} (expected {})".format(ENV, mode, "|".join(modes.MODES)),
            }
        )
        sys.exit(3)
    if not is_stock or sub != SUBCOMMAND:
        why = (
            "{} has no speed-ups, so the original ChromBPNet runs".format(sub)
            if is_stock
            else "{} is not the {} command, so it runs without speed-ups".format(name, STOCK_CONSOLE_SCRIPT)
        )
        rep = {"active": False, "mode": mode, "reason": why, "trigger": trigger, "route_label": "env"}
        _report.print_mode_line(rep)
        return rep
    try:
        rep = stack.activate(mode, det=det.requested(environ), strict=True, trigger=trigger, args=sys.argv[2:])
    except chrombpnet_opt.ActivationError:
        sys.exit(3)
    env, stripped = stack.kit_env(environ, rep["det"], rep["kit"], rep["route"])
    _report.print_ignored(rep)
    op = cli.output_prefix(sys.argv[2:])
    out_dir = manifest.output_dir(op) if op else os.getcwd()
    sys.stdout.flush()
    sys.stderr.flush()
    code = cli.run_fast(
        rep,
        env,
        stripped,
        argv_record=list(sys.argv),
        out_dir=out_dir,
        prefixes=[op] if op else [],
        items_path=None,
        det_on=bool(rep["det"]),
        mode=mode,
        run=run,
    )
    sys.exit(code)


def install(environ=None):
    """Install the finder once, or return None when CHROMBPNET_OPT is off."""
    environ = os.environ if environ is None else environ
    mode = (environ.get(ENV) or "").strip().lower()
    if not mode or mode == "off":
        return None
    for f in sys.meta_path:
        if isinstance(f, Finder):
            return f
    f = Finder(mode)
    sys.meta_path.insert(0, f)
    return f


FINDER = install()
