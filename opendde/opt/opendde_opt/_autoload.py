"""Import hook that enables the kit when OPENDDE_OPT names a mode.

A .pth file loads this module at every Python startup, so keep its imports minimal.
"""

import os
import sys

from . import MODES
from . import ENV_MODE as ENV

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
        if os.path.isfile("opendde/__init__.py"):
            sys.stderr.write(
                "[opendde-opt] WARNING: this run uses the installed opendde, which may not be ./opendde. "
                "To use that copy, rerun with '.' in PYTHONPATH\n"
            )

TAG = "opendde-opt"
TRIGGERS = ("runner", "opendde.model")
EXIT_NOT_ACTIVE = 3  # Must match cli.EXIT_NOT_ACTIVE.
DECLARED = (ENV,)


def _refuse(reason):
    """Print a NOT ACTIVE message to stderr and exit with EXIT_NOT_ACTIVE."""
    reason = str(reason)
    if not (reason.startswith("reason=") or " reason=" in reason):
        reason = "reason=" + reason
    sys.stderr.write(f"[{TAG}] NOT ACTIVE: {reason}\n")
    sys.stderr.flush()
    os._exit(EXIT_NOT_ACTIVE)


def _opendde_family(fullname, spec):
    if fullname != "runner":
        return True
    origin = getattr(spec, "origin", None) or ""
    return os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(origin)), "opendde", "__init__.py"))


def selection(environ=None):
    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "").strip().lower()


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=tuple(MODES),
        accept=_opendde_family,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit_now",
        fold_mode=True,
    )


def gate_servers():
    """Block public MSA and template servers unless allowed."""
    try:
        from opt_core import servers
    except ImportError:
        return
    # Hardcode the allowed host, since a leftover MMSEQS_SERVICE_HOST_URL may point to Protenix's server.
    host = "api.colabfold.com"
    chosen = (
        lambda: [host]
        if os.environ.get("OPENDDE_REMOTE_MSA") == "1" and host in os.environ.get("MMSEQS_SERVICE_HOST_URL", host)
        else []
    )
    servers.STRUCTURES.add("www.ebi.ac.uk")
    servers.gate(
        TAG,
        "Or provide an MSA file for each protein chain, and place each template's mmCIF file in "
        "$OPENDDE_ROOT_DIR/search_database/mmcif. To use your own MSA server, set MMSEQS_SERVICE_HOST_URL. Unset "
        "that variable if it names Protenix's server.",
        ["opendde"],
        chosen,
    )


class _Watch:
    """Warn once about ignored OPENDDE_OPT* variables.

    Never removes itself, because removing a finder mid-lookup makes importlib skip the next finder.
    """

    armed = False  # Tells opt_core that this finder does not activate the kit.

    def __init__(self, names, state):
        self.names, self.state = names, state

    def find_spec(self, name, path=None, target=None):
        if name == "opendde.model" and self.names and f"{__package__}.stack" not in sys.modules:
            names, self.names = self.names, ()
            try:
                sys.stderr.write(
                    f"[{TAG}] NOTE {ENV} is {self.state}, so OpenDDE runs here without the kit. The kit does not read "
                    f"{', '.join(names)} and ignores {'it' if len(names) == 1 else 'them'}. To run a mode, set {ENV} "
                    "to exact, fast or big.\n"
                )
                sys.stderr.flush()
            except Exception:  # noqa: BLE001  # Never let a broken stderr fail the import.
                pass
        return None


def install(environ=None):
    environ = os.environ if environ is None else environ
    mode = selection(environ)
    if not mode or mode == "off":
        unread = sorted(k for k in environ if k.startswith(ENV) and k not in DECLARED)
        if unread and not any(isinstance(f, _Watch) for f in sys.meta_path):
            sys.meta_path.insert(0, _Watch(unread, "off" if mode else "not set"))
        return None
    if mode not in MODES:
        _refuse(f"unknown {ENV}={mode!r} (expected {'|'.join(MODES)})")
    from ._core_gate import CoreGateRefused, gate

    try:
        gate(__file__, TAG)
    except CoreGateRefused:
        sys.stderr.flush()
        os._exit(EXIT_NOT_ACTIVE)
    from ._producers import refusal as _producers_refusal

    r = _producers_refusal()
    if r:
        _refuse(r.split(" NOT ACTIVE ", 1)[1])
    try:
        from opt_core.autoload import install as core_install
    except ImportError as e:
        _refuse(
            f"reason=core_missing:{getattr(e, 'name', None) or e} (the shared opt_core library could not be imported. "
            "Install it with: pip install -e common/opt_core -e opendde/opt)"
        )
    return core_install(spec(), {**environ, ENV: mode})


def disarm() -> bool:
    core = sys.modules.get("opt_core.autoload")
    return core is not None and core.disarm(spec())


FINDER = install()
gate_servers()
