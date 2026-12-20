"""Enable the mode named by PXDESIGN_OPT when `pxdesign` is first imported.

A .pth file imports this module at every interpreter startup.
Connecting to the public MMseqs server requires opt-in, even when PXDESIGN_OPT is unset or `off`.
"""

import os
import sys
from importlib.machinery import PathFinder

from . import TAG, core_gate  # Importing the package pulls in neither opt_core nor torch.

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
        for _name in ("pxdesign", "protenix"):
            if os.path.isfile(f"{_name}/__init__.py"):
                sys.stderr.write(
                    f"[pxdesign-opt] WARNING: this run uses the installed {_name}, which may not be ./{_name}. "
                    "To use that copy, rerun with '.' in PYTHONPATH\n"
                )

ENV = "PXDESIGN_OPT"
TRIGGERS = ("pxdesign",)
EXIT_NOT_ACTIVE = 3  # Copy of opt_core's report.EXIT_NOT_ACTIVE.
OWN_SERVER = "Or set MMSEQS_SERVICE_HOST_URL to your own server."


class _GateSearch:
    """Check the MSA server before PXDesignBench runs `protenix`, which may be from an environment without the kit."""

    armed = False  # Tells mode off's environment check that this finder turns no mode on.

    def find_spec(self, name, path=None, target=None):
        if name == "pxdbench.tools.ptx.ptx_utils" and (found := PathFinder.find_spec(name, path)):
            load = found.loader.exec_module
            found.loader.exec_module = lambda module: load(module) or self.patch(module)
            return found

    def patch(self, module) -> None:
        import subprocess
        import types

        def popen(args, *more, **kwargs):
            if args[:2] == ["protenix", "msa"] and not os.environ.get("MMSEQS_SERVICE_HOST_URL"):
                self.check("protenix-server.com")
            return subprocess.Popen(args, *more, **kwargs)

        module.subprocess = types.SimpleNamespace(**vars(subprocess) | {"Popen": popen})

    def check(self, host) -> None:
        import http.client
        import re

        allowed = host in re.split(r"[\s,:]", os.environ.get("MODEL_OPT_SERVERS", "").lower())
        if servers is None and not allowed:  # Without opt_core, nothing else would stop the search.
            raise RuntimeError(
                f"[{TAG}] STOPPED before sending your sequences to {host}. To allow that, set "
                f"MODEL_OPT_SERVERS={host}. {OWN_SERVER}"
            )
        http.client.HTTPConnection(host)  # opt_core exits here unless the host is allowed. Opens no connection.


sys.meta_path.insert(0, _GateSearch())


def spec():
    """Return this kit's AutoloadSpec."""
    from opt_core.autoload import AutoloadSpec
    from .modes import MODES

    return AutoloadSpec(
        env=ENV, package="pxdesign_opt", tag=TAG, triggers=TRIGGERS, modes=MODES, exit_not_active=EXIT_NOT_ACTIVE
    )


def _refuse(reason):
    """Print why the kit is inactive and exit with code 3."""
    sys.stderr.write(f"[{TAG}] NOT ACTIVE: {reason}\n")
    sys.stderr.flush()
    os._exit(EXIT_NOT_ACTIVE)


def install(environ=None):
    environ = os.environ if environ is None else environ
    if (environ.get(ENV) or "").strip().lower() in ("", "off"):
        return None
    try:
        core_gate()  # Check the opt_core version before importing opt_core.autoload.
    except SystemExit as x:
        sys.stderr.flush()
        os._exit(x.code if isinstance(x.code, int) else EXIT_NOT_ACTIVE)
    try:
        from opt_core.autoload import install as _install
    except ImportError as e:
        _refuse(
            f"opt_core.autoload not importable ({type(e).__name__}: {e}). Install it with: pip install -e "
            "common/opt_core -e pxdesign/opt"
        )
    return _install(spec(), environ)


def disarm() -> bool:
    if (os.environ.get(ENV) or "").strip().lower() in ("", "off") and not any(
        type(f).__module__ == "opt_core.autoload" for f in sys.meta_path
    ):
        return False
    from opt_core.autoload import disarm as _disarm

    return _disarm(spec())


servers = None  # Stays None if opt_core is missing or too old.
try:
    from opt_core import servers
except ImportError:
    pass
else:
    servers.gate(
        TAG,
        OWN_SERVER,
        chosen=lambda: os.environ.get("MMSEQS_SERVICE_HOST_URL", "").split("/")[2:3],
    )

FINDER = install()
