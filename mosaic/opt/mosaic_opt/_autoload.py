"""Import hook that enables the mode named by MOSAIC_OPT.

A .pth file runs this at every interpreter start. Even with MOSAIC_OPT unset or `off`, it blocks
known public MSA servers by default.
"""

import os
import sys

from . import ActivationError  # noqa: F401  # opt_core's import finder looks up ActivationError in this module.
from . import TAG, core_gate

ENV = "MOSAIC_OPT"
TRIGGERS = ("mosaic",)
MODES = ("fast", "exact", "big", "off")
EXIT_NOT_ACTIVE = 3
DRIVER_BASENAME = "public_design_run.py"


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__name__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="refuse_at_trigger",
        line_of=unknown_line,
        fold_mode=True,
    )


TIER_WORDS = ("fast", "big")


def unknown_line(what, value):
    v = (value or "").strip().lower()
    if what == "mode" and v in TIER_WORDS and v not in MODES:
        return (
            f"[{TAG}] NOT ACTIVE: {ENV}={value!r} is not available. Choose from "
            f"{', '.join(MODES)}; exit {EXIT_NOT_ACTIVE}"
        )
    return f"[{TAG}] NOT ACTIVE: unknown {ENV}={value!r}; expected one of {MODES}; exit {EXIT_NOT_ACTIVE}"


def driver_process_refusal(argv=None):
    """Return an error message if this is the driver process, else None."""
    argv = sys.argv if argv is None else argv
    if argv and os.path.basename(str(argv[0])) == DRIVER_BASENAME:
        return f"{ENV} cannot be used with {DRIVER_BASENAME}. Unset it, or use `mosaic-opt design`."
    return None


def enable(mode, *, strict=True, trigger=None):
    """Activate the kit when the trigger package is first imported."""
    why = driver_process_refusal()
    if why:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE: {why}\n")
        sys.stderr.flush()
        sys.exit(EXIT_NOT_ACTIVE)
    import mosaic_opt
    from . import report

    rep = mosaic_opt.enable(mode, strict=strict, trigger=trigger)
    if report.partial_levers(rep):
        allowed = report.allow_partial_env()
        rep["allow_partial"] = allowed
        report.log(
            report.partial_verdict_line(report.partial_detail(rep, "in-process"), allowed, report.EXIT_NOT_ACTIVE)
        )
        if not allowed:
            sys.exit(report.EXIT_NOT_ACTIVE)
    return rep


def install(environ=None):
    environ = os.environ if environ is None else environ
    raw = (environ.get(ENV) or "").strip()
    if not raw or raw.lower() == "off":
        return None
    core_gate()  # Exits if opt_core is missing or too old.
    from opt_core import autoload

    return autoload.install(spec(), environ)


def disarm():
    if "opt_core.autoload" not in sys.modules:
        return False
    from opt_core import autoload

    return autoload.disarm(spec())


def __getattr__(name):
    if name == "Finder":
        from opt_core.autoload import Finder

        return Finder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


FINDER = install()
try:
    from opt_core import servers

    _WAYS = "For Boltz, use_msa=True also allows it. To keep a protein private, give its TargetChain use_msa=False."
    servers.gate(TAG, _WAYS)
    if not os.environ.get(servers.ENV):
        from . import msa_gate

        servers.gate(TAG, _WAYS, chosen=msa_gate.HOSTS.get)  # Allow searches requested by use_msa=True.
        msa_gate.install()
except ImportError:  # Upstream must still run when opt_core is not installed.
    pass
