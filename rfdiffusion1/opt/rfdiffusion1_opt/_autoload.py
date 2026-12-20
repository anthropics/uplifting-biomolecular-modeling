"""Autoload hook installed at interpreter startup by a .pth file.

If RFDIFFUSION1_OPT is `exact` or `fast`, importing `rfdiffusion` directly prints a warning and runs
the original code, because those modes need the `rfdiffusion1-opt design` command. A failed startup
check prints "[rfdiffusion1-opt] NOT ACTIVE: " and exits.
"""

import os
import sys

# Keep the working directory off sys.path for 'python -m rfdiffusion1_opt', and on Python 3.10, which ignores
# PYTHONSAFEPATH. Python adds it after this file runs, so a profiling hook removes it at the next function call.
if (
    sys.argv[0] in ("-m", "-c")
    and not getattr(sys.flags, "safe_path", sys.flags.isolated)
    and (
        sys.version_info < (3, 11)
        and os.environ.get("PYTHONSAFEPATH")
        or sys.argv[0] == "-m"
        and sys.orig_argv[-len(sys.argv)].removeprefix("-m").split(".")[0] == "rfdiffusion1_opt"
    )
    and not {"", os.getcwd()} & set(sys.path)
):
    sys.setprofile(lambda *_, added=("", os.getcwd()): sys.path[0] in added and (sys.setprofile(None), sys.path.pop(0)))

ENV = "RFDIFFUSION1_OPT"
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE, duplicated to avoid importing `report` at startup.
TAG = "rfdiffusion1-opt"  # Must match report.TAG.
TRIGGERS = ("rfdiffusion",)
MODES = ("exact", "fast", "off")
FACT = (
    "{env}={mode} can't speed up a script that imports {trigger} directly, so it runs the original "
    "code, without this kit's speedups and fixes. To get them, run 'rfdiffusion1-opt design --mode "
    "{mode}' with the same settings."
)


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package="rfdiffusion1_opt",
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit_now",
    )


def install(environ=None):
    environ = os.environ if environ is None else environ
    if (environ.get(ENV) or "").strip().lower() in ("", "off"):
        return None
    from ._core_gate import gate

    try:
        gate(__file__, tag=TAG)  # Check opt_core's version before importing it, printing NOT ACTIVE on failure.
    except SystemExit as x:  # Use os._exit because sys.exit from a .pth line fails interpreter startup with status 1.
        sys.stderr.flush()
        os._exit(x.code if isinstance(x.code, int) else EXIT_NOT_ACTIVE)
    from opt_core.autoload import install as core_install

    return core_install(spec(), environ=environ)


FINDER = install()
