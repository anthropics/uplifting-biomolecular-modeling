"""Autoload hook run at interpreter start by `rfdiffusion3_opt_autoload.pth`.

Imports opt_core only if RFDIFFUSION3_OPT is set to something other than `off`.
"""

import os
import sys

ENV = "RFDIFFUSION3_OPT"
TAG = "rfdiffusion3-opt"
TRIGGERS = ("rfd3",)
MODES = ("exact", "fast", "off")  # Must match modes.MODES. Duplicated to avoid an import.
EXIT_NOT_ACTIVE = 3  # Must match report.EXIT_NOT_ACTIVE.
# Must list every RFDIFFUSION3_OPT_* variable the package declares. Setting any other one makes the process exit.
ENV_NAMES = ("RFDIFFUSION3_OPT", "RFDIFFUSION3_OPT_ALLOW_PARTIAL", "RFDIFFUSION3_OPT_CACHE", "RFDIFFUSION3_OPT_DET")


def spec():
    from opt_core.autoload import AutoloadSpec

    return AutoloadSpec(
        env=ENV,
        package=__package__,
        tag=TAG,
        triggers=TRIGGERS,
        modes=MODES,
        exit_not_active=EXIT_NOT_ACTIVE,
        on_unknown="exit_now",
        fold_mode=True,
        line_of=lambda what, value: f"[{TAG}] NOT ACTIVE: '{value}' is not a mode ({'|'.join(MODES)})",
    )


def core_gate() -> dict:
    """Check opt_core against its version pin.

    Call this before the first opt_core import.
    """
    from ._core_gate import gate

    return gate(__file__, tag=TAG)


def disarm() -> bool:
    """Remove the import hook so that `design --mode` overrides RFDIFFUSION3_OPT."""
    if FINDER is None or not FINDER.armed:
        return False
    FINDER.armed = False
    FINDER.remove()
    return True


def _refuse(reason: str) -> None:
    from ._emit import emit

    emit(f"[{TAG}] NOT ACTIVE: {reason}")
    os._exit(EXIT_NOT_ACTIVE)


FINDER = None
_undeclared = sorted(k for k in os.environ if k.startswith(ENV + "_") and k not in ENV_NAMES)
if _undeclared:
    _refuse(
        f"unknown environment variable {', '.join(_undeclared)}. Unset it or check its spelling. The supported names "
        f"are {', '.join(ENV_NAMES)}."
    )
if (os.environ.get(ENV) or "").strip().lower() not in ("", "off"):
    try:
        core_gate()
    except SystemExit as _x:
        sys.stderr.flush()
        # A SystemExit raised during .pth processing does not end the process cleanly.
        os._exit(_x.code if isinstance(_x.code, int) else EXIT_NOT_ACTIVE)
    from opt_core.autoload import install

    FINDER = install(spec())
