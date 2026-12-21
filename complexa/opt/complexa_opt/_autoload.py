"""Startup hook that enables the optimizations when COMPLEXA_OPT selects a mode.

Does not import opt_core when COMPLEXA_OPT is unset or `off`.
"""

import os
import sys

PACKAGE = "complexa_opt"
ENV = "COMPLEXA_OPT"
TAG = "complexa-opt"
TRIGGERS = ("proteinfoundation.proteina",)
LAUNCHER = "proteinfoundation.cli.cli_runner"
# Must match `modes.ENV_MODE` and `modes.ENV_RECORD`. Any other COMPLEXA_OPT* variable is rejected.
DECLARED = ("COMPLEXA_OPT", "COMPLEXA_OPT_RECORD")
FINDER = None

_argv = getattr(sys, "orig_argv", [])
if PACKAGE in _argv:  # Import this before sys.path changes.
    import runpy  # noqa: F401
_value = os.environ.get(ENV, "").strip().lower()
_unread = sorted(k for k in os.environ if k.startswith(ENV) and k not in DECLARED)


class _Refusal:
    """Import hook that exits when proteinfoundation or a complexa_opt submodule is imported."""

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("proteinfoundation", PACKAGE):
            sys.stderr.write(
                "[%s] NOT ACTIVE: unknown environment variable %s. Unset it. To choose a mode, set %s to "
                "off, exact, fast or big.\n" % (TAG, ", ".join(_unread), ENV)
            )
            raise SystemExit(3)


def _show_logged_messages(main):
    """Make upstream's launcher print the kit's messages, which it would otherwise only write to its log files."""
    shown = set()

    def open_log(*args, **kwargs):
        file = open(*args, **kwargs)

        def write(text, write=file.write):
            message = "".join(str(text).partition(f"[{TAG}]")[1:])
            if message not in shown:
                shown.add(message)
                try:
                    os.write(2, message.encode(errors="replace"))
                except OSError:  # The terminal may have closed.
                    pass
            return write(text)

        if file.mode == "a":
            file.write = write
        return file

    sys.modules[LAUNCHER].open = open_log
    return main


if _unread:
    sys.meta_path.insert(0, _Refusal())
elif _value and _value != "off":
    from ._core_gate import gate as _core_gate

    _core_gate(__file__, tag=TAG)  # Check opt_core's version before importing it.
    from opt_core import autoload as _autoload

    from .modes import MODES

    SPEC = _autoload.AutoloadSpec(env=ENV, package=PACKAGE, tag=TAG, triggers=TRIGGERS, modes=MODES)
    FINDER = _autoload.install(SPEC)
    _autoload.patch_attr_at_import(LAUNCHER, "main", _show_logged_messages, tag=TAG)
