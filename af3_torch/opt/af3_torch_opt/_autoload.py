"""Startup hook that exits if `xfold` or `af3_torch_api` is imported with a mode set.

Modes come from `AF3_TORCH_OPT`, and `off` is exempt. They apply only through the `af3-torch-opt`
CLI, which unsets the variable in its subprocesses.
"""

from __future__ import annotations

import importlib.abc
import os
import sys

ENV_MODE = "AF3_TORCH_OPT"
TAG = "af3-torch-opt"
TARGETS = ("af3_torch_api", "xfold")
EXIT_NOT_ACTIVE = 3
_STATE = {"armed": False, "fired": False, "mode": None}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):  # noqa: D401
        if name in TARGETS or name.startswith(tuple(t + "." for t in TARGETS)):
            _fire()
        return None


def _fire() -> None:
    if _STATE["fired"]:
        return
    _STATE["fired"] = True
    try:
        sys.meta_path.remove(_finder)
    except ValueError:
        pass
    sys.stderr.write(
        f"[{TAG}] NOT ACTIVE mode={_STATE['mode']} reason={ENV_MODE}={_STATE['mode']} cannot be applied when xfold or "
        f"af3_torch_api is imported directly. Use 'run.sh pred' or 'af3-torch-opt pred', or unset {ENV_MODE}.\n"
    )
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(EXIT_NOT_ACTIVE)  # Unlike sys.exit, this keeps the exit code even if a .pth file triggered the import.


_finder = _Finder()
_mode = os.environ.get(ENV_MODE, "").strip()
if _mode and _mode != "off":
    from ._core_gate import gate, CoreGateRefused  # Require at least the pinned opt_core version.

    try:
        gate(__file__, tag=TAG)
    except CoreGateRefused:
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(EXIT_NOT_ACTIVE)
    from ._producers import refuse_if_missing

    refuse_if_missing(exit=os._exit, argv=())
    try:
        from .modes import MODES, REFUSED_MODES
    except ImportError as _e:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE mode={_mode} reason=core_missing:{getattr(_e, 'name', None) or _e}\n")
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(EXIT_NOT_ACTIVE)
    if _mode in REFUSED_MODES:
        sys.stderr.write(f"[{TAG}] NOT ACTIVE mode={_mode} reason={REFUSED_MODES[_mode]}\n")
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(EXIT_NOT_ACTIVE)
    if _mode not in MODES:
        sys.stderr.write(
            f"[{TAG}] NOT ACTIVE mode={_mode} reason={ENV_MODE}={_mode} is not a valid mode "
            f"(modes: {', '.join(MODES)})\n"
        )
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(EXIT_NOT_ACTIVE)
    _STATE.update(armed=True, mode=_mode)
    sys.meta_path.insert(0, _finder)
