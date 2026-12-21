"""Make upstream's chunk-size tuner re-tune when cached argument structures differ.

The confidence head can call the same stack with z of rank 4 or 5, and upstream's comparison raises
ValueError when the rank changes.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Dict, Optional

PREFIX = "[opt_core/of3_trunk.tuner_guard]"
ENV: Optional[str] = None  # Environment variable that enables the patch.
VALUES = ("1",)
M_CHUNK: Optional[str] = None
CONFIGURABLE = ("PREFIX", "ENV", "M_CHUNK")

STATE: Dict[str, Any] = {"installed": False, "state": "off", "reason": "", "resets": {}}


def configure(**kw) -> None:
    """Override module settings before install. Unknown names raise KeyError."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return STATE["state"] == "on"


def census_line() -> str:
    resets = ",".join("%s:%d" % kv for kv in sorted(STATE["resets"].items())) or "none"
    return (
        f"{PREFIX} LEVER name=tuner_guard state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" resets={resets}"
    )


def _make_compare(orig):
    def _compare_arg_caches(self, ac1, ac2):
        try:
            return orig(self, ac1, ac2)
        except (ValueError, AssertionError) as e:
            _count(STATE["resets"], type(e).__name__)
            if STATE["resets"][type(e).__name__] == 1:
                _log(
                    f"chunk-size tuner argument records differ in structure ({type(e).__name__}: {str(e)[:120]}), "
                    "re-tuning for this kind of call"
                )
            return False

    _compare_arg_caches.__wrapped__ = orig
    _compare_arg_caches._of3opt_tuner_guard = True
    return _compare_arg_caches


def arm(tag: str) -> None:
    """Patch `ChunkSizeTuner._compare_arg_caches` when upstream imports its chunk utilities."""
    from ..autoload import patch_attr_at_import

    patch_attr_at_import(
        "openfold3.core.utils.chunk_utils",
        "ChunkSizeTuner._compare_arg_caches",
        _make_compare,
        tag=tag,
        name="tuner_guard",
    )


def install(environ=None) -> dict:
    """Patch `ChunkSizeTuner._compare_arg_caches` when enabled. Idempotent."""
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_CHUNK:
        raise RuntimeError(
            f"{PREFIX} no model module configured: the kit adapter must call configure(M_CHUNK=) before install"
        )
    import importlib

    try:
        C = importlib.import_module(M_CHUNK)
        cls = C.ChunkSizeTuner
        orig = cls._compare_arg_caches
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        STATE.update(installed=True, state="refused", reason=f"no_tuner:{type(e).__name__}")
        _log(
            f"{M_CHUNK}.ChunkSizeTuner._compare_arg_caches not found ({type(e).__name__}: {e}), falling back to the "
            "original chunk-size tuner"
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    if not getattr(orig, "_of3opt_tuner_guard", False):
        cls._compare_arg_caches = _make_compare(orig)
    STATE.update(installed=True, state="on")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log("installed: ChunkSizeTuner re-tunes instead of raising when argument records differ in structure")
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
