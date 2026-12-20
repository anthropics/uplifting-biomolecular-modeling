"""Shard OpenFold3's pair representation by rows across GPUs with `opt_core.mem.rowpair`.

Maps OpenFold3 0.4.1's module names, attribute paths, config plumbing and control flow (`run_trunk`
/ `_rollout` statement order) onto opt_core's row-sharded pair operations. Nothing is installed on a
single GPU.
"""

from __future__ import annotations

import os
from typing import List, Mapping, Optional

LEVER = "tp"
TAG = "openfold3-opt tp"
FEATS_TAG = "[feats] rank "  # Prefix of the log line that reports each rank's input hash.
FEATS_IDENTICAL = "ranks_identical"

__all__ = [
    "LEVER", "TAG", "FEATS_TAG", "FEATS_IDENTICAL", "world_of", "rank_of", "is_rank_process", "active", "install",
    "uninstall", "installed_names", "NotARank",
]


class NotARank(RuntimeError):
    """Raised by `install()` if this process is not a rank in a multi-GPU run."""


def world_of(environ: Optional[Mapping[str, str]] = None) -> int:
    environ = os.environ if environ is None else environ
    for k in ("ROWPAIR_WORLD", "OF3TP_WORLD"):
        v = (environ.get(k) or "").strip()
        if v:
            try:
                return max(1, int(v))
            except ValueError:
                return 1
    return 1


def rank_of(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    environ = os.environ if environ is None else environ
    for k in ("ROWPAIR_RANK", "OF3TP_RANK"):
        v = (environ.get(k) or "").strip()
        if v:
            try:
                return int(v)
            except ValueError:
                return None
    return None


def is_rank_process(environ: Optional[Mapping[str, str]] = None) -> bool:
    return world_of(environ) > 1 and rank_of(environ) is not None


def active() -> bool:
    return bool(installed_names())


def install(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Install the patches in this rank process and return their names."""
    environ = os.environ if environ is None else environ
    if not is_rank_process(environ):
        raise NotARank(
            f"{TAG}: install() must run in a rank process of a multi-GPU run (world={world_of(environ)} "
            f"rank={rank_of(environ)}). Start the ranks with `pred --mode big --n_gpu P` (P in 2|4|8)."
        )
    from . import core as _core, env as _env, model

    _env.export_core_env()
    _core.fn("dist", "apply_rank_threads")()
    return model.install()


def uninstall() -> List[str]:
    from . import model

    return model.uninstall()


def schedule_record() -> dict:
    out = {"schedule": {}, "census": {}, "sample_loop": {}}
    try:
        from . import core as C, model

        out["schedule"] = {
            k: (v if isinstance(v, (str, int, float, bool)) or v is None else str(v))
            for k, v in C.fn("evidence", "schedule_fields")()
        }
        out["census"] = model.census_fields(model.LAST_LAYOUT)
    except Exception as e:  # noqa: BLE001  # Record the error rather than fail the run.
        out["error"] = f"{type(e).__name__}: {e}"
    try:
        from .. import sample_loop as SLB

        out["sample_loop"] = dict(SLB.LAST)
    except Exception as e:  # noqa: BLE001
        out["sample_loop_error"] = f"{type(e).__name__}: {e}"
    try:
        import sys as _sys

        words = dict(out.get("schedule") or {})
        _sys.stderr.write(
            "[openfold3-opt tp rank %s] SCHEDULE %s\n"
            % (rank_of(os.environ), " ".join("%s=%s" % (k, v) for k, v in words.items()))
        )
    except Exception:  # noqa: BLE001
        pass
    return out


def installed_names() -> List[str]:
    from . import model

    return list(model.PATCHES.names())
