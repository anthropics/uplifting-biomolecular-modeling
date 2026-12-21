"""Validate the `--n_gpu` option, which shards the pair stack across GPUs in `big` mode.

Other modes reject n_gpu > 1 because sharded reductions change the order of sums.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

TP_MODES = ("big",)
SUPPORTED_P: Tuple[int, ...] = (1, 2, 4, 8)
SCHEME = "rowpair"
WORDS_MODULE = "opt_core.mem.ngpu"
COLLECTIVE_TIMEOUT_S = 1800.0


class Refused(RuntimeError):
    """Raised when an `--n_gpu` request is not supported."""


def words():
    import importlib

    try:
        return importlib.import_module(WORDS_MODULE)
    except ImportError as e:
        raise Refused(
            f"reason=core_missing:{WORDS_MODULE} (the installed opt_core does not support --n_gpu, {type(e).__name__}: "
            f"{e}). Install the required version with: pip install -e common/opt_core -e boltz2/opt"
        ) from None


def parse(n_gpu) -> int:
    return words().check_n_gpu(1 if n_gpu is None else n_gpu)


def check(n_gpu, mode: str, visible: Optional[int] = None) -> int:
    """Return the accepted GPU count for `mode`, or raise `Refused`."""
    w = words()
    p = parse(n_gpu)
    if p == 1:
        return 1
    try:
        w.refuse_unless_big(p, mode if mode in TP_MODES else None)
    except w.NGpuRefused as e:
        raise Refused(str(e.reason)) from None
    if p not in SUPPORTED_P:
        raise Refused(f"--n_gpu {p} is not supported. Supported values: {{{','.join(str(x) for x in SUPPORTED_P)}}}")
    if visible is None:
        raise Refused(f"--n_gpu {p}: failed to count the visible GPUs")
    try:
        w.refuse_unless_visible(p, int(visible))
    except w.NGpuRefused as e:
        raise Refused(str(e.reason)) from None
    return p


def family():
    import importlib

    try:
        return importlib.import_module("opt_core.mem.rowpair.launch")
    except ImportError as e:
        raise Refused(
            "reason=core_missing:opt_core.mem.rowpair (the installed opt_core does not include the row-sharded pair "
            f"stack this kit requires, {type(e).__name__}: {e})"
        ) from None


def fields(n_gpu) -> List[Tuple[str, object]]:
    w = words()
    return w.active_pairs(w.check_n_gpu(n_gpu), SCHEME)


def fields_text(n_gpu) -> str:
    """Return the rendered `n_gpu=P sharding=...` fields."""
    w = words()
    return w.active_fields(w.check_n_gpu(n_gpu), SCHEME)
