"""Validate the `--n_gpu` option for Chai-1, which runs on a single GPU."""

from __future__ import annotations

from typing import List, Optional, Tuple

SUPPORTED: Tuple[int, ...] = (1,)
SCHEME = "rowpair"
CORE_MODULE = "opt_core.mem.ngpu"
REFUSE_NOT_APPLICABLE = (
    "n_gpu>1 is not supported for Chai-1. With --mode big, inputs up to the model's limit of 2048 tokens fit on one GPU"
)


def core():
    from ._core import ensure_importable

    ensure_importable()
    import importlib

    return importlib.import_module(CORE_MODULE)


def resolve(n_gpu, mode: Optional[str]) -> int:
    """Return the accepted GPU count, or raise `NGpuRefused` if above one."""
    M = core()
    p = M.check_n_gpu(1 if n_gpu is None else n_gpu)
    M.refuse_unless_big(p, mode)
    if p not in SUPPORTED:
        raise M.NGpuRefused(REFUSE_NOT_APPLICABLE)
    return p


def refusal(n_gpu, mode: Optional[str]) -> Optional[str]:
    """Return the rejection message, or None if accepted."""
    M = core()
    try:
        resolve(n_gpu, mode)
    except M.NGpuRefused as e:
        return str(e.reason)
    return None


def active_pairs(p: int) -> List[Tuple[str, object]]:
    """Return key-value pairs describing the GPU count and sharding scheme."""
    return core().active_pairs(int(p), SCHEME)


def active_fields(p: int) -> str:
    return core().active_fields(int(p), SCHEME)
