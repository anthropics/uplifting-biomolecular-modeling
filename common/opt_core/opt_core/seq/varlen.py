"""Build varlen attention metadata from host-known lengths without device-to-host syncs."""

from __future__ import annotations

import operator
from typing import Any, Dict, List, Sequence, Tuple

from ..report import kv

MAX_DENSE_SHAPES = 64  # Max cached shapes. Never evicted, since a CUDA graph may read a cached tensor.
_CU = {}
COUNTERS = {"cu_built": 0, "cu_hits": 0, "cu_uncached": 0, "cu_lengths": 0, "unpad_dense": 0, "pad_dense": 0}


def _torch():
    from .numerics import require_torch

    return require_torch()


def dense_offsets(batch: int, seqlen: int) -> List[int]:
    b, n = int(batch), int(seqlen)
    if b < 0 or n < 0:
        raise ValueError(f"dense_offsets: batch={batch} seqlen={seqlen}")
    return [i * n for i in range(b + 1)]


def offsets_from_lengths(lengths: Sequence[int]) -> Tuple[List[int], int]:
    """Return (cu_seqlens, max_seqlen) from per-sequence lengths given as host ints."""
    cu = [0]
    mx = 0
    for x in lengths:
        if type(x) is not int:
            if hasattr(x, "device") or hasattr(x, "data_ptr"):
                raise TypeError(
                    "offsets_from_lengths: lengths must be host ints, not device tensors. Pass "
                    "the lengths from the tokenizer."
                )
            x = operator.index(x)  # Rejects floats.
        if x < 0:
            raise ValueError(f"offsets_from_lengths: negative length {x}")
        cu.append(cu[-1] + x)
        mx = x if x > mx else mx
    return cu, mx


def _int32(values: List[int], device: Any):
    torch = _torch()
    return torch.tensor(values, dtype=torch.int32, device=device)


def dense_cu_seqlens(batch: int, seqlen: int, device: Any):
    """Return int32 cu_seqlens [batch + 1] for a dense batch, cached per shape."""
    k = (int(batch), int(seqlen), str(device))
    t = _CU.get(k)
    if t is not None:
        COUNTERS["cu_hits"] += 1
        return t
    t = _int32(dense_offsets(batch, seqlen), device)
    if len(_CU) < MAX_DENSE_SHAPES:
        _CU[k] = t
        COUNTERS["cu_built"] += 1
    else:
        COUNTERS["cu_uncached"] += 1
    return t


def cu_seqlens_from_lengths(lengths: Sequence[int], device: Any) -> Tuple[Any, int]:
    cu, mx = offsets_from_lengths(lengths)
    COUNTERS["cu_lengths"] += 1
    return _int32(cu, device), int(mx)


def unpad_dense(*xs: Any) -> Tuple:
    out = []
    for x in xs:
        b, n = int(x.shape[0]), int(x.shape[1])
        out.append(x.reshape(b * n, *tuple(x.shape[2:])))
    COUNTERS["unpad_dense"] += 1
    return tuple(out)


def pad_dense(h: Any, batch: int, seqlen: int) -> Any:
    b, n = int(batch), int(seqlen)
    if int(h.shape[0]) != b * n:
        raise ValueError(
            f"pad_dense: got {int(h.shape[0])} rows, expected batch*seqlen={b}*{n}. Use the model's pad_input for "
            "batches that are not dense."
        )
    COUNTERS["pad_dense"] += 1
    return h.reshape(b, n, *tuple(h.shape[1:]))


def clear() -> None:
    """Drop cached tensors.

    Don't call while a captured CUDA graph may read them.
    """
    _CU.clear()


def census() -> dict:
    return dict(COUNTERS, cached=len(_CU))


def served() -> str:
    d = (COUNTERS["cu_built"] + COUNTERS["cu_hits"] + COUNTERS["cu_uncached"]) > 0
    g = COUNTERS["cu_lengths"] > 0
    return "both" if d and g else "dense" if d else "lengths" if g else "none"


def line_fields() -> Dict[str, str]:
    out = {
        "varlen": served(),
        "cu_built": str(COUNTERS["cu_built"]),
        "cu_hits": str(COUNTERS["cu_hits"]),
        "cu_lengths": str(COUNTERS["cu_lengths"]),
    }
    if COUNTERS["cu_uncached"]:
        out["cu_uncached"] = str(COUNTERS["cu_uncached"])
    return out


def line() -> str:
    return kv(*line_fields().items())
