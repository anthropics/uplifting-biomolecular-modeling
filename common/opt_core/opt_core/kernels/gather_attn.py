"""Fused index-set attention with an additive pair bias and optional output gate.

Each query attends only to the keys listed in `idx` [B or 1, LQ, k]. Entries of -1 are ignored, and
duplicates count once. The bias [B or 1, LQ, LK, H] is read in place, so no LQ x LK tensor
is allocated.

Numerics = the dense SDPA formulation's rounding points: q and k rounded to v.dtype before the
product (16-bit inputs pass unchanged), products, bias add, running max and sum in fp32, the
probabilities rounded to v.dtype before P.V, fp32 accumulation, output in v.dtype. Only the
summation order over keys differs from a fused SDPA kernel (chunks of KC listed keys, ascending): a
tolerance-tier replacement of the dense path, never bit-exact.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import torch

from opt_core.kernels import safe_settings as _safe
from opt_core.kernels import cell_words as _cw

try:  # Triton is optional so that the module imports on CPU-only installs.
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

__all__ = [
    "gather_attn", "supported", "reference", "Refusal", "CELLS", "CONFIGS", "ROWS_BY_CC", "cell_status", "cells_key",
    "launch_config", "candidate_allowed", "stats", "KERNEL_VERSION", "ALLOW_CANDIDATE_ENV", "HAVE_TRITON",
]

KERNEL_VERSION = "gather_attn/1.0"
STRATEGY = "F5.gather_attn"
ALLOW_CANDIDATE_ENV = "OPT_CORE_GATHER_ALLOW_CANDIDATE"

# (head dim, keys per query, v dtype) combinations verified against the fp32 reference.
CELLS = {
    (32, 128, "bfloat16"): "certified",
    (48, 32, "bfloat16"): "certified",
}
# Maps maximum head dim to (keys per step, queries per program, num_warps). All three affect the
# summation order, so keep them fixed.
CONFIGS = {32: (8, 16, 4), 64: (4, 16, 4), 128: (4, 16, 4)}
# Overrides of the two tables above by compute capability, keyed "<cc>|*" or "<cc>|<triton major.minor>".
ROWS_BY_CC: Dict[str, Dict[str, dict]] = {
    "8.0|*": {
        "cells": {(32, 128, "bfloat16"): "certified", (48, 32, "bfloat16"): "certified"},
        "configs": {32: (8, 16, 4), 64: (4, 16, 4), 128: (4, 16, 4)},
    },
}
_ROWS_RESOLVED: Dict[tuple, Optional[dict]] = {}

_STATS: Dict[str, int] = {
    "calls": 0,
    "served_certified": 0,
    "served_candidate": 0,
    "rows_sorted_here": 0,
    "max_transient_bytes": 0,
}


class Refusal(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"gather_attn does not support this call: {reason}" + (f" ({detail})" if detail else ""))
        self.reason = reason
        self.detail = detail


def candidate_allowed(flag: Optional[bool] = None) -> bool:
    """Return whether unverified shapes may run. `flag` overrides the environment variable."""
    return bool(flag) if flag is not None else os.environ.get(ALLOW_CANDIDATE_ENV, "") == "1"


_NET = _safe.SafeNet("gather_attn")


def _row(device=None) -> Optional[dict]:
    """Return the ROWS_BY_CC override for `device`, or None to use the defaults."""
    row = _safe.row_for_device(ROWS_BY_CC, device, None, cache=_ROWS_RESOLVED)
    if row is None and _NET.note() is None:
        _cw.name_default_row(_NET, ROWS_BY_CC, _safe.device_cc(device), _safe.triton_mm())
    return row


def cells_note(device=None) -> Optional[str]:
    _row(device)
    return _NET.note()


def cells_key(device=None) -> Optional[str]:
    return _safe.key_for_device(ROWS_BY_CC, device)


def cell_status(dh: int, k: int, v_dtype: torch.dtype, device=None) -> str:
    """Return "certified" if the table for `device` lists this combination, else "candidate"."""
    row = _row(device)
    cells = row["cells"] if row is not None else CELLS
    return cells.get((int(dh), int(k), str(v_dtype).replace("torch.", "")), "candidate")


def launch_config(dh: int, device=None) -> Tuple[int, int, int]:
    """Return (KC, BQ, num_warps) for head dim `dh` on `device`."""
    cls = _dh_class(dh)
    row = _row(device)
    return tuple((row["configs"] if row is not None else CONFIGS).get(cls, CONFIGS[cls]))


def stats() -> Dict[str, int]:
    return dict(_STATS)


def _dh_class(dh: int) -> int:
    return 32 if dh <= 32 else 64 if dh <= 64 else 128


def supported(q, k, v, bias, idx, n_head: int, gate=None, allow_candidate: Optional[bool] = None) -> Optional[str]:
    """Return None if the call is supported, else a short rejection reason."""
    if not HAVE_TRITON:
        return "no-triton"
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda and idx.is_cuda):
        return "not-cuda"
    if v.dtype not in (torch.bfloat16, torch.float16):
        return f"v-dtype-{v.dtype}".replace("torch.", "")
    if q.dtype not in (torch.float32, torch.bfloat16, torch.float16) or k.dtype != q.dtype:
        return f"qk-dtype-{q.dtype}".replace("torch.", "")
    if idx.dtype != torch.int32:
        return "idx-not-int32"
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or n_head < 1
        or q.shape[-1] % n_head
        or k.shape[-1] != q.shape[-1]
        or v.shape != k.shape
        or k.shape[0] != q.shape[0]
    ):
        return "layout"
    dh = q.shape[-1] // n_head
    if dh > 128:
        return f"head-dim-{dh}"
    if (
        q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or idx.stride(-1) != 1
        or (gate is not None and gate.stride(-1) != 1)
    ):
        return "non-unit-last-stride"
    B, LQ, C = q.shape
    LK = k.shape[1]
    if bias.ndim != 4 or bias.shape[-1] != n_head:
        return "bias-layout"
    if bias.shape[0] not in (1, B) or bias.shape[1] != LQ or bias.shape[2] != LK:
        return "bias-shape"
    if idx.ndim != 3 or idx.shape[0] not in (1, B) or idx.shape[1] != LQ or idx.shape[2] < 1:
        return "idx-shape"
    if gate is not None and tuple(gate.shape) != (B, LQ, C):
        return "gate-shape"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, bias) if t.is_floating_point()):
        return "grad"
    if cell_status(dh, idx.shape[2], v.dtype, q.device) != "certified" and not candidate_allowed(allow_candidate):
        return _cw.with_off(f"cell-uncertified:dh{dh}/k{idx.shape[2]}/{str(v.dtype).replace('torch.', '')}")
    return None


if HAVE_TRITON:

    @triton.jit
    def _gather_attn_fwd(
        Q, K, V, Bias, Idx, Gate, Out,
        sqb, sqm, skb, skn, svb, svn,
        sbb, sbi, sbj, sbh,
        sib, sim,
        sgb, sgm, sob, som,
        LQ, KTOT, qk_scale,
        HEAD_DIM: tl.constexpr,
        DPAD: tl.constexpr,
        BQ: tl.constexpr,
        KC: tl.constexpr,
        HAS_GATE: tl.constexpr,
        ROUND_QK: tl.constexpr,
    ):
        # One program handles BQ queries of one (batch, head). Batch is the slowest grid axis to keep K and V in L2.
        pid_q = tl.program_id(0)
        h = tl.program_id(1)
        h64 = h.to(tl.int64)
        b64 = tl.program_id(2).to(tl.int64)
        rows = pid_q * BQ + tl.arange(0, BQ)
        row_ok = rows < LQ
        rows64 = rows.to(tl.int64)
        offs_e = tl.arange(0, DPAD)
        e_ok = offs_e < HEAD_DIM
        col0 = h * HEAD_DIM

        q = tl.load(
            Q + b64 * sqb + rows64[:, None] * sqm + col0 + offs_e[None, :],
            mask=row_ok[:, None] & e_ok[None, :],
            other=0.0,
        )
        if ROUND_QK:
            q = q.to(V.dtype.element_ty)
        q = q.to(tl.float32)

        NEG: tl.constexpr = -1.0e30
        m_i = tl.zeros([BQ], dtype=tl.float32) + NEG
        l_i = tl.zeros([BQ], dtype=tl.float32)
        acc = tl.zeros([BQ, DPAD], dtype=tl.float32)

        idx_row = Idx + b64 * sib + rows64[:, None] * sim
        k_base = K + b64 * skb + col0
        v_base = V + b64 * svb + col0
        # Use int64 because the bias head stride can be as large as LQ * LK.
        bias_row = Bias + b64 * sbb + rows64[:, None] * sbi + h64 * sbh

        for kc in range(0, KTOT, KC):
            jj = kc + tl.arange(0, KC)
            j_ok = jj < KTOT
            valid = row_ok[:, None] & j_ok[None, :]
            idx = tl.load(idx_row + jj[None, :], mask=valid, other=-1)
            prev = tl.load(idx_row + (jj[None, :] - 1), mask=valid & (jj[None, :] >= 1), other=-1)
            valid = valid & (idx >= 0) & (idx != prev)  # Mask -1 padding and adjacent duplicates in sorted rows.
            idx64 = tl.where(valid, idx, 0).to(tl.int64)
            kg = tl.load(
                k_base + idx64[:, :, None] * skn + offs_e[None, None, :],
                mask=valid[:, :, None] & e_ok[None, None, :],
                other=0.0,
            )
            if ROUND_QK:
                kg = kg.to(V.dtype.element_ty)
            s = tl.sum(q[:, None, :] * kg.to(tl.float32), 2) * qk_scale
            bg = tl.load(bias_row + idx64 * sbj, mask=valid, other=0.0).to(tl.float32)
            s = tl.where(valid, s + bg, NEG)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            vg = tl.load(
                v_base + idx64[:, :, None] * svn + offs_e[None, None, :],
                mask=valid[:, :, None] & e_ok[None, None, :],
                other=0.0,
            )
            pr = p.to(V.dtype.element_ty).to(tl.float32)
            acc = acc * alpha[:, None] + tl.sum(pr[:, :, None] * vg.to(tl.float32), 1)
            m_i = m_new

        out = acc / l_i[:, None]
        if HAS_GATE:
            g = tl.load(
                Gate + b64 * sgb + rows64[:, None] * sgm + col0 + offs_e[None, :],
                mask=row_ok[:, None] & e_ok[None, :],
                other=0.0,
            )
            out = out * g.to(tl.float32)
        tl.store(
            Out + b64 * sob + rows64[:, None] * som + col0 + offs_e[None, :],
            out.to(Out.dtype.element_ty),
            mask=row_ok[:, None] & e_ok[None, :],
        )


def gather_attn(
    q,
    k,
    v,
    bias,
    idx,
    n_head: int,
    gate=None,
    scale: Optional[float] = None,
    out=None,
    *,
    ensure_sorted: bool = True,
    allow_candidate: Optional[bool] = None,
    round_qk: bool = True,
):
    """Compute index-set attention and return `out` [B, LQ, H*dh] in v.dtype.

    Raises `Refusal` on unsupported inputs instead of falling back. With ensure_sorted=False, `idx`
    rows must already be sorted.
    """
    why = supported(q, k, v, bias, idx, n_head, gate=gate, allow_candidate=allow_candidate)
    if why is not None:
        raise Refusal(
            why,
            (
                f"q{tuple(q.shape)}:{q.dtype} k{tuple(k.shape)} v:{v.dtype} bias{tuple(bias.shape)} "
                f"idx{tuple(idx.shape)}:{idx.dtype} H={n_head}"
            ).replace("torch.", ""),
        )
    B, LQ, C = q.shape
    dh = C // n_head
    KTOT = idx.shape[2]
    if ensure_sorted and KTOT > 1 and not bool((idx[..., 1:] >= idx[..., :-1]).all()):
        idx = torch.sort(idx, dim=-1).values.contiguous()
        _STATS["rows_sorted_here"] += 1
    KC, BQ, NW = launch_config(dh, q.device)
    DPAD = max(16, triton.next_power_of_2(dh))
    if out is None:
        out = torch.empty((B, LQ, C), dtype=v.dtype, device=q.device)
        _STATS["max_transient_bytes"] = max(_STATS["max_transient_bytes"], out.numel() * out.element_size())
    elif tuple(out.shape) != (B, LQ, C) or out.stride(-1) != 1 or not out.is_cuda:
        raise Refusal("out-layout", f"out{tuple(out.shape)}")
    scale = (1.0 / math.sqrt(dh)) if scale is None else float(scale)
    g = gate if gate is not None else out
    grid = (triton.cdiv(LQ, BQ), n_head, B)
    _gather_attn_fwd[grid](
        q, k, v, bias, idx, g, out,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        0 if bias.shape[0] == 1 else bias.stride(0), bias.stride(1), bias.stride(2), bias.stride(3),
        0 if idx.shape[0] == 1 else idx.stride(0), idx.stride(1),
        g.stride(0), g.stride(1), out.stride(0), out.stride(1),
        LQ, KTOT, scale,
        HEAD_DIM=dh,
        DPAD=DPAD,
        BQ=BQ,
        KC=KC,
        HAS_GATE=gate is not None,
        ROUND_QK=round_qk,
        num_warps=NW,
        num_stages=2,
    )
    _STATS["calls"] += 1
    _STATS["served_certified" if cell_status(dh, KTOT, v.dtype, q.device) == "certified" else "served_candidate"] += 1
    return out


def reference(
    q,
    k,
    v,
    bias,
    idx,
    n_head: int,
    gate=None,
    scale: Optional[float] = None,
    dtype=torch.float32,
    round_qk: bool = False,
):
    """Compute the same op densely with a [B, LQ, LK] mask, on any device."""
    B, LQ, C = q.shape
    LK = k.shape[1]
    dh = C // n_head
    scale = (1.0 / math.sqrt(dh)) if scale is None else float(scale)
    ib = idx.shape[0]
    valid = torch.zeros((ib, LQ, LK + 1), dtype=torch.bool, device=q.device)  # Column LK absorbs the -1 padding.
    valid.scatter_(2, torch.where(idx < 0, LK, idx).to(torch.int64), True)
    valid = valid[..., :LK].expand(B, -1, -1)
    if round_qk:
        q, k = q.to(v.dtype), k.to(v.dtype)
    qh = q.to(dtype).reshape(B, LQ, n_head, dh).transpose(1, 2)
    kh = k.to(dtype).reshape(B, LK, n_head, dh).transpose(1, 2)
    vh = v.to(dtype).reshape(B, LK, n_head, dh).transpose(1, 2)
    s = qh @ kh.transpose(-1, -2) * scale + bias.to(dtype).permute(0, 3, 1, 2)
    s = s.masked_fill(~valid[:, None], float("-inf"))
    o = (torch.softmax(s, -1) @ vh).transpose(1, 2).reshape(B, LQ, C)
    if gate is not None:
        o = o * gate.to(dtype)
    return o.contiguous()
