"""Fused W12 projection and SwiGLU forward for the pair transition.

Call `engage()` before any CUDA-graph capture of the trunk.

ef2_kd3_gemmswiglu — refround_lean's W12 projection with the SwiGLU as its epilogue: ONE
Triton kernel computes, per [BM, BN] tile of the hidden activation, both halves of lin = x̂ @ W12ᵀ (two
fp32 accumulators over the W1 and the W2 columns of the same rows, K = d walked in BK steps from
zero, rounded to bf16 exactly where cuBLAS rounds its bf16 output) and applies refround_lean's
SwiGLU rounding chain (bf16(silu(x1)) · x2 -> bf16) in registers, storing only hidden [M, h].

The kernel keeps every rounding point of upstream and of the unfused path. It rounds lin (before the
SiLU), the SiLU output and the products to bf16. Only the fp32 accumulation order of the dot
products in the Triton MMA tiles may differ from cuBLAS's. As a result, lin may differ from cuBLAS's
by one bf16 ulp on a small fraction of elements.
"""

from __future__ import annotations

import torch
from torch import Tensor

import ef2_autograd_kernels as agk

__all__ = [
    "engage", "disable", "live", "stats", "describe", "hidden_for", "w12_swiglu_fwd", "KERNELS_OK", "NAME", "VERSION",
]

NAME = "ef2_kd3_gemmswiglu"
VERSION = "w12swiglu.1"

try:
    import triton
    import triton.language as tl
    from ef2_autograd_kernels import _k_exp, _k_div

    @triton.jit
    def _k_tile_ids(M, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, GROUP: tl.constexpr):
        """Map the program id to (row tile, column tile), grouping rows for L2 reuse."""
        pid = tl.program_id(0)
        num_m = tl.cdiv(M, BM)
        num_n: tl.constexpr = H // BN
        width: tl.constexpr = GROUP * num_n
        group_id = pid // width
        first_m = group_id * GROUP
        gsz = tl.minimum(num_m - first_m, GROUP)
        pid_m = first_m + ((pid % width) % gsz)
        pid_n = (pid % width) // gsz
        return pid_m, pid_n

    @triton.jit
    def _k_w12_swiglu_fwd(
        x_ptr,
        w_ptr,
        out_ptr,
        M,
        H: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP: tl.constexpr,
        NSTAGE: tl.constexpr,
    ):
        """Compute hidden [M, H] = silu(x W1^T) * (x W2^T), rounding to bf16 after each step.

        x [M, D] and W12 [2H, D] are row-major bf16. W12 is W1 stacked on W2.
        """
        pid_m, pid_n = _k_tile_ids(M, H, BM, BN, GROUP)
        rows = pid_m.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = rows < M
        cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in tl.range(0, D, BK, num_stages=NSTAGE):
            ks = (k0 + tl.arange(0, BK)).to(tl.int64)
            xk = tl.load(x_ptr + rows[:, None] * D + ks[None, :], mask=rmask[:, None], other=0.0)
            w1 = tl.load(w_ptr + cols[None, :] * D + ks[:, None])
            w2 = tl.load(w_ptr + (cols[None, :] + H) * D + ks[:, None])
            acc1 = tl.dot(xk, w1, acc1)
            acc2 = tl.dot(xk, w2, acc2)
        a = acc1.to(tl.bfloat16).to(tl.float32)  # lin is a bf16 tensor (cuBLAS out)
        b = acc2.to(tl.bfloat16).to(tl.float32)
        sv = _k_div(a, 1.0 + _k_exp(-a))  # Same formula as ATen silu, computed in fp32.
        s_bf = sv.to(tl.bfloat16).to(tl.float32)
        hv = s_bf * b
        tl.store(out_ptr + rows[:, None] * H + cols[None, :], hv.to(tl.bfloat16), mask=rmask[:, None])

    KERNELS_OK = True
    _IMPORT_ERR = None
except Exception as _e:  # pragma: no cover
    KERNELS_OK = False
    _IMPORT_ERR = _e

# Launch configs by compute capability, tuned at d = 256, h = 1024.
# sm_80 (torch 2.11 / triton 3.6): tensor-equal to cuBLAS W12 + the SwiGLU kernel at d = 256.
_CFG_SM80 = dict(bm=128, bn=64, bk=32, group=8, warps=4, stages=4)
_CFG_BY_CC = {(8, 0): _CFG_SM80}
CC_UNTUNED = "cc_untuned"
_STATE = dict(engaged=None, reason=None, reason_text=None, device=None, cc=None, cfg=None, prev=None)
STATS = {"calls": 0, "fallthrough_d": 0, "fallthrough_h": 0, "fallthrough_w12_layout": 0}


def _device_cc():
    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None


def cfg_for(cc=None):
    """Return (tile config, None) for `cc`, or (None, reason) if unsupported."""
    if not KERNELS_OK:
        return None, "kernels_unavailable"
    cc = _device_cc() if cc is None else tuple(cc)
    if cc is None:
        return None, "no_cuda"
    e = _CFG_BY_CC.get(cc)
    return (dict(e), None) if e is not None else (None, f"{CC_UNTUNED}:sm_{cc[0]}{cc[1]}")


def tile_word(cfg=None) -> str:
    c = cfg or _STATE.get("cfg") or {}
    return f"{c['bm']}x{c['bn']}x{c['bk']}g{c['group']}w{c['warps']}s{c['stages']}" if c else "none"


def w12_swiglu_fwd(xhat: Tensor, w12: Tensor, cfg: dict | None = None) -> Tensor:
    """Compute hidden [M, h] = SwiGLU(xhat @ W12^T).

    xhat [M, d] and W12 [2h, d] must be bf16 and contiguous.
    """
    c = cfg or _STATE.get("cfg") or cfg_for()[0] or _CFG_SM80
    M, D = xhat.shape
    H = w12.shape[0] // 2
    out = torch.empty((M, H), dtype=torch.bfloat16, device=xhat.device)
    grid = (triton.cdiv(M, c["bm"]) * (H // c["bn"]),)
    _k_w12_swiglu_fwd[grid](
        xhat,
        w12,
        out,
        M,
        H=H,
        D=D,
        BM=c["bm"],
        BN=c["bn"],
        BK=c["bk"],
        GROUP=c["group"],
        NSTAGE=c["stages"],
        num_warps=c["warps"],
    )
    return out


def _take(w: dict, d: int, c: dict) -> str | None:
    """Return None if the kernel supports this weight, else the fallback reason."""
    if d < 32 or d > 256 or (d & (d - 1)) != 0 or d % c["bk"] != 0:
        return "d"
    W12 = w["W12"]
    if (W12.shape[0] // 2) % c["bn"] != 0:
        return "h"
    if W12.dtype != torch.bfloat16 or not W12.is_contiguous():
        return "w12_layout"
    return None


def hidden_for(xhat: Tensor, w: dict):
    """Return hidden [M, h] from the fused kernel, or None to use the unfused path."""
    c = _STATE["cfg"]
    why = _take(w, xhat.shape[1], c) if c is not None else "not_live"
    if why is not None:
        STATS[f"fallthrough_{why}"] = STATS.get(f"fallthrough_{why}", 0) + 1
        return None
    STATS["calls"] += 1
    return w12_swiglu_fwd(xhat, w["W12"], c)


def engage(cc=None, cfg: dict | None = None) -> dict:
    """Install the fused kernel as the pair transition's W12 hook if this GPU has a config.

    Without a config, record the reason instead of raising. Returns describe().
    """
    entry, reason = cfg_for(cc)
    if cfg is not None and KERNELS_OK:
        entry, reason = dict(cfg), None
    _STATE["device"] = torch.cuda.get_device_name().replace(" ", "_") if torch.cuda.is_available() else None
    _STATE["cc"] = _device_cc() if cc is None else tuple(cc)
    if entry is None:
        _STATE.update(
            engaged=False,
            reason=reason,
            reason_text=(
                repr(_IMPORT_ERR)
                if reason == "kernels_unavailable"
                else f'{NAME} has no settings for this GPU ({reason})'
            ),
            cfg=None,
        )
        return describe()
    if agk.__dict__.get("_kd3_w12_swiglu") is not hidden_for:
        _STATE["prev"] = agk.__dict__.get("_kd3_w12_swiglu")
        agk._kd3_w12_swiglu = hidden_for
    _STATE.update(engaged=True, reason=None, reason_text=None, cfg=entry)
    return describe()


def disable(model=None) -> None:
    """Restore the previous hook without resetting counters."""
    if agk.__dict__.get("_kd3_w12_swiglu") is hidden_for:
        agk._kd3_w12_swiglu = _STATE.get("prev")
    _STATE.update(engaged=None, reason=None, reason_text=None, cfg=None, prev=None)


def live() -> bool:
    return bool(_STATE["engaged"]) and agk.__dict__.get("_kd3_w12_swiglu") is hidden_for


def stats() -> dict:
    fb = {k[len("fallthrough_") :]: int(v) for k, v in STATS.items() if k.startswith("fallthrough_") and v}
    return dict(served=int(STATS.get("calls", 0)), fallback=fb, installed=live())


def describe() -> dict:
    state = "on" if live() else ("stepped_aside" if _STATE["engaged"] is False else "off")
    cc = _STATE.get("cc")
    return dict(
        name=NAME,
        state=state,
        reason=_STATE["reason"],
        reason_text=_STATE["reason_text"],
        version=VERSION,
        device=_STATE["device"],
        cc=(f"sm_{cc[0]}{cc[1]}" if cc else None),
        tile=(tile_word() if state == "on" else None),
        **stats(),
    )


def reset() -> None:
    disable()
    for k in list(STATS):
        STATS[k] = 0
