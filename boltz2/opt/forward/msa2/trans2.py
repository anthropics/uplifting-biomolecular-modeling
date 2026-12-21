"""Fused Triton kernel for the Boltz-2 Transition with dim 64 and hidden 256.

Hidden activations stay on chip. The upstream code is at transition.py:67-78. Mode 0 rounds less
often than upstream. Callers must ensure eval mode and active bf16 CUDA autocast, which `supported`
does not check.

MODE=1 ('mimic') repeats every upstream rounding point. It rounds to bf16 after fc1, fc2, SiLU
(a/(1+expf(-a)) in fp32), the product, each fc3 chunk and each partial sum. The hidden chunk size is
the caller's chunk_size (32 at inference, or None if unchunked). Bitwise = stock IFF the tensor-core
K-reduction order of tl.dot equals cuBLAS's for K=64 / K=32 bf16 -> fp32 — an EMPIRICAL property
checked per (shape class, card, library pin) by
boltz2_opt/tests/test_msa2_trans2.py::test_mode1_bitwise_equals_stock; the adapter serves MODE=1 in
the exact tier only when its own run-time check has passed on the card (else the stock
statements serve).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


try:
    from triton.language.extra import libdevice as _ld
except Exception:  # Fallback import path for older Triton versions.
    from triton.language.extra.cuda import libdevice as _ld


@triton.jit
def _silu_mul(a, b, MODE: tl.constexpr):
    if MODE == 1:
        # This repeats upstream's silu(bf16(fc1)) * bf16(fc2) and ATen's bf16 SiLU, x / (1.0f +
        # expf(-x)). The SiLU and the product are each computed in fp32 and rounded to bf16. expf
        # comes from the CUDA math library (libdevice __nv_expf). The division must be
        # IEEE div.rn.f32.
        a16 = a.to(tl.bfloat16).to(tl.float32)
        b16 = b.to(tl.bfloat16).to(tl.float32)
        s = tl.div_rn(a16, 1.0 + _ld.exp(-a16))
        s16 = s.to(tl.bfloat16).to(tl.float32)
        return (s16 * b16).to(tl.bfloat16)
    else:
        s = a / (1.0 + tl.exp(-a))
        return (s * b).to(tl.bfloat16)


@triton.jit(do_not_specialize=["M"])
def _trans2_kernel(
    X, OUT, LNW, LNB, W1, W2, W3, M, eps,
    C: tl.constexpr,
    H: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    MODE: tl.constexpr,
    LN_IN_KERNEL: tl.constexpr,
):
    # X: [M, C] bf16 or fp32. OUT: [M, C] bf16. W1, W2: [H, C]. W3: [C, H].
    pid = tl.program_id(0)
    rows = pid.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    rmask = rows < M
    cols = tl.arange(0, C)
    xp = X + rows[:, None] * C + cols[None, :]
    x = tl.load(xp, mask=rmask[:, None], other=0.0).to(tl.float32)
    if LN_IN_KERNEL:
        mean = tl.sum(x, axis=1) / C
        xc = x - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / C
        rstd = 1.0 / tl.sqrt(var + eps)
        lnw = tl.load(LNW + cols).to(tl.float32)
        lnb = tl.load(LNB + cols).to(tl.float32)
        xh = xc * rstd[:, None] * lnw[None, :] + lnb[None, :]
        xb = xh.to(tl.bfloat16)
    else:
        xb = x.to(tl.bfloat16)
    hk = tl.arange(0, HC)
    if MODE == 1:
        out16 = tl.zeros((BM, C), dtype=tl.bfloat16)
    acc = tl.zeros((BM, C), dtype=tl.float32)
    for h0 in tl.static_range(0, H, HC):
        w1t = tl.load(W1 + (h0 + hk)[None, :] * C + cols[:, None])
        w2t = tl.load(W2 + (h0 + hk)[None, :] * C + cols[:, None])
        a = tl.dot(xb, w1t)
        b = tl.dot(xb, w2t)
        g = _silu_mul(a, b, MODE)
        w3t = tl.load(W3 + cols[None, :] * H + (h0 + hk)[:, None])
        if MODE == 1:
            part = tl.dot(g, w3t).to(tl.bfloat16)  # fc3 slice GEMM -> bf16 (cuBLAS epilogue rounding)
            if h0 == 0:
                out16 = part
            else:
                out16 = (out16.to(tl.float32) + part.to(tl.float32)).to(tl.bfloat16)
        else:
            acc = tl.dot(g, w3t, acc)
    if MODE == 1:
        res = out16
    else:
        res = acc.to(tl.bfloat16)
    tl.store(OUT + rows[:, None] * C + cols[None, :], res, mask=rmask[:, None])


_WCACHE = {}


def _weights(module):
    """Return cached bf16 weights and fp32 LayerNorm parameters for a module.

    Assumes frozen weights. In-place weight updates are not detected.
    """
    key = id(module)
    ent = _WCACHE.get(key)
    w1 = module.fc1.weight
    if ent is not None and ent["ref"] is module and ent["ptr"] == w1.data_ptr() and ent["dev"] == w1.device:
        return ent
    ent = {
        "ref": module,
        "ptr": w1.data_ptr(),
        "dev": w1.device,
        "w1": module.fc1.weight.detach().to(torch.bfloat16).contiguous(),
        "w2": module.fc2.weight.detach().to(torch.bfloat16).contiguous(),
        "w3": module.fc3.weight.detach().to(torch.bfloat16).contiguous(),
        "lnw": module.norm.weight.detach().float().contiguous(),
        "lnb": module.norm.bias.detach().float().contiguous(),
        "eps": float(module.norm.eps),
    }
    _WCACHE[key] = ent
    return ent


def supported(module, x, chunk_size) -> str | None:
    """Return None if the kernel supports this call, else a fallback reason."""
    if x.shape[-1] != 64 or module.fc1.weight.shape != (256, 64) or module.fc3.weight.shape != (64, 256):
        return "dims"
    if x.dtype not in (torch.bfloat16, torch.float32):
        return "dtype"
    if not x.is_cuda:
        return "device"
    if getattr(module.norm, "weight", None) is None or getattr(module.norm, "bias", None) is None:
        return "ln_affine"
    return None


def transition64(
    module,
    x: torch.Tensor,
    chunk_size=None,
    mode: int = 0,
    BM: int = 64,
    HC: int = 32,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Run Transition(dim=64, hidden=256) with a fused kernel and return bf16."""
    C, H = 64, 256
    shp = x.shape
    if mode == 1:
        x = module.norm(x)  # Use upstream's LayerNorm so that mode 1 can match bitwise.
    x2 = x.reshape(-1, C)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    w = _weights(module)
    out = torch.empty((M, C), device=x.device, dtype=torch.bfloat16)
    if M == 0:
        return out.reshape(shp)
    # Mode 1 chunks the hidden dimension the same way as upstream.
    hc = HC if mode == 0 else (int(chunk_size) if chunk_size else H)
    grid = (triton.cdiv(M, BM),)
    _trans2_kernel[grid](
        x2, out, w["lnw"], w["lnb"], w["w1"], w["w2"], w["w3"], M, w["eps"],
        C=C,
        H=H,
        HC=hc,
        BM=BM,
        MODE=mode,
        LN_IN_KERNEL=(mode == 0),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out.reshape(shp)
