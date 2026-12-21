"""Fused Triton kernel for the ESM-family pair Transition.

Computes the ESM-family `transformers` fork's `Transition` in unchunked bf16 inference, with C = 256
and H = 4 C. LayerNorm statistics follow the fork's `_ln_stats_kernel`, then:

    a | b    = LayerNorm(x) @ W12
    h        = bf16( silu(a) * b )
    y          = bf16( h @ W3^T )                                        cuBLAS bf16 GEMM, fp32 accumulate over K = H ascending (torch.addmm's product)
    out        = bf16( x + y )                                           the addmm residual: the product is rounded to bf16 FIRST, then added (two roundings)

Each program handles one BM-row tile of x [M, 256]. Main loop over H in BH-chunks
(software-pipelined weight loads): the a|b columns of the chunk as ONE dot chain on the
column-interleaved packing [Wa|Wb] (column 2i = a_i, 2i+1 = b_i: each output element is its own K
chain, so the packing does not change a bit), h = bf16(silu(a)*b), acc += h @ W3T-chunk (fp32,
chained: the K association cuBLAS's non-split kernels use at these shapes on the 9.0 class --
measured). Epilogue ROUND-THEN-ADD: out = bf16(x + bf16(acc)). The sm_80 config instead adds x to
the fp32 accumulator and rounds once. `out` may alias `x`.

The kernel reproduces the fork's LayerNorm and first matmul. Normalization rounds to bf16 four
times. The first matmul accumulates in fp32 over four ascending 64-wide K chunks.
"""

import torch
import triton
import triton.language as tl

C_IN = 256
BK = 64
# Launch configs as (name, predicate, cfg), tried in order.
#
# The tiling does not enter the per-element operation order (every tiling measured gives identical
# bits); EPI does: the statement's library GEMM adds the residual after rounding the product on
# sm_90 and before rounding it on sm_80 (measured on each card), so each row names its epilogue (EPI
# is 0 if omitted).
ROWS = (
    (
        "sm90_bm128_bh32_w8_s3",
        lambda major, smem: major == 9 and smem >= 220 * 1024,
        {"BM": 128, "BH": 32, "num_warps": 8, "NSTAGE": 3},
    ),
    (
        "sm80_bm64_bh32_w4_s1",
        lambda major, smem: major == 8 and smem >= 96 * 1024,
        {"BM": 64, "BH": 32, "num_warps": 4, "NSTAGE": 1, "EPI": 1},
    ),
)


@triton.jit
def _row_sums(x):
    """Sum x from [4 quarters, rows, 32] down to [rows], two values at a time, rounding each sum to x's type."""
    # In each quarter, add the second half to the first until one value is left.
    for _ in tl.static_range(5):
        x = tl.sum(tl.reshape(x, [4, x.shape[1], 2, x.shape[2] // 2]), axis=2).to(x.dtype)
    # Add the quarters as (first + third) + (second + fourth).
    x = tl.sum(tl.reshape(x, [2, 2, x.shape[1]]), axis=0).to(x.dtype)
    return tl.sum(x, axis=0).to(x.dtype)


@triton.jit
def _ln_stats(X, offs_m, mrow, eps):
    """Return the mean and 1 / sqrt(variance + eps) of rows offs_m of X, a contiguous [M, 256] bf16 tensor.

    mrow says which rows exist. Follows `_ln_stats_kernel` in ESMFold2's fused_lnlin_swiglu.py (Biohub's fork of
    transformers), adding and rounding in the same order to give the same bits.
    """
    # Load each row as four quarters of 64 columns, and pair each even column with the next one.
    cols = tl.arange(0, 4)[:, None, None] * 64 + tl.arange(0, 64)[None, None, :]
    x = tl.load(X + offs_m[None, :, None] * 256 + cols, mask=mrow[None, :, None], other=0.0)
    even, odd = tl.split(tl.reshape(x, [4, x.shape[1], 32, 2]))

    # The sum for the mean is in bf16, and the sum for the variance in fp32.
    mean = _row_sums(even + odd).to(tl.float32) / 256
    even_centered = even - mean[None, :, None]
    odd_centered = odd - mean[None, :, None]
    var = _row_sums(tl.fma(even_centered, even_centered, odd_centered * odd_centered)) / 256
    rstd = 1.0 / tl.sqrt(var + eps)
    return mean.to(x.dtype), rstd.to(x.dtype)


# This function must stay identical to its copy in ef2_w4.py.
@triton.jit
def _xhat_chunk(X_ptr, LN_W_ptr, LN_B_ptr, mean, rstd, offs_m, M, stride_xm, stride_xk, kk: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, HAS_LN_BIAS: tl.constexpr):
    offs_k = kk + tl.arange(0, BLOCK_SIZE_K)
    x = tl.load(X_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk), mask=(offs_m[:, None] < M), other=0.0)
    ln_w = tl.load(LN_W_ptr + offs_k)
    if HAS_LN_BIAS:
        ln_b = tl.load(LN_B_ptr + offs_k)
        x_hat = ((x - mean[:, None]) * rstd[:, None]) * ln_w[None, :] + ln_b[None, :]
    else:
        x_hat = ((x - mean[:, None]) * rstd[:, None]) * ln_w[None, :]
    return x_hat


@triton.jit
def _esm_fused_exact_kernel(
    X, W12I, W3T, LNW, LNB, Out, M, eps,
    BM: tl.constexpr,
    BH: tl.constexpr,
    C_: tl.constexpr,
    H: tl.constexpr,
    NSTAGE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    EPI: tl.constexpr,
    INTERLEAVED: tl.constexpr,
):
    """Compute LayerNorm, SwiGLU and the output matmul for one BM-row tile of X.

    X and Out are [M, 256] bf16. Out must be contiguous, which `fused_transition` does not check.

    EPI 0: out = bf16(x + bf16(acc)) (the product rounded, then the residual added: the statement's
    addmm as its sm_90 GEMM rounds); EPI 1: out = bf16(fp32(x) + acc) (the residual added to the
    fp32 accumulator, one rounding: as its sm_80 GEMM rounds); the launch row names which one
    to use.
    """
    BK: tl.constexpr = 64
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    mrow = offs_m < M
    mean, rstd = _ln_stats(X, offs_m, mrow, eps)
    xh0 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 0, BK, True)
    xh1 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 64, BK, True)
    xh2 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 128, BK, True)
    xh3 = _xhat_chunk(X, LNW, LNB, mean, rstd, offs_m, M, C_, 1, 192, BK, True)
    offs_k = tl.arange(0, BK)
    offs_c = tl.arange(0, C_)
    offs_h = tl.arange(0, BH)
    acc = tl.zeros((BM, C_), dtype=tl.float32)
    if INTERLEAVED:
        offs_2h = tl.arange(0, 2 * BH)
        for j in tl.range(0, H // BH, num_stages=NSTAGE):
            col = 2 * (j * BH) + offs_2h
            w0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + col[None, :])
            w1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + col[None, :])
            w2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + col[None, :])
            w3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + col[None, :])
            ab = tl.zeros((BM, 2 * BH), dtype=tl.float32)
            ab = tl.dot(xh0, w0, ab)
            ab = tl.dot(xh1, w1, ab)
            ab = tl.dot(xh2, w2, ab)
            ab = tl.dot(xh3, w3, ab)
            a_acc, b_acc = tl.split(tl.reshape(ab, [BM, BH, 2]))
            sig = tl.sigmoid(a_acc)
            silu_a = a_acc * sig
            swiglu = silu_a * b_acc
            h = swiglu.to(tl.bfloat16)
            rows_h = j * BH + offs_h
            w3t = tl.load(W3T + rows_h[:, None] * C_ + offs_c[None, :])
            acc = tl.dot(h, w3t, acc)
    else:
        for j in tl.range(0, H // BH, num_stages=NSTAGE):
            cola = j * BH + offs_h
            colb = H + j * BH + offs_h
            wa0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + cola[None, :])
            wb0 = tl.load(W12I + (offs_k[:, None] + 0) * (2 * H) + colb[None, :])
            wa1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + cola[None, :])
            wb1 = tl.load(W12I + (offs_k[:, None] + 64) * (2 * H) + colb[None, :])
            wa2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + cola[None, :])
            wb2 = tl.load(W12I + (offs_k[:, None] + 128) * (2 * H) + colb[None, :])
            wa3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + cola[None, :])
            wb3 = tl.load(W12I + (offs_k[:, None] + 192) * (2 * H) + colb[None, :])
            a_acc = tl.zeros((BM, BH), dtype=tl.float32)
            b_acc = tl.zeros((BM, BH), dtype=tl.float32)
            a_acc = tl.dot(xh0, wa0, a_acc)
            b_acc = tl.dot(xh0, wb0, b_acc)
            a_acc = tl.dot(xh1, wa1, a_acc)
            b_acc = tl.dot(xh1, wb1, b_acc)
            a_acc = tl.dot(xh2, wa2, a_acc)
            b_acc = tl.dot(xh2, wb2, b_acc)
            a_acc = tl.dot(xh3, wa3, a_acc)
            b_acc = tl.dot(xh3, wb3, b_acc)
            sig = tl.sigmoid(a_acc)
            silu_a = a_acc * sig
            swiglu = silu_a * b_acc
            h = swiglu.to(tl.bfloat16)
            rows_h = j * BH + offs_h
            w3t = tl.load(W3T + rows_h[:, None] * C_ + offs_c[None, :])
            acc = tl.dot(h, w3t, acc)
    optr = Out + offs_m[:, None] * C_ + offs_c[None, :]
    if RESIDUAL:
        xres = tl.load(X + offs_m[:, None] * C_ + offs_c[None, :], mask=mrow[:, None], other=0.0)
        if EPI == 0:
            y = acc.to(tl.bfloat16)
            o = xres + y  # Rounds the same way as torch's bf16 add.
        else:
            o = (xres.to(tl.float32) + acc).to(tl.bfloat16)
        tl.store(optr, o, mask=mrow[:, None])
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=mrow[:, None])


def smem_optin(device=None):
    props = torch.cuda.get_device_properties(device)
    v = getattr(props, "shared_memory_per_block_optin", None)
    if not v:
        v = 232448 if props.major == 9 else (166912 if (props.major, props.minor) == (8, 0) else 101376)
    return int(v)


def select_cfg(device=None):
    """Return (cfg, name) for the device, or raise RuntimeError if no config applies."""
    props = torch.cuda.get_device_properties(device)
    smem = smem_optin(device)
    for name, pred, cfg in ROWS:
        if pred(props.major, smem):
            return dict(cfg), name
    raise RuntimeError(
        "no launch row for cc %d.%d with %d B shared memory (supported configurations: %s)"
        % (props.major, props.minor, smem, ", ".join(r[0] for r in ROWS))
    )


def pack_weights(W, interleaved=True):
    """Pack bf16 kernel operands: W12I [256, 2H], W3T [H, 256] and LayerNorm vectors."""
    wa, wb, wo = W.wa16, W.wb16, W.wo16  # [H, C], [H, C], [C, H]
    H, C = int(wa.shape[0]), int(wa.shape[1])
    if interleaved:
        w12i = torch.stack((wa.t(), wb.t()), dim=2).reshape(C, 2 * H).contiguous()
    else:
        w12i = torch.cat((wa.t(), wb.t()), dim=1).contiguous()
    return {
        "W12I": w12i,
        "W3T": wo.t().contiguous(),
        "ln_w16": W.ln_w.to(torch.bfloat16).contiguous(),
        "ln_b16": W.ln_b.to(torch.bfloat16).contiguous(),
        "H": H,
        "C": C,
        "eps": float(W.eps),
        "interleaved": bool(interleaved),
    }


def admits_shape(c, hidden, bh=32):
    return int(c) == C_IN and int(hidden) > 0 and int(hidden) % (2 * int(bh)) == 0


def fused_transition(x2d, pack, residual=True, out=None, cfg=None, epi=None):
    """Run the fused Transition on a contiguous [M, 256] bf16 tensor.

    Skips the residual add if `residual` is False.

    `epi`: the residual epilogue -- 0 = round the product to bf16, then add x (bf16 + bf16 -> bf16);
    1 = add x to the fp32 accumulator, round once; None = the launch row's EPI (the statement's
    library GEMM rounds differently per card: measured, recorded per row).
    """
    if cfg is None:
        cfg, _ = select_cfg(x2d.device)
    if epi is None:
        epi = cfg.get("EPI", 0)
    M, C = int(x2d.shape[0]), int(x2d.shape[1])
    H = pack["H"]
    if C != C_IN or pack["C"] != C_IN or not admits_shape(C, H, cfg["BH"]):
        raise RuntimeError(
            "unsupported shape: c=%d hidden=%d (c must be 256 and hidden a multiple of %d)" % (C, H, 2 * cfg["BH"])
        )
    if x2d.dtype != torch.bfloat16 or not x2d.is_contiguous():
        raise RuntimeError("x must be bf16 and contiguous")
    if out is None:
        out = torch.empty_like(x2d)
    if M == 0:
        return out
    grid = (triton.cdiv(M, cfg["BM"]),)
    _esm_fused_exact_kernel[grid](
        x2d, pack["W12I"], pack["W3T"], pack["ln_w16"], pack["ln_b16"], out, M, pack["eps"],
        BM=cfg["BM"],
        BH=cfg["BH"],
        C_=C_IN,
        H=H,
        NSTAGE=cfg["NSTAGE"],
        RESIDUAL=bool(residual),
        EPI=int(epi),
        INTERLEAVED=bool(pack["interleaved"]),
        num_warps=cfg["num_warps"],
    )
    return out
