"""Triton kernels for MSA pair-weighted averaging.

Reproduces upstream's MSAPairWeightedAveraging(c_m=128, c=8, c_z=256, n_heads=8).forward(m, z) and
PairWeightedAveraging(c_m=64, c_z=128, c_h=32, num_heads=8).forward(m, z, mask, chunk_heads).

Per head, the weighted average is one GEMM w[i, j] @ v[j, (s, c)]. Outputs are close to upstream's
but not identical, since tiling and LayerNorm statistics differ.
"""

import torch, triton, triton.language as tl
import torch.nn.functional as F


@triton.jit(do_not_specialize=['S'])  # Avoid recompiling when the MSA depth changes.
def _pwa_core_kernel(
    V, W, G, O, S, N, H: tl.constexpr, C: tl.constexpr, BS: tl.constexpr, BI: tl.constexpr, BJ: tl.constexpr
):
    # V, G, O: [S, N, H*C] bf16. W: [H, N, N] bf16, softmax over j.
    pid_s = tl.program_id(0).to(tl.int64)  # Use int64 so element offsets cannot overflow int32.
    pid_i = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    ss = s0 + tl.arange(0, BS)
    ii = i0 + tl.arange(0, BI)
    cc = tl.arange(0, C)
    smask = ss < S
    imask = ii < N
    HC: tl.constexpr = H * C
    for h in range(0, H):
        acc = tl.zeros((BI, BS * C), dtype=tl.float32)
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            w_t = tl.load(W + (h * N + ii)[:, None] * N + jj[None, :], mask=imask[:, None] & jmask[None, :], other=0.0)
            v3 = tl.load(
                V + (ss[None, :, None] * N + jj[:, None, None]) * HC + h * C + cc[None, None, :],
                mask=jmask[:, None, None] & smask[None, :, None],
                other=0.0,
            )
            acc += tl.dot(w_t, tl.reshape(v3, (BJ, BS * C)))
        wv16 = acc.to(tl.bfloat16)  # Round to bf16 as upstream's einsum does.
        g3 = tl.load(
            G + (ss[None, :, None] * N + ii[:, None, None]) * HC + h * C + cc[None, None, :],
            mask=imask[:, None, None] & smask[None, :, None],
            other=0.0,
        )
        g2 = tl.reshape(g3, (BI, BS * C))
        # Gate product in fp32, rounded once to bf16 as upstream does.
        o = (g2.to(tl.float32) * wv16.to(tl.float32)).to(tl.bfloat16)
        o3 = tl.reshape(o, (BI, BS, C))
        tl.store(
            O + (ss[None, :, None] * N + ii[:, None, None]) * HC + h * C + cc[None, None, :],
            o3,
            mask=imask[:, None, None] & smask[None, :, None],
        )


# Variant that expects W zero-padded to whole tiles and swaps the grid axes for L2 reuse of V.
# The optional fused sigmoid is computed in fp32 in the epilogue, rounded to bf16 like torch's
# bf16 sigmoid.
@triton.jit(do_not_specialize=['S'])
def _pwa_core_kernel_v2(
    V, W, G, O, S, N, NPI, NPJ,
    H: tl.constexpr,
    C: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    FUSE_SIG: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)  # Accumulator column index, kk = ks * C + kc.
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (N * HC) + kc
    for h in range(0, H):
        acc = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow = W + (h * NPI + ii) * NPJ  # No mask needed: padded rows and columns are in bounds and zero.
        vbase = V + vcol + h * C
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            w_t = tl.load(wrow[:, None] + jj[None, :])
            v_t = tl.load(vbase[None, :] + jj[:, None] * HC, mask=jmask[:, None] & smask[None, :], other=0.0)
            acc = tl.dot(w_t, v_t, acc)
        wv16 = acc.to(tl.bfloat16)
        goff = (ss[None, :] * N + ii[:, None]) * HC + h * C + kc[None, :]
        gmask = imask[:, None] & smask[None, :]
        g = tl.load(G + goff, mask=gmask, other=0.0)
        if FUSE_SIG:
            g = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        o = (g.to(tl.float32) * wv16.to(tl.float32)).to(tl.bfloat16)
        tl.store(O + goff, o, mask=gmask)


# Variant that processes two heads per iteration to use whole cache lines of V when C = 32.
@triton.jit(do_not_specialize=['S'])
def _pwa_core_kernel_hp(
    V, W, G, O, S, N, NPI, NPJ,
    H: tl.constexpr,
    C: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    FUSE_SIG: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (N * HC) + kc
    for hp in range(0, H // 2):
        h0 = 2 * hp
        acc0 = tl.zeros((BI, BSC), dtype=tl.float32)
        acc1 = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow0 = W + (h0 * NPI + ii) * NPJ
        wrow1 = wrow0 + NPI.to(tl.int64) * NPJ
        vbase0 = V + vcol + h0 * C
        vbase1 = vbase0 + C
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            vm = jmask[:, None] & smask[None, :]
            w0 = tl.load(wrow0[:, None] + jj[None, :])
            w1 = tl.load(wrow1[:, None] + jj[None, :])
            v0 = tl.load(vbase0[None, :] + jj[:, None] * HC, mask=vm, other=0.0)
            v1 = tl.load(vbase1[None, :] + jj[:, None] * HC, mask=vm, other=0.0)
            acc0 = tl.dot(w0, v0, acc0)
            acc1 = tl.dot(w1, v1, acc1)
        gmask = imask[:, None] & smask[None, :]
        goff0 = (ss[None, :] * N + ii[:, None]) * HC + h0 * C + kc[None, :]
        g0 = tl.load(G + goff0, mask=gmask, other=0.0)
        g1 = tl.load(G + goff0 + C, mask=gmask, other=0.0)
        if FUSE_SIG:
            g0 = tl.sigmoid(g0.to(tl.float32)).to(tl.bfloat16)
            g1 = tl.sigmoid(g1.to(tl.float32)).to(tl.bfloat16)
        o0 = (g0.to(tl.float32) * acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        o1 = (g1.to(tl.float32) * acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(O + goff0, o0, mask=gmask)
        tl.store(O + goff0 + C, o1, mask=gmask)


# Variant that reads V in head-major layout [S, H, N, C].
@triton.jit(do_not_specialize=['S'])
def _pwa_core_kernel_hm(
    V, W, G, O, S, N, NPI, NPJ,
    H: tl.constexpr,
    C: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    FUSE_SIG: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (H * N * C) + kc  # Head-major offset: ((s*H + h)*N + j)*C + c.
    for h in range(0, H):
        acc = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow = W + (h * NPI + ii) * NPJ
        vbase = V + vcol + h * (N * C)
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            w_t = tl.load(wrow[:, None] + jj[None, :])
            v_t = tl.load(vbase[None, :] + jj[:, None] * C, mask=jmask[:, None] & smask[None, :], other=0.0)
            acc = tl.dot(w_t, v_t, acc)
        wv16 = acc.to(tl.bfloat16)
        goff = (ss[None, :] * N + ii[:, None]) * HC + h * C + kc[None, :]
        gmask = imask[:, None] & smask[None, :]
        g = tl.load(G + goff, mask=gmask, other=0.0)
        if FUSE_SIG:
            g = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        o = (g.to(tl.float32) * wv16.to(tl.float32)).to(tl.bfloat16)
        tl.store(O + goff, o, mask=gmask)


# Fused prologue: LayerNorm, proj_m and proj_g with optional sigmoid.
#
# LayerNorm statistics are two-pass fp32 rather than torch's Welford, so results can differ
# slightly. The kernel computes y = w * (rstd * (x - mean)) + b in torch's op order.
@triton.jit(do_not_specialize=['M'])
def _ln_vg_kernel(
    X, LNW, LNB, WVT, WGT, V, G, M, eps,
    D: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    SIG: tl.constexpr,
    WITH_G: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    dd = tl.arange(0, D)
    cc = tl.arange(0, HC)
    x = tl.load(X + rows[:, None] * D + dd[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / D
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / D
    rstd = tl.rsqrt(var + eps)
    w = tl.load(LNW + dd).to(tl.float32)
    b = tl.load(LNB + dd).to(tl.float32)
    # Round to bf16 as autocast does before the GEMM.
    y = (w[None, :] * (rstd[:, None] * xc) + b[None, :]).to(tl.bfloat16)
    wv = tl.load(WVT + dd[:, None] * HC + cc[None, :])
    v = tl.dot(y, wv).to(tl.bfloat16)
    tl.store(V + rows[:, None] * HC + cc[None, :], v, mask=rmask[:, None])
    if WITH_G:
        wg = tl.load(WGT + dd[:, None] * HC + cc[None, :])
        g = tl.dot(y, wg).to(tl.bfloat16)
        if SIG:
            g = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        tl.store(G + rows[:, None] * HC + cc[None, :], g, mask=rmask[:, None])


def ln_proj_vg(m, ln, w_v, w_g, sig=True, BM=64, num_warps=8, num_stages=2, with_g=True):
    """Apply LayerNorm and the proj_m and proj_g projections in one kernel.

    m: [..., D], w_v and w_g: [HC, D]. Returns (v, g) as [..., HC] bf16. With `sig`, g is passed
    through sigmoid. g is None unless `with_g`.
    """
    D = m.shape[-1]
    HC = w_v.shape[0]
    x = m.reshape(-1, D)
    if not x.is_contiguous():
        x = x.contiguous()
    M = x.shape[0]
    wvt = w_v.detach().to(torch.bfloat16).t().contiguous()  # Cast the weights to bf16 as autocast does.
    wgt = w_g.detach().to(torch.bfloat16).t().contiguous()
    lw = ln.weight.detach().float().contiguous()
    lb = ln.bias.detach().float().contiguous()
    v = torch.empty((M, HC), dtype=torch.bfloat16, device=m.device)
    g = torch.empty_like(v) if with_g else v
    _ln_vg_kernel[(triton.cdiv(M, BM),)](
        x, lw, lb, wvt, wgt, v, g, M, float(ln.eps),
        D=D,
        HC=HC,
        BM=BM,
        SIG=bool(sig),
        WITH_G=bool(with_g),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if not with_g:
        return v.view(*m.shape[:-1], HC), None
    return v.view(*m.shape[:-1], HC), g.view(*m.shape[:-1], HC)


# Kernels with proj_o fused into the epilogue, accumulating over heads in fp32. Upstream's chunked
# path accumulates heads in bf16 instead. _pwa_fohp_kernel handles two heads per iteration.
@triton.jit(do_not_specialize=['S'])
def _pwa_fo_kernel(
    V, W, G, WOT, OUT, S, N, NPI, NPJ,
    H: tl.constexpr,
    C: tl.constexpr,
    CM: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    FUSE_SIG: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (N * HC) + kc
    cc = tl.arange(0, C)
    cm = tl.arange(0, CM)
    out_acc = tl.zeros((BS * BI, CM), dtype=tl.float32)
    for h in range(0, H):
        acc = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow = W + (h * NPI + ii) * NPJ
        vbase = V + vcol + h * C
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            w_t = tl.load(wrow[:, None] + jj[None, :])
            v_t = tl.load(vbase[None, :] + jj[:, None] * HC, mask=jmask[:, None] & smask[None, :], other=0.0)
            acc = tl.dot(w_t, v_t, acc)
        wv16 = acc.to(tl.bfloat16)
        goff = (ss[None, :] * N + ii[:, None]) * HC + h * C + kc[None, :]
        gmask = imask[:, None] & smask[None, :]
        g = tl.load(G + goff, mask=gmask, other=0.0)
        if FUSE_SIG:
            g = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        o = (g.to(tl.float32) * wv16.to(tl.float32)).to(tl.bfloat16)
        o3 = tl.permute(tl.reshape(o, (BI, BS, C)), (1, 0, 2))
        o2 = tl.reshape(o3, (BS * BI, C))
        wo = tl.load(WOT + (h * C + cc)[:, None] * CM + cm[None, :])  # [C, CM] bf16
        out_acc = tl.dot(o2, wo, out_acc)
    rr = tl.arange(0, BS * BI)
    so = s0 + rr // BI
    io = i0 + rr % BI
    omask = (so < S) & (io < N)
    tl.store(OUT + (so[:, None] * N + io[:, None]) * CM + cm[None, :], out_acc.to(tl.bfloat16), mask=omask[:, None])


@triton.jit(do_not_specialize=['S'])
def _pwa_fohp_kernel(
    V, W, G, WOT, OUT, S, N, NPI, NPJ,
    H: tl.constexpr,
    C: tl.constexpr,
    CM: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    FUSE_SIG: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (N * HC) + kc
    cc = tl.arange(0, C)
    cm = tl.arange(0, CM)
    out_acc = tl.zeros((BS * BI, CM), dtype=tl.float32)
    for hp in range(0, H // 2):
        h0 = 2 * hp
        acc0 = tl.zeros((BI, BSC), dtype=tl.float32)
        acc1 = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow0 = W + (h0 * NPI + ii) * NPJ
        wrow1 = wrow0 + NPI.to(tl.int64) * NPJ
        vbase0 = V + vcol + h0 * C
        vbase1 = vbase0 + C
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            vm = jmask[:, None] & smask[None, :]
            w0 = tl.load(wrow0[:, None] + jj[None, :])
            w1 = tl.load(wrow1[:, None] + jj[None, :])
            v0 = tl.load(vbase0[None, :] + jj[:, None] * HC, mask=vm, other=0.0)
            v1 = tl.load(vbase1[None, :] + jj[:, None] * HC, mask=vm, other=0.0)
            acc0 = tl.dot(w0, v0, acc0)
            acc1 = tl.dot(w1, v1, acc1)
        gmask = imask[:, None] & smask[None, :]
        goff0 = (ss[None, :] * N + ii[:, None]) * HC + h0 * C + kc[None, :]
        g0 = tl.load(G + goff0, mask=gmask, other=0.0)
        g1 = tl.load(G + goff0 + C, mask=gmask, other=0.0)
        if FUSE_SIG:
            g0 = tl.sigmoid(g0.to(tl.float32)).to(tl.bfloat16)
            g1 = tl.sigmoid(g1.to(tl.float32)).to(tl.bfloat16)
        o0 = (g0.to(tl.float32) * acc0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        o1 = (g1.to(tl.float32) * acc1.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        o0 = tl.reshape(tl.permute(tl.reshape(o0, (BI, BS, C)), (1, 0, 2)), (BS * BI, C))
        o1 = tl.reshape(tl.permute(tl.reshape(o1, (BI, BS, C)), (1, 0, 2)), (BS * BI, C))
        wo0 = tl.load(WOT + (h0 * C + cc)[:, None] * CM + cm[None, :])
        wo1 = tl.load(WOT + (h0 * C + C + cc)[:, None] * CM + cm[None, :])
        out_acc = tl.dot(o0, wo0, out_acc)
        out_acc = tl.dot(o1, wo1, out_acc)
    rr = tl.arange(0, BS * BI)
    so = s0 + rr // BI
    io = i0 + rr % BI
    omask = (so < S) & (io < N)
    tl.store(OUT + (so[:, None] * N + io[:, None]) * CM + cm[None, :], out_acc.to(tl.bfloat16), mask=omask[:, None])


# Variant of _pwa_fo_kernel that also computes LayerNorm and the gate from m in-kernel, so g is never stored.
@triton.jit(do_not_specialize=['S'])
def _pwa_fg_kernel(
    V, W, Mx, LNW, LNB, WGT, WOT, OUT, S, N, NPI, NPJ, eps,
    H: tl.constexpr,
    C: tl.constexpr,
    CM: tl.constexpr,
    D: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
):
    pid_i = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BI
    BSC: tl.constexpr = BS * C
    HC: tl.constexpr = H * C
    ii = i0 + tl.arange(0, BI)
    imask = ii < N
    kk = tl.arange(0, BSC)
    ks = kk // C
    kc = kk % C
    ss = s0 + ks
    smask = ss < S
    vcol = ss * (N * HC) + kc
    cc = tl.arange(0, C)
    cm = tl.arange(0, CM)
    dd = tl.arange(0, D)
    rr = tl.arange(0, BS * BI)
    so = s0 + rr // BI
    io = i0 + rr % BI
    omask = (so < S) & (io < N)
    # x: [BS*BI, D]
    x = tl.load(Mx + (so[:, None] * N + io[:, None]) * D + dd[None, :], mask=omask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / D
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / D
    rstd = tl.rsqrt(var + eps)
    lw = tl.load(LNW + dd).to(tl.float32)
    lb = tl.load(LNB + dd).to(tl.float32)
    y = (lw[None, :] * (rstd[:, None] * xc) + lb[None, :]).to(tl.bfloat16)
    out_acc = tl.zeros((BS * BI, CM), dtype=tl.float32)
    for h in range(0, H):
        acc = tl.zeros((BI, BSC), dtype=tl.float32)
        wrow = W + (h * NPI + ii) * NPJ
        vbase = V + vcol + h * C
        for j0 in range(0, N, BJ):
            jj = j0 + tl.arange(0, BJ)
            jmask = jj < N
            w_t = tl.load(wrow[:, None] + jj[None, :])
            v_t = tl.load(vbase[None, :] + jj[:, None] * HC, mask=jmask[:, None] & smask[None, :], other=0.0)
            acc = tl.dot(w_t, v_t, acc)
        wv16 = acc.to(tl.bfloat16)
        wv2 = tl.reshape(tl.permute(tl.reshape(wv16, (BI, BS, C)), (1, 0, 2)), (BS * BI, C))  # Rows ordered (s, i).
        wg = tl.load(WGT + dd[:, None] * HC + (h * C + cc)[None, :])
        g = tl.dot(y, wg).to(tl.bfloat16)
        g = tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16)
        o2 = (g.to(tl.float32) * wv2.to(tl.float32)).to(tl.bfloat16)
        wo = tl.load(WOT + (h * C + cc)[:, None] * CM + cm[None, :])
        out_acc = tl.dot(o2, wo, out_acc)
    tl.store(OUT + (so[:, None] * N + io[:, None]) * CM + cm[None, :], out_acc.to(tl.bfloat16), mask=omask[:, None])


def pwa_core_fg(v, w_h, m, ln_w, ln_b, eps, wgt, wot, out, H, C, cfg):
    """Run the PWA kernel with the gate and proj_o computed in-kernel."""
    S, N, HC = v.shape
    CM = wot.shape[1]
    D = m.shape[-1]
    wp, NPI, NPJ = _pad_w(w_h, cfg["BI"], cfg["BJ"])
    grid = (triton.cdiv(N, cfg["BI"]), triton.cdiv(S, cfg["BS"]))
    _pwa_fg_kernel[grid](
        v, wp, m, ln_w, ln_b, wgt, wot, out, S, N, NPI, NPJ, float(eps),
        H=H,
        C=C,
        CM=CM,
        D=D,
        BS=cfg["BS"],
        BI=cfg["BI"],
        BJ=cfg["BJ"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


def pwa_core_fo(v, w_h, g, wot, out, H, C, cfg):
    """Run the PWA kernel with proj_o fused into the epilogue."""
    S, N, HC = v.shape
    CM = wot.shape[1]
    wp, NPI, NPJ = _pad_w(w_h, cfg["BI"], cfg["BJ"])
    grid = (triton.cdiv(N, cfg["BI"]), triton.cdiv(S, cfg["BS"]))
    kw = dict(
        H=H,
        C=C,
        CM=CM,
        BS=cfg["BS"],
        BI=cfg["BI"],
        BJ=cfg["BJ"],
        FUSE_SIG=bool(cfg.get("fuse_sig", False)),
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if cfg["kernel"] == "fo":
        _pwa_fo_kernel[grid](v, wp, g, wot, out, S, N, NPI, NPJ, **kw)
    elif cfg["kernel"] == "fohp":
        _pwa_fohp_kernel[grid](v, wp, g, wot, out, S, N, NPI, NPJ, **kw)
    else:
        raise KeyError(cfg["kernel"])
    return out


def v_head_major(v, H, C, how="permute"):
    S, N, HC = v.shape
    return v.view(S, N, H, C).permute(0, 2, 1, 3).contiguous()


# Default tile configs, keyed by head dim C.
_CFG = {
    8: dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", PBM=64),
    32: dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=64, pwarps=4),
}

# Tile configs selectable by FPF_PWA_CFG.
CFG_VARIANTS = {
    "v1": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=2),
    "v2": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=2),
    "v3": dict(BS=8, BI=32, BJ=64, num_warps=4, num_stages=2),
    "v4": dict(BS=4, BI=64, BJ=128, num_warps=4, num_stages=3),
    "v5": dict(BS=2, BI=128, BJ=64, num_warps=4, num_stages=2),
    "c8v1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=2),
    "c8v2": dict(BS=8, BI=128, BJ=64, num_warps=4, num_stages=2),
    "c8v3": dict(BS=32, BI=32, BJ=64, num_warps=4, num_stages=2),
    "v0": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=2, kernel="v0"),
    "a1": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2"),
    "a2": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2"),
    "a3": dict(BS=8, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2"),
    "a4": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2"),
    "a5": dict(BS=8, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="v2"),
    "a6": dict(BS=8, BI=64, BJ=128, num_warps=8, num_stages=2, kernel="v2"),
    "a7": dict(BS=4, BI=128, BJ=128, num_warps=8, num_stages=3, kernel="v2"),
    "a4s": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2", fuse_sig=True),
    "a3s": dict(BS=8, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2", fuse_sig=True),
    "a2s": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2", fuse_sig=True),
    "p1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2"),
    "p2": dict(BS=32, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2"),
    "p3": dict(BS=32, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2"),
    "p4": dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2"),
    "p5": dict(BS=32, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="v2"),
    "p3s": dict(BS=32, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2", fuse_sig=True),
    "hp1": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp"),
    "hp2": dict(BS=8, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="hp"),
    "hp3": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="hp"),
    "hp4": dict(BS=8, BI=128, BJ=32, num_warps=8, num_stages=3, kernel="hp"),
    "hm1": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm"),
    "hm2": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm"),
    "hm3": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="hm"),
    "hm4": dict(BS=16, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="hm"),
    "hm1s": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm", fuse_sig=True),
    "a4x": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="v2"),
    "a7x": dict(BS=4, BI=128, BJ=128, num_warps=8, num_stages=2, kernel="v2"),
    "f_hp1": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused"),
    "f_a4": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2", pro="fused"),
    "f_a7": dict(BS=4, BI=128, BJ=128, num_warps=8, num_stages=3, kernel="v2", pro="fused"),
    "f_a1": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2", pro="fused"),
    "f_hp1b": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", PBM=128, pwarps=8),
    "f_hp1c": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", PBM=32, pwarps=4),
    "f_hp1s": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", fuse_sig=True),
    "f_hp5": dict(BS=4, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="hp", pro="fused"),
    "f_hp6": dict(BS=2, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused"),
    "g_fo1": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fo2": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fo3": dict(BS=8, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fohp1": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fohp", pro="fused", PBM=128),
    "g_fohp2": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="fohp", pro="fused", PBM=128),
    "g_fohp3": dict(BS=2, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fohp", pro="fused", PBM=128),
    "g_fohp4": dict(BS=4, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="fohp", pro="fused", PBM=128),
    "f_hp1b2": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", PBM=128, pwarps=8),
    "q1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="hm"),
    "q2": dict(BS=32, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="hm"),
    "q3": dict(BS=32, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm"),
    "q4": dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm"),
    "r1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="hp"),
    "r2": dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp"),
    "r3": dict(BS=32, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="hp"),
    "fp_p1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="v2", pro="fused", PBM=64),
    "fp_p3": dict(BS=32, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="v2", pro="fused", PBM=64),
    "fp_q1": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="hm", pro="fused", PBM=64),
    "fp_q3": dict(BS=32, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hm", pro="fused", PBM=64),
    "fp_r2": dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="hp", pro="fused", PBM=64),
    "g_fo4": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=128),
    "g_fo5": dict(BS=4, BI=128, BJ=128, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fo6": dict(BS=2, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fo7": dict(BS=4, BI=128, BJ=64, num_warps=4, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "g_fo2p": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=64, pwarps=4),
    "g_fo9": dict(BS=4, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=128),
    "g_fo10": dict(BS=4, BI=64, BJ=128, num_warps=4, num_stages=3, kernel="fo", pro="fused", PBM=128),
    "h_fg1": dict(BS=4, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="fg", PBM=64, pwarps=4),
    "h_fg2": dict(BS=2, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fg", PBM=64, pwarps=4),
    "h_fg3": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fg", PBM=64, pwarps=4),
    "h_fg4": dict(BS=4, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="fg", PBM=64, pwarps=4),
    "h_fg5": dict(BS=2, BI=128, BJ=32, num_warps=8, num_stages=4, kernel="fg", PBM=64, pwarps=4),
    "h_fg6": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=2, kernel="fg", PBM=64, pwarps=4),
    "g_fo4p": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=64, pwarps=4),
    "g_fo4q": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=32, pwarps=4),
    "g_fo4r": dict(BS=4, BI=128, BJ=64, num_warps=8, num_stages=4, kernel="fo", pro="fused", PBM=64, pwarps=2),
    "fp_fo1": dict(BS=16, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=64, pwarps=4),
    "fp_fo2": dict(BS=16, BI=64, BJ=64, num_warps=4, num_stages=3, kernel="fo", pro="fused", PBM=64, pwarps=4),
    "fp_fo3": dict(BS=32, BI=64, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=64, pwarps=4),
    "fp_fo4": dict(BS=8, BI=128, BJ=64, num_warps=8, num_stages=3, kernel="fo", pro="fused", PBM=64, pwarps=4),
}
import os as _os


def _cfg_override():
    name = _os.environ.get("FPF_PWA_CFG", "").strip()
    return CFG_VARIANTS.get(name) if name else None


def _pad_w(w_h, BI, BJ):
    """Zero-pad w_h [H, N, N] to multiples of BI and BJ."""
    Hh, N, _ = w_h.shape
    NPI = triton.cdiv(N, BI) * BI
    NPJ = triton.cdiv(N, BJ) * BJ
    if NPI == N and NPJ == N:
        return w_h.contiguous(), NPI, NPJ
    wp = torch.zeros((Hh, NPI, NPJ), dtype=w_h.dtype, device=w_h.device)
    wp[:, :N, :N] = w_h
    return wp, NPI, NPJ


def pwa_core(v, w_h, g, H, C, cfg=None):
    """Return the gated output g * (w @ v) as [S, N, H*C] bf16.

    With cfg['fuse_sig'], g is the raw proj_g output and the kernel applies sigmoid.
    """
    S, N, HC = v.shape
    o = torch.empty_like(v)
    cfg = cfg or _cfg_override() or _CFG[C]
    kern = cfg.get("kernel", "v0")
    if kern == "v0":
        assert not cfg.get("fuse_sig", False)
        grid = (triton.cdiv(S, cfg["BS"]), triton.cdiv(N, cfg["BI"]))
        _pwa_core_kernel[grid](
            v,
            w_h,
            g,
            o,
            S,
            N,
            H=H,
            C=C,
            BS=cfg["BS"],
            BI=cfg["BI"],
            BJ=cfg["BJ"],
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
        return o
    wp, NPI, NPJ = _pad_w(w_h, cfg["BI"], cfg["BJ"])
    grid = (triton.cdiv(N, cfg["BI"]), triton.cdiv(S, cfg["BS"]))
    kw = dict(
        H=H,
        C=C,
        BS=cfg["BS"],
        BI=cfg["BI"],
        BJ=cfg["BJ"],
        FUSE_SIG=bool(cfg.get("fuse_sig", False)),
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if kern == "v2":
        _pwa_core_kernel_v2[grid](v, wp, g, o, S, N, NPI, NPJ, **kw)
    elif kern == "hp":
        assert H % 2 == 0
        _pwa_core_kernel_hp[grid](v, wp, g, o, S, N, NPI, NPJ, **kw)
    elif kern == "hm":
        vhm = v_head_major(v, H, C)
        _pwa_core_kernel_hm[grid](vhm, wp, g, o, S, N, NPI, NPJ, **kw)
    else:
        raise KeyError(kern)
    return o


from .._fallback import FPFFallback


def _fallback_cls():
    return FPFFallback


def forward_unmasked(module, m, z):
    """Compute MSAPairWeightedAveraging.forward with Triton kernels."""
    Fb = _fallback_cls()
    if m.dim() != 3:
        raise Fb("batched")
    H, C = module.n_heads, module.c
    S, N, _ = m.shape
    cfg = _cfg_override() or _CFG[C]
    b = module.linear_no_bias_z(module.layernorm_z(z))
    if cfg.get("pro") == "fused":
        # Upstream's LayerNorm casts weight and bias to the input dtype.
        ln = module.layernorm_m
        D = m.shape[-1]
        lw = (
            (ln.weight if getattr(ln, "weight", None) is not None else torch.ones(D, device=m.device))
            .detach()
            .to(m.dtype)
            .float()
        )
        lb = (
            (ln.bias if getattr(ln, "bias", None) is not None else torch.zeros(D, device=m.device))
            .detach()
            .to(m.dtype)
            .float()
        )

        class _LNp:
            pass

        lnp = _LNp()
        lnp.weight = lw
        lnp.bias = lb
        lnp.eps = float(ln.eps)
        v, g = ln_proj_vg(
            m,
            lnp,
            module.linear_no_bias_mv.weight,
            module.linear_no_bias_mg.weight,
            sig=not cfg.get("fuse_sig", False),
            BM=cfg.get("PBM", 64),
            num_warps=cfg.get("pwarps", 8),
        )
    else:
        mn = module.layernorm_m(m)
        v = module.linear_no_bias_mv(mn)
        g = module.linear_no_bias_mg(mn)
        if not cfg.get("fuse_sig", False):
            g = torch.sigmoid(g)
    w = module.softmax_w(b)
    w16 = w.to(v.dtype)  # Upstream's einsum under autocast casts w to bf16.
    w_h = w16.permute(2, 0, 1).contiguous()
    o = pwa_core(v.contiguous(), w_h, g.contiguous(), H, C, cfg)
    return module.linear_no_bias_out(o)


def forward_masked(module, m, z, mask, chunk_heads=False):
    """Compute PairWeightedAveraging.forward with Triton kernels.

    Uses upstream's unchunked op order even when `chunk_heads` is set.
    """
    Fb = _fallback_cls()
    if m.dim() != 4:
        raise Fb("rank")
    H, C = module.num_heads, module.c_h
    Bn, S, N, _ = m.shape
    cfg = _cfg_override() or _CFG[C]
    zn = module.norm_z(z)
    b = module.proj_z(zn).permute(0, 3, 1, 2)
    b = b + (1 - mask[:, None]) * -module.inf
    w = torch.softmax(b, dim=-1)
    if cfg.get("kernel") == "fg":
        v, _ = ln_proj_vg(
            m,
            module.norm_m,
            module.proj_m.weight,
            module.proj_g.weight,
            sig=False,
            BM=cfg.get("PBM", 64),
            num_warps=cfg.get("pwarps", 4),
            with_g=False,
        )
        CM = module.proj_o.out_features
        wot = module.proj_o.weight.detach().to(v.dtype).t().contiguous()
        wgt = module.proj_g.weight.detach().to(v.dtype).t().contiguous()
        lw = module.norm_m.weight.detach().float().contiguous()
        lb = module.norm_m.bias.detach().float().contiguous()
        out = torch.empty((Bn, S, N, CM), dtype=v.dtype, device=v.device)
        mc = m.contiguous()
        g = None
    elif cfg.get("pro") == "fused":
        v, g = ln_proj_vg(
            m,
            module.norm_m,
            module.proj_m.weight,
            module.proj_g.weight,
            sig=not cfg.get("fuse_sig", False),
            BM=cfg.get("PBM", 64),
            num_warps=cfg.get("pwarps", 8),
        )
    else:
        mn = module.norm_m(m)
        v = module.proj_m(mn)
        g = module.proj_g(mn)
        if not cfg.get("fuse_sig", False):
            g = g.sigmoid()
    w16 = w.to(v.dtype).contiguous()
    v = v.contiguous()
    if cfg.get("kernel") == "fg":
        for bi in range(Bn):
            pwa_core_fg(v[bi], w16[bi], mc[bi], lw, lb, module.norm_m.eps, wgt, wot, out[bi], H, C, cfg)
        return out
    g = g.contiguous()
    if cfg.get("kernel") in ("fo", "fohp"):
        CM = module.proj_o.out_features
        wot = module.proj_o.weight.detach().to(v.dtype).t().contiguous()
        out = torch.empty((Bn, S, N, CM), dtype=v.dtype, device=v.device)
        for bi in range(Bn):
            pwa_core_fo(v[bi], w16[bi], g[bi], wot, out[bi], H, C, cfg)
        return out
    if Bn == 1:
        o = pwa_core(v[0], w16[0], g[0], H, C, cfg)[None]
    else:
        o = torch.stack([pwa_core(v[bi], w16[bi], g[bi], H, C, cfg) for bi in range(Bn)], 0)
    return module.proj_o(o)


FPF_META = {
    "msa_pair_weighted_avg": {
        "ln_mode": "in-kernel",
        "ln_note": (
            "fused prologue _ln_vg_kernel computes LayerNorm statistics in fp32 with a two-pass method, "
            "not in PyTorch's order, so v and sigmoid(g) can differ from the original code by 1 bf16 ulp "
            "in a few elements (TIER2)"
        ),
        "stages": (
            "LN_m+proj_m+proj_g+sigmoid:K_ln_vg|LN_z+proj_z+maskbias+softmax:stock|contract(w@v)+gate:K_pwa_fo|proj_o:K_pwa_fo(epilogue, "
            "fp32 accumulation over 8 heads)"
        ),
        "z_passes_removed": {
            "masked_chunk_heads": (
                "replaces the per-head chunked path (slice GEMMs, bf16 copies, sigmoid, gating, proj_o partials and "
                "bf16 accumulation) with 2 fused kernels"
            )
        },
        "tensor": "m_update[S,N,c_m]",
        "default": (
            "g_fo4p (C=32 masked form): BS=4 x BI=128 x BJ=64, 8 warps, 4 stages; C=8 unmasked "
            "form: fp_r2 head-pair kernel"
        ),
        "stock_class": {
            "masked": (
                "PairWeightedAveraging(64,128,32,8) norm_m/proj_m/proj_g/norm_z/proj_z/proj_o, "
                "chunk_heads(N>384)/unchunked"
            ),
            "unmasked": (
                "MSAPairWeightedAveraging(128,8,256,8) "
                "layernorm_m/linear_no_bias_mv/linear_no_bias_mg/layernorm_z/linear_no_bias_z/linear_no_bias_out"
            ),
        },
        "mma_operands": (
            "bf16 operands, rounded from fp32 at the same points as the original autocast code (LN output, v, g, w, "
            "o), with fp32 accumulation and no TF32"
        ),
    },
}
