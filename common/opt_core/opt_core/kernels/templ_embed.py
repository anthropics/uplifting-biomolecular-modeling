"""Triton kernels for the AlphaFold3 template embedder, as in Algorithm 16: TemplateEmbedder.

Both kernels follow the OF3 family's TemplatePairEmbedderAllAtom / TemplateEmbedderAllAtom under
bf16 autocast. `embed` adds the per-template feature embedding to a precomputed
linear_z(LayerNorm(z)) and rounds to bf16 once, so it is close to upstream but not bit-identical.

`tail` averages the pair stack output over T templates, then applies relu and linear_t. It repeats
upstream's sum and division, with one extra rounding: it adds the templates in order in fp32, rounds
to bf16, divides by T and rounds again.

For T a power of two the division is exact, so the result equals the stock statements bit for bit
wherever the MMA and cuBLAS reduce the K = 64 product alike (observed on H100 at the tested shapes);
within one bf16 rounding in general.

`reference_embed` and `reference_tail` restate upstream's code.
"""

from typing import Dict, Optional

import torch
import triton
import triton.language as tl

__version__ = "1.0"
C_T, C_DG, C_AA = 64, 39, 32  # Template pair width, distogram bins, restype classes (AlphaFold3 Algorithm 16).
KDP = 64  # Distogram bins, zero-padded to one MMA K tile.
SERVED_CZ = (64, 128, 256)
BJ_EMBED, BJ_TAIL = 64, 64
NUM_WARPS, NUM_STAGES = 4, 2


class Unsupported(Exception):
    """Raised before any launch for operands the kernels do not support."""

    def __init__(self, event: str, detail: str = ""):
        super().__init__(f"{event}: {detail}" if detail else event)
        self.event, self.detail = event, detail


@triton.jit
def _embed_kernel(
    DG, UV, PBM, BBM, ASYM, RI, RJ, ZP, OUT, WD, WPB, WX, WY, WZ, WBB,
    N, s_dg_t, s_dg_i, s_dg_j, s_uv_t, s_uv_i, s_uv_j, s_m_t, s_r_t, s_r_n, s_zp_i, s_zp_j, s_o_t, s_o_i, s_o_j,
    C: tl.constexpr,
    KD: tl.constexpr,
    KDPAD: tl.constexpr,
    BJ: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)  # Use int64 indices so that offset products do not overflow int32 at large N.
    jb = tl.program_id(1).to(tl.int64)
    t = pid // N
    i = pid % N
    j = jb * BJ + tl.arange(0, BJ).to(tl.int64)
    jm = j < N
    c = tl.arange(0, C)
    k = tl.arange(0, KDPAD)
    dg = tl.load(
        DG + t * s_dg_t + i * s_dg_i + j[:, None] * s_dg_j + k[None, :], mask=jm[:, None] & (k[None, :] < KD), other=0.0
    )
    wd = tl.load(WD + k[:, None] * C + c[None, :])
    acc = tl.dot(dg.to(tl.bfloat16), wd)
    a_i = tl.load(ASYM + i)
    a_j = tl.load(ASYM + j, mask=jm, other=0)
    same = (a_j == a_i).to(tl.float32)
    pb = (
        tl.load(PBM + t * s_m_t + i).to(tl.float32)
        * tl.load(PBM + t * s_m_t + j, mask=jm, other=0.0).to(tl.float32)
        * same
    )
    bb = (
        tl.load(BBM + t * s_m_t + i).to(tl.float32)
        * tl.load(BBM + t * s_m_t + j, mask=jm, other=0.0).to(tl.float32)
        * same
    )
    uv = UV + t * s_uv_t + i * s_uv_i + j * s_uv_j
    ux = tl.load(uv + 0, mask=jm, other=0.0).to(tl.bfloat16).to(tl.float32)
    uy = tl.load(uv + 1, mask=jm, other=0.0).to(tl.bfloat16).to(tl.float32)
    uz = tl.load(uv + 2, mask=jm, other=0.0).to(tl.bfloat16).to(tl.float32)
    wpb = tl.load(WPB + c).to(tl.float32)
    wbb = tl.load(WBB + c).to(tl.float32)
    wx = tl.load(WX + c).to(tl.float32)
    wy = tl.load(WY + c).to(tl.float32)
    wz = tl.load(WZ + c).to(tl.float32)
    acc += (
        pb.to(tl.bfloat16).to(tl.float32)[:, None] * wpb[None, :]
        + bb.to(tl.bfloat16).to(tl.float32)[:, None] * wbb[None, :]
    )
    acc += ux[:, None] * wx[None, :] + uy[:, None] * wy[None, :] + uz[:, None] * wz[None, :]
    ri = tl.load(RI + t * s_r_t + i * s_r_n + c).to(tl.float32)
    rj = tl.load(RJ + t * s_r_t + j[:, None] * s_r_n + c[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
    zp = tl.load(ZP + i * s_zp_i + j[:, None] * s_zp_j + c[None, :], mask=jm[:, None], other=0.0).to(tl.float32)
    acc += ri[None, :] + rj + zp
    tl.store(OUT + t * s_o_t + i * s_o_i + j[:, None] * s_o_j + c[None, :], acc.to(tl.bfloat16), mask=jm[:, None])


@triton.jit
def _tail_kernel(TS, WT, OUT, N, T, s_t, s_i, s_j, s_o_i, s_o_j, C: tl.constexpr, CZ: tl.constexpr, BJ: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)  # Use an int64 row index so that i * s_i cannot overflow int32.
    jb = tl.program_id(1).to(tl.int64)
    j = jb * BJ + tl.arange(0, BJ).to(tl.int64)
    jm = j < N
    c = tl.arange(0, C)
    acc = tl.zeros((BJ, C), dtype=tl.float32)
    ptrs = TS + i * s_i + j[:, None] * s_j + c[None, :]
    for tt in range(0, T):
        acc += tl.load(ptrs, mask=jm[:, None], other=0.0).to(tl.float32)
        ptrs += s_t  # Advance the pointer, since tt * s_t can overflow int32.
    u = acc.to(tl.bfloat16).to(tl.float32) / T
    u = tl.maximum(u.to(tl.bfloat16).to(tl.float32), 0.0, propagate_nan=tl.PropagateNan.ALL)
    cz = tl.arange(0, CZ)
    wt = tl.load(WT + c[:, None] * CZ + cz[None, :])  # Transposed linear_t weight, [C, CZ] bf16.
    o = tl.dot(u.to(tl.bfloat16), wt)
    tl.store(OUT + i * s_o_i + j[:, None] * s_o_j + cz[None, :], o.to(tl.bfloat16), mask=jm[:, None])


def pack_weights(
    *,
    w_dgram: torch.Tensor,
    w_pb: torch.Tensor,
    w_x: torch.Tensor,
    w_y: torch.Tensor,
    w_z: torch.Tensor,
    w_bb: torch.Tensor,
    w_t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Pack weights into the kernels' bf16 layouts."""
    if tuple(w_dgram.shape) != (C_T, C_DG):
        raise Unsupported("dims:w_dgram", f"dgram weight {tuple(w_dgram.shape)} is not ({C_T}, {C_DG})")
    for nm, w in (("w_pb", w_pb), ("w_x", w_x), ("w_y", w_y), ("w_z", w_z), ("w_bb", w_bb)):
        if tuple(w.shape) != (C_T, 1):
            raise Unsupported(f"dims:{nm}", f"{nm} {tuple(w.shape)} is not ({C_T}, 1)")
    if w_t.dim() != 2 or int(w_t.shape[1]) != C_T or int(w_t.shape[0]) not in SERVED_CZ:
        raise Unsupported(
            "dims:w_t", f"linear_t weight {tuple(w_t.shape)} not supported, expected c_t {C_T} and c_z in {SERVED_CZ}"
        )
    dev, bf = w_dgram.device, torch.bfloat16
    wd = torch.zeros(KDP, C_T, device=dev, dtype=bf)
    wd[:C_DG].copy_(w_dgram.detach().t().to(bf))
    col = lambda w: w.detach()[:, 0].to(bf).contiguous()  # noqa: E731
    return {
        "wd": wd.contiguous(),
        "wpb": col(w_pb),
        "wbb": col(w_bb),
        "wx": col(w_x),
        "wy": col(w_y),
        "wz": col(w_z),
        "wt": w_t.detach().t().to(bf).contiguous(),
    }


def check_embed(dg, uv, pbm, bbm, asym, ri, rj, zp) -> None:
    if not dg.is_cuda:
        raise Unsupported("device:cpu", "the kernels require CUDA tensors")
    if dg.dim() != 4 or int(dg.shape[-1]) != C_DG or dg.shape[1] != dg.shape[2]:
        raise Unsupported("shape:dgram", f"distogram {tuple(dg.shape)} is not [T, N, N, {C_DG}]")
    T, N = int(dg.shape[0]), int(dg.shape[1])
    if T < 1 or N < 1:
        raise Unsupported("shape:empty", f"T={T} N={N}")
    want = {
        "uv": (uv, (T, N, N, 3)),
        "pbm": (pbm, (T, N)),
        "bbm": (bbm, (T, N)),
        "asym": (asym, (N,)),
        "ri": (ri, (T, N, C_T)),
        "rj": (rj, (T, N, C_T)),
        "zp": (zp, (N, N, C_T)),
    }
    for nm, (x, shp) in want.items():
        if tuple(x.shape) != shp:
            raise Unsupported(f"shape:{nm}", f"{nm} {tuple(x.shape)} is not {shp}")
        if x.device != dg.device:
            raise Unsupported(f"device:{nm}", f"{nm} on {x.device}, distogram on {dg.device}")
    for nm, x in (("dgram", dg), ("uv", uv), ("ri", ri), ("rj", rj), ("zp", zp)):
        if x.stride(-1) != 1:
            raise Unsupported(f"stride:{nm}", f"{nm} needs unit stride on its last dim (strides {tuple(x.stride())})")
    if not (pbm.is_contiguous() and bbm.is_contiguous() and asym.is_contiguous()):
        raise Unsupported("stride:masks", "pbm / bbm / asym must be contiguous")
    if pbm.stride(0) != bbm.stride(0) or ri.stride() != rj.stride():
        raise Unsupported("stride:pairs", "pbm/bbm and ri/rj must share strides")
    if not (dg.dtype.is_floating_point and uv.dtype.is_floating_point):
        raise Unsupported("dtype:features", f"distogram {dg.dtype} / unit vector {uv.dtype} must be floating")
    if ri.dtype != torch.bfloat16 or rj.dtype != torch.bfloat16 or zp.dtype != torch.bfloat16:
        raise Unsupported(
            "dtype:tables", f"ri {ri.dtype} / rj {rj.dtype} / zp {zp.dtype} must be bf16 (autocast activations)"
        )


def embed(
    dg: torch.Tensor,
    uv: torch.Tensor,
    pbm: torch.Tensor,
    bbm: torch.Tensor,
    asym: torch.Tensor,
    ri: torch.Tensor,
    rj: torch.Tensor,
    zp: torch.Tensor,
    P: Dict[str, torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return `zp` plus the template feature embedding, as [T, N, N, 64] bf16."""
    check_embed(dg, uv, pbm, bbm, asym, ri, rj, zp)
    T, N = int(dg.shape[0]), int(dg.shape[1])
    if out is None:
        out = torch.empty((T, N, N, C_T), device=dg.device, dtype=torch.bfloat16)
    elif tuple(out.shape) != (T, N, N, C_T) or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
        raise Unsupported(
            "shape:out", f"out {tuple(out.shape)} {out.dtype} is not a [T,N,N,{C_T}] bf16 tensor with unit last stride"
        )
    grid = (T * N, triton.cdiv(N, BJ_EMBED))
    _embed_kernel[grid](
        dg, uv, pbm, bbm, asym, ri, rj, zp, out, P["wd"], P["wpb"], P["wx"], P["wy"], P["wz"], P["wbb"], N,
        dg.stride(0), dg.stride(1), dg.stride(2), uv.stride(0), uv.stride(1), uv.stride(2), pbm.stride(0), ri.stride(0),
        ri.stride(1), zp.stride(0), zp.stride(1), out.stride(0), out.stride(1), out.stride(2),
        C=C_T,
        KD=C_DG,
        KDPAD=KDP,
        BJ=BJ_EMBED,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out


def check_tail(s: torch.Tensor, wt: torch.Tensor) -> None:
    if not s.is_cuda:
        raise Unsupported("device:cpu", "the kernels require CUDA tensors")
    if (
        s.dim() != 4
        or int(s.shape[-1]) != C_T
        or s.shape[1] != s.shape[2]
        or int(s.shape[0]) < 1
        or int(s.shape[1]) < 1
    ):
        raise Unsupported("shape:stack", f"stack output {tuple(s.shape)} is not [T, N, N, {C_T}] with T, N >= 1")
    if s.stride(-1) != 1:
        raise Unsupported(
            "stride:stack", f"stack output needs unit stride on its last dim (strides {tuple(s.stride())})"
        )
    if s.dtype != torch.bfloat16:
        raise Unsupported("dtype:stack", f"stack output {s.dtype} must be bf16 (autocast activations)")
    if (
        wt.dim() != 2
        or int(wt.shape[0]) != C_T
        or int(wt.shape[1]) not in SERVED_CZ
        or wt.dtype != torch.bfloat16
        or not wt.is_contiguous()
    ):
        raise Unsupported(
            "dims:w_t",
            f"wt {tuple(wt.shape)} {wt.dtype} not supported, expected a contiguous bf16 [{C_T}, c_z in {SERVED_CZ}] "
            "tensor from pack_weights",
        )


def tail(s: torch.Tensor, wt: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return relu(bf16(s.sum(0)) / T) @ wt as [N, N, c_z] bf16.

    `s` may have stride 0 along the template dimension.
    """
    check_tail(s, wt)
    T, N = int(s.shape[0]), int(s.shape[1])
    CZ = int(wt.shape[1])
    if out is None:
        out = torch.empty((N, N, CZ), device=s.device, dtype=torch.bfloat16)
    elif tuple(out.shape) != (N, N, CZ) or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
        raise Unsupported(
            "shape:out", f"out {tuple(out.shape)} {out.dtype} is not a [N,N,{CZ}] bf16 tensor with unit last stride"
        )
    grid = (N, triton.cdiv(N, BJ_TAIL))
    _tail_kernel[grid](
        s, wt, out, N, T, s.stride(0), s.stride(1), s.stride(2), out.stride(0), out.stride(1),
        C=C_T,
        CZ=CZ,
        BJ=BJ_TAIL,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out


def reference_embed(
    dg, uv, pbm, bbm, asym, restype, zp, *, w_dgram, w_pb, w_aa1, w_aa2, w_x, w_y, w_z, w_bb, dtype=torch.float32
):
    """Compute upstream's version of `embed` in `dtype`.

    A `dtype` of bfloat16 mimics autocast rounding.
    """
    same = (asym[None, :, None] == asym[None, None, :]).to(dtype)
    lin = lambda x, w: (x.to(dtype) @ w.to(dtype).t()).to(dtype)  # noqa: E731
    pbp = (pbm[:, :, None] * pbm[:, None, :]).to(dtype) * same
    bbp = (bbm[:, :, None] * bbm[:, None, :]).to(dtype) * same
    a = lin(dg, w_dgram) + lin(pbp[..., None], w_pb)
    a = a + lin(restype, w_aa1)[:, :, None, :]
    a = a + lin(restype, w_aa2)[:, None, :, :]
    a = a + lin(uv[..., 0:1], w_x) + lin(uv[..., 1:2], w_y) + lin(uv[..., 2:3], w_z)
    a = a + lin(bbp[..., None], w_bb)
    return (zp.to(dtype)[None] + a).to(dtype)


def reference_tail(s, w_t, dtype=torch.float32):
    """Compute upstream's version of `tail` in `dtype`."""
    T = int(s.shape[0])
    u = torch.relu((s.to(dtype).sum(0)).to(dtype) / T).to(dtype)
    return (u @ w_t.to(dtype).t()).to(dtype)
