"""Bit-identical rescheduling of the Boltz-2 diffusion token transformer, for inference.

Replaces the forward of boltz 2.2.1 `boltz.model.modules.transformersv2.DiffusionTransformer`.
Optimizations:
`par`: use the side-stream schedule described below.
`mask`: skip the mask term when the mask is all ones. `AttentionPairBias.inf` is finite, so the term
is then -0.0.
`sba`: fuse the scaling, bias add and mask add of attentionv2.py:102-103 into one in-place
Triton kernel, with rounding as in BinaryDivTrueKernel.cu.
`smx`: also fuse the softmax, as a line-by-line replica of ATen's
`softmax_warp_forward<float,float,float,log2_ceil(N),false,false,32>` from PersistentSoftmax.cuh.
`glue`: fuse the AdaLN, gated residual and SwiGLU elementwise ops, with SiLU following ATen's
silu functor.
The `smx` and `glue` kernels are checked bitwise against torch at run time and skipped on a mismatch.

The side-stream schedule repeats upstream's torch ops on the same tensors, views and dtypes, so it
runs the same ATen kernels. The cuBLAS heuristic also makes the same choice for each call, because
the problem descriptors and the workspace size per (handle, stream) pair are identical.

Independent work runs concurrently on forked CUDA streams. A layer's AdaLN scales, AdaLN biases and
two output gates depend only on `s`, which is fixed for the whole step. They are computed
`prefetch + 1` layers ahead on `n_spath` side streams. The k, v and g projections run alongside q,
and `a_to_b` runs alongside `swish_gate`.

The `glue` kernels follow ATen's per-element op sequence and roundings.

For a Python scalar, ATen computes `x / scale` as `x * fp32(1/scale)`. The Triton kernel repeats
this with FMA contraction off. The reciprocal r is computed on the host exactly as in ATen. The
first eager call compares ATen's `x / scale` bitwise with `x * r`, for r computed in fp32 and for r
rounded from double. It keeps the r that matches. The softmax replica repeats ATen's order: the max
and the sum are each reduced sequentially, then with an XOR butterfly. The `glue` kernels use the
same toolchain family as ATen's own kernels (CUDA C++, expf / IEEE div, no fast-math).
"""

from __future__ import annotations

import sys
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F

WORDS = ("par", "mask", "sba", "smx", "glue")  # Optimization names this module implements.
# Compute capabilities on which `smx` and `glue` may be enabled.
PROVEN_CC = {"smx": {(9, 0), (8, 0)}, "glue": {(9, 0), (8, 0)}}
STATS = {
    "calls": 0,
    "calls_par": 0,
    "calls_prev": 0,
    "layers": 0,
    "mask_skipped": 0,
    "mask_applied": 0,
    "prev_by": {},
    "capturing_calls": 0,
    "sba_fused": 0,
    "sba_torch": 0,
    "sba_torch_by": {},
    "recip": {},
    "smx_fused": 0,
    "smx_declined": 0,
    "smx_declined_by": {},
    "smx_bitcmp": {},
    "glue_fused": 0,
    "glue_declined": 0,
    "glue_declined_by": {},
    "glue_bitcmp": {},
    "cc_refused": {},
    "nvrtc_compile_s": {},
    "n_spath": None,
    "prefetch": None,
    "last": {},
}
_DEBUG = [False]


def _log(*a):
    if _DEBUG[0]:
        print("[dx_token]", *a, file=sys.stderr, flush=True)


def _prev(reason):
    STATS["calls_prev"] += 1
    STATS["prev_by"][reason] = STATS["prev_by"].get(reason, 0) + 1


class _Res:
    """Side streams and an event pool for one device, created at the first eager call."""

    def __init__(self, device, n_spath: int, n_aside: int = 3):
        self.device = device
        self.sstreams = [torch.cuda.Stream(device=device) for _ in range(max(1, n_spath))]
        self.astreams = [torch.cuda.Stream(device=device) for _ in range(n_aside)]
        self._events: List[torch.cuda.Event] = []
        self._next = 0

    def event(self) -> torch.cuda.Event:
        if self._next == len(self._events):
            self._events.append(torch.cuda.Event())
        e = self._events[self._next]
        self._next += 1
        return e

    def reset(self):
        self._next = 0


def qualifies(dt) -> Optional[str]:
    """Return None if `dt` has the token transformer's structure, else the reason it doesn't."""
    try:
        layers = list(dt.layers)
    except Exception:
        return "no_layers"
    if not layers:
        return "no_layers"
    if not getattr(dt, "pair_bias_attn", False):
        return "no_pair_bias"
    for ly in layers:
        apb = getattr(ly, "pair_bias_attn", None)
        if apb is None or getattr(apb, "compute_pair_bias", True):
            return "apb_computes_pair_bias"
        if not isinstance(getattr(ly, "post_lnorm", None), torch.nn.Identity):
            return "post_lnorm"
        tr = ly.transition
        if tr.swish_gate[0].weight.shape[0] != 2 * tr.a_to_b.weight.shape[0]:
            return "swish_shape"
        if ly.adaln.a_norm.weight is not None or ly.adaln.s_norm.bias is not None:
            return "adaln_affine"
        if (
            apb.proj_q.bias is None
            or apb.proj_k.bias is not None
            or apb.proj_v.bias is not None
            or apb.proj_g.bias is not None
            or apb.proj_o.bias is not None
        ):
            return "apb_bias_layout"
        if (
            ly.adaln.s_scale.bias is None
            or ly.adaln.s_bias.bias is not None
            or ly.output_projection[0].bias is None
            or tr.output_projection[0].bias is None
        ):
            return "adaln_bias_layout"
        if tr.swish_gate[0].bias is not None or tr.a_to_b.bias is not None or tr.b_to_a.bias is not None:
            return "transition_bias_layout"
    return None


def _spath_adaln(ad, s, sc, sb):
    """Compute AdaLN's s branch into `sc` (sigmoid scale) and `sb` (bias).

    Issues the same ATen calls as upstream transformersv2.py:27-29, where nn.Linear runs addmm if it
    has a bias (as in aten Linear.cpp) and mm otherwise (as in matmul's fold to 2D).
    """
    n = ad.s_norm
    sn = F.layer_norm(s, n.normalized_shape, n.weight, n.bias, n.eps)
    sn2 = sn.view(-1, sn.shape[-1])
    torch.addmm(ad.s_scale.bias, sn2, ad.s_scale.weight.t(), out=sc.view(-1, sc.shape[-1]))
    sc.sigmoid_()
    torch.mm(sn2, ad.s_bias.weight.t(), out=sb.view(-1, sb.shape[-1]))


def _spath_gate(lin, s2, og):
    """Compute `sigmoid(lin(s))` into `og`, as in transformersv2.py:54, 165."""
    torch.addmm(lin.bias, s2, lin.weight.t(), out=og.view(-1, og.shape[-1]))
    og.sigmoid_()


_SBA = {"kernel": None, "error": None}


def _sba_kernel():
    """Build the fused scale, bias and mask Triton kernel once, or return None without Triton."""
    if _SBA["kernel"] is not None or _SBA["error"] is not None:
        return _SBA["kernel"]
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _sba(X, B, MT, n_elem, hnn, n_tok, r, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            ok = offs < n_elem
            x = tl.load(X + offs, mask=ok, other=0.0)
            b = tl.load(B + offs, mask=ok, other=0.0)
            t = x * r  # Same rounding as ATen's x / scale. FMA contraction is off.
            t = t + b
            if HAS_MASK:
                bm = offs // hnn  # The mask term has shape [batch, 1, 1, n_tok].
                j = offs % n_tok
                mt = tl.load(MT + bm * n_tok + j, mask=ok, other=0.0)
                t = t + mt
            tl.store(X + offs, t, mask=ok)

        _SBA["kernel"] = _sba
    except Exception as e:  # noqa: BLE001
        _SBA["error"] = f"{type(e).__name__}: {e}"
    return _SBA["kernel"]


def _sba_reason(attn, bias_i, maskterm):
    """Return None if the fused kernel can handle this call, else the reason."""
    if _sba_kernel() is None:
        return "no_triton"
    if not attn.is_cuda:
        return "cpu"
    if (
        attn.dtype != torch.float32
        or bias_i.dtype != torch.float32
        or (maskterm is not None and maskterm.dtype != torch.float32)
    ):
        return "dtype"
    if attn.dim() != 4 or bias_i.shape != attn.shape or not attn.is_contiguous() or not bias_i.is_contiguous():
        return "layout"
    if maskterm is not None and (
        tuple(maskterm.shape) != (attn.shape[0], 1, 1, attn.shape[3]) or not maskterm.is_contiguous()
    ):
        return "mask_layout"
    return None


_RECIP = {}


def recip(scale: float, sample) -> Optional[float]:
    """Return an fp32 `r` such that `x * r` matches ATen's `x / scale` bitwise, or None.

    Checked on `sample` once per scale, outside CUDA graph capture.
    """
    if scale in _RECIP:
        return _RECIP[scale]
    if torch.cuda.is_current_stream_capturing():
        return None
    import numpy as np

    cands = {
        "one_over_fp32": float(np.float32(1.0) / np.float32(scale)),
        "fp32_of_double_recip": float(np.float32(1.0 / float(scale))),
    }
    x = sample.detach()[..., : min(sample.shape[-2], 8), :].contiguous()
    ref = x / scale
    ok = {k: r for k, r in cands.items() if torch.equal(x * r, ref)}
    r = next(iter(ok.values())) if ok else None
    _RECIP[scale] = r
    STATS["recip"][repr(scale)] = {
        "served": ("0x%08x" % int(np.float32(r).view(np.uint32))) if r is not None else None,
        "matched": sorted(ok),
        "candidates": {k: "0x%08x" % int(np.float32(v).view(np.uint32)) for k, v in cands.items()},
    }
    return r


_SMX_SRC = r"""
#define NEG_INF __int_as_float(0xff800000)
template <int LOG2, bool HAS_MASK>
__device__ __forceinline__ void smx_row(float* __restrict__ S, const float* __restrict__ B, const float* __restrict__ MT, int rows, int n, int hnn, float r)
{
    constexpr int NP2 = 1 << LOG2;             // next_power_of_two (LOG2 >= 8 here: WARP_SIZE 32, WARP_BATCH 1, 4 warps per 128-thread block)
    constexpr int WI = NP2 / 32;               // WARP_ITERATIONS
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;                   // whole warp exits together (row is warp-uniform)
    int lane = threadIdx.x;
    float* src = S + row * (long)n;
    const float* bsrc = B + row * (long)n;
    const float* msrc = HAS_MASK ? (MT + (row / hnn) * (long)n) : nullptr;
    float e[WI];
    #pragma unroll
    for (int it = 0; it < WI; ++it) {
        int j = lane + it * 32;
        if (j < n) {
            float t = __fmul_rn(src[j], r);    // aten: x / s == x * fp32(1/s)   (r probed on the host)
            t = __fadd_rn(t, bsrc[j]);         // aten: + bias
            if (HAS_MASK) t = __fadd_rn(t, msrc[j]);   // aten: + (1 - mask) * -inf term  (compile-time branch: a runtime one halves the bandwidth)
            e[it] = t;
        } else {
            e[it] = NEG_INF;
        }
    }
    // ---- softmax_warp_forward<float,float,float,LOG2,false,false,32> from here on (ATen PersistentSoftmax.cuh), WARP_BATCH == 1
    float max_value = e[0];
    #pragma unroll
    for (int it = 0; it < WI; ++it) max_value = max_value > e[it] ? max_value : e[it];
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) { float b = __shfl_xor_sync(0xffffffff, max_value, offset, 32); max_value = max_value < b ? b : max_value; }
    float sum = 0.0f;
    #pragma unroll
    for (int it = 0; it < WI; ++it) { e[it] = expf(e[it] - max_value); sum += e[it]; }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) { float b = __shfl_xor_sync(0xffffffff, sum, offset, 32); sum = sum + b; }
    #pragma unroll
    for (int it = 0; it < WI; ++it) {
        int j = lane + it * 32;
        if (j < n) {
            if (sum == 0) src[j] = __int_as_float(0x7fc00000); else src[j] = e[it] / sum;
        } else break;
    }
}
// launcher ABI (torch.cuda._compile_kernel): tensors -> pointers, Python int -> 32-bit int, Python float -> double.  One entry per (LOG2, mask).
#define SMX_ENTRY(NAME, L2, HM, LB) extern "C" __global__ void LB NAME(float* S, const float* B, const float* MT, int rows, int n, int hnn, double r) \
    { smx_row<L2, HM>(S, B, MT, rows, n, hnn, (float)r); }
SMX_ENTRY(dx_smx8_0, 8, false, )   SMX_ENTRY(dx_smx8_1, 8, true, )   SMX_ENTRY(dx_smx9_0, 9, false, )   SMX_ENTRY(dx_smx9_1, 9, true, )
SMX_ENTRY(dx_smx10_0, 10, false, ) SMX_ENTRY(dx_smx10_1, 10, true, )
SMX_ENTRY(dx_smx11_0, 11, false, __launch_bounds__(128, 6)) SMX_ENTRY(dx_smx11_1, 11, true, __launch_bounds__(128, 6))
"""
_SMX = {"kernels": None, "error": None, "ok": {}}  # `ok` maps (N, masked) to whether the bitwise check passed.


def _log2_ceil(v: int) -> int:
    l2 = 0
    while (1 << l2) < v:
        l2 += 1
    return l2


def _smx_kernels():
    """Compile the fused softmax kernels once with NVRTC, or return None."""
    if _SMX["kernels"] is not None or _SMX["error"] is not None:
        return _SMX["kernels"]
    import time

    t0 = time.time()
    try:
        _nvrtc_home()
        ks = {}
        for l2 in (8, 9, 10, 11):
            for hm in (0, 1):
                ks[(l2, hm)] = torch.cuda._compile_kernel(_SMX_SRC, f"dx_smx{l2}_{hm}")
        _SMX["kernels"] = ks
    except Exception as e:  # noqa: BLE001
        _SMX["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    STATS["nvrtc_compile_s"]["smx"] = round(time.time() - t0, 2)
    return _SMX["kernels"]


def _smx_launch(attn, bias_i, maskterm, r):
    Bm, H, N, _ = attn.shape
    l2 = _log2_ceil(N)
    rows = Bm * H * N
    warps_per_block = 4
    blocks = (rows + warps_per_block - 1) // warps_per_block
    hm = 1 if maskterm is not None else 0
    _SMX["kernels"][(l2, hm)](
        grid=(blocks, 1, 1),
        block=(32, warps_per_block, 1),
        args=[attn, bias_i, maskterm if hm else attn, int(rows), int(N), int(H * N), float(r)],
    )


def _smx_decline(why):
    STATS["smx_declined"] += 1
    STATS["smx_declined_by"][why] = STATS["smx_declined_by"].get(why, 0) + 1


def softmax_scale_bias_mask(attn, scale: float, bias_i, maskterm, words) -> "torch.Tensor":
    """Return `softmax(attn / scale + bias_i [+ maskterm], -1)`, using a fused kernel if possible."""
    if "smx" in words:
        why = None
        Bm, H, N, N2 = attn.shape if attn.dim() == 4 else (0, 0, 0, -1)
        if _smx_kernels() is None:
            why = "no_nvrtc"
        elif not attn.is_cuda or attn.dtype != torch.float32 or bias_i.dtype != torch.float32:
            why = "dtype"
        elif (
            attn.dim() != 4
            or N != N2
            or bias_i.shape != attn.shape
            or not attn.is_contiguous()
            or not bias_i.is_contiguous()
        ):
            why = "layout"
        elif not (128 < N <= 2048):
            why = "n_range"
        elif maskterm is not None and (
            tuple(maskterm.shape) != (Bm, 1, 1, N) or maskterm.dtype != torch.float32 or not maskterm.is_contiguous()
        ):
            why = "mask_layout"
        r = recip(scale, attn) if why is None else None
        if why is None and r is None:
            why = "recip_probe"
        if why is None:
            key = (N, maskterm is not None)
            ok = _SMX["ok"].get(key)
            if ok is None:  # Compare with torch bitwise once per (N, masked), outside capture.
                if torch.cuda.is_current_stream_capturing():
                    why = "unproven_in_capture"
                else:
                    ref = attn / scale + bias_i
                    if maskterm is not None:
                        ref = ref + maskterm
                    ref = ref.softmax(dim=-1)
                    trial = attn.clone()
                    _smx_launch(trial, bias_i, maskterm, r)
                    ok = bool(torch.equal(trial, ref))
                    _SMX["ok"][key] = ok
                    STATS["smx_bitcmp"][f"N{N}{'m' if key[1] else ''}"] = "served" if ok else "refused"
                    del ref, trial
            if ok is False:
                why = "smx_bitcmp"
        if why is None:
            _smx_launch(attn, bias_i, maskterm, r)
            STATS["smx_fused"] += 1
            return attn
        _smx_decline(why)
    attn = scale_bias_mask(attn, scale, bias_i, maskterm, "sba" in words)
    return attn.softmax(dim=-1)


def scale_bias_mask(attn, scale: float, bias_i, maskterm, fused: bool):
    """Return `attn / scale + bias_i [+ maskterm]`, in place if the fused kernel is used."""
    why = _sba_reason(attn, bias_i, maskterm) if fused else "off"
    r = None
    if why is None:
        r = recip(scale, attn)
        if r is None:
            why = "recip_probe"
    if why is not None:
        if fused:
            STATS["sba_torch"] += 1
            STATS["sba_torch_by"][why] = STATS["sba_torch_by"].get(why, 0) + 1
        attn = attn / scale + bias_i
        if maskterm is not None:
            attn = attn + maskterm
        return attn
    n = attn.numel()
    Bm, H, N, N2 = attn.shape
    BLOCK = 2048
    grid = ((n + BLOCK - 1) // BLOCK,)
    _SBA["kernel"][grid](
        attn,
        bias_i,
        maskterm if maskterm is not None else attn,
        n,
        H * N * N2,
        N2,
        r,
        HAS_MASK=maskterm is not None,
        BLOCK=BLOCK,
        num_warps=8,
        enable_fp_fusion=False,
    )
    STATS["sba_fused"] += 1
    return attn


_GLUE_SRC = r"""
// launcher ABI (torch.cuda._compile_kernel): tensors -> pointers, Python int -> int32.  n4 = number of float4 groups (numel / 4).
extern "C" __global__ void dx_affine4(const float4* __restrict__ sc, const float4* __restrict__ x, const float4* __restrict__ sb, float4* __restrict__ y, int n4)
{   // y = sc * x + sb : aten mul (RN) then aten add (RN); explicit _rn intrinsics are never contracted into an FMA
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n4) return;
    float4 a = sc[i], b = x[i], c = sb[i], o;
    o.x = __fadd_rn(__fmul_rn(a.x, b.x), c.x); o.y = __fadd_rn(__fmul_rn(a.y, b.y), c.y); o.z = __fadd_rn(__fmul_rn(a.z, b.z), c.z); o.w = __fadd_rn(__fmul_rn(a.w, b.w), c.w);
    y[i] = o;
}
extern "C" __global__ void dx_gres4(const float4* __restrict__ a, const float4* __restrict__ g, const float4* __restrict__ o, float4* __restrict__ y, int n4)
{   // y = a + g * o : aten mul then aten add
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n4) return;
    float4 av = a[i], gv = g[i], ov = o[i], r;
    r.x = __fadd_rn(av.x, __fmul_rn(gv.x, ov.x)); r.y = __fadd_rn(av.y, __fmul_rn(gv.y, ov.y)); r.z = __fadd_rn(av.z, __fmul_rn(gv.z, ov.z)); r.w = __fadd_rn(av.w, __fmul_rn(gv.w, ov.w));
    y[i] = r;
}
__device__ __forceinline__ float dx_silu(float g) { return g / (1.0f + expf(-g)); }          // aten silu functor: x / (1 + exp(-x)), IEEE division
extern "C" __global__ void dx_swiglu4(const float* __restrict__ h, const float4* __restrict__ ab, float4* __restrict__ y, int n4, int inner)
{   // h = [M, 2*inner] (x = h[:, :inner], gates = h[:, inner:]); y = (silu(gates) * x) * ab, aten order: silu kernel, mul, mul
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n4) return;
    int q = inner / 4; int m = i / q, c4 = i - m * q;
    const float4 xv = *reinterpret_cast<const float4*>(h + (long)m * 2 * inner + 4 * c4);
    const float4 gv = *reinterpret_cast<const float4*>(h + (long)m * 2 * inner + inner + 4 * c4);
    const float4 bv = ab[i]; float4 r;
    r.x = __fmul_rn(__fmul_rn(dx_silu(gv.x), xv.x), bv.x); r.y = __fmul_rn(__fmul_rn(dx_silu(gv.y), xv.y), bv.y);
    r.z = __fmul_rn(__fmul_rn(dx_silu(gv.z), xv.z), bv.z); r.w = __fmul_rn(__fmul_rn(dx_silu(gv.w), xv.w), bv.w);
    y[i] = r;
}
"""
_GLUE = {"kernels": None, "error": None, "ok": {}}


def _nvrtc_home():
    """Point torch's NVRTC helper at the cu13 wheel when CUDA_HOME is unset."""
    import os, site
    import torch.utils.cpp_extension as cx

    if not getattr(cx, "CUDA_HOME", None):
        for sp in site.getsitepackages():
            cand = os.path.join(sp, "nvidia", "cu13")
            if os.path.isfile(os.path.join(cand, "include", "cuda_runtime.h")):
                cx.CUDA_HOME = cand
                break


def _glue_kernels():
    if _GLUE["kernels"] is not None or _GLUE["error"] is not None:
        return _GLUE["kernels"]
    import time

    t0 = time.time()
    try:
        _nvrtc_home()
        _GLUE["kernels"] = {
            n: torch.cuda._compile_kernel(_GLUE_SRC, n) for n in ("dx_affine4", "dx_gres4", "dx_swiglu4")
        }
    except Exception as e:  # noqa: BLE001
        _GLUE["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    STATS["nvrtc_compile_s"]["glue"] = round(time.time() - t0, 2)
    return _GLUE["kernels"]


def _glue_decline(why):
    STATS["glue_declined"] += 1
    STATS["glue_declined_by"][why] = STATS["glue_declined_by"].get(why, 0) + 1


def _glue_ok(tensors, out_numel):
    """Return None if the `glue` kernels can handle these tensors, else the reason."""
    if _glue_kernels() is None:
        return "no_nvrtc"
    for t in tensors:
        if not (
            t.is_cuda
            and t.dtype == torch.float32
            and t.is_contiguous()
            and t.numel() == out_numel
            and t.data_ptr() % 16 == 0
        ):
            return "layout"
    if out_numel % 4 or out_numel >= 2**31:
        return "layout"
    return None


def _glue_serve(name, key, ref_fn, run_fn):
    """Return None if the kernel matches torch bitwise, else the reason.

    Checks once per `key`, outside CUDA graph capture.
    """
    ok = _GLUE["ok"].get(key)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return "unproven_in_capture"
        ref = ref_fn()
        got = run_fn()
        ok = bool(torch.equal(got, ref))
        _GLUE["ok"][key] = ok
        STATS["glue_bitcmp"][f"{name}:{'x'.join(map(str, key[1]))}"] = "served" if ok else "refused"
        del ref, got
    return None if ok else "glue_bitcmp"


def glue_affine(sc, x, sb, words):
    """Return the AdaLN output `sc * x + sb`, with `sc` already passed through sigmoid."""
    if "glue" in words:
        why = _glue_ok((sc, x, sb), x.numel())
        if why is None:
            n4 = x.numel() // 4
            run = lambda: (
                lambda y: (
                    _GLUE["kernels"]["dx_affine4"](
                        grid=((n4 + 255) // 256, 1, 1), block=(256, 1, 1), args=[sc, x, sb, y, n4]
                    ),
                    y,
                )[1]
            )(torch.empty_like(x))  # noqa: E731
            why = _glue_serve("affine", ("affine", tuple(x.shape)), lambda: sc * x + sb, run)
            if why is None:
                STATS["glue_fused"] += 1
                return run()
        _glue_decline(why)
    return sc * x + sb


def glue_gres(a, g, o, words):
    """Return the gated residual `a + g * o`."""
    if "glue" in words:
        why = _glue_ok((a, g, o), a.numel())
        if why is None:
            n4 = a.numel() // 4
            run = lambda: (
                lambda y: (
                    _GLUE["kernels"]["dx_gres4"](
                        grid=((n4 + 255) // 256, 1, 1), block=(256, 1, 1), args=[a, g, o, y, n4]
                    ),
                    y,
                )[1]
            )(torch.empty_like(a))  # noqa: E731
            why = _glue_serve("gres", ("gres", tuple(a.shape)), lambda: a + g * o, run)
            if why is None:
                STATS["glue_fused"] += 1
                return run()
        _glue_decline(why)
    return a + g * o


def glue_swiglu(h, ab, words):
    """Return `(silu(gates) * x) * ab`, where `x, gates = h.chunk(2, -1)`."""
    if "glue" in words:
        inner = h.shape[-1] // 2
        why = None
        if _glue_kernels() is None:
            why = "no_nvrtc"
        elif not (
            h.is_cuda
            and h.dtype == torch.float32
            and ab.dtype == torch.float32
            and h.is_contiguous()
            and ab.is_contiguous()
            and h.shape[-1] == 2 * inner
            and inner % 4 == 0
            and ab.shape[-1] == inner
            and ab.numel() * 2 == h.numel()
            and ab.numel() < 2**31
            and h.data_ptr() % 16 == 0
            and ab.data_ptr() % 16 == 0
        ):
            why = "layout"
        if why is None:
            n4 = ab.numel() // 4
            run = lambda: (
                lambda y: (
                    _GLUE["kernels"]["dx_swiglu4"](
                        grid=((n4 + 255) // 256, 1, 1), block=(256, 1, 1), args=[h, ab, y, n4, int(inner)]
                    ),
                    y,
                )[1]
            )(torch.empty_like(ab))  # noqa: E731

            def ref():
                x_, gates = h.chunk(2, dim=-1)
                return (F.silu(gates) * x_) * ab

            why = _glue_serve("swiglu", ("swiglu", tuple(ab.shape)), ref, run)
            if why is None:
                STATS["glue_fused"] += 1
                return run()
        _glue_decline(why)
    x_, gates = h.chunk(2, dim=-1)
    return (F.silu(gates) * x_) * ab


class Schedule:
    """Forward for one DiffusionTransformer using cached pair bias and mask terms.

    `terms` returns `(bias_layers, maskterm, all_ones)`, or None to fall back. `maskterm` is
    additive, and `bias_layers[i]` must match upstream's
    `proj_z(bias).repeat_interleave(multiplicity, 0)` for layer i.
    """

    def __init__(
        self,
        dt,
        terms: Callable,
        words: Sequence[str] = ("par", "mask"),
        n_spath: int = 1,
        prefetch: int = 1,
        prev_forward: Optional[Callable] = None,
    ):
        self.dt = dt
        self.terms = terms
        self.words = tuple(w for w in words if w in WORDS)
        self.par = "par" in self.words
        self.mask = "mask" in self.words
        if torch.cuda.is_available():
            cc = tuple(torch.cuda.get_device_capability())
            kept = []
            for w in self.words:
                if w in PROVEN_CC and cc not in PROVEN_CC[w]:
                    STATS["cc_refused"][w] = "unproven_cc:sm_%d%d" % cc
                else:
                    kept.append(w)
            self.words = tuple(kept)
        self.sba = "sba" in self.words
        self.smx = "smx" in self.words
        self.glue = "glue" in self.words
        if self.glue:
            _glue_kernels()
        if self.sba:
            _sba_kernel()
        if self.smx:
            _smx_kernels()  # Compile the fused softmax kernels now, outside CUDA graph capture.
        self.n_spath = int(n_spath)
        self.prefetch = int(prefetch)
        self.prev_forward = prev_forward  # Forward to use for calls this schedule can't handle.
        self._res = {}
        STATS["n_spath"], STATS["prefetch"] = self.n_spath, self.prefetch

    def _resources(self, device) -> _Res:
        r = self._res.get(device)
        if r is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "dx_token: the first call of this DiffusionTransformer happened during CUDA graph capture. Run "
                    "one eager call before capturing."
                )
            r = _Res(device, self.n_spath)
            self._res[device] = r
        return r

    def __call__(self, a, s, bias=None, mask=None, to_keys=None, multiplicity=1):
        STATS["calls"] += 1
        dt = self.dt
        if (
            to_keys is not None
            or dt.training
            or (not a.is_cuda)
            or torch.is_grad_enabled()
            and (a.requires_grad or s.requires_grad)
        ):
            _prev(
                "to_keys" if to_keys is not None else "training" if dt.training else "cpu" if not a.is_cuda else "grad"
            )
            return self.prev_forward(a, s, bias, mask, to_keys, multiplicity)
        got = self.terms(dt, bias, mask, multiplicity)
        if got is None:
            _prev("no_terms")
            return self.prev_forward(a, s, bias, mask, to_keys, multiplicity)
        bias_layers, maskterm, all_ones = got
        if self.mask and all_ones is True:
            maskterm_eff = None
            STATS["mask_skipped"] += 1
        else:
            STATS["mask_applied"] += 1
            if maskterm is None:  # No cached term, so compute upstream's mask term.
                maskterm = (1 - mask[:, None, None].float()) * -dt.layers[0].pair_bias_attn.inf
            maskterm_eff = maskterm
        if torch.cuda.is_current_stream_capturing():
            STATS["capturing_calls"] += 1
        if not self.par:
            return self._forward_serial(a, s, bias_layers, maskterm_eff)
        STATS["calls_par"] += 1
        return self._forward_par(a, s, bias_layers, maskterm_eff)

    # This single-stream path is upstream's op sequence, with its DiffusionTransformerLayer, AdaLN,
    # AttentionPairBias and ConditionedTransitionBlock forwards inlined literally.
    def _forward_serial(self, a, s, bias_layers, maskterm):
        for i, layer in enumerate(self.dt.layers):
            a = _layer_serial(layer, a, s, bias_layers[i], maskterm, self.words)
            STATS["layers"] += 1
        return a

    def _forward_par(self, a, s, bias_layers, maskterm):
        dt = self.dt
        layers = dt.layers
        L = len(layers)
        res = self._resources(a.device)
        res.reset()
        M = torch.cuda.current_stream(a.device)
        Bm, N, D = a.shape
        s2 = s.reshape(-1, s.shape[-1])
        s3 = s2.view(s.shape[0], s.shape[1], s.shape[2]) if s2.data_ptr() != s.data_ptr() else s
        apb0 = layers[0].pair_bias_attn
        H, Dh, c_s = apb0.num_heads, apb0.head_dim, apb0.c_s
        dim_inner = layers[0].transition.a_to_b.weight.shape[0]
        S = {}

        def issue(i):
            layer = layers[i]
            evf = res.event()
            evf.record(M)
            # Side-stream outputs are allocated on the main stream, which consumes them.
            new = lambda: torch.empty((Bm, N, D), dtype=s.dtype, device=s.device)  # noqa: E731
            sc, sb, og, tsc, tsb, tg = new(), new(), new(), new(), new(), new()
            jobs = (
                (lambda: _spath_adaln(layer.adaln, s3, sc, sb)),
                (
                    lambda: (
                        _spath_gate(layer.output_projection[0], s2, og),
                        _spath_gate(layer.transition.output_projection[0], s2, tg),
                    )
                ),
                (lambda: _spath_adaln(layer.transition.adaln, s3, tsc, tsb)),
            )
            evs = []
            for j, job in enumerate(jobs):
                st = res.sstreams[(3 * i + j) % len(res.sstreams)]
                st.wait_event(evf)
                with torch.cuda.stream(st):
                    job()
                e = res.event()
                e.record(st)
                evs.append(e)
            S[i] = (sc, sb, og, tsc, tsb, tg, evs)

        for i in range(min(L, self.prefetch + 1)):
            issue(i)
        sk, sv, sg = res.astreams
        for i, layer in enumerate(layers):
            nxt = i + self.prefetch + 1
            if nxt < L and nxt not in S:
                issue(nxt)
            sc, sb, og, tsc, tsb, tg, evs = S.pop(i)
            ad, apb, tr = layer.adaln, layer.pair_bias_attn, layer.transition
            # AdaLN(a, s), as in transformersv2.py:27-30.
            b = F.layer_norm(a, ad.a_norm.normalized_shape, ad.a_norm.weight, ad.a_norm.bias, ad.a_norm.eps)
            M.wait_event(evs[0])
            b = glue_affine(sc, b, sb, self.words)
            # AttentionPairBias with the cached bias, as in attentionv2.py:87-111.
            b2 = b.view(-1, D)
            kbuf = torch.empty((Bm, N, c_s), dtype=b.dtype, device=b.device)
            vbuf = torch.empty((Bm, N, c_s), dtype=b.dtype, device=b.device)
            gbuf = torch.empty((Bm, N, c_s), dtype=b.dtype, device=b.device)
            evb = res.event()
            evb.record(M)
            sk.wait_event(evb)
            with torch.cuda.stream(sk):
                torch.mm(b2, apb.proj_k.weight.t(), out=kbuf.view(-1, c_s))
            ek = res.event()
            ek.record(sk)
            sv.wait_event(evb)
            with torch.cuda.stream(sv):
                torch.mm(b2, apb.proj_v.weight.t(), out=vbuf.view(-1, c_s))
            ev_ = res.event()
            ev_.record(sv)
            sg.wait_event(evb)
            with torch.cuda.stream(sg):
                torch.mm(b2, apb.proj_g.weight.t(), out=gbuf.view(-1, c_s))
                gbuf.sigmoid_()
            eg = res.event()
            eg.record(sg)
            q = F.linear(b, apb.proj_q.weight, apb.proj_q.bias).view(Bm, -1, H, Dh)
            k = kbuf.view(Bm, -1, H, Dh)
            v = vbuf.view(Bm, -1, H, Dh)
            M.wait_event(ek)
            attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            attn = softmax_scale_bias_mask(attn, Dh**0.5, bias_layers[i].float(), maskterm, self.words)
            M.wait_event(ev_)
            o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
            del attn
            o = o.reshape(Bm, -1, c_s)
            M.wait_event(eg)
            o = F.linear(gbuf * o, apb.proj_o.weight)
            # Gate and residual, as in transformersv2.py:202-204.
            M.wait_event(evs[1])
            a = glue_gres(a, og, o, self.words)
            del o, b, b2, q, k, v, kbuf, vbuf, gbuf
            # ConditionedTransitionBlock(a, s), as in transformersv2.py:61-65.
            tad = tr.adaln
            t = F.layer_norm(a, tad.a_norm.normalized_shape, tad.a_norm.weight, tad.a_norm.bias, tad.a_norm.eps)
            M.wait_event(evs[2])
            t = glue_affine(tsc, t, tsb, self.words)
            t2 = t.view(-1, D)
            abuf = torch.empty((Bm, N, dim_inner), dtype=t.dtype, device=t.device)
            evt = res.event()
            evt.record(M)
            sk.wait_event(evt)
            with torch.cuda.stream(sk):
                torch.mm(t2, tr.a_to_b.weight.t(), out=abuf.view(-1, dim_inner))
            ea = res.event()
            ea.record(sk)
            h = F.linear(t, tr.swish_gate[0].weight)
            M.wait_event(ea)
            bb = glue_swiglu(h, abuf, self.words)  # SwiGLU.forward (utils.py:34-35) times a_to_b(t).
            out = F.linear(bb, tr.b_to_a.weight)
            a = glue_gres(a, tg, out, self.words)
            del t, t2, abuf, h, bb, out, sc, sb, og, tsc, tsb, tg
            STATS["layers"] += 1
        # The main stream has already waited on every side stream.
        return a


def _layer_serial(layer, a, s, bias_i, maskterm, words=()):
    """Run one layer on one stream with the cached bias and mask term.

    A `maskterm` of None skips the mask add.
    """
    ad, apb, tr = layer.adaln, layer.pair_bias_attn, layer.transition
    b = ad.a_norm(a)
    sn = ad.s_norm(s)
    b = glue_affine(torch.sigmoid(ad.s_scale(sn)), b, ad.s_bias(sn), words)
    B = b.shape[0]
    q = apb.proj_q(b).view(B, -1, apb.num_heads, apb.head_dim)
    k = apb.proj_k(b).view(B, -1, apb.num_heads, apb.head_dim)
    v = apb.proj_v(b).view(B, -1, apb.num_heads, apb.head_dim)
    g = apb.proj_g(b).sigmoid()
    with torch.autocast("cuda", enabled=False):
        attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
        attn = softmax_scale_bias_mask(attn, apb.head_dim**0.5, bias_i.float(), maskterm, words)
        o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
    o = o.reshape(B, -1, apb.c_s)
    o = apb.proj_o(g * o)
    a = glue_gres(a, layer.output_projection(s), o, words)
    tad = tr.adaln
    t = tad.a_norm(a)
    sn2 = tad.s_norm(s)
    t = glue_affine(torch.sigmoid(tad.s_scale(sn2)), t, tad.s_bias(sn2), words)
    bb = glue_swiglu(tr.swish_gate[0](t), tr.a_to_b(t), words) if "glue" in words else tr.swish_gate(t) * tr.a_to_b(t)
    return glue_gres(a, tr.output_projection(s), tr.b_to_a(bb), words)


def install(dt, terms: Callable, words=("par", "mask"), n_spath: int = 1, prefetch: int = 1) -> Schedule:
    """Install the schedule as `dt`'s instance forward, overriding class-level patches."""
    why = qualifies(dt)
    if why is not None:
        raise ValueError(f"dx_token: this DiffusionTransformer does not match the token transformer structure ({why})")
    cls_forward = type(dt).forward
    # Fallback forward, looked up at call time so later class patches apply.
    prev = lambda *a, **k: type(dt).forward(dt, *a, **k)  # noqa: E731
    sch = Schedule(dt, terms, words=words, n_spath=n_spath, prefetch=prefetch, prev_forward=prev)
    dt.__dict__["forward"] = sch
    dt.__dict__["_dx_schedule"] = sch
    _log(
        "installed on",
        type(dt).__name__,
        "words",
        sch.words,
        "class forward at install:",
        getattr(cls_forward, "__name__", cls_forward),
    )
    return sch


def uninstall(dt) -> bool:
    if "_dx_schedule" in dt.__dict__:
        dt.__dict__.pop("forward", None)
        dt.__dict__.pop("_dx_schedule", None)
        return True
    return False
