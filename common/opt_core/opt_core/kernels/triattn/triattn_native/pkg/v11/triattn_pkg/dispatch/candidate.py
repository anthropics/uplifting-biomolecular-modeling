"""Dispatch each triangle-attention forward call to the fastest kernel for its inputs.

    best(q, k, v, bias, mask=None, scale=None) -> out

The CUDA kernels are built for sm_90a and sm_80 and are routed only to those GPUs.
"""

from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE)
for p in (
    HERE,
    os.path.join(PKG_ROOT, "triton"),
    os.path.join(PKG_ROOT, "cuda"),
    os.path.join(PKG_ROOT, "cuda_c"),
    os.path.join(PKG_ROOT, "cuda_b"),
    os.path.join(PKG_ROOT, "cuda_80"),
    os.path.join(HERE, "kernels"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from triattn.k11 import Unsupported  # noqa: E402

from pins import PINS  # noqa: E402

sys.path.remove(HERE)  # Remove HERE from sys.path so kernels/ cannot shadow a user's `kernels` module.

CUDA_B_MIN_S = 512  # Minimum S for cuda_b on sm_90 with bf16 and D = 32.
CUDA_B_MAX_S = 3072
HIGH_BAND_KERNEL = "cuda_c"  # Kernel for 3072 < S <= 4096, either cuda_c or cuda_b.
CUDA_C_MAX_S = 4096
K13_MAX_S = 640
GLUON_DIMS = (16, 32)
K10_DIMS = (16, 32, 64, 128)
SM80_DIMS = (16, 32, 64)
SM90 = (9, 0)
SM80 = (8, 0)

_impl = {}


def _load(name):
    f = _impl.get(name)
    if f is None:
        if name == "k13":
            from k13 import triattn_k13 as f
        elif name == "tri":
            from candidate_tri import tri as f
        elif name == "cuda":
            from triattn_cuda import forward as f
        elif name == "cuda_c":
            from triattn_mw import triangle_attention as f
        elif name == "cuda_b":
            from triattn_m1 import triangle_attention_m1 as f
        elif name == "cuda_80":
            from triattn_sm80 import triangle_attention_sm80 as f
        else:
            raise KeyError(name)
        _impl[name] = f
    return f


def _import_tri_candidate():
    """Load triton/candidate.py as `candidate_tri` so it cannot clash with this module."""
    import importlib.util

    if "candidate_tri" in sys.modules:
        return
    spec = importlib.util.spec_from_file_location("candidate_tri", os.path.join(PKG_ROOT, "triton", "candidate.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["candidate_tri"] = mod
    spec.loader.exec_module(mod)


_CC = {}
_GLUON = None
K12_MIN_S_16 = 256  # Minimum S at which `tri` uses k12 when the bias has q's dtype. Must match triton/candidate.py.
K12_MIN_S_32 = 320  # Minimum S for k12 with an fp32 bias.


def _gluon_available() -> bool:
    global _GLUON
    if _GLUON is None:
        import importlib.util

        try:
            _GLUON = importlib.util.find_spec("triton.experimental.gluon") is not None
        except (ImportError, ValueError):
            _GLUON = False
    return _GLUON


def _gluon_route(name: str) -> str:
    if not _gluon_available():
        raise Unsupported(
            f"needs_triton_gluon: route {name} is a Gluon kernel (triton.experimental.gluon, Triton >= 3.6) and this "
            "interpreter's triton does not carry it"
        )
    return name


def _cc(dev) -> tuple:
    r = _CC.get(dev)
    if r is None:
        r = tuple(torch.cuda.get_device_capability(dev))
        _CC[dev] = r
    return r


def _sm90(dev) -> bool:
    return _cc(dev) == SM90


def route(q, k, v, bias, mask=None) -> str:
    """Return the kernel name that `best` uses for these arguments, or raise Unsupported."""
    if not (torch.is_tensor(q) and q.is_cuda):
        raise Unsupported("CUDA tensors only")
    if q.dim() == 4:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    if q.dim() != 5 or k.dim() != 5 or v.dim() != 5:
        raise Unsupported(
            f"unsupported rank: q/k/v must be [B,N,H,S,D] or [N,H,S,D], got {q.dim()}/{k.dim()}/{v.dim()}"
        )
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise Unsupported(f"unsupported dtype {q.dtype}/{k.dtype}/{v.dtype} (bf16 / fp16 only)")
    D, S_q, S_k = q.shape[-1], q.shape[-2], k.shape[-2]
    B, N, H = q.shape[0], q.shape[1], q.shape[2]
    if D not in K10_DIMS:
        raise Unsupported(f"unsupported head_dim {D} (supported: {K10_DIMS})")
    if tuple(k.shape) != (B, N, H, S_k, D) or tuple(v.shape) != (B, N, H, S_k, D):
        raise Unsupported(
            f"unsupported shape: k/v must be [B,N,H,S_kv,D] = {[B, N, H, S_k, D]}, got "
            f"{list(k.shape)} / {list(v.shape)}"
        )
    if bias is not None:
        bb = bias if bias.dim() == 5 else (bias.unsqueeze(0) if bias.dim() == 4 else bias)
        if bb.dim() != 5 or tuple(bb.shape) != (B, 1, H, S_q, S_k):
            raise Unsupported(
                f"unsupported bias shape {list(bias.shape)}: must be [B,1,H,S_q,S_kv] = {[B, 1, H, S_q, S_k]} (one "
                "pair bias shared by all N rows; per-row biases are not triangle attention)"
            )
    if mask is not None:
        mm = mask if mask.dim() == 5 else (mask.unsqueeze(0) if mask.dim() == 4 else mask)
        if mm.dim() != 5 or tuple(mm.shape) != (B, N, 1, 1, S_k):
            raise Unsupported(
                f"unsupported mask shape {list(mask.shape)}: must be a key mask [B,N,1,1,S_kv] = {[B, N, 1, 1, S_k]} "
                "(per-query masks are not supported)"
            )
    dense = q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    cc = _cc(q.device)
    sm90 = cc == SM90
    bf16_d32 = sm90 and q.dtype == torch.bfloat16 and D == 32 and S_q == S_k
    gluon_ok = sm90 and S_q == S_k and D in GLUON_DIMS
    if bf16_d32:
        if S_q < CUDA_B_MIN_S:
            return _gluon_route("k13") if dense else "cuda"
        if S_q <= CUDA_B_MAX_S or S_q > CUDA_C_MAX_S or HIGH_BAND_KERNEL == "cuda_b":
            if os.environ.get("TRIATTN_M1_FLAGS"):
                raise Unsupported("TRIATTN_M1_FLAGS is set: best routes only cuda_b's default instantiation (flags 0)")
            return "cuda_b"  # cuda_b also handles S > 4096, which cuda_c rejects.
        if os.environ.get("MW_GEOM"):
            raise Unsupported("MW_GEOM is set: best routes only cuda_c's default geometry (R=3, ring depth 4)")
        return "cuda_c"
    if cc == SM80 and q.dtype == torch.bfloat16 and D in SM80_DIMS and S_q == S_k:
        return "cuda_80"
    if gluon_ok and S_q <= K13_MAX_S:
        return _gluon_route("k13")
    if gluon_ok and S_q >= (K12_MIN_S_16 if (bias is not None and bias.dtype == q.dtype) else K12_MIN_S_32):
        return _gluon_route("tri")
    return "tri"


def best(q, k, v, bias, mask=None, scale=None):
    name = route(q, k, v, bias, mask)
    if q.dim() == 4:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        bias = bias.unsqueeze(0) if bias.dim() == 4 else bias
        mask = mask.unsqueeze(0) if (mask is not None and mask.dim() == 4) else mask
        squeeze = True
    else:
        squeeze = False
    if name == "tri":
        _import_tri_candidate()
    f = _load(name)
    try:
        if name in ("cuda", "cuda_c", "cuda_b", "cuda_80"):
            out = f(q, k, v, bias, mask=mask, scale=scale)
        else:
            out = f(q, k, v, bias, mask, scale)
    except Unsupported:
        raise
    except NotImplementedError as e:
        raise Unsupported(f"{name}: {e}") from e
    return out[0] if squeeze else out
