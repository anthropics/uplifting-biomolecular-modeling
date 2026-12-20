"""Triangle-attention forward kernel for A100 (sm_80) GPUs.

q, k, v are [B, N, H, S, D] bf16 with D in {16, 32, 64}. `bias` is [B, 1, H, S, S], shared by the N
pair rows. The optional lse output is log2 of the softmax denominator.

`mask` is an optional [B, N, 1, 1, S] bool tensor, True to attend, with any pattern per pair row. In
this kernel, a pair row with no attendable key attends uniformly to all S keys, as
cuequivariance_ops_torch does.

Before CUDA graph capture, make one eager call at the same or a larger size on the same device.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch

__version__ = "1.0.0"
BIAS_STAGING = "fp32 exact"
NOTES = (
    "sm_80 member of the triangle-attention kernel family: mma.sync.m16n8k16 bf16->fp32, ldmatrix, cp.async "
    "multistage ring (<= 163 KB shared memory), max-free exp2 streaming softmax, exact fp32 pair-bias staging in "
    "accumulator-fragment order, per-row live key-tile ranges (ragged masks hot), fix-list SAFE pass with a visible "
    "census, int64 addressing, no operand copies."
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_EXT = None
# Per-device buffers listing tiles to recompute. Old buffers are never freed, because captured
# graphs still write to them.
_FIX = {}
_CENSUS = {}
_FIX_MIN = 1 << 18


class Unsupported(NotImplementedError):
    """Raised before any work for inputs this kernel does not handle."""


class _Fallbacks(dict):
    """Fallback counters, refreshed from device buffers on each read (synchronizes)."""

    def _sync(self):
        tiles = 0
        for gens in _FIX.values():
            for b in gens:
                tiles += int(b[0].item())
        rag = uni = grp = 0
        for c in _CENSUS.values():
            v = c.tolist()
            rag += int(v[1])
            uni += int(v[2])
            grp += int(v[3])
        dict.__setitem__(self, "fix_tiles", tiles)
        dict.__setitem__(self, "general_rows", rag)
        dict.__setitem__(self, "uniform_rows", uni)
        dict.__setitem__(self, "list_rowgroups", grp)

    def __getitem__(self, k):
        self._sync()
        return dict.__getitem__(self, k)

    def get(self, k, d=None):
        self._sync()
        return dict.get(self, k, d)

    def items(self):
        self._sync()
        return dict.items(self)

    def values(self):
        self._sync()
        return dict.values(self)

    def keys(self):
        self._sync()
        return dict.keys(self)

    def __iter__(self):
        self._sync()
        return dict.__iter__(self)

    def __repr__(self):
        self._sync()
        return dict.__repr__(self)

    def copy(self):
        self._sync()
        return dict(dict.items(self))


FALLBACKS = _Fallbacks(copy=0, fix_tiles=0, general_rows=0, uniform_rows=0, list_rowgroups=0)


def fix_tiles() -> int:
    return FALLBACKS["fix_tiles"]


def _dims_wanted():
    env = os.environ.get("TRIATTN_SM80_DIMS", "")  # Comma-separated head dims to build, for development.
    return sorted({int(x) for x in env.split(",") if x.strip()}) if env else [16, 32, 64]


def _build(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    dims = _dims_wanted()
    csrc = os.path.join(_HERE, "csrc")
    sources = [os.path.join(csrc, "sm80_binding.cu")] + [os.path.join(csrc, f"inst_d{d}.cu") for d in dims]
    flags = ["-O3", "-std=c++17", "-gencode", "arch=compute_80,code=sm_80", "--expt-relaxed-constexpr", "-lineinfo", "-Xptxas", "-v", "-DNDEBUG"]
    flags += [f"-DTS_HAVE_D{d}" for d in dims]
    extra = os.environ.get("TRIATTN_SM80_NVCC_FLAGS", "")  # Extra nvcc flags, for development only.
    if extra:
        flags += extra.split()
    name = (
        "triattn_sm80_ext"
        if (dims == [16, 32, 64] and not extra)
        else "triattn_sm80_ext_" + "_".join(map(str, dims)) + (f"_{abs(hash(extra)) % 100000}" if extra else "")
    )
    arch_prev = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"  # Otherwise cpp_extension also targets the visible device's arch.
    try:
        _EXT = load(
            name=name,
            sources=sources,
            extra_include_paths=[csrc],
            extra_cuda_cflags=flags,
            extra_cflags=["-O3", "-std=c++17"] + [f"-DTS_HAVE_D{d}" for d in dims],
            verbose=verbose,
        )
    finally:
        if arch_prev is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = arch_prev
    return _EXT


def _capturing(device) -> bool:
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _fix_buffer(device, n: int) -> "torch.Tensor":
    """Return this device's fix buffer with room for n int32, growing it if needed.

    Growth is rejected during capture, since the zero-fill would be recorded into the graph.
    """
    gens = _FIX.setdefault(device, [])
    if not gens or gens[-1].numel() < n:
        if _capturing(device):
            raise Unsupported(
                f"fix-buffer growth to {n} int32 (largest generation {gens[-1].numel() if gens else 0}) requested "
                "while the current stream is capturing a CUDA graph: make one eager (non-captured) call at this "
                "shape or a larger one on this device first"
            )
        gens.append(
            torch.zeros(max(n, _FIX_MIN, 2 * gens[-1].numel() if gens else 0), dtype=torch.int32, device=device)
        )
        _census_buffer(device)
    return gens[-1]


def _census_buffer(device) -> "torch.Tensor":
    c = _CENSUS.get(device)
    if c is None:
        if _capturing(device):
            raise Unsupported(
                "the mask census buffer of this device does not exist yet and the current stream is capturing a CUDA "
                "graph: make one eager (non-captured) call on this device first"
            )
        _CENSUS[device] = c = torch.zeros(4, dtype=torch.int32, device=device)
    return c


def _require_cc80(device) -> None:
    cc = tuple(torch.cuda.get_device_capability(device))
    if cc != (8, 0):
        raise Unsupported(f"device cc {cc[0]}.{cc[1]}: this member is built and measured for cc 8.0 (A100-class) only")


def _layout_problem(name: str, t: torch.Tensor) -> Optional[str]:
    if t.stride(-1) != 1:
        return f"{name}.stride(-1) = {t.stride(-1)} (must be 1)"
    for d, s in enumerate(t.stride()[:-1]):
        if int(s) % 8 != 0 or int(s) < 0:
            return f"{name}.stride({d}) = {int(s)} (must be a non-negative multiple of 8 elements)"
    if t.data_ptr() % 16 != 0:
        return f"{name} base address not 16-byte aligned"
    return None


def stage_mask(mask: torch.Tensor, B: int, N: int, S: int, R: int, device):
    """Return the union of the row masks, plus each row's key range and bitmask."""
    if mask.dim() == 5 and (mask.shape[2] != 1 or mask.shape[3] != 1):
        raise Unsupported(
            f"mask shape {tuple(mask.shape)}: per-head / per-query masks are not served (expect [B,N,1,1,S])"
        )
    if mask.numel() != B * N * S:
        raise ValueError(f"mask shape {tuple(mask.shape)} does not match B={B}, N={N}, S={S}")
    _require_cc80(mask.device)
    census = _census_buffer(device)
    m = mask.reshape(B, N, S)
    if m.dtype == torch.bool:
        m = m.contiguous().view(torch.uint8)
    elif m.dtype != torch.uint8:
        m = (m != 0).contiguous().view(torch.uint8)
    m = m.contiguous()
    keyany, rows, maskw = _build().stage_mask(m, census, int(R))
    return keyany, rows, maskw


def stage_bias(bias: torch.Tensor, scale: float, keyany: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Stage `bias / scale` as fp32 in accumulator-fragment order.

    If there is a mask, pass `keyany` from `stage_mask`. Reuse the result as `bias_staged` only with
    the same bias, scale and `keyany`.
    """
    _require_cc80(bias.device)
    return _build().stage_bias(bias[:, 0], float(scale), keyany)


def geometry(D=32, small=False):
    """Return the kernel geometry for head dim D, or the short-sequence variant if `small`."""
    r, qg, st, warps, bm, smem_hot, smem_safe, rw, small_max, small_max_rows = _build().geometry(int(D), bool(small))
    return dict(
        D=int(D),
        R=r,
        RW=rw,
        QG=qg,
        STAGES=st,
        warps=warps,
        threads=32 * warps,
        BM=bm,
        BN=64,
        smem_hot=smem_hot,
        smem_safe=smem_safe,
        small=bool(small),
        small_max=small_max,
        small_max_rows=small_max_rows,
    )


def triangle_attention_sm80(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_lse: bool = False,
    *,
    bias_staged: Optional[torch.Tensor] = None,
    dbg: int = 0,
):
    squeeze = q.dim() == 4
    if squeeze:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        bias = bias.reshape(1, *bias.shape[-4:]) if bias.dim() >= 4 else bias
        if mask is not None:
            mask = (
                mask.reshape(1, *mask.shape[-4:])
                if mask.dim() >= 4
                else mask.reshape(1, mask.shape[0], 1, 1, mask.shape[-1])
            )
    if q.dim() != 5:
        raise Unsupported(f"q rank {q.dim()}: expect [B,N,H,S,D] or [N,H,S,D]")
    B, N, H, S, D = q.shape
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise Unsupported(f"q/k/v dtype {q.dtype}/{k.dtype}/{v.dtype}: bf16 only (fp16 is not served by this member)")
    if D not in (16, 32, 64):
        raise Unsupported(f"D={D}: head dim must be 16, 32 or 64")
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda and (mask is None or mask.is_cuda)):
        raise Unsupported("CUDA tensors only")
    if k.dim() != 5 or v.dim() != 5 or k.shape[:3] != q.shape[:3] or k.shape[4] != D or v.shape != k.shape:
        raise Unsupported(
            f"q/k/v shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}: expect identical [B,N,H,S,D]"
        )
    if k.shape[3] != S:
        raise Unsupported(f"S_q={S} != S_kv={k.shape[3]}: only square (S_q == S_kv) triangle attention is served")
    if bias.dim() != 5 or bias.shape[0] != B or bias.shape[2] != H or bias.shape[3] != S or bias.shape[4] != S:
        raise Unsupported(f"bias shape {tuple(bias.shape)}: expect [B,1,H,S,S] (one pair bias shared by the N rows)")
    if bias.shape[1] != 1:
        raise Unsupported(
            f"bias shape {tuple(bias.shape)}: per-row biases (dim 1 = {bias.shape[1]}) are not triangle "
            "attention; expect [B,1,H,S,S]"
        )
    if bias.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise Unsupported(f"bias dtype {bias.dtype}: fp32 | bf16 | fp16")
    if mask is not None:
        if mask.dim() != 5 or mask.shape[0] != B or mask.shape[1] != N or mask.shape[4] != S:
            raise Unsupported(f"mask shape {tuple(mask.shape)}: expect [B,N,1,1,S] (one key mask per pair row)")
        if mask.shape[2] != 1 or mask.shape[3] != 1:
            raise Unsupported(
                f"mask shape {tuple(mask.shape)}: per-head / per-query masks are not served (expect [B,N,1,1,S])"
            )
    for name, t in (("q", q), ("k", k), ("v", v)):
        why = _layout_problem(name, t)
        if why:
            raise Unsupported(f"operand layout: {why}")
    dev = q.device
    _require_cc80(dev)
    if D not in _dims_wanted():
        raise Unsupported(f"D={D}: not in this build's head dims {_dims_wanted()} (TRIATTN_SM80_DIMS)")
    ext = _build()
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    geo = ext.geometry(D, False)
    dense = all(t.stride(3) <= 512 for t in (q, k, v))
    if S <= int(geo[8]) or (dense and S <= int(geo[9])):
        geo = ext.geometry(D, True)
    R = int(geo[0])
    # This can raise during graph capture, so call it before launching any kernels.
    fix = _fix_buffer(dev, int(ext.fix_elems(B, N, H, S, D)))
    keyany = rows = maskw = None
    if mask is not None:
        keyany, rows, maskw = stage_mask(mask, B, N, S, R, dev)
    if bias_staged is None:
        bias_staged = ext.stage_bias(bias[:, 0], float(scale), keyany)
    out = torch.empty(B, N, H, S, D, dtype=torch.bfloat16, device=dev)
    lse = torch.empty(B, N, H, S, dtype=torch.float32, device=dev) if return_lse else None
    ext.fwd(q, k, v, bias_staged, rows, maskw, float(scale), out, fix, lse, int(dbg))
    if squeeze:
        out = out[0]
        lse = lse[0] if lse is not None else None
    return (out, lse) if return_lse else out


triangle_attention = triangle_attention_sm80
