# Parts are from enformer-pytorch's modeling_enformer.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): attention caches its positional keys,
# and calls this kit's kernels.
"""Fused relative-position attention kernels for Enformer.

Exact fused rel-pos attention for enformer-pytorch: the replacement Attention forward (cuBLAS
content GEMM as stock -> rel band GEMM (custom kernel, cuBLAS's K order) -> fused add + softmax
(cunn's warp-persistent order) -> cuBLAS attn.v as stock -> to_out), bitwise per layer against the
stock forward.
"""

import os

import torch
from einops import rearrange
from enformer_pytorch.modeling_enformer import get_positional_embed, relative_shift

SO_PATH = None  # Path to a prebuilt extension. If unset, nvcc builds it from source.

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        so = SO_PATH
        if so:
            import importlib.util

            spec = importlib.util.spec_from_file_location("enformer_xattn_ext", so)
            _EXT = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_EXT)
        else:
            from torch.utils.cpp_extension import load_inline

            src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "enformer_xattn.cu")).read()
            _EXT = load_inline(
                name="enformer_xattn_ext",
                cpp_sources="",
                cuda_sources=src,
                functions=None,
                extra_cuda_cflags=["-O3"],
                verbose=False,
                is_python_module=True,
            )
    return _EXT


ORDER = {"order": 0}

SOFTMAX = {"fn": "add2_softmax_exact"}


def plain_float32() -> bool:
    """Return whether float32 matmuls run in full precision rather than TF32."""
    return torch.backends.cuda.matmul.fp32_precision != "tf32" and os.environ.get("NVIDIA_TF32_OVERRIDE") != "1"


def relk_of(self, n, device):
    key = (n, str(device), plain_float32())
    cache = self.__dict__.setdefault("_xattn_relk", {})
    if key not in cache:
        positions = get_positional_embed(n, self.num_rel_pos_features, device, use_tf_gamma=self.use_tf_gamma)
        positions = self.pos_dropout(positions)
        with torch.no_grad():
            cache[key] = rearrange(self.to_rel_k(positions), "n (h d) -> h n d", h=self.heads).contiguous()
    return cache[key]


KERNEL_N = 1536  # Sequence length the kernels are built for, with 64-wide heads.
KERNEL_DIM_KEY = 64


def exact_forward(self, x):
    """Run attention with the fused kernels when supported, else with upstream's arithmetic.

    Cached positional keys are never evicted, since captured CUDA graphs read them.
    """
    n, h, device = x.shape[-2], self.heads, x.device
    q = self.to_q(x)
    k = self.to_k(x)
    v = self.to_v(x)
    if n != KERNEL_N or q.shape[-1] != h * KERNEL_DIM_KEY:
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
        q = q * self.scale
        content_logits = torch.einsum("b h i d, b h j d -> b h i j", q + self.rel_content_bias, k)
        rel_logits = relative_shift(
            torch.einsum("b h i d, h j d -> b h i j", q + self.rel_pos_bias, relk_of(self, n, device))
        )
        attn = self.attn_dropout((content_logits + rel_logits).softmax(dim=-1))
        out = rearrange(torch.einsum("b h i j, b h j d -> b h i d", attn, v), "b h n d -> b n (h d)")
        return self.to_out(out)
    q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))
    q = q * self.scale
    content_logits = torch.einsum("b h i d, b h j d -> b h i j", q + self.rel_content_bias, k)
    rel_k = relk_of(self, n, device)
    if plain_float32():
        rel_band = ext().rel_band_gemm((q + self.rel_pos_bias).contiguous(), rel_k, ORDER["order"])
    else:
        rel_band = torch.einsum("b h i d, h j d -> b h i j", q + self.rel_pos_bias, rel_k)
        # Keep only the band of logits that `relative_shift` would keep.
        rel_band = rel_band.flatten(2)[..., n - 1 :].unfold(2, n, 2 * n - 2).contiguous()
    attn = getattr(ext(), SOFTMAX["fn"])(content_logits.contiguous(), rel_band)
    attn = self.attn_dropout(attn)
    out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.to_out(out)
