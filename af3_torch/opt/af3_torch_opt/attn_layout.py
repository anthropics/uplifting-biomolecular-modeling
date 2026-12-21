"""Triton layout copies for the q, k, v and output of grid self-attention.

The copies only move data, so outputs are bit-identical. `_attention` follows
`xfold/nn/attention.py` `GridSelfAttention._attention`, with upstream's code restated.
"""

from __future__ import annotations

COUNTS = {"calls": 0, "regrouped": 0, "small": 0, "generic": 0}
MIN_TOKENS = 512  # Shorter inputs use the einops path, which is faster for them.
BLOCK_R = 64
_STATE = {"kernel": None}
_BOUND = {"torch": None, "fastnn": None, "einops": None}


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def _kernel():
    if _STATE["kernel"] is not None:
        return _STATE["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def _regroup(SRC, DST, G, R, s_sb, s_sg, s_sr, s_db, s_dg, s_dr, D: tl.constexpr, BLOCK_R: tl.constexpr):
        pid_bg = tl.program_id(1).to(tl.int64)
        b = pid_bg // G
        g = pid_bg % G
        rs = (tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        ds = tl.arange(0, D).to(tl.int64)
        m = (rs[:, None] < R) & (ds[None, :] < D)
        v = tl.load(SRC + b * s_sb + g * s_sg + rs[:, None] * s_sr + ds[None, :], mask=m)
        tl.store(DST + b * s_db + g * s_dg + rs[:, None] * s_dr + ds[None, :], v, mask=m)

    _STATE["kernel"] = _regroup
    return _regroup


def regroup(src, dst, B, G, R, D, s_src, s_dst):
    """Copy a [B, G, R, D] tensor between strided layouts.

    D must be unit-stride.
    """
    import triton

    grid = (triton.cdiv(R, BLOCK_R), B * G)
    if "dead" not in _STATE:
        try:
            _kernel()[grid](
                src, dst, G, R, s_src[0], s_src[1], s_src[2], s_dst[0], s_dst[1], s_dst[2],
                D=D,
                BLOCK_R=BLOCK_R,
                num_warps=4,
            )
            return dst
        except Exception as e:  # noqa: BLE001
            _STATE["dead"] = repr(e)[:300]
    dst.as_strided((B, G, R, D), (*s_dst, 1)).copy_(src.as_strided((B, G, R, D), (*s_src, 1)))
    return dst


def head_major(t, h):
    """Copy a [b, n, h*d] tensor to a contiguous [b, h, n, d] tensor.

    The input must be contiguous, because its strides are computed from its shape.
    """
    torch = _BOUND["torch"]
    b, n, hd = t.shape
    d = hd // h
    out = torch.empty((b, h, n, d), dtype=t.dtype, device=t.device)
    return regroup(t, out, b, h, n, d, (n * hd, d, hd), (h * n * d, n * d, d))


def token_major(o):
    """Copy a [b, h, n, d] tensor to a contiguous [b, n, h*d] tensor.

    The input must be contiguous.
    """
    torch = _BOUND["torch"]
    b, h, n, d = o.shape
    out = torch.empty((b, n, h * d), dtype=o.dtype, device=o.device)
    regroup(o, out, b, h, n, d, (h * n * d, n * d, d), (n * h * d, d, h * d))
    return out


def _eligible(q, h) -> bool:
    fastnn = _BOUND["fastnn"]
    d = q.shape[-1] // h if q.dim() == 3 else 0
    return (
        q.is_cuda
        and q.dim() == 3
        and q.is_contiguous()
        and d in (16, 32, 64, 128)
        and d & (d - 1) == 0
        and fastnn.config.dot_product_attention_implementation == "triton"
        and q.dtype in (_BOUND["torch"].float16, _BOUND["torch"].bfloat16)
    )


def _attention(self, pair, mask, bias):
    """`GridSelfAttention._attention` restated with Triton layout copies for supported inputs."""
    torch, fastnn, einops = _BOUND["torch"], _BOUND["fastnn"], _BOUND["einops"]
    COUNTS["calls"] += 1
    q = self.q_projection(pair)
    k = self.k_projection(pair)
    v = self.v_projection(pair)

    small = q.dim() == 3 and q.shape[1] < MIN_TOKENS
    if small:
        COUNTS["small"] += 1
    if not small and _eligible(q, self.num_head) and k.is_contiguous() and v.is_contiguous():
        COUNTS["regrouped"] += 1
        q, k, v = map(lambda t: head_major(t, self.num_head), [q, k, v])

        weighted_avg = fastnn.dot_product_attention(q, k, v,
                                                    mask=mask,
                                                    bias=bias)

        weighted_avg = token_major(weighted_avg)

        gate_values = self.gating_query(pair)
        weighted_avg = _gate().mask_gate_(weighted_avg, gate_values)
        return self.output_projection(weighted_avg)
    else:
        if not small:
            COUNTS["generic"] += 1
        q, k, v = map(lambda t: einops.rearrange(
            t, 'b n (h d) -> b h n d', h=self.num_head), [q, k, v])

        weighted_avg = fastnn.dot_product_attention(q, k, v,
                                                    mask=mask,
                                                    bias=bias)

        weighted_avg = einops.rearrange(weighted_avg, 'b h n d -> b n (h d)')

    gate_values = self.gating_query(pair)

    weighted_avg *= torch.sigmoid(gate_values)
    return self.output_projection(weighted_avg)


def _gate():
    """Return the gate_fuse module, preferring one already imported.

    Importing it under another name would create a separate copy with its own settings.
    """
    import sys

    m = sys.modules.get("gate_fuse") or sys.modules.get("af3_torch_opt.gate_fuse")
    if m is not None:
        return m
    import importlib

    try:
        return importlib.import_module("gate_fuse")
    except ImportError:
        return importlib.import_module("af3_torch_opt.gate_fuse")


def _bind_modules():
    if _BOUND["torch"] is None:
        import importlib
        import torch

        _BOUND["torch"] = torch
        _BOUND["fastnn"] = importlib.import_module("xfold.fastnn")
        _BOUND["einops"] = importlib.import_module("einops")
    return _BOUND


def _is_stock(f, mod_name, qualname) -> bool:
    return getattr(f, "__module__", None) == mod_name and getattr(f, "__qualname__", "") == qualname


def install(model) -> dict:
    """Patch GridSelfAttention._attention unless it or `forward` was already replaced."""
    import importlib

    _bind_modules()
    am = importlib.import_module("xfold.nn.attention")
    GA = am.GridSelfAttention
    n = sum(1 for m in model.modules() if isinstance(m, GA))
    if getattr(GA, "_attn_layout", None):
        return {
            "installed": GA._attn_layout is True,
            "already": True,
            "modules": n,
            "reason": getattr(GA, "_attn_layout_reason", None),
        }
    probe = next((m for m in model.modules() if isinstance(m, GA)), None)
    if probe is None:
        raise RuntimeError(
            "attn_layout: the model has no GridSelfAttention module. xfold's code may have been modified."
        )
    for name in ("q_projection", "k_projection", "v_projection", "gating_query", "output_projection", "num_head"):
        if not hasattr(probe, name):
            raise RuntimeError(f"attn_layout: GridSelfAttention has no {name!r}. xfold's code may have been modified.")
    reason = None
    if _is_stock(GA._attention, am.__name__, "GridSelfAttention._attention") and _is_stock(
        GA.forward, am.__name__, "GridSelfAttention.forward"
    ):
        GA._stock_attention = GA._attention
        GA._attention = _attention
        installed = True
    else:
        installed = False
        reason = "class_rebound_by_a_kernel_lever"
    GA._attn_layout = True if installed else "aside"
    GA._attn_layout_reason = reason
    return {"installed": installed, "already": False, "modules": n, "reason": reason}
