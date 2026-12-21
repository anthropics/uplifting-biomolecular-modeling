"""Build triangle multiplication operands and outputs with tiled transpose copies.

The copies write the same bytes in the same layouts as upstream's strided copies, so results are
bitwise identical. The operand layouts follow the clones that torch's `bmm` makes in
`prepare_batch_matrix_for_cublas`, so the cuBLAS call keeps the same transposition flags, sizes and
leading dimensions. `forward` follows `xfold/nn/triangle_multiplication.py`
`TriangleMultiplication.forward`, with upstream's code restated.
"""

from __future__ import annotations

import types

COUNTS = {"calls": 0, "tiled": 0, "generic": 0}  # `generic` counts calls that fall back to upstream.
_STATE = {"kernel": None}


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def _kernel():
    """Build the tiled copy kernel on first use."""
    if _STATE["kernel"] is not None:
        return _STATE["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def _tile_copy(SRC, DST, X, Y, s_sb, s_sx, s_sy, s_db, s_dx, s_dy, BX: tl.constexpr, BY: tl.constexpr):
        b = tl.program_id(2).to(tl.int64)
        xs = (tl.program_id(0) * BX + tl.arange(0, BX)).to(tl.int64)
        ys = (tl.program_id(1) * BY + tl.arange(0, BY)).to(tl.int64)
        m = (ys[:, None] < Y) & (xs[None, :] < X)
        v = tl.load(SRC + b * s_sb + ys[:, None] * s_sy + xs[None, :] * s_sx, mask=m)
        tl.store(DST + b * s_db + ys[:, None] * s_dy + xs[None, :] * s_dx, v, mask=m)

    _STATE["kernel"] = _tile_copy
    return _tile_copy


BX, BY = 64, 64


def tile_copy(src, dst, B, X, Y, s_src, s_dst):
    import triton

    grid = (triton.cdiv(X, BX), triton.cdiv(Y, BY), B)
    if "dead" not in _STATE:
        try:
            _kernel()[grid](
                src, dst, X, Y, s_src[0], s_src[1], s_src[2], s_dst[0], s_dst[1], s_dst[2], BX=BX, BY=BY, num_warps=4
            )
            return dst
        except Exception as e:  # noqa: BLE001
            _STATE["dead"] = repr(e)[:300]
    dst.as_strided((B, X, Y), s_dst).copy_(src.as_strided((B, X, Y), s_src))
    return dst


def operands(projection, c):
    """Return the two einsum operands [c, N, N] from the gated projection [N, N, 2c]."""
    import torch

    N = projection.shape[0]
    assert projection.shape == (N, N, 2 * c) and projection.is_contiguous(), (
        tuple(projection.shape),
        projection.stride(),
    )
    kept = torch.empty((c, N, N), dtype=projection.dtype, device=projection.device)
    swapped = torch.empty((c, N, N), dtype=projection.dtype, device=projection.device)
    sP = projection.stride()
    tile_copy(projection, kept, N, c, N, (sP[0], 2 * sP[2], sP[1]), (N, N * N, 1))
    tile_copy(projection[:, :, 1:], swapped, N, c, N, (sP[1], 2 * sP[2], sP[0]), (N, N * N, 1))
    return kept, swapped.transpose(1, 2)


def channels_last(pair):
    import torch

    c, N, _ = pair.shape
    out = torch.empty((N, N, c), dtype=pair.dtype, device=pair.device)
    sc, si, sj = pair.stride()
    if sj <= si:
        tile_copy(pair, out, N, N, c, (si, sj, sc), (N * c, c, 1))
    else:
        tile_copy(pair, out, N, N, c, (sj, si, sc), (c, N * c, 1))
    return out


def _generic(projection, mask):
    """Move channels first and apply the mask, repeating upstream's code."""
    import torch

    projection = projection.permute(2, 0, 1)
    if mask is not None:
        projection *= mask[None, ...]
    return projection


def forward(self, pair, mask):
    """
    Args:
        pair (torch.Tensor): [N_token, N_token, c_pair]
        mask (torch.Tensor): [N_token]
    Returns:
        torch.Tensor: [N_token, N_token, c_pair]
    """
    import torch

    COUNTS["calls"] += 1

    pair = self.left_norm_input(pair)
    input_pair = pair

    projection = self.projection(pair)
    tiled = (
        projection.is_cuda
        and projection.dim() == 3
        and projection.is_contiguous()
        and (mask is None or mask.dim() == 2)
    )
    if not tiled:
        COUNTS["generic"] += 1
        return _stock_tail(self, projection, pair, input_pair, mask)
    COUNTS["tiled"] += 1
    gate = self.gate(pair)
    projection = _gate().mask_gate_(projection, gate, mask)

    a, b = operands(projection, self.c_pair)
    pair = torch.einsum(self.equation, a, b)

    pair = channels_last(pair)
    pair = self.center_norm(pair)
    pair = self.output_projection(pair)

    gate_out = self.gating_linear(input_pair)
    pair = _gate().mask_gate_(pair, gate_out)

    return pair


def _gate():
    """Return gate_fuse, preferring an already loaded copy so its settings and counters are shared."""
    import sys

    m = sys.modules.get("gate_fuse") or sys.modules.get("af3_torch_opt.gate_fuse")
    if m is not None:
        return m
    import importlib

    try:
        return importlib.import_module("gate_fuse")
    except ImportError:
        return importlib.import_module("af3_torch_opt.gate_fuse")


def _stock_tail(self, projection, pair, input_pair, mask):
    """Run TriangleMultiplication.forward from its permute on, verbatim."""
    import torch

    projection = projection.permute(2, 0, 1)
    if mask is not None:
        projection *= mask[None, ...]

    gate = self.gate(pair)
    gate = gate.permute(2, 0, 1)
    projection *= torch.sigmoid(gate)

    projection = projection.reshape(self.c_pair, 2, *projection.shape[1:])

    a, b = torch.chunk(projection, 2, dim=1)
    a, b = torch.squeeze(a, dim=1), torch.squeeze(b, dim=1)
    pair = torch.einsum(self.equation, a, b)

    pair = pair.permute(1, 2, 0)
    pair = self.center_norm(pair)
    pair = self.output_projection(pair)

    gate_out = self.gating_linear(input_pair)
    pair *= torch.sigmoid(gate_out)

    return pair


def _is_stock_forward(f, tm) -> bool:
    return (
        getattr(f, "__module__", None) == tm.__name__
        and getattr(f, "__qualname__", "") == "TriangleMultiplication.forward"
    )


def _kernel_adapters():
    import sys

    return [
        m
        for m in list(sys.modules.values())
        if (getattr(m, "__file__", None) or "").endswith("af3_kernels.py")
        and isinstance(getattr(m, "_ORIG", None), dict)
    ]


def install(model) -> dict:
    """Replace TriangleMultiplication.forward on the class or in af3_kernels' fallback table."""
    import importlib

    tm = importlib.import_module("xfold.nn.triangle_multiplication")
    TM = tm.TriangleMultiplication
    if getattr(TM, "_tri_layout", None):
        return {
            "installed": True,
            "already": True,
            "scope": TM._tri_layout,
            "reason": getattr(TM, "_tri_layout_reason", None),
        }
    found = [m for m in model.modules() if isinstance(m, TM)]
    if not found:
        raise RuntimeError(
            "tri_layout: the model has no TriangleMultiplication module. xfold's code may have been modified."
        )
    for name in (
        "projection", "gate", "center_norm", "output_projection", "gating_linear",
        "left_norm_input", "equation", "c_pair",
    ):
        if not hasattr(found[0], name):
            raise RuntimeError(
                f"tri_layout: TriangleMultiplication has no {name!r}. xfold's code may have been modified."
            )
    reason = None
    if _is_stock_forward(TM.forward, tm):
        TM._stock_forward = TM.forward
        TM.forward = forward
        scope = "class"
    else:
        aks = [ak for ak in _kernel_adapters() if _is_stock_forward(ak._ORIG.get("trimul"), tm)]
        if aks:
            TM._stock_forward = aks[0]._ORIG["trimul"]
            for ak in aks:
                ak._ORIG["trimul"] = forward
            scope = "fallback"
        else:
            scope = "none"
            reason = (
                "class_forward_rebound_and_no_stock_fallback_table"
                if not _kernel_adapters()
                else "adapter_fallback_is_not_the_stock_forward"
            )
    TM._tri_layout = scope
    TM._tri_layout_reason = reason
    return {"installed": True, "already": False, "scope": scope, "reason": reason}
