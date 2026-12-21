"""Faster dx-only LayerNorm backward for frozen-weight trunk LayerNorms.

Patches `ef2_autograd_kernels._ln_bwd_dx_only`. The row-major kernel does the same fp32 arithmetic
in the same order as the kernel it replaces (`_ln_bwd_kernel` in ESMFold2's transformers fork), so
its dx is bit-identical. The optional channel-major kernel reorders two row sums, so its dx is not
bit-identical. Enable before capturing the trunk backward in a CUDA graph.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["enable", "disable", "describe", "stats", "installed", "ln_bwd_dx", "KERNELS_OK"]

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _ln_bwd_rows_kernel(
        gy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr, gr_ptr, gx_ptr, M,
        D: tl.constexpr,
        TILE_M: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Backward for row-major x and grad_x [M, D], TILE_M rows per program."""
        rows = tl.program_id(0).to(tl.int64) * TILE_M + tl.arange(0, TILE_M).to(tl.int64)
        rmask = rows < M
        cols = tl.arange(0, D).to(tl.int64)
        off = rows[:, None] * D + cols[None, :]
        gy = tl.load(gy_ptr + off, mask=rmask[:, None], other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=rmask[:, None], other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + rows, mask=rmask, other=0.0)
        rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
        w = tl.load(w_ptr + cols).to(tl.float32)
        x_hat = (x - mean[:, None]) * rstd[:, None]
        wdy = gy * w[None, :]
        c1 = tl.sum(wdy, axis=1) / D
        c2 = tl.sum(wdy * x_hat, axis=1) / D
        gx = (wdy - (c1[:, None] + x_hat * c2[:, None])) * rstd[:, None]
        if HAS_RESIDUAL:
            gx = gx + tl.load(gr_ptr + off, mask=rmask[:, None], other=0.0).to(tl.float32)
        tl.store(gx_ptr + off, gx.to(gx_ptr.type.element_ty), mask=rmask[:, None])

    @triton.jit
    def _ln_bwd_cmajor_kernel(
        gy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr, gr_ptr, gx_ptr, M,
        D: tl.constexpr,
        RUN: tl.constexpr,
        BD: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        NUM_STAGES: tl.constexpr,
    ):
        """Backward for channel-major x and grad_x [D, M], with grad_y [M, D].

        Makes two passes over D in chunks of BD channels.
        """
        rows = tl.program_id(0).to(tl.int64) * RUN + tl.arange(0, RUN).to(tl.int64)
        rmask = rows < M
        M64 = M.to(tl.int64)
        dd = tl.arange(0, BD).to(tl.int64)
        mean = tl.load(mean_ptr + rows, mask=rmask, other=0.0)
        rstd = tl.load(rstd_ptr + rows, mask=rmask, other=0.0)
        s1 = tl.zeros((RUN,), dtype=tl.float32)
        s2 = tl.zeros((RUN,), dtype=tl.float32)
        for d0 in tl.range(0, D, BD, num_stages=NUM_STAGES):
            w = tl.load(w_ptr + d0 + dd).to(tl.float32)
            gy = tl.load(gy_ptr + rows[:, None] * D + (d0 + dd)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            x = tl.load(x_ptr + (d0 + dd)[None, :] * M64 + rows[:, None], mask=rmask[:, None], other=0.0).to(tl.float32)
            wdy = gy * w[None, :]
            s1 += tl.sum(wdy, axis=1)
            s2 += tl.sum(wdy * ((x - mean[:, None]) * rstd[:, None]), axis=1)
        c1 = s1 / D
        c2 = s2 / D
        for d0 in tl.range(0, D, BD, num_stages=NUM_STAGES):
            w = tl.load(w_ptr + d0 + dd).to(tl.float32)
            gy = tl.load(gy_ptr + rows[:, None] * D + (d0 + dd)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            x = tl.load(x_ptr + (d0 + dd)[None, :] * M64 + rows[:, None], mask=rmask[:, None], other=0.0).to(tl.float32)
            x_hat = (x - mean[:, None]) * rstd[:, None]
            gx = (gy * w[None, :] - (c1[:, None] + x_hat * c2[:, None])) * rstd[:, None]
            if HAS_RESIDUAL:
                gx = gx + tl.load(gr_ptr + rows[:, None] * D + (d0 + dd)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            tl.store(
                gx_ptr + (d0 + dd)[None, :] * M64 + rows[:, None], gx.to(gx_ptr.type.element_ty), mask=rmask[:, None]
            )

    KERNELS_OK = True
    _IMPORT_ERR = None
except Exception as _e:  # pragma: no cover
    KERNELS_OK = False
    _IMPORT_ERR = _e

ROWS_TILE_M = 8
ROWS_NUM_WARPS = 4
CM_RUN = 256
CM_BD = 32
CM_NUM_WARPS = 8
CM_STAGES = 3
# Pipeline depth for 4-byte operands on GPUs with under 200 KiB opt-in shared memory. Three fp32
# stages need 192 KiB, more than sm_80 provides.
CM_STAGES_LOWSMEM = 2


def _cm_stages(t: torch.Tensor) -> int:
    if t.element_size() <= 2:
        return CM_STAGES
    p = torch.cuda.get_device_properties(t.device)
    optin = getattr(p, "shared_memory_per_block_optin", None) or (232448 if (p.major, p.minor) >= (9, 0) else 166912)
    return CM_STAGES if optin >= 200 * 1024 else CM_STAGES_LOWSMEM


LAYOUT_ROWMAJOR = 0  # Row-major, as in the fork's _LAYOUT_BND_BND.
LAYOUT_CMAJOR = 1  # Channel-major, as in the fork's _LAYOUT_DBN_BND.

_STATS = {"served": 0, "served_cmajor": 0, "routed_cmajor": 0, "fallback": {}}
_SERVE_CMAJOR = False


def _fallback_reason(grad_y: Tensor, x_view: Tensor, D: int, layout_int: int) -> str | None:
    if not KERNELS_OK:
        return "kernels_unavailable"
    if not (grad_y.is_cuda and x_view.is_cuda):
        return "not_cuda"
    if D < 32 or D > 1024 or (D & (D - 1)) != 0:
        return f"d_{D}"
    if layout_int not in (LAYOUT_ROWMAJOR, LAYOUT_CMAJOR):
        return f"layout_{layout_int}"
    return None


_orig_helper = None


def ln_bwd_dx(
    grad_y: Tensor,
    x_view: Tensor,
    w: Tensor,
    mean: Tensor,
    rstd: Tensor,
    layout_int: int,
    grad_residual: Tensor | None,
    M: int,
    D: int,
) -> Tensor:
    """Compute LayerNorm dx as a drop-in replacement for `ef2_autograd_kernels._ln_bwd_dx_only`."""
    reason = _fallback_reason(grad_y, x_view, D, layout_int)
    if reason is not None or (layout_int == LAYOUT_CMAJOR and not _SERVE_CMAJOR):
        if reason is not None:
            _STATS["fallback"][reason] = _STATS["fallback"].get(reason, 0) + 1
        else:
            _STATS["routed_cmajor"] += 1
        if _orig_helper is None:
            raise RuntimeError(
                f"ef2_fused_ln.ln_bwd_dx: this call is not supported here ({reason or 'channel-major layout'}) "
                "and enable() was not called"
            )
        return _orig_helper(grad_y, x_view, w, mean, rstd, layout_int, grad_residual, M, D)
    grad_y = grad_y.contiguous()
    has_res = grad_residual is not None
    # Placeholder pointer, never read when HAS_RESIDUAL is false.
    gr = grad_residual.contiguous() if has_res else grad_y
    if layout_int == LAYOUT_ROWMAJOR:
        gx = torch.empty((M, D), device=x_view.device, dtype=x_view.dtype)
        _ln_bwd_rows_kernel[(triton.cdiv(M, ROWS_TILE_M),)](
            grad_y, x_view, w, mean, rstd, gr, gx, M,
            D=D,
            TILE_M=ROWS_TILE_M,
            HAS_RESIDUAL=has_res,
            num_warps=ROWS_NUM_WARPS,
        )
        _STATS["served"] += 1
    else:
        gx = torch.empty((D, M), device=x_view.device, dtype=x_view.dtype)
        _ln_bwd_cmajor_kernel[(triton.cdiv(M, CM_RUN),)](
            grad_y, x_view, w, mean, rstd, gr, gx, M,
            D=D,
            RUN=CM_RUN,
            BD=min(CM_BD, D),
            HAS_RESIDUAL=has_res,
            NUM_STAGES=_cm_stages(x_view),
            num_warps=CM_NUM_WARPS,
        )
        _STATS["served_cmajor"] += 1
    return gx


def enable(model: torch.nn.Module | None = None, channel_major: bool = False):
    """Patch `ef2_autograd_kernels._ln_bwd_dx_only` process-wide to use these kernels."""
    if not KERNELS_OK:
        raise RuntimeError(f"ef2_fused_ln: Triton kernels unavailable: {_IMPORT_ERR!r}")
    global _orig_helper, _SERVE_CMAJOR
    _SERVE_CMAJOR = bool(channel_major)
    import ef2_autograd_kernels as agk

    if agk._ln_bwd_dx_only is not ln_bwd_dx:
        _orig_helper = agk._ln_bwd_dx_only
        agk._ln_bwd_dx_only = ln_bwd_dx
    if model is not None:
        model._fused_ln_enabled = True
    return _STATS


def disable(model: torch.nn.Module | None = None) -> None:
    global _orig_helper, _SERVE_CMAJOR
    _SERVE_CMAJOR = False
    import ef2_autograd_kernels as agk

    if agk._ln_bwd_dx_only is ln_bwd_dx and _orig_helper is not None:
        agk._ln_bwd_dx_only = _orig_helper
    _orig_helper = None
    if model is not None and hasattr(model, "_fused_ln_enabled"):
        del model._fused_ln_enabled


def installed() -> bool:
    import ef2_autograd_kernels as agk

    return agk._ln_bwd_dx_only is ln_bwd_dx


def stats() -> dict:
    return {
        "served": _STATS["served"],
        "served_cmajor": _STATS["served_cmajor"],
        "routed_cmajor": _STATS["routed_cmajor"],
        "fallback": dict(_STATS["fallback"]),
        "installed": installed(),
        "channel_major": _SERVE_CMAJOR,
    }


def describe(model: torch.nn.Module | None = None) -> str:
    s = stats()
    fb = ",".join(f"{k}={v}" for k, v in sorted(s["fallback"].items())) or "none"
    return (
        f"fused_ln: installed={s['installed']} channel_major={s['channel_major']} served={s['served']} "
        f"served_cmajor={s['served_cmajor']} routed_cmajor={s['routed_cmajor']} fallback={fb} "
        f"rows_tile={ROWS_TILE_M}x{ROWS_NUM_WARPS}w cmajor_tile={CM_RUN}x{CM_BD}x{CM_NUM_WARPS}w x{CM_STAGES}"
    )
