# Parts are from xfold's fastnn/layer_norm.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): the kernel handles several rows per
# program, with 64-bit offsets.
"""Row-blocked LayerNorm using xfold's fastnn Triton LayerNorm kernel, ROWS rows per program instead of one.

Each row runs a line-for-line copy of the body of upstream's `_layer_norm_fwd_fused`, so outputs
match it bit for bit. The source is the kit's xfold/fastnn/layer_norm.py.

`BLOCK_SIZE` and `num_warps` follow upstream's choice.
"""

from __future__ import annotations

COUNTS = {"calls": 0, "served": 0, "wide": 0, "generic": 0}
ROWS = 8  # Rows per program.
MAX_ROW_BYTES = 512  # Wider rows use upstream's one-row launch.
_STATE = {"kernel": None}


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def _kernel():
    """Build the row-blocked kernel on first use."""
    if _STATE["kernel"] is not None:
        return _STATE["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def _layer_norm_fwd_rows(X, Y, W, B, M, N, eps, ROWS: tl.constexpr, BLOCK_SIZE: tl.constexpr, USE_WEIGHTS: tl.constexpr = True, USE_BIAS: tl.constexpr = True):
        pid = tl.program_id(0).to(tl.int64)
        for r in range(ROWS):
            row = pid * ROWS + r  # int64, since row * N can exceed 2**31 - 1.
            if row < M:
                Xr = X + row * N
                Yr = Y + row * N
                # This is upstream's kernel body (xfold/fastnn/layer_norm.py _layer_norm_fwd_fused),
                # with X and Y renamed Xr and Yr.
                # Compute mean
                mean = 0
                _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    a = tl.load(Xr + cols, mask=cols < N, other=0.).to(tl.float32)
                    _mean += a
                mean = tl.sum(_mean, axis=0) / N
                # Compute variance
                _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    x = tl.load(Xr + cols, mask=cols < N, other=0.).to(tl.float32)
                    x = tl.where(cols < N, x - mean, 0.)
                    _var += x * x
                var = tl.sum(_var, axis=0) / N
                rstd = 1 / tl.sqrt(var + eps)
                # Normalize and apply linear transformation
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    mask = cols < N
                    if USE_WEIGHTS is True:
                        w = tl.load(W + cols, mask=mask)
                        if USE_BIAS is True:
                            b = tl.load(B + cols, mask=mask)
                    x = tl.load(Xr + cols, mask=mask, other=0.).to(tl.float32)
                    x_hat = (x - mean) * rstd
                    if USE_WEIGHTS is True:
                        y = x_hat * w
                        if USE_BIAS is True:
                            y += b
                    else:
                        y = x_hat
                    # Write output
                    tl.store(Yr + cols, y, mask=mask)

    _STATE["kernel"] = _layer_norm_fwd_rows
    return _layer_norm_fwd_rows


def layer_norm_rows(x, normalized_shape, weight, bias, eps):
    """Apply LayerNorm using `LayerNormTritonFunc.forward`'s code, with the row-blocked launch.

    Returns None for empty input, for rows wider than `MAX_ROW_BYTES`, or if the kernel can't run.
    """
    import triton

    x = x.contiguous()
    N = x.shape[-1]
    M = x.numel() // N
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    if N > BLOCK_SIZE:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    if BLOCK_SIZE * x.element_size() > MAX_ROW_BYTES or M == 0 or "dead" in _STATE:
        return None
    y = torch_empty_like(x)
    num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
    rows = min(ROWS, M)
    try:
        _kernel()[(triton.cdiv(M, rows),)](x, y, weight, bias, M, N, eps, ROWS=rows, BLOCK_SIZE=BLOCK_SIZE, USE_WEIGHTS=weight is not None, USE_BIAS=bias is not None,
                                            num_warps=num_warps, num_ctas=1)
    except Exception as e:  # noqa: BLE001
        _STATE["dead"] = repr(e)[:300]
        return None
    return y


def torch_empty_like(x):
    import torch

    return torch.empty_like(x)


_BOUND = {"lnm": None, "torch": None}  # Modules cached to keep imports out of `forward`, which torch.compile traces.


def _modules():
    if _BOUND["lnm"] is None:
        import importlib
        import torch

        _BOUND["lnm"] = importlib.import_module("xfold.fastnn.layer_norm")
        _BOUND["torch"] = torch
    return _BOUND["lnm"], _BOUND["torch"]


def forward(self, input):
    """This is `xfold.fastnn.layer_norm.LayerNorm.forward` restated for the row-blocked kernel."""
    lnm, torch = _modules()
    F = torch.nn.functional
    fastnn_config = lnm.fastnn_config
    counting = not torch.compiler.is_compiling()
    if counting:
        COUNTS["calls"] += 1
    if fastnn_config.layer_norm_implementation == "torch":
        if counting:
            COUNTS["generic"] += 1
        return F.layer_norm(
            input, self.normalized_shape, self.weight, self.bias, self.eps
        )
    elif fastnn_config.layer_norm_implementation == "triton":
        y = layer_norm_rows(input, self.normalized_shape, self.weight, self.bias, self.eps) if input.is_cuda else None
        if y is not None:
            if counting:
                COUNTS["served"] += 1
            return y
        if counting:
            COUNTS["wide" if input.is_cuda else "generic"] += 1
        LayerNormTritonFunc = lnm.LayerNormTritonFunc
        fast_out = LayerNormTritonFunc.apply(
            input, self.normalized_shape, self.weight, self.bias, self.eps
        )
        return fast_out
    else:
        raise ValueError(
            f"fastnn_config must be 'torch' or 'triton', got {fastnn_config}"
        )


def _is_stock_forward(f, lnm) -> bool:
    return getattr(f, "__module__", None) == lnm.__name__ and getattr(f, "__qualname__", "") == "LayerNorm.forward"


def install(model) -> dict:
    """Patch fastnn's `LayerNorm.forward` unless another optimization replaced it."""
    lnm, _ = _modules()
    LN = lnm.LayerNorm
    n = sum(1 for m in model.modules() if isinstance(m, LN))
    if getattr(LN, "_ln_rows", None):
        return {"installed": True, "already": True, "modules": n, "reason": getattr(LN, "_ln_rows_reason", None)}
    for name in ("normalized_shape", "weight", "bias", "eps"):
        probe = next((m for m in model.modules() if isinstance(m, LN)), None)
        if probe is not None and not hasattr(probe, name):
            raise RuntimeError(f"ln_rows: fastnn LayerNorm has no {name!r}. xfold's code may have been modified.")
    reason = None
    if _is_stock_forward(LN.forward, lnm):
        LN._stock_forward = LN.forward
        LN.forward = forward
        installed = True
    else:
        installed = False
        reason = "class_forward_rebound_by_another_lever"
    LN._ln_rows = installed or "aside"
    LN._ln_rows_reason = reason
    return {"installed": installed, "already": False, "modules": n, "reason": reason}
