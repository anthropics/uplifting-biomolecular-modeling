"""Cache bf16 copies of fp32 Linear weights so autocast does not recast them each call.

The GEMM operands match autocast's own casts bit for bit.

Keep the fp32 parameters in place, because some fused kernels read `.weight` directly.
"""

from __future__ import annotations

import types

COUNTS = {"served": 0, "stock": 0}
_STATE = {"linears": 0, "bytes": 0}


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def _autocast_bf16_cuda(torch) -> bool:
    """Return True inside an enabled bf16 CUDA autocast."""
    try:
        enabled = torch.is_autocast_enabled("cuda")
    except TypeError:  # Torch before 2.4 takes no device argument here.
        enabled = torch.is_autocast_enabled()
    if not enabled:
        return False
    try:
        return torch.get_autocast_dtype("cuda") == torch.bfloat16
    except (AttributeError, TypeError):
        return torch.get_autocast_gpu_dtype() == torch.bfloat16


def forward(self, input):
    """Run nn.Linear.forward, with cached bf16 weights under bf16 CUDA autocast."""
    import torch
    import torch.nn.functional as F

    w = getattr(self, "_castcache_weight", None)
    if w is not None and input.is_cuda and _autocast_bf16_cuda(torch):
        COUNTS["served"] += 1
        return F.linear(input, w, self._castcache_bias)
    COUNTS["stock"] += 1
    return F.linear(input, self.weight, self.bias)


def eligible(m, torch) -> bool:
    """Return True for a plain nn.Linear, not a subclass, with float32 CUDA parameters."""
    return (
        type(m) is torch.nn.Linear
        and m.weight is not None
        and m.weight.dtype == torch.float32
        and m.weight.is_cuda
        and (m.bias is None or (m.bias.dtype == torch.float32 and m.bias.is_cuda))
    )


def install(model) -> dict:
    """Cache bf16 weights for each eligible Linear and patch its forward."""
    import torch

    if getattr(model, "_castcache", None):
        return {
            "installed": True,
            "already": True,
            "linears": _STATE["linears"],
            "mib": round(_STATE["bytes"] / 2**20, 1),
            "reason": None,
        }
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("castcache must be installed before CUDA graph capture begins")
    n = nbytes = 0
    with torch.no_grad():
        for m in model.modules():
            if not eligible(m, torch):
                continue
            m._castcache_weight = m.weight.detach().to(torch.bfloat16)
            m._castcache_bias = None if m.bias is None else m.bias.detach().to(torch.bfloat16)
            m.forward = types.MethodType(forward, m)
            n += 1
            nbytes += m._castcache_weight.numel() * 2 + (
                0 if m._castcache_bias is None else m._castcache_bias.numel() * 2
            )
    _STATE["linears"], _STATE["bytes"] = n, nbytes
    model._castcache = True
    return {
        "installed": True,
        "already": False,
        "linears": n,
        "mib": round(nbytes / 2**20, 1),
        "reason": None if n else "no_fp32_cuda_linear(weights_not_fp32)",
    }
