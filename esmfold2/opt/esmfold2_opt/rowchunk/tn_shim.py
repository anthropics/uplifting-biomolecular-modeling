# Parts are from PyTorch's torch/nn/init.py.
# Modified by Anthropic PBC and Kilian Fatras of Biohub (first published 2026-09-17, last changed 2026-12-10):
# keeps one branch of _no_grad_trunc_normal_, and resamples in place.
"""Replace torch's truncated-normal init with torch 2.13.0's rejection-sampling form.

Sharded pair init requires rejection sampling, because `opt_core.mem.rowpair.rng.trunc_normal_rows`
is a row-wise replica of only that form.
"""

import math

_STATE = {"applied": False}


def needed() -> bool:
    """Return True if torch's trunc_normal_ uses the inverse-CDF form."""
    try:
        import torch.nn.init as _I
    except Exception:  # noqa: BLE001
        return False
    src = ""
    try:
        import inspect

        src = inspect.getsource(_I._no_grad_trunc_normal_)
    except Exception:  # noqa: BLE001
        return False
    return ("erfinv_" in src) or ("uniform_" in src and "normal_" not in src)


def apply(force: bool = False) -> dict:
    """Patch torch's truncated-normal init process-wide if needed, and return the outcome."""
    if _STATE["applied"]:
        return {"applied": True, "already": True, "torch": _STATE.get("torch")}
    if not (force or needed()):
        return {"skipped": "this torch version already uses rejection sampling"}

    import torch
    import torch.nn.init as _I

    def _no_grad_trunc_normal_(tensor, mean, std, a, b, generator=None):
        def norm_cdf(x):
            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

        p = norm_cdf((b - mean) / std) - norm_cdf((a - mean) / std)
        if not (p > 0.3):
            raise RuntimeError("tn_shim: acceptance mass <= 0.3 (log-pdf branch not implemented)")
        with torch.no_grad():
            lo = tensor.new_tensor(a).item()
            hi = tensor.new_tensor(b).item()
            tensor.normal_(mean, std, generator=generator)
            while True:
                mask = (tensor < lo) | (tensor > hi)
                if not mask.any():
                    break
                cand = torch.empty_like(tensor).normal_(mean, std, generator=generator)
                tensor.copy_(torch.where(mask, cand, tensor))
                del cand
            del mask
            return tensor

    _I._no_grad_trunc_normal_ = _no_grad_trunc_normal_
    _STATE["applied"] = True
    _STATE["torch"] = torch.__version__
    return {"applied": True, "torch": torch.__version__}
