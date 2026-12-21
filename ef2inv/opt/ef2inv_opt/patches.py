"""Runtime patches to ESMFold2 and ESM-C code.

One patch avoids a dtype mismatch in `torch.addmm`. The other, applied from upstream_issues/, makes
ESM-C use its differentiable PyTorch RoPE instead of flash-attn's kernel.
"""

import hashlib
from typing import Optional

FIX_SOURCE = "replaces Transition._addmm_residual with a copy of it that casts its addmm inputs to the activation dtype"
FUNCTION_TEXT = '''def _addmm_residual_fixed(self, x, hidden):
    ffn = self.ffn; x_shape = x.shape
    x2 = x.contiguous().view(-1, x_shape[-1]); h2 = hidden.view(-1, hidden.shape[-1]); w = ffn.w3.weight; dt = h2.dtype
    out = torch.addmm(x2 if x2.dtype == dt else x2.to(dt), h2, w.t() if w.dtype == dt else w.t().to(dt))
    return (out if out.dtype == x.dtype else out.to(x.dtype)).view(x_shape)
'''
NAME = "upstream_bug_0002_transition_addmm_dtype"


def text_sha256() -> str:
    return hashlib.sha256(FUNCTION_TEXT.encode()).hexdigest()


def apply() -> dict:
    """Patch `Transition._addmm_residual` to cast its operands to one dtype."""
    rec = {
        "name": NAME,
        "applied": True,
        "source": FIX_SOURCE,
        "function_sha256": text_sha256(),
        "target": "transformers.models.esmfold2.modeling_esmfold2_common.Transition._addmm_residual",
    }
    import torch
    from transformers.models.esmfold2 import modeling_esmfold2_common as C

    ns = {"torch": torch}
    exec(FUNCTION_TEXT, ns)
    rec["replaced_sha256"] = hashlib.sha256(C.Transition._addmm_residual.__code__.co_code).hexdigest()
    C.Transition._addmm_residual = ns["_addmm_residual_fixed"]
    return rec


ESMC_ROPE_NAME = "esmc_rope_pin"
ESMC_ROPE_FIX_IMPL = "torch"
ESMC_ROPE_MODULE = "transformers.models.esmc.modeling_esmc"
ESMC_ROPE_FLAG = "_flash_attn_rotary_available"
ESMC_ROPE_SOURCE = f"{ESMC_ROPE_MODULE}.{ESMC_ROPE_FLAG} (l.56-62; read by RotaryEmbedding.forward l.424-429)"


def pin_esmc_rope(module=None) -> dict:
    """Use ESM-C's differentiable PyTorch RoPE instead of the flash-attn kernel."""
    impl = ESMC_ROPE_FIX_IMPL
    if module is None:
        import importlib

        module = importlib.import_module(ESMC_ROPE_MODULE)
    as_imported = bool(getattr(module, ESMC_ROPE_FLAG, False))
    rec = {
        "name": ESMC_ROPE_NAME,
        "impl": impl,
        "applied": False,
        "as_imported": as_imported,
        "source": ESMC_ROPE_SOURCE,
        "target": f"{ESMC_ROPE_MODULE}.{ESMC_ROPE_FLAG}",
    }
    if as_imported:
        setattr(module, ESMC_ROPE_FLAG, False)
        rec["applied"] = True
    rec["effective"] = "torch"
    return rec
