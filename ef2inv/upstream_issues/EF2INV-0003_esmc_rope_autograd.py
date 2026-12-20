"""Use ESM-C's differentiable torch rotary embedding instead of the flash-attn kernel.

Call apply() before any model is built.

WHAT UPSTREAM DOES: When flash-attn is installed and CUDA is available, ESM-C rotates q and k with
flash-attn's Triton rotary kernel, which bypasses autograd. Gradients through ESM-C then silently
lose their path through the attention scores.

EVIDENCE: For q and k with `requires_grad=True`, upstream's rotated outputs have no `grad_fn`, and
after the fix they do.

WHAT THE FIX CHANGES: It sets `modeling_esmc._flash_attn_rotary_available = False`, so ESM-C layers
use the torch rotary path. No file is edited.

EXPECTED EFFECT ON OUTPUTS: Gradients through ESM-C regain the attention-score path, so design
trajectories change. Forward values differ by at most bf16 rounding.
"""

ID = "EF2INV-0003"
SUMMARY = (
    "Uses the differentiable PyTorch version of ESMC's rotary embedding, so that the pseudo-perplexity gradient also "
    "flows through the attention scores."
)
MODULE = "transformers.models.esmc.modeling_esmc"
FLAG_ATTR = "_flash_attn_rotary_available"
TARGETS = [f"{MODULE}.{FLAG_ATTR}"]


def apply(log=None, module=None) -> dict:
    """Make ESM-C rotary embedding use its differentiable torch path."""
    from ef2inv_opt import patches as PT

    rec = dict(PT.pin_esmc_rope(module=module))
    rec["summary"] = SUMMARY
    rec["targets"] = list(TARGETS)
    return rec
