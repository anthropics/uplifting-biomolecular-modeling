"""Combines the optimizations for `gpnstar_opt.apply`."""

from .colattn import patch_col_attention_layout
from .fused_col import patch_fused_col_attention
from .graphs import patch_graphs
from .patches import apply_exact, patch_unified_kv


def _patch_in_place(model, dedup: bool = True):
    """Apply the optimizations in place. Call only on a shadow copy of the model.

    Freezes the weights and renames some. Cached values are not refreshed if weights change.
    """
    apply_exact(model, 3)
    patch_unified_kv(model, dedup=dedup)
    patch_col_attention_layout(model)
    patch_fused_col_attention(model)
    patch_graphs(model)
    return model
