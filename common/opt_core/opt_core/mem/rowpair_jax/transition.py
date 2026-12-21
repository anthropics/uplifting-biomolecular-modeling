"""Helpers for computing on a row-sharded pair tensor."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence, Tuple

from . import LEVER, _lazy
from . import shard as _shard

ROW_LOCAL_SITES = (
    "pair_transition",
    "trimul_projections_and_gates",
    "triatt_qkv_and_gating",
    "prologue_pair_embeddings",
    "outer_product_mean_output_rows",
    "structure_or_diffusion_pair_row_reads",
    "pae_logits_rows",
)


def opm_operands(left_full: Any, norm_mask_full: Any, axis: str, n_loc: int, res_dim: int = 1) -> Tuple[Any, Any]:
    return (
        _shard.local_block(left_full, axis, n_loc, dim=res_dim),
        _shard.local_block(norm_mask_full, axis, n_loc, dim=res_dim),
    )


def pair_logits_full(logits_local: Any, axis: str, row_dim: int = 0):
    return _shard.gather(logits_local, axis, dim=row_dim)


def symmetrize(left_local: Any, axis: str, row_dim: int = 0, col_dim: int = 1):
    return left_local + _shard.transpose_block(left_local, axis, row_dim, col_dim)


def rows_full(x_local: Any, axis: str, row_dim: int = 0):
    """Gather a row-sharded pair tensor to [N, N, ...] on every device."""
    return _shard.gather(x_local, axis, dim=row_dim)


def masked_mean(values_local: Any, mask_local: Any, axis: str, eps: float, axes: Optional[Sequence[int]] = None):
    """Compute a masked mean over the whole row-sharded pair tensor.

    The formula is upstream's. Pass the same eps as upstream.
    """
    jnp = _lazy.jnp()
    ax = tuple(axes) if axes is not None else None
    num = _shard.psum(jnp.sum(values_local * mask_local, axis=ax), axis)
    den = _shard.psum(jnp.sum(mask_local, axis=ax), axis)
    return num / (den + eps)


def constrain_carry(tree: Any, rmesh: Any, pair_keys: Iterable[str] = ("pair",), row_dim: int = 0):
    """Keep the pair tensors in the recycling loop's carry sharded by row.

    Call on the loop's input and output, inside jit but outside shard_map.
    """
    keys = set(pair_keys)
    if isinstance(tree, dict):
        return {k: (_shard.constrain(v, rmesh, row_dim) if k in keys else v) for k, v in tree.items()}
    return _shard.constrain(tree, rmesh, row_dim)
