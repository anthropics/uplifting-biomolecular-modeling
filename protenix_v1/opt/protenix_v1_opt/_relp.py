# From Protenix's embedders.py (Copyright 2024 ByteDance and/or its affiliates).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): adapts Protenix's
# generate_relp to fill one block of query rows at a time.
"""Relative-position one-hot features computed for a block of query rows.

The code is from protenix 1.1.0 (`RelativePositionEncoding.generate_relp`, embedders.py:150-201).
"""

from __future__ import annotations


def relp_width(rpe) -> int:
    """Return the channel count of the relative-position one-hot features."""
    n_pos, n_chain = 2 * (rpe.r_max + 1), 2 * (rpe.s_max + 1)
    return n_pos + n_pos + 1 + n_chain


def relp_rows_into(rpe, input_feature_dict, i: int, j: int, out) -> None:
    """Write the one-hot features for query rows [i, j) into `out`.

    `out` has shape [..., j-i, N, relp_width].
    """
    import torch
    import torch.nn.functional as F

    asym_id = input_feature_dict["asym_id"]
    residue_index = input_feature_dict["residue_index"]
    entity_id = input_feature_dict["entity_id"]
    token_index = input_feature_dict["token_index"]
    sym_id = input_feature_dict["sym_id"]
    n_pos, n_chain = 2 * (rpe.r_max + 1), 2 * (rpe.s_max + 1)
    with torch.no_grad():
        b_same_chain = (asym_id[..., i:j, None] == asym_id[..., None, :]).long()
        b_same_residue = (residue_index[..., i:j, None] == residue_index[..., None, :]).long()
        b_same_entity = (entity_id[..., i:j, None] == entity_id[..., None, :]).long()
        d_residue = torch.clip(
            input=residue_index[..., i:j, None] - residue_index[..., None, :] + rpe.r_max, min=0, max=2 * rpe.r_max
        ) * b_same_chain + (1 - b_same_chain) * (2 * rpe.r_max + 1)
        out[..., :, :, 0:n_pos] = F.one_hot(d_residue, n_pos)
        d_token = torch.clip(
            input=token_index[..., i:j, None] - token_index[..., None, :] + rpe.r_max, min=0, max=2 * rpe.r_max
        ) * b_same_chain * b_same_residue + (1 - b_same_chain * b_same_residue) * (2 * rpe.r_max + 1)
        out[..., :, :, n_pos : 2 * n_pos] = F.one_hot(d_token, n_pos)
        out[..., :, :, 2 * n_pos] = b_same_entity
        d_chain = torch.clip(
            input=sym_id[..., i:j, None] - sym_id[..., None, :] + rpe.s_max, min=0, max=2 * rpe.s_max
        ) * b_same_entity + (1 - b_same_entity) * (2 * rpe.s_max + 1)
        out[..., :, :, 2 * n_pos + 1 :] = F.one_hot(d_chain, n_chain)
