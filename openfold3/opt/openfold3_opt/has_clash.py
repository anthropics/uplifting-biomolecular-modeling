# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
"""Recompute has_clash in OpenFold3's sample ranking metrics.

Upstream can report has_clash as 0 for clashing samples. The patch changes upstream's ranking scores
and is used in `fast` and `big` modes.
"""

import functools
import sys

from opt_core import autoload

RANKING = "openfold3.core.metrics.sample_ranking"


def clashing(batch, x):
    """Return clash flags for x [samples, atoms, 3], following OpenFold3's compute_has_clash.

    Uses float64 so that TF32 cannot round distances.
    """
    import torch

    ids, polymer = batch["asym_id"], batch["is_protein"] | batch["is_rna"] | batch["is_dna"]
    chain = sys.modules[RANKING].broadcast_token_feat_to_atoms(batch["token_mask"], batch["num_atoms_per_token"], ids)
    counted = batch["atom_mask"].bool() & ~torch.isin(chain, ids[polymer == 0])
    x, (_, chain, sizes) = x[:, counted].double(), chain[counted].unique(return_inverse=True, return_counts=True)
    close = sizes.new_zeros(len(x), len(sizes), len(sizes))
    if len(sizes) > 1:
        for first in range(0, len(chain), rows := 2**23 // x[..., 0].numel() + 1):
            sample, i, j = (torch.cdist(x[:, first : first + rows], x[:, first:]) < 1.1).triu(1).nonzero().unbind(1)
            close.index_put_((sample, chain[first + i], chain[first + j]), sizes.new_ones(()), accumulate=True)
    return ((close + close.mT).triu(1) > (sizes.minimum(sizes[:, None]) / 2).clamp(max=100)).flatten(1).any(1)


def with_clashes(metric):
    @functools.wraps(metric)
    def scores(batch, output, *args, **keywords):
        made, weight = (
            metric(batch, output, *args, **keywords),
            args[4] if len(args) > 4 else keywords.get("has_clash_weight", 100.0),
        )
        missed = clashing(batch, output["atom_positions_predicted"]) * (1 - made["has_clash"])
        return made | {
            "has_clash": made["has_clash"] + missed,
            "sample_ranking_score": made["sample_ranking_score"] - weight * missed,
        }

    return scores


def install(tag: str) -> None:
    for module in (RANKING, "openfold3.core.metrics.aggregate_confidence_ranking"):
        autoload.patch_attr_at_import(
            module, "full_complex_sample_ranking_metric", with_clashes, tag=tag, name="has_clash"
        )
