# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep MSA column masking from breaking modified residues."""

from __future__ import annotations

import functools
import sys

FEATURES = "mol_type", "asym_id", "atom_to_token", "atom_attention_mask", "msa"
PROTEIN, GAP = 0, 1
_GIVEN = {}
_say_once = functools.cache(lambda words: print("[esmfold2-opt]", words, file=sys.stderr))


def _spared(mol_type, asym_id, atom_to_token, atom_attention_mask, msa):
    modified = (mol_type == PROTEIN) & (
        atom_to_token[atom_attention_mask.bool()].bincount(minlength=len(mol_type)) == 1
    )
    if not modified.any():
        return modified
    _say_once("NOTE the MSA column masking skips modified amino acids, which the original model can break")
    # Columns without homologs. The query sequence can appear in two rows.
    alone = sum((rows != GAP).sum(0) for rows in msa.split(256)) <= 2
    return modified | alone.to(modified) & (asym_id[:, None] == asym_id[modified]).any(1)


@functools.cache
def _patch_masking() -> None:
    from transformers.models.esmfold2 import modeling_esmfold2

    def masking(msa_attention_mask, rate, theirs=modeling_esmfold2.maybe_apply_msa_column_masking):
        drawn = theirs(msa_attention_mask, rate)
        if _GIVEN.keys() >= {*FEATURES} and drawn is not msa_attention_mask:
            for shown, whole, *features in zip(drawn, msa_attention_mask, *map(_GIVEN.get, FEATURES)):
                shown |= whole.bool() & _spared(*features)
        return drawn

    modeling_esmfold2.maybe_apply_msa_column_masking = masking


def install(model) -> None:
    _patch_masking()
    model.register_forward_pre_hook(lambda _model, _args, given: _GIVEN.update(given), with_kwargs=True)
    model.register_forward_hook(lambda *_: _GIVEN.clear(), always_call=True)
