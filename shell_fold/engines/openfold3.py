# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run OpenFold3-preview2 with its kit's kernels."""

import os
import random
import re

import openfold3_opt
import torch
from openfold3.core.data.io.sequence.msa import parse_a3m
from openfold3.core.data.primitives.structure.query import structure_with_ref_mols_from_sequence
from openfold3.core.model.layers import sequence_local_atom_attention
from openfold3.core.model.primitives import initialization
from openfold3.projects.of3_all_atom.config.model_config import model_config
from openfold3.projects.of3_all_atom.model import OpenFold3
from openfold3_opt.cells import apb_trunk, atom_window, dit_glue, pairfused
from opt_core.of3_sampler import rollout_memo

from .. import engines, notes
from ..third_party.openfold3.model import PROTEIN, Stages, View, input_features, msa_features, token_means
from . import Chain

# The parts of the kit's fast mode that keep nothing from one input to the next.
KIT = dict(
    OPENFOLD3_OPT_PAIR="trimul_v4:triatt_block:pair_transition",
    OPENFOLD3_OPT_PAIR_CORE="k2b",
    OPENFOLD3_OPT_APB_TRUNK="1",
    OPENFOLD3_OPT_DIT_GLUE="1",
    OPENFOLD3_OPT_ATOM_WINDOW="1",
)


def alignment(sequence, text, protein):
    """Return a protein's MSA features."""
    try:
        parsed = parse_a3m(re.sub(r">s[sa]_(pred|conf|dssp)\b[^>]*", "", text))  # Skip HH-suite's annotations.
    except (IndexError, ValueError):
        raise ValueError(f"Protein {protein}'s alignment must be in A3M format, with rows of equal width.") from None
    L, first = len(sequence), "".join(parsed.msa[0])
    if len(first) < L or len(first) > L > 2 * sum(a == b for a, b in zip(first, sequence)):
        raise ValueError(f"Protein {protein} has {L} residues, but its alignment's first sequence has {len(first)}.")
    if first != sequence:
        notes.show(f"Protein {protein}'s alignment begins with a different sequence. OpenFold3 uses it anyway.")
    return msa_features(parsed, L)


class Engine(Stages):
    most_tokens = 3072

    def __init__(self, folder):
        pin = engines.pinned(openfold3_opt)
        weights = torch.load(engines.checked(folder, {pin["file"]: pin}) / pin["file"], "cpu", weights_only=True)
        os.environ["OPT_CORE_PF_ALLOW_CANDIDATE"] = "1"  # Let the kernels read a float32 pair representation.
        for part in pairfused, apb_trunk, dit_glue, atom_window:
            part.install(KIT)
        rollout_memo.memo_call = lambda name, key, compute: compute()  # The kit's cache holds only one input.
        initialization.trunc_normal_init_ = lambda *_, **__: None  # This is slow, and the weights replace it.
        sequence_local_atom_attention.aggregate_atom_feat_to_tokens = token_means
        self.model = model = OpenFold3(model_config).eval().requires_grad_(False).to(engines.DEVICE)
        model.load_state_dict({"version_tensor": model.version_tensor} | weights)  # setup_openfold's copy lacks this.
        model.msa_module_embedder.subsample_all_msa = False
        model.msa_module.chunk_size_tuner = model.template_embedder.template_pair_stack.chunk_size_tuner = None
        self.move_biases(model)

    def load(self, entities):
        self.chains, self.whole = [], [alignment(*entity, n) for n, entity in enumerate(entities, 1)]
        for (sequence, _), whole in zip(entities, self.whole):
            random.seed(0), torch.manual_seed(0)  # Upstream draws its reference conformers from these.
            atoms, molecules = structure_with_ref_mols_from_sequence(sequence, PROTEIN, "A")
            whole |= input_features(sequence, atoms, molecules)
            self.chains.append(Chain(sequence, atoms.res_id - 1, atoms.atom_name, atoms.element))

    def view(self, pieces, seed):
        return View(self, pieces, seed)
