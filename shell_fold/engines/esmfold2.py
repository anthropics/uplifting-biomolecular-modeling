# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run ESMFold2 through its kit."""

import hashlib
import os
import pathlib
import re
import sys

import esmfold2_opt
import numpy as np
import torch
from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
from esm.models.esmfold2 import constants
from esm.utils.msa import MSA
from esm.utils.parsing import parse_fasta
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

from .. import engines, notes
from ..third_party.esm.features import msa_features
from ..third_party.transformers.model import Stages, View, language_features, msa_profile
from . import Chain

KIT, PINS = pathlib.Path(esmfold2_opt.__file__).parents[2], engines.pinned(esmfold2_opt)
CCD_SHA256 = PINS["biohub/ESMFold2"]["files"].pop("ccd.pkl")["sha256"]
# Parts of the kit's fast mode to turn off: those that hold only one input at a time, and redundant kernels.
LEVERS_OFF = "ec fc pb mh disto tg sg eg ls rg ax af ro kd dit".split() + "t3 t10 t15 t15msa".split()


def snapshot(folder, name):
    pin = PINS[f"biohub/{name}"]
    path = pathlib.Path(folder, f"hub/models--biohub--{name}/snapshots", pin["snapshot_commit"])
    # model.safetensors must also be pinned, or absent.
    found = {"model.safetensors": {"sha256": None}} if (path / "model.safetensors").exists() else {}
    return engines.checked(path.resolve(True), found | pin["files"])


def alignment(sequence, text, protein):
    """Return a protein's MSA features."""
    fits = lambda row: len(re.sub("[a-z.]+", "", row)) == len(sequence)
    rows = [row if fits(row) else re.sub("[^A-Za-z.-]", "", row) for _, row in parse_fasta(text)]
    same = [a == b for a, b in zip(re.sub("[a-z.]", "", rows[0]), sequence)]
    if not fits(rows[0]) or np.mean(same) < 0.5:
        raise ValueError("The first sequence in each A3M file must match the protein's sequence.")
    if not all(map(fits, rows)):
        raise ValueError(
            f"Protein {protein}'s alignment has rows with different numbers of columns. Gaps must be '-', not '.'."
        )
    if not all(same):
        notes.say(
            f"Protein {protein}'s alignment begins with a different sequence. ESMFold2 uses it anyway, so check that "
            "it is the right A3M file."
        )
    feats = msa_features(rows)
    return feats | dict(profile=msa_profile(feats["msa"]))


class Engine(Stages):
    most_tokens = 2560

    def __init__(self, folder):
        weights, self.language_weights = snapshot(folder, "ESMFold2"), snapshot(folder, "ESMC-6B")
        if hashlib.sha256((weights / "ccd.pkl").read_bytes()).hexdigest() != CCD_SHA256:
            raise ValueError(f"{weights / 'ccd.pkl'} does not match the expected SHA-256. Download it again.")
        self.builder = ESMFold2InputBuilder(ccd_cache=weights)
        self.model = ESMFold2Model.from_pretrained(weights, load_esmc=False).to(engines.DEVICE)
        self.diffusion = self.model.requires_grad_(False).structure_head.diffusion_module
        # Choose a triangle kernel that keeps no buffers for each crop size, and skip its comparison with stock.
        os.environ.update(EF2_TRIMUL_TIER="tx_sm90a", EF2_W4_IDENTITY_PROBE="0")
        sys.path.append(str(KIT / "opt/forward/fast_inference/driver"))
        import ef2_server

        ef2_server.configure(self.model, "opt14_msa", off=LEVERS_OFF)  # The kit's name for its fast mode.

    @torch.no_grad()
    def load(self, entities):
        self.chains, self.whole = [], [alignment(*entity, n) for n, entity in enumerate(entities, 1)]
        self.model.load_esmc(self.language_weights)
        # Keep the language model only for this call, since it is large.
        shim, lm, self.model._esmc = self.model.language_model, self.model._esmc, None
        for (sequence, _), whole in zip(entities, self.whole):
            protein = ProteinInput("A", sequence, msa=MSA.from_sequences([sequence]))
            feats, _ = self.builder(StructurePredictionInput([protein]), device=engines.DEVICE)
            feats["language"] = language_features(shim, lm, feats)
            names = np.concatenate([constants.PROTEIN_HEAVY_ATOMS[constants.PROTEIN_1TO3[a]] for a in sequence])
            for k in {*View.OF_TOKENS, *View.OF_ATOMS, "atom_to_token"} - whole.keys():
                whole[k] = feats[k][0, : len(names)].cpu().numpy()  # Drops the padding atoms.
            self.chains.append(Chain(sequence, whole["atom_to_token"], names, names.astype("U1")))

    def view(self, pieces, seed):
        return View(self, pieces, seed)
