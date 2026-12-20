# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run OpenFold3-p2 on a window of five identical chains, with its kit's pair kernels."""

import random
import tempfile
import warnings
from pathlib import Path

import torch
from openfold3.core.data.framework.single_datasets.inference import InferenceDataset
from openfold3.core.model.primitives import initialization
from openfold3.projects.of3_all_atom.config.dataset_configs import InferenceJobConfig
from openfold3_opt.cells import pairfused

from third_party.openfold3.denoiser import Denoiser, load_model
from third_party.openfold3.trunk import query_features, trunk

from .sampler import BATCH

KERNELS = dict(
    OPENFOLD3_OPT_PAIR="trimul_v4:triatt_block:pair_transition",
    OPENFOLD3_OPT_PAIR_CORE="k2b",
    OPENFOLD3_OPT_PAIR_LN="stock",  # Needed for a float32 pair representation.
)
MSA_FEATURES = ("msa", "has_deletion", "deletion_value", "msa_mask")


def featurise(sequence, alignment, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    with tempfile.TemporaryDirectory() as folder:
        msa = Path(folder, "colabfold_main.a3m")  # OpenFold3 recognizes an MSA by its file name.
        msa.write_text(alignment)
        chains = [dict(molecule_type="protein", chain_ids=list("ABCDE"), sequence=sequence, main_msa_file_paths=[msa])]
        job = InferenceJobConfig(
            query_set=dict(queries=dict(window=dict(chains=chains))),
            msa=dict(subsample_main=False),
            template_preprocessor_settings=dict(mode="predict"),
        )
        return query_features(InferenceDataset(job), job.query_set.queries["window"], 5 * len(sequence))


class Network:
    def __init__(self, checkpoint):
        pairfused.install(KERNELS)
        initialization.trunc_normal_init_ = lambda *_, **__: None  # This is slow, and the checkpoint replaces it.
        with tempfile.TemporaryDirectory() as scratch:
            self.model = load_model(checkpoint, Path(scratch)).cuda()
        warnings.simplefilter("ignore", ResourceWarning)  # Restore Python's default.

    @torch.no_grad()
    def denoiser(self, feats, table, passes, rng):
        """Run the trunk and return a denoiser for windows [W, 5, 3, atoms]."""
        batch = {name: x[None].cuda() for name, x in feats.items() if name not in MSA_FEATURES}
        with torch.autocast("cuda", torch.bfloat16):
            s_input, s, z = trunk(self.model, batch, {name: feats[name] for name in MSA_FEATURES}, table, passes, rng)
        batch = {name: x[None] for name, x in batch.items()}
        step = Denoiser(self.model.diffusion_module, batch, s_input[None], s[None], z[None])

        def denoise(windows, sigma):
            x = torch.as_tensor(windows, dtype=torch.float32, device="cuda").mT.flatten(1, 2)
            found = torch.cat([step(some, x.new_tensor(sigma)) for some in x.split(BATCH)])
            if not found.isfinite().all():
                raise SystemExit("The model returned NaN or infinite values. Try another --seed.")
            return found.unflatten(1, (5, -1)).mT.contiguous().cpu().numpy()

        return denoise
