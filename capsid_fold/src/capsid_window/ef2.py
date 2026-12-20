# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Windowed diffusion sampler for folding capsids with ESMFold2."""

import functools
import inspect
import sys

import torch
import torch.nn.functional as F

from third_party.transformers.window_steps import denoiser, noise_schedule

from . import sampler

# Windows per denoiser call. Must divide the 120 windows per seed, since the model's caches allow only one shape.
CHUNK = 8


def new_denoiser(head, given, padding):
    if kit := sys.modules.get("ef2_opt"):
        kit.sampler_fold_prologue(pair_bias_epoch=True)
    torch.cuda.empty_cache()
    return denoiser(head, given, padding)


@torch.inference_mode()
def sample(head, num_sampling_steps, **given):
    """Fold the capsids for every seed in the job, in place of `DiffusionStructureHead.sample`."""
    job = sampler.read_job()
    with sampler.errors_saved(job):
        n_atoms = int(given["ref_mask"].count_nonzero())
        padding = (0, 0, 0, given["ref_mask"].numel() - n_atoms)
        sampler.check_atoms(job, given["tok_idx"][0, :n_atoms])
        schedule = noise_schedule(head, num_sampling_steps, given)
        constants = {name: float(getattr(head, name)) for name in ("gamma_0", "gamma_min", "noise_scale", "step_scale")}
        patches = [
            sampler.fold_capsid(
                job,
                seed,
                new_denoiser(head, given, padding),
                schedule,
                job["window"],
                CHUNK,
                constants,
                symmetrise=True,
            )
            for seed in job["seeds"]
        ]
    return {"sample_atom_coords": F.pad(patches[0], padding)}


def install(builder):
    """Patch `ESMFold2InputBuilder.fold` to use `sample`.

    The sampler is set at the start of each fold because the kit installs its own sampler earlier.
    """
    stock = builder.fold

    def fold(self, model, *args, **kwargs):
        # The kit requires its own sampler to be called, so replace the inner one that it uses for several samples.
        name = "_dit_inner_sample" if hasattr(model.structure_head, "_dit_inner_sample") else "sample"
        setattr(model.structure_head, name, functools.partial(sample, model.structure_head))
        if sampler.read_job()["repeatable"]:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.utils.deterministic.fill_uninitialized_memory = False
        return stock(self, model, *args, **kwargs)

    # Keep upstream's signature, since the kit reads the default arguments from it.
    fold.__signature__ = inspect.signature(stock)
    builder.fold = fold
