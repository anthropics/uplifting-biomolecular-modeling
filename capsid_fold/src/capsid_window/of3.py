# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Window sampler for OpenFold3-p2 and OpenBind-0."""

import numpy as np
import torch

from capsid_template import fill
from third_party.openfold3.window_steps import denoiser

from . import sampler
from .windows import match_window

CHECK_SEED = 987654321
WORST_FIT = 8.0  # Maximum RMSD (A) of `match_window` in the five-chain check.


def find_window(job, denoise, schedule, constants):
    """Predict five chains twice and return the window both predictions match."""
    sampler.say("RUN five-chain check")
    chunk = largest_chunk(job, denoise, schedule)
    patches = sampler.rollout(
        (2, 5, sum(job["atoms"]), 3), CHECK_SEED, denoise, schedule, [[0, 1, 2, 3, 4]], chunk, constants
    )
    # Leave out tails of any length, since they can point a different way in each chain.
    kept = np.intersect1d(job["held"], range(*np.cumsum([0, *job["atoms"]])[job["ordered"]]))
    sites, ca = np.array(job["sites"]), np.isin(kept, sampler.alpha_carbons(job))
    matches = [match_window(sites, patch[:, kept], ca, job["search_sites"]) for patch in patches.double().cpu().numpy()]
    (window, rmsd, unambiguous), (other, _, _) = matches
    sampler.say(
        f"The two predictions match sites {window} and {other} (must be equal). The first has an RMSD of {rmsd:.1f} A "
        f"(maximum {WORST_FIT:g}) and is {'unambiguous' if unambiguous else 'ambiguous'}."
    )
    if window != other or rmsd > WORST_FIT or not unambiguous:
        raise RuntimeError("the five-chain check failed")
    return window


def largest_chunk(job, denoise, schedule):
    for chunk in (20, 10, 5, 2):
        try:
            denoise(torch.zeros(chunk, 5 * sum(job["atoms"]), 3, device=schedule.device), schedule[0])
            return chunk
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
    return 1


def sample(self, batch, noise_schedule, no_rollout_samples, **conditioning):
    """Fold the capsid for every seed, replacing SampleDiffusion.forward."""
    denoise = denoiser(self, batch, conditioning)
    job = sampler.read_job()
    with sampler.errors_saved(job):
        sampler.check_atoms(job, batch["atom_to_token_index"])
        if job["template"] and not fill.FIRST_SLOT:
            raise RuntimeError("the model did not use the template")
        constants = {name: float(getattr(self, name)) for name in ("gamma_0", "gamma_min", "noise_scale", "step_scale")}
        window, patches = find_window(job, denoise, noise_schedule, constants), []
        for seed in job["seeds"]:
            chunk = largest_chunk(job, denoise, noise_schedule)
            patches.append(
                sampler.fold_capsid(job, seed, denoise, noise_schedule, window, chunk, constants, held=job["held"])
            )
    return patches[0][None, :no_rollout_samples]
