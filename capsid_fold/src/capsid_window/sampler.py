# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Diffusion sampler that denoises a capsid in windows of five chains.

Coordinates are [samples, chains, atoms, 3].
"""

import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from third_party.openfold3.window_steps import add_noise, denoise_posed, initial_noise, random_poses, take_step

from .windows import site_group

TETHER = 0.2  # Fraction of the way to its site that a chain moves per step.
RELEASE = 18.649 * (1 + 1e-4)  # Noise level (A) at which tethering ends, just above that of OpenFold3's step 120.


def read_job():
    return json.loads(Path(os.environ["CAPSID_WINDOW_CONFIG"]).read_text())


def say(text):
    print(f"[capsid-window] {text}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def errors_saved(job):
    (path := Path(job["out"], "error.txt")).unlink(missing_ok=True)
    try:
        yield
    except Exception:
        path.write_text(traceback.format_exc())
        raise


def check_atoms(job, atom_to_token):
    if atom_to_token.flatten().tolist() != [
        token for token, count in enumerate(job["atoms"] * 5) for _ in range(count)
    ]:
        raise RuntimeError("the model's five chains do not have the atoms that fold.py expects")


def alpha_carbons(job):
    return np.cumsum(job["atoms"]) - job["atoms"] + 1


def denoise_windows(denoise, x, noisy, t, windows, chunk, generator, unshifted=None):
    """Return each chain's mean denoised estimate over the windows that contain it.

    Windows are centered on the pre-noise coordinates `x`. If `unshifted` selects atoms of a chain,
    their center in each window's estimate is moved back to its center in `noisy`.
    """
    n_samples, n_chains = x.shape[:2]
    x, noisy = x.flatten(0, 1), noisy.flatten(0, 1)
    windows = torch.cat([windows + sample * n_chains for sample in range(n_samples)])
    rotations, shifts = random_poses(generator, len(windows))
    total = torch.zeros_like(x, dtype=torch.float64)
    for chains, R, shift in zip(windows.split(chunk), rotations.split(chunk), shifts.split(chunk)):
        estimate = denoise_posed(denoise, x, noisy, t, chains, R, shift)
        if unshifted is not None:
            estimate -= (estimate.unflatten(1, (5, -1)) - noisy[chains])[:, :, unshifted].mean((1, 2))[:, None]
        total.index_add_(0, chains.flatten(), estimate.double().reshape(chains.numel(), -1, 3))
    counts = torch.bincount(windows.flatten()).double()
    return (total / counts[:, None, None]).float().unflatten(0, (n_samples, n_chains))


def symmetry_average(x, rotations, centre):
    mean = torch.einsum("scai,cij->saj", x.double() - centre, rotations) / len(rotations)
    return (torch.einsum("saj,cij->scai", mean, rotations) + centre).float()


def rollout(
    shape,
    seed,
    denoise,
    schedule,
    windows,
    chunk,
    constants,
    sites=None,
    symmetrise=False,
    held=slice(None),
    on_step=lambda x: None,
    unshift=False,
):
    """Sample coordinates, optionally tethered to `sites` until RELEASE."""
    generator = torch.Generator(device=schedule.device).manual_seed(seed)
    windows = torch.tensor(windows, device=schedule.device)
    x = initial_noise(generator, shape, schedule)
    if sites is not None:
        rotations, _, centre = site_group(sites)
        sites, rotations, centre = (
            torch.tensor(a, dtype=torch.float64, device=schedule.device) for a in (sites, rotations, centre)
        )
        x = x + sites.float()[:, None]
    for step, (level, next_level) in enumerate(zip(schedule, schedule[1:]), 1):
        tethered = sites is not None and float(next_level) > RELEASE
        noisy, t = add_noise(generator, x, level, next_level, constants)
        # A small outward shift in every window's estimate would inflate the shell once the tether ends.
        unshifted = held if unshift and not tethered else None
        estimate = denoise_windows(denoise, x, noisy, t, windows, chunk, generator, unshifted)
        if tethered and symmetrise:
            estimate = symmetry_average(estimate, rotations, centre)
        x = take_step(noisy, estimate, t, next_level, constants)
        if tethered:
            x = (x.double() + TETHER * (sites - x[:, :, held].double().mean(dim=2))[:, :, None]).float()
        on_step(x)
        if step % 10 == 0 or step in (1, len(schedule) - 1):
            say(f"STEP {step}/{len(schedule) - 1}, noise level {float(next_level):.2f} A")
    return x


def fold_capsid(job, seed, denoise, schedule, window, chunk, constants, symmetrise=False, held=slice(None)):
    """Sample and save whole capsids, and return each sample's centered window."""
    say(f"RUN seed {seed}, {chunk} windows at a time")
    shape = (job["samples"], len(job["sites"]), sum(job["atoms"]), 3)
    _, images, _ = site_group(job["sites"])
    trajectory = []
    x = rollout(
        shape, seed, denoise, schedule, images[:, window].tolist(), chunk, constants, job["sites"], symmetrise, held,
        on_step=lambda x: trajectory.append(x.cpu().numpy()[:, :, alpha_carbons(job)]), unshift=job["unshift"],
    )
    np.save(part := Path(job["out"], "part.npy"), x.cpu().numpy())
    part.rename(part.with_name(f"seed_{seed}.npy"))  # Rename after writing so an interrupted save leaves no sample.
    np.save(Path(job["out"], f"trajectory_{seed}.npy"), trajectory)
    torch.cuda.empty_cache()
    patches = [sample[window].flatten(0, 1) for sample in x]
    return torch.stack([patch - patch.mean(0, keepdim=True) for patch in patches])
