# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Sample a 60-chain capsid with a five-chain window denoiser.

Above 25 A of noise, the shell is kept exactly symmetric.

`denoise` takes windows [W, 5, 3, atoms] and a noise level, both in Angstrom.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from capsid_window.windows import site_group
from third_party.openfold3.fast_steps import HIGHEST, LOWEST, add_noise, denoise_posed, levels, take_step

BATCH = 6  # Number of candidate windows sampled in parallel.
PROBE = levels(12, HIGHEST, 2)
TETHERED = levels(30, HIGHEST, 25)
FREE = np.append(levels(12, 25, 6)[:-1], levels(8, 6, LOWEST))
GROWN = 34  # Denoiser noise level (A) after three free steps, by which a shell with tails has reached its full size.
NO_ROTATION = np.eye(3, dtype=np.float32)


def random_rotations(n, rng):
    return Rotation.random(n, rng).as_matrix().astype(np.float32)


def descend(denoise, x, members, turns, sigmas, rng, site=None, held=slice(None)):
    """Run OpenFold3's sampler steps (from third_party/) on chains x [chains, atoms, 3].

    If `site` is given, center the `held` atoms on it.
    """
    places = np.argsort(members, axis=None, kind="stable").reshape(len(x), -1)
    x = x.swapaxes(1, 2).copy()
    for sigma, after in zip(sigmas[:-1], sigmas[1:]):
        noisy, raised = add_noise(x, sigma, after, rng)
        # One rotation for all windows keeps the model's directional bias from distorting the shell.
        turn = turns @ random_rotations(1, rng)
        estimates = denoise_posed(denoise, x, noisy, raised, members, turn, rng)
        estimate = estimates.reshape(-1, *x.shape[1:])[places].mean(1)
        x = take_step(noisy, estimate, raised, after)
        if site is not None:
            x += site[:, None] - x[..., held].mean(2, keepdims=True)
    return x.swapaxes(1, 2), estimate.swapaxes(1, 2)


def match(patch, site, rotations, rng):
    marks = np.stack([part.mean(1) for part in np.array_split(patch - patch[0].mean(0), 8, axis=1)], 1)
    placed = marks @ random_rotations(5000, rng)[:, None] + site
    copies = np.tensordot(placed[:, 0], rotations, (2, 1)).swapaxes(1, 2)
    a, b = (x.reshape(*x.shape[:2], -1) for x in (placed, copies))
    squared = ((a**2).sum(-1)[:, :, None] + (b**2).sum(-1)[:, None] - 2 * a @ b.swapaxes(1, 2)) / 8
    cost = np.log1p(squared / 10**2)
    return linear_sum_assignment(cost[cost.min(2).sum(1).argmin()])[1]


def close_pairs(ca, cutoff):
    chain, residue = np.divmod(cKDTree(ca.reshape(-1, 3)).query_pairs(cutoff, output_type="ndarray"), ca.shape[1])
    return residue[chain[:, 0] != chain[:, 1]]


def packing(shell, patches):
    def contacts(ca, cutoff):
        return set((np.sort(close_pairs(ca, cutoff)) @ [ca.shape[1], 1]).tolist())

    kept = contacts(shell, 10)
    return np.mean([len(kept & contacts(patch, 8)) for patch in patches]) - 5 * len(contacts(shell, 3))


def sample(denoise, sites, is_ca, rng, held=slice(None)):
    """Sample all 60 chains [60, atoms, 3] from noise."""
    group, images, _ = site_group(sites)
    rotations = np.float32(group).swapaxes(1, 2)

    def noise(chains):
        return TETHERED[0] * rng.standard_normal((chains, len(is_ca), 3), np.float32)

    def unshifted(windows, sigma):
        """Undo the outward shift that a long tail gives each window's estimate, which would inflate the shell."""
        estimates = denoise(windows, sigma)
        return estimates - (sigma < GROWN) * (estimates - windows)[..., held].mean((1, 3), keepdims=True)

    fives = np.arange(5 * BATCH).reshape(BATCH, 5)
    patches = descend(denoise, noise(5 * BATCH), fives, NO_ROTATION, PROBE, rng)[1][fives]
    windows = np.array([match(patch[:, held], sites[0], rotations, rng) for patch in patches])
    starts, estimates = descend(
        denoise, sites[0] + noise(BATCH), fives // 5, rotations[windows], TETHERED, rng, sites[0], held
    )
    best = np.argmax([packing(chain[is_ca] @ rotations, patches[:, :, is_ca]) for chain in estimates])
    finish = denoise if isinstance(held, slice) else unshifted
    return descend(finish, starts[best] @ rotations, images[:, windows[best]], NO_ROTATION, FREE, rng)[0]
