# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the window sampler and site geometry."""

import numpy as np
import pytest
import torch

from capsid_window import sampler, windows
from test_fold import IMAGES, ROTATIONS, SHELL, SITES
from third_party.openfold3.window_steps import randn

WINDOW, PENTAMER = [0, 19, 35, 12, 26], [0, 9, 33, 46, 12]


def test_the_rotations_permute_the_sites():
    assert np.allclose(SITES @ ROTATIONS.swapaxes(1, 2), SITES[IMAGES], atol=1e-3) and np.allclose(
        np.linalg.det(ROTATIONS), 1
    )
    assert IMAGES[:, 0].tolist() == list(range(60))
    with pytest.raises(ValueError, match="not symmetric"):
        windows.site_group(SITES * [1, 1, 1.001])


def test_five_chains_are_matched_to_their_sites_in_any_frame_and_size():
    turn = windows.kabsch(*np.random.default_rng(0).normal(size=(2, 9, 3)))[0]
    window, rmsd, unambiguous = windows.match_window(SITES, 0.9 * SHELL[WINDOW] @ turn + 50, slice(None), 11)
    assert window == WINDOW and rmsd < 1 and unambiguous
    for stretch in 1.7, 2:  # At these stretch factors the centers alone nearly tie, so rotations decide the match.
        assert windows.match_window(SITES, SHELL[WINDOW] * [1, stretch, 1] @ turn, slice(None), 11)[::2] == (
            WINDOW,
            True,
        )
    window, rmsd, unambiguous = windows.match_window(SITES, SHELL[PENTAMER] @ turn, slice(None), 11)
    assert set(window) == set(PENTAMER) and rmsd < 1 and not unambiguous


@pytest.mark.parametrize("chunk", [1, 4, 100])
def test_a_chains_estimate_is_the_mean_over_its_windows(chunk):
    generator, pairs = torch.Generator().manual_seed(0), [[0, 1], [1, 2], [3, 1]]
    x, noisy = 30 * randn(generator, 2, 2, 4, 7, 3)
    estimate = sampler.denoise_windows(
        lambda x, t: t * x + (1 - t) * x.mean(1, keepdim=True), x, noisy, 0.25, torch.tensor(pairs), chunk, generator
    )
    for chain in range(4):
        centre = torch.stack([noisy[:, pair].mean((1, 2)) for pair in pairs if chain in pair]).mean(0)
        assert torch.allclose(estimate[:, chain], 0.25 * noisy[:, chain] + 0.75 * centre[:, None], atol=1e-3)


@pytest.mark.parametrize("next_level, t", [(8.0, 18.0), (0.5, 10.0)])
def test_a_step_is_openfolds(next_level, t):
    constants = dict(gamma_0=0.8, gamma_min=1, noise_scale=1.2, step_scale=1.5)
    x = sampler.rollout((1, 1, 99999, 3), 0, lambda x, t: x / t, torch.tensor([10, next_level]), [[0]], 1, constants)
    assert np.allclose(
        x.std(2), np.hypot(10, 1.2 * np.sqrt(t**2 - 100)) * abs(1 + 1.5 * (next_level - t) * (1 - 1 / t) / t), rtol=0.01
    )


def roll(*levels, symmetrise=False):
    """Run a rollout that adds no new noise, with an identity denoiser."""
    constants = dict(gamma_0=0, gamma_min=1, noise_scale=0, step_scale=1)
    return sampler.rollout(
        (2, 60, 7, 3), 0, lambda x, t: x, torch.tensor(levels), IMAGES[:, WINDOW], 8, constants, SITES, symmetrise
    ).numpy()


def test_the_tether_moves_whole_chains_until_it_is_released():
    start = roll(60.0)
    assert np.allclose(
        roll(60.0, 40, 25, 18.649, 10), start + (1 - 0.8**2) * (SITES - start.mean(2))[:, :, None], atol=0.01
    )


def test_the_symmetry_average_ends_with_the_tether():
    def asymmetry(x):
        return (x - x.mean(2, keepdims=True)) @ ROTATIONS - (x - x.mean(2, keepdims=True))[:, :1]

    assert np.allclose(
        asymmetry(roll(60.0, 40, 20, 18.649, 10, symmetrise=True)), asymmetry(roll(60.0)) * 20 / 60, atol=0.01
    )
