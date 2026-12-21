# Restates code from Genie 3's sampler.py and ddim.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the loop takes a precomputed
# schedule, and can replay a CUDA graph.
"""Reverse-diffusion DDIM sampling for one batch.

Initial noise follows sampler.py:98, and per-step arithmetic and noise follow ddim.py `_step`.

This repeats upstream's code order and every RNG draw.
"""

from __future__ import annotations

import torch


def sample_batch(gd, model, bd, tab, SB, mask, ddim_math):
    """Sample one batch and return its denoised atom positions, [B, n_token, 3]."""
    xs = torch.randn_like(bd["gt_atom_positions"])  # Initial noise follows sampler.py:98.
    for k in range(len(tab.steps)):
        s_vec = SB[k]
        out_xl = gd(xs, s_vec) if gd is not None else model(batch=bd, xl=xs, t=s_vec / tab.n_timestep)["xl"]
        noise = None if tab.is_last[k] else torch.randn_like(xs)  # Per-step noise follows ddim.py _step.
        xs = ddim_math(tab, k, s_vec, xs, out_xl, mask, noise)
    return xs
