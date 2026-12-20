# Parts are from xfold's alphafold3.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): draws the sampler's noise at the
# unpadded length, and adds faster sampling paths.
"""Draw diffusion noise at the unpadded token count and zero-pad it to the model's length.

Assumes padding is appended to the end of the token axis. Without padding the draws are
bit-identical to upstream's.

Sampling follows `xfold/alphafold3.py` `AlphaFold3._sample_diffusion` / `_apply_denoising_step`.
Random draws stay in upstream's order, including those in `diffusion_head.random_augmentation`.

The code mirrors the methods in the kit's copy of xfold.
"""

from __future__ import annotations

import types

COUNTS = {"trajectories": 0, "model_len": None, "canonical_len": None}


def take() -> dict:
    out = dict(COUNTS)
    COUNTS.update(trajectories=0, model_len=None, canonical_len=None)
    return out


def _apply_denoising_step(self, batch, embeddings, positions, noise_level_prev, mask, noise_level):
    """Run `AlphaFold3._apply_denoising_step` with step noise drawn at the unpadded length."""
    import torch
    from xfold.nn import diffusion_head

    positions = diffusion_head.random_augmentation(
        positions=positions, mask=mask
    )

    gamma = self.gamma_0 * (noise_level > self.gamma_min)
    t_hat = noise_level_prev * (1 + gamma)

    noise_scale = self.noise_scale * \
        torch.sqrt(t_hat**2 - noise_level_prev**2)
    C = int(self._canonical_len)
    n = int(positions.shape[0])
    noise = noise_scale * _rows(torch.randn(size=(C,) + tuple(positions.shape[1:]), device=noise_scale.device), n, 0)
    positions_noisy = positions + noise

    if getattr(self.diffusion_head, "use_step_graph", False):
        positions_denoised = self.diffusion_head.forward_graphed(positions_noisy, t_hat, batch, embeddings, True)
    else:
        positions_denoised = self.diffusion_head(positions_noisy=positions_noisy,
                                                 noise_level=t_hat,
                                                 batch=batch,
                                                 embeddings=embeddings,
                                                 use_conditioning=True)
    grad = (positions_noisy - positions_denoised) / t_hat

    d_t = noise_level - t_hat
    positions_out = positions_noisy + self.step_scale * d_t * grad

    return positions_out, noise_level


def _sample_diffusion(self, batch, embeddings):
    """Run `AlphaFold3._sample_diffusion` with initial noise drawn at the unpadded length."""
    import torch
    from xfold.nn import diffusion_head

    if getattr(self, "sample_batch", 0):
        return self._sample_diffusion_batched(batch, embeddings)

    mask = batch.predicted_structure_info.atom_mask
    num_samples = self.num_samples

    device = mask.device

    noise_levels = diffusion_head.noise_schedule(
        torch.linspace(0, 1, self.diffusion_steps + 1, device=device))

    n = int(mask.shape[0])
    C = int(batch.token_features.seq_length.reshape(-1)[0].item())
    if C > n:
        raise RuntimeError(
            f"canonical_noise: the input's token count {C} exceeds the model's padded length {n} "
            "(the batch is inconsistent)"
        )
    self._canonical_len = C
    COUNTS["trajectories"] += int(num_samples)
    COUNTS["model_len"] = n
    COUNTS["canonical_len"] = C
    positions = _rows(torch.randn((num_samples, C) + tuple(mask.shape[1:]) + (3,), device=device), n, 1).contiguous()
    positions *= noise_levels[0]

    noise_level = torch.tile(noise_levels[None, 0], (num_samples,))

    if getattr(self.diffusion_head, "use_hoist", False) or getattr(self.diffusion_head, "use_step_graph", False):
        self.diffusion_head.prime_static(batch, embeddings)

    for sample_idx in range(num_samples):
        for step_idx in range(self.diffusion_steps):
            positions[sample_idx], noise_level[sample_idx] = self._apply_denoising_step(
                batch, embeddings, positions[sample_idx], noise_level[sample_idx], mask, noise_levels[1 + step_idx])

    final_dense_atom_mask = torch.tile(mask[None], (num_samples, 1, 1))

    return {'atom_positions': positions, 'mask': final_dense_atom_mask}


def _draw_rows(self, batch, n, num_samples):
    """Return the unpadded token count for noise draws in batched sampling."""
    C = int(batch.token_features.seq_length.reshape(-1)[0].item())
    if C > n:
        raise RuntimeError(
            f"canonical_noise: the input's token count {C} exceeds the model's padded length {n} "
            "(the batch is inconsistent)"
        )
    self._canonical_len = C
    COUNTS["trajectories"] += int(num_samples)
    COUNTS["model_len"] = n
    COUNTS["canonical_len"] = C
    return C


def _rows(draw, n, dim):
    """Pad `draw` along `dim` to `n` rows with zeros."""
    import torch

    C = int(draw.shape[dim])
    if n == C:
        return draw
    pad = list(draw.shape)
    pad[dim] = n - C
    return torch.cat([draw, torch.zeros(pad, dtype=draw.dtype, device=draw.device)], dim=dim)


def install(model) -> dict:
    """Patch the sampling methods onto an xfold AlphaFold3 model.

    Idempotent.
    """
    if getattr(model, "_canonical_noise", False):
        return {"installed": True, "already": True}
    for name in (
        "_sample_diffusion", "_apply_denoising_step", "_draw_rows", "gamma_0", "gamma_min", "noise_scale",
        "step_scale", "diffusion_head",
    ):
        if not hasattr(model, name):
            raise RuntimeError(
                f"canonical_noise: {type(model).__name__} has no {name!r}. xfold's code may have been modified."
            )
    model._canonical_len = None
    model._sample_diffusion = types.MethodType(_sample_diffusion, model)
    model._apply_denoising_step = types.MethodType(_apply_denoising_step, model)
    model._draw_rows = types.MethodType(_draw_rows, model)
    model._canonical_noise = True
    return {"installed": True, "already": False}
