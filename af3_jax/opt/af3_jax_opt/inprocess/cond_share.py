# Parts are from AlphaFold 3's diffusion_head.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the samples share each step's noise
# level and conditioning.
"""Share the diffusion sampler's per-step conditioning across samples.

Follows alphafold3/model/network/diffusion_head.py `sample`, but passes the previous noise level as
an unbatched scan input rather than in the per-sample carry, so the conditioning is computed once
per step. Results may not be bit-identical to upstream.

Upstream `diffusion_head.sample` is REPLACED by this module's `sample` (same signature, same body
but for the carry/input split).
"""

import os

ENV_SWITCH = "AF3_JAX_COND_SHARE"
# Replaces `sample` outright, so install before anything that wraps it.
REBINDS = ("alphafold3.model.network.diffusion_head:sample",)
REPLACES = REBINDS
_STATE = {"installed": False, "traced": 0, "stock": None}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") == "1"


def _make(DH):
    import haiku as hk
    import jax
    import jax.numpy as jnp

    def sample(denoising_step, batch, key, config):
        """Follow diffusion_head.sample line for line, but share `noise_level_prev` across samples."""
        _STATE["traced"] += 1
        mask = batch.predicted_structure_info.atom_mask

        def apply_denoising_step(carry, levels):
            key, positions = carry
            noise_level, noise_level_prev = levels  # Unbatched under hk.vmap.
            key, key_noise, key_aug = jax.random.split(key, 3)
            positions = DH.random_augmentation(rng_key=key_aug, positions=positions, mask=mask)
            gamma = config.gamma_0 * (noise_level > config.gamma_min)
            t_hat = noise_level_prev * (1 + gamma)
            noise_scale = config.noise_scale * jnp.sqrt(jnp.maximum(t_hat**2 - noise_level_prev**2, 0.0))
            noise = noise_scale * jax.random.normal(key_noise, positions.shape)
            positions_noisy = positions + noise
            positions_denoised = denoising_step(positions_noisy, t_hat)
            grad = (positions_noisy - positions_denoised) / t_hat
            d_t = noise_level - t_hat
            positions_out = positions_noisy + config.step_scale * d_t * grad
            return (key, positions_out), positions_out

        num_samples = config.num_samples
        noise_levels = DH.noise_schedule(jnp.linspace(0, 1, config.steps + 1))
        key, noise_key = jax.random.split(key)
        positions = jax.random.normal(noise_key, (num_samples,) + mask.shape + (3,))
        positions *= noise_levels[0]
        init = (jax.random.split(key, num_samples), positions)
        step = hk.vmap(apply_denoising_step, in_axes=(0, None), split_rng=(not hk.running_init()))
        result, _ = hk.scan(step, init, (noise_levels[1:], noise_levels[:-1]), unroll=4)
        _, positions_out = result
        final_dense_atom_mask = jnp.tile(mask[None], (num_samples, 1, 1))
        return {"atom_positions": positions_out, "mask": final_dense_atom_mask}

    sample._cond_share = True
    return sample


def install() -> bool:
    if _STATE["installed"]:
        return True
    from alphafold3.model.network import diffusion_head as DH

    _STATE["stock"] = DH.sample
    DH.sample = _make(DH)
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        from alphafold3.model.network import diffusion_head as DH

        DH.sample = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    return {"installed": _STATE["installed"], "traced": _STATE["traced"]}
