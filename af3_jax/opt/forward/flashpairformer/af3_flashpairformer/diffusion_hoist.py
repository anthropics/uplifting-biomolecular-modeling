# Parts are from AlphaFold 3's diffusion_head.py, diffusion_transformer.py and model.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): computes the pair conditioning once,
# instead of at every sampling step.
"""Hoist step-invariant diffusion conditioning out of AlphaFold 3's sampling loop.

Pair conditioning is computed once per sample call. With `of3_weights` (sokrypton's OF3-weights
port), per-block pair logits are hoisted too. The modules keep upstream's Haiku scopes, so
checkpoints load unchanged.
"""

import functools
import haiku as hk
import jax
import jax.numpy as jnp
from alphafold3.model import model as _model
from alphafold3.model.components import haiku_modules as hm, utils
from alphafold3.model.network import diffusion_head as DH, diffusion_transformer as DT, featurization

LS = "__layer_stack_no_per_layer"
_STOCK = {}


def _pair_conditioning(self, batch, embeddings, use_conditioning):
    """Return the pair half of DiffusionHead._conditioning, verbatim ops."""
    pair_embedding = use_conditioning * embeddings["pair"]
    rel_features = featurization.create_relative_encoding(
        seq_features=batch.token_features, max_relative_idx=32, max_relative_chain=2
    ).astype(pair_embedding.dtype)
    features_2d = jnp.concatenate([pair_embedding, rel_features], axis=-1)
    pair_cond = hm.Linear(
        self.config.conditioning.pair_channel, precision="highest", name="pair_cond_initial_projection"
    )(hm.LayerNorm(use_fast_variance=False, create_offset=False, name="pair_cond_initial_norm")(features_2d))
    for idx in range(2):
        pair_cond += DT.transition_block(pair_cond, 2, self.global_config, name=f"pair_transition_{idx}")
    return pair_cond


def _single_conditioning(self, batch, embeddings, noise_level, use_conditioning):
    """Return the single half of DiffusionHead._conditioning, verbatim ops."""
    from alphafold3.constants import residue_names
    from alphafold3.model.network import noise_level_embeddings

    single_embedding = use_conditioning * embeddings["single"]
    target_feat = embeddings["target_feat"]
    features_1d = jnp.concatenate([single_embedding, target_feat], axis=-1)
    if getattr(self.global_config, "of3_weights", False):
        num_af3_restypes = residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP
        pad = jnp.zeros_like(features_1d[..., :1])
        single_channels = single_embedding.shape[-1]
        aatype_end = single_channels + num_af3_restypes
        profile_end = aatype_end + num_af3_restypes
        features_1d = jnp.concatenate(
            [
                features_1d[..., :aatype_end],
                pad,
                features_1d[..., aatype_end:profile_end],
                pad,
                features_1d[..., profile_end:],
            ],
            axis=-1,
        )
    single_cond = hm.LayerNorm(use_fast_variance=False, create_offset=False, name="single_cond_initial_norm")(
        features_1d
    )
    single_cond = hm.Linear(
        self.config.conditioning.seq_channel, precision="highest", name="single_cond_initial_projection"
    )(single_cond)
    if getattr(self.global_config, "of3_weights", False):
        _dim = len(noise_level_embeddings._WEIGHT)
        fw = hk.get_parameter(
            "fourier_embedding_weight", shape=[_dim], dtype=jnp.float32, init=hk.initializers.Constant(0.0)
        )
        fb = hk.get_parameter(
            "fourier_embedding_bias", shape=[_dim], dtype=jnp.float32, init=hk.initializers.Constant(0.0)
        )
        noise_embedding = noise_level_embeddings.noise_embeddings(
            sigma_scaled_noise_level=noise_level / DH.SIGMA_DATA, weight=fw, bias=fb
        )
    else:
        noise_embedding = noise_level_embeddings.noise_embeddings(sigma_scaled_noise_level=noise_level / DH.SIGMA_DATA)
    single_cond += hm.Linear(
        self.config.conditioning.seq_channel, precision="highest", name="noise_embedding_initial_projection"
    )(hm.LayerNorm(use_fast_variance=False, create_offset=False, name="noise_embedding_initial_norm")(noise_embedding))
    for idx in range(2):
        single_cond += DT.transition_block(single_cond, 2, self.global_config, name=f"single_transition_{idx}")
    return single_cond


class HoistTransformer(DT.Transformer):
    """Diffusion transformer that can precompute its per-block pair logits.

    With `of3_weights`, `precompute` mode returns logits of shape [num_super_blocks, super_block_size,
    H, N, N].
    """

    def __call__(self, act, mask, single_cond, pair_cond, mode="stock", pair_logits_pre=None):
        of3 = getattr(self.global_config, "of3_weights", False)
        if mode == "precompute" and not of3:
            return None  # Without `of3_weights`, pair logits are still computed in each step.
        if mode == "stock" or not of3 or (mode == "step" and pair_logits_pre is None):
            return super().__call__(act, mask, single_cond, pair_cond)
        nsb = self.config.num_blocks // self.config.super_block_size
        sbs = self.config.super_block_size
        if mode == "precompute":

            def blk(c):
                pair_act = hm.LayerNorm(name="pair_input_layer_norm", use_fast_variance=False, create_offset=False)(
                    pair_cond
                )
                lg = hm.Linear(self.config.attention.num_head, name="pair_logits_projection")(pair_act)
                return c, jnp.transpose(lg, [2, 0, 1])

            def sb(c):
                return hk.experimental.layer_stack(sbs, with_per_layer_inputs=True, name=LS)(blk)(c)

            _, logits = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True, name=LS)(sb)(
                jnp.zeros((), jnp.float32)
            )
            return logits
        assert mode == "step"

        def block(act, block_pair_logits):
            act += DT.self_attention(
                act, mask, block_pair_logits, self.config.attention, self.global_config, single_cond, name=self.name
            )
            act += DT.transition_block(
                act, self.config.num_intermediate_factor, self.global_config, single_cond, name=self.name
            )
            return act, None

        def super_block(act, lgs):
            act, _ = hk.experimental.layer_stack(sbs, with_per_layer_inputs=True, name=LS)(block)(act, lgs)
            return act, None

        act, _ = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True, name=LS)(super_block)(
            act, pair_logits_pre
        )
        return act


class HoistDiffusionHead(DH.DiffusionHead):
    """Diffusion head that precomputes step-invariant pair inputs once per sample call."""

    def __call__(self, positions_noisy, noise_level, batch, embeddings, use_conditioning, mode="stock", pre=None):
        if mode == "stock":
            return super().__call__(positions_noisy, noise_level, batch, embeddings, use_conditioning)
        from alphafold3.model.network import atom_cross_attention

        with utils.bfloat16_context():
            if mode == "precompute":
                pair_cond = _pair_conditioning(self, batch, embeddings, use_conditioning)
                pair_cond32 = jnp.asarray(pair_cond, dtype=jnp.float32)
                logits = HoistTransformer(self.config.transformer, self.global_config)(
                    None, None, None, pair_cond32, mode="precompute"
                )
                return dict(pair_cond=pair_cond, pair_logits=logits)
            assert mode == "step" and pre is not None
            trunk_single_cond = _single_conditioning(self, batch, embeddings, noise_level, use_conditioning)
            trunk_pair_cond = pre["pair_cond"]
            sequence_mask = batch.token_features.mask
            atom_mask = batch.predicted_structure_info.atom_mask
            act = positions_noisy * atom_mask[..., None]
            act = act / jnp.sqrt(noise_level**2 + DH.SIGMA_DATA**2)
            enc = atom_cross_attention.atom_cross_att_encoder(
                token_atoms_act=act,
                trunk_single_cond=embeddings["single"],
                trunk_pair_cond=trunk_pair_cond,
                config=self.config,
                global_config=self.global_config,
                batch=batch,
                name="diffusion",
            )
            act = enc.token_act
            act = jnp.asarray(act, dtype=jnp.float32)
            act += hm.Linear(
                act.shape[-1],
                precision="highest",
                initializer=self.global_config.final_init,
                name="single_cond_embedding_projection",
            )(
                hm.LayerNorm(use_fast_variance=False, create_offset=False, name="single_cond_embedding_norm")(
                    trunk_single_cond
                )
            )
            act = jnp.asarray(act, dtype=jnp.float32)
            trunk_single_cond = jnp.asarray(trunk_single_cond, dtype=jnp.float32)
            trunk_pair_cond = jnp.asarray(trunk_pair_cond, dtype=jnp.float32)
            sequence_mask = jnp.asarray(sequence_mask, dtype=jnp.float32)
            transformer = HoistTransformer(self.config.transformer, self.global_config)
            act = transformer(
                act, sequence_mask, trunk_single_cond, trunk_pair_cond, mode="step", pair_logits_pre=pre["pair_logits"]
            )
            act = hm.LayerNorm(use_fast_variance=False, create_offset=False, name="output_norm")(act)
            position_update = atom_cross_attention.atom_cross_att_decoder(
                token_act=act,
                enc=enc,
                config=self.config,
                global_config=self.global_config,
                batch=batch,
                name="diffusion",
            )
            skip_scaling = DH.SIGMA_DATA**2 / (noise_level**2 + DH.SIGMA_DATA**2)
            out_scaling = noise_level * DH.SIGMA_DATA / jnp.sqrt(noise_level**2 + DH.SIGMA_DATA**2)
        return (skip_scaling * positions_noisy + out_scaling * position_update) * atom_mask[..., None]


def sample_diffusion_hoisted(self, batch, embeddings, *, sample_config):
    # Draw the sampler key before precomputing. layer_stack consumes an RNG draw, which would change the noise key.
    key = hk.next_rng_key()
    pre = self.diffusion_module(
        None, None, batch=batch, embeddings=embeddings, use_conditioning=True, mode="precompute"
    )
    denoising_step = functools.partial(
        self.diffusion_module, batch=batch, embeddings=embeddings, use_conditioning=True, mode="step", pre=pre
    )
    return DH.sample(denoising_step=denoising_step, batch=batch, key=key, config=sample_config)


def install():
    """Patch the sampler and diffusion head to use hoisted conditioning.

    Model builds DiffusionHead at trace time, so rebinding the module attribute is enough.
    """
    if not _STOCK:
        _STOCK.update(sample=_model.Model._sample_diffusion, dh_cls=DH.DiffusionHead)
    _model.Model._sample_diffusion = hk.transparent(sample_diffusion_hoisted)
    DH.DiffusionHead = HoistDiffusionHead
    return "hoist"


def uninstall():
    if _STOCK:
        _model.Model._sample_diffusion = _STOCK["sample"]
        DH.DiffusionHead = _STOCK["dh_cls"]
    return "stock"
