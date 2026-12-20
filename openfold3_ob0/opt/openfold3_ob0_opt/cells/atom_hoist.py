"""Caches step-invariant atom attention tensors across denoiser steps of a diffusion rollout.

Binds this kit's environment variables to `opt_core.of3_sampler.atom_hoist`.
"""

from opt_core.of3_sampler import atom_hoist as _core

from . import bind_rollout_memo

_memo = bind_rollout_memo()

ENV = "OPENFOLD3_OB0_OPT_ATOM_HOIST"
ENV_MAX_GB = "OPENFOLD3_OB0_OPT_ATOM_HOIST_MAX_GB"
ENV_INV = "OPENFOLD3_OB0_OPT_ATOM_HOIST_INV"
_core.configure(
    PREFIX="[openfold3_ob0-opt/atom_hoist]",
    ENV=ENV,
    ENV_MAX_GB=ENV_MAX_GB,
    ENV_INV=ENV_INV,
    M_SLAA="openfold3.core.model.layers.sequence_local_atom_attention",
    M_BLOCK_UTILS="openfold3.core.utils.atom_attention_block_utils",
)

STATE = _core.STATE
VALUES, INV_VALUES, INV_ATTR = _core.VALUES, _core.INV_VALUES, _core.INV_ATTR
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
