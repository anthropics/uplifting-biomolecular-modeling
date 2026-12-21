"""Fused attention with pair bias for OpenFold3's pairformer, using the opt_core implementation."""

from opt_core.of3_sampler import apb_trunk as _core

from . import apb_word

ENV = "OPENFOLD3_OPT_APB_TRUNK"
ENV_MIN = "OPENFOLD3_OPT_APB_TRUNK_MIN_TOKENS"
ENV_HIGH_PRECISION = "OPENFOLD3_OPT_APB_TRUNK_HIGH_PRECISION"
ENV_SCOPE = "OPENFOLD3_OPT_APB_TRUNK_SCOPE"
ENV_PRODUCER = "OPENFOLD3_OPT_APB_TRUNK_PRODUCER"
CONFLICT_ENV = "OF3T_APB"
_core.configure(
    PREFIX="[openfold3-opt/apb_trunk]",
    ENV=ENV,
    ENV_MIN=ENV_MIN,
    ENV_HIGH_PRECISION=ENV_HIGH_PRECISION,
    ENV_SCOPE=ENV_SCOPE,
    ENV_PRODUCER=ENV_PRODUCER,
    PRODUCER_DEFAULT="ln_proj",
    CONFLICT_ENV=CONFLICT_ENV,
    HIGH_PRECISION="honour",
    M_APB="openfold3.core.model.layers.attention_pair_bias",
    M_CONF="openfold3.core.model.heads.prediction_heads",
)

STATE, VALUES, CORE_MODULE = _core.STATE, _core.VALUES, _core.CORE_MODULE
requested, census_line, use_producer = _core.requested, _core.census_line, _core.use_producer


def install(environ=None):
    """Select the attention kernel, then install the optimization."""
    if requested(environ):
        apb_word.bind(environ)
    return _core.install(environ)


plan, served_forward, headmajor_bias, lnproj_bias, PRODUCERS = (
    _core.plan,
    _core.served_forward,
    _core.headmajor_bias,
    _core.lnproj_bias,
    _core.PRODUCERS,
)
