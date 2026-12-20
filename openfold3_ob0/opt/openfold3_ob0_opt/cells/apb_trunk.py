"""Fused pair-bias attention for OpenFold3's trunk `AttentionPairBias.forward`.

By default, the fused path ignores `use_high_precision_attention` and uses 16-bit operands with
fp32 softmax.
"""

from opt_core.of3_sampler import apb_trunk as _core

from . import apb_word

ENV = "OPENFOLD3_OB0_OPT_APB_TRUNK"
ENV_MIN = "OPENFOLD3_OB0_OPT_APB_TRUNK_MIN_TOKENS"
ENV_HIGH_PRECISION = "OPENFOLD3_OB0_OPT_APB_TRUNK_HIGH_PRECISION"
ENV_SCOPE = "OPENFOLD3_OB0_OPT_APB_TRUNK_SCOPE"
ENV_PRODUCER = "OPENFOLD3_OB0_OPT_APB_TRUNK_PRODUCER"
CONFLICT_ENV = "OF3T_APB"
_core.configure(
    PREFIX="[openfold3_ob0-opt/apb_trunk]",
    ENV=ENV,
    ENV_MIN=ENV_MIN,
    ENV_HIGH_PRECISION=ENV_HIGH_PRECISION,
    ENV_SCOPE=ENV_SCOPE,
    ENV_PRODUCER=ENV_PRODUCER,
    PRODUCER_DEFAULT="ln_proj",
    CONFLICT_ENV=CONFLICT_ENV,
    HIGH_PRECISION="override",
    M_APB="openfold3.core.model.layers.attention_pair_bias",
    M_CONF="openfold3.core.model.heads.prediction_heads",
)

STATE, VALUES, CORE_MODULE = _core.STATE, _core.VALUES, _core.CORE_MODULE
requested, census_line, use_producer = _core.requested, _core.census_line, _core.use_producer


def install(environ=None):
    """If requested, configure the attention kernel and install the patch."""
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
