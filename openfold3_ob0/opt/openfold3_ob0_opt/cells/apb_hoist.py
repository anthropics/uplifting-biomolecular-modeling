"""Cache the AttentionPairBias key-mask bias, which is constant across pairformer blocks."""

from opt_core.of3_trunk import apb_hoist as _core

ENV = "OPENFOLD3_OB0_OPT_APB_HOIST"
_core.configure(
    PREFIX="[openfold3_ob0-opt/apb_hoist]", ENV=ENV, M_APB="openfold3.core.model.layers.attention_pair_bias"
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
