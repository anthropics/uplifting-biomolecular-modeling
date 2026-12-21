"""Cache the key-mask bias in `AttentionPairBias._prep_bias` across calls that share a mask."""

from opt_core.of3_trunk import apb_hoist as _core

ENV = "OPENFOLD3_OPT_APB_HOIST"
_core.configure(PREFIX="[openfold3-opt/apb_hoist]", ENV=ENV, M_APB="openfold3.core.model.layers.attention_pair_bias")

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
