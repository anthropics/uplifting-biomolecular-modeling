"""Cache bf16 copies of fp32 `Linear` and `LayerNorm` weights for OpenFold3.

Enabled by OPENFOLD3_OPT_CASTCACHE=1.
"""

from opt_core.of3_trunk import castcache as _core

ENV = "OPENFOLD3_OPT_CASTCACHE"
_core.configure(
    PREFIX="[openfold3-opt/castcache]",
    ENV=ENV,
    M_LINEAR="openfold3.core.model.primitives.linear",
    M_NORM="openfold3.core.model.primitives.normalization",
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
