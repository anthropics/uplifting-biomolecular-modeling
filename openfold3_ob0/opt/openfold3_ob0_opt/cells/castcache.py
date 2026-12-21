"""Cache bf16 copies of fp32 `Linear` weights to avoid per-call casts."""

from opt_core.of3_trunk import castcache as _core

ENV = "OPENFOLD3_OB0_OPT_CASTCACHE"
_core.configure(
    PREFIX="[openfold3_ob0-opt/castcache]",
    ENV=ENV,
    M_LINEAR="openfold3.core.model.primitives.linear",
    M_NORM="openfold3.core.model.primitives.normalization",
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
