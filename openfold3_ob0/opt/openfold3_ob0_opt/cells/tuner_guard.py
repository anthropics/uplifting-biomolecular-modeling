"""Make OpenFold3's chunk-size tuner re-tune, not raise, when argument types change."""

from opt_core.of3_trunk import tuner_guard as _core

ENV = "OPENFOLD3_OB0_OPT_TUNER_GUARD"
_core.configure(
    ENV="OPENFOLD3_OB0_OPT_TUNER_GUARD",
    PREFIX="[openfold3_ob0-opt/tuner_guard]",
    M_CHUNK="openfold3.core.utils.chunk_utils",
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
