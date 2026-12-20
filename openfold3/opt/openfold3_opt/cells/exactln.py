"""Bind OpenFold3's LayerNorm to the opt_core LayerNorm kernels for the `exact`, `fast` and `big` modes."""

from openfold3_opt import of3_exactln as _core

ENV = "OPENFOLD3_OPT_EXACTLN"
ENV_WORD = "OPENFOLD3_OPT_EXACTLN_WORD"
ENV_PROVIDER = "OPENFOLD3_OPT_LN_PROVIDER"
ENV_TIER = "OPENFOLD3_OPT_LN_TIER"
ENV_PROVIDER_WORD = "OPENFOLD3_OPT_LN_WORD"
PREFIX = "[openfold3-opt/exactln]"
PREFIX_PROVIDER = "[openfold3-opt/ln_provider]"
_core.configure(
    ENV=ENV,
    ENV_WORD=ENV_WORD,
    ENV_PROVIDER=ENV_PROVIDER,
    ENV_TIER=ENV_TIER,
    ENV_PROVIDER_WORD=ENV_PROVIDER_WORD,
    PREFIX=PREFIX,
    PREFIX_PROVIDER=PREFIX_PROVIDER,
    M_NORM="openfold3.core.model.primitives.normalization",
    M_MODEL="openfold3.projects.of3_all_atom.model",
    MODEL_CLASS="OpenFold3",
    CASTCACHE_MODULE="openfold3_opt.cells.castcache",
)


# State shared by the `exactln` and `ln_provider` optimizations.
# `STATE["lever"]` names the enabled one.
STATE = _core.STATE
VALUES, TIER_VALUES = _core.VALUES, _core.TIER_VALUES
install, serving, word, word_sourced, lever, census_line = (
    _core.install,
    _core.serving,
    _core.word,
    _core.word_sourced,
    _core.lever,
    _core.census_line,
)


def requested(environ=None) -> bool:
    return _core.requested(environ, which="exactln")
