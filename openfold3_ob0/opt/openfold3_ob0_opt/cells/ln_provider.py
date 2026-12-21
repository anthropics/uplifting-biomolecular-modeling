"""Bind OpenFold3's LayerNorm to the opt_core LayerNorm dispatcher in `fast` and `big` modes."""

from . import exactln as _binding
from openfold3_ob0_opt import of3_exactln as _core

ENV, ENV_TIER, ENV_WORD, PREFIX = (
    _binding.ENV_PROVIDER,
    _binding.ENV_TIER,
    _binding.ENV_PROVIDER_WORD,
    _binding.PREFIX_PROVIDER,
)
STATE = _core.STATE  # State shared with the `exactln` optimization.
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
    return _core.requested(environ, which="ln_provider")
