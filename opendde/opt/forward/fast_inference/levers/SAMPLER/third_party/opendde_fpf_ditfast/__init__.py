"""Diffusion sampler optimizations for OpenDDE 1.1.1.

Adds conditioning deduplication and fused DiT and atom transformers. Install these after
`dit_hoist`, `dit_attn_apb` and `atom_attn_apb`. OpenDDE's `extra_attn_bias` is added to each DiT
block's pair bias, as in transformer.py AttentionPairBias.standard_multihead_attention.
"""

from ._plumbing import LeverRefused, exits as report  # noqa: F401
from .cond_dedupe import install as install_cond_dedupe  # noqa: F401
from .dit_fast import install as install_dit_fast, FastTokenStack  # noqa: F401
from .atom_fast import install as install_atom_fast, FastAtomStack  # noqa: F401

__version__ = "0.9.0+odde2"
