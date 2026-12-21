"""FlashPairformer adapters for Protenix v2 MSA-module ops, with pluggable kernel backends."""

from .adapters import opm, pwa, transition_msa, set_backend, get_backend, backends_report, ops_for_fpf  # noqa: F401

__version__ = "0.1"
