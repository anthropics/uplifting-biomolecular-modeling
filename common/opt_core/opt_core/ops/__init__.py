"""Fused MSA operations used by the kits.

`msa_opm` and `msa_pwa` raise `FPFFallback` on unsupported inputs, and callers catch it and run the
upstream module.

The `msa_pwa2` op implements MSA pair-weighted averaging as an exact replica of upstream's code
(bf16 autocast regime): candidate summation structures for the K = N contraction, selected per size
class by a run-time bit-compare in the adapter.
"""
