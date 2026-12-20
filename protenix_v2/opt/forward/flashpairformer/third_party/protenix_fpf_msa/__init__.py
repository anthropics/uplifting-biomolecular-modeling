"""Fused kernels for Protenix's OuterProductMean and MSAPairWeightedAveraging.

Provenance: NOTICE.md.
"""

__version__ = "0.1.0"
from opt_core.ops.msa_fused.msa_triton import ln_linear, opm_out, pwa_ln_vg, pwa_out2  # noqa: F401
from .install import install_opm_fused, install_pwa_fused, report, CELLS, STATE  # noqa: F401
