"""Reduce the peak memory of OpenFold3's confidence scoring after the forward pass.

Scoring builds [S, N, N, 64] probabilities in pde, pae and compute_ptm, and [S, N_atom, N_atom, 3]
differences in get_token_frame_atoms. This optimization restates those parts of upstream's code per
(sample, row block) and gives bitwise identical results.
"""

from .. import of3_postfwd as _core

ENV = "OPENFOLD3_OPT_POSTFWD_MEM"
ENV_MIB = "OPENFOLD3_OPT_POSTFWD_MEM_MIB"
_core.configure(
    ENV=ENV,
    ENV_MIB=ENV_MIB,
    PREFIX="[openfold3-opt/postfwd_mem]",
    M_ACR="openfold3.core.metrics.aggregate_confidence_ranking",
    M_SR="openfold3.core.metrics.sample_ranking",
    M_CONF="openfold3.core.metrics.confidence",
    M_ATOMIZE="openfold3.core.utils.atomize_utils",
    # Hashes of the OpenFold3 0.4.1 function texts the lean (low-memory) scoring code depends on.
    DIGESTS={
        "_get_confidence_scores": ("ffcbb85bb56be288",),
        "compute_ptm": ("5786eda0ad0a4723",),
        # More OpenFold3 functions that this optimization restates or calls.
        "get_token_frame_atoms": ("301fb497720c2bfd",),
        "probs_to_expected_error": ("70c6c0a1eed14a17",),
        "compute_global_predicted_distance_error": ("1b53c4ebe5e41891",),
    },
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
