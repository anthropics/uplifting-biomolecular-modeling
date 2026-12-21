"""Reduce the peak memory of confidence scoring after the forward pass.

Upstream scores the diffusion samples after `OpenFold3.forward` returns with statements that
materialise [S, N, N, 64] probabilities (pde, pae, every `compute_ptm` call) and the
[S, N_atom, N_atom, 3] all-atom difference tensor of `get_token_frame_atoms`. The optimization
restates those groups per sample and row block, with bitwise identical results.
"""

from .. import of3_postfwd as _core

ENV = "OPENFOLD3_OB0_OPT_POSTFWD_MEM"
ENV_MIB = "OPENFOLD3_OB0_OPT_POSTFWD_MEM_MIB"
_core.configure(
    ENV=ENV,
    ENV_MIB=ENV_MIB,
    PREFIX="[openfold3_ob0-opt/postfwd_mem]",
    M_ACR="openfold3.core.metrics.aggregate_confidence_ranking",
    M_SR="openfold3.core.metrics.sample_ranking",
    M_CONF="openfold3.core.metrics.confidence",
    M_ATOMIZE="openfold3.core.utils.atomize_utils",
    # SHA-256 prefixes of the OpenFold3 0.5.0 function texts the lean (low-memory) code follows or calls.
    DIGESTS={
        "_get_confidence_scores": ("ffcbb85bb56be288",),
        "compute_ptm": ("5786eda0ad0a4723",),
        # The optimization restates or calls these upstream functions.
        "get_token_frame_atoms": ("301fb497720c2bfd",),
        "probs_to_expected_error": ("70c6c0a1eed14a17",),
        "compute_global_predicted_distance_error": ("1b53c4ebe5e41891",),
    },
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
