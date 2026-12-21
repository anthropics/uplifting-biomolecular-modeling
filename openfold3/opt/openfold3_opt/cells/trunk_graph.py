"""Capture OpenFold3's `PairFormerStack.forward` in a CUDA graph and replay it later.

Configures `opt_core.of3_trunk.trunk_graph` with this kit's environment variables.
"""

from opt_core.of3_trunk import trunk_graph as _core

ENV = "OPENFOLD3_OPT_TRUNK_GRAPH"
ENV_NMAX = "OPENFOLD3_OPT_TRUNK_GRAPH_NMAX"
_core.configure(
    PREFIX="[openfold3-opt/trunk_graph]", ENV=ENV, ENV_NMAX=ENV_NMAX, M_PF="openfold3.core.model.latent.pairformer"
)

STATE = _core.STATE
VALUES, NMAX_DEFAULT = _core.VALUES, _core.NMAX_DEFAULT
requested, install, census_line, serving, nmax = (
    _core.requested,
    _core.install,
    _core.census_line,
    _core.serving,
    _core.nmax,
)
