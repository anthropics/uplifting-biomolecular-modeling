"""Atom-to-token mean pooling as one segment-reduce kernel."""

from opt_core.of3_sampler import token_agg as _core

from . import bind_rollout_memo

_memo = bind_rollout_memo()

ENV = "OPENFOLD3_OB0_OPT_TOKEN_AGG"
_core.configure(
    PREFIX="[openfold3_ob0-opt/token_agg]",
    ENV=ENV,
    M_ATOMIZE="openfold3.core.utils.atomize_utils",
    M_SLAA="openfold3.core.model.layers.sequence_local_atom_attention",
)

STATE = _core.STATE
VALUES, KERNEL = _core.VALUES, _core.KERNEL
requested, install, census_line, serving = _core.requested, _core.install, _core.census_line, _core.serving
