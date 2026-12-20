"""Fused-kernel atom attention for the OpenFold3 diffusion sampler.

Binds this kit's environment variables and log prefix to the shared implementation in `opt_core`.
"""

from opt_core.of3_sampler import atom_window as _core

from . import bind_rollout_memo

_memo = bind_rollout_memo()

ENV = "OPENFOLD3_OPT_ATOM_WINDOW"
ENV_PRECISION = "OPENFOLD3_OPT_ATOM_WINDOW_PRECISION"
ENV_INV = "OPENFOLD3_OPT_ATOM_WINDOW_INV"
PREFIX = "[openfold3-opt/atom_window]"
_core.configure(
    PREFIX=PREFIX,
    ENV=ENV,
    ENV_PRECISION=ENV_PRECISION,
    ENV_INV=ENV_INV,
    M_DIT="openfold3.core.model.layers.diffusion_transformer",
    M_DM="openfold3.core.model.structure.diffusion_module",
)

STATE = _core.STATE
VALUES, PRECISION_VALUES, INV_VALUES, KERNEL = _core.VALUES, _core.PRECISION_VALUES, _core.INV_VALUES, _core.KERNEL
requested, serving, plan = _core.requested, _core.serving, _core.plan

install, census_line = _core.install, _core.census_line
