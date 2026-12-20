"""Caps OpenFold3's prediction DataLoader workers at the number of items, without changing outputs."""

from .. import of3_loader as _core

ENV = "OPENFOLD3_OB0_OPT_LOADER_WORKERS"
ENV_CAP = "OPENFOLD3_OB0_OPT_LOADER_WORKERS_CAP"
_core.configure(
    ENV=ENV,
    ENV_CAP=ENV_CAP,
    PREFIX="[openfold3_ob0-opt/loader_workers]",
    M_DATA="openfold3.core.data.framework.data_module",
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, census_line, serving, plan = (
    _core.requested,
    _core.install,
    _core.census_line,
    _core.serving,
    _core.plan,
)
