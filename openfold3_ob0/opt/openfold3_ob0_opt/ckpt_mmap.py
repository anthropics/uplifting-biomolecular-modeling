"""Load OpenFold3 checkpoints memory-mapped instead of copying them into host memory."""

from .cells import of3_ckptmmap as _core

ENV = "OPENFOLD3_OB0_OPT_CKPT_MMAP"
TARGET = "openfold3.core.utils.checkpoint_loading_utils"

# The upstream loader is in OpenFold3 0.5.0 core/utils/checkpoint_loading_utils.py:44-51.
_core.configure(
    ENV=ENV,
    PREFIX="[openfold3_ob0-opt/ckpt_mmap]",
    M_CKPT=TARGET,
    REBIND=("openfold3.entry_points.experiment_runner",),
    DIGESTS={"60872dea77deaa3b": "v050"},
)

STATE = _core.STATE
VALUES = _core.VALUES
requested, install, uninstall, census_line, serving = (
    _core.requested,
    _core.install,
    _core.uninstall,
    _core.census_line,
    _core.serving,
)
