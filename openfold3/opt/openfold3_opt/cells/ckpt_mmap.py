"""Memory-map OpenFold3 checkpoints with `torch.load(mmap=True)`."""

from . import of3_ckptmmap as _core

ENV = "OPENFOLD3_OPT_CKPT_MMAP"

# `DIGESTS` holds the hash of OpenFold3 0.4.1 core/utils/checkpoint_loading_utils.py:44-51 (torch.load(ckpt_path)).
_core.configure(
    ENV=ENV,
    PREFIX="[openfold3-opt/ckpt_mmap]",
    M_CKPT="openfold3.core.utils.checkpoint_loading_utils",
    REBIND=("openfold3.entry_points.experiment_runner",),
    DIGESTS={"fff61c486d8fb129": "v041"},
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
