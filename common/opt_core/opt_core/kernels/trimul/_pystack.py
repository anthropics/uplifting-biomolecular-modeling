"""Re-export the `opt_core._pystack` helpers for the trimul kernels."""

from opt_core._pystack import (
    PAD_SLOTS,
    _TRAMPOLINE,
    _trampoline,
    padded_call,
    call_cost_here,
    import_padded,
    guarded_import,
    sweep_orphans,
)  # noqa: F401
