"""Extend `compact_apply` with a check for forward hooks on the model."""

from __future__ import annotations

from evo2_opt.kit import gate as GT
from evo2_opt.kit import compact_apply as M3
from evo2_opt.kit import hooks as HK

M2, MF, LG, K7 = M3.M2, M3.MF, M3.LG, M3.K7
CTR = M3.CTR
VERSIONS = {"v0": list(M3.VERSIONS["v0"]) + ["HOOKS_PT"]}
BASE_KIT = "v40_full_3c"
GATE = M3.GATE
_applied = {"version": None}
_installed = M3._installed
_vmm, _ORIG_MODEL_FORWARD = M3._vmm, M3._ORIG_MODEL_FORWARD
SHAPES = None

expected_counts, fill_counts, counters = M3.expected_counts, M3.fill_counts, M3.counters
_stores, _model_stores = M3._stores, M3._model_stores


def apply(model, version="v0"):
    """Call `compact_apply.apply`, then wrap the model forward with the hook check."""
    global SHAPES
    assert _applied["version"] is None, "The optimizations were already applied in this process. Start a new process."
    assert version in VERSIONS, version
    info = M3.apply(model, "v0")
    SHAPES = M3.SHAPES
    _vmm.StripedHyena.forward = HK.forward_gate(_ORIG_MODEL_FORWARD, GATE, SHAPES)
    _applied["version"] = version
    info["gate"]["hooks"] = (
        "a model with forward hooks uses the original forward pass; a hook on a Hyena projection raises KitRefusedHooks"
    )
    return info


def ensure_shape(B, L):
    return M3.ensure_shape(B, L)


PROCESS_WIDE_PATCHES = M3.PROCESS_WIDE_PATCHES


def is_unpatched(model=None):
    return M3.is_unpatched(model) and _applied["version"] is None
