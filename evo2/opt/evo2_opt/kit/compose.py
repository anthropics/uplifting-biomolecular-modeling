"""Apply the base optimizations, then the GEMM optimizations."""

from __future__ import annotations

import torch

from evo2_opt.kit import gemm as AG
from evo2_opt.kit import multidev as M40
from evo2_opt.kit import gemm_apply as LG

CTR = M40.CTR
K7 = M40.K7
BASE = "v5"
GEMM_RUNG = "r5"
GEMM_LEVERS = tuple(AG.RUNGS[GEMM_RUNG])
VERSIONS = {"v0": list(M40.VERSIONS[BASE]) + list(GEMM_LEVERS)}
N_HYENA = AG.N_HYENA
_applied = {"version": None}


def expected_counts(version):
    """Return expected counters for each forward after the first."""
    assert version in VERSIONS, version
    mine, theirs = M40.expected_counts(BASE), AG.expected_counts_static(GEMM_LEVERS)
    assert not set(mine) & set(theirs), set(mine) & set(theirs)
    return {**mine, **theirs}


def fill_counts(version):
    """Return expected counters for the first, cache-filling forward."""
    exp = expected_counts(version)
    if "w1_weight_cache_hit" in exp:
        exp = {**{k: v for k, v in exp.items() if k != "w1_weight_cache_hit"}, "w1_weight_cache_fill": N_HYENA}
    return exp


def counters() -> dict:
    return LG.counters()


def apply(model, version="v0"):
    assert _applied["version"] is None, "The optimizations were already applied in this process. Start a new process."
    assert version in VERSIONS, version
    assert LG.is_unpatched(model), (
        "Cannot apply the optimizations, because vortex or Transformer Engine was already patched, FP8 weights are "
        "already cached, or config.interleave is not True"
    )
    info = M40.apply(model, BASE)  # Apply the base optimizations first, while the model is unmodified.
    ginfo = LG.apply(model, GEMM_LEVERS)
    assert tuple(ginfo["levers"]) == GEMM_LEVERS, ginfo
    _applied["version"] = version
    LG.reset_counters()
    info["gemm"] = ginfo
    info["version"] = version
    info["levers"] = list(VERSIONS[version])
    info["apply_order"] = ["v40:" + BASE, "v40_gemm_1:" + GEMM_RUNG]
    return info


PROCESS_WIDE_PATCHES = M40.PROCESS_WIDE_PATCHES + LG.PROCESS_WIDE_PATCHES


def is_unpatched(model=None):
    return M40.is_unpatched() and LG.is_unpatched(model) and _applied["version"] is None
