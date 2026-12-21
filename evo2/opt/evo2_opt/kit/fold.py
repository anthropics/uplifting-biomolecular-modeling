"""Thin wrapper around `c2r_apply` for the `torch-conv` code path."""

from __future__ import annotations

from evo2_opt.kit import c2r_apply as M8

M2, MF, LG, K7, M3, M4 = M8.M2, M8.MF, M8.LG, M8.K7, M8.M3, M8.M4
CTR = M8.CTR
VERSIONS = M8.VERSIONS
GATE = M8.GATE
BASE_KIT = "v40_full_8"
_installed = M8._installed
N_HCL, N_HCM = M8.N_HCL, M8.N_HCM
PROCESS_WIDE_PATCHES = M8.PROCESS_WIDE_PATCHES
counters = M8.counters


def expected_counts(version="v0"):
    return M8.expected_counts(version)


def apply(model, version="v0"):
    info = M8.apply(model, version)
    info["base_kit"] = BASE_KIT
    return info


def ensure_shape(B, L):
    return M8.ensure_shape(B, L)


def is_unpatched(model=None):
    return M8.is_unpatched(model)
