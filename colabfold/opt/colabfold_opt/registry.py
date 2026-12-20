"""Registry of the ColabFold kit's optimizations, with checks for which are applied."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import modes as _modes


@dataclass(frozen=True)
class Lever:
    name: str
    kit_file: str
    cls: str  # Category, such as `forward` or `datapath`.
    in_mode: bool  # False if enabled only by its own environment variable.
    probe: Tuple
    deployment: bool = False  # Deployment setting with no numerical effect.
    impl: str = "af2_pallas_flash"  # Module that implements the optimization.
    origin: str = "kit"  # kit | core (opt_core)
    strategy: str = ""  # Strategy id shown in status lines (see opt_core/STRATEGIES.json).


LEVERS: Dict[str, Lever] = {
    _modes.HOST_LEVER: Lever(
        _modes.HOST_LEVER,
        "colabfold_opt/device_resident.py",
        "datapath",
        True,
        ("module_state", _modes.HOST_LEVER_MODULE, "enabled"),
        impl=_modes.HOST_LEVER_MODULE,
        origin="kit",
        strategy="F6.host_sync_elimination",
    ),
    _modes.SUBBATCH_LEVER: Lever(
        _modes.SUBBATCH_LEVER,
        "colabfold_opt/subbatch.py",
        "forward",
        True,
        ("module_state", _modes.SUBBATCH_LEVER_MODULE, "enabled"),
        impl="opt_core.jax_design.subbatch_policy",
        origin="core",
        strategy="F7.jax_subbatch",
    ),
    _modes.TRIMUL_LEVER: Lever(
        _modes.TRIMUL_LEVER,
        "colabfold_opt/trimul_pallas.py",
        "forward",
        True,
        ("module_state", _modes.TRIMUL_LEVER_MODULE, "enabled"),
        impl="opt_core.kernels.pallas.serve:triangle_multiplication",
        origin="core",
        strategy="F2.trimul",
    ),
    _modes.LEVER: Lever(
        _modes.LEVER,
        "af2_pallas_flash/af2_pallas_attn.py",
        "forward",
        True,
        ("state", "enabled"),
        impl="opt_core.kernels.pallas",
        origin="core",
        strategy="F1.flash_triatt",
    ),
    "AF_PALLAS_ATTN_ALL": Lever(
        "AF_PALLAS_ATTN_ALL",
        "af2_pallas_flash/af2_pallas_attn.py",
        "forward",
        False,
        ("env", "AF_PALLAS_ATTN_ALL", "1"),
    ),
    "AF_PALLAS_ATTN_PRECISE_BWD": Lever(
        "AF_PALLAS_ATTN_PRECISE_BWD",
        "opt_core/kernels/pallas_attn/af2_flash_pallas.py",
        "forward",
        False,
        ("env", "AF_PALLAS_ATTN_PRECISE_BWD", "1"),
    ),
    "AF_PALLAS_ATTN_DBIAS_F32": Lever(
        "AF_PALLAS_ATTN_DBIAS_F32",
        "opt_core/kernels/pallas_attn/af2_flash_pallas.py",
        "forward",
        False,
        ("env", "AF_PALLAS_ATTN_DBIAS_F32", "1"),
    ),
    "AF_PALLAS_ATTN_BWD_BATCH_CHUNK": Lever(
        "AF_PALLAS_ATTN_BWD_BATCH_CHUNK",
        "opt_core/kernels/pallas_attn/af2_flash_pallas.py",
        "forward",
        False,
        ("env", "AF_PALLAS_ATTN_BWD_BATCH_CHUNK", "<n>"),
    ),
}

LEVERS[_modes.MSA_LEVER] = Lever(
    _modes.MSA_LEVER,
    "colabfold_opt/msa_attn.py",
    "forward",
    True,
    ("module_state", _modes.MSA_LEVER_MODULE, "enabled"),
    impl="opt_core.kernels.pallas:attention",
    origin="core",
    strategy="F5.flash_attn_dense",
)
LEVERS[_modes.TRIATTN_LEVER] = Lever(
    _modes.TRIATTN_LEVER,
    "colabfold_opt/triattn_xla.py",
    "forward",
    True,
    ("module_state", _modes.TRIATTN_LEVER_MODULE, "enabled"),
    impl="opt_core.kernels.triattn_xla",
    origin="core",
    strategy="F1.flash_triatt",
)
LEVERS[_modes.COL_LEVER] = Lever(
    _modes.COL_LEVER,
    "colabfold_opt/msa_col_cudnn.py",
    "forward",
    True,
    ("module_state", _modes.COL_LEVER_MODULE, "enabled"),
    impl="opt_core.kernels.pallas:attention",
    origin="core",
    strategy="F5.sdpa_cudnn",
)
LEVERS[_modes.TEMPL_LEVER] = Lever(
    _modes.TEMPL_LEVER,
    "colabfold_opt/templ_dedup.py",
    "forward",
    True,
    ("module_state", _modes.TEMPL_LEVER_MODULE, "enabled"),
    impl=_modes.TEMPL_LEVER_MODULE,
    origin="kit",
    strategy="LOCAL.colabfold.template_dedup",
)
LEVERS[_modes.TRANSITION_LEVER] = Lever(
    _modes.TRANSITION_LEVER,
    "colabfold_opt/transition.py",
    "forward",
    True,
    ("module_state", _modes.TRANSITION_LEVER_MODULE, "enabled"),
    impl="opt_core.kernels.pallas.serve:transition",
    origin="core",
    strategy="LOCAL.fused_transition",
)
LEVERS[_modes.TP_LEVER] = Lever(
    _modes.TP_LEVER,
    "colabfold_opt/big.py",
    "forward",
    True,
    ("module_state", _modes.TP_LEVER_MODULE, "enabled"),
    impl="opt_core.mem.rowpair_jax",
    origin="core",
    strategy="F7.tensor_parallel",
)
LEVERS["XLA_CACHE"] = Lever(
    "XLA_CACHE",
    "colabfold_opt/xla_cache.py",
    "serving",
    False,
    ("module_state", "colabfold_opt.xla_cache", "enabled"),
    deployment=True,
    impl="opt_core.capture.xla_cache",
    origin="core",
    strategy="F3.jit_cache_keyed",
)
IN_MODE: Tuple[str, ...] = tuple(n for n, lv in LEVERS.items() if lv.in_mode)
DEPLOYMENT: Tuple[str, ...] = tuple(n for n, lv in LEVERS.items() if lv.deployment)
NOT_WIRED: Tuple[str, ...] = tuple(n for n, lv in LEVERS.items() if not lv.in_mode and not lv.deployment)
REFUSED_SWITCHES: Dict[str, str] = {  # Environment variables that are rejected if set, with the reason.
    "AF_PALLAS_ATTN_ALL": (
        "it would run MSA column and template attention on a kernel that is inaccurate with very few sequences or "
        "templates. Unset the variable"
    ),
}
# Markers left by the optimizations' patches.
PATCH_MARKER = ("class_attr", "alphafold.model.modules", "Attention", "_pallas_patched")
HOST_MARKER = ("class_attr", "alphafold.model.model", "RunModel", "_device_resident")
SUBBATCH_MARKER = ("class_attr", "alphafold.model.config", "model_config", "_colabfold_opt_subbatch")
TRIMUL_MARKER = ("class_attr", "alphafold.model.modules", "TriangleMultiplication", "_trimul_pallas")
MSA_MARKER = ("class_attr", "alphafold.model.modules", "Attention", "_pallas_msa")
TRIATTN_MARKER = ("class_attr", "alphafold.model.modules", "Attention", "_pallas_word")
COL_MARKER = ("class_attr", "alphafold.model.modules", "Attention", "_msa_col_cudnn")
TEMPL_MARKER = ("class_attr", "alphafold.model.modules_multimer", "TemplateEmbedding", "_templ_dedup")
TRANSITION_MARKER = ("class_attr", "alphafold.model.modules", "Transition", "_transition_served")
TP_MARKER = ("module_state", _modes.TP_LEVER_MODULE, "enabled")
MARKERS = {
    _modes.LEVER: PATCH_MARKER,
    _modes.HOST_LEVER: HOST_MARKER,
    _modes.SUBBATCH_LEVER: SUBBATCH_MARKER,
    _modes.TRIMUL_LEVER: TRIMUL_MARKER,
    _modes.MSA_LEVER: MSA_MARKER,
    _modes.TRIATTN_LEVER: TRIATTN_MARKER,
    _modes.COL_LEVER: COL_MARKER,
    _modes.TEMPL_LEVER: TEMPL_MARKER,
    _modes.TRANSITION_LEVER: TRANSITION_MARKER,
    _modes.TP_LEVER: TP_MARKER,
}

# Attention calls that the `af2_pallas_attn` patch is expected to leave to upstream code.
FALLBACK_CLASSES: Tuple[str, ...] = (
    "MSA column and template attention, which have no pair bias",
    "extra MSA row attention, which has fewer than 16 channels per head",
)
FALLBACK_MAX_SHARE = 0.30  # Warn if more than this fraction of attention calls fall back.
# Fallback reasons that are by design.
STEP_ASIDE_RULES: Tuple[str, ...] = (
    "below_keys_rule", "below_size_rule", "cell", "monomer_route", "template_disabled", "dropout_enabled",
    "no_cell_family", "stock_by_name", "cell_stock", "no_cell",
)


def _probe(p: Tuple, kit_module) -> Optional[bool]:
    kind = p[0]
    if kind == "state":
        st = getattr(kit_module, "_STATE", None) if kit_module is not None else None
        return bool(st.get(p[1])) if isinstance(st, dict) else None
    if kind == "class_attr":
        m = sys.modules.get(p[1])
        if m is None:
            return None
        return bool(getattr(getattr(m, p[2], None), p[3], False))
    if kind == "env":
        return os.environ.get(p[1], "0") not in ("", "0")
    if kind == "module_state":
        m = sys.modules.get(p[1])
        st = getattr(m, "_STATE", None) if m is not None else None
        return bool(st.get(p[2])) if isinstance(st, dict) else None
    raise ValueError(f"unknown probe {p!r}")


def applied(kit_module=None) -> Dict[str, Optional[bool]]:
    """Return whether each optimization is applied, or None if it can't be determined."""
    if kit_module is None:
        kit_module = sys.modules.get(_modes.KIT_MODULE)
    return {n: _probe(lv.probe, kit_module) for n, lv in LEVERS.items()}


def applied_in_mode(kit_module=None) -> List[str]:
    """Return the optimizations in `IN_MODE` that are applied."""
    a = applied(kit_module)
    return [n for n in IN_MODE if a.get(n)]


def patch_marker_present() -> Optional[bool]:
    """Check for the marker on the patched Attention class, if its module is imported."""
    return _probe(PATCH_MARKER, None)


def marker_present(lever: str) -> Optional[bool]:
    """Return whether `lever`'s patch marker is present, or None if its module isn't imported."""
    return _probe(MARKERS[lever], None)
