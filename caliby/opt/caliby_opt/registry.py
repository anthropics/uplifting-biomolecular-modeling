"""Caliby kit optimizations, keyed by environment variable.

`gates` lists expected reasons for skipping an optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from . import stack

CLASS_FORWARD, CLASS_DATAPATH = "forward", "datapath"
GATE_SYMMETRY_DENSE_J = "symmetry_dense_J"  # Batches with symmetry-tied positions use upstream's dense Potts couplings.


@dataclass(frozen=True)
class Lever:
    name: str  # Environment variable name.
    kit: str  # Kit directory under opt/forward.
    patch: str
    label: str
    file: str  # Upstream file that the patch modifies.
    cls: str
    variants: Tuple[str, ...]
    gates: Tuple[str, ...] = ()


ALL = ("single", "ensemble32")
ENS = ("ensemble32",)

LEVERS: Dict[str, Lever] = {
    "CALIBY_FAST_SAMPLER": Lever(
        "CALIBY_FAST_SAMPLER",
        stack.KIT_FAST_INFERENCE,
        "0002",
        "fast sampler (levels 1, 2)",
        "caliby/model/seq_denoiser/denoisers/seq_design/potts.py",
        CLASS_FORWARD,
        ALL,
        ("other_sampler", "own_penalty", "other_allocator"),
    ),
    "CALIBY_FAST_POTTS_PARAMS": Lever(
        "CALIBY_FAST_POTTS_PARAMS",
        stack.KIT_FAST_INFERENCE,
        "0003",
        "GPU-side Potts parameters (levels P1, P2)",
        "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py",
        CLASS_FORWARD,
        ALL,
        (GATE_SYMMETRY_DENSE_J, "other_sampler", "own_sampler", "large_ensemble"),
    ),
    "CALIBY_X_SPARSE_EXACT": Lever(
        "CALIBY_X_SPARSE_EXACT", stack.KIT_ADDON, "X001", "exact sparse energy",
        "caliby/model/seq_denoiser/denoisers/seq_design/potts.py", CLASS_FORWARD, ALL, ("large_batch",),
    ),
    "CALIBY_X_LCP": Lever(
        "CALIBY_X_LCP",
        stack.KIT_ADDON,
        "X004",
        "fused LCP kernel (Triton)",
        "chroma/layers/complexity.py",
        CLASS_FORWARD,
        ALL,
        ("own_entropy",),
    ),
    "CALIBY_X_CLEAN": Lever(
        "CALIBY_X_CLEAN", stack.KIT_ADDON, "X002", "parallel structure cleaning", "caliby/api.py", CLASS_DATAPATH, ALL
    ),
    "CALIBY_X_BG_CIF": Lever(
        "CALIBY_X_BG_CIF", stack.KIT_ADDON, "X003", "background CIF writer",
        "caliby/eval/eval_utils/seq_des_utils.py", CLASS_DATAPATH, ALL, ("own_writer", "no_workers"),
    ),
    "CALIBY_X_CIF_WORKERS": Lever(
        "CALIBY_X_CIF_WORKERS",
        stack.KIT_ADDON,
        "X003",
        "parallel background CIF writers",
        "caliby/eval/eval_utils/seq_des_utils.py",
        CLASS_DATAPATH,
        ALL,
    ),
    "CALIBY_X_MULTISEQ": Lever(
        "CALIBY_X_MULTISEQ", stack.KIT_ADDON, "X001", "concurrent multi-sequence sampling",
        "caliby/model/seq_denoiser/denoisers/seq_design/potts.py", CLASS_FORWARD, ALL, ("own_sampler",),
    ),
    "CALIBY_X_TIED_DET": Lever(
        "CALIBY_X_TIED_DET",
        stack.KIT_ADDON,
        "X006",
        "deterministic tied aggregation",
        "caliby/model/seq_denoiser/denoisers/atom_mpnn_denoiser.py",
        CLASS_FORWARD,
        ENS,
    ),
    "CALIBY_X_ENS_WORKERS": Lever(
        "CALIBY_X_ENS_WORKERS", stack.KIT_ADDON, "X007", "parallel conformer featurisation",
        "caliby/eval/eval_utils/inference_dataloader.py", CLASS_DATAPATH, ENS, ("own_reader",),
    ),
    "CALIBY_X_PP_CACHE": Lever(
        "CALIBY_X_PP_CACHE", stack.KIT_ADDON, "X002", "Protpardelle-1c model cache",
        "caliby/api.py", CLASS_FORWARD, ENS, ("own_loader",),
    ),
    "CALIBY_X_PP_NOSYNC": Lever(
        "CALIBY_X_PP_NOSYNC",
        stack.KIT_ADDON,
        "X008",
        "Protpardelle-1c no-sync denoise loop",
        "protpardelle/core/models.py",
        CLASS_FORWARD,
        ENS,
    ),
    "CALIBY_X_PP_FASTPDB": Lever(
        "CALIBY_X_PP_FASTPDB",
        stack.KIT_ADDON,
        "X009",
        "Protpardelle-1c fast PDB writer",
        "protpardelle/data/pdb_io.py",
        CLASS_DATAPATH,
        ENS,
        ("own_pdb_line",),
    ),
}


def for_variant(variant: str) -> Dict[str, Lever]:
    return {k: v for k, v in LEVERS.items() if variant in v.variants}


def classes(names) -> Dict[str, str]:
    return {n: LEVERS[n].cls for n in names if n in LEVERS}


def declared_gates() -> Dict[str, Tuple[str, ...]]:
    return {n: lv.gates for n, lv in LEVERS.items() if lv.gates}
