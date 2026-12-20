"""Registry of the ColabDesign kit's optimizations, in install order.

Each entry's numerics class is `exact` (bit-identical to upstream), `precision` (same math,
different rounding) or `approx` (approximated math). An entry may supersede another at the same call
site, and disabling it in a mode restores the one it replaced.
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Tuple

from .names import (
    LEVER_TRIATT,
    LEVER_OPM_FOLD,
    LEVER_LN,
    LEVER_PROJ,
    LEVER_TRIMUL,
    LEVER_COMPILECACHE,
    LEVER_LOWERCACHE,
    LEVER_HOIST_PREV,
    LEVER_PARCOMPILE,
    LEVER_NOSUB,
    LEVER_NOSUB_FN,
    LEVER_PALLAS,
    LEVER_TXLA,
    LEVER_TRANSITION,
)

NUMERICS = ("exact", "precision", "approx")


class Lever(NamedTuple):
    id: str
    what: str  # What the optimization changes.
    applied_by: str  # Description of where it is implemented.
    evidence: str  # Words that identify its log line.
    requires: str
    numerics: str  # One of NUMERICS. Determines which modes include the optimization.
    module: str  # Module that installs it.
    line_name: str  # The `name=` value in its log line.
    supersedes: Tuple[str, ...] = ()  # Optimizations this one replaces at the same call site.


LEVERS: Dict[str, Lever] = {
    LEVER_COMPILECACHE: Lever(
        LEVER_COMPILECACHE,
        "Keeps the design step's compiled programs in JAX's persistent compilation cache.",
        "compilecache_jax.py",
        "LEVER name=compilecache",
        "A writable cache directory, and a GPU unless JAX_COMPILATION_CACHE_DIR is set.",
        "exact",
        "colabdesign_opt.compilecache_jax",
        LEVER_COMPILECACHE,
    ),
    LEVER_LOWERCACHE: Lever(
        LEVER_LOWERCACHE,
        "Stores the compiled programs, so that later model builds skip lowering and compiling.",
        "lowercache.py",
        "LEVER name=lowercache",
        "A writable cache directory, and a GPU unless JAX_COMPILATION_CACHE_DIR is set.",
        "exact",
        "colabdesign_opt.lowercache",
        LEVER_LOWERCACHE,
    ),
    LEVER_PARCOMPILE: Lever(
        LEVER_PARCOMPILE,
        "Has XLA compile GPU kernels on several threads.",
        "launchpad_parcompile.py",
        "LEVER name=parcompile",
        "A JAX backend that hasn't started yet, and an nvlink that matches XLA's ptxas.",
        "exact",
        "colabdesign_opt.launchpad_parcompile",
        LEVER_PARCOMPILE,
    ),
    LEVER_HOIST_PREV: Lever(
        LEVER_HOIST_PREV,
        "Keeps recycled features on the GPU between design steps. It repeats ColabDesign's `run` "
        "and `_recycle` (colabdesign/af/design.py:80-133, :147-206), with changes.",
        "hoist_prev.py",
        "LEVER name=hoist_prev",
        "The pinned version of ColabDesign, one model per step, and spare GPU memory.",
        "exact",
        "colabdesign_opt.hoist_prev",
        LEVER_HOIST_PREV,
    ),
    LEVER_NOSUB: Lever(
        LEVER_NOSUB,
        "Runs the gradient program without upstream's sub-batch chunking.",
        "nosub.py",
        "LEVER name=nosub",
        "The pinned version of ColabDesign, and enough GPU memory if `triatt` can't run.",
        "precision",
        "colabdesign_opt.nosub",
        LEVER_NOSUB,
    ),
    LEVER_NOSUB_FN: Lever(
        LEVER_NOSUB_FN,
        "Runs the forward-only program without upstream's sub-batch chunking.",
        "nosub_fn.py",
        "LEVER name=nosub_fn",
        "The pinned version of ColabDesign, and enough GPU memory if `triatt` can't run.",
        "precision",
        "colabdesign_opt.nosub_fn",
        LEVER_NOSUB_FN,
    ),
    LEVER_TRIMUL: Lever(
        LEVER_TRIMUL,
        "Runs triangle multiplication and its gradient in fused Pallas kernels.",
        "kernels/trimul_fused.py",
        "LEVER name=trimul_pallas",
        "A GPU and JAX version for which opt_core selects it.",
        "precision",
        "colabdesign_opt.kernels.trimul_fused",
        "trimul_pallas",
    ),
    LEVER_PALLAS: Lever(
        LEVER_PALLAS,
        "Runs attention and its gradient in Pallas flash-attention kernels.",
        "pallas.py",
        "LEVER name=F1.pallas_attn",
        "JAX 0.5 or newer (0.6.2 on a B300) and a GPU of compute capability 8.0 or higher.",
        "precision",
        "colabdesign_opt.pallas",
        "F1.pallas_attn",
    ),
    LEVER_TRIATT: Lever(
        LEVER_TRIATT,
        "Runs attention in kernels written for AlphaFold 2's shapes, in place of `pallas`.",
        "kernels/triatt_lever.py",
        "LEVER name=triatt",
        "A GPU and JAX version for which opt_core selects it.",
        "precision",
        "colabdesign_opt.kernels.triatt_lever",
        LEVER_TRIATT,
        supersedes=(LEVER_PALLAS,),
    ),
    LEVER_OPM_FOLD: Lever(
        LEVER_OPM_FOLD,
        "Reorders the outer product mean so that the full outer product isn't formed.",
        "kernels/layers_opm.py",
        "LEVER name=opm_fold",
        "A GPU and JAX version for which opt_core selects it.",
        "precision",
        "colabdesign_opt.kernels.layers_opm",
        "opm_fold",
    ),
    LEVER_LN: Lever(
        LEVER_LN,
        "Runs most LayerNorms and their gradients in Pallas kernels.",
        "kernels/layers_ln.py",
        "LEVER name=ln",
        "A GPU and JAX version for which opt_core selects it.",
        "precision",
        "colabdesign_opt.kernels.layers_ln",
        "ln",
    ),
    LEVER_PROJ: Lever(
        LEVER_PROJ,
        "Merges attention's query, key, value and gate projections into one or two matmuls.",
        "kernels/proj_attn.py",
        "LEVER name=proj",
        "`triatt` or `pallas`.",
        "precision",
        "colabdesign_opt.kernels.proj_attn",
        "proj",
    ),
    LEVER_TRANSITION: Lever(
        LEVER_TRANSITION,
        "Runs transition layers in fused Pallas kernels, where opt_core selects one.",
        "kernels/layers_transition.py",
        "LEVER name=transition",
        "A GPU and JAX version for which opt_core selects it.",
        "precision",
        "colabdesign_opt.kernels.layers_transition",
        LEVER_TRANSITION,
    ),
    LEVER_TXLA: Lever(
        LEVER_TXLA,
        "Runs forward-only attention calls in opt_core's prebuilt triangle-attention kernels.",
        "txla.py",
        "LEVER name=txla",
        "`triatt`, and a GPU of compute capability 8.x or 9.0.",
        "precision",
        "colabdesign_opt.txla",
        LEVER_TXLA,
    ),
}

ORDER: Tuple[str, ...] = tuple(LEVERS)  # Registry order, which is also install order.
assert all(
    l.numerics in NUMERICS and l.module and l.line_name and l.id == k and set(l.supersedes) <= set(LEVERS) - {k}
    for k, l in LEVERS.items()
)
# A superseded optimization must not supersede another, since `mode_set` makes one pass.
assert not any(LEVERS[x].supersedes for l in LEVERS.values() for x in l.supersedes)


def replaced_by(lever: str, among: Tuple[str, ...] = None) -> Tuple[str, ...]:
    """Return the optimizations in `among` that supersede `lever`."""
    among = tuple(LEVERS) if among is None else among
    return tuple(k for k in among if lever in LEVERS[k].supersedes)


def mode_set(candidates: Tuple[str, ...]) -> Tuple[str, ...]:
    """Return a mode's optimizations: the candidates minus any that another candidate supersedes."""
    cands = tuple(k for k in LEVERS if k in candidates)
    return tuple(k for k in cands if not replaced_by(k, cands))


def levers_of_numerics(word: str) -> Tuple[str, ...]:
    """Return the optimizations of numerics class `word`, in registry order."""
    if word not in NUMERICS:
        raise ValueError(f"numerics word {word!r} is not one of {NUMERICS}")
    return tuple(k for k, l in LEVERS.items() if l.numerics == word)


def line_names() -> Dict[str, str]:
    """Map each optimization id to the name in its log line."""
    return {k: l.line_name for k, l in LEVERS.items()}
