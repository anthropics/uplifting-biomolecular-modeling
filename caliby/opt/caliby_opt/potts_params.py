"""Decide whether the Potts decoder keeps sparse couplings J or uses upstream's dense J."""

import os
from typing import Sequence

from .registry import GATE_SYMMETRY_DENSE_J

SWITCH = "CALIBY_FAST_POTTS_PARAMS"
SPARSE_EXACT_SWITCH = "CALIBY_X_SPARSE_EXACT"


def group_counts(symmetry_pos: Sequence) -> list:
    return [0 if groups is None else len(groups) for groups in symmetry_pos]


def keep_sparse(level: int, symmetry_pos: Sequence) -> bool:
    """Return True to keep sparse J, which needs level >= 2 and no symmetry groups."""
    if level < 2:
        return False
    counts = group_counts(symmetry_pos)
    if not any(counts):
        return True
    from . import report

    evidence = {
        "structures": f"{sum(1 for n in counts if n)}/{len(counts)}",
        "groups": sum(counts),
        "J": "dense",
        "arithmetic": "stock",
    }
    if (os.environ.get(SPARSE_EXACT_SWITCH) or "0").strip() not in ("", "0"):
        evidence["idle"] = SPARSE_EXACT_SWITCH
    report.note_gate(SWITCH, GATE_SYMMETRY_DENSE_J, **evidence)
    if os.environ.get("MODEL_OPT_VERBOSE") != "1" and report.tally()["gates"][SWITCH]["symmetry_dense_J"] == 1:
        report.say(
            f"{report.PREFIX} NOTE: Some batches with symmetry_pos use the original Caliby's dense couplings, which "
            "are slower and need more memory."
        )
    return False


def level_for_call(level: int, sampling_inputs, *readers) -> int:
    """Return `level`, or 0 to fall back to upstream for this call.

    `readers` are the functions that read J. A user-replaced reader may expect dense J.
    """
    from .fast_sampler import is_patched
    from .script_patches import gated, is_shipped

    # `symmetry_pos` is a list whenever a constraints file is given.
    cfg = sampling_inputs.get("potts_sampling_cfg", {}) if sampling_inputs.get("symmetry_pos") is not None else {}
    other = cfg.get("potts_proposal", "dlmc") != "dlmc" or cfg.get("rejection_step", False)
    if level and (gated(SWITCH, "other_sampler" if other else None) or is_patched(SWITCH)):
        return 0
    return 0 if level and gated(SWITCH, "own_sampler" if cfg and not all(map(is_shipped, readers)) else None) else level


def large_ensemble(batch, at_a_time: int, network) -> bool:
    """Check if all conformers' couplings plus working tensors would exceed 95% of free GPU memory."""
    from .fast_sampler import free_memory
    from .script_patches import gated

    conformers, length = batch["restype"].shape[:2]
    # Floats per residue for the network pass, then for two copies of each ensemble's summed dense couplings.
    widest = max(p.shape[-1] for p in network.parameters() if p.dim())
    in_network = 48 * (7000 + 3 * widest) * min(at_a_time, conformers)
    in_sums = 22 * 22 * 2 * length * len(batch["tied_sampling_ids"].unique())
    wanted = 4 * length * (22 * 22 * 48 * conformers + max(in_network, in_sums))
    return gated(SWITCH, "large_ensemble" if wanted > 0.95 * free_memory(batch["restype"].device) else None)
