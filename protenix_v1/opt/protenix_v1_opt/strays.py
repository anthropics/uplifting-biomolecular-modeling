# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Repair atoms predicted far from their bonded partners before writing the CIF.

Modes `fast` and `big` apply this repair, so their written coordinates can differ from upstream's.
"""

import functools

import torch
from opt_core import stray_atoms

from . import report


def mending(theirs):
    say_once = functools.cache(report.log)

    @functools.wraps(theirs)
    def save_structure_cif(atom_array, pred_coordinate, *words, **named):
        if hasattr(a := atom_array, "ref_space_uid") and a.bonds is not None and pred_coordinate.isfinite().all():
            mended, done = stray_atoms.repair(
                pred_coordinate.cpu().numpy(), a.bonds.as_array(), a.ref_space_uid, a.ref_pos, a.ref_mask, a.element
            )
            pred_coordinate = torch.from_numpy(mended)
            if done["rebuilt"]:
                say_once(
                    f"{report.PREFIX} NOTE moved some misplaced atoms back to their bonded positions. Confidence "
                    "scores were computed before this correction"
                )
        return theirs(atom_array, pred_coordinate, *words, **named)

    return save_structure_cif
