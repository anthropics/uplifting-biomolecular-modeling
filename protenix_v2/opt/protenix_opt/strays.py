# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Repair atoms predicted far from their bonded partners before writing CIFs.

Modes `fast` and `big` use this, so their coordinates can differ from upstream's.
"""

import functools
import sys

import torch
from opt_core import stray_atoms

from . import report

guided = False  # Skip the repair under diffusion guidance, which already constrains the geometry.


def mending(theirs):
    unsaid = [True]

    @functools.wraps(theirs)
    def save_structure_cif(atom_array, pred_coordinate, *words, **named):
        if (
            not guided
            and hasattr(a := atom_array, "ref_space_uid")
            and a.bonds is not None
            and pred_coordinate.isfinite().all()
        ):
            mended, done = stray_atoms.repair(
                pred_coordinate.cpu().numpy(), a.bonds.as_array(), a.ref_space_uid, a.ref_pos, a.ref_mask, a.element
            )
            pred_coordinate = torch.from_numpy(mended)
            if done["rebuilt"] and unsaid and unsaid.pop():
                print(
                    f"{report.PREFIX} NOTE moved some misplaced atoms back to their bonded positions. Confidence scores were "
                    "computed before this correction",
                    file=sys.stderr,
                )
        return theirs(atom_array, pred_coordinate, *words, **named)

    return save_structure_cif


def install(inference) -> None:
    dumper, init_dumper = sys.modules["runner.dumper"], inference.InferenceRunner.init_dumper

    @functools.wraps(init_dumper)
    def note_guidance(self, *words, **named):
        global guided
        guided = self.configs.sample_diffusion.guidance.enable
        return init_dumper(self, *words, **named)

    dumper.save_structure_cif, inference.InferenceRunner.init_dumper = mending(dumper.save_structure_cif), note_guidance
