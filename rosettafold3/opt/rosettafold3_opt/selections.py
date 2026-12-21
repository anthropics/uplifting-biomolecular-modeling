# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""In `fast` and `big` modes, apply atom selections as written.

In `exact` mode, keep upstream's result and warn if it differs.
"""

from __future__ import annotations

import functools
import os
import re
import sys

from .swaps import Swaps

FIX = Swaps()
STATE = {"mode": None}


@functools.cache
def _say(text: str) -> None:
    sys.stderr.write(f"[rosettafold3-opt] {text}\n")


def _has_msas(one) -> bool:
    try:
        return all(chain.get("msa_path") or not chain["chain_type"].is_protein() for chain in one.chain_info.values())
    except (AttributeError, KeyError):  # A script can build its own inputs.
        return False


@FIX("rf3.utils.inference", "InferenceInputDataset.__init__")
def check_inputs(stock, self, inference_inputs):
    residues = {}
    for one in inference_inputs:
        if residues.setdefault(one.example_id, these := hash(tuple(one.atom_array.res_name.tolist()))) != these:
            raise ValueError(
                f"two different inputs are named {one.example_id} and would overwrite each other's results. Give "
                "each input a unique name."
            )
    if not os.environ.get("LOCAL_MSA_DIRS") and not all(map(_has_msas, inference_inputs)):
        _say(
            "NOTE LOCAL_MSA_DIRS (RF3's MSA folders) isn't exported, so proteins with no msa_path are folded "
            "without an MSA."
        )
    stock(self, inference_inputs)


def _asked(stock, atoms, part: str):
    """Return the atom mask for one part of a selection.

    Residue numbers are matched here because upstream may skip a selection or read 0 as all residues.
    """
    fields = part.split("/")
    if not (span := re.fullmatch(r"(-?\d+)(?:-(-?\d+))?", "".join(fields[2:3]).strip())):
        return stock(atoms, [part])
    ends, fields[2] = [int(end) for end in span.groups() if end], "*"
    return stock(atoms, ["/".join(fields)]) & (atoms.res_id >= min(ends)) & (atoms.res_id <= max(ends))


@FIX("rf3.utils.inference", "apply_atom_selection_mask")
def selected(stock, atom_array, selection_list):
    given = list(selection_list)
    made, asked = stock(atom_array, given), stock(atom_array, [x for x in given if not isinstance(x, str)])
    for part in (part.strip() for x in given if isinstance(x, str) for part in x.split(",") if part.strip()):
        asked |= (found := _asked(stock, atom_array, part))
        if not found.any():
            _say(
                f"WARNING the selection '{part}' can't be read or matches no atom in an input, so it is ignored there."
            )
    if (asked == made).all():
        return made
    if STATE["mode"] == "exact":
        _say(
            f"WARNING the original RoseTTAFold3 code skips or misreads part of the selections {given}, and exact mode "
            "does the same. Use fast or big mode to apply them as written."
        )
        return made
    _say(
        "NOTE the original RoseTTAFold3 code would skip or misread one of your selections. This "
        "mode applies it as written."
    )
    return asked


def arm(rep: dict, install_watch) -> None:
    STATE["mode"] = rep["mode"]
    FIX.watch(rep, install_watch)
