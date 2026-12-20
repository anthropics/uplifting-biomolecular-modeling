# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about constraints that may not apply as written."""

import itertools
import sys

from . import report


def _warn(name, text):
    report.say(f"{report.PREFIX} WARNING: In {name}, the constraints may not apply as written. {text}")


def check_rows(designed, table) -> None:
    if (
        table is not None
        and f"{__package__}.cli" not in sys.modules  # The design command has its own warning.
        and (missing := sorted(name for name in set(designed) if name not in table.index))
    ):
        report.say(
            f"{report.PREFIX} WARNING: The constraints had no row for {len(missing)} of the {len(set(designed))} "
            f"inputs, so those were designed without constraints. The first missing pdb_key is {missing[0]!r}. For "
            "ensembles, build the table with make_ensemble_constraints()."
            + " The pdb_key values were read as numbers, so they cannot match a file name. Read them as "
            "strings, or rename the files." * (table.index.dtype.kind in "iuf")
        )


def check_terms(batch, b, column, terms, found) -> None:
    if (b == 0 or "tied_sampling_ids" not in batch) and (
        len(found) != len(terms) or not all(term[1:].isdigit() for term in terms)
    ):
        _warn(
            batch["example_id"][b],
            f"Each entry in {column} must refer to one residue that is in the structure, e.g. A10:G,A11:G.",
        )


def check_batch(batch, sampling_inputs, edge_idx) -> None:
    names, fixed = batch["example_id"], batch["seq_cond_mask_potts"].bool()
    restricted, allowed = sampling_inputs.get("pos_restrict_aatype") or (None, None)
    for name in () if restricted is None else itertools.compress(names, (fixed & restricted.to(fixed)).any(1).tolist()):
        _warn(name, "Remove the fixed residues from pos_restrict_aatype.")
    for b, (name, groups) in enumerate(
        zip(names, () if (ties := sampling_inputs.get("symmetry_pos")) is None else ties)
    ):
        if not (pairs := [(int(group[0]), int(other)) for group in groups for other in group[1:]]):
            continue
        (first, later), fixed_to = map(list, zip(*pairs)), batch["restype"][b].argmax(-1).masked_fill(~fixed[b], -1)
        # Residue tying assumes that column j of a square `edge_idx` is residue j.
        if edge_idx.shape[1] == edge_idx.shape[2] and edge_idx[b, :, 0].any():
            _warn(
                name,
                "To use symmetry_pos on a structure of 48 residues or fewer, use --variant "
                "ensemble32 --max_num_conformers 1.",
            )
        if (fixed_to[first] != fixed_to[later]).any():
            _warn(name, "In each symmetry_pos group, fix all positions to the same amino acid or fix none of them.")
        if allowed is not None and (allowed[b, first] > allowed[b, later]).any():
            _warn(name, "In pos_restrict_aatype, put the restriction for a symmetry_pos group on its first residue.")
        if len(set(later) - set(first)) < len(later):
            _warn(name, "List each residue only once in symmetry_pos.")
