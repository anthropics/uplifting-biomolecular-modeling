# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fix Caliby's atom maps for UNK residues in `fast` mode, and warn on insertion codes."""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable
from pathlib import Path

from .stack import TAG

ID = "unk_atom_map"
MODULE, METHOD = "caliby.data.transform.encoding", "EncodeAtomArrayWithMapping.forward"


def fix_unk_atom_map(encoded: dict, atom_array, encoding) -> int:
    """Realign the atom map for unknown residues and return their count.

    Upstream's map lists only the atoms of known residues, followed by zeros.
    """
    import numpy as np
    from atomworks.ml.utils.token import spread_token_wise

    unknown = np.isin(encoding.idx_to_token[encoded["seq"]], encoding.unknown_tokens)
    if not unknown.any():
        return 0
    passed_over = spread_token_wise(atom_array, unknown)
    column = {name: i for (_, name), i in encoding.atom_to_idx.items()}
    shifted = encoded["atom_to_within_token_map"]
    placed = np.empty_like(shifted)
    placed[~passed_over] = shifted[: (~passed_over).sum()]
    placed[passed_over] = [column[name] for name in atom_array.atom_name[passed_over]]
    encoded["atom_to_within_token_map"] = placed
    return int(unknown.sum())


def sharing_a_number(atoms) -> list[str]:
    if not (atoms.ins_code != "").any():
        return []
    alpha, first = atoms.atom_name == "CA", {}
    residues = dict.fromkeys(zip(atoms.chain_id[alpha], atoms.res_id[alpha], atoms.ins_code[alpha]))
    return [
        f"{number}{code or first[chain, number]}"
        for chain, number, code in residues
        if first.setdefault((chain, number), code) != code
    ]


def install(say: Callable[[str], None], fix: bool = True) -> None:
    from opt_core.autoload import patch_attr_at_import

    def fixed(as_shipped):
        def forward(self, data):
            data = as_shipped(self, data)
            if not fix and "UNK" in data["atom_array"].res_name:
                say(
                    f"WARNING: {data.get('example_id')} has a residue named UNK, which shifts the atoms that the "
                    "model sees for later residues. Use fast mode, which corrects this."
                )
            if fix and (unknown := fix_unk_atom_map(data["encoded"], data["atom_array"], self.encoding)):
                say(
                    f"NOTE: {data.get('example_id')} has {unknown} unknown (UNK) residue(s), which would shift the "
                    "atoms that the model sees for later residues. Fast mode corrects this, so its results differ "
                    "from the original Caliby's."
                )
            return data

        return forward

    def warning(as_shipped):
        @functools.wraps(as_shipped)
        def parse_atom_array(atom_array_or_stack, *args, **kwargs):
            if shared := sharing_a_number(atom_array_or_stack):
                # atomworks doesn't pass the filename here.
                name = sys._getframe(1).f_locals.get("filename", "an input")
                say(
                    f"WARNING: {name} has insertion codes, such as {shared[0]}. Caliby keeps only one residue of each "
                    f"number, so the results will lack at least {len(shared)} of its residues. Give each residue its "
                    "own number and run again."
                )
            return as_shipped(atom_array_or_stack, *args, **kwargs)

        return parse_atom_array

    def checked(as_shipped):
        @functools.wraps(as_shipped)
        def resolve_ckpt_path(*args, **kwargs):
            from .activate import warn_if_changed

            warn_if_changed(Path(path := as_shipped(*args, **kwargs)))  # A script may load any checkpoint.
            return path

        return resolve_ckpt_path

    patch_attr_at_import("caliby.weights", "resolve_ckpt_path", checked, tag=TAG, name="checksums")
    patch_attr_at_import(MODULE, METHOD, fixed, tag=TAG, name=ID)
    patch_attr_at_import("atomworks.io.parser", "parse_atom_array", warning, tag=TAG, name="insertion codes")
