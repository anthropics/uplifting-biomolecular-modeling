# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep residues with insertion codes, such as 12A, in modes `fast` and `big`."""

from __future__ import annotations

import functools
import multiprocessing
import sys
import traceback
from collections import Counter

from .swaps import Swaps, _version, replaced

FIX, WARN = Swaps(), Swaps()
ATOMS = "atomworks.io.transforms.atom_array"


def _residues(atoms):
    return zip(atoms.chain_id, atoms.res_id, atoms.ins_code)


def _own_numbers(atoms) -> dict:
    residues = dict.fromkeys(_residues(atoms)) if atoms is not None and (atoms.ins_code != "").any() else {}
    if residues and any(
        str(frame.f_globals.get("__name__")).startswith(("rfd3.", "rfd3na.", "mpnn."))
        for frame, _ in traceback.walk_stack(None)
    ):
        return {}  # rfd3, rfd3na and mpnn share this parser but fail if residues with insertion codes are kept.
    chains, numbers = {chain for (chain, _), count in Counter(x[:2] for x in residues).items() if count > 1}, {}
    for some in ([x for x in residues if x[0] == chain] for chain in chains):
        for before, x in zip([None, *some], some):
            numbers[x] = numbers[before] + max(1, x[1] - before[1]) if before else x[1]
    return numbers


def _renumbered(atoms, numbers: dict):
    atoms.res_id = [numbers.get(x, x[1]) for x in _residues(atoms)]
    return atoms


@FIX(ATOMS, "add_id_and_entity_annotations")
def apart(stock, atom_array):
    if not (numbers := _own_numbers(atom_array)):
        return stock(atom_array)
    given = atom_array.res_id
    try:
        return _renumbered(
            stock(_renumbered(atom_array, numbers)),
            {(chain, new, code): old for (chain, old, code), new in numbers.items()},
        )
    finally:
        atom_array.res_id = given


@FIX(ATOMS, "keep_last_residue")
def kept(stock, atom_array):
    def whole(atoms):  # Don't count alternate locations, which have partial occupancy and may be dropped by upstream.
        return atoms.array_length() - sum(0 < share < 1 for share in getattr(atoms, "occupancy", ()))

    made = apart(stock, atom_array)
    if _own_numbers(atom_array) and whole(made) < whole(atom_array):
        raise ValueError(
            "an input structure uses a residue number twice with the same insertion code, or with none. Give "
            "every residue its own number"
        )
    return made


@FIX("atomworks.io.template", "build_template_atom_array")
def completed(stock, chain_info_dict, atom_array=None, *args, **kwargs):
    from biotite.structure import get_residues

    chains = {chain: dict(chain_info_dict[chain]) for chain, *_ in _own_numbers(atom_array)}
    # Skip renumbering when the input file lists the sequence with unique residue IDs.
    if any(len(set(info["res_id"])) == len(info["res_id"]) for info in chains.values()):
        return stock(chain_info_dict, sys.modules[ATOMS].keep_last_residue.__wrapped__(atom_array), *args, **kwargs)

    def call(atoms):
        for chain, info in chains.items():
            info["res_id"], info["res_name"] = get_residues(atoms[atoms.chain_id == chain])
        return stock({**chain_info_dict, **chains}, atoms, *args, **kwargs)

    return apart(call, atom_array)


def _enable() -> None:
    import rf3  # noqa: F401  # Importing rf3 applies the mode's patches before this file's fixes.

    FIX.enable()


@FIX("rf3.utils.inference", "prepare_inference_inputs_from_paths")
def read(stock, *args, **kwargs):
    """Apply these fixes in worker processes that aren't forked."""
    if multiprocessing.get_start_method(True) in (None, "fork") or not hasattr(
        up := sys.modules["rf3.utils.inference"], "ProcessPoolExecutor"
    ):
        return stock(*args, **kwargs)
    with replaced(up, "ProcessPoolExecutor", functools.partial(up.ProcessPoolExecutor, initializer=_enable)):
        return stock(*args, **kwargs)


@functools.cache
def _note() -> None:
    sys.stderr.write(
        "[rosettafold3-opt] NOTE an input has residues with insertion codes (such as 12A). Unlike the original RF3, "
        "this mode keeps them. The written files have your numbers as auth_seq_id, and new ones as label_seq_id.\n"
    )


@FIX("rf3.utils.inference", "InferenceInput.to_pipeline_input")
def for_pipeline(stock, self):
    atoms = (made := stock(self))["atom_array"]
    if numbers := _own_numbers(atoms):
        atoms.set_annotation("input_res_id", atoms.res_id)
        _renumbered(atoms, numbers)
        _note()
    return made


@FIX("atomworks.io.utils.io_utils", "_to_cif_or_bcif")
def written(stock, structure, *args, **kwargs):
    made = stock(structure, *args, **kwargs)
    if "input_res_id" in structure.get_annotation_categories():
        given, table = (
            dict(zip(zip(structure.chain_id, structure.res_id), structure.input_res_id)),
            made.block["atom_site"],
        )
        table["auth_seq_id"] = [
            given[x] for x in zip(table["label_asym_id"].as_array(str), table["label_seq_id"].as_array(int))
        ]
    return made


@WARN(ATOMS, "keep_last_residue")
def warn_of_insertion_codes(stock, atom_array):
    if hasattr(atom_array, "ins_code") and (atom_array.ins_code != "").any():
        residues = sorted(set(zip(atom_array.chain_id, atom_array.res_id, atom_array.ins_code)))
        if shared := ["".join(map(str, one)) for before, one in zip(residues, residues[1:]) if before[:2] == one[:2]]:
            sys.stderr.write(
                "[rosettafold3-opt] WARNING an input structure has insertion codes "
                f"({' '.join(shared[:10])}{' ...' * (len(shared) > 10)}). The original RF3 keeps only one residue per "
                "residue number, or fails. Give every residue its own number. The fast and big modes keep "
                "residues with insertion codes from PDB files.\n"
            )
    if (kept := stock(atom_array)).array_length() < atom_array.array_length():
        places = list(zip(atom_array.chain_id, atom_array.res_id, atom_array.ins_code))
        kinds = Counter(place for place, _ in dict.fromkeys(zip(places, atom_array.res_name)))
        alternatives = {place for place, share in zip(places, getattr(atom_array, "occupancy", ())) if 0 < share < 1}
        if shared := ["".join(map(str, place)) for place in kinds if kinds[place] > 1 and place not in alternatives]:
            sys.stderr.write(
                "[rosettafold3-opt] WARNING an input structure uses the same residue number more than once "
                f"({' '.join(shared[:10])}{' ...' * (len(shared) > 10)}). As in the original RF3, this mode keeps "
                "only one residue for each number, or fails. Give every residue its own number.\n"
            )
    return kept


@WARN("atomworks.io.parser", "read_any")
def warn_of_hetatm_residues(stock, path, *args, **kwargs):
    import numpy as np

    file, joining = stock(path, *args, **kwargs), ("N", "C", "P", "O3'")
    if type(file).__name__ == "PDBFile" and any(
        line.startswith("HETATM") and line[12:16].strip() in joining for line in file.lines
    ):
        ends = (atoms := file.get_structure(model=1))[np.isin(atoms.atom_name, joining)]
        joined = (
            x
            for x in ends[ends.hetero]
            if (np.linalg.norm(ends.coord[~ends.hetero & (ends.chain_id == x.chain_id)] - x.coord, axis=1) < 2).any()
        )
        if names := sorted({x.res_name for x in joined}):
            sys.stderr.write(
                f"[rosettafold3-opt] WARNING {path} has HETATM residues within a chain ({' '.join(names)}). As in the "
                "original RF3, this mode drops them or treats them as ligands. Change them to ATOM records, or "
                "provide an mmCIF file.\n"
            )
    return file


def arm(rep: dict, install_watch) -> None:
    if _version("atomworks") == "2.2.1":
        WARN.watch(rep, install_watch)
        if rep["row"] != "exact":
            FIX.watch(rep, install_watch)
