# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fix misplaced terminal oxygens and other atoms as OpenDDE writes a structure.

Swap a misplaced C-terminal O with OXT when OXT is at a valid C-O distance, so upstream's repair
rebuilds the misplaced atom. Then rebuild some other misplaced atoms from their residue's
reference positions.
"""

import functools
import sys

from opt_core import autoload

TARGET = "opendde.data.utils"
TAG = "opendde-opt"
STATE = {"guided": False}


def ends(atom_array):
    """Yield (C, O, OXT) indices of protein chains' terminal carboxyl groups.

    Chains and last residues are found as in upstream's `_repair_terminal_oxt_coordinates`.
    """
    import numpy as np

    names = set(atom_array.get_annotation_categories())
    if "mol_type" not in names:
        return
    chains = atom_array.label_asym_id if "label_asym_id" in names else atom_array.chain_id
    protein = atom_array.mol_type == "protein"
    bonds = None if atom_array.bonds is None else atom_array.bonds.as_array()[:, :2]
    for chain in np.unique(chains[protein]):
        last = (chains == chain) & protein
        last &= atom_array.res_id == atom_array.res_id[last].max()
        found = [np.flatnonzero(last & (atom_array.atom_name == name)) for name in ("C", "O", "OXT")]
        if all(len(indices) == 1 for indices in found) and (
            bonds is None or np.isin(found, bonds[(bonds == found[0]).any(1)]).all()
        ):
            yield tuple(int(indices[0]) for indices in found)


def _distance(atom_array, a: int, b: int) -> float:
    import numpy as np

    return float(np.linalg.norm(atom_array.coord[a] - atom_array.coord[b]))


def exchange(atom_array, upstream) -> int:
    done = 0
    for c, o, oxt in ends(atom_array):
        # O becomes OXT after the swap, so check it against upstream's C-OXT range.
        o_sound = (
            upstream._MIN_TERMINAL_C_OXT_DISTANCE
            <= _distance(atom_array, c, o)
            <= upstream._MAX_TERMINAL_C_OXT_DISTANCE
        )
        if (
            not o_sound
            and upstream._MIN_TERMINAL_C_O_DISTANCE
            <= _distance(atom_array, c, oxt)
            <= upstream._MAX_TERMINAL_C_O_DISTANCE
        ):
            atom_array.coord[[o, oxt]] = atom_array.coord[[oxt, o]]
            done += 1
    return done


def lay_anew(atom_array) -> tuple:
    """Rebuild misplaced atoms and return (n_rebuilt, n_still_misplaced)."""
    if atom_array.bonds is None or not {"ref_space_uid", "ref_pos", "ref_mask"} <= set(
        atom_array.get_annotation_categories()
    ):
        return 0, 0
    from opt_core import stray_atoms

    mended, done = stray_atoms.repair(
        atom_array.coord,
        atom_array.bonds.as_array(),
        atom_array.ref_space_uid,
        atom_array.ref_pos,
        atom_array.ref_mask,
        atom_array.element,
    )
    if done["rebuilt"]:
        atom_array.coord = mended
    return done["rebuilt"], done["astray"]


def undo_clashes(atom_array, upstreams) -> int:
    import numpy as np
    from opt_core.stray_atoms import RADIUS as NON_METALS
    from rdkit.Chem import GetPeriodicTable

    xyz, residue = atom_array.coord, atom_array.ref_space_uid
    _, chain, sizes = np.unique(atom_array.chain_id, return_inverse=True, return_counts=True)
    apart = ~np.eye(len(sizes), dtype=bool) & (sizes > 1)
    one, other = chain[atom_array.bonds.as_array()[:, :2]].T
    apart[one, other] = apart[other, one] = False
    # Metals get zero radius so that their bonds are not counted as clashes.
    radius = 0.75 * np.array(
        [
            GetPeriodicTable().GetRvdw(element.title()) * (element.upper() in NON_METALS)
            for element in atom_array.element
        ]
    )
    repaired = lambda: np.flatnonzero(abs(xyz - upstreams).sum(1) > 0)
    clashes = lambda a: (apart[chain[a], chain] & (np.linalg.norm(xyz - xyz[a], axis=1) < radius + radius[a])).any()
    before = len(repaired())
    # Repeat, since restoring one residue can expose a clash with another repaired atom.
    while some := [*filter(clashes, repaired())]:
        back = np.isin(residue, residue[some])
        xyz[back] = upstreams[back]
    return before - len(repaired())


def note_guidance(step):
    def guided_step(*args, **kwargs):
        STATE["guided"] = True
        return step(*args, **kwargs)

    return guided_step


@functools.cache
def _say_once(words: str) -> None:
    print(f"[{TAG}] NOTE {words}", file=sys.stderr, flush=True)


def make_wrapper(orig):
    def _repair_terminal_oxt_coordinates(atom_array):
        exchanged = rebuilt = left = undone = 0
        failed = False
        if guided := STATE["guided"]:
            orig(upstreams := atom_array.copy())
        try:
            exchanged = exchange(atom_array, sys.modules[TARGET])
        except Exception:  # noqa: BLE001  # A failed repair must not stop the structure from being written.
            failed = True
        result = orig(atom_array)
        try:
            rebuilt, left = lay_anew(atom_array)
            if guided:
                undone = undo_clashes(atom_array, upstreams.coord)
        except Exception:  # noqa: BLE001
            failed = True
        if exchanged or rebuilt > undone:
            _say_once(
                "moved some misplaced atoms back to their bonded positions. Confidence scores were "
                "computed before this correction"
            )
        if left or undone:
            _say_once("some atoms in the written files are still out of place, as the model left them")
        if failed:
            _say_once("the repair of stray atoms failed for some structures, which were written without it")
        return result

    return _repair_terminal_oxt_coordinates


def install() -> None:
    autoload.patch_attr_at_import(
        TARGET, "_repair_terminal_oxt_coordinates", make_wrapper, tag=TAG, name="repair of stray atoms", optional=True
    )
    autoload.patch_attr_at_import(
        "opendde.tfg.engine",
        "TFGEngine.step",
        note_guidance,
        tag=TAG,
        name="clash check of repaired atoms under guidance",
        optional=True,
    )
