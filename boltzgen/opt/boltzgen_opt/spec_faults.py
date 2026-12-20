# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fixes for upstream bugs in BoltzGen's design spec parsing, one in its writer and one in its model.

Run as a script, this installs the parsing fixes and then runs BoltzGen's command line.
"""

import collections
import functools
import inspect
import pathlib
import threading
from dataclasses import replace

from . import TAG, entity_numbers, print_fresh, upstream_edited

MODES = ("fast", "big")
RANGES, BONDS, FUSE, LIGANDS, COPIES = "residue_ranges", "bonds", "fuse", "smiles_ligands", "chain_copies"
EDITED = f"[{TAG}] NOTE: BoltzGen's spec parser has been modified from the released version"
_MEND = _KEEPS_GAPS = False
_READER = threading.local()


@functools.cache
def _mends(id: str, would: str) -> bool:
    """Print a notice about a known bug and return whether the current mode fixes it."""
    print_fresh(
        f"[{TAG}] UPSTREAM-FIX {id} applied: unmodified BoltzGen would {would}"
        if _MEND
        else f"[{TAG}] WARNING: like the original BoltzGen, this mode will {would}. Use fast or big mode to avoid this"
    )
    return _MEND


@functools.cache
def _warn(text: str) -> None:
    print_fresh(f"[{TAG}] WARNING: {text}")


def _parse_range(inner, ranges, *args, **kwargs):
    tidy = ",".join(part.strip() for part in str(ranges).split(","))
    return inner(
        tidy
        if isinstance(ranges, str)
        and tidy != ranges
        and _mends(RANGES, f"misread or reject the residues {ranges!r} because they contain a space")
        else ranges,
        *args,
        **kwargs,
    )


def _noted(name: str, inner, *args, **kwargs):
    out = inner(*args, **kwargs)
    if hasattr(_READER, "calls"):
        if name == "empty_protein":  # Upstream restarts the parse with newly sampled lengths.
            _READER.calls.clear()
        _READER.calls[name].append((args, out))
    return out


def _spec_order(structure, calls, table: str, kind: str):
    """Map each atom or residue to its index in the order of the spec's entities."""
    import numpy as np

    order = np.arange(len(getattr(structure, table)))
    for (_, before, piece, name), _ in calls["fuse"]:
        chain, size = before.chains[before.chains["name"] == name][0], len(getattr(piece, table))
        moved = slice(chain[kind + "_idx"] + chain[kind + "_num"], len(getattr(before, table)) + size)
        order[moved] = np.roll(order[moved], size)
    return order


def _right_bonds(spec: str, structure, calls, asked: list) -> list:
    def between(*atoms):
        return (
            *(
                table["atom_idx"].searchsorted(atom, "right") - 1
                for table in (structure.chains, structure.residues)
                for atom in atoms
            ),
            *atoms,
        )

    def atoms_of(residue):
        first = structure.residues["atom_idx"][residue]
        return {structure.atoms["name"][at]: at for at in range(first, first + structure.residues["atom_num"][residue])}

    rows, place = structure.bonds.tolist(), _spec_order(structure, calls, "atoms", "atom").argsort()
    renamed = {old: new for _, out in calls["concatenate"] for old, new in out[1].items()}
    # In bond atom indices, upstream counts earlier chains of a polymer entity twice.
    twice = {
        name: k * sum(len(r.atoms) for r in chain.residues)
        for _, out in calls["parse_entity"]
        for k, (name, chain) in enumerate(out[1].items())
        if chain.sampleidx_to_specidx is not None
    }
    for k, (row, bond) in enumerate(zip(rows, [None] * (len(rows) - len(asked)) + asked)):
        if bond:
            names = [renamed.get(bond[end][0], bond[end][0]) for end in ("atom1", "atom2")]
            for shared in (old for old in twice if renamed.get(old) in names):
                _warn(
                    f"two chains in the spec {spec!r} have the same id {shared}, so a bond on one of them may be "
                    "placed on the wrong residue. Give each chain a unique id"
                )
            rows[k] = (
                *between(*(place[at - twice[name]] if name in twice else at for name, at in zip(names, row[4:6]))),
                row[6],
            )
        elif (
            row[2] != row[3] and (chain := structure.chains[row[0]])["cyclic_period"] and row[:6] != between(*row[4:6])
        ):
            head, tail = atoms_of(chain["res_idx"]), atoms_of(chain["res_idx"] + chain["res_num"] - 1)
            if "N" in head and {"N", "C"} <= tail.keys():
                rows[k] = (*between(head["N"], tail["C"]), row[6])
    for (_, before, piece, name), _ in calls["fuse"]:  # Upstream `fuse` drops the bonds within the fused piece.
        for row in piece.bonds.tolist():
            if (
                piece.chains["cyclic_period"][0]
                and abs(row[3] - row[2]) == len(piece.residues) - 1
                and {*piece.atoms["name"][list(row[4:6])]} == {"N", "C"}
            ):
                _warn(
                    f"the cyclic segment that the spec {spec!r} fuses to chain {name} is not kept cyclic. To make the "
                    "whole chain cyclic, set 'cyclic' on its first segment"
                )
            else:
                rows.append((*between(*(place[len(before.atoms) + at] for at in row[4:6])), row[6]))
    return rows


def _with_warnings(name: str, structure, designed, rows: list, asked: list) -> list:
    from boltzgen.data.const import chain_type_ids

    def with_bonded(found: set) -> set:
        while more := {k for row in rows if found & {*row[:2]} for k in row[:2]} - found - own:
            found = found | more
        return found

    chains, upstreams = structure.chains, structure.bonds.tolist()
    own = {k for k, chain in enumerate(chains) if designed[chain["res_idx"] :][: chain["res_num"]].any()}
    joined = with_bonded(own)
    targets = with_bonded(
        {k for k in joined - own if chains["mol_type"][k] != chain_type_ids["NONPOLYMER"] or len(joined) == len(chains)}
    )
    for k in range(len(upstreams) - len(asked), len(upstreams)):
        row, chain = rows[k], chains[rows[k][0]]
        if row[0] != row[1] and targets & {*row[:2]}:
            # Correcting this bond could break a run that succeeds upstream.
            rows[k] = upstreams[k] if upstreams[k][4:] == row[4:] else row
        elif (
            row[0] == row[1]
            and abs(row[3] - row[2]) == chain["res_num"] - 1 > 1
            and (atoms := {*structure.atoms["name"][list(row[4:6])]}) != {"N", "C"}
            and not chain["cyclic_period"]
        ):
            if row[0] not in own and row[0] == 0 and atoms != {"SG"} and row != upstreams[k]:
                _warn(
                    "BoltzGen drops or misplaces the bond between the end residues of chain "
                    f"{chain['name']} in spec {name!r}"
                )
                rows[k] = upstreams[k]  # The corrected bond would mark the chain as cyclic.
    return rows


def _number_copies_alike(name: str, structure, designed) -> None:
    import numpy as np
    from boltzgen.data.const import chain_type_ids

    first = {}
    for chain in structure.chains:
        span = slice(chain["res_idx"], chain["res_idx"] + chain["res_num"])
        if chain["mol_type"] != chain_type_ids["NONPOLYMER"] and not designed[span].any():
            residues = structure.residues[span]
            numbers = first.setdefault(tuple(residues["name"]), residues["res_idx"])
            gaps = _KEEPS_GAPS and tuple(np.diff(residues["res_idx"]))
            alike = first.setdefault((tuple(residues["name"]), gaps), residues["res_idx"])
            if (numbers != residues["res_idx"]).any() and _mends(
                COPIES,
                f"lose chain {chain['name']} of the spec {name!r} in its later steps, or fail, because an earlier "
                "chain has the same sequence with different residue numbers",
            ):
                if ((np.diff(alike) == 1) != (np.diff(residues["res_idx"]) == 1)).any():
                    _warn(
                        f"chain {chain['name']} of the spec {name!r} now uses the residue numbers of an earlier chain "
                        "with the same sequence, which changes its gaps, so the models may close or open a break in "
                        "it. To keep its own numbers, leave one end residue out of one of the two chains"
                    )
                if (alike != numbers).any():
                    _warn(f"to keep chain {chain['name']} of the spec {name!r}, run every step in fast or big mode")
                residues["res_idx"] = alike


def _write_gaps_apart() -> None:
    """Make upstream's writer start a new entity for a chain with other gaps, as an entity has one numbering."""
    global _KEEPS_GAPS
    from boltzgen.data.write import mmcif

    write, made = inspect.unwrap(mmcif.to_mmcif), {}
    if getattr(write, "__globals__", None) is vars(mmcif):
        lines, first = inspect.getsourcelines(write)
        gaps = ', tuple(residues["res_idx"] - residues["res_idx"][:1])\n'
        lines = [line.rstrip() + gaps if line.lstrip().startswith("sequence = ") else line for line in lines]
        exec(compile("\n" * (first - 1) + "".join(lines), mmcif.__file__, "exec"), vars(mmcif), made)
        write.__code__ = made["to_mmcif"].__code__  # Other modules have imported this function by name.
        _KEEPS_GAPS = True


def _parse_spec(inner, self, name, schema, *args, **kwargs):
    import numpy as np

    _READER.calls = calls = collections.defaultdict(list)
    try:
        target = inner(self, name, schema, *args, **kwargs)
    finally:
        del _READER.calls
    structure, marks = target.structure, target.design_info
    asked = [entry["bond"] for entry in schema.get("constraints", ()) if "bond" in entry]
    order, numbers = _spec_order(structure, calls, "residues", "res"), structure.residues["res_idx"]
    bonds = _right_bonds(name, structure, calls, asked)
    if asked:
        bonds = _with_warnings(name, structure, marks.res_design_mask[order], bonds, asked)
    if bonds != structure.bonds.tolist() and _mends(BONDS, f"lose or misplace a bond of the spec {name!r}"):
        structure = replace(structure, bonds=np.array(bonds, structure.bonds.dtype))
    for (_, before, piece, _), _ in calls["fuse"]:
        at = order.argsort()[len(before.residues) :][: len(piece.residues)]
        if (
            len(at)
            and (short := numbers[at[0] - 1] + 1 - numbers[at[0]]) > 0
            and _mends(
                FUSE, f"give a fused segment of the spec {name!r} residue numbers that earlier residues already use"
            )
        ):
            numbers[at] += short
    if (
        calls["fuse"]
        and any((mark[order] != mark).any() for mark in vars(marks).values())
        and _mends(FUSE, f"put the per-residue settings of the spec {name!r} on the wrong residues")
    ):
        marks = replace(marks, **{key: mark[order] for key, mark in vars(marks).items()})
    _number_copies_alike(name, structure, marks.res_design_mask)
    molecules, names = target.extra_mols, getattr(self, "_ligand_names", {}).get(name, [])
    if (
        len(names) == len(molecules)
        and names != list(molecules)
        and _mends(LIGANDS, "assign one spec's SMILES ligand to the designs of other specs in its later steps")
    ):
        new = dict(zip(molecules, names))
        structure.residues["name"] = [new.get(old, old) for old in structure.residues["name"]]
        molecules = dict(zip(names, molecules.values()))
    return replace(target, structure=structure, design_info=marks, extra_mols=molecules)


def _smiles(node) -> list:
    children = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    return [found for key, child in children for found in ([str(child)] if key == "smiles" else _smiles(child))]


def _dataset(inner, self, *args, **kwargs):
    import yaml

    inner(self, *args, **kwargs)
    texts, numbers = {path.stem: path.read_text() for path in map(pathlib.Path, self.yaml_paths) if path.is_file()}, {}
    names = {
        stem: [
            f"LIG{numbers.setdefault(ligand, len(numbers) + 1)}" for ligand in enumerate(_smiles(yaml.safe_load(text)))
        ]
        for stem, text in texts.items()
        if "smiles" in text
    }
    if len(numbers) < 100:  # Residue names have at most five characters.
        self.parser._ligand_names = names
    else:
        _warn(
            "these specs have more than 99 distinct SMILES ligands, which the steps after design will mix up. Split "
            "the specs across separate runs"
        )


def _features(inner, self, data, *args, **kwargs):
    features, structure = inner(self, data, *args, **kwargs), data.structure
    if features["cyclic"].any():
        ends = [
            at
            for row in structure.bonds.tolist()
            if row[0] == 0 and {*row[2:4]} == {0, structure.chains["res_num"][0] - 1}
            for at in row[4:6]
        ]
        if {*structure.atoms["name"][ends]} == {"SG"} and _mends(
            BONDS, "treat a chain with a disulfide bond between its two ends as cyclic"
        ):
            features["cyclic"].zero_()
    return features


def _msa_dropout(inner, dropout, z, training, *args, **kwargs):
    """Force the MSA dropout mask to ones outside training, unlike upstream.

    The mask is still sampled so that later random numbers stay the same.
    """
    mask = inner(dropout, z, training, *args, **kwargs)
    return mask if training else mask.fill_(1)


def _wrap(owner, name: str, around) -> None:
    inner = getattr(vars(owner)[name], "__func__", vars(owner)[name])
    wrapper = functools.wraps(inner)(lambda *args, **kwargs: around(inner, *args, **kwargs))
    setattr(owner, name, wrapper if inner is vars(owner)[name] else type(vars(owner)[name])(wrapper))


def install(mode: str, only_reader: bool = False) -> None:
    """Install the fixes for `mode`, skipping most of them if upstream's parsing code was edited.

    Call once, before data loader workers are forked. `only_reader` installs only the parser and writer fixes.
    """
    global _MEND
    _MEND = entity_numbers.MEND = mode in MODES
    entity_numbers.install()
    if upstream_edited("data/parse/schema.py") or upstream_edited("data/data.py"):
        return print_fresh(f"{EDITED}, so the kit will not fix or warn about most known spec parsing issues")
    from boltzgen.data.parse import schema

    if _MEND and not upstream_edited("data/write/mmcif.py"):
        _write_gaps_apart()
    _wrap(schema, "parse_range", _parse_range)
    # Skip a replaced parser, since the replacement may already fix these bugs.
    if getattr(schema.YamlDesignParser.parse_boltzgen_schema, "__globals__", None) is vars(schema):
        _wrap(schema.YamlDesignParser, "parse_boltzgen_schema", _parse_spec)
        for owner, name in (
            (schema, "parse_entity"),
            (schema.Structure, "empty_protein"),
            (schema.Structure, "concatenate"),
            (schema.Structure, "fuse"),
        ):
            _wrap(owner, name, functools.partial(_noted, name))
    if not only_reader:
        from boltzgen.data.feature.featurizer import Featurizer
        from boltzgen.task.predict.data_from_yaml import PredictionDataset

        _wrap(Featurizer, "process", _features)
        _wrap(PredictionDataset, "__init__", _dataset)
        from boltzgen.model.modules import trunk

        released = getattr(trunk.get_dropout_mask, "__globals__", {}).get(
            "__name__"
        ) == "boltzgen.model.layers.dropout" and not upstream_edited("model/layers/dropout.py")
        # Leave a replaced or edited `get_dropout_mask` alone, since its author may want dropout there.
        if _MEND and released:
            _wrap(trunk, "get_dropout_mask", _msa_dropout)


if __name__ == "__main__":
    import runpy

    install("fast", only_reader=True)
    runpy.run_module("boltzgen.cli.boltzgen", run_name="__main__", alter_sys=True)
