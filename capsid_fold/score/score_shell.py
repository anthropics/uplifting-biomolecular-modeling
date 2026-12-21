#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Score a predicted capsid or shell against its PDB entry.

The reference is the entry's first biological assembly, excluding any proteins that were not predicted. Residues are paired by
a sequence alignment, so a variant can be scored against its parent's entry. Copies of a protein are interchangeable, so chains are
paired by position, not by name. A wrongly packed shell has no clear pairing, and its scores are approximate.

  rmsd             RMSD (A) over all C-alpha atoms present in both structures, after superposing the whole shell
  scaled_rmsd      RMSD after also scaling the prediction by the best-fitting factor ("scale")
  tm_score         TM-score over the same atoms, normalized by the number of C-alpha atoms in the reference
  identity         lowest sequence identity of any predicted chain to the entry (must be at least 50%)
  interfaces       pairs of reference chains with heavy atoms closer than 5 A
  acceptable       interfaces with DockQ of at least 0.23 (for identical chains, averaged over both choices of receptor)
  clashing_chains  chains with over 10% of their residues closer than 2 A to another chain, not counting disulfide bonds
  flagged_chains   chains that clash by AlphaFold 3's rule: the number of atom pairs within 1.1 A between two chains exceeds 100,
                   or half the atom count of the smaller chain. Both clash counts include residues missing from the entry
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from third_party.openfold3.clashes import flagged_chains  # noqa: E402


class Chain:
    """Heavy atoms of one chain, with residue indices and atom names."""

    def __init__(self, sequence, xyz, residue, name):
        self.sequence, self.residue, self.name, self.tree = (
            sequence,
            np.asarray(residue),
            np.asarray(name),
            cKDTree(xyz),
        )
        self.backbone = np.full((len(sequence), 4, 3), np.nan)
        for i, atom in enumerate(("N", "CA", "C", "O")):
            self.backbone[self.residue[self.name == atom], i] = xyz[self.name == atom]
        self.ca = self.backbone[:, 1]
        self.length = int(np.isfinite(self.ca[:, 0]).sum())


def read_prediction(path):
    """Return the protein chains of the first model."""
    structure = gemmi.read_structure(path)
    if len(structure) == 0:
        raise ValueError(f"no model in {path}")
    structure.setup_entities()
    structure.remove_hydrogens()
    structure.remove_alternative_conformations()
    parts, chains = {}, []
    for i, chain in enumerate(structure[0]):
        for residue in chain:
            if gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                parts.setdefault((i, residue.subchain), []).append(residue)
    for residues in (part for part in parts.values() if len(part) > 1):
        sequence = (
            "".join(gemmi.find_tabulated_residue(residue.name).one_letter_code for residue in residues)
            .upper()
            .replace(" ", "X")
        )
        xyz, index, name = map(
            np.array,
            zip(*((atom.pos.tolist(), i, atom.name) for i, residue in enumerate(residues) for atom in residue)),
        )
        if not np.isfinite(xyz).all():
            raise ValueError(f"non-finite coordinates in {path}")
        chains.append(Chain(sequence, xyz, index, name))
    return chains


def read_entry(path, skip_first=0):
    """Return the protein chains of the first assembly, keeping the most occupied altlocs."""
    entry = gemmi.read_structure(path)
    entry.setup_entities()
    entry.remove_hydrogens()
    chains = []
    for generator in entry.assemblies[0].generators if len(entry.assemblies) else ():
        for polymer in (chain.get_polymer() for chain in entry[0]):
            if len(polymer) == 0 or polymer.subchain_id() not in generator.subchains:
                continue
            entity = entry.get_entity_of(polymer)
            if entity.polymer_type != gemmi.PolymerType.PeptideL:
                continue
            if not 0 <= skip_first < len(polymer):
                raise ValueError(f"--skip-first must be between 0 and {len(polymer) - 1}")
            atoms = {}
            for residue in list(polymer)[skip_first:]:
                for atom in sorted(residue, key=lambda atom: -atom.occ):
                    if atom.name != "OXT":
                        atoms.setdefault((residue.label_seq - 1, atom.name), atom.pos.tolist())
            for operator in generator.operators:
                xyz = (
                    np.array(list(atoms.values())) @ np.array(operator.transform.mat.tolist()).T
                    + operator.transform.vec.tolist()
                )
                chains.append(Chain(gemmi.one_letter_code(entity.full_sequence).upper(), xyz, *zip(*atoms)))
    if not chains:
        raise ValueError(f"No protein assembly found in {path}. Pass the mmCIF file of the PDB entry.")
    return chains


def align(sequence, full):
    """Return each residue's index in `full` (-1 if gapped) and the number of identical residues."""
    aligner = PairwiseAligner(
        mode="global",
        substitution_matrix=substitution_matrices.load("BLOSUM62"),
        open_gap_score=-11,
        extend_gap_score=-1,
        end_gap_score=0,
    )
    known = (
        "".join(letter if letter in aligner.substitution_matrix.alphabet else "X" for letter in one)
        for one in (full, sequence)
    )
    position = np.full(len(sequence), -1)
    for there, here in zip(*aligner.align(*known)[0].aligned):
        position[slice(*here)] = range(*there)
    return position, sum(i >= 0 and full[i] == letter for i, letter in zip(position, sequence))


def renumber(prediction, entry):
    """Return the predicted chains in the entry's numbering, and their lowest identity."""
    matches, identity = {}, 1.0
    for sequence in {chain.sequence for chain in prediction}:
        alignments = [(full, *align(sequence, full)) for full in sorted({chain.sequence for chain in entry})]
        full, position, identical = max(alignments, key=lambda alignment: alignment[2])
        if (identity := min(identity, identical / len(sequence))) < 0.5:
            raise ValueError(
                f"no protein in the entry is at least 50% identical to the predicted sequence {sequence[:20]}..."
            )
        matches[sequence] = full, position
    chains = []
    for chain in prediction:
        full, position = matches[chain.sequence]
        kept = position[chain.residue] >= 0
        chains.append(Chain(full, chain.tree.data[kept], position[chain.residue][kept], chain.name[kept]))
    return chains, identity


def kabsch(x, y, weights=None):
    """Return the rotation and shift that best superpose x onto y."""
    w = np.ones(len(x)) if weights is None else weights
    x0, y0 = ((w[:, None] * points).sum(0) / w.sum() for points in (x, y))
    u, _, vt = np.linalg.svd(((x - x0) * w[:, None]).T @ (y - y0))
    rotation = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, y0 - rotation @ x0


def tm_score(x, y, length):
    """Compute the TM-score (Zhang and Skolnick, 2004)."""
    d0, weights, best = 1.24 * (length - 15) ** (1 / 3) - 1.8, None, 0
    for _ in range(201):
        rotation, shift = kabsch(x, y, weights)
        error = 1 + ((x @ rotation.T + shift - y) ** 2).sum(1) / (d0 * d0)
        weights, previous, best = 1 / error**2, best, max(best, (1 / error).sum())
        if best - previous < 1e-10 * len(x):
            break
    return best / length


def landmarks(chains):
    """Return [chains, 8, 3] C-alpha landmarks, using the chain center for missing atoms."""
    ca = np.array([chain.ca for chain in chains])
    copies = np.isfinite(ca[..., 0]).sum(0)
    common = np.flatnonzero(copies == copies.max())
    marks = ca[:, common[np.arange(1, 16, 2) * len(common) // 16]]
    return np.where(np.isfinite(marks), marks, np.nanmean(ca, 1, keepdims=True))


def pair_chains(predicted, entry):
    """Pair predicted chains with reference chains by position."""
    proteins = sorted({chain.sequence for chain in predicted})
    reference = [chain for chain in entry if chain.sequence in proteins]
    sequences = [chain.sequence for chain in reference]
    if not predicted or sorted(chain.sequence for chain in predicted) != sorted(sequences):
        raise ValueError(
            "The prediction and the entry must have the same number of copies of each protein (found "
            f"{len(predicted)} and {len(reference)} chains)."
        )
    chains = [*predicted, *reference]
    kind, marks = np.array([proteins.index(chain.sequence) for chain in chains]), np.empty((len(chains), 8, 3))
    for k, protein in enumerate(proteins):
        marks[kind == k] = landmarks([chain for chain in chains if chain.sequence == protein])
    (x, y), (x_main, y_main) = (
        np.split(marks, 2),
        np.split(kind == kind[np.argmax([chain.length for chain in chains])], 2),
    )
    x, y, alike = x - x[x_main].mean((0, 1)), y - y[y_main].mean((0, 1)), np.equal.outer(*np.split(kind, 2))

    def closeness(a, b):
        nearest = np.argsort(np.linalg.norm((x - a).mean(1), axis=1))
        for rows in (nearest[:6], nearest[:12], nearest[:24], nearest[:60], nearest, slice(None)):
            turned = x[rows] @ kabsch(np.r_[a, -a].reshape(-1, 3), np.r_[b, -b].reshape(-1, 3))[0].T
            close = np.where(
                alike[rows],
                1 / (1 + distance.cdist(turned.reshape(-1, 24), y.reshape(-1, 24), "sqeuclidean") / 8 / 15**2),
                -np.inf,
            )
            a, b = (v * close.max(1)[:, None, None] for v in (x[rows], y[close.argmax(1)]))
        return close

    rng = np.random.default_rng(0)
    starts = [(chain, rng.choice(y[copies])) for chain, copies in zip(x, alike)]
    # One of these extra starts is correct even if the shell is not symmetric.
    starts += [(chain, y[y_main][0]) for chain in x[x_main]]
    best = max((closeness(*start) for start in starts), key=lambda close: close.max(1).sum())
    return predicted, [reference[j] for j in linear_sum_assignment(best, maximize=True)[1]]


def close_atoms(a, b, cutoff):
    pairs = a.tree.sparse_distance_matrix(b.tree, cutoff, output_type="ndarray")
    pairs = pairs[pairs["v"] < cutoff]
    return pairs["i"], pairs["j"]


def contacts(a, b, cutoff):
    i, j = close_atoms(a, b, cutoff)
    touching = np.zeros((len(a.sequence), len(b.sequence)), bool)
    touching[a.residue[i], b.residue[j]] = True
    return touching


def shared(x, y):
    both = np.isfinite(x + y).all(-1)
    return x[both], y[both]


def rms(difference):
    return float(np.sqrt((difference**2).sum(-1).mean()))


def dockq(predicted, reference):
    """Compute DockQ (Basu and Wallner, 2016) for two predicted chains against their references."""
    a, b = reference
    native, near = contacts(a, b, 5.0), contacts(a, b, 10.0)
    fnat = (native & contacts(*predicted, 5.0)).sum() / native.sum()
    x, y = (np.concatenate([chain.backbone for chain in pair]) for pair in (predicted, reference))

    def rmsd(fitted, measured):
        rotation, shift = kabsch(*shared(x[fitted], y[fitted]))
        return rms(np.subtract(*shared(x[measured] @ rotation.T + shift, y[measured])))

    interface, in_a = np.concatenate([near.any(1), near.any(0)]), np.arange(len(x)) < len(a.sequence)
    receptors = [in_a, ~in_a] if a.sequence == b.sequence else [in_a if a.length > b.length else ~in_a]
    ligand_term = np.mean([1 / (1 + (rmsd(receptor, ~receptor) / 8.5) ** 2) for receptor in receptors])
    return float(fnat + 1 / (1 + (rmsd(interface, interface) / 1.5) ** 2) + ligand_term) / 3


def interface_scores(predicted, reference):
    return [
        dockq(p, r)
        for p, r in zip(itertools.combinations(predicted, 2), itertools.combinations(reference, 2))
        if len(close_atoms(*r, 5.0)[0])
    ]


def clashing_chains(chains):
    clashing = {chain: set() for chain in chains}
    for a, b in itertools.combinations(chains, 2):
        i, j = close_atoms(a, b, 2.0)
        clash = (a.name[i] != "SG") | (b.name[j] != "SG")
        clashing[a].update(a.residue[i[clash]])
        clashing[b].update(b.residue[j[clash]])
    return sum(len(residues) / chain.length > 0.1 for chain, residues in clashing.items())


def score(predicted, reference):
    x, y = shared(*(np.concatenate([chain.ca for chain in chains]) for chains in (predicted, reference)))
    tm = tm_score(x, y, length := sum(chain.length for chain in reference))
    x, y = (x - x.mean(0)) @ kabsch(x, y)[0].T, y - y.mean(0)
    scale = (x * y).sum() / (x * x).sum()
    interfaces = interface_scores(predicted, reference)
    return dict(
        chains=len(predicted),
        residues=len(x),
        residues_in_reference=length,
        rmsd=rms(x - y),
        scaled_rmsd=rms(scale * x - y),
        scale=scale,
        tm_score=tm,
        interfaces=len(interfaces),
        acceptable=sum(q >= 0.23 for q in interfaces),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prediction", help="predicted shell with all heavy atoms (.cif or .cif.gz)")
    ap.add_argument(
        "--entry", required=True, help="the PDB entry's mmCIF file, downloaded beforehand (.cif or .cif.gz)"
    )
    ap.add_argument(
        "--skip-first",
        type=int,
        default=0,
        metavar="N",
        help=(
            "ignore the first N modeled residues of each chain in the entry (the paper used 11 for "
            "AAV9P31 and 1 for AAV3B)"
        ),
    )
    ap.add_argument("--out", type=Path, help="also write the scores to this JSON file")
    args = ap.parse_args(argv)
    if args.out and args.out.exists() and args.out.name.removesuffix(".gz").endswith((".cif", ".pdb")):
        ap.error(f"{args.out} is a structure file and will not be overwritten. Set --out to a JSON file name.")
    try:
        entry, whole = read_entry(args.entry, args.skip_first), read_prediction(args.prediction)
        predicted, identity = renumber(whole, entry)
        predicted, reference = pair_chains(predicted, entry)
    except (OSError, RuntimeError, ValueError) as e:
        ap.error(str(e))
    if clashing_chains(reference):
        print(
            "WARNING: Chains in the PDB entry clash with each other, so its symmetry operators and "
            "these scores may be wrong.",
            file=sys.stderr,
        )
    steps = np.concatenate([np.linalg.norm(np.diff(chain.ca, axis=0), axis=1) for chain in whole])
    if (broken := ((steps <= 2.8) | (steps >= 4.2)).sum() / np.isfinite(steps).sum()) > 0.1:
        print(
            f"WARNING: The predicted chains are broken: {broken:.0%} of consecutive C-alpha atoms "
            "are not 2.8 to 4.2 A apart.",
            file=sys.stderr,
        )
    scores = dict(
        score(predicted, reference),
        clashing_chains=clashing_chains(whole),
        flagged_chains=flagged_chains(whole),
        chains_in_entry=len(entry),
        identity=identity,
    )
    print(
        (
            "CA RMSD {rmsd:.2f} A over {residues} of {residues_in_reference} residues in {chains} of the "
            "entry's {chains_in_entry} chains ({scaled_rmsd:.2f} A when scaled by {scale:.3f}) | sequence "
            "identity {identity:.1%} | TM-score {tm_score:.4f} | interfaces DockQ>=0.23: "
            "{acceptable}/{interfaces} | clashing chains: {clashing_chains} by the 2 A test, "
            "{flagged_chains} by the 1.1 A test"
        ).format(**scores)
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(scores, indent=1) + "\n")


if __name__ == "__main__":
    main()
