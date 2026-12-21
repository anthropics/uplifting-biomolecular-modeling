#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build whole vaults from predictions of two neighboring chains. No GPU is needed.

Exit code: 0 = done; 1 = no shell could be built; 2 = bad arguments; 3 = done, but a shell fails a check.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Use one BLAS thread per process, as work is split across processes.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gemmi  # noqa: E402
import numpy as np  # noqa: E402
from vault_shell import hand, pairs, regions, ring, shell, structure  # noqa: E402

MIN_PAIRS = 10


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "predictions", type=Path, nargs="+", help="output directories from fold.py, or mmCIF files with two chains"
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory (must be new or empty)")
    ap.add_argument("--copies", type=int, nargs="+", default=[39, 45, 48], help="chains per half (default: 39 45 48)")
    ap.add_argument(
        "--regions",
        type=int,
        nargs=4,
        metavar=("FIRST", "WALL_END", "CAP_START", "LAST"),
        help="residue numbers, such as 5 519 647 802 for the human protein (default: found from the predictions)",
    )
    ap.add_argument(
        "--min-cap-gap",
        type=float,
        default=pairs.CAP_GAP[0],
        help="minimum distance between the axes of the two cap helices, in A (default: %(default)s)",
    )
    ap.add_argument(
        "--starts",
        type=int,
        default=500,
        help="optimize from at most this many predicted chains (default: %(default)s)",
    )
    ap.add_argument(
        "--jobs", type=int, default=min(os.cpu_count() or 1, 8), help="number of processes (default: %(default)s)"
    )
    args = ap.parse_args(argv)
    args.copies = sorted(set(args.copies))
    if args.copies[0] < 12 or args.copies[-1] > 80 or args.starts < 0 or args.jobs < 1:
        ap.error("--copies must be between 12 and 80, --starts must be at least 0 and --jobs at least 1")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"{args.out} exists and is not an empty directory")
    if not os.access(next(filter(os.path.lexists, [args.out, *args.out.parents])), os.W_OK | os.X_OK):
        ap.error(f"{args.out} is not writable")
    files = {}
    for path in args.predictions:
        found = [path] if path.is_file() else sorted([*path.rglob("*_model.cif"), *path.rglob("*_model.cif.gz")])
        if not found:
            ap.error(f"No predictions found in {path}.")
        files.update({file.resolve(): file for file in found})
    args.files = list(files.values())
    return args


def read_file(path):
    try:
        models = [structure.chains_of(model) for model in gemmi.read_structure(str(path))]
    except (OSError, RuntimeError, ValueError, IndexError) as e:
        raise ValueError(f"cannot read {path}: {e}") from None
    if not models or any(len(chains) != 2 for chains in models):
        raise ValueError(f"{path} must contain exactly two protein chains")
    if not all(np.isfinite(atoms.xyz).all() for chains in models for atoms in chains.values()):
        raise ValueError(f"{path} has NaN or infinite coordinates. Remove that file")
    return [
        ([(path, k, name) for name in chains], [atoms.ca() for atoms in chains.values()])
        for k, chains in enumerate(models)
    ]


def matched_residues(first, second):
    alignment = gemmi.align_string_sequences(
        first.residue.tolist(), second.residue.tolist(), [], gemmi.AlignmentScoring("b")
    )
    a, b = (
        np.array(list(alignment.add_gaps("x" * len(chain.number), k))) == "x"
        for k, chain in enumerate((first, second), 1)
    )
    return np.flatnonzero(b[a]), np.flatnonzero(a[b])


def load(args, map):
    distinct = {
        a.xyz.tobytes() + b.xyz.tobytes(): (where, (a, b))
        for found in map(read_file, args.files)
        for where, (a, b) in found
    }
    places, traces = zip(*distinct.values())
    for (place, _), chains in zip(places, traces):
        if not all(
            np.array_equal(a.residue, b.residue) and np.array_equal(a.number, b.number)
            for a, b in zip(chains, traces[0])
        ):
            raise ValueError(f"{place[0]} and {args.files[0]} have different sequences or residue numbers")
    first, second = traces[0]
    own = 2 if np.array_equal(first.residue, second.residue) and np.array_equal(first.number, second.number) else 1
    parts = (
        regions.Regions(*args.regions)
        if args.regions
        else regions.find(np.array([chain.xyz for chains in traces for chain in chains[:own]]), first.number)
    )
    print("Regions (first, wall end, cap start, last):", *parts, flush=True)
    if not (
        first.number[0] <= parts.first < parts.wall_end - 100
        and parts.wall_end < parts.cap_start < parts.last - 30
        and parts.last <= first.number[-1]
    ):
        raise ValueError(
            "the regions must be in order and within the chain, with over 100 residues in the wall and over 30 "
            "in the cap. Set --regions"
        )
    i, j = matched_residues(first, second)
    i, j = (index[pairs.span(first.number[i], parts.first, parts.last)] for index in (i, j))
    start, end = first.number[i].min(), first.number[i].max()
    # pairs.py needs matched residues at the base of the wall and the tip of the cap.
    if start > parts.first + 90 or end < parts.last - 15:
        raise ValueError(
            f"the second chain aligns only to residues {start} to {end} of the first. Set --regions within that range"
        )
    xyz = np.array([[a.xyz[i], b.xyz[j]] for a, b in traces], np.float32).astype(float)
    return xyz, first.number[i], parts, {(k, m): places[k][m] for k in range(len(xyz)) for m in range(own)}


def choose_atoms(x, xyz, number, places):
    """Return the chain with the fewest bad peptide bonds among the 10% closest to `x`."""
    ranked = sorted(places, key=lambda chain: structure.rmsd(structure.superposed(xyz[chain], x), x))
    chains = [
        structure.read_chains(path, k)[name]
        for path, k, name in (places[chain] for chain in ranked[: math.ceil(0.1 * len(ranked))])
    ]
    return min((atoms.select(np.isin(atoms.number, number)) for atoms in chains), key=shell.bad_peptides)


def write_outputs(solution, xyz, number, places, out, warnings):
    n = solution.n
    x = shell.fit_waist(shell.upright(solution.x), n)
    atoms = shell.morph(choose_atoms(x, xyz, number, places), x)
    whole = shell.both_halves(atoms.xyz, n)
    ca = whole[:, atoms.name == "CA"]
    if (gap := np.linalg.norm(ca[0, :, None] - ca[1:3, None], axis=3).min()) < ring.CLASH <= solution.closest:
        warnings.append(f"At {n} copies, neighboring chains clash (two C-alphas are {gap:.2f} A apart).")
    structure.write_shell(
        out / f"shell_{n}.cif.gz", atoms, whole, f"A predicted vault, built by vault_fold with {n} chains per half."
    )
    with open(out / f"outline_{n}.tsv", "x") as fh:
        np.savetxt(fh, shell.outline(ca), "%.3f", "\t", header="height_nm\tradius_nm", comments="")
    overlaps, broken_bonds = shell.faults(atoms, whole)
    return dict(
        copies=n,
        length_nm=round(np.ptp(ca[..., 2]) / 10, 2),
        width_nm=round(np.hypot(ca[..., 0], ca[..., 1]).max() / 5, 2),
        energy=round(solution.energy, 3),
        closest_ca=round(solution.closest, 3),
        overlaps=overlaps,
        broken_bonds=broken_bonds,
    )


def check(verdict, solutions, number, parts):
    warnings = (
        []
        if verdict == "same"
        else [f"The shell may have the wrong handedness (compared with the human vault: {verdict})."]
    )
    for x, n, _, closest, at in solutions:
        cap = shell.upright(x)[number >= parts.cap_start]
        if closest < ring.CLASH:
            warnings.append(
                f"At {n} copies, residue {number[min(at)]} is {closest:.2f} A from residue {number[max(at)]} of "
                "another chain. If either is in a flexible terminus, exclude it with --regions."
            )
        if cap[-1, 2] <= cap[0, 2]:
            warnings.append(f"At {n} copies, the cap points inwards. That shell is probably wrong.")
    return warnings


def build(args, map):
    xyz, number, parts, places = load(args, map)
    selection = pairs.select(xyz, number, parts, args.min_cap_gap)
    counts = dict(
        predicted=len(xyz),
        side_by_side=int(selection.side_by_side.sum()),
        continuous_caps=int(selection.chains.all(1).sum()),
        usable=int(selection.usable.sum()),
    )
    print(
        (
            "Pairs: {predicted} predicted, {side_by_side} side by side, {continuous_caps} with "
            "continuous caps, {usable} usable"
        ).format(**counts),
        flush=True,
    )
    if counts["usable"] < MIN_PAIRS:
        looser = pairs.select(xyz, number, parts, 7.0).usable.sum()
        raise ValueError(
            f"at least {MIN_PAIRS} usable pairs are needed. Predict more by running fold.py with another --first-seed"
            + (f", or lower --min-cap-gap (7 would give {looser})" if looser >= MIN_PAIRS else "")
        )
    print("Optimizing (this takes a few minutes)", flush=True)
    restraints = pairs.pool(selection)
    home = ring.search(restraints, selection, number, parts, args.starts, map)
    # The rings meet at their lowest residue, which should be a loop, not the N-terminus.
    x = shell.upright(home.x)
    height, rim = x[:, 2], x[number >= parts.first + 15, 2].min()
    if not args.regions and height.min() < rim - 4 and not regions.starts_with_rim(x):
        print(
            "The N-terminus hangs below the ring and would keep the two rings apart. Building again without it.",
            flush=True,
        )
        args.regions = parts._replace(first=int(number[height < rim].max()) + 1)
        return build(args, map)
    verdict = hand.hand(shell.upright(home.x), number, parts)
    solutions = ring.resize(restraints, home, args.copies, number, parts, map)
    places = {chain: place for chain, place in places.items() if selection.side_by_side[chain[0]]}
    args.out.mkdir(parents=True, exist_ok=True)
    warnings = check(verdict, solutions, number, parts)
    result = dict(
        regions=parts._asdict(),
        min_cap_gap=args.min_cap_gap,
        pairs=counts,
        hand=verdict,
        shells=[write_outputs(solution, xyz, number, places, args.out, warnings) for solution in solutions],
        warnings=warnings,
    )
    with open(args.out / "result.json", "x") as fh:
        fh.write(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    args = parse_args(argv)
    try:
        with ProcessPoolExecutor(args.jobs) as processes:
            result = build(args, processes.map)
    except ValueError as e:
        print(f"Could not build a shell: {e}.", file=sys.stderr)
        return 1
    for built in result["shells"]:
        print("shell_{copies}.cif.gz: {length_nm:.1f} nm long, {width_nm:.1f} nm wide".format(**built), flush=True)
    for warning in result["warnings"]:
        print(warning, file=sys.stderr)
    return 3 if result["warnings"] else 0


if __name__ == "__main__":
    sys.exit(main())
