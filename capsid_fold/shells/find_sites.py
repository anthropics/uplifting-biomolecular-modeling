#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Make a target file for fold_shell.py. It predicts small groups of chains with OpenFold3-p2, assembles a shell from them by symmetry,
and keeps each chain's center as its site. Run this in the OpenFold3 kit.

  rings     240 chains (T = 4) that form rings of five and six (9I8E, 9BC8)
  patch     240 chains (T = 4) that form dimers (6HTX)
  tile      120 chains, as 60 dimers (9EQW)
  pentamer  60 chains each of three proteins; list the protein at the five-fold axes first (9C3J)

Exit code: 0 = done; 1 = a prediction failed; 2 = bad arguments; 3 = no shell could be built from the predictions.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from fold_shell import KIT, environment, fold, write_cif
from sites import patch, pentamer, rings, tile
from sites.common import Chain, NoAnswer, Sample, apart, contacts, images

METHODS = dict(rings=rings, patch=patch, tile=tile, pentamer=pentamer)
NAMES = "ABC"
WINDOW_RESIDUES = 5200


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument(
        "--msa", required=True, nargs="+", action="extend", type=Path, help="one alignment (.a3m) for each protein"
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory (must be new or empty)")
    ap.add_argument(
        "--weights", default=os.environ.get("OPENFOLD3_CKPT", ""), help="the checkpoint file (default: $OPENFOLD3_CKPT)"
    )
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every seed (default: 0, the paper's seeds)")
    args = ap.parse_args(argv)
    proteins = len(METHODS[args.method].PREDICTIONS[0].copies)
    args.out = args.out.resolve()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"{args.out} exists and is not an empty directory")
    if not os.path.isfile(args.weights):
        ap.error(f"Could not find weights at {args.weights!r}. Pass --weights or set OPENFOLD3_CKPT.")
    try:
        args.alignments = dict(fold.read_alignment(path) for path in args.msa)
        fold.check_openfold_version(KIT)
        fold.check_checkpoint(args.weights, KIT)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if len(args.alignments) != proteins:
        ap.error(f"--method {args.method} needs {proteins} different protein(s), but --msa has {len(args.alignments)}")
    return args


def prepare(args):
    """Write the inputs of each prediction and yield (command, directory)."""
    for name, text in zip(NAMES, args.alignments.values()):
        (args.out / "msa" / name).mkdir(parents=True)
        # OpenFold3 recognizes an alignment by its file name.
        (args.out / "msa" / name / "colabfold_main.a3m").write_text(text)
    for copies, seeds, recycles in METHODS[args.method].PREDICTIONS:
        seeds, query = (
            [seed + args.seed_offset for seed in seeds],
            "".join(f"{name}{n}" for name, n in zip(NAMES, copies) if n),
        )
        folder, inputs = args.out / "predictions" / f"{query}_{seeds[0]}", fold.temporary_directory()
        folder.mkdir(parents=True)
        chains = [
            dict(
                molecule_type="protein",
                chain_ids=[f"{name}{i + 1}" for i in range(n)],
                sequence=sequence,
                main_msa_file_paths=str(args.out / "msa" / name),
            )
            for name, n, sequence in zip(NAMES, copies, args.alignments)
            if n
        ]
        fold.write_json(inputs / "query.json", dict(queries={query: dict(chains=chains)}))
        (inputs / "runner.yml").write_text(
            yaml.safe_dump(
                dict(
                    experiment_settings=dict(seeds=seeds),
                    data_module_args=dict(num_workers=1),
                    model_update=dict(
                        presets=["predict"], custom=dict(architecture=dict(shared=dict(num_recycles=recycles)))
                    ),
                    output_writer_settings=dict(full_confidence_output_format="npz"),
                )
            )
        )
        yield (
            [
                "bash", KIT / "run.sh", "pred", "--config", "h100", "--mode", "fast",
                "--query-json", inputs / "query.json", "--runner-yaml", inputs / "runner.yml",
                "--output-dir", folder / "output", "--num-diffusion-samples", "5", "--use-msa-server", "false",
                "--use-templates", "false",
            ],
            folder,
        )


def read_sample(path, sequences):
    lines, rows, chains = path.read_text().splitlines(), {}, []
    columns = [line.strip().partition(".")[2] for line in lines if line.startswith("_atom_site.")]
    wanted = [
        columns.index(name)
        for name in "label_asym_id label_comp_id label_atom_id Cartn_x Cartn_y Cartn_z B_iso_or_equiv".split()
    ]
    for words in (line.split() for line in lines if line.startswith("ATOM")):
        rows.setdefault(words[wanted[0]], []).append([words[i] for i in wanted[1:]])
    atoms_of = [
        [[fold.thread.T1[letter], name] for letter in sequence for name in fold.ATOMS[letter]] for sequence in sequences
    ]
    for table in rows.values():
        if (atoms := [row[:2] for row in table]) not in atoms_of:
            raise NoAnswer(f"a chain of {path} does not have the expected atoms")
        # Round through float32, the precision that the model wrote these values in.
        values = np.array([row[2:] for row in table], float).astype(np.float32).astype(float)
        ca = [i for i, (_, name) in enumerate(atoms) if name == "CA"]
        cb = [i for i, (residue, name) in enumerate(atoms) if name == ("CA" if residue == "GLY" else "CB")]
        chains.append(Chain(atoms_of.index(atoms), values[ca, :3], values[cb, :3], values[:, :3], values[ca, 3]))
    scores = json.loads(path.with_name(path.name.replace("_model.cif", "_confidences_aggregated.json")).read_text())
    pair_iptm = np.array(
        [
            [
                scores["chain_pair_iptm"].get(f"({a}, {b})", scores["chain_pair_iptm"].get(f"({b}, {a})", np.nan))
                for b in rows
            ]
            for a in rows
        ]
    )
    # Undo the clash penalty, since the thresholds in `sites` were set without it.
    ranking = scores["sample_ranking_score"] + 100 * scores.get("has_clash", 0)
    return Sample(path.name.partition("_sample_")[0], chains, ranking, scores["iptm"], pair_iptm)


def read_samples(folder, sequences):
    samples = [read_sample(path, sequences) for path in sorted(folder.rglob("*_model.cif"))]
    if not samples:
        raise NoAnswer(f"the model wrote no prediction in {folder}")
    return samples


def window_size(placed):
    """Count each protein's chains in a window around the asymmetric unit."""
    others, touching = (
        [((j, g), ca) for j, chain in enumerate(placed) for g, ca in enumerate(images(chain.ca)) if g],
        {},
    )
    for chain in placed:
        counts = [(other, contacts(chain.ca, ca)) for other, ca in others if apart(chain.ca, ca) <= 140]
        for other, n in sorted(counts, key=lambda count: -count[1]):
            if n >= 3:
                touching[other] = max(touching.get(other, 0), n)
    window = list(placed)
    for j, _ in sorted(touching, key=lambda other: -touching[other]):
        if sum(len(chain.ca) for chain in window) + len(placed[j].ca) > WINDOW_RESIDUES:
            break
        window.append(placed[j])
    return np.bincount([chain.entity for chain in window]).tolist()


def main(argv=None):
    args = parse_args(argv)
    method, env = METHODS[args.method], environment(Path(args.weights).absolute())
    for i, (command, folder) in enumerate(prepare(args), 1):
        print(f"Prediction {i} of {len(method.PREDICTIONS)}. Log: {folder / 'log.txt'}", flush=True)
        if code := fold.run_model(command, env, folder):
            lines = [line[:300] for line in (folder / "log.txt").read_text().splitlines() if " LEVER " not in line]
            print(*lines[-40:], f"The model exited with code {code}.", sep="\n", file=sys.stderr)
            return 1
        for unused in folder.rglob("*_confidences.npz"):
            unused.unlink()
    try:
        placed = method.find(read_samples(args.out, list(args.alignments)))
    except NoAnswer as reason:
        print(f"No sites found: {reason}.", file=sys.stderr)
        return 3
    target = dict(
        entities=[dict(name=name, seq=sequence) for name, sequence in zip(NAMES, args.alignments)],
        classes=[dict(entity=chain.entity) for chain in placed],
        v=[chain.atoms.mean(0).tolist() for chain in placed],
        U=window_size(placed),
    )
    for name, text in zip(NAMES, args.alignments.values()):
        (args.out / f"target_{name}.a3m").write_text(text)
    write_cif(
        args.out / "assembled.cif", np.concatenate([images(chain.atoms).reshape(-1, 3) for chain in placed]), target
    )
    fold.write_json(args.out / "target.json", target)
    radii = ", ".join(f"{radius:.1f}" for radius in np.linalg.norm(target["v"], axis=1))
    print(
        f"Wrote {args.out / 'target.json'}: sites {radii} A from the center, and windows of {sum(target['U'])} chains."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
