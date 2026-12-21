#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fold whole AAV capsids with OpenFold3-p2, using a shorter form of fold.py's method: one sample and a quarter of the steps.
Run this in the OpenFold3 kit.

Exit code: 0 = done; 1 = the run failed; 2 = bad arguments; 3 = done, but a capsid is probably wrong (its file's second line says so).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from capsid_fast import sampler  # noqa: E402
from capsid_template import thread  # noqa: E402
from fold import ATOMS, OVERLAP, check_chain, read_chain, unlike_aav2, write_cif  # noqa: E402
from fold import allocator_settings, check_checkpoint, check_openfold_version  # noqa: E402

KIT = HERE.parent / "openfold3"
LONGEST = 665  # Residues. Longer chains can run out of GPU memory.


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--msa",
        required=True,
        type=Path,
        nargs="+",
        action="extend",
        help="one alignment (.a3m) per capsid, with the capsid protein as its first sequence",
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory; the result for NAME.a3m is NAME.cif")
    ap.add_argument(
        "--weights", default=os.environ.get("OPENFOLD3_CKPT", ""), help="the checkpoint file (default: $OPENFOLD3_CKPT)"
    )
    ap.add_argument("--template", action="store_true", help="use the five-chain AAV2 template")
    ap.add_argument(
        "--keep-tail",
        action="store_true",
        help="keep N-terminal residues before the ordered region (can make the shell too large)",
    )
    ap.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    ap.add_argument(
        "--tries",
        type=int,
        default=3,
        help="maximum number of attempts if the result does not resemble AAV2 (default: 3; the paper used 1)",
    )
    args = ap.parse_args(argv)
    if args.tries < 1 or args.seed < 0:
        ap.error("--tries must be at least 1, and --seed at least 0")
    if not os.path.isfile(args.weights):
        ap.error(f"Could not find weights at {args.weights!r}. Pass --weights or set OPENFOLD3_CKPT.")
    if args.out.exists() and not os.access(args.out, os.W_OK):
        ap.error(f"{args.out} is not writable")
    args.capsids = {}
    for path in args.msa:
        cif = args.out / f"{path.stem}.cif"
        if cif.exists() or cif in args.capsids:
            ap.error(
                f"{cif} already exists, or two alignments have the same name. Use another --out, "
                f"or omit or rename {path}."
            )
        try:
            args.capsids[cif] = read_chain(path, args.keep_tail)
        except (OSError, ValueError) as e:
            ap.error(str(e))
        if len(args.capsids[cif][0]) > LONGEST:
            ap.error(
                f"The sequence in {path} is longer than {LONGEST} residues. Trim it to the ordered region "
                "and make a new alignment."
            )
    args.weights = Path(args.weights).absolute()
    try:
        check_openfold_version(KIT)
        check_checkpoint(args.weights, KIT)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    return args


def fold_one(network, name, sequence, feats, args, held):
    """Fold one capsid and return (xyz [60, atoms, 3], clash count, `unlike_aav2` result)."""
    rng = np.random.default_rng(args.seed)
    if args.template:
        table, _ = thread.thread(list(thread.read_structure(HERE / "data" / "template.cif").values()), sequence)
        passes = [5, 5, 5, 5]  # Number of chains in each trunk pass.
    else:
        # Without a template, five chains often form an unwanted pentamer, so fold a trimer first.
        table, passes = None, [3, 5, 5, 5, 5]
    is_ca = np.array([atom == "CA" for letter in sequence for atom in ATOMS[letter]])
    sites = np.loadtxt(HERE / "data" / "sites.tsv", dtype=np.float32)
    for attempt in range(args.tries):
        if attempt:
            print(f"The prediction for {name} does not resemble AAV2. Trying again.", flush=True)
            # Add three-chain passes, since a single pass can misplace the trimer's C-termini.
            passes = passes if args.template else [3, 3] + passes
        xyz = sampler.sample(network.denoiser(feats, table, passes, rng), sites, is_ca, rng, held)
        if not (unlike := unlike_aav2(xyz[:, is_ca], sequence)):
            break
    ca = xyz[:, is_ca]
    return xyz - ca.mean((0, 1), dtype=float), len(sampler.close_pairs(ca, 3)), unlike


def main(argv=None):
    start, args = time.time(), parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", allocator_settings())
    from capsid_fast.network import Network, featurise

    args.out.mkdir(parents=True, exist_ok=True)
    code, network = 0, Network(args.weights)
    for cif, (sequence, alignment, left_out) in args.capsids.items():
        feats = featurise(sequence, alignment, args.seed)
        xyz, clashes, unlike = fold_one(network, cif.stem, sequence, feats, args, check_chain(sequence, cif.stem))
        wrong = clashes >= OVERLAP or unlike
        write_cif(cif, xyz, sequence, "OpenFold3-p2" + ", but probably wrong" * wrong, left_out)
        print(
            f"{cif}: {time.time() - start:.0f} s, {clashes} C-alpha pairs of different chains closer than 3 A",
            flush=True,
        )
        if wrong:
            fault = "overlap" if clashes >= OVERLAP else "are not arranged like those of AAV2"
            remedy = "another --seed" if args.template else "--template"
            print(f"The chains in {cif} {fault}, so the prediction is probably wrong. Try {remedy}.", file=sys.stderr)
            code = 3
        start = time.time()
    return code


if __name__ == "__main__":
    sys.exit(main())
