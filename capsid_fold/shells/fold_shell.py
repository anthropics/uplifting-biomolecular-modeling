#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fold an icosahedral shell with OpenFold3-p2 on one GPU. Run this in the OpenFold3 kit.

With --target, this folds a shell with a multiple of 60 chains at the sites listed in that file. With only --msa, it folds an AAV-sized capsid
(60 copies of one chain) using windows of six chains.

Exit code: 0 = done; 1 = the run failed; 2 = bad arguments; 3 = done, but the shell is probably wrong.
"""

import argparse
import itertools
import json
import os
import string
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fold  # noqa: E402
import geometry  # noqa: E402
from third_party.openfold3.template_table import ALPHABET  # noqa: E402

KIT = HERE.parents[1] / "openfold3"
RUNNER = dict(fast="fast_bf16_predict.yml", big="big_bf16_c16_predict.yml")
FAST_TOKENS = 3500  # Largest window, in tokens, that defaults to fast mode.
POOR_RANK_SCORE = 6.0  # A chosen sample with a rank score above this is probably wrong.


def chain_names(n):
    names = (
        "".join(letters)
        for size in itertools.count(1)
        for letters in itertools.product(string.ascii_uppercase, repeat=size)
    )
    return list(itertools.islice(names, n))


def read_target(path, msas):
    """Return (target, MSA text per entity, count of AAV tail residues omitted)."""
    if path is None:
        if len(msas or ()) != 1:
            raise ValueError("Pass --target, or a single alignment with --msa.")
        sequence, text, left_out = fold.read_chain(msas[0], keep_tail=False)
        return dict(entities=[dict(seq=sequence)], classes=[dict(entity=0)], U=[6]), [text], left_out
    target = json.loads(path.read_text())
    entities, of_class = target["entities"], [c["entity"] for c in target["classes"]]
    if not entities or set(of_class) != set(range(len(entities))):
        raise ValueError(
            "In the target file, 'classes' must give an entity for each chain of the asymmetric "
            "unit, and use every entity."
        )
    if np.shape(target["v"]) != (len(of_class), 3) or not np.isfinite(target["v"]).all():
        raise ValueError("In the target file, 'v' must list a site (x, y, z) for each item of 'classes'.")
    if (
        len(target["U"]) != len(entities)
        or not all(1 <= n / of_class.count(e) <= 60 for e, n in enumerate(target["U"]))
        or sum(target["U"]) > 26
    ):
        raise ValueError(
            "In the target file, 'U' must list each entity's number of chains in a window. A window must include the "
            "asymmetric unit and have at most 26 chains."
        )
    for kind in (partners := geometry.window_kinds(target)[1:]):
        order = [of_class[i] for i, _ in kind["fixed"]]
        if order != sorted(order) or len(order) % 2 or [*kind["core"], 0] not in kind["fixed"]:
            raise ValueError(
                "In the target file, 'window' must list shell chains and then their partners, in entity order, and "
                "include [its own class, 0]."
            )
    if partners:
        target["template"] = str(path.with_name(target["template"]))
    files = {entity["seq"]: entity.get("msa", f"{path.stem}_{entity['name']}.a3m") for entity in entities}
    alignments = {sequence: f">query\n{sequence}\n" for sequence, name in files.items() if name is None}
    alignments.update(
        fold.read_alignment(msa) for msa in msas or [path.with_name(name) for name in files.values() if name]
    )
    for entity in entities:
        if entity["seq"] not in alignments:
            raise ValueError(f"No alignment has {entity['name']} as its first sequence.")
    known = [
        ([target], "entities classes v U" + " template" * bool(partners)),
        (entities, "name seq msa"),
        (target["classes"], "entity window"),
    ]
    if ignored := {key for items, keys in known for item in items for key in item if key not in keys.split()}:
        print(f"WARNING: Ignoring unused keys in {path}: {', '.join(sorted(ignored))}.", file=sys.stderr)
    for sequence in alignments.keys() - files.keys():
        print(
            f"WARNING: Ignoring the alignment for {sequence[:20]}... because no entity has exactly that sequence.",
            file=sys.stderr,
        )
    return target, [alignments[entity["seq"]] for entity in entities], 0


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--target", type=Path, help="JSON file with the sequences, sites and window size (examples in shells/targets/)"
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory (must be new or empty)")
    ap.add_argument(
        "--msa",
        nargs="+",
        action="extend",
        type=Path,
        help="one alignment for each sequence (default: <target>_<entity>.a3m next to the target file)",
    )
    ap.add_argument(
        "--weights", default=os.environ.get("OPENFOLD3_CKPT", ""), help="the checkpoint file (default: $OPENFOLD3_CKPT)"
    )
    ap.add_argument(
        "--seeds", type=int, nargs="+", help="random seeds, one sample each (default: 0 1 2 3; without --target: 0 1 2)"
    )
    ap.add_argument(
        "--mode",
        choices=RUNNER,
        help=f"optimization mode for the trunk (default: fast, or big for windows over {FAST_TOKENS} residues)",
    )
    ap.add_argument(
        "--starts", type=int, default=16, help="number of symmetric starting points per sample (default: 16)"
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=200,
        help="length of the noise schedule (default: 200; use fewer only for a quick test)",
    )
    args = ap.parse_args(argv)
    if args.steps < 20 or not 1 <= args.starts <= 1000:
        ap.error("--steps must be at least 20 and --starts from 1 to 1000")
    if not os.path.isfile(args.weights):
        ap.error(f"Could not find weights at {args.weights!r}. Pass --weights or set OPENFOLD3_CKPT.")
    args.weights, args.out = Path(args.weights).absolute(), args.out.resolve()
    args.seeds = sorted(set(args.seeds or range(4 if args.target else 3)))
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"{args.out} exists and is not an empty directory")
    try:
        fold.check_openfold_version(KIT)
        args.target, args.alignments, args.left_out = read_target(args.target, args.msa)
        fold.check_checkpoint(args.weights, KIT)
    except (KeyError, TypeError) as e:
        ap.error(f"{args.target} is not a valid target file ({e!r})")
    except (OSError, ValueError) as e:
        ap.error(str(e))
    tokens = sum(n * len(entity["seq"]) for n, entity in zip(args.target["U"], args.target["entities"]))
    args.mode = args.mode or ("fast" if tokens <= FAST_TOKENS else "big")
    return args


def environment(weights):
    defaults = dict(
        PYTHONHASHSEED="0",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF=fold.allocator_settings(),
        OPENFOLD_CACHE=str(weights.parent),
        MODEL_OPT_PLAIN_SUMS="1",  # Keep the rounding that the reported results used.
    )
    env = defaults | {k: v for k, v in os.environ.items() if not k.startswith("OPENFOLD3_OPT")}
    # Use the kit's Triton triangle kernels, which this method was tested with.
    levers_off = "triatt_provider,trimul_provider," + env.get("MODEL_OPT_LEVERS_OFF", "")
    return env | dict(OPENFOLD3_CKPT=str(weights), MODEL_OPT_LEVERS_OFF=levers_off.rstrip(","))


def prepare_trunk(out, entities, weights, mode):
    """Write one window's trunk inputs and return (command, env, log_dir)."""
    inputs, names, chains = fold.temporary_directory(), iter(string.ascii_uppercase), []
    for e, (sequence, copies, text) in enumerate(entities):
        folder = out / "input" / "msa" / f"entity_{e}"
        folder.mkdir(parents=True)
        (folder / "colabfold_main.a3m").write_text(text)  # OpenFold3 recognizes an alignment by its file name.
        chains.append(
            dict(
                molecule_type="protein",
                chain_ids=list(itertools.islice(names, copies)),
                sequence=sequence,
                main_msa_file_paths=[str(folder)],
            )
        )
    fold.write_json(inputs / "query.json", dict(queries=dict(window=dict(chains=chains))))
    runner = yaml.safe_load((KIT / "opt" / "openfold3_opt" / RUNNER[mode]).read_bytes())
    runner["model_update"]["custom"].setdefault("architecture", {}).setdefault("shared", {})["num_recycles"] = 3
    runner.update(data_module_args=dict(num_workers=1), experiment_settings=dict(seeds=[42]))
    (inputs / "runner.yml").write_text(yaml.safe_dump(runner))
    (out / "trunk").mkdir()
    command = [
        "bash", "-c", 'source "$1" && shift && exec "$@"', "bash", KIT / "configs" / "h100.env", sys.executable,
        HERE / "model_steps.py", "trunk", out, "--query-json", inputs / "query.json", "--output-dir", out / "trunk",
        "--inference-ckpt-path", weights, "--runner-yaml", inputs / "runner.yml", "--use-msa-server", "false",
        "--use-templates", "false", "--num-diffusion-samples", "1", "--num-model-seeds", "1",
    ]
    return command, dict(environment(weights), OPENFOLD3_OPT=mode), out / "trunk"


def write_template(path, source, target, fixed):
    """Write a fixed window's template from the asymmetric unit's coordinates."""
    table, G = np.loadtxt(source), geometry.icosahedral_group()
    sequences = [target["entities"][target["classes"][i]["entity"]]["seq"] for i, _ in fixed]
    np.savez(
        path,
        xyz=np.concatenate([table[table[:, 0] == i, 1:].reshape(-1, 4, 3) @ G[h].T for i, h in fixed]).astype(
            np.float32
        ),
        restype=[ALPHABET.index(fold.thread.T1[letter]) for letter in "".join(sequences)],
        group=np.repeat(np.arange(len(fixed)) % (len(fixed) // 2), [len(sequence) for sequence in sequences]),
    )


def prepare(args):
    """Write all inputs and return (command, env, log_dir) for each trunk, then the sampler."""
    sequences, steps = [entity["seq"] for entity in args.target["entities"]], []
    for i, kind in enumerate(geometry.window_kinds(args.target)):
        folder = args.out / f"window_{i}"
        steps.append(
            prepare_trunk(
                folder,
                zip(sequences, kind["copies"], args.alignments),
                args.weights,
                "fast" if kind["fixed"] else args.mode,
            )
        )
        if kind["fixed"]:
            write_template(folder / "input" / "template.npz", args.target["template"], args.target, kind["fixed"])
    fold.write_json(
        args.out / "job.json",
        dict(
            target=args.target,
            seeds=args.seeds,
            starts=args.starts,
            steps=args.steps,
            atom_names=[[name for letter in sequence for name in fold.ATOMS[letter]] for sequence in sequences],
        ),
    )
    return [
        *steps,
        ([sys.executable, HERE / "model_steps.py", "sample", args.out], environment(args.weights), args.out),
    ]


def write_cif(path, xyz, target, left_out=0):
    """Write the shell as mmCIF, with 60 copies of each asymmetric-unit chain."""
    of_chain = [c["entity"] for c in target["classes"] for _ in range(60)]
    chains = list(zip(chain_names(len(of_chain)), of_chain))
    sequences = [entity["seq"] for entity in target["entities"]]
    atoms = (
        (chain, e + 1, i, fold.thread.T1[letter], name)
        for chain, e in chains
        for i, letter in enumerate(sequences[e], 1)
        for name in fold.ATOMS[letter]
    )
    tables = dict(
        entity=("id type", (f"{e} polymer" for e in range(1, len(sequences) + 1))),
        entity_poly=(
            "entity_id type pdbx_seq_one_letter_code",
            (f"{e} 'polypeptide(L)' {s}" for e, s in enumerate(sequences, 1)),
        ),
        struct_asym=("id entity_id", (f"{chain} {e + 1}" for chain, e in chains)),
        atom_site=(
            (
                "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id "
                "label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id "
                "auth_asym_id pdbx_PDB_model_num"
            ),
            (
                f"ATOM {k} {name[0]} {name} . {residue} {chain} {e} {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 0.00 "
                f"{left_out + i} {chain} 1"
                for k, ((chain, e, i, residue, name), (x, y, z)) in enumerate(zip(atoms, xyz.tolist(), strict=True), 1)
            ),
        ),
    )
    with open(f"{path}.part", "w") as fh:
        fh.write("data_shell\n# Predicted by capsid_fold with OpenFold3-p2. Not an experimental structure.\n")
        fh.write("_entry.id shell\n#\n")
        for table, (columns, rows) in tables.items():
            fh.write("loop_\n" + "".join(f"_{table}.{column}\n" for column in columns.split()))
            fh.writelines(row + "\n" for row in rows)
            fh.write("#\n")
    os.replace(fh.name, path)


def collect(args):
    samples = []
    for seed in args.seeds:
        if (path := args.out / f"seed_{seed}.npz").is_file():
            name = f"sample_{len(samples)}.cif"
            with np.load(path) as result:
                write_cif(args.out / name, result["xyz"], args.target, args.left_out)
                samples.append(dict(file=name, seed=seed, rank_score=float(result["rank_score"])))
            path.unlink()
            print(f"{name}: rank score {samples[-1]['rank_score']:.2f} (lower is better)")
    return samples


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    print(f"Folding {60 * len(args.target['classes'])} chains in windows of {sum(args.target['U'])}.", flush=True)
    try:
        for command, env, folder in prepare(args):
            print(f"Log: {folder / 'log.txt'}", flush=True)
            if code := fold.run_model(command, env, folder):
                break
    finally:  # Collect finished samples even after a failure or Ctrl-C.
        for path in args.out.glob("window_*/trunk.pt"):
            path.unlink()
        samples = collect(args)
    if code or len(samples) < len(args.seeds):
        print(*(folder / "log.txt").read_text().splitlines()[-40:], sep="\n", file=sys.stderr)
        print(
            f"The run failed after {len(samples)} of {len(args.seeds)} samples (the model exited with code {code}). "
            f"See {folder / 'log.txt'}",
            file=sys.stderr,
        )
        return 1
    chosen = min(samples, key=lambda sample: sample["rank_score"])["file"]
    fold.write_chosen(args.out / chosen)
    fold.write_json(
        args.out / "result.json",
        dict(
            mode=args.mode,
            starts=args.starts,
            steps=args.steps,
            seconds=round(time.time() - start),
            samples=samples,
            chosen=chosen,
        ),
    )
    print(f"Chose {chosen} and copied it to {args.out / 'chosen.cif'}")
    if min(sample["rank_score"] for sample in samples) > POOR_RANK_SCORE:
        print(
            f"The chosen sample has a rank score above {POOR_RANK_SCORE:g}, so it is probably wrong.", file=sys.stderr
        )
        return 3
    return 0 if "v" in args.target else fold.check_capsid(args.out / "chosen.cif")


if __name__ == "__main__":
    sys.exit(main())
