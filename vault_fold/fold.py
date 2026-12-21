#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict many pairs of neighboring vault chains on one GPU. Run this in the model's kit.

Exit code: 0 = done; 1 = the run failed; 2 = bad arguments.
"""

import argparse
import atexit
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {
    "openbind0": dict(name="OpenBind-0", kit="openfold3_ob0", weights="OPENFOLD3_OB0_CKPT"),
    "openfold3": dict(name="OpenFold3-p2", kit="openfold3", weights="OPENFOLD3_CKPT"),
}
SAMPLES_PER_SEED = 5


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--msa",
        required=True,
        type=Path,
        nargs="+",
        action="extend",
        help=(
            "alignment (.a3m) with the vault protein as its first sequence; pass two for a pair of different chains "
            "(the shell then has the atoms of the first, on the average backbone of both)"
        ),
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory (must be new or empty)")
    ap.add_argument(
        "--pairs", type=int, default=150, help="number of predictions, a multiple of 5 (default: %(default)s)"
    )
    ap.add_argument("--max-rows", type=int, help="use only this many rows from the top of the alignment (default: all)")
    ap.add_argument(
        "--first-seed",
        type=int,
        default=2746317213,
        help="first random seed; each seed gives five predictions (default: %(default)s)",
    )
    ap.add_argument("--model", default="openbind0", choices=MODELS, help="default: %(default)s")
    ap.add_argument("--weights", help="checkpoint file (default: $OPENFOLD3_OB0_CKPT or $OPENFOLD3_CKPT)")
    ap.add_argument(
        "--mode",
        default="big",
        choices=["off", "exact", "fast", "big"],
        help="optimization mode (default: %(default)s)",
    )
    ap.add_argument("--config", default="h100", help="GPU type, as named in the kit's configs/ (default: %(default)s)")
    args = ap.parse_args(argv)
    model = MODELS[args.model]
    args.seeds = range(args.first_seed, args.first_seed + args.pairs // SAMPLES_PER_SEED)
    if args.pairs < 1 or args.pairs % SAMPLES_PER_SEED or args.seeds[0] < 0 or args.seeds[-1] >= 2**32:
        ap.error("--pairs must be a positive multiple of 5, and all seeds must be between 0 and 2^32 - 1")
    if len(args.msa) > 2 or (args.max_rows is not None and args.max_rows < 2):
        ap.error("--msa takes one or two alignments, and --max-rows must be at least 2")
    weights = args.weights or os.environ.get(model["weights"], "")
    if not os.path.isfile(weights):
        ap.error(f"Could not find weights at {weights!r}. Pass --weights or set {model['weights']}.")
    args.weights, args.out, args.kit = Path(weights).absolute(), args.out.resolve(), HERE.parent / model["kit"]
    if not (args.kit / "run.sh").is_file():
        ap.error(f"Could not find {args.kit}/run.sh. Put {HERE.name}/ and {model['kit']}/ in the same directory.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"{args.out} exists and is not an empty directory")
    try:
        args.chains = [read_alignment(path, args.max_rows) for path in args.msa]
        check_checkpoint(args.weights, args.kit)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    return args


def read_alignment(path, max_rows):
    headers, text = {}, Path(path).read_text(encoding="utf-8-sig").replace("\0", "")
    if re.match(r"#\d+,\d", text):
        raise ValueError(
            f"{path} is a ColabFold alignment of several different chains. Make a separate alignment for each chain."
        )
    for record in re.split(r"(?m)^[ \t]*>", text)[1:]:
        header, _, lines = record.partition("\n")
        # HH-suite puts these annotations before the query
        if headers or not re.match(r"(ss|sa|aa)_(pred|conf|dssp)\b", header):
            headers.setdefault("".join(lines.split()), header)
    sequence = next(iter(headers), "")
    if not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
        raise ValueError(
            f"The first sequence in {path} must contain only the 20 standard amino acids, in "
            "upper case and without gaps."
        )
    if len(headers) < 2 or any(len(re.sub("[a-z]", "", row)) != len(sequence) for row in headers):
        raise ValueError(
            f"{path} is not an alignment. It needs at least two different sequences, all the same "
            "length (ignoring insertions)."
        )
    return sequence, "".join(f">{header}\n{row}\n" for row, header in list(headers.items())[:max_rows])


def through_proc(path):
    links = [(part.parent.resolve(strict=True), part.readlink()) for part in (path, *path.parents) if part.is_symlink()]
    return any(folder.is_relative_to("/proc") or through_proc(folder / target) for folder, target in links)


def check_checkpoint(path, kit):
    pinned = json.loads((kit / "stock" / "PINS.json").read_text())["weights"]
    with open(path, "rb") as fh:
        if through_proc(Path(path)):
            raise ValueError(f"Cannot verify {path} because it links through /proc. Use a copy of the file.")
        if hashlib.file_digest(fh, "sha256").hexdigest() not in (pinned["sha256"], pinned.get("registry_sha256")):
            print(
                f"WARNING: {path} does not match the expected SHA-256 for {pinned['file']}. Loading it anyway "
                "(tensors only, unless you set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, which lets the file run code).",
                file=sys.stderr,
            )


def temporary_directory():
    """Return a new directory that is removed at exit."""
    atexit.register(shutil.rmtree, path := Path(tempfile.mkdtemp()).absolute(), ignore_errors=True)
    return path


def prepare(args):
    """Write the input files and return the command that runs the kit."""
    inputs, chains = temporary_directory(), []
    for names, (sequence, alignment) in zip(["AB"] if len(args.chains) == 1 else "AB", args.chains):
        # OpenFold3 recognizes an alignment by its file name.
        msa = args.out / "input" / f"msa_{names}" / "colabfold_main.a3m"
        msa.parent.mkdir(parents=True)
        msa.write_text(alignment, encoding="utf-8")
        chains.append(
            dict(molecule_type="protein", chain_ids=list(names), sequence=sequence, main_msa_file_paths=[str(msa)])
        )
    query = dict(chains=chains, use_msas=True, use_main_msas=True, use_paired_msas=False)
    (inputs / "query.json").write_text(json.dumps(dict(queries=dict(pair=query), seeds=list(args.seeds))) + "\n")
    (inputs / "runner.yml").write_text(
        f"experiment_settings: {{seeds: {list(args.seeds)}}}\n"
        # The default of ten workers uses too much host memory.
        "data_module_args: {num_workers: 3}\n"
        "output_writer_settings: {write_full_confidence_scores: false}\n"
        "model_update: {custom: {architecture: {shared: {num_recycles: 3, diffusion: {no_full_rollout_steps: 200}}}}}\n"
    )
    command = [
        "bash", args.kit / "run.sh", "pred", "--config", args.config, "--mode", args.mode,
        "--query-json", inputs / "query.json", "--runner-yaml", inputs / "runner.yml", "--output-dir", args.out,
        "--num-diffusion-samples", SAMPLES_PER_SEED, "--use-msa-server", "false", "--use-templates", "false",
    ]
    return [str(word) for word in command]


def main(argv=None):
    args = parse_args(argv)
    model, command, log = MODELS[args.model], prepare(args), args.out / "log.txt"
    chains = " and ".join(f"{sequence[:10]}... ({len(sequence)} residues)" for sequence, _ in args.chains)
    print(f"Predicting {args.pairs} pairs of {chains} with {model['name']}. Log: {log}", flush=True)
    env = {**os.environ, model["weights"]: str(args.weights), "PYTHONUNBUFFERED": "1"}
    env["OPENFOLD_CACHE"] = str(temporary_directory())  # Use an empty cache directory.
    if args.model == "openbind0" and env.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") not in ("1", "y", "yes", "true"):
        env.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
    if args.mode in ("fast", "big"):
        # Use the kit's Triton triangle kernels, which this method was tested with.
        env["MODEL_OPT_LEVERS_OFF"] = "triatt_provider,trimul_provider," + env.get("MODEL_OPT_LEVERS_OFF", "")
    with open(log, "w") as fh:
        kit = subprocess.Popen(
            command, env=env, cwd=HERE / "data", stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, start_new_session=True
        )
    try:
        code = kit.wait()
    except (KeyboardInterrupt, SystemExit):
        # Kill the whole group, so that the kit's child processes stop too.
        os.killpg(kit.pid, signal.SIGKILL)
        raise
    for line in dict.fromkeys(log.read_text(errors="replace").splitlines()):
        # Show warnings and fallbacks, except the template layers' expected one.
        if re.search(r"\] WARNING|WARNING: |[Ff]alling back(?!.*c:64x64)", line):
            print(line, file=sys.stderr)
    made = len(list(args.out.glob("pair/seed_*/*_model.cif*")))
    if code or made < args.pairs:
        lines = [line[:300] for line in log.read_text(errors="replace").splitlines() if " LEVER " not in line]
        print(*lines[-40:], sep="\n", file=sys.stderr)
        print(
            f"The run failed after {made} of {args.pairs} pairs (the model exited with code {code}). See {log}",
            file=sys.stderr,
        )
        return 1
    print(f"Wrote {made} pairs to {args.out}")
    return 0


if __name__ == "__main__":
    for name in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(name) == signal.SIG_DFL:  # Keep handlers set by the caller, such as nohup's ignored SIGHUP.
            signal.signal(name, lambda *_: sys.exit(1))
    sys.exit(main())
