#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fold a whole AAV capsid (60 copies of one chain) on one GPU. Run this in the model's kit.

Exit code: 0 = done; 1 = the run failed; 2 = bad arguments; 3 = done, but the chosen sample is probably wrong.
"""

import argparse
import atexit
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import stat
import string
import subprocess
import sys
import tempfile
import time
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from capsid_template import thread  # noqa: E402
from capsid_window.windows import kabsch, site_group  # noqa: E402

MODELS = {
    "openfold3": dict(name="OpenFold3-p2", kit="openfold3", weights="OPENFOLD3_CKPT", model_seed=42, seeds=[67000]),
    "openbind0": dict(
        name="OpenBind-0", kit="openfold3_ob0", weights="OPENFOLD3_OB0_CKPT", model_seed=42, seeds=[67000]
    ),
    "esmfold2": dict(name="ESMFold2", kit="esmfold2", weights="HF_HOME", model_seed=44, seeds=[67001, 67002]),
}
N_CHAINS = 60
SAMPLES_PER_SEED = 2
ESM_WINDOW = [0, 19, 12, 26, 35]  # Capsid sites of the five chains in ESMFold2's prediction for AAV2 at model seed 44.
OVERLAP = 1000
UNLIKE = 6.0  # C-alpha RMSD (A) from the template above which a capsid is flagged.
SMALLEST = 0.97  # Minimum shell radius relative to the template's.
TAIL = 5
CHAINS = [a + b for a in ("", "A", "B") for b in string.ascii_uppercase][:N_CHAINS]
# Heavy atoms per residue in the models' order, without OXT.
ATOMS = {
    letter: f"N CA C O {side}".split()
    for letter, side in dict(
        A="CB",
        R="CB CG CD NE CZ NH1 NH2",
        N="CB CG OD1 ND2",
        D="CB CG OD1 OD2",
        C="CB SG",
        Q="CB CG CD OE1 NE2",
        E="CB CG CD OE1 OE2",
        G="",
        H="CB CG ND1 CD2 CE1 NE2",
        I="CB CG1 CG2 CD1",
        L="CB CG CD1 CD2",
        K="CB CG CD CE NZ",
        M="CB CG SD CE",
        F="CB CG CD1 CD2 CE1 CE2 CZ",
        P="CB CG CD",
        S="CB OG",
        T="CB OG1 CG2",
        W="CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
        Y="CB CG CD1 CD2 CE1 CE2 CZ OH",
        V="CB CG1 CG2",
    ).items()
}


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument(
        "--msa",
        required=True,
        type=Path,
        action="append",
        help="alignment (.a3m) with the capsid protein as its first sequence",
    )
    ap.add_argument("--out", required=True, type=Path, help="output directory (must be new or empty)")
    ap.add_argument("--template", action="store_true", help="use the five-chain AAV2 template (not with esmfold2)")
    ap.add_argument(
        "--keep-tail",
        action="store_true",
        help="keep N-terminal residues before the ordered region (can make the shell too large or exceed GPU memory)",
    )
    ap.add_argument(
        "--weights",
        help=(
            "checkpoint file, or weights directory for esmfold2 (default: $OPENFOLD3_CKPT, "
            "$OPENFOLD3_OB0_CKPT or $HF_HOME)"
        ),
    )
    ap.add_argument(
        "--seeds", type=int, nargs="+", help="noise seeds, two samples each (default: 67000; esmfold2: 67001 67002)"
    )
    ap.add_argument(
        "--model-seed",
        type=int,
        help="random seed for the trunk (default: 42; esmfold2: 44). Giving one makes ESMFold2 repeat exactly",
    )
    ap.add_argument(
        "--search-sites",
        type=int,
        help="number of nearby sites to try when matching the five-chain prediction (default: 11; not with esmfold2)",
    )
    ap.add_argument(
        "--steps", type=int, default=200, help="sampling steps (default: 200; use fewer only for a quick test)"
    )
    args = ap.parse_args(argv)
    if len(args.msa) > 1:
        ap.error("Pass --msa only once. To fold several capsids, use fold_fast.py.")
    args.msa, model = args.msa[0], MODELS[args.model]
    if args.model == "esmfold2" and (args.template or args.search_sites is not None):
        ap.error("--template and --search-sites do not apply to esmfold2")
    args.seeds = sorted(set(args.seeds or model["seeds"]))
    args.repeatable = args.model_seed is not None
    args.model_seed = model["model_seed"] if args.model_seed is None else args.model_seed
    args.search_sites = 11 if args.search_sites is None else args.search_sites
    if args.steps < 2 or args.search_sites < 4:
        ap.error("--steps must be at least 2 and --search-sites at least 4")
    weights = args.weights or os.environ.get(model["weights"], "")
    if not (os.path.isdir if args.model == "esmfold2" else os.path.isfile)(weights):
        ap.error(f"Could not find weights at {weights!r}. Pass --weights or set {model['weights']}.")
    args.weights, args.out, args.kit = Path(weights).absolute(), args.out.resolve(), HERE.parent / model["kit"]
    if not (args.kit / "run.sh").is_file():
        ap.error(f"Could not find {args.kit}/run.sh. Put {HERE.name}/ and {model['kit']}/ in the same directory.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"{args.out} exists and is not an empty directory")
    try:
        args.sequence, args.alignment, args.left_out = read_chain(args.msa, args.keep_tail)
        if args.model != "esmfold2":
            check_openfold_version(args.kit)
            check_checkpoint(args.weights, args.kit)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    return args


def read_alignment(path):
    """Return the first sequence of an A3M file and its deduplicated records as text."""
    records, text = {}, Path(path).read_text(encoding="utf-8-sig").replace("\0", "")
    if re.match(r"#\d+,\d", text):
        raise ValueError(
            f"{path} is a ColabFold alignment of several different chains. Make a separate alignment for each chain."
        )
    for record in re.split(r"(?m)^[ \t]*>", text)[1:]:
        header, _, lines = record.partition("\n")
        if not records and re.match(r"(ss|sa|aa)_(pred|conf|dssp)\b", header):
            continue
        row = "".join(lines.split())
        records.setdefault("".join(letter for letter in row if not letter.islower()), (header, row))
    _, sequence = next(iter(records.values()), ("", ""))
    if not sequence or set(sequence) - set(ATOMS):
        raise ValueError(
            f"The first sequence in {path} must contain only the 20 standard amino acids, in "
            "upper case and without gaps."
        )
    if len(records) < 2 or any(len(columns) != len(sequence) for columns in records):
        raise ValueError(
            f"{path} is not an alignment. It needs at least two different sequences, all the same "
            "length (ignoring insertions)."
        )
    if not any("-" in columns for columns in records):
        print(
            f"WARNING: {path} has no gaps, so it does not look like an alignment. Only its first sequence will be "
            "folded, probably with lower accuracy.",
            file=sys.stderr,
        )
    return sequence, "".join(f">{header}\n{row}\n" for header, row in records.values())


@cache
def align_to_aav2(sequence):
    """Align a sequence to AAV2 and return (AAV2 CA coordinates, pairs, identical pairs).

    Identical pairs are empty unless the sequence looks like an AAV's.
    """
    chain = thread.read_structure(HERE / "data" / "template.cif")["A"]
    pairs = thread.align(sequence, aav2 := thread.sequence_of(chain))
    same = [(i, j) for i, j in pairs if sequence[i] == aav2[j]]
    offsets = [i - j for i, j in same]
    # Inserts and tails can match a few residues by chance.
    sure = [(i, j) for i, j in same if offsets.count(i - j) >= 10]
    return np.array([residue["atoms"]["CA"] for residue in chain]), pairs, sure if len(same) >= 0.4 * len(aav2) else []


def check_chain(sequence, name):
    """Warn about non-AAV chains, tails and long inserts."""
    _, pairs, same = align_to_aav2(sequence)
    extra = np.diff([-1, *(i for i, _ in pairs), len(sequence)]) - 1
    if not same:
        print(
            f"WARNING: {name} does not look like an AAV capsid protein, so the prediction will probably be wrong.",
            file=sys.stderr,
        )
    elif extra.sum() > 30 or extra.max() > 20 or extra[0] >= 5:
        print(
            f"WARNING: {name} has {extra.sum()} residues that do not align to the ordered region of AAV2. "
            "They may be misplaced, and the shell size may be wrong.",
            file=sys.stderr,
        )
        if extra.sum() > 30:
            return np.repeat(
                np.isin(range(len(sequence)), [i for i, _ in pairs]), [len(ATOMS[letter]) for letter in sequence]
            )
    else:
        for (i, j), (next_i, next_j) in zip(same, same[1:]):
            if (longer := (next_i - i) - (next_j - j)) > 5:
                print(
                    f"WARNING: The segment {sequence[i : next_i + 1]} in {name} is {longer} residues longer than in "
                    "AAV2. Such inserts are often misplaced by 3 to 12 A.",
                    file=sys.stderr,
                )
    return slice(None)


def relative_size(ca, sequence):
    """Return the shell radius of an AAV's C-alpha atoms [60, residues, 3] relative to AAV2's."""
    aav2, _, same = align_to_aav2(sequence)
    if not same:
        return 1
    own, theirs = np.transpose(same)
    return (
        np.linalg.norm(ca[:, own] - ca[:, own].mean((0, 1)), axis=2).mean()
        / np.linalg.norm(aav2[theirs], axis=1).mean()
    )


def unlike_aav2(ca, sequence):
    """Return whether an AAV's C-alpha atoms [60, residues, 3] are not arranged like AAV2."""
    aav2, _, same = align_to_aav2(sequence)
    if not same:
        return False
    own, theirs = np.transpose(same)
    x, usual = (
        ca[:, own] - ca[:, own].mean((0, 1)),
        aav2[theirs] @ np.swapaxes(site_group(np.loadtxt(HERE / "data" / "sites.tsv"))[0], 1, 2),
    )
    if (
        not np.isfinite(x).all()
        or relative_size(ca, sequence) < SMALLEST
        or any(kabsch(chain, usual[0])[2] > UNLIKE for chain in x)
    ):
        return True
    for chain in x[::12]:
        R = kabsch(np.r_[chain, -chain], np.r_[usual[0], -usual[0]])[0]
        for _ in range(2):
            nearest = x[np.linalg.norm(usual.mean(1)[:, None] - x.mean(1) @ R.T, axis=2).argmin(1)]
            R, t, rmsd = kabsch(nearest.reshape(-1, 3), usual.reshape(-1, 3))
        if rmsd <= UNLIKE and ((nearest @ R.T + t - usual) ** 2).sum(2).mean(1).max() <= (2 * UNLIKE) ** 2:
            return False
    return True


def read_chain(path, keep_tail):
    """Read an alignment, dropping an AAV's N-terminal tail unless `keep_tail` is set."""
    sequence, alignment = read_alignment(path)
    _, pairs, same = align_to_aav2(sequence)
    if keep_tail or not same or (n := pairs[0][0]) < TAIL:
        return sequence, alignment, 0
    print(
        f"WARNING: {path.stem} has {n} residues before the ordered region. Removing them (fold.py and fold_fast.py "
        "can keep them with --keep-tail).",
        file=sys.stderr,
    )
    records = {}
    for header, row in re.findall(r"(.*)\n(.*)\n", alignment):
        row = "".join(re.findall("[^a-z][a-z]*", row)[n:])
        records.setdefault(re.sub("[a-z]", "", row), f"{header}\n{row}\n")
    return sequence[n:], "".join(records.values()), n


def check_capsid(path):
    """Return exit code 3 if the file holds an AAV capsid unlike AAV2's, else 0."""
    chains = list(thread.read_structure(path).values())
    if not align_to_aav2(sequence := thread.sequence_of(chains[0]))[2]:
        return 0
    check_chain(sequence, path)
    if unlike_aav2(np.array([[residue["atoms"]["CA"] for residue in chain] for chain in chains], float), sequence):
        print(
            f"The chains in {path} are not arranged like those of AAV2, so the prediction is probably wrong.",
            file=sys.stderr,
        )
        return 3
    return 0


def check_openfold_version(kit):
    pinned = json.loads((kit / "stock" / "PINS.json").read_text())["openfold3_version"]
    try:
        found = importlib.metadata.version("openfold3")
    except importlib.metadata.PackageNotFoundError:
        found = "none"
    if found != pinned:
        raise ValueError(f"This model needs openfold3 {pinned} (installed: {found}). Run this in the {kit.name} kit.")


def through_proc(path):
    """Return whether the path follows a symlink within /proc."""
    links = [(part.parent.resolve(strict=True), part.readlink()) for part in (path, *path.parents) if part.is_symlink()]
    return any(folder.is_relative_to("/proc") or through_proc(folder / target) for folder, target in links)


def check_checkpoint(path, kit):
    """Warn unless the checkpoint has the kit's pinned SHA-256."""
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


def allocator_settings():
    """Return a default PYTORCH_CUDA_ALLOC_CONF that includes PYTORCH_ALLOC_CONF.

    PyTorch ignores PYTORCH_ALLOC_CONF once PYTORCH_CUDA_ALLOC_CONF is set.
    """
    theirs = os.environ.get("PYTORCH_ALLOC_CONF", "").replace(" ", "")
    if "max_split_size_mb" in theirs and "expandable_segments:False" not in theirs:
        print(
            "WARNING: Ignoring PYTORCH_ALLOC_CONF, because max_split_size_mb can use far more GPU memory "
            "with expandable segments.",
            file=sys.stderr,
        )
        del os.environ["PYTORCH_ALLOC_CONF"]
    return f"expandable_segments:True,{os.environ.get('PYTORCH_ALLOC_CONF', '')}".rstrip(",")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1) + "\n")


def temporary_directory():
    """Return a new directory that is removed at exit."""
    atexit.register(shutil.rmtree, path := Path(tempfile.mkdtemp()).absolute(), ignore_errors=True)
    return path


def prepare(args):
    """Write the input files and return the model's command and environment."""
    inputs = args.out / "input"
    msa = inputs / "msa" / "colabfold_main.a3m"  # OpenFold3 recognizes an MSA by its file name.
    msa.parent.mkdir(parents=True)
    msa.write_text(args.alignment)
    sites = np.loadtxt(HERE / "data" / "sites.tsv", dtype=np.float32)
    atoms = [len(ATOMS[letter]) for letter in args.sequence]
    # Atom indices, possibly excluding residues unaligned to AAV2.
    held = np.arange(sum(atoms))[check_chain(args.sequence, args.msa.stem)]
    command, variables, config = (prepare_esmfold2 if args.model == "esmfold2" else prepare_openfold)(
        args, temporary_directory(), msa
    )
    write_json(
        inputs / "sampler.json",
        dict(
            config,
            out=str(args.out),
            seeds=args.seeds,
            samples=SAMPLES_PER_SEED,
            sites=sites.tolist(),
            atoms=atoms,
            held=held.tolist(),
            unshift=len(held) < sum(atoms) or args.model == "openbind0",
        ),
    )
    # Ignore any optimization mode set in the caller's environment.
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "ESMFOLD2_OPT" and not k.startswith(("CAPSID_", "OPENFOLD3_OPT", "OPENFOLD3_OB0_OPT"))
    }
    env = {
        "PYTHONHASHSEED": "0",
        "PYTHONUNBUFFERED": "1",
        "CAPSID_WINDOW_CONFIG": inputs / "sampler.json",
        **env,
        **variables,
    }
    paths = [HERE / "src" / "esm_hook" if args.model == "esmfold2" else None, HERE / "src", env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in paths if p)
    # Use an empty cache, since OpenBind-0 reads settings from runner.yml in OPENFOLD_CACHE.
    env["OPENFOLD_CACHE"] = temporary_directory()
    if args.model == "openbind0" and env.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") not in ("1", "y", "yes", "true"):
        env.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
    return [str(word) for word in command], {k: str(v) for k, v in env.items()}


def prepare_openfold(args, inputs, msa):
    import yaml

    chains = [
        dict(molecule_type="protein", chain_ids=CHAINS[:5], sequence=args.sequence, main_msa_file_paths=[str(msa)])
    ]
    write_json(inputs / "query.json", dict(queries=dict(window=dict(chains=chains))))
    runner = yaml.safe_load((args.kit / "opt" / f"{args.kit.name}_opt" / "big_bf16_c16_predict.yml").read_bytes())
    runner.setdefault("experiment_settings", {})["seeds"] = [args.model_seed]
    shared = runner["model_update"]["custom"].setdefault("architecture", {}).setdefault("shared", {})
    shared.setdefault("diffusion", {})["no_full_rollout_steps"] = args.steps
    (inputs / "runner.yml").write_text(yaml.safe_dump(runner, sort_keys=False))

    template = str(inputs / "template.npz") if args.template else None
    if template:
        table, identity = thread.thread(
            list(thread.read_structure(HERE / "data" / "template.cif").values()), args.sequence
        )
        print(f"The sequence is {identity:.0%} identical to the AAV2 template.")
        np.savez(template, **table)
    command = [
        sys.executable, "-m", "capsid_window.run_stock", "--query-json", inputs / "query.json",
        "--output-dir", args.out / "window", "--inference-ckpt-path", args.weights,
        "--runner-yaml", inputs / "runner.yml", "--use-msa-server", "false", "--use-templates", "false",
        "--num-diffusion-samples", 1,
    ]
    same = align_to_aav2(args.sequence)[2]
    ordered = [same[0][0], same[-1][0] + 1] if same else [0, len(args.sequence)]
    return command, {}, dict(template=template, search_sites=args.search_sites, ordered=ordered)


def prepare_esmfold2(args, inputs, msa):
    chains = [dict(type="protein", id=name, sequence=args.sequence, msa=str(msa)) for name in CHAINS[:5]]
    write_json(inputs / "query.json", [dict(id="window", sequences=chains)])
    command = [
        "bash", args.kit / "run.sh", "pred", "--config", "h100", "--mode", "big", "--variant", "full_msa",
        "--input", inputs / "query.json", "--out_dir", args.out / "window", "--seeds", args.model_seed,
        "--num_diffusion_samples", SAMPLES_PER_SEED, "--num_sampling_steps", args.steps,
    ]
    # Use the same triangle multiplication kernel at every input size.
    env = dict(HF_HOME=args.weights, EF2_TRIMUL_TIER="tx_sm90a")
    return command, env, dict(window=ESM_WINDOW, repeatable=args.repeatable)


def hung_up(*_):
    """Handle SIGHUP like Ctrl-C, so finished samples are saved."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sys.stdout = sys.stderr = open(os.devnull, "w")
    sys.exit(1)


def run_model(command, env, out):
    # Keep SIGHUP ignored if nohup has set it, so the run survives.
    if signal.getsignal(signal.SIGHUP) == signal.SIG_DFL:
        signal.signal(signal.SIGHUP, hung_up)
    # Run in the data directory to keep the user's working directory off sys.path.
    with open(out / "log.txt", "w", buffering=1) as log, subprocess.Popen(
        command,
        env=env,
        cwd=HERE / "data",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as model:
        previous = signal.signal(signal.SIGTERM, lambda *_: model.kill())
        try:
            for line in model.stdout:
                log.write(line)
                # Show progress, warnings and fallbacks, except the template layers' expected one.
                if re.search(r"\] (RUN |STEP |WARNING)|WARNING: |[Ff]alling back(?!.*c:64x64)", line):
                    try:
                        print(line, end="", flush=True)
                    except OSError:  # Printing fails if a background job has lost its terminal.
                        sys.stdout = sys.stderr = open(os.devnull, "w")
            return model.wait()
        finally:
            model.kill()
            signal.signal(signal.SIGTERM, previous)


def why_stopped(out, template):
    error = (out / "error.txt").read_text() if (out / "error.txt").exists() else ""
    if "the five-chain check failed" in error:
        remedy = ("" if template else "--template, or ") + "--search-sites 16 with another --model-seed"
        return f"Could not reliably match the five-chain prediction to the capsid sites. Try {remedy}."
    return "\n".join((error or (out / "log.txt").read_text()).splitlines()[-40:])


def write_cif(path, xyz, sequence, model_name, left_out=0):
    """Write coordinates [60, atoms per chain, 3] as mmCIF, numbering residues from left_out + 1."""
    atoms = [(name, thread.T1[letter], i) for i, letter in enumerate(sequence, 1) for name in ATOMS[letter]]
    columns = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id "
        "pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
    )
    with open(path.with_name(f"{os.urandom(8).hex()}.part"), "x") as fh:  # Exclusive create does not follow a symlink.
        fh.write(
            f"data_capsid\n# Predicted by capsid_fold with {model_name}. Not an experimental structure.\n"
            "_entry.id capsid\n#\n"
            "_entity.id 1\n_entity.type polymer\n#\n_entity_poly.entity_id 1\n_entity_poly.type 'polypeptide(L)'\n"
            f"_entity_poly.pdbx_seq_one_letter_code {sequence}\n#\n"
        )
        fh.write(
            "loop_\n_struct_asym.id\n_struct_asym.entity_id\n" + "".join(f"{chain} 1\n" for chain in CHAINS) + "#\n"
        )
        fh.write("loop_\n" + "".join(f"_atom_site.{column}\n" for column in columns.split()))
        for c, chain in enumerate(CHAINS):
            for k, ((name, residue, i), (x, y, z)) in enumerate(zip(atoms, xyz[c].tolist()), c * len(atoms) + 1):
                fh.write(
                    f"ATOM {k} {name[0]} {name} . {residue} {chain} 1 {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 0.00 "
                    f"{left_out + i} {chain} 1\n"
                )
        fh.write("#\n")
    folder = os.open(path.parent, os.O_PATH)  # Hold the directory, so that it cannot be swapped after the check.
    if os.access(path.name, os.F_OK, dir_fd=folder) and stat.S_ISREG(os.lstat(path.name, dir_fd=folder).st_mode):
        print(f"WARNING: {path} appeared during the run, so this result is in {fh.name} instead.", file=sys.stderr)
    else:  # Leave no partial file at `path` if the run is interrupted.
        os.replace(Path(fh.name).name, path.name, src_dir_fd=folder, dst_dir_fd=folder)
    os.close(folder)


def write_chosen(sample):
    with open(sample.with_name("chosen.part"), "xb") as fh:  # Exclusive create does not follow a symlink.
        with open(os.open(sample, os.O_RDONLY | os.O_NOFOLLOW), "rb") as source:
            fh.write(source.read())
    os.replace(fh.name, sample.with_name("chosen.cif"))


def close_pairs(ca):
    """Count C-alpha pairs in different chains closer than 3 A."""
    xyz, length = ca.reshape(-1, 3), ca.shape[1]
    i, j = cKDTree(xyz).query_pairs(3.01, output_type="ndarray").T
    return int(((i // length != j // length) & (np.linalg.norm(xyz[i] - xyz[j], axis=1) < 3)).sum())


def collect(args):
    is_ca = np.array([name == "CA" for letter in args.sequence for name in ATOMS[letter]])
    samples = []
    for seed in args.seeds:
        if not (saved := args.out / f"seed_{seed}.npy").exists():
            continue
        for xyz in np.load(saved).astype(np.float64).round(3):
            if not np.isfinite(xyz).all():
                print(f"A sample from seed {seed} has NaN or infinite coordinates.", file=sys.stderr)
                continue
            name = f"sample_{len(samples)}.cif"
            write_cif(args.out / name, xyz, args.sequence, MODELS[args.model]["name"], args.left_out)
            count = close_pairs(xyz[:, is_ca])
            unlike = unlike_aav2(xyz[:, is_ca], args.sequence)
            samples.append(dict(file=name, seed=seed, close_pairs=count, unlike_aav2=unlike))
            print(
                f"{name}: {count} C-alpha pairs of different chains closer than 3 A"
                + "; not arranged like AAV2" * unlike
            )
            if not unlike and (size := relative_size(xyz[:, is_ca], args.sequence)) > 1.02:
                print(f"WARNING: {name} is {size - 1:.1%} wider than AAV2, so it may be too large.", file=sys.stderr)
        saved.unlink()
    return samples


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    command, env = prepare(args)
    print(
        f"Folding {N_CHAINS} x {len(args.sequence)} residues with {MODELS[args.model]['name']}. "
        f"Log: {args.out / 'log.txt'}",
        flush=True,
    )
    try:
        code = run_model(command, env, args.out)
    finally:  # Keep finished samples even after Ctrl-C.
        samples, wanted = collect(args), SAMPLES_PER_SEED * len(args.seeds)
    if code or len(samples) < wanted or (args.out / "error.txt").exists():
        print(why_stopped(args.out, args.template), file=sys.stderr)
        print(
            f"The run failed after {len(samples)} of {wanted} samples (the model exited with code {code}). "
            f"See {args.out / 'log.txt'}",
            file=sys.stderr,
        )
        return 1
    chosen = min(samples, key=lambda sample: sample["close_pairs"]) if args.model == "esmfold2" else samples[0]
    overlap = chosen["close_pairs"] >= OVERLAP
    write_chosen(args.out / chosen["file"])
    write_json(
        args.out / "result.json",
        dict(
            model=args.model,
            template=args.template,
            model_seed=args.model_seed,
            steps=args.steps,
            left_out=args.left_out,
            seconds=round(time.time() - start),
            samples=samples,
            chosen=chosen["file"],
            overlap=overlap,
        ),
    )
    print(f"Chose {chosen['file']} and copied it to {args.out / 'chosen.cif'}")
    if overlap or chosen["unlike_aav2"]:
        fault = "overlap" if overlap else "are not arranged like those of AAV2"
        remedy = "other --seeds" if args.model == "esmfold2" or args.template else "--template"
        remedy += " with another --model-seed" * (args.model == "esmfold2")
        print(f"The chains in the chosen sample {fault}, so it is probably wrong. Try {remedy}.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
