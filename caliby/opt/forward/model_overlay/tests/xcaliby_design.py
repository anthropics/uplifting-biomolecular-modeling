#!/usr/bin/env python3
"""Design sequences for protein structures with Caliby's Python API.

Example:
  MODEL_PARAMS_DIR=/path/to/weights python xcaliby_design.py --inputs a.pdb b.cif --out_dir out

Most of the options that --help lists are Caliby's own, and keep Caliby's defaults.
Use --seed to set the random seed, and add --det 1 to make cuDNN deterministic as well, following
caliby's scripts' deterministic recipe (caliby/eval/sampling/seq_des.py:22-24).

With --ensemble, Protpardelle-1c first generates conformers of each input, and Caliby designs on that ensemble.
An ensemble has up to --max_num_conformers structures (default 32). The input structure is one of them, unless
you pass --include_primary_conformer false.
This is the protocol of Caliby's seq_des_ensemble.py, with its process_conformer_dirs.

Files written to --out_dir:
  seq_des_outputs.csv   the outputs table exactly as caliby's seq_des.py / seq_des_ensemble.py write it
  raw/                  the designed structures
  cleaned/              the cleaned input structures
  ensembles/            the generated conformers (with --ensemble)
  timing.json           the run times and settings

If you reuse an output directory, structures with the same file names are overwritten.
"""

import argparse, collections, contextlib, filecmp, gzip, json, os, re, sys, time

MAX_NUM_CONFORMERS = 32  # Default follows caliby/configs/eval/sampling/seq_des_ensemble.yaml max_num_conformers.


def bool_word(s):
    v = str(s).strip().lower()
    if v in ("true", "1", "yes"):
        return True
    if v in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true|false, got {s!r}")


def given(ns, **names):
    return {kw: getattr(ns, opt) for opt, kw in names.items() if getattr(ns, opt) is not None}


def text_of(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", errors="replace") as fh:
        return fh.read()


def protein_chains(path):
    text = text_of(path)
    columns, atoms = (
        re.findall(r"\n_atom_site\.(\S+)", text),
        [line for line in text.splitlines() if " CA " in line and line.startswith("ATOM")],
    )
    if "label_asym_id" not in columns:
        return sorted({line[21:22].strip() or "A" for line in atoms})
    at = columns.index("label_asym_id")
    names = list(dict.fromkeys(name for line in atoms for name in line.split()[at : at + 1]))
    return names if "\n_entity." in text and "\n_entity_poly." in text else sorted(names)


def chains_as_read(paths):
    from caliby.eval.eval_utils.inference_dataloader import InferenceDataLoader

    while paths:
        try:
            for batch in InferenceDataLoader(paths, data_cfg=None, device="cpu", batch_size=1, num_workers=2):
                (atoms,), paths = batch["atom_array"], paths[1:]
                yield [copy.rpartition("_")[0] for copy in dict.fromkeys(atoms.chain_iid[atoms.occupancy > 0])]
        except ValueError:
            paths = paths[1:]
            yield None


def loses_residues(path):
    with contextlib.suppress(OSError, ValueError):
        text = text_of(path)
        atom, chain, number = map(
            re.findall(r"\n_atom_site\.(\S+)", text).index, ("label_atom_id", "label_asym_id", "label_seq_id")
        )
        rows = [
            row
            for line in text.splitlines()
            if " CA " in line and line.startswith(("ATOM", "HETATM")) and (row := line.split())[atom] == "CA"
        ]
        runs = collections.Counter((row[chain], int(row[number]) - i) for i, row in enumerate(rows))
        return any(row[number] == "-1" for row in rows) or min(runs.values()) < 5


def inputs_to_leave_uncleaned(rows, inputs, cleaned, single=False):
    """Yield (key, path) of inputs that should be designed without cleaning."""
    paths, copies = (
        {os.path.splitext(os.path.basename(path))[0]: path for path in files} for files in (inputs, cleaned)
    )
    rows, lossy = (
        {row.get("pdb_key"): row for row in rows},
        {key for key in paths if single and loses_residues(copies[key])},
    )
    own = {key: protein_chains(path) for key, path in paths.items() if key in rows or key in lossy}
    unsure = [
        key
        for key, chains in own.items()
        if key in lossy
        or len(chains) != 1
        and (len(chains) != len(protein_chains(copies[key])) or "_pdbx_struct_assembly_gen." in text_of(paths[key]))
    ]
    read = dict(zip(unsure, chains_as_read([paths[key] for key in unsure])))
    for key in own:
        chains = read.get(key) or own[key]
        named = {
            term.strip()[:1]
            for column, text in rows.get(key, {}).items()
            if column != "pdb_key" and isinstance(text, str)
            for term in re.split("[,|]", text)
        }
        renamed = named - {"", *(chain for i, chain in enumerate(chains) if chain == chr(ord("A") + i))}
        # A row naming a chain absent from the input already uses the cleaned chain names.
        if absent := named - {"", *own[key], *chains}:
            print(
                f"[caliby-opt] WARNING: The constraints name chain {min(absent)}, but the chains of {paths[key]} are "
                f"{', '.join(chains)}. Applying them to its copy in cleaned/, whose chains are lettered from A.",
                file=sys.stderr,
            )
        if named <= {"", *own[key], *chains} and (
            renamed or key in lossy and read[key] and len({*chains}) == len(chains)
        ):
            yield key, paths[key]
        elif key in lossy:
            print(
                f"[caliby-opt] WARNING: The designs for {paths[key]} will be missing some residues, because residues "
                "numbered -1 and segments shorter than five residues are dropped after cleaning.",
                file=sys.stderr,
            )


def is_in(folder, path):
    """Return whether `folder` holds this file. Compare contents, since links and mounts give a file several paths."""
    namesakes = {os.path.join(folder, os.path.basename(each)) for each in (path, os.path.realpath(path))}
    return any(os.path.isfile(each) and filecmp.cmp(path, each) for each in namesakes)


def folder_for_cleaning(inputs, out_dir):
    """Return cleaned/ in `out_dir`, or a new folder if that one holds an input, which cleaning could overwrite."""
    folder = os.path.join(out_dir, "cleaned")
    if any(is_in(folder, path) or is_in(f"{folder}/as_read", path) for path in inputs):
        new = f"{folder}.{os.urandom(4).hex()}"
        print(f"[caliby-opt] NOTE: {folder} contains an input, so the cleaned copies go to {new}.", file=sys.stderr)
        return new
    return folder


def as_caliby_reads_it(path, out):
    from caliby.eval.eval_utils.seq_des_utils import get_sd_example, to_cif_string

    atoms = get_sd_example(path, None)["atom_array"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(to_cif_string(atoms[atoms.occupancy > 0], include_nan_coords=False))
    return out


def rows_missing(table, names):
    if missing := sorted(set(names) - set(table["pdb_key"])):
        return (
            f"[caliby-opt] WARNING: The constraints have no row for {len(missing)} of the {len(names)} inputs, so "
            f"those are designed without constraints. The first missing pdb_key is {missing[0]!r}."
            + " The pdb_key values were read as numbers, so they cannot match a file name. Use "
            "names that are not numbers." * (table["pdb_key"].dtype.kind in "iuf")
        )


def write_table(res, path):
    import pandas as pd

    while True:  # Concurrent calls may write the same table at once.
        with contextlib.suppress(FileExistsError):
            # As in caliby/eval/sampling/seq_des.py:63-64 / seq_des_ensemble.py:77-78, but with mode "x".
            return pd.DataFrame(res).to_csv(path, index=False, mode="x")
        with contextlib.suppress(FileNotFoundError):
            os.replace(path, kept := f"{path}.{os.urandom(4).hex()}.old")
            print(
                "[caliby-opt] NOTE: --out_dir already had results from another run. That run's CSV was renamed to "
                f"{kept}, and any structures with the same file names were overwritten.",
                file=sys.stderr,
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--inputs", nargs="+", required=True, help='PDB or CIF files, or @FILE to read a JSON list of paths.'
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--seed", type=int, default=None, help='Random seed. Conformers for input i are generated with seed + i.'
    )
    ap.add_argument(
        "--det",
        type=int,
        default=0,
        choices=[0, 1],
        help="Set to 1 to make cuDNN deterministic, as Caliby's own scripts do. Needs --seed.",
    )
    ap.add_argument("--model_name", default=None, help='Caliby model name or path to a .ckpt file (default: caliby).')
    ap.add_argument("--device", default=None)
    ap.add_argument("--sampling_cfg_path", default=None)
    ap.add_argument("--num_seqs_per_pdb", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument(
        "--omit_aas", default=None, help='Amino acids to exclude, as comma-separated one-letter codes, e.g. C or C,G.'
    )
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--num_workers", type=int, default=None)
    ap.add_argument("--verbose", type=bool_word, default=None)
    ap.add_argument("--sampling_overrides", nargs="+", default=None, metavar="KEY=VALUE")
    ap.add_argument("--pos_constraint_csv", default=None)
    ap.add_argument("--use_primary_res_type", type=bool_word, default=None)
    ap.add_argument("--clean_workers", type=int, default=None, help='Workers for cleaning the input structures.')
    ap.add_argument(
        "--ensemble", action="store_true", help='Generate conformers for each input and design on the ensemble.'
    )
    ap.add_argument("--num_samples_per_pdb", type=int, default=None)
    ap.add_argument("--pp_batch_size", type=int, default=None, help='Conformers per Protpardelle-1c batch.')
    ap.add_argument("--sampling_yaml_path", default=None)
    ap.add_argument("--max_num_conformers", type=int, default=None)
    ap.add_argument("--include_primary_conformer", type=bool_word, default=None)
    a = ap.parse_args()
    if a.inputs[0].startswith("@"):
        a.inputs = json.load(open(a.inputs[0][1:]))
    if a.det and a.seed is None:
        sys.exit("--det 1 needs --seed")
    os.makedirs(a.out_dir, exist_ok=True)
    t_all = time.time()
    import torch
    import lightning as L
    import pandas as pd
    from caliby import clean_pdbs, load_model

    if a.det:  # Deterministic cuDNN settings, as in caliby/eval/sampling/seq_des.py:23-24.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    t0 = time.time()
    clean_dir = folder_for_cleaning(a.inputs, a.out_dir)
    cleaned = clean_pdbs(sorted(a.inputs), out_dir=clean_dir, **given(a, clean_workers="num_workers"))
    clean_s = time.time() - t0
    t0 = time.time()
    model = load_model(**given(a, model_name="model_name", device="device", sampling_cfg_path="sampling_cfg_path"))
    load_s = time.time() - t0
    skw = given(
        a,
        num_seqs_per_pdb="num_seqs_per_pdb",
        batch_size="batch_size",
        temperature="temperature",
        num_workers="num_workers",
        verbose="verbose",
    )
    if a.omit_aas is not None:
        skw["omit_aas"] = [x for x in a.omit_aas.split(",") if x] or None
    if a.sampling_overrides:
        from omegaconf import OmegaConf

        skw["sampling_overrides"] = OmegaConf.to_container(
            OmegaConf.from_dotlist(list(a.sampling_overrides)), resolve=True
        )
    fast = "caliby_opt" in sys.modules and sys.modules["caliby_opt"].status().get("mode") == "fast"
    # In `fast` mode, read keys as text so that names like 0001 and NA match their files.
    cons = (  # Constraint loading follows caliby/eval/sampling/seq_des.py:41-44.
        pd.read_csv(a.pos_constraint_csv, converters={"pdb_key": str} if fast else None)
        if a.pos_constraint_csv
        else None
    )
    if (
        about_rows := cons is not None
        and "pdb_key" in cons
        and rows_missing(cons, [os.path.splitext(os.path.basename(c))[0] for c in cleaned])
    ):
        print(about_rows, file=sys.stderr)
    if as_given := dict(
        inputs_to_leave_uncleaned([] if cons is None else cons.to_dict("records"), a.inputs, cleaned, not a.ensemble)
    ):
        print(
            f"[caliby-opt] NOTE: Designing {len(as_given)} of {len(cleaned)} inputs without cleaning, because "
            "cleaning would drop residues or rename chains used in the constraints. The first is "
            f"{min(as_given.values())}. If one of them fails, rerun with its copy in cleaned/ as --input and a new "
            "--out_dir, and use that copy's chain names in the constraints.",
            file=sys.stderr,
        )
        if a.ensemble:
            as_given = {
                key: as_caliby_reads_it(path, os.path.join(clean_dir, "as_read", key + ".cif"))
                for key, path in as_given.items()
            }
        cleaned = [as_given.get(os.path.splitext(os.path.basename(c))[0], c) for c in cleaned]
    ens_s, ens_n, conf_hex = 0.0, 0, None
    if a.ensemble:
        import hashlib
        from natsort import natsorted  # Conformer order follows caliby's eval_setup_utils.process_conformer_dirs.
        from caliby import generate_ensembles
        from caliby.eval.eval_utils.eval_setup_utils import get_ensemble_constraint_df

        gkw = given(a, num_samples_per_pdb="num_samples_per_pdb", sampling_yaml_path="sampling_yaml_path")
        n_samp = gkw.get("num_samples_per_pdb", 32)  # Default from caliby/api.py generate_ensembles.
        if a.pp_batch_size is not None:
            gkw["batch_size"] = min(a.pp_batch_size, n_samp)
        elif n_samp < 8:
            gkw["batch_size"] = n_samp
        max_n = a.max_num_conformers if a.max_num_conformers is not None else MAX_NUM_CONFORMERS
        primary = True if a.include_primary_conformer is None else a.include_primary_conformer
        if cons is not None:  # Raise if no constraint key matches an input, as seq_des_ensemble.py does.
            get_ensemble_constraint_df(cons, {os.path.splitext(os.path.basename(c))[0]: [c] for c in cleaned})
        mappings, conf_sha = {}, hashlib.sha256()
        t0 = time.time()
        for i, c in enumerate(cleaned):
            stem = os.path.splitext(os.path.basename(c))[0]
            seed_kw = {"seed": a.seed + i} if a.seed is not None else {}
            conf = generate_ensembles([c], out_dir=os.path.join(a.out_dir, "ensembles", stem), **gkw, **seed_kw)
            samples = natsorted(conf.get(stem) or next(iter(conf.values())))
            for p in samples:
                conf_sha.update(open(p, "rb").read())
            members = ([c] + samples[: max_n - 1]) if primary else samples[:max_n]
            mappings[stem] = {stem: members}
            ens_n = max(ens_n, len(members))
        ens_s = time.time() - t0
        conf_hex = conf_sha.hexdigest()
        ekw = dict(skw, **given(a, use_primary_res_type="use_primary_res_type"))
        if a.seed is not None:
            L.seed_everything(a.seed)
        t0 = time.time()
        res = {}
        for stem, mapping in mappings.items():
            # Expand the input's constraint row to its conformers, as in seq_des_ensemble.py.
            pc = (
                get_ensemble_constraint_df(cons, mapping)
                if cons is not None and (cons["pdb_key"] == stem).any()
                else None
            )
            r = model.ensemble_sample(
                mapping, out_dir=os.path.join(a.out_dir, "raw", stem), pos_constraint_df=pc, **ekw
            )
            for k, v in r.items():
                res.setdefault(k, []).extend(list(v))
        design_s = time.time() - t0
    else:
        if a.seed is not None:
            L.seed_everything(a.seed)
        t0 = time.time()
        res = model.sample(cleaned, out_dir=os.path.join(a.out_dir, "raw"), pos_constraint_df=cons, **skw)
        design_s = time.time() - t0
    write_table(res, os.path.join(a.out_dir, "seq_des_outputs.csv"))
    opts = {k: v for k, v in vars(a).items() if k not in ("inputs", "out_dir") and v is not None and v is not False}
    info = {
        "n_inputs": len(a.inputs),
        "n_designs": len(res["seq"]),
        "clean_s": round(clean_s, 2),
        "model_load_s": round(load_s, 2),
        "design_call_s": round(design_s, 2),
        "ensemble_s": round(ens_s, 2),
        "ensemble_n": ens_n,
        "conformers_sha256": conf_hex,
        "total_s": round(time.time() - t_all, 2),
        "seed": a.seed,
        "det": a.det,
        "options": opts,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "env": {
            k: os.environ.get(k, "")
            for k in (
                "CALIBY_FAST_SAMPLER", "CALIBY_FAST_POTTS_PARAMS", "CALIBY_X_SPARSE_EXACT", "CALIBY_X_LCP",
                "CALIBY_X_CLEAN", "CALIBY_X_BG_CIF", "CALIBY_X_TIED_DET", "CALIBY_X_ENS_WORKERS", "CALIBY_X_PP_CACHE",
                "CALIBY_X_PP_NOSYNC", "CALIBY_X_PP_FASTPDB", "CALIBY_X_MULTISEQ", "CALIBY_X_CIF_WORKERS",
            )
        },
    }
    with open(os.path.join(a.out_dir, f"timing.{os.urandom(4).hex()}.tmp"), "w") as fh:
        json.dump(info, fh, indent=1)
    os.replace(fh.name, os.path.join(a.out_dir, "timing.json"))
    if about_rows:
        print(about_rows, file=sys.stderr)


if __name__ == "__main__":
    main()
