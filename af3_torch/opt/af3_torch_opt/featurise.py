#!/usr/bin/env python
"""Convert AlphaFold 3 input JSON files into model features. This is the first step of "run.sh pred".

    python featurise.py --item NAME=INPUT_JSON=WORK_DIR [--item ...] --repo_dir DIR --report FILE [OPTIONS]

Use the Python of the JAX environment ($AF3_TORCH_JAX_PY). No GPU or weights are needed. Each seed in an input's
modelSeeds gets a folder WORK_DIR/seed-<seed>/ with batch.npz and batch.pkl.

By default, AlphaFold 3's data pipeline first searches for any missing MSAs and templates. Its options, such as
--db_dir, --max_template_date, --jackhmmer_n_cpu and --nhmmer_n_cpu, work as in run_alphafold.py.

    --run_data_pipeline 0   Skip the search.
    --run_inference 0       Run only the search, and save the result as WORK_DIR/<job name>_data.json.
    --buckets SIZES         Token padding: none (the default), tile:64 (to a multiple of 64) or a list such as 256,512.
    --stream 1              Mark each seed as ready once it is written, so that the model can start on it.

If an input fails, the rest are still processed, the error goes into the report, and the exit code is 1.
"""

import argparse
import copy
import datetime
import errno
import json
import os
import pathlib
import pickle
import shutil
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_stream as PS  # noqa: E402
import traps  # noqa: E402

# Data pipeline flags passed through from the CLI.
# Must list the same flags as cli.STOCK_PIPELINE_STRINGS and cli.STOCK_PIPELINE_INTS.
PIPELINE_FLAGS = (
    "db_dir", "jackhmmer_binary_path", "nhmmer_binary_path", "hmmalign_binary_path", "hmmsearch_binary_path",
    "hmmbuild_binary_path", "small_bfd_database_path", "mgnify_database_path", "uniprot_cluster_annot_database_path",
    "uniref90_database_path", "ntrna_database_path", "rfam_database_path", "rna_central_database_path",
    "pdb_database_path", "seqres_database_path", "max_template_date", "jackhmmer_n_cpu", "nhmmer_n_cpu",
)


def pipeline_config(args, ra):
    """Build a DataPipelineConfig the way the fork's run_alphafold.main does.

    Unset fields take the fork CLI's defaults. If a database is missing, use plain ${DB_DIR}
    substitution as xfold's CLI does.
    """
    import dataclasses, string
    from alphafold3.data import pipeline

    F = ra.flags.FLAGS
    db_dirs = tuple(args.db_dir) if args.db_dir else tuple(F["db_dir"].default)
    kw = {}
    for f in dataclasses.fields(pipeline.DataPipelineConfig):
        given = getattr(args, f.name, None)
        if given is not None:
            v = given
        elif f.name in F:
            v = F[f.name].default
        elif f.default is not dataclasses.MISSING:
            v = f.default
        else:
            raise SystemExit(
                f"featurise.py: DataPipelineConfig field {f.name!r} has no flag and no default. Check that "
                "sokrypton/alphafold3 is at the commit listed in stock/PINS.json."
            )
        if isinstance(v, os.PathLike):
            v = os.fspath(v)
        if f.name.endswith("_database_path") and isinstance(v, str):
            try:
                v = ra.replace_db_dir(v, list(db_dirs))
            except FileNotFoundError:  # Allow a missing database, since the inputs may not need it.
                v = string.Template(v).substitute(DB_DIR=db_dirs[0])
                if f.name == "pdb_database_path" and given is None:  # xfold defaults to a tar archive here.
                    v = next(
                        filter(os.path.exists, (os.path.join(d, "pdb_2022_09_28_mmcif_files.tar") for d in db_dirs)), v
                    )
        if f.name == "max_template_date" and isinstance(v, str):
            v = datetime.date.fromisoformat(v)
        kw[f.name] = v
    return pipeline.DataPipelineConfig(**kw)


def parse_item(spec):
    """Split 'NAME=<fold_input.json>=<work_dir>' into (name, json_path, work_dir)."""
    parts = PS.fields(spec)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"--item must be NAME=<fold_input.json>=<work_dir>, got {spec!r}")
    return parts[0], parts[1], parts[2]


NO_BUCKETS = "none"  # No bucketing: inputs are not padded.
TILE_BUCKETS = "tile:"
TILE_ROW_LEN = 8192


def parse_buckets(s):
    """Parse --buckets, where `tile:<k>` expands to multiples of k."""
    s = s.strip()
    if s.lower() == NO_BUCKETS:
        return None
    if s.lower().startswith(TILE_BUCKETS):
        k = int(s[len(TILE_BUCKETS) :])
        if k <= 0:
            raise ValueError(f"--buckets {s!r}: the tile must be a positive integer")
        return range(k, k * TILE_ROW_LEN + 1, k)
    b = tuple(int(x) for x in s.split(",") if x)
    if not b or list(b) != sorted(set(b)):
        raise ValueError(
            f"--buckets must be strictly increasing integers, {TILE_BUCKETS}<k> or {NO_BUCKETS!r}, got {s!r}"
        )
    return b


def buckets_word(buckets):
    if buckets is None:
        return None
    if isinstance(buckets, range):
        return f"{TILE_BUCKETS}{buckets.step}"
    return list(buckets)


def load_one_fold_input(json_path):
    """Load a file that contains exactly one fold input."""
    from alphafold3.common import folding_input

    fis = list(folding_input.load_fold_inputs_from_path(json_path))
    if len(fis) != 1:
        raise ValueError(f"{json_path}: {len(fis)} fold inputs in the file, but expected exactly one")
    return fis[0]


def own_ccd(user_ccd):
    """Build a Ccd without letting `user_ccd` affect other inputs."""
    from alphafold3.constants import chemical_components

    shared = chemical_components._load_ccd_pickle_cached
    chemical_components._load_ccd_pickle_cached = (lambda path: copy.copy(shared(path))) if user_ccd else shared
    try:
        return chemical_components.Ccd(user_ccd=user_ccd)
    finally:
        chemical_components._load_ccd_pickle_cached = shared


def keep_search(fi, work_dir):
    """Save the input with its search results for reruns."""
    (work := pathlib.Path(work_dir)).mkdir(parents=True, exist_ok=True)
    (work / "part").write_text(fi.to_json())
    path = (work / "part").rename(work / f"{work.name}.json")
    print(
        f"NOTE The search for {work.name} is kept in {path} until its results are written. If the prediction doesn't "
        "finish, pass that file as --json_path to skip the search.",
        flush=True,
    )


def featurise_one(
    json_path,
    work_dir,
    buckets,
    pipeline=None,
    run_inference=True,
    write_data_json=None,
    fold_input=None,
    on_seed=None,
    resolve_msa_overlaps=True,
    max_template_date=None,
):
    """Optionally run the data pipeline, then featurise one fold input for all its seeds.

    When streaming, pass the preloaded `fold_input`, because reloading a seedless input can draw a
    new random seed.
    """
    from alphafold3.data import featurisation
    from alphafold3.model.components import utils

    fi = given = fold_input if fold_input is not None else load_one_fold_input(json_path)
    t_pipe = None
    searched = pipeline is not None and any(
        getattr(chain, key, "") is None for chain in fi.chains for key in ("unpaired_msa", "paired_msa", "templates")
    )
    if pipeline is not None:  # Run the pipeline first, as in run_alphafold.process_fold_input.
        t0 = time.time()
        fi = pipeline.process(fi)
        t_pipe = round(time.time() - t0, 3)
    seeds = tuple(int(s) for s in fi.rng_seeds)
    if not seeds:
        raise ValueError(f"{json_path}: modelSeeds must contain at least one seed")
    # Pass the original and processed inputs, since the pipeline replaces unusual residues and may add templates.
    traps.note(os.path.basename(work_dir), given, fi)
    fi1 = fi
    if not run_inference:
        os.makedirs(work_dir, exist_ok=True)
        write_data_json(fi1, work_dir)
        return dict(
            seeds=list(seeds),
            pipeline_s=t_pipe,
            featurise_s=None,
            fold_input_name=fi.name,
            sanitised_name=fi1.sanitised_name(),
            data_json=os.path.join(work_dir, f"{fi1.sanitised_name()}_data.json"),
        )
    if searched:
        keep_search(fi, work_dir)
    t0 = time.time()
    examples = featurisation.featurise_input(
        fold_input=fi1,
        buckets=buckets,
        ccd=own_ccd(fi.user_ccd),
        verbose=False,
        resolve_msa_overlaps=resolve_msa_overlaps,
        ref_max_modified_date=datetime.date.fromisoformat(max_template_date or "2021-09-30"),
    )
    t_feat = time.time() - t0
    if len(examples) != len(seeds):
        raise RuntimeError(f"featurise_input returned {len(examples)} examples for {len(seeds)} seeds")
    row = dict(
        seeds=list(seeds),
        pipeline_s=t_pipe,
        featurise_s=round(t_feat, 3),
        fold_input_name=fi.name,
        sanitised_name=fi1.sanitised_name(),
    )
    for s, ex in zip(seeds, examples):
        n_tok = int(np.asarray(ex["seq_length"]))
        bucket = int(np.asarray(ex["token_index"]).shape[0])
        msa_rows = [int(x) for x in np.asarray(ex["msa"]).shape]
        ex_num = utils.remove_invalidly_typed_feats(ex)
        d = os.path.join(work_dir, f"seed-{s}")
        # Skip a repeated seed, whose files may be in use.
        if on_seed is not None and os.path.exists(os.path.join(d, PS.BATCH_READY)):
            continue
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "batch.npz"), **{k: np.asarray(v) for k, v in ex_num.items()})
        with open(os.path.join(d, "batch.pkl"), "wb") as f:
            pickle.dump(
                {
                    "name": fi.name,
                    "seed": int(s),
                    "example": ex,
                    "fold_input_json": os.path.abspath(json_path),
                    "fold_input": fi1,
                    "buckets": buckets_word(buckets),
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        if on_seed is not None:  # Mark the seed ready only after both of its files are closed.
            on_seed(d)
        row.update(n_tokens=n_tok, bucket=bucket, msa_rows=msa_rows, n_numeric_feats=len(ex_num), n_feats=len(ex))
    return row


def preload(items):
    """Load every fold input once, returning (loaded, failed) dicts keyed by name."""
    loaded, failed = {}, {}
    for name, json_path, work_dir in items:
        try:
            loaded[name] = load_one_fold_input(json_path)
        except Exception as e:
            failed[name] = dict(
                name=name,
                json=json_path,
                work_dir=work_dir,
                ok=False,
                error=f"{type(e).__name__}: {e}",
                traceback=traceback.format_exc()[-4000:],
            )
    return loaded, failed


def run(
    items,
    buckets,
    report_path,
    pipeline=None,
    run_inference=True,
    write_data_json=None,
    stream=False,
    resolve_msa_overlaps=True,
    max_template_date=None,
    may_stop=False,
):
    """Featurise every item and return the report dict."""
    if "KIT_CALLER_SAFEPATH" in os.environ:  # Only the search programs inherit this.
        os.environ["PYTHONSAFEPATH"] = os.environ["KIT_CALLER_SAFEPATH"]
    rows = []
    loaded, failed = preload(items) if stream else ({}, {})
    if stream:  # The parent process launches the model after reading the SEEDS line.
        PS.exit_with_parent()
        print(
            PS.seeds_line({name: [int(x) for x in loaded[name].rng_seeds] for name, _, _ in items if name in loaded}),
            flush=True,
        )
    held = 0
    for name, json_path, work_dir in items:
        if held and 0 < shutil.disk_usage(os.path.dirname(work_dir)).free < held:
            break
        PS.await_room([r["work_dir"] for r in rows if r["ok"]])
        row = dict(name=name, json=json_path, work_dir=work_dir, ok=False)
        try:
            if name in failed:
                row = failed.pop(name)
                raise _Preloaded()
            row.update(
                featurise_one(
                    json_path,
                    work_dir,
                    buckets,
                    pipeline=pipeline,
                    run_inference=run_inference,
                    write_data_json=write_data_json,
                    resolve_msa_overlaps=resolve_msa_overlaps,
                    max_template_date=max_template_date,
                    fold_input=loaded.get(name),
                    on_seed=(lambda d: PS.touch(os.path.join(d, PS.BATCH_READY))) if stream else None,
                )
            )
            row["ok"] = True
        except _Preloaded:
            pass
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            row["traceback"] = traceback.format_exc()[-4000:]
            # The free-space check above can't see quotas.
            if may_stop and getattr(e, "errno", None) in (errno.EDQUOT, errno.ENOSPC):
                pathlib.Path(work_dir, "part").unlink(missing_ok=True)
                ready = [k for k, r in enumerate(rows) if r["ok"]]
                keep = ready[(len(ready) - 1) // 2] + 1 if ready else len(rows)  # Postpone the newer half.
                for r in *rows[keep:], row:
                    for features in list(pathlib.Path(r["work_dir"]).glob("seed-*")):
                        shutil.rmtree(features, ignore_errors=True)
                if ready:
                    del rows[keep:]
                    break
        if stream:
            PS.touch(os.path.join(work_dir, PS.ITEM_OK if row["ok"] else PS.ITEM_FAILED))
        print(json.dumps({k: v for k, v in row.items() if k != "traceback"}), flush=True)
        rows.append(row)
        if may_stop:
            held += sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(work_dir) for f in files)
    jax_backend = None
    if "jax" in sys.modules:
        try:
            jax_backend = sys.modules["jax"].default_backend()
        except Exception as e:
            jax_backend = f"unavailable: {type(e).__name__}: {e}"
    report = dict(
        items=rows,
        later=[item[0] for item in items[len(rows) :]],
        ok=all(r["ok"] for r in rows),
        run_data_pipeline=int(pipeline is not None),
        run_inference=int(bool(run_inference)),
        buckets=buckets_word(buckets),
        jax_backend=jax_backend,
        jax_platforms_env=os.environ.get("JAX_PLATFORMS"),
        stream=int(bool(stream)),
    )
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1)
    return report


class _Preloaded(Exception):
    """Signal an item whose fold input already failed in preload()."""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", action="append", required=True, help="NAME=<fold_input.json>=<work_dir> (repeatable)")
    ap.add_argument("--resolve_msa_overlaps", type=int, choices=(0, 1), default=1, help="1 = remove unpaired MSA rows that are also in the paired MSA (default: 1)")
    ap.add_argument("--stream", type=int, choices=(0, 1), default=0, help="1 = mark each seed as ready as soon as it is done, so that the model can start early")
    ap.add_argument("--may_stop", type=int, choices=(0, 1), default=0, help="1 = stop once half the free disk space is used or a quota is reached, and list the remaining inputs in the report")
    ap.add_argument("--buckets", default=NO_BUCKETS, help="token counts to pad inputs to: none (no padding), tile:<k> (multiples of k), or a comma-separated list of increasing sizes")
    ap.add_argument("--report", required=True, help="path of the JSON report to write")
    ap.add_argument("--run_data_pipeline", type=int, choices=(0, 1), default=1, help="1 = search for MSAs and templates (default: 1)")
    ap.add_argument("--run_inference", type=int, choices=(0, 1), default=1, help="0 = only run the data pipeline, and write <name>_data.json to the item's directory")
    ap.add_argument("--repo_dir", default=None, help="path to the sokrypton/alphafold3 checkout that contains run_alphafold.py")
    for name in PIPELINE_FLAGS:
        if name == "db_dir":
            ap.add_argument("--db_dir", action="append", default=None, help="path to the directory that contains the databases (default: $HOME/public_databases). Can be repeated to search several directories in order")
        elif name.endswith("_n_cpu"):
            ap.add_argument(
                f"--{name}",
                type=int,
                default=None,
                help=f"number of CPUs for {name.removesuffix('_n_cpu')} (default: min(cpu_count, 8))",
            )
        else:
            ap.add_argument(f"--{name}", default=None, help=f"the same as --{name} in AlphaFold 3's run_alphafold.py")
    args = ap.parse_args(PS.arguments(argv))
    items = [parse_item(s) for s in args.item]
    if not args.run_inference and not args.run_data_pipeline:
        raise SystemExit("featurise.py: At least one of --run_inference or --run_data_pipeline must be set to true.")
    pipeline = write_data_json = None
    # Load the fork's run_alphafold for its flag defaults and JSON writer.
    if args.run_data_pipeline or not args.run_inference:
        if not args.repo_dir:
            raise SystemExit(
                "featurise.py: --repo_dir (the sokrypton/alphafold3 checkout) is required with "
                "--run_data_pipeline 1 or --run_inference 0"
            )
        from postprocess import load_run_alphafold

        ra = load_run_alphafold(args.repo_dir)
        if args.run_data_pipeline:
            from alphafold3.data import pipeline as _pipeline

            pipeline = _pipeline.DataPipeline(pipeline_config(args, ra))
        if not args.run_inference:
            write_data_json = ra.write_fold_input_json
    report = run(
        items,
        parse_buckets(args.buckets),
        args.report,
        pipeline=pipeline,
        run_inference=bool(args.run_inference),
        write_data_json=write_data_json,
        max_template_date=args.max_template_date,
        resolve_msa_overlaps=bool(args.resolve_msa_overlaps),
        may_stop=bool(args.may_stop),
        stream=bool(args.stream) and bool(args.run_inference),
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
