#!/usr/bin/env python
"""Write AlphaFold 3's output files from the model's raw results. This is the last step of "run.sh pred".

    python postprocess.py --item NAME=WORK_DIR=OUT_DIR [--item ...] --repo_dir DIR --report FILE
                          --opt_core DIR [--follow DIR]

Use the Python of the JAX environment ($AF3_TORCH_JAX_PY). No GPU is needed. Each WORK_DIR/seed-<seed>/ folder must
contain batch.pkl from featurise.py and result.npz from forward.py.

The structures, confidences and ranking scores are saved in OUT_DIR, in the layout that run_alphafold.py uses.
Earlier results of a job with the same name are overwritten.

With --follow, the script runs alongside the model and writes each item as soon as its results are ready.
It then deletes that item's WORK_DIR.

If an item fails, the rest are still processed, the error goes into the report, and the exit code is 1.
"""

import argparse
import contextlib
import importlib.util
import itertools
import json
import os
import pathlib
import pickle
import re
import shutil
import stat
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_stream as PS  # noqa: E402


def file_hasher(opt_core_dir):
    """Return the opt_core file hasher, adding `opt_core_dir` to sys.path first."""
    if opt_core_dir and opt_core_dir not in sys.path:
        sys.path.insert(0, opt_core_dir)
    from outputs import sha256  # noqa: E402

    return sha256


# Tensor rank of each confidence output, excluding the sample axis.
CONF_RANK = {
    "predicted_lddt": 2,
    "predicted_experimentally_resolved": 2,
    "full_pae": 2,
    "full_pde": 2,
    "average_pde": 0,
    "tmscore_adjusted_pae_global": 2,
    "tmscore_adjusted_pae_interface": 2,
}
REQUIRED_CONF = (
    "predicted_lddt",
    "full_pae",
    "full_pde",
    "average_pde",
    "tmscore_adjusted_pae_global",
    "tmscore_adjusted_pae_interface",
)
DISTOGRAM_KEYS = ("contact_probs", "bin_edges")
SEED_DIR = re.compile(r"^seed-(\d+)$")
SHA256 = None


def parse_item(spec):
    """Parse an --item spec into (name, work_dir, out_dir, seeds or None)."""
    parts = PS.fields(spec)
    if (
        len(parts) not in (3, 4)
        or not all(parts)
        or not all(re.fullmatch(r"\d+", s) for s in parts[3:] and parts[3].split(","))
    ):
        raise ValueError(f"--item must be NAME=<work_dir>=<out_dir>[=<seed>,<seed>,...], got {spec!r}")
    return parts[0], parts[1], parts[2], ([int(s) for s in parts[3].split(",")] if len(parts) == 4 else None)


def load_run_alphafold(repo_dir):
    """Import the fork's run_alphafold.py script as a module.

    Also sets the absl flag --of3_weights, which write_outputs reads.
    """
    path = os.path.join(repo_dir, "run_alphafold.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"run_alphafold.py not found under --repo_dir {repo_dir}")
    spec = importlib.util.spec_from_file_location("run_alphafold", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from absl import flags

    if flags.FLAGS.is_parsed():
        flags.FLAGS.of3_weights = True
    else:
        flags.FLAGS(["postprocess.py", "--of3_weights"])
    return mod


def build_result(z, conversions):
    """Convert result.npz arrays to a ModelResult dict with a leading sample axis.

    The layout follows alphafold3.model.model.Model.__call__ + ModelRunner.run_inference. Each
    conversion is appended to `conversions`.
    """
    xyz = np.asarray(z["atom_positions"])
    if xyz.dtype != np.float32:
        conversions.append(f"atom_positions {xyz.dtype} -> float32")
        xyz = xyz.astype(np.float32)
    if xyz.ndim == 3:
        conversions.append("atom_positions: sample axis added ([N,24,3] -> [1,N,24,3])")
        xyz = xyz[None]
    if xyz.ndim != 4 or xyz.shape[-1] != 3:
        raise ValueError(f"atom_positions must be [S,N,24,3], got {xyz.shape}")
    S = int(xyz.shape[0])
    result = {"diffusion_samples": {"atom_positions": xyz}, "distogram": {}}
    for k in z.files:
        if k.startswith("conf_"):
            key = k[len("conf_") :]
            arr = np.asarray(z[k])
            if arr.dtype.kind == "f" and arr.dtype != np.float32:
                conversions.append(f"{key} {arr.dtype} -> float32")
                arr = arr.astype(np.float32)
            rank = CONF_RANK.get(key)
            if rank is not None:
                if arr.ndim == rank:
                    if S != 1:
                        raise ValueError(
                            f"{key} has no sample axis (shape {arr.shape}) but atom_positions has {S} samples"
                        )
                    conversions.append(f"{key}: sample axis added ({arr.shape} -> {(1,) + arr.shape})")
                    arr = arr[None]
                elif not (arr.ndim == rank + 1 and arr.shape[0] == S):
                    raise ValueError(
                        f"{key}: expected {rank} dimensions, with an optional leading axis of {S} "
                        f"samples, got shape {arr.shape}"
                    )
            elif not (arr.ndim >= 1 and arr.shape[0] == S):
                if S != 1:
                    raise ValueError(
                        f"{key}: unknown confidence key with shape {arr.shape}; expected a leading axis of {S} samples"
                    )
                conversions.append(f"{key}: sample axis added ({arr.shape} -> {(1,) + arr.shape})")
                arr = arr[None]
            result[key] = arr
        elif k in DISTOGRAM_KEYS:
            result["distogram"][k] = np.asarray(z[k])
    missing = [k for k in REQUIRED_CONF if k not in result]
    if missing:
        raise KeyError(f"result.npz lacks conf_ keys {missing}")
    if "contact_probs" not in result["distogram"]:
        raise KeyError("result.npz lacks contact_probs")
    return result, S


def file_rows(out_dir):
    rows = []
    for dp, _, fns in os.walk(out_dir):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            # Another job may move files out of this folder while it is being listed.
            with contextlib.suppress(FileNotFoundError):
                rows.append(dict(path=os.path.relpath(p, out_dir), bytes=os.path.getsize(p), sha256=SHA256(p)))
    return sorted(rows, key=lambda r: r["path"])


def seed_dirs(work_dir):
    found = []
    for d in os.listdir(work_dir):
        m = SEED_DIR.match(d)
        if m and os.path.isfile(os.path.join(work_dir, d, "batch.pkl")):
            found.append((int(m.group(1)), os.path.join(work_dir, d)))
    if not found:
        raise FileNotFoundError(f"{work_dir}: no seed-<s>/batch.pkl")
    return sorted(found)


def results_for_seed(seed, d, RA, conversions):
    from alphafold3.model import model as af3_model

    with open(os.path.join(d, "batch.pkl"), "rb") as f:
        pk = pickle.load(f)
    for key in ("name", "seed", "example", "fold_input"):
        if key not in pk:
            raise KeyError(f"{d}/batch.pkl lacks {key!r}")
    if int(pk["seed"]) != seed:
        raise ValueError(f"{d}: batch.pkl seed {pk['seed']} != dir seed {seed}")
    z = np.load(os.path.join(d, "result.npz"))
    if "seed" in z.files and int(np.asarray(z["seed"]).reshape(-1)[0]) != seed:
        raise ValueError(f"{d}: result.npz seed {int(np.asarray(z['seed']).reshape(-1)[0])} != {seed}")
    result, S = build_result(z, conversions)
    if "model_id" not in z.files:
        raise KeyError(f"{d}: result.npz has no 'model_id' (forward.py writes the loaded model's identifier record)")
    result["__identifier__"] = np.asarray(z["model_id"]).tobytes()
    model_id_source = "result.npz:model_id"
    inference_results = list(
        af3_model.Model.get_inference_result(batch=pk["example"], result=result, target_name=pk["name"])
    )
    rfs = RA.ResultsForSeed(
        seed=seed,
        inference_results=inference_results,
        full_fold_input=pk["fold_input"],
        embeddings=None,
        distogram=None,
    )
    samples = [
        dict(
            seed=seed,
            sample=i,
            ranking_score=float(r.metadata["ranking_score"]),
            ptm=float(r.metadata["ptm"]),
            iptm=float(r.metadata["iptm"]),
            num_atoms=int(r.predicted_structure.num_atoms),
            chains=list(r.predicted_structure.chains),
        )
        for i, r in enumerate(inference_results)
    ]
    facts = dict(n_samples=S, n_tokens=int(np.asarray(pk["example"]["seq_length"])), model_id_source=model_id_source)
    return rfs, pk["fold_input"], samples, facts


def new_folder(path):
    for number in itertools.count(1):
        with contextlib.suppress(FileExistsError):
            os.mkdir(made := path if number == 1 else f"{path}.{number}")
            return made


@contextlib.contextmanager
def _no_setuid():
    """Stop shutil from copying the setuid and setgid bits, which would let others run a file as this user."""
    original, stat.S_IMODE = stat.S_IMODE, lambda mode: mode & 0o1777
    try:
        yield
    finally:
        stat.S_IMODE = original


@_no_setuid()
def make_room(out_dir, name, job):
    """Move another finished job's results out of `out_dir`."""
    folder = pathlib.Path(out_dir).absolute()
    folder.mkdir(parents=True, exist_ok=True)
    # _ranking_scores.csv is written last, so it marks a finished job.
    own, ranking = folder / f"{job}_data.json", folder / f"{name}_ranking_scores.csv"
    own.touch()  # Touch first so at least one of two concurrent jobs sees the other.
    # Skip macOS `._` metadata files, which would otherwise look like another job's _data.json.
    others = [path for path in folder.glob("*_data.json") if path != own and not path.name.startswith("._")]
    if not others:
        return None
    if own.stat().st_size:  # This job has already written here, so the existing results could belong to either job.
        return others[0].name
    with contextlib.suppress(FileNotFoundError):
        latest = max(others, key=os.path.getmtime)
        if os.path.getmtime(latest) <= os.path.getmtime(ranking) and all(map(os.path.getsize, others)):
            aside = new_folder(f"{os.path.realpath(out_dir)}.{latest.name.removesuffix('_data.json')}")
            print(
                f"NOTE Moving another job's results from {out_dir} to {aside}, to make room for job {job}.", flush=True
            )
            tops = (f"{name}_{end}" for end in ("model.cif", "confidences.json", "summary_confidences.json"))
            for path in filter(
                os.path.exists,
                map(folder.joinpath, (ranking, *PS.left_sample_dirs(out_dir), *tops, "TERMS_OF_USE.md", *others)),
            ):
                shutil.move(path, aside)
            return None
    own.unlink()
    return others[0].name


def postprocess_one(name, work_dir, out_dir, RA, asked=None):
    """Write AlphaFold 3's output files for one item and return its report fields."""
    dirs = seed_dirs(work_dir)
    if unfeaturized := [f"seed-{s}" for s in (asked or ()) if s not in dict(dirs)]:
        raise FileNotFoundError(
            f"{work_dir}: nothing written: the features (batch.pkl) for {unfeaturized} are missing. See the "
            "logs in the parent folder"
        )
    missing = [f"seed-{s}" for s, d in dirs if not os.path.isfile(os.path.join(d, "result.npz"))]
    if missing:
        raise FileNotFoundError(f"{work_dir}: result.npz missing for {missing}")
    conversions = []
    all_rfs, samples, facts, fold_input = [], [], {}, None
    for seed, d in dirs:
        rfs, fold_input, srows, facts = results_for_seed(seed, d, RA, conversions)
        all_rfs.append(rfs)
        samples.extend(srows)
    if in_the_way := make_room(out_dir, name, fold_input.sanitised_name()):
        out_dir = new_folder(f"{out_dir}.{fold_input.sanitised_name()}")
    RA.write_fold_input_json(fold_input, out_dir)
    RA.write_outputs(
        all_inference_results=all_rfs,
        output_dir=out_dir,
        job_name=name,
        compress_large_output_files=False,
        save_terms_of_use=True,
    )
    if in_the_way:  # Raise so another job's results aren't taken as this job's.
        raise FileExistsError(
            f"the results are complete, but were written to {out_dir}, because the usual folder contains "
            f"{in_the_way}, which doesn't belong to this job. Give each job's input file its own name, or move that "
            "file out to allow overwriting"
        )
    ranking = [dict(seed=s["seed"], sample=s["sample"], ranking_score=s["ranking_score"]) for s in samples]
    top = max(ranking, key=lambda r: r["ranking_score"])
    return dict(
        seeds=[s for s, _ in dirs],
        job_name=name,
        sanitised_name=fold_input.sanitised_name(),
        name_matches_json=(name == fold_input.sanitised_name()),
        n_tokens=facts["n_tokens"],
        n_samples_per_seed=facts["n_samples"],
        n_atoms=samples[0]["num_atoms"],
        samples=samples,
        ranking=ranking,
        top=top,
        conversions=sorted(set(conversions)),
        model_id_source=facts["model_id_source"],
        files=file_rows(out_dir),
    )


def run(items, report_path, repo_dir, follow=None):
    """Postprocess each item and return the report dict.

    If `follow` is set, wait for each item's results from the concurrent model process.
    """
    rows = []
    if follow:
        PS.exit_with_parent()
    RA = None
    ra_error = None
    try:
        RA = load_run_alphafold(repo_dir)
    except Exception as e:  # Each item then fails with this error.
        ra_error = f"{type(e).__name__}: {e}"
    wb = {"streamed": int(bool(follow)), "items": 0, "early": 0, "withdrawn": 0, "wait_s": 0.0}
    for name, work_dir, out_dir, asked in items:
        row = dict(name=name, work_dir=work_dir, out_dir=out_dir, ok=False)
        if follow:
            w = PS.await_results(work_dir, follow)
            if w["state"] != "ready":  # Skip items that never received results, as in a sequential run.
                wb["withdrawn"] += 1
                print(
                    json.dumps({"name": name, "withdrawn": w.get("reason"), "follow_wait_s": w["wait_s"]}), flush=True
                )
                continue
            row.update(follow_wait_s=w["wait_s"], early=w["early"])
            wb["items"] += 1
            wb["early"] += int(w["early"])
            wb["wait_s"] = round(wb["wait_s"] + w["wait_s"], 3)
        try:
            if RA is None:
                raise RuntimeError(f"run_alphafold.py import failed: {ra_error}")
            row.update(postprocess_one(name, work_dir, out_dir, RA, asked))
            row["ok"] = True
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            row["traceback"] = traceback.format_exc()[-4000:]
        print(json.dumps({k: v for k, v in row.items() if k not in ("traceback", "files")}), flush=True)
        rows.append(row)
        if follow and row["ok"]:
            shutil.rmtree(work_dir, ignore_errors=True)
    report = dict(items=rows, ok=all(r["ok"] for r in rows), repo_dir=repo_dir, write_behind=wb)
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--item", action="append", required=True, help="NAME=<work_dir>=<out_dir>[=<seed>,<seed>,...] (repeatable)")
    ap.add_argument("--report", required=True, help="path of the JSON report to write")
    ap.add_argument("--repo_dir", required=True, help="path to the sokrypton/alphafold3 checkout that contains run_alphafold.py")
    ap.add_argument("--opt_core", default=None, help="directory that contains the opt_core package")
    ap.add_argument("--follow", default=None, help="shared work directory to watch, so that each item is written as soon as the model finishes it")
    args = ap.parse_args(PS.arguments(argv))
    global SHA256
    SHA256 = file_hasher(args.opt_core)
    report = run([parse_item(s) for s in args.item], args.report, args.repo_dir, follow=args.follow)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
