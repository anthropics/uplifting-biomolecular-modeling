"""Predict AlphaFold 3 structures with xfold and the kit's optimizations.

Usage:
    af3-torch-opt {pred,check,warm,stock,exports} ...

`pred` runs the featurise (JAX, CPU), forward (torch, GPU) and postprocess (JAX, CPU) steps as
separate processes. `warm` fills the compile caches before the first `pred` run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time
from typing import List, Optional

from opt_core.cli import input_paths, item_name, read_report, step_reason  # noqa: F401
from opt_core.mem.rowpair import launch as _rowpair_launch
from opt_core.process import run_step as _core_run_step
from opt_core.report import EXIT_FAIL as EXIT_FAILED, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE

from . import (
    big as _big,
    modes as _modes,
    pipeline_stream as PS,
    registry as _registry,
    run_record as _run_record,
    stack,
    stock_cli,
)
from .report import (
    PREFIX,
    RANKENV_MARK,
    TAG,
    activation_line,
    big_line,
    dump,
    emit,
    kernels_line,
    lever_line,
    line,
    phase_fields,
)

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURISE = os.path.join(PKG_DIR, "featurise.py")
FORWARD = os.path.join(PKG_DIR, "forward.py")
POSTPROCESS = os.path.join(PKG_DIR, "postprocess.py")
LONGEST_COMMAND = 100_000  # In characters. Longer argument lists go in a file, because Linux limits command length.
WORK_DIR = ".af3_torch_opt_work"  # Intermediate files and logs under --output_dir, removed when `pred` succeeds.


# Upstream data pipeline flags that `pred` passes to featurise.py unchanged. Must match featurise.PIPELINE_FLAGS.
STOCK_PIPELINE_STRINGS = (
    "db_dir", "jackhmmer_binary_path", "nhmmer_binary_path", "hmmalign_binary_path", "hmmsearch_binary_path",
    "hmmbuild_binary_path", "small_bfd_database_path", "mgnify_database_path", "uniprot_cluster_annot_database_path",
    "uniref90_database_path", "ntrna_database_path", "rfam_database_path", "rna_central_database_path",
    "pdb_database_path", "seqres_database_path", "max_template_date",
)
STOCK_PIPELINE_INTS = ("jackhmmer_n_cpu", "nhmmer_n_cpu")


def bool_flag(name):
    def parse(text):
        v = str(text).strip().lower()
        if v in ("1", "true", "t", "yes", "y"):
            return True
        if v in ("0", "false", "f", "no", "n"):
            return False
        raise argparse.ArgumentTypeError(f"--{name}={text!r}: expected true|false")

    return parse


def pipeline_argv(a) -> List[str]:
    """Return featurise.py's arguments for the upstream data pipeline flags."""
    argv = ["--run_data_pipeline", str(int(a.run_data_pipeline)), "--run_inference", str(int(a.run_inference))]
    for name in STOCK_PIPELINE_STRINGS + STOCK_PIPELINE_INTS:
        v = getattr(a, name, None)
        # --db_dir may repeat and is searched in order.
        for x in v if isinstance(v, list) else [v] if v is not None else []:
            argv += [f"--{name}", str(x)]
    return argv


PADDING_POLICIES = ("none", "kernel_tile")
NO_PADDING_ROW = "none"
TILE_ROW = "tile:"


def bucket_row(policy: str) -> str:
    """Return featurise.py's --buckets value for a padding policy."""
    if policy == "none":
        return NO_PADDING_ROW
    if policy == "kernel_tile":
        from opt_core import shape_policy as _sp  # `stack.padding_gate` has already checked that this import works.

        return f"{TILE_ROW}{int(_sp.KERNEL_TILE)}"
    raise ValueError(f"unknown padding policy {policy!r} (policies: {', '.join(PADDING_POLICIES)})")


def census_word(key: str) -> str:
    return str(key).replace(":", "_").replace("<", "lt").replace(",", "_")


def templates_declared(json_path: str) -> int:
    """Count the templates a fold input declares, once per chain copy."""
    try:
        with open(json_path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return 0
    n = 0
    for entry in d.get("sequences", []) if isinstance(d, dict) else []:
        chain = entry.get("protein") if isinstance(entry, dict) else None
        if isinstance(chain, dict) and isinstance(chain.get("templates"), list):
            ids = chain.get("id")
            copies = len(ids) if isinstance(ids, list) and ids else 1
            n += len(chain["templates"]) * copies
    return n


TEMPLATES_NONE = "none"


def templates_none(rec: dict) -> bool:
    """Return True if both template counts in the record are zero."""
    return int(rec.get("templates_declared") or 0) == 0 and int(rec.get("templates_live") or 0) == 0


def templates_word(rec: dict):
    """Format the ITEM line's `templates=` value, or None if nothing was recorded."""
    if rec.get("templates_live") is None and rec.get("templates_declared") is None:
        return None
    if templates_none(rec):
        return TEMPLATES_NONE
    return f"{int(rec.get('templates_live') or 0)}/{int(rec.get('templates_declared') or 0)}"


def templates_census(items: List[dict]) -> dict:
    """Sum template counts over every (input, seed) forward record."""
    c = {"items": 0, "declared": 0, "live": 0, "dummy_only": 0, "none": 0, "slots": 0, "slots_live": 0}
    for it in items:
        for rec in it.get("forwards") or []:
            c["items"] += 1
            c["declared"] += int(rec.get("templates_declared") or 0)
            c["live"] += int(rec.get("templates_live") or 0)
            c["slots"] += int(rec.get("templates_slots") or 0)
            c["slots_live"] += int(rec.get("templates_slots_live") or 0)
            c["dummy_only"] += int(
                int(rec.get("templates_declared") or 0) > 0 and int(rec.get("templates_live") or 0) == 0
            )
            c["none"] += int(
                templates_none(rec)
                and (rec.get("templates_live") is not None or rec.get("templates_declared") is not None)
            )
    return c


def run_step(
    step: str, argv: List[str], env: dict, log_path: str, timeout: Optional[float] = None, on_line=None
) -> dict:
    if sum(map(len, argv)) > LONGEST_COMMAND:
        with open(log_path + ".args", "w", encoding="utf-8") as f:
            json.dump(argv[2:], f)
        argv = [*argv[:2], "@" + f.name]
    return _core_run_step(
        step, list(argv), prefix=PREFIX, env=env, log_path=log_path, timeout_s=timeout, on_line=on_line
    )


def refused_mode_line(a) -> Optional[str]:
    """Return the NOT ACTIVE line for a rejected mode, else None."""
    mode = a.mode or _modes.mode_from_env()
    if mode in _modes.REFUSED_MODES:
        return activation_line(
            {"active": False, "mode": mode, "n_gpu": getattr(a, "n_gpu", None), "reason": _modes.REFUSED_MODES[mode]}
        )
    return None


fastnn_flag = bool_flag("fastnn")


def fastnn_of(a, mode: str) -> int:
    """Return 1 if the model should use xfold's own fastnn Triton kernels."""
    return int(mode in _modes.FASTNN_MODES and getattr(a, "fastnn", None) is not False)


def protocol_named(a, mode: str) -> bool:
    return (
        mode in _modes.FASTNN_MODES
        or getattr(a, "fastnn", None) is not None
        or a.num_recycles is not None
        or a.diffusion_steps is not None
        or a.num_diffusion_samples != _modes.STOCK_NUM_DIFFUSION_SAMPLES
    )


def no_compile_alias(a) -> bool:
    """Apply --no-compile by adding `compile` to `ENV_LEVERS_OFF`.

    Returns True if the environment changed.
    """
    if not getattr(a, "no_compile", False):
        return False
    off = list(_modes.levers_off())
    if "compile" in off:
        return False
    try:
        carries = "compile" in (_modes.resolve(a.mode or _modes.mode_from_env(), environ={}).get("levers") or ())
    except _modes.UnsupportedMode:
        return False
    if not carries:
        return False
    os.environ[_modes.ENV_LEVERS_OFF] = ",".join(off + ["compile"])
    return True


def jobs_in(path: str) -> list:
    with contextlib.suppress(OSError, ValueError), open(path, encoding="utf-8") as f:
        jobs = json.loads(start + f.read()) if (start := f.read(1000)).lstrip().startswith("[") else []
        if len(jobs) > 1 and all(isinstance(job, dict) and "sequences" in job for job in jobs):
            return [(f"{item_name(path)}_{number}", path, json.dumps([job])) for number, job in enumerate(jobs, 1)]
    return [(item_name(path), path, None)]


def new_work_dir(out: str) -> str:
    """Create a new work directory for this run under `out`.

    An existing work directory may belong to a concurrent run, so never reuse or clear it.
    """
    os.makedirs(out, exist_ok=True)
    try:
        os.mkdir(work := os.path.join(out, WORK_DIR))
    except FileExistsError:
        os.mkdir(work := f"{work}.{os.urandom(4).hex()}")
    return work


def relay_note(text: str) -> None:
    if text.startswith("NOTE "):
        with contextlib.suppress(OSError):
            emit(f"{PREFIX} {text.rstrip()}")


FORK_WARNINGS = {
    "ref positions unknown|Missing atom ": (
        "a ligand or residue lacks reference coordinates, so its predicted shape and chirality may be wrong. Check "
        "its SMILES, or give ideal coordinates in userCCD"
    ),
    "too long and will be truncated|ignoring chain": (
        "some atoms were left out of the prediction. Check the input's userCCD and chain types"
    ),
    "Failed to get mmCIF": (
        "the search found templates whose structure files are missing, so they were left out, also for later inputs "
        "with that protein. Check --db_dir and --pdb_database_path"
    ),
    "atoms were not predicted": "some atoms weren't predicted, and are written at (0, 0, 0). Ignore those atoms",
    "rasa calculation failed": (
        "a chain's disorder couldn't be measured, so fraction_disordered, ranking_score and the choice of top model "
        "may be wrong. Compare the samples by iptm or ptm"
    ),
}


def notes():
    """Return a callback that relays warnings, since a successful `pred` deletes its logs."""
    met = {}

    def read(text):
        relay_note(text)
        if row := re.search(r'{"name": (".*?"), "', text):
            for meaning in list(met):
                relay_note(f"NOTE In input {row[1]}, {meaning}. Details: {'; '.join(sorted(met.pop(meaning)))[:500]}")
        # Skip the per-atom AtomLayout warnings caused by modified residues.
        if text.startswith(("WARNING:", "ERROR:")) and not re.search(
            "|".join([*FORK_WARNINGS, r"token \d+ \(AtomLayout"]), text
        ):
            met.setdefault("AlphaFold 3's code gave warnings", set()).add(text.removeprefix("WARNING:absl:").strip())
        for words, meaning in FORK_WARNINGS.items():
            if not row and re.search(words, text):
                met.setdefault(meaning, set()).add(text.removeprefix("WARNING:absl:").strip())

    return read


def step_report(work: str, step: str) -> dict:
    """Return a step's report, or the per-item results from its log if it died."""
    if report := read_report(os.path.join(work, step + ".json")):
        return report
    rows = []
    with contextlib.suppress(OSError), open(os.path.join(work, step + ".log"), encoding="utf-8", errors="replace") as f:
        for text in f:
            with contextlib.suppress(ValueError):
                rows.append(json.loads(text[text.index('{"name": ') :]))
    return {"items": [row for row in rows if "ok" in row]}


def saved_searches(work: str, names: List[str]) -> dict:
    return {n: path for n in names if os.path.isfile(path := os.path.join(work, n, n + ".json"))}


def start_again(a, lever: Optional[str], why: str, work: str, names: List[str]) -> int:
    name, a = _modes.ENV_LEVERS_OFF, argparse.Namespace(**vars(a))
    before = os.environ.get(name, "")
    a.searched = getattr(a, "searched", {}) | saved_searches(work, names)
    for features in list(pathlib.Path(work).glob("*/seed-*")):
        shutil.rmtree(features, ignore_errors=True)
    what = (
        f"{lever} couldn't start, so this run goes on without it, and may take more time or GPU memory"
        if lever
        else (
            "the optimized model couldn't start, so this run goes on in mode off, on one GPU, which is much slower and "
            "may need more GPU memory"
        )
    )
    emit(f"{PREFIX} WARNING: {what}. Reason: {why}")
    a.mode, os.environ[name] = (a.mode, f"{before},{lever}".lstrip(",")) if lever else ("off", "")
    a.n_gpu = a.n_gpu if lever else 1
    try:
        rc = cmd_pred(a)
    finally:
        os.environ[name] = before
    if rc == EXIT_OK:
        shutil.rmtree(work, ignore_errors=True)
    return rc


def cmd_pred(a) -> int:
    if refused := refused_mode_line(a):
        emit(refused)
        return EXIT_NOT_ACTIVE
    no_compile_alias(a)  # Must run before the mode is resolved.
    inputs = input_paths(a)
    if a.input_dir and not os.path.isdir(a.input_dir):
        emit(f"pred: --input_dir is not a folder: {a.input_dir}")
        return EXIT_USAGE
    if not inputs:
        emit("pred: no input files. Use --json_path FILE, or --input_dir with a directory of JSON files.")
        return EXIT_USAGE
    missing = [p for p in inputs if not os.path.isfile(p)]
    if missing:
        emit(f"pred: input not found: {missing}")
        return EXIT_USAGE
    if not a.output_dir:
        emit("pred: --output_dir is required")
        return EXIT_USAGE
    # Follows the upstream CLI's own rule and words (run_alphafold.main).
    if not a.run_inference and not a.run_data_pipeline:
        emit("pred: At least one of --run_inference or --run_data_pipeline must be set to true.")
        return EXIT_USAGE
    for flag, least in (("num_recycles", 0), ("diffusion_steps", 1), ("num_diffusion_samples", 1)):
        if getattr(a, flag) is not None and getattr(a, flag) < least:
            emit(f"pred: --{flag} must be at least {least}")
            return EXIT_USAGE
    if a.model_dir:
        os.environ["AF3_TORCH_PARAMS_DIR"] = stack.absolute(a.model_dir)
    if edited := a.run_inference and (found := stack.xfold_sum()) not in stack.XFOLD_SUMS:
        emit(
            f"{PREFIX} WARNING xfold's code has been edited, so this runs in mode off, on one GPU, which "
            f"is much slower. To use the other modes, which may skip your edits, add '{found}' to "
            f"XFOLD_SUMS in {stack.__file__}."
        )
        a.mode, a.n_gpu, os.environ["MODEL_OPT_LEVERS_OFF"] = "off", 1, ""
    if a.fastnn is False and (a.mode or _modes.mode_from_env()) == "exact":
        emit(
            f"{PREFIX} WARNING: mode exact needs xfold's fastnn kernels, so with --nofastnn this runs in mode "
            "off, which is much slower."
        )
        a.mode, os.environ["MODEL_OPT_LEVERS_OFF"] = "off", ""
    try:
        rep = stack.activate(a.mode, need_params=a.run_inference, quiet=a.quiet, n_gpu=a.n_gpu)
    except _modes.UnsupportedMode as e:
        emit(f"pred: {e}")
        return EXIT_USAGE
    n_gpu_mismatch = False
    if not rep["active"]:
        if a.quiet:
            emit(activation_line(rep))
        return EXIT_NOT_ACTIVE
    # Seed an empty cache root from a pre-filled cache, if available, before any model process starts.
    emit(stack.cache_seed_line(stack.seed_cache_root()))
    if (
        os.environ.keys() & {"APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"}
        and not all(map(os.path.isabs, inputs))
        and os.path.samefile(".", stack.home())
    ):
        emit(
            f"{PREFIX} NOTE In this container, relative paths start at {stack.home()}, where inputs/ contains the "
            "example input. Use absolute paths for your own files."
        )
    out = stack.absolute(a.output_dir)
    done_before, rc_before, wall_before = getattr(a, "earlier_parts", ({}, EXIT_OK, 0))
    later = []  # Inputs that must wait for disk space.
    names, inputs, listed = map(list, zip(*(job for p in inputs for job in jobs_in(p) if job[0] not in done_before)))
    if len(set(names)) != len(names):
        emit(
            f"pred: input files must have distinct names, because the output directories are named after them: {names}"
        )
        return EXIT_USAGE
    work = new_work_dir(out)
    for k, text in enumerate(listed):
        if text:  # The featurizer takes one job per file.
            inputs[k] = os.path.join(work, f"job{k}.json")
            pathlib.Path(inputs[k]).write_text(text)
    searched = getattr(a, "searched", {})
    inputs = [searched.get(n, path) for n, path in zip(names, inputs)]
    fastnn = fastnn_of(a, rep["mode"])
    rep["settings"] = {
        "num_recycles": a.num_recycles,
        "num_diffusion_samples": a.num_diffusion_samples,
        "diffusion_steps": a.diffusion_steps,
        "fastnn": fastnn,
        "confidence": "once_per_sample",
    }
    if protocol_named(a, rep["mode"]):
        emit(line("SETTINGS", num_recycles=a.num_recycles, num_diffusion_samples=a.num_diffusion_samples, diffusion_steps=a.diffusion_steps, fastnn=fastnn, confidence="once_per_sample"))
    env_jax, env_torch = stack.model_process_env(jax=True), stack.model_process_env()
    env_torch.setdefault("OPT_CORE_CELL_CENSUS_PRINT", "1")  # Log kernels that failed to load.
    # Enable Triton's on-disk autotune cache in the model process.
    if "autotune_cache" in (rep.get("package_levers") or ()):
        env_torch["TRITON_CACHE_AUTOTUNING"] = "1"
    else:
        env_torch.pop("TRITON_CACHE_AUTOTUNING", None)
    if int(rep["n_gpu"]) > 1:
        env_torch[_rowpair_launch.ENV_TAG] = TAG
    for name in (
        ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF") if "--alloc" in _big.forward_argv(rep.get("big")) else ()
    ):
        if cap := re.search(r"per_process_memory_fraction\s*:([^,]+)", env_torch.get(name, "")):
            env_torch.setdefault("AF3_TORCH_MEMORY_FRACTION", cap[1])
        if (setting := env_torch.pop(name, "")) not in ("", "expandable_segments:True"):
            emit(
                f"{PREFIX} NOTE Mode big uses expandable_segments:True instead of your {name}={setting}. To keep "
                "yours, set MODEL_OPT_LEVERS_OFF=expandable_segments." + " Your memory limit still applies." * bool(cap)
            )
    proof = stack.proof(env_torch)
    emit(
        line(
            "STOCK",
            env_prefixes_absent=",".join(proof["prefixes"]),
            env_present=proof["env_present"] or "none",
            proof="ok" if proof["ok"] else "FAILED",
        )
    )
    if rep.get("big"):
        emit(big_line(rep))
    steps: List[dict] = []
    items = {n: {"name": n, "input": p, "ok": False} for n, p in zip(names, inputs)}
    reports: dict = {}
    feat = None
    ok_names: List[str] = []
    seeds: dict = {}
    # With `prefetch` or `write_behind`, adjacent steps overlap and pass items along one at a time.
    pkg = tuple(rep.get("package_levers") or ())
    stream = {l: l in pkg for l in PS.STREAM_LEVERS}
    stream_skip = None
    # Skip the streaming optimizations on multiple GPUs or when inference is off.
    if any(stream.values()) and (int(rep["n_gpu"]) > 1 or not a.run_inference):
        stream_skip = "n_gpu>1:rowpair_ranks" if int(rep["n_gpu"]) > 1 else "run_inference=false"
        stream = {l: False for l in stream}
    rep["stream"] = {
        "selected": [l for l in PS.STREAM_LEVERS if l in pkg],
        "engaged": [],
        "skipped": ({l: stream_skip for l in PS.STREAM_LEVERS if l in pkg} if stream_skip else {}),
    }
    # Write outputs as each input finishes, as upstream does.
    follow = stream["write_behind"] or rep["mode"] == "off" or int(rep["n_gpu"]) > 1
    workers = 1
    if stream.get("feat_par"):
        if stream["prefetch"] and len(names) >= 2:
            workers = min(PS.FEAT_WORKERS, len(names))
        else:
            stream["feat_par"] = False
            rep["stream"]["skipped"].setdefault(
                "feat_par", "single_input" if stream["prefetch"] else "requires:prefetch"
            )
    rep["feat_par"] = {"workers": workers, "inputs": len(names)}
    jobs: dict = {}
    launched: list = []
    wb_post: dict = {}
    t_chain = time.monotonic()

    def bg(step, argv_, env_, log_name, on_line=None, mark_done=True, register=True):
        """Start one step in the background."""
        j = PS.Job(
            step, work, run_step, argv_, env_, os.path.join(work, log_name), on_line=on_line, mark_done=mark_done
        )
        launched.append(j)
        if register:
            jobs[step] = j
        return j

    feat_extra: list = []

    def join_featurisers():
        """Join all featurise processes and merge their reports."""
        rec0 = jobs.pop("featurise").join()
        if not feat_extra:
            return rec0
        recs = [rec0] + [j.join() for j in feat_extra]
        merged = PS.merge_featurise_reports(
            [step_report(work, "featurise")] + [step_report(work, f"featurise.w{k}") for k in range(1, len(recs))],
            names,
        )
        with open(os.path.join(work, "featurise.json"), "w", encoding="utf-8") as f:
            json.dump(merged, f, indent=1)
        # Mark featurise done so later steps stop waiting for missing inputs.
        PS.touch(PS.step_done_path(work, "featurise"))
        rep["feat_par"]["walls"] = ",".join(str(round(float(r.get("wall_s") or 0), 1)) for r in recs)
        return PS.merge_step_records(recs)

    def account_featurise():
        """Read the successful inputs and their seeds from the featurise report.

        Expects steps[-1] to be the featurise step.
        """
        nonlocal ok_names, seeds, feat
        feat = step_report(work, "featurise")
        reports["featurise"] = feat
        ok_names = [it["name"] for it in feat.get("items", []) if it.get("ok") and it["name"] in items]
        seeds = {}
        for it in feat.get("items", []):
            items.get(it["name"], {}).update(
                {k: it.get(k) for k in ("n_tokens", "bucket", "featurise_s", "msa_rows", "seeds") if k in it}
            )
            seeds[it["name"]] = [int(x) for x in (it.get("seeds") or [])]
            if not it.get("ok"):
                items.get(it["name"], {})["error"] = f"featurise: {it.get('error')}"
            elif not seeds[it["name"]]:
                items.get(it["name"], {})["error"] = "featurise: no seeds were reported for this input"
                ok_names = [n for n in ok_names if n != it["name"]]
        for n in names:
            if n not in {it.get("name") for it in feat.get("items", [])}:
                items[n]["error"] = f"featurise: no result was reported ({step_reason(steps[-1])})"
        return ok_names, seeds

    # 1. featurise, in the JAX environment on CPU.
    buckets = bucket_row(rep["padding"])
    argv = [
        stack.jax_python(),
        FEATURISE,
        "--buckets",
        buckets,
        "--report",
        os.path.join(work, "featurise.json"),
        "--resolve_msa_overlaps",
        str(int(a.resolve_msa_overlaps)),
        *pipeline_argv(a),
        *(["--repo_dir", stack.jax_repo()] if (a.run_data_pipeline or not a.run_inference) else []),
        *(["--stream", "1"] if stream["prefetch"] else ["--may_stop", str(int(a.run_inference))]),
    ]
    item_args = [
        ["--item", PS.joined(n, stack.absolute(p), os.path.join(work if a.run_inference else out, n))]
        for n, p in zip(names, inputs)
    ]
    base_argv = list(argv)
    for k, ia in enumerate(item_args):
        if k % workers == 0:
            argv += ia
    if stream["prefetch"]:
        j0 = bg("featurise", argv, env_jax, "featurise.log", on_line=notes(), mark_done=(workers == 1))
        for wk in range(1, workers):
            argv_w = [
                x if x != os.path.join(work, "featurise.json") else os.path.join(work, f"featurise.w{wk}.json")
                for x in base_argv
            ] + [x for k, ia in enumerate(item_args) if k % workers == wk for x in ia]
            feat_extra.append(
                bg(
                    "featurise",
                    argv_w,
                    env_jax,
                    f"featurise.w{wk}.log",
                    on_line=notes(),
                    mark_done=False,
                    register=False,
                )
            )
        tables = [j0.wait_announced()] + [j.wait_announced() for j in feat_extra]
        announced = None if any(t is None for t in tables) else {k: v for t in tables for k, v in t.items()}
        if feat_extra:
            rep["stream"]["engaged"].append("feat_par")
        if announced is None:  # A featurise process exited without announcing seeds, so wait for featurise to finish.
            steps.append(join_featurisers())
            account_featurise()
        else:  # Provisional inputs and seeds until the featurise report is read.
            seeds = {n: list(v) for n, v in announced.items() if n in items}
            ok_names = [n for n in names if seeds.get(n)]
            rep["stream"]["engaged"].append("prefetch")
    else:
        steps.append(run_step("featurise", argv, env_jax, os.path.join(work, "featurise.log"), on_line=notes()))
        PS.touch(PS.step_done_path(work, "featurise"))
        if later := step_report(work, "featurise").get("later"):
            names = names[: -len(later)]
            items = {n: items[n] for n in names}
            emit(
                f"{PREFIX} NOTE To avoid filling the disk, {len(names)} inputs are folded before the other "
                f"{len(later)} are prepared."
            )
        account_featurise()
    # 2. forward, one torch process for all (input, seed) pairs that passed `featurise`.
    partial = None
    if not a.run_inference:
        for n in ok_names:
            items[n]["ok"] = "error" not in items[n]
        ok_names = []
    if ok_names:
        argv = [
            stack.torch_python(), FORWARD, "--kit", stack.kit_home(), "--dtk-home", stack.dtk_home(),
            "--params", rep["weights"]["file"], "--weights-sha256", rep["weights"]["sha256"],
            "--weights-pinned", str(int(rep["weights"]["pinned"])), "--levers", ",".join(rep["levers"]),
            "--dtk", str(int(rep["dtk"])), "--report", os.path.join(work, "forward.json"),
            "--opt-core", stack.core_dir(), "--route", ",".join(stack.kernel_routes()),
            *_big.forward_argv(rep.get("big")), "--n-gpu", str(rep["n_gpu"]),
            *(["--stream-root", work] if (stream["prefetch"] or follow) else []), "--package-levers",
            ",".join(l for l in (rep.get("package_levers") or ()) if l not in rep["stream"]["skipped"]),
            "--padding", rep.get("padding") or "none",
        ]
        declared = {n: templates_declared(p) for n, p in zip(names, inputs) if n in ok_names}
        for n, k in declared.items():
            if k:
                argv += ["--templates-declared", PS.joined(n, k)]
        for k, v in (
            ("--num_recycles", a.num_recycles),
            ("--num_samples", a.num_diffusion_samples),
            ("--diffusion_steps", a.diffusion_steps),
        ):
            if v is not None:
                argv += [k, str(v)]
        if fastnn:
            argv += ["--fastnn", "1"]
        if edited:
            argv += ["--edited", "1"]
        for n in ok_names:
            for sd in dict.fromkeys(seeds[n]):
                d = os.path.join(work, n, f"seed-{sd}")
                argv += ["--item", PS.joined(n, sd, os.path.join(d, "batch.npz"), os.path.join(d, "result.npz"))]
        # With more than one GPU, echo RANKENV lines from the forward process as they are printed.
        relay = (lambda ln: emit(ln.rstrip("\n")) if RANKENV_MARK in ln else None) if int(rep["n_gpu"]) > 1 else None
        if stream["prefetch"] or follow:
            bg("forward", argv, env_torch, "forward.log", on_line=relay)
        else:
            steps.append(run_step("forward", argv, env_torch, os.path.join(work, "forward.log"), on_line=relay))

    # 3. postprocess, in the JAX environment on CPU.
    def post_item(n):
        return PS.joined(n, os.path.join(work, n), os.path.join(out, n), ",".join(map(str, seeds[n])))

    post_argv = None
    if ok_names:
        post_argv = [
            stack.jax_python(), POSTPROCESS, "--repo_dir", stack.jax_repo(),
            "--report", os.path.join(work, "postprocess.json"), "--opt_core", stack.core_dir(),
            *(["--follow", work] if follow else []),
        ]
        if follow:
            bg(
                "postprocess",
                post_argv + [x for n in ok_names for x in ("--item", post_item(n))],
                env_jax,
                "postprocess.log",
                on_line=notes(),
            )
            rep["stream"]["engaged"] += ["write_behind"] * stream["write_behind"]
    if "featurise" in jobs:
        steps.append(join_featurisers())
        account_featurise()
        ok_names = [n for n in ok_names if n in seeds]
    if "forward" in jobs:
        steps.append(jobs["forward"].join())
    post_rec, written = None, set()
    # Append the postprocess record to `steps` only after the forward checks, which read steps[-1] as the forward step.
    if "postprocess" in jobs:
        post_rec = jobs.pop("postprocess").join()
        written = {it["name"] for it in step_report(work, "postprocess")["items"] if it["ok"]}
        wb_post = dict((read_report(os.path.join(work, "postprocess.json")) or {}).get("write_behind") or {})
    fwd = None
    if ok_names and (steps and steps[-1]["step"] == "forward"):
        fwd = read_report(os.path.join(work, "forward.json")) or {"items": []}
        reports["forward"] = fwd
        failed = re.match(r"build_model failed|could not apply optimization (\w+)", fwd.get("error") or "")
        # Bad weights fail in every mode.
        if failed and rep["mode"] != "off" and "import_jax_weights_" not in fwd.get("traceback", ""):
            # Padded inputs need canonical_noise, so rerun in `off` if it fails.
            return start_again(a, None if failed[1] == "canonical_noise" else failed[1], fwd["error"], work, names)
        rep["levers_applied"] = fwd.get("levers_applied")
        rep["package_levers_applied"] = fwd.get("package_levers_applied")
        rep["template_dedupe"] = fwd.get("template_dedupe")
        rep["dev_scalars"] = fwd.get("dev_scalars")
        rep["tri_layout"] = fwd.get("tri_layout")
        rep["ln_rows"] = fwd.get("ln_rows")
        rep["attn_layout"] = fwd.get("attn_layout")
        rep["gate_fuse"] = fwd.get("gate_fuse")
        rep["castcache"] = fwd.get("castcache")
        rep["canonical_noise"] = fwd.get("canonical_noise")
        rep["forward_build_s"] = fwd.get("build_s")
        rep["device"] = fwd.get("device")
        rep["graph_resets"] = fwd.get("graph_resets")
        rep["graph_captures"] = fwd.get("graph_captures")
        rep["feat_par"] = {**(rep.get("feat_par") or {}), "engaged": int("feat_par" in rep["stream"]["engaged"])}
        rep["autotune_cache"] = fwd.get("autotune_cache")
        rep["package_levers_skipped"] = {**dict(fwd.get("package_levers_skipped") or {}), **rep["stream"]["skipped"]}
        rep["prefetch"] = {
            **(fwd.get("prefetch") or {}),
            "engaged": int("prefetch" in rep["stream"]["engaged"]),
            "overlap_s": PS.overlap_s([j.span for j in launched]),
        }
        rep["write_behind"] = {
            **(fwd.get("write_behind") or {}),
            **{k: v for k, v in wb_post.items() if k != "streamed"},
            "engaged": int("write_behind" in rep["stream"]["engaged"]),
        }
        if fwd.get("error"):
            for n in set(ok_names) - written:
                items[n]["error"] = f"forward: {fwd['error']}"
            ok_names = [n for n in ok_names if n in written]
        else:
            active_p, world = fwd.get("n_gpu"), fwd.get("world")
            # Fail if the model didn't run on the requested number of GPUs.
            if steps[-1]["ok"] and (
                int(active_p or 0) != int(rep["n_gpu"])
                or (int(rep["n_gpu"]) > 1 and int(world or 0) != int(rep["n_gpu"]))
            ):
                emit(
                    line(
                        "NOT ACTIVE",
                        mode=rep["mode"],
                        reason="n_gpu_mismatch",
                        requested=rep["n_gpu"],
                        active=active_p,
                        world=world,
                    )
                )
                for n in ok_names:
                    items[n]["ok"] = False
                    items[n]["error"] = (
                        f"forward: n_gpu_mismatch requested={rep['n_gpu']} active={active_p} world={world}"
                    )
                n_gpu_mismatch = True
                ok_names = []
            done = {(it["name"], it.get("seed")): it for it in fwd.get("items", [])}
            for n in list(ok_names):
                per_seed = []
                for sd in dict.fromkeys(seeds[n]):
                    it = done.get((n, sd))
                    # A model process that dies leaves no report.
                    rec = {"seed": sd, "ok": bool(it.get("ok")) if it else n in written}
                    if it:
                        rec.update(
                            {
                                k: it.get(k)
                                for k in (
                                    "forward_s", "peak_mem_gb", "peak_reserved_gb", "n_tokens", "bucket", "fallbacks",
                                    "dead", "rng", "graph_reset", "graph_capture", "templates_live",
                                    "templates_declared", "templates_slots", "templates_slots_live", "reason",
                                    "peak_mem_gb_ranks", "guards", "layout", "diff_free", "diff_freed",
                                    "diff_freed_trimul_mib", "diff_freed_trimul", "phase_s",
                                )
                                if k in it
                            }
                        )
                    if not rec["ok"]:
                        rec["error"] = it.get("error") if it else f"no result was reported ({step_reason(steps[-1])})"
                    per_seed.append(rec)
                    emit(
                        line(
                            "ITEM",
                            name=n,
                            seed=sd,
                            forward_s=rec.get("forward_s"),
                            tokens=rec.get("n_tokens"),
                            bucket=rec.get("bucket"),
                            peak_gb=rec.get("peak_mem_gb"),
                            ok=int(rec["ok"]),
                            reason=rec.get("reason"),
                            templates=templates_word(rec),
                            rng=rec.get("rng"),
                            graph_reset=rec.get("graph_reset"),
                            graph_capture=rec.get("graph_capture"),
                            **({"diff_free": rec.get("diff_free", 0)} if rep.get("big") else {}),
                            **(
                                {"diff_freed_trimul_mib": rec.get("diff_freed_trimul_mib")}
                                if rep.get("big") and rec.get("diff_freed_trimul_mib") is not None
                                else {}
                            ),
                            **(
                                {"peak_gb_ranks": rec.get("peak_mem_gb_ranks")}
                                if int(rep.get("n_gpu") or 1) > 1
                                else {}
                            ),
                        )
                    )
                    if not rec["ok"]:
                        emit(line("FAILED", item=n, seed=sd, error=str(rec["error"]).replace("\n", " ")[:400]))
                    if rec.get("phase_s"):
                        emit(line("PHASE", item=n, seed=sd, **phase_fields(rec["phase_s"], rec.get("forward_s"))))

                items[n]["forwards"] = per_seed
                bad = [r for r in per_seed if not r["ok"]]
                if bad:
                    items[n]["error"] = "forward: " + "; ".join(f"seed {r['seed']}: {r['error']}" for r in bad)
                    if len(bad) == len(per_seed):
                        ok_names.remove(n)  # Every seed failed, so there is nothing to postprocess.
        rep["census"] = fwd.get("census")
        rep["fallback_events"] = fwd.get("fallback_events") or {}
        rep["dead"] = fwd.get("dead") or {}
        rep["kernel_routes"] = fwd.get("kernel_routes") or {}
        rep["compiled"] = fwd.get("compiled")
        rep["dtk_swap_s"] = fwd.get("dtk_swap_s")
        rep["big_record"] = fwd.get("big")
        with contextlib.suppress(OSError):  # Warn here, since a successful run deletes forward.log.
            if lost := re.search(
                r"refused=\w+:digest|\w+:install_failed|no_prebuilt:\S*:triattn_\w+",
                log_text := "\n".join(
                    path.read_text(errors="replace")
                    for path in (pathlib.Path(work, "forward.log"), *pathlib.Path(work).glob("ranks/rank*.log"))
                ),
            ):
                emit(
                    f"{PREFIX} WARNING A compiled kernel couldn't be loaded ({lost[0]}), so this run may be slower. "
                    "Check that your copy of common/opt_core is complete and unmodified."
                )
            elif lost := re.findall(
                r"NAMED_FALLBACK:.*(?:_failed|:error:|missing_on_disk|cannot_load|cannot_be_used|digest:|payload:|loadcheck|members:_none|:carry |CUDA_ERROR|v4:none|probe-failed|no_sm_(?:80|90a)_member|refused=native\S*:import:).*",
                log_text,
            ):
                emit(
                    "\n".join(
                        [f"{PREFIX} WARNING These GPU kernels failed, so slower ones were used:", *dict.fromkeys(lost)]
                    )
                )
        for event in dict.fromkeys((it.get("sbatch") or {}).get("dtk_attn_event") for it in fwd["items"]):
            # Skip `apb_word_refused` events without `:import:`, which only mean the shape is unsupported.
            if event and (":import:" in event or not event.startswith("apb_word_refused")):
                emit(
                    f"{PREFIX} WARNING: the sampler's fastest attention kernel couldn't run, so another one "
                    f"was used. Reason: {event}"
                )
        emit(kernels_line(rep["kernel_routes"], stack.kernel_routes(), rep["census"]))
        lever_states = {}
        for lever in list(_registry.LEVERS) + list(_big.LEVER_ORDER):
            text, lever_states[lever] = lever_line(lever, rep)
            emit(text)
        rp = fwd.get("rowpair") or {}
        if rp.get("trimul_rows") is not None:
            rep["trimul_rows"] = rp["trimul_rows"]
        if rp.get("trimul_rows_line"):
            emit(rp["trimul_rows_line"])
        events = []
        skipped = {l: st[1] for l, st in lever_states.items() if st[0] == "skipped" and l in _big.LEVER_ORDER}
        if skipped:
            events.append({"kind": "big", "skipped": skipped})
            emit(line("BIG", agree=0, skipped=",".join(sorted(skipped))))
        skipped = rep["package_levers_skipped"]  # Skipped optimizations do not count as missing.
        if rep.get("package_levers_applied") is not None and tuple(rep["package_levers_applied"]) != tuple(
            l for l in (rep.get("package_levers") or ()) if l not in skipped
        ):
            missing = [
                l
                for l in (rep.get("package_levers") or ())
                if l not in rep["package_levers_applied"] and l not in skipped
            ]
            events.append(
                {
                    "kind": "levers",
                    "requested": list(rep.get("package_levers") or ()),
                    "applied": list(rep["package_levers_applied"]),
                    "missing": missing,
                }
            )
            emit(
                line(
                    "LEVERS",
                    requested=",".join(rep.get("package_levers") or ()) or "none",
                    applied=",".join(rep["package_levers_applied"]) or "none",
                    agree=0,
                    missing=",".join(missing) or "none",
                    scope="package",
                )
            )
        if rep.get("levers_applied") is not None and tuple(rep["levers_applied"]) != tuple(rep["levers"]):
            missing = [l for l in rep["levers"] if l not in rep["levers_applied"]]
            events.append(
                {
                    "kind": "levers",
                    "requested": list(rep["levers"]),
                    "applied": list(rep["levers_applied"]),
                    "missing": missing,
                }
            )
            emit(
                line(
                    "LEVERS",
                    requested=_modes.levers_label(rep["levers"]),
                    applied=_modes.levers_label(rep["levers_applied"]),
                    agree=0,
                    missing="+".join(missing) or "none",
                )
            )
        acct = _registry.fallback_account(
            [{**r, "name": n} for n, it in items.items() for r in (it.get("forwards") or [])], rep["fallback_events"]
        )
        rep["fallbacks_expected"], unexpected = acct["expected"], acct["unexpected"]
        for lever in sorted(set(rep["fallback_events"]) | set(rep["dead"]) | set(unexpected)):
            lv = acct["levers"].get(lever) or {"observed": 0, "accounted": 0, "size_gated": {}}
            emit(
                line(
                    "FALLBACK",
                    lever=lever,
                    **{census_word(k): v for k, v in (rep["fallback_events"].get(lever) or {}).items()},
                    expected=int(lever not in unexpected and lever not in rep["dead"]),
                    dead=int(lever in rep["dead"]),
                    observed=lv["observed"],
                    accounted=lv["accounted"],
                    size_gated=",".join(
                        f"{census_word(k).replace('fallback_', '', 1)}:{'+'.join(str(n) for n in names)}"
                        for k, names in sorted(lv["size_gated"].items())
                    )
                    or "none",
                )
            )
        for rank in range(1, int(rep["n_gpu"])):  # `fwd` covers only the first GPU, so check the other ranks' reports.
            other = read_report(os.path.join(work, f"forward.json.rank{rank}.json")) or {}
            missed = _registry.fallback_account(other.get("items") or [], other.get("fallback_events") or {})[
                "unexpected"
            ]
            for lever, why in (
                {lever: ", ".join(counts) for lever, counts in missed.items()} | (other.get("dead") or {})
            ).items():
                if lever not in unexpected and lever not in rep["dead"]:
                    emit(
                        f"{PREFIX} WARNING: on GPU {rank + 1} of {rep['n_gpu']}, slower code ran in place of the "
                        f"optimization {lever}. Reason: {why}"
                    )
        if unexpected or rep["dead"]:  # An unexpected kernel fallback, or an optimization that could not run.
            events.append(
                {"kind": "fallback", "counts": unexpected, "dead": rep["dead"], "expected": rep["fallbacks_expected"]}
            )
        # Mode `off` must not enable the kit's kernels or record kernel counters.
        if rep["mode"] == "off" and (rep["census"] is not None or fwd.get("kernels_enabled")):
            events.append(
                {"kind": "stock", "census": rep["census"], "kernels_enabled": bool(fwd.get("kernels_enabled"))}
            )
            emit(line("STOCK", census="present", kernels_enabled=int(bool(fwd.get("kernels_enabled"))), ok=0))
        if events:
            partial = {"events": events, "kinds": [e["kind"] for e in events], "allow_partial": bool(a.allow_partial)}
            # Accept deviations that cost only time or memory, even without --allow-partial.
            if all(e["kind"] == "fallback" or list(e.get("skipped", ())) == ["expandable_segments"] for e in events):
                partial["allow_partial"] = True
                if "big" in partial["kinds"]:
                    emit(
                        f"{PREFIX} WARNING: expandable_segments seems to be off, so this run may have used more GPU "
                        f"memory. Reason: {lever_states['expandable_segments'][1]}"
                    )
                for lever in sorted({*unexpected, *rep["dead"]}):
                    census = rep["census"] or {}
                    causes = [*unexpected.get(lever, ()), *(k for k in census.get(lever) or () if k.startswith("refused:")), *(n for n in (census.get("arch") or {}).get("notices") or () if "is unavailable" in n and n.split(":")[0] in lever)]
                    emit(
                        f"{PREFIX} WARNING: slower code ran in place of the optimization {lever}. Reason: "
                        f"{rep['dead'].get(lever) or ', '.join(causes)}"
                    )
    post = None
    if post_rec is not None:
        steps.append(post_rec)
        post = step_report(work, "postprocess")
        reports["postprocess"] = post
    elif ok_names and post_argv is not None:
        for n in ok_names:
            post_argv += ["--item", post_item(n)]
        steps.append(
            run_step("postprocess", post_argv, env_jax, os.path.join(work, "postprocess.log"), on_line=notes())
        )
        post = step_report(work, "postprocess")
        reports["postprocess"] = post
    if ok_names and post is not None:
        done = {it["name"]: it for it in post.get("items", [])}
        for n in list(ok_names):
            it = done.get(n)
            if it and it.get("ok"):
                items[n].update(files=it.get("files"), ranking=it.get("ranking"), top=it.get("top"))
                items[n]["ok"] = "error" not in items[n]
            else:
                items[n]["error"] = "; ".join(
                    x
                    for x in (
                        items[n].get("error"),
                        (
                            "postprocess: "
                            f"{it.get('error') if it else 'no result was reported (' + step_reason(steps[-1]) + ')'}"
                        ),
                    )
                    if x
                )
                ok_names.remove(n)
    for n, it in items.items():
        if it["ok"]:
            shutil.rmtree(os.path.join(work, n), ignore_errors=True)
            if n in searched:
                shutil.rmtree(os.path.dirname(searched[n]), ignore_errors=True)
        elif all(seed["ok"] for seed in it.get("forwards", ())):  # A failed seed already has a FAILED line.
            emit(line("FAILED", item=n, error=str(it.get("error")).replace("\n", " ")[:400]))
    chain_wall = round(time.monotonic() - t_chain, 1)  # End-to-end wall time, reported when steps overlap.
    names = list(items := done_before | items)
    n_ok = sum(1 for it in items.values() if it["ok"])
    ok = n_ok == len(items) and all(s["ok"] for s in steps)
    # A run that deviated from its mode keeps its outputs but exits nonzero unless `allow_partial` is set or implied.
    rc = EXIT_OK if ok else EXIT_FAILED
    if partial is not None and ok and not partial["allow_partial"]:
        rc = EXIT_NOT_ACTIVE
        emit(
            line(
                "PARTIAL",
                refused="+".join(partial["kinds"]),
                rc=EXIT_NOT_ACTIVE,
                opt_out="--allow-partial",
                stock="--mode off",
            )
        )
    if n_gpu_mismatch:  # A GPU count mismatch exits 3, even with --allow-partial.
        rc = EXIT_NOT_ACTIVE
    rc = rc or rc_before
    global _LAST_RUN
    _LAST_RUN = _run_record.build(
        rep, steps, [items[n] for n in names], inputs, sys.argv, ok, proof=proof, partial=partial, reports=reports
    )
    tc = templates_census([items[n] for n in names])
    emit(
        line(
            "TEMPLATES",
            items=tc["items"],
            declared=tc["declared"],
            live=tc["live"],
            refused=0,
            reason=None,
            dummy_only=tc["dummy_only"],
            none=tc["none"],
            real=f"{tc['slots_live']}/{tc['slots']}",
            form=templates_form(rep["n_gpu"]),
        )
    )
    emit(
        line(
            "PART" if later else "DONE",
            ok=int(ok),
            rc=rc,
            items=f"{n_ok}/{len(items)}",
            failed=",".join(n for n in names if not items[n]["ok"]) or "none",
            partial=(("allowed" if partial["allow_partial"] else "REFUSED") + ":" + "+".join(partial["kinds"]))
            if partial
            else "none",
            templates=f"{tc['live']}/{tc['declared']}",
            **dict(stack.n_gpu_fields(rep["n_gpu"])),
            wall_s=(wall := round(wall_before + (chain_wall if launched else sum(s["wall_s"] for s in steps)), 1)),
            **({} if rc == EXIT_OK else {"work": work}),
        )
    )
    if later:
        for features in list(pathlib.Path(work).glob("*/seed-*")):
            if not (features / "result.npz").exists():
                shutil.rmtree(features, ignore_errors=True)
        saved = saved_searches(work, later)
        rest = argparse.Namespace(**vars(a) | {"earlier_parts": (items, rc, wall), "searched": searched | saved})
        if rc == EXIT_OK and not saved:
            shutil.rmtree(work, ignore_errors=True)
            return cmd_pred(rest)
        rc = cmd_pred(rest)
    if rc == EXIT_OK:
        shutil.rmtree(work, ignore_errors=True)
    return rc


TEMPLATE_FORMS = ("dense", "row_born")  # `dense` on one GPU, `row_born` when pair rows are sharded across GPUs.


def templates_form(n_gpu: int) -> str:
    """Return the TEMPLATES line's `form=` value for this GPU count."""
    return TEMPLATE_FORMS[1] if dict(stack.n_gpu_fields(int(n_gpu))).get("sharding") == "rowpair" else TEMPLATE_FORMS[0]


def cmd_check(a) -> int:
    if refused := refused_mode_line(a):
        emit(refused)
        return EXIT_NOT_ACTIVE
    no_compile_alias(a)
    try:
        rep = stack.check(a.mode, n_gpu=a.n_gpu)
    except _modes.UnsupportedMode as e:
        emit(f"check: {e}")
        return EXIT_USAGE
    if not stack.visible_gpus():
        emit(f"{PREFIX} WARNING No NVIDIA GPU was detected. Predictions need one.")
    if a.json:
        print(dump(rep))
    else:
        from .report import activation_line

        emit(activation_line(rep))
    return EXIT_OK if rep["active"] else EXIT_NOT_ACTIVE


def cmd_exports(a) -> int:
    """Print shell checks for the config's required variables."""
    print(stack.config_exports())
    return EXIT_OK


_LAST_RUN = None


def last_run():
    """Return the record of the last `pred` in this process, or None."""
    return _LAST_RUN


# Warm-up: short predictions that fill the compile caches ahead of the first real run.
WARM_ALL = "all"
WARM_SIZES = (448, 832, 1216)  # Padded lengths of 400, 800 and 1200-token inputs under `fast` and `big`.
# Reduced settings that still trigger compilation and CUDA graph capture.
WARM_KNOBS = {"num_recycles": 1, "diffusion_steps": 8}
# A real 110-residue chain, repeated to build the synthetic inputs.
WARM_RESIDUES = (
    "AQVINTFDGVADYLQTYHKLPDNYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADINYTSGFRNSDRILYSSDWLIYKTTDHYQTFTKIR"
)
WARM_PREFIX = "warm"


def warm_modes(mode: Optional[str]) -> List[str]:
    if mode == WARM_ALL:
        return list(_modes.MODES)
    mode = (mode or _modes.mode_from_env()).strip()
    if mode in _modes.REFUSED_MODES:
        raise _modes.UnsupportedMode(_modes.REFUSED_MODES[mode])
    if mode not in _modes.MODES:
        raise _modes.UnsupportedMode(
            f"unknown mode {mode!r}; modes are {' | '.join(_modes.MODES)} (or {WARM_ALL} for every mode)"
        )
    return [mode]


def warm_sequence(n_tokens: int) -> str:
    n = int(n_tokens)
    if n < 1:
        raise ValueError(f"warm: a synthetic input needs at least one residue, got {n_tokens!r}")
    return (WARM_RESIDUES * (-(-n // len(WARM_RESIDUES))))[:n]


def warm_fold_input(n_tokens: int, seed: int = 1) -> dict:
    """Build a single-chain fold input of `n_tokens` residues that needs no search."""
    seq = warm_sequence(n_tokens)
    return {
        "name": f"{WARM_PREFIX}{int(n_tokens):04d}",
        "dialect": "alphafold3",
        "version": 2,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "modifications": [],
                    "unpairedMsa": f">query\n{seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "modelSeeds": [int(seed)],
    }


def warm_inputs(dir_: str, sizes=WARM_SIZES) -> List[str]:
    os.makedirs(dir_, exist_ok=True)
    paths = []
    for n in sorted({int(s) for s in sizes}):
        fi = warm_fold_input(n)
        p = os.path.join(dir_, fi["name"] + ".json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(fi, f)
        paths.append(p)
    return paths


def cache_census(root: Optional[str]) -> tuple:
    """Return (files, bytes) under the cache root."""
    files = size = 0
    if root and os.path.isdir(root):
        for dp, _, fs in os.walk(root):
            for f in fs:
                try:
                    size += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    continue
                files += 1
    return files, size


def cache_word(c: tuple) -> str:
    return f"{int(c[0])}files/{c[1] / 1e6:.1f}MB"


def warm_pred_args(mode: str, inputs: List[str], output_dir: str, quiet: bool = False) -> argparse.Namespace:
    argv = ["pred", "--mode", mode, "--output_dir", output_dir, "--norun_data_pipeline"] + (
        ["--quiet"] if quiet else []
    )
    for k, v in WARM_KNOBS.items():
        argv += [f"--{k}", str(v)]
    for p in inputs:
        argv += ["--json_path", p]
    return build_parser().parse_args(argv)


def warm_sizes_word(run: Optional[dict], requested: Optional[List[int]]) -> str:
    if requested:
        return ",".join(str(int(s)) for s in requested)
    items = (run or {}).get("items") or []
    got = [it.get("bucket") or it.get("n_tokens") for it in items]
    if got and all(g is not None for g in got):
        return ",".join(str(int(g)) for g in got)
    return "named"


def warm_rc(rcs: List[int]) -> int:
    """Return the most severe of the per-mode exit codes."""
    for code in (EXIT_FAILED, EXIT_NOT_ACTIVE, EXIT_USAGE):
        if code in rcs:
            return code
    return next((r for r in rcs if r != EXIT_OK), EXIT_OK)


def cmd_warm(a) -> int:
    """Run one short prediction per mode to fill the compile caches."""
    try:
        wanted = warm_modes(a.mode)
    except _modes.UnsupportedMode as e:
        emit(f"warm: {e}")
        return EXIT_USAGE
    named = [stack.absolute(p) for p in list(a.inputs or []) + input_paths(a)]
    missing = [p for p in named if not os.path.isfile(p)]
    if missing:
        emit(f"warm: input not found: {missing}")
        return EXIT_USAGE
    global _LAST_RUN
    root = stack.cache_root()
    # Seed a cold cache first, if a pre-filled one exists, so that `new_files` doesn't count copied files.
    emit(stack.cache_seed_line(stack.seed_cache_root(root)))
    tmp = tempfile.mkdtemp(prefix="af3_torch_warm_")
    rcs: List[int] = []
    try:
        inputs = named or warm_inputs(os.path.join(tmp, "inputs"))
        requested = None if named else [int(item_name(p)[len(WARM_PREFIX) :]) for p in inputs]
        for m in wanted:
            before = cache_census(root)
            t0 = time.monotonic()
            prev = _LAST_RUN
            rc = cmd_pred(warm_pred_args(m, inputs, os.path.join(tmp, "out", m), quiet=a.quiet))
            run = _LAST_RUN if _LAST_RUN is not prev else None
            after = cache_census(root)
            emit(
                line(
                    "WARM",
                    mode=m,
                    sizes=warm_sizes_word(run, requested),
                    inputs="named" if named else "synthetic",
                    cache_root=root,
                    cache_before=cache_word(before),
                    cache_after=cache_word(after),
                    new_files=after[0] - before[0],
                    seconds=round(time.monotonic() - t0, 1),
                    rc=rc,
                )
            )
            rcs.append(rc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return warm_rc(rcs)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="af3-torch-opt", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--mode", default=None, help=f"{' | '.join(_modes.MODES)} (default: $AF3_TORCH_OPT, else {_modes.DEFAULT_MODE})")
        p.add_argument("--n_gpu", type=int, default=_modes.N_GPU_DEFAULT, help=f"number of GPUs on this machine to split each prediction across: {', '.join(str(x) for x in _modes.N_GPU_SUPPORTED)} (default: 1). More than 1 requires --mode big")
        p.add_argument("--quiet", action="store_true")
        p.add_argument("--no-compile", dest="no_compile", action="store_true", help=f"turn off torch.compile, which only fast and big use. Same as {_modes.ENV_LEVERS_OFF}=compile")

    p = sub.add_parser("pred", help="predict structures")
    common(p)
    p.add_argument("--json_path", type=stack.input_path, action="append", help="path to an input JSON file (can be repeated)")
    p.add_argument("--input_dir", type=stack.input_path, help="path to a directory of input JSON files")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_dir", default=None, help="the weights file, or the directory that contains it (default: $AF3_TORCH_PARAMS_DIR)")
    for name, what in (
        (
            "run_data_pipeline",
            (
                "whether to search for MSAs and templates (default: true). Chains that already have unpairedMsa, "
                "pairedMsa and templates are skipped"
            ),
        ),
        (
            "run_inference",
            (
                "whether to run the model (default: true). If false, only the data pipeline runs, and "
                "<name>_data.json is written for each input"
            ),
        ),
    ):
        p.add_argument(
            f"--{name}", nargs="?", const=True, default=True, type=bool_flag(name), metavar="true|false", help=what
        )
        p.add_argument(f"--no{name}", dest=name, action="store_const", const=False, help=f"the same as --{name}=false")
    for name in STOCK_PIPELINE_STRINGS:
        if name == "db_dir":
            p.add_argument("--db_dir", action="append", default=None, help="path to the directory that contains the databases (default: $HOME/public_databases). Can be repeated to search several directories in order")
        else:
            p.add_argument(
                f"--{name}",
                default=None,
                help=(
                    "latest template release date to use, as YYYY-MM-DD (default: 2021-09-30)"
                    if name == "max_template_date"
                    else "path to this program (default: found on PATH)"
                    if name.endswith("_binary_path")
                    else "path to this database (default: found in --db_dir)"
                ),
            )
    for name in STOCK_PIPELINE_INTS:
        p.add_argument(
            f"--{name}",
            type=int,
            default=None,
            help=f"number of CPUs for {name.removesuffix('_n_cpu')} (default: min(cpu_count, 8))",
        )
    p.add_argument("--num_diffusion_samples", type=int, default=_modes.STOCK_NUM_DIFFUSION_SAMPLES, help="number of diffusion samples per seed (default: 5)")
    p.add_argument("--resolve_msa_overlaps", nargs="?", const=True, default=True, type=bool_flag("resolve_msa_overlaps"), metavar="true|false",
                   help="for two or more different protein chains, drop the rows of unpairedMsa that repeat the query or a "
                        "paired row (default: true, as in AlphaFold 3). Use false if you paired the rows by hand")
    p.add_argument("--noresolve_msa_overlaps", dest="resolve_msa_overlaps", action="store_false", help="the same as --resolve_msa_overlaps=false")
    p.add_argument("--fastnn", nargs="?", const=True, default=None, type=fastnn_flag, metavar="true|false", help="use xfold's Triton kernels (the default in off and exact). fast and big use their own kernels, with or without this flag")
    p.add_argument("--nofastnn", dest="fastnn", action="store_const", const=False, help="use plain PyTorch operations instead of xfold's fastnn kernels in mode off. Mode exact then runs as off. It has no effect in modes fast and big")
    p.add_argument("--num_recycles", type=int, default=None, help="number of recycles (default: 10)")
    p.add_argument("--diffusion_steps", type=int, default=None, help="number of diffusion steps (default: 200)")
    p.add_argument("--allow-partial", action="store_true", help="exit 0 instead of 3 if the final check of the optimizations fails")
    p.set_defaults(fn=cmd_pred)
    p = sub.add_parser(
        "stock",
        help="run xfold's original run_alphafold.py, without optimizations, using the Python in $AF3_TORCH_STOCK_PY",
    )
    stock_cli.add_args(p)
    p.set_defaults(fn=lambda a: stock_cli.run(a, run_step))
    p = sub.add_parser("check", help="check the setup without running a prediction")
    common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser(
        "warm",
        help=(
            "fill the compile caches in AF3_TORCH_CACHE_ROOT by running short predictions on the given inputs, or on "
            "synthetic inputs of 448, 832 and 1,216 tokens"
        ),
    )
    p.add_argument("--mode", default=None, help=f"{' | '.join(_modes.MODES)} | {WARM_ALL} (default: $AF3_TORCH_OPT, else {_modes.DEFAULT_MODE}; {WARM_ALL} = every mode in turn)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--json_path", type=stack.input_path, action="append", help="input JSON file to use instead of the synthetic inputs, so that kernels are compiled for its size (can be repeated)")
    p.add_argument("--input_dir", type=stack.input_path, help="directory of input JSON files to use instead of the synthetic inputs")
    p.add_argument(
        "inputs", type=stack.input_path, nargs="*", metavar="JSON", help="input JSON files (the same as --json_path)"
    )
    p.set_defaults(fn=cmd_warm)
    p = sub.add_parser(
        "exports", help="print shell commands that check the required environment variables (used by configs/<gpu>.env)"
    )
    p.set_defaults(fn=cmd_exports)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    before = {name: os.environ.get(name) for name in ("AF3_TORCH_PARAMS_DIR", _modes.ENV_LEVERS_OFF)}
    try:
        return a.fn(a)
    finally:  # Keep --model_dir and --no-compile from leaking into later in-process calls.
        for name, value in before.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


if __name__ == "__main__":
    sys.exit(main())
