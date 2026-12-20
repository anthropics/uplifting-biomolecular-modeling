# Restates code from Genie 3's config/loader.py and runtime/shards.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-16): adapts the code for the shards'
# ranges and completion markers to this kit's command.
"""Run one Genie 3 design request from upstream's experiment YAML in any mode.

Mode `off` runs upstream's `genie3 generate` in a subprocess without optimization settings. Other
modes run the kit's driver. Both write upstream's PDB layout plus `opt_manifest.json`.
"""

from __future__ import annotations

import contextlib
import copy
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import yaml

from . import det, jitdirs, manifest as _manifest, one_gpu, outputs as _outputs, report as _report, stack
from .codes import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK
from .modes import ModeError, batch_size, effective, precision_of, trimul_of, request_batch, resolve
from .registry import FORBIDDEN_LINES, KIT_DIRS, LEVERS

REQUEST_NAME, TIMINGS_NAME, STOCK_LOG, DRIVER_LOG, PROOF_NAME, PINS_NAME = (
    "request.yaml",
    "timings.json",
    "stock.log",
    "design.log",
    "stock_env_proof.json",
    "pins_check.json",
)
PR_SET_PDEATHSIG = 1  # prctl option that signals a child when its parent dies.
STOCK_VERB = "generate"
SELECTION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# Dataset sources, as in src/genie3/generation/config/data/sample_dataset.py.
TARGET_SOURCES = ("target", "unconditional", "motif")
# TF32 override variables that `kernels_census` reports.
TF32_ENV = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "TORCH_ALLOW_TF32_CUDNN_OVERRIDE")


class DesignError(ValueError):
    """Raised for a request that cannot be read."""


def stock_flag_words(
    verbose: bool = False,
    log_dir: Optional[str] = None,
    num_devices: Optional[int] = None,
    shard_id: Optional[int] = None,
    num_shards: Optional[int] = None,
) -> List[str]:
    """Return upstream's `generate` flags for the subprocess (follows src/genie3/cli.py:57-110)."""
    words: List[str] = []
    if verbose:
        words.append("--verbose")
    if log_dir is not None:
        words += [det.LOG_DIR_FLAG, stack.absolute(log_dir)]
    if num_devices is not None:
        words += ["--num-devices", str(int(num_devices))]
    if shard_id is not None:
        words += ["--shard-id", str(int(shard_id))]
    if num_shards is not None:
        words += ["--num-shards", str(int(num_shards))]
    return words


def stock_only(raw: dict) -> List[str]:
    """Return the config features that only mode `off` supports."""
    # Upstream accepts the sampler section in either place.
    samplers = _at(raw, ("generation", "sampler")), _at(raw, ("generation", "inference", "sampler"))
    parts = {
        "beam search": _at(raw, ("generation", "inference", "search")),
        "predict_sidechain": any(
            _at(s, ("sampler", "predict_sidechain")) or _at(s, ("predict_sidechain",)) for s in samplers
        ),
    }
    return [part for part, asked in parts.items() if asked]


def gpus_asked(raw: dict, num_devices: Optional[int] = None):
    asked = num_devices if num_devices is not None else _at(raw, ("runtime", "num_devices"))
    with contextlib.suppress(TypeError, ValueError):
        if float(asked) == int(asked):
            return int(asked)
    return 1 if asked is None else asked


def kit_refusals(raw: dict, num_devices: Optional[int] = None) -> List[str]:
    gpus = gpus_asked(raw, num_devices)
    return [] if isinstance(gpus, int) else [f"num-devices={gpus!r}: the value must be a whole number"]


def shard_slice(n_sample: int, shard_id: Optional[int], num_shards: Optional[int], per_run: int = 1) -> Tuple[int, int]:
    """Return this shard's (start, stop) design indices.

    Slicing follows upstream's config/loader.py _apply_shard_to_config.
    """
    n = int(n_sample)
    m = int(num_shards) if num_shards is not None else 1
    if m <= 1:
        return 0, n
    per = -(-n // (m * per_run)) * per_run
    start = min(int(shard_id or 0) * per, n)
    return start, min(start + per, n)


def shard_marker(out_dir: str, shard_id: int, num_shards: int, problems: List[str]) -> List[str]:
    """Write upstream's shard-completion markers and return their paths.

    Locations follow runtime/shards.py write_generation_shard_marker.
    """
    written = []
    for d in _marker_targets(out_dir, problems):
        md = os.path.join(d, ".shard_markers")
        os.makedirs(md, exist_ok=True)
        mp = os.path.join(md, f"generate_shard_{int(shard_id)}_of_{int(num_shards)}.done")
        open(mp, "a").close()
        written.append(mp)
    return written


def _marker_targets(out_dir: str, problems: List[str]) -> List[str]:
    """Return the directories that hold shard markers.

    Locations follow runtime/shards.py write_generation_shard_marker / is_generation_shard_done.
    """
    if not os.path.isdir(out_dir):
        return [out_dir]
    selected = [p for p in problems if p != _outputs.UNCONDITIONAL]
    dirs = sorted(
        os.path.join(out_dir, d) for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d, "pdbs"))
    )
    if selected:
        dirs = [d for d in dirs if os.path.basename(d) in selected]
    return dirs or [out_dir]


def shard_done(out_dir: str, shard_id: int, num_shards: int, problems: List[str]) -> Optional[List[str]]:
    """Return the marker paths if this shard already completed, else None.

    The resume rule follows upstream's workflow.py.
    """
    paths = [
        os.path.join(d, ".shard_markers", f"generate_shard_{int(shard_id)}_of_{int(num_shards)}.done")
        for d in _marker_targets(out_dir, problems)
    ]
    return paths if all(os.path.isfile(p) for p in paths) else None


def load_request(path: str) -> dict:
    try:
        raw = yaml.safe_load(open(path, encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise DesignError(f"Couldn't read config file {path}: {e}") from e
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("generation"), dict)
        or not isinstance(raw["generation"].get("dataset"), dict)
    ):
        raise DesignError(
            f"Missing required section `generation.dataset` in {path}. Pass a Genie 3 experiment configuration file."
        )
    return raw


def missing_input(raw: dict, root: str) -> Optional[str]:
    needed, dataset = list(weights_paths(raw, root) or ()), _at(raw, ("paths", "dataset"))
    if dataset and raw["generation"]["dataset"].get("source") in ("target", "motif"):
        needed.append(os.path.join(dataset, "problems"))
        for name in request_problems(raw, root):
            needed.append(os.path.join(dataset, "problems", name + ".json"))
            with contextlib.suppress(OSError, ValueError):
                problem = json.loads(Path(root, needed[-1]).read_bytes())
                needed += problem.get("motif_filepaths") or [problem.get("target_pdb_filepath", "")]
    return next((path for path in needed if not os.path.exists(os.path.join(root, path))), None)


def work_dir(raw: dict, checkout: Optional[str]) -> Optional[str]:
    here = os.environ.get(stack.ENV_CALLER_DIR)
    # `genie3 run` looks for the designs relative to its working directory.
    within_run = os.environ.get("GENIE3_PARENT_COMMAND") == "run"
    missing = here and checkout and not within_run and missing_input(raw, here)
    if missing and not missing_input(raw, checkout):
        _report.emit(
            _report.note_line(
                f"{missing} was not found in the current directory, so relative paths in the config, including "
                f"outputs, are resolved against {checkout}"
            )
        )
        return checkout
    return here or checkout


def request_out_dir(raw: dict, root: Optional[str]) -> Optional[str]:
    """Return the request's absolute output directory, or None if it names none.

    The lookup follows upstream's loader.py:246-259. Relative paths resolve against `root`.
    """
    gen = raw.get("generation") if isinstance(raw.get("generation"), dict) else {}
    io = gen.get("io") if isinstance(gen.get("io"), dict) else {}
    paths = raw.get("paths") if isinstance(raw.get("paths"), dict) else {}
    d = io.get("outdir") or paths.get("rootdir") or paths.get("outdir")
    if not d:
        return None
    d = str(d)
    return stack.absolute(root or "", d)


def weights_paths(raw: dict, root: Optional[str]) -> Optional[Tuple[str, str]]:
    """Return the request's own (checkpoint, config) paths, or None."""
    base = (
        (raw.get("generation") or {}).get("base") if isinstance((raw.get("generation") or {}).get("base"), dict) else {}
    )
    if not base.get("checkpoint") and not base.get("config"):
        return None
    out = []
    for key, rel in zip(("checkpoint", "config"), stack.WEIGHT_FILES):
        v = base.get(key)
        if v:
            # Leave the path unnormalized so we check the same file that upstream opens.
            out.append(os.path.join(root or os.getcwd(), os.fsdecode(v) if isinstance(v, bytes) else str(v)))
        else:
            out.append(os.path.join(root or os.getcwd(), "pretrained", "v1", *rel.split("/")))
    return out[0], out[1]


def compose_request(
    raw: dict,
    out_dir: Optional[str],
    weights: Optional[str],
    seed: Optional[int] = None,
    n_sample: Optional[int] = None,
    selections: Optional[str] = None,
    det_level: int = det.DEFAULT_LEVEL,
    batch: Optional[int] = None,
) -> Tuple[dict, dict]:
    """Return a copy of the request with this pass's overrides, and a record of them."""
    req = copy.deepcopy(raw)
    composed: Dict[str, object] = {}
    req.setdefault("paths", {})
    if not isinstance(req["paths"], dict):
        raise DesignError("Config section `paths` must be a mapping.")
    gen = req["generation"]
    if out_dir is not None:
        req["paths"]["rootdir"] = stack.absolute(out_dir)
        req["paths"].pop("outdir", None)
        composed["paths.rootdir"] = req["paths"]["rootdir"]
        io = gen.get("io")
        if isinstance(io, dict) and "outdir" in io:  # Upstream rejects an outdir that differs from paths.rootdir.
            del io["outdir"]
            composed["generation.io.outdir"] = "removed (overridden by --out_dir)"
    req.setdefault("experiment", {})
    if not isinstance(req["experiment"], dict):
        raise DesignError("Config section `experiment` must be a mapping.")
    if out_dir is not None:
        req["experiment"].setdefault("name", os.path.basename(stack.absolute(out_dir)))
    s = det.request_seed(raw, seed, det_level=det_level)
    if s is None:
        composed["experiment.seed"] = "absent (no seed was set)"
    else:
        if req["experiment"].get("seed") != s:
            composed["experiment.seed"] = s
        req["experiment"]["seed"] = s
    base = gen.get("base") if isinstance(gen.get("base"), dict) else None
    # GENIE3_WEIGHTS applies only when the request names no weights.
    if weights and not (base and (base.get("checkpoint") or base.get("config"))):
        base = gen.setdefault("base", {})
        base["checkpoint"] = os.path.join(weights, *stack.WEIGHT_FILES[0].split("/"))
        base["config"] = os.path.join(weights, *stack.WEIGHT_FILES[1].split("/"))
        composed["generation.base.checkpoint"] = base["checkpoint"]
        composed["generation.base.config"] = base["config"]
    ds = gen["dataset"]
    if n_sample is not None:
        ds["n_sample"] = int(n_sample)
        composed["generation.dataset.n_sample"] = int(n_sample)
    if selections is not None:
        ds["selections"] = selections
        composed["generation.dataset.selections"] = selections
    if batch is not None:
        ds["batch_size"] = int(batch)
        composed["generation.dataset.batch_size"] = int(batch)
    return req, composed


def request_problems(req: dict, genie3_root: Optional[str]) -> List[str]:
    """Return the problem names a request runs, or [] if unknown."""
    ds = req["generation"]["dataset"]
    if ds.get("source") == "unconditional":
        return [_outputs.UNCONDITIONAL]
    sel = ds.get("selections")
    files = {}
    if ds.get("source") in ("target", "motif") and genie3_root and req["paths"].get("dataset"):
        files = {f.stem: f for f in Path(genie3_root, req["paths"]["dataset"], "problems").glob("[!.]*.json")}
    problems = (
        [x.strip() for x in str(sel).split(",") if x.strip() and SELECTION_RE.match(x.strip())]
        if sel
        else sorted(files)
    )
    if ds.get("source") == "target" and ds.get("tags") is not None:
        tags = set(str(ds["tags"]).strip().split(","))
        tagged = [
            p for p in problems if p not in files or tags.intersection(json.loads(files[p].read_bytes()).get("tag", ()))
        ]
        # If no problem matches the tags, keep all problems so the pass is reported incomplete.
        problems = tagged or problems
    return problems


def request_record(
    req: dict,
    composed: dict,
    problems: List[str],
    request_path: str,
    shard_id: Optional[int] = None,
    num_shards: Optional[int] = None,
) -> dict:
    """Return a record of the request and the designs that this pass should write.

    Design names follow upstream's sample_dataset/target.py:98-102, unconditional.py:61-65.
    """
    ds = req["generation"]["dataset"]
    n = ds.get("n_sample")
    search, per_run = _at(req, ("generation", "inference", "search")), 1
    # Designs per run are n_output if positive, else beam_width, which defaults to 4 in upstream's loader.py.
    if _at(search, ("name",)) == "beam":
        per_run = max(int(_at(search, ("search", "n_output")) or 0), 0) or int(
            _at(search, ("search", "beam_width")) or 4
        )
    lo, hi = shard_slice(n, shard_id, num_shards, per_run) if isinstance(n, int) else (0, None)
    # Ignore sample_index_offset when sharding, since upstream overwrites it.
    if hi is not None and num_shards is None and isinstance(ds.get("sample_index_offset"), int):
        lo, hi = lo + ds["sample_index_offset"], hi + ds["sample_index_offset"]
    k = (hi - lo) if hi is not None else None
    rec = {
        "path": stack.absolute(request_path),
        "source": ds.get("source"),
        "problems": problems,
        "n_sample": n,
        "seed": req["experiment"].get("seed"),
        "batch_size": ds.get("batch_size"),
        "selections": ds.get("selections"),
        "dataset": req["paths"].get("dataset"),
        "sampler": (req["generation"].get("sampler") or req["generation"].get("inference") or {}),
        "composed": composed,
        "designs_expected": (len(problems) * k) if (problems and k is not None) else None,
        "names_expected": None,
        "shard": f"{int(shard_id or 0)}/{int(num_shards)}"
        if (num_shards is not None and int(num_shards) > 1)
        else None,
        "design_indices": [lo, hi] if hi is not None else None,
    }
    if problems and k is not None and ds.get("source") in ("target", "motif"):
        # PDB file names follow postprocess.py.
        rec["names_expected"] = {p: [f"{p}_{i}" for i in range(lo, hi)] for p in problems}
    if (
        ds.get("source") == "unconditional"
        and all(isinstance(ds.get(x), int) for x in ("min_length", "max_length", "length_step"))
        and k is not None
    ):
        # One design per (length, sample), as in sample_dataset/unconditional.py:55-65.
        lengths = list(range(int(ds["min_length"]), int(ds["max_length"]) + 1, int(ds["length_step"])))
        rec.update(
            lengths=lengths,
            designs_expected=len(lengths) * k,
            names_expected={_outputs.UNCONDITIONAL: [f"{L}_{i}" for L in lengths for i in range(lo, hi)]},
        )
    return rec


def write_request(req: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, REQUEST_NAME)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(req, fh, sort_keys=False)
    return p


def stock_environment(environ=None) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Build upstream's subprocess environment with optimization settings stripped.

    Returns (env, stripped names, names or prefixes that must be absent).
    """
    environ = os.environ if environ is None else environ
    se = stack.pins()["stock_environment"]
    absent, allowed = list(se["must_be_absent_prefixes"]), list(se.get("allowed_exceptions", []))
    env, stripped = {}, []
    for k, v in environ.items():
        hit = k.startswith(tuple(absent)) and k not in allowed
        if hit:
            stripped.append(k)
            continue
        env[k] = v
    kits = [stack.kit_dir(k) for k in KIT_DIRS]
    if env.get("PYTHONPATH"):
        keep = [
            p
            for p in env["PYTHONPATH"].split(os.pathsep)
            if p and not any(os.path.realpath(p).startswith(os.path.realpath(d)) for d in kits)
        ]
        env["PYTHONPATH"] = os.pathsep.join(keep)
        if not env["PYTHONPATH"]:
            del env["PYTHONPATH"]
    return env, sorted(stripped), absent


def kernels_census(env: Dict[str, str]) -> dict:
    """Infer the upstream subprocess's TF32 settings from its environment."""
    present = {k: env.get(k) for k in TF32_ENV if k in env}
    tf32 = any(
        (present.get(k) or "").strip() not in ("", "0")
        for k in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    )
    return {
        "tf32_matmul": bool(tf32),
        "cudnn_tf32": "default",
        "float32_matmul_precision": "default",
        "torch": stack.dist_version("torch"),
        "overrides": present,
        "source": "environment",
    }


def stock_command(
    request_path: str, out_dir: str, root: str, python: Optional[str] = None, stock_words: Optional[List[str]] = None
) -> List[str]:
    """Build the command that runs upstream's `genie3 generate` via stock_cli."""
    se = stack.pins()["stock_environment"]
    kits = os.pathsep.join(stack.kit_dir(k) for k in KIT_DIRS)
    words = list(stock_words or [])
    cmd = [
        python or sys.executable, "-s", "-m", "genie3_opt.stock_cli", "--proof-json", os.path.join(out_dir, PROOF_NAME),
        "--env-absent", ",".join(se["must_be_absent_prefixes"]),
        "--allowed", ",".join(se.get("allowed_exceptions", [])), "--kit-dirs", kits, "--genie3-root", root,
        "--pins-check", os.path.join(out_dir, PINS_NAME),
    ]
    tail = [STOCK_VERB, "-c", request_path]
    if det.LOG_DIR_FLAG not in words:
        tail += [det.LOG_DIR_FLAG, os.path.join(out_dir, "logs")]
    return cmd + ["--"] + tail + words


def write_pins_check(rep: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, PINS_NAME)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(
            {"bad": rep.get("pins", {}).get("bad"), "detail": rep.get("pins", {}).get("detail")},
            fh,
            indent=1,
            default=str,
        )
    return p


def read_timings(path: str) -> dict:
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def numerics_live(T: dict) -> Optional[dict]:
    """Return the driver's recorded TF32 settings, or None if it recorded none."""
    rb = T.get("numerics_readback")
    if isinstance(rb, dict) and "matmul_tf32" in rb:
        return {
            "matmul_tf32": bool(rb.get("matmul_tf32")),
            "matmul": rb.get("matmul"),
            "cudnn_tf32": rb.get("cudnn_tf32"),
        }
    g = T.get("global_numerics_state")
    if isinstance(g, dict) and "cuda.matmul.allow_tf32" in g:
        return {
            "matmul_tf32": bool(g.get("cuda.matmul.allow_tf32")),
            "matmul": g.get("float32_matmul_precision"),
            "cudnn_tf32": g.get("cudnn.allow_tf32"),
        }
    return None


def numerics_verdict(T: dict, levers: List[str]) -> Tuple[str, Optional[str]]:
    """Check the driver's TF32 settings and return (expected precision, error or None)."""
    want = "L13" in levers
    word = "tf32" if want else "fp32"
    live = numerics_live(T)
    if live is None:
        return word, "the run did not record its TF32 setting"
    if live["matmul_tf32"] is not want or (live["matmul"] not in (None, "high" if want else "highest")):
        return (
            word,
            f"expected {word} precision, but PyTorch used matmul_tf32={live['matmul_tf32']} matmul={live['matmul']}",
        )
    return word, None


def _judge_hoist(T: dict) -> bool:
    L = T.get("lever") or {}
    handled = int(L.get("hoist_fills") or 0) + int(L.get("large_batches") or 0)  # Large batches don't use the cache.
    return bool(T.get("hoist")) and handled >= 1 and int(L.get("hoist_anomalies") or 0) == 0


def _judge_batches(T: dict) -> bool:
    L = T.get("lever") or {}
    return (
        bool(L.get("finished"))
        and L.get("batches") is not None
        and L.get("batches_done") == L.get("batches")
        and int(L.get("batches") or 0) >= 1
        and T.get("stock_batch") is not None
    )


def _judge_tf32(T: dict) -> bool:
    return numerics_verdict(T, ["L13"])[1] is None


JUDGES = {"hoist": _judge_hoist, "batches": _judge_batches, "tf32": _judge_tf32}


def _at(T: dict, path) -> object:
    for k in path:
        if not isinstance(T, dict):
            return None
        T = T.get(k)
    return T


def read_evidence(lines: List[str], timings_path: Optional[str], levers: List[str]) -> dict:
    """Classify optimizations as applied, missing or declined, and find forbidden log lines."""
    T = read_timings(timings_path) if timings_path else {}
    applied, missing, declined = [], [], {}
    for lid in levers:
        ev = LEVERS[lid].evidence
        if not ev:
            continue
        if lid in T.get("lost", ()):
            declined[lid] = "cannot_run"
            continue
        kind, arg = ev
        if kind == "log":
            ok = any(re.search(arg, ln) for ln in lines)
        elif kind == "timings":
            v = T.get(arg)
            ok = v is not None and v is not False and (bool(v) or (isinstance(v, (int, float)) and v == 0))
        elif kind == "judged":
            ok = bool(T) and JUDGES[arg](T)
        else:
            ok = False
        dc = LEVERS[lid].declined  # Count an optimization as declined if both the log and timings say it was skipped.
        if not ok and dc and dc[0] == "log+timings":
            why = _at(T, dc[2])
            if why and any(re.search(dc[1], ln) for ln in lines):
                declined[lid] = str(why)
                continue
        (applied if ok else missing).append(lid)
    forbidden = [ln for ln in lines if any(re.search(f, ln) for f in FORBIDDEN_LINES)]
    return {
        "applied": applied,
        "missing": missing,
        "declined": declined,
        "forbidden": forbidden[:20],
        "n_lines": len(lines),
        "timings_present": bool(T),
    }


def timings_figures(T: dict) -> dict:
    """Summarize the driver's timings record for the manifest."""
    out = {
        k: T.get(k)
        for k in (
            "argv", "gpu", "torch", "seed", "patches", "matmul_precision", "model_setup_s", "featurize_s", "n_designs",
            "shard", "sampling_loop_s", "s_per_design_sampling", "write_s", "total_s", "s_per_design_total_inprocess",
            "global_state_checks_passed", "sampler",
        )
        if k in T
    }
    if isinstance(T.get("graph_capture_s"), list):
        out["graph_capture_s"] = {
            "n": len(T["graph_capture_s"]),
            "sum": round(sum(T["graph_capture_s"]), 3),
            "first": T["graph_capture_s"][0] if T["graph_capture_s"] else None,
        }
    if isinstance(T.get("per_batch"), list):
        out["batches"] = {
            "n": len(T["per_batch"]),
            "sizes": [len(b.get("names") or []) for b in T["per_batch"]],
            "wall_s": [b.get("wall_s") for b in T["per_batch"]],
        }
    return out


def _run(
    cmd: List[str], env: Dict[str, str], cwd: str, log_path: str, on_line: Optional[Callable[[str], None]] = None
) -> Tuple[int, float, float]:
    """Run a command with output appended to log_path and return (rc, wall_s, t0)."""
    # Make PYTHONPATH entries absolute, since the child may run in another cwd.
    if env.get("PYTHONPATH"):
        env = dict(
            env, PYTHONPATH=os.pathsep.join(d and os.path.abspath(d) for d in env["PYTHONPATH"].split(os.pathsep))
        )
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0, prctl = time.time(), ctypes.CDLL(None).prctl
    with open(log_path, "ab", buffering=0) as log:
        log.write(("$ " + " ".join(cmd) + "\n").encode())
        with subprocess.Popen(
            cmd,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE if on_line else log,
            stderr=subprocess.STDOUT,
            preexec_fn=lambda: prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0),
        ) as p:
            try:
                for line in p.stdout or ():
                    log.write(line)
                    on_line(line.decode(errors="replace").rstrip())
                p.wait()
            finally:
                p.kill()
    return p.returncode, time.time() - t0, t0


def first_design(out_dir: str, problems: List[str], t0: float) -> Optional[Tuple[float, str]]:
    """Return (seconds from t0, relative path) of the first PDB written since t0, or None."""
    best = None
    dirs = [_outputs.pdb_dir(out_dir, p) for p in (problems or _outputs.problem_dirs(out_dir))]
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".pdb"):
                m = os.path.getmtime(os.path.join(d, f))
                if m + 1.0 < t0:
                    continue
                if best is None or m < best[0]:
                    best = (m, os.path.relpath(os.path.join(d, f), out_dir))
    if best is None:
        return None
    return max(0.0, best[0] - t0), best[1]


OFF_COMPILES = "off mode also applies generation.compile, which can take hours"
CRASHES = (signal.SIGABRT, signal.SIGSEGV)


def _out_of_memory(lines: List[str]) -> bool:
    from opt_core.oom import is_oom

    return any(is_oom(RuntimeError(line)) for line in lines)


def _early_failure(rc: int, lines: List[str], T: dict) -> List[str]:
    """Describe a failure of the optimized code before its first design, unless memory ran out."""
    started = any(line.startswith(f"{_report.PREFIX} BATCH ") for line in lines)
    if started or _out_of_memory(lines) or _at(T, ("lever", "capacity_refused")):
        return []
    # Loading the model and reading the first input use upstream's code, so they would fail in off mode too.
    is_ours = rc > 0 and "model_setup_s" in T and T.get("n_token") != []
    return ["an error before the first design (see design.log)"] * (is_ours or -rc in CRASHES)


def _kernel_failure(rc: int, lines: List[str], T: dict) -> Optional[str]:
    """Describe a crash or kernel error, unless memory ran out or every design was written."""
    if _out_of_memory(lines) or _at(T, ("lever", "finished")):
        return None
    if -rc in CRASHES:
        return "a crash (see design.log)"
    if rc > 0 and any(re.match(r'  File ".*/(triton/|_inductor/|_dynamo/|trimul\.py")', line) for line in lines):
        return "a kernel that couldn't be built or run (see design.log)"
    return None


def _change_mode(man: dict, res, reasons: List[str]) -> str:
    asked = man.setdefault("instead_of", {"mode": man["mode"], "why": []})
    asked["why"] += reasons
    stack.record_pass(read_evidence([], None, [lever for lever in man["levers_planned"] if lever not in res.levers]))
    man.update(
        mode=res.mode,
        tier=res.tier,
        attach=res.attach,
        line=res.line,
        levers_planned=list(res.levers),
        flags=list(res.flags),
        precision=precision_of(res),
        trimul=trimul_of(res),
    )
    return (
        f"{_report.PREFIX} WARNING: SPEED-UP OFF: This run uses {res.mode} mode, which is much slower than "
        f"{asked['mode']}, because of {'; '.join(asked['why'])}."
    )


def _fallback_environment(env: Dict[str, str]) -> Dict[str, str]:
    """Use a private compile cache unless one is set. Skip lightning_logs/, since the checkout may be read-only."""
    return {"TORCHINDUCTOR_CACHE_DIR": jitdirs.inductor_cache_dir(), "PL_TRAINER_LOGGER": "False", **env}


def _run_as_off(
    man: dict, reasons: List[str], python: Optional[str], request_path: str, env: Dict[str, str], cwd: str, on_line
) -> int:
    off, out = resolve("off"), man["out_dir"]
    logs, log_path = os.path.join(out, "logs"), os.path.join(out, STOCK_LOG)
    warning = _change_mode(man, off, reasons)
    cmd = [
        python or sys.executable, one_gpu.__file__, "generate", "-c", request_path, "--log-dir", logs,
        *man["stock_flags"], "--num-devices", "1",
    ]
    on_line(warning)
    rc, wall, t0 = _run(cmd, _fallback_environment(env), cwd, log_path, on_line)
    man["stock"] = dict(
        rc=rc,
        wall_s=round(wall, 2),
        cmd=cmd,
        cwd=cwd,
        log=log_path,
    )
    _report.emit(_report.failed_line(rc, log_path) if rc else warning)
    return rc


def _save_from_container(out: str, made: dict) -> None:
    """Copy designs from a container's own file system to the kit's out/ folder, if that is mounted."""
    if not any(map(os.path.exists, ("/kit/genie3", "/.dockerenv", "/run/.containerenv", "/.singularity.d"))):
        return  # This is neither the kit's image nor another container.
    mounted = os.path.join(stack.tree_root(), "out")
    if not made["n_pdb"] or not os.path.ismount(mounted) or os.stat(out).st_dev != os.stat(os.sep).st_dev:
        return
    try:
        saved = f"were copied to {_outputs.keep_copies(out, made['problems'], os.path.join(mounted, 'designs_'))}"
    except OSError as error:
        saved = f"couldn't be copied ({error})"
    _report.emit(f"{_report.PREFIX} WARNING: This container discards {out} on exit. The designs {saved}")


def _refuse(why, **more) -> Tuple[int, dict]:
    _report.emit(f"{_report.PREFIX} NOT ACTIVE: {why}")
    return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(why), **more}


def run(
    request_path: str,
    out_dir: Optional[str],
    mode: Optional[str],
    *,
    tag: str = "run",
    seed: Optional[int] = None,
    n_sample: Optional[int] = None,
    selections: Optional[str] = None,
    batch: Optional[int] = None,
    python: Optional[str] = None,
    det_level: int = det.DEFAULT_LEVEL,
    verbose: bool = False,
    log_dir: Optional[str] = None,
    num_devices: Optional[int] = None,
    shard_id: Optional[int] = None,
    num_shards: Optional[int] = None,
) -> Tuple[int, dict]:
    """Run one design pass and return (exit code, manifest)."""
    try:
        res0 = resolve(stack.mode_from_env(mode or stack.enabled_mode()))
    except ModeError as e:
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(e)}
    if batch is not None and int(batch) < 1:
        why = f"--batch_size must be at least 1. Got {batch}."
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {why}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": why}
    try:
        raw = load_request(request_path)
    except DesignError as e:
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(e)}
    root = work_dir(raw, stack.genie3_root() or stack.genie3_root_env())
    m = res0.mode
    if res0.attach == "driver":
        refusals = kit_refusals(raw, num_devices=num_devices)
        if refusals:
            why = (
                " ".join(f"{m} mode doesn't support {r}." for r in refusals)
                + " To keep these settings, use --mode off."
            )
            return _refuse(why, mode=m, refused_features=[r.split(":", 1)[0] for r in refusals])
    sharded = num_shards is not None and int(num_shards) > 1
    n_shards = 1 if num_shards is None else int(num_shards)
    if not 0 <= int(shard_id or 0) < n_shards:  # Shard range check as in upstream's cli.py _resolve_shard_args.
        why = (
            f"--shard-id {shard_id or 0} --num-shards {n_shards}: --shard-id must be at least 0 and less than "
            "--num-shards (default 1)"
        )
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {why}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": why}
    stock_words = stock_flag_words(verbose, log_dir, num_devices, shard_id, num_shards)
    b_pass = int(batch) if batch is not None else request_batch(raw)
    with stack.ACTIVATING:
        rep = dict(
            stack.activate(
                m,
                python=python,
                batch=b_pass if m != "off" else None,
                weights_paths=weights_paths(raw, root),
                weights_named=tuple(bool(_at(raw, ("generation", "base", key))) for key in ("checkpoint", "config")),
            )
        )
    if rep.get("reason") or rep.get("would_refuse") or not rep.get("active"):
        return EXIT_NOT_ACTIVE, {
            "status": "refused",
            "reason": rep.get("reason") or "; ".join(rep.get("would_refuse") or []),
            "activation": rep,
        }
    edited = _at(rep, ("pins", "detail", "checkout", "files_differ")) or ()
    if stack.loader_edited(rep):
        _report.emit(
            f"{_report.PREFIX} WARNING: Genie 3's config/loader.py was edited, and any defaults changed there may be "
            "ignored. Set the weights, batch size and output directory in your config file."
        )
    if m != "off" and any(file.startswith(("src/genie3/generation/", "src/genie3/cli.py")) for file in edited):
        _report.emit(
            f"{_report.PREFIX} WARNING: Genie 3's code was edited, and {m} mode may ignore some edits, such as one to "
            "the model that keeps state between steps. If in doubt, use --mode off."
        )
    if "genie3.generation" in sys.modules:
        _report.emit(
            _report.note_line("Generation runs in a new process, so changes made to Genie 3 in this one won't apply.")
        )
    weights = rep.get("weights")
    res = resolve(m) if m == "off" else effective(m, b_pass)
    try:
        req, composed = compose_request(
            raw, out_dir, weights, seed, n_sample, selections, det_level=det_level, batch=batch
        )
        problems = request_problems(req, root)
    except DesignError as e:
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(e), "activation": rep}
    out = stack.absolute(out_dir) if out_dir is not None else request_out_dir(req, root)
    if out is None:
        why = "Missing output directory. Pass --out_dir, or set paths.rootdir in the config."
        _report.emit(f"{_report.PREFIX} NOT ACTIVE: {why}")
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": why, "activation": rep}
    if out_dir is None and os.path.realpath(out) != os.path.realpath(request_out_dir(req, os.curdir)):
        _report.emit(
            f"{_report.PREFIX} WARNING: Designs will be written to {out}, because the config's output path is "
            "relative to the Genie 3 source directory. In a container, they are lost on exit unless that folder is "
            "mounted. To write elsewhere, use --out_dir or an absolute path in the config."
        )
    rec = request_record(
        req,
        composed,
        problems,
        request_path,
        shard_id=shard_id if sharded else None,
        num_shards=num_shards if sharded else None,
    )
    seed_for_record = req["experiment"].get("seed")
    man = _manifest.start(
        rep, res, rec, out, tag, seed=int(seed_for_record) if seed_for_record is not None else None, det_level=det_level
    )
    man["batch_size"] = batch_size(res) if res.attach == "driver" else rec.get("batch_size")
    man["precision"] = precision_of(res)
    man["trimul"] = trimul_of(res)
    man["stock_flags"] = stock_words
    man["shard"] = rec.get("shard")
    n_designs = rec["designs_expected"]
    share = (rec["design_indices"][1] - rec["design_indices"][0]) if rec.get("design_indices") else None
    t_pass = time.time()
    if sharded and share == 0:  # A shard with no designs skips sampling and writes its marker, as in workflow.py.
        _report.emit(
            _report.note_line(
                f"Shard {man['shard']} has no designs to generate (n_sample={rec['n_sample']} split into "
                f"{int(num_shards)} shards). Marking it complete."
            )
        )
        man["outputs"] = _outputs.list_outputs(out, problems, since=t_pass, names=rec.get("names_expected"))
        man["shard_markers"] = shard_marker(out, int(shard_id or 0), int(num_shards), problems)
        man["status"] = "ok"
        _manifest.finish(man, out)
        return EXIT_OK, man
    done = shard_done(out, int(shard_id or 0), int(num_shards), problems) if sharded else None
    if done:  # Skip a shard whose marker already exists, as in workflow.py is_generation_shard_done.
        _report.emit(
            _report.note_line(
                f"Skipping shard {man['shard']}, which is already complete. To rerun it, delete {done[0]}"
            )
        )
        man["outputs"] = _outputs.list_outputs(out, problems, names=rec.get("names_expected"))
        man["shard_markers"], man["skipped"] = done, "shard already complete (marker)"
        man["status"] = "skipped"
        _manifest.finish(man, out)
        return EXIT_OK, man
    if n_designs is None:
        why = (
            f"n_sample {rec['n_sample']!r} is not an integer"
            if share is None
            else f"the problems in paths.dataset={req['paths'].get('dataset')!r} couldn't be listed"
            if not problems
            else "min_length, max_length and length_step are not all set to integers"
        )
        man["designs_expected_unknown"] = why
        _report.emit(
            _report.note_line(
                f"The expected number of designs is unknown, because {why}. Missing designs won't be reported."
            )
        )
    falls_back = rec["source"] in ("target", "unconditional")  # These switch to off mode automatically.
    if m != "off" and (gpus := gpus_asked(raw, num_devices)) > 1:
        advice = "To avoid that, run one shard on each GPU, as the README describes."
        if not falls_back:
            return _refuse(f"This run needs off mode because of num-devices={gpus}. {advice}", activation=rep)
        res = resolve("off")
        warning = _change_mode(
            man, res, [f"num-devices={gpus}"] + [OFF_COMPILES] * bool(req["generation"].get("compile"))
        )
        _report.emit(f"{warning} {advice}")
    if seed_for_record is not None and res.mode == "off" and gpus_asked(raw, num_devices) != 1:
        _report.emit(
            f"{_report.PREFIX} WARNING: With a seed, Genie 3 can make the same designs on every GPU. Remove the "
            "seed to avoid duplicates."
        )
    # Don't write request.yaml over the input request file itself.
    if not (Path(out, REQUEST_NAME).exists() and Path(out, REQUEST_NAME).samefile(request_path)):
        write_request(req, out)
    # Copy the request for this run, since runs may share the output directory.
    own = tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix=".request_", suffix=".yaml", dir=out)
    yaml.safe_dump(req, own, sort_keys=False)
    own.flush()
    request_copy = own.name
    # Output mtimes may come from a lagging file-server clock.
    t_pass = min(t_pass, os.path.getmtime(request_copy))
    timings, own_timings = os.path.join(out, TIMINGS_NAME), own.name + ".timings"
    _report.emit(
        _report.run_line(
            res.mode,
            len(problems),
            n_designs if n_designs is not None else "unknown",
            seed_for_record if seed_for_record is not None else "unseeded",
            out,
            batch=man["batch_size"] if man["batch_size"] is not None else "request",
            precision=man["precision"],
            shard=man["shard"],
        )
    )
    rc_all, status = EXIT_OK, "ok"
    if res.attach == "stock-cli":
        env, stripped, absent = stock_environment()
        if m != "off":
            env = _fallback_environment(env)
            if env.get("SLURM_NTASKS") == "1":
                del env["SLURM_NTASKS"]  # Otherwise Lightning writes only one process's share of designs.
        write_pins_check(rep, out)
        cmd = stock_command(request_copy, out, root, python, stock_words)
        log_path = os.path.join(out, STOCK_LOG)
        census = kernels_census(env)
        _report.emit(_report.kernels_line(census))
        man["stock"] = {
            "env_stripped": stripped,
            "must_be_absent": absent,
            "kernels": census,
            "cwd": root,
            "log": log_path,
            "flags": stock_words,
        }
        # Start beside this package, so that `python -m` finds it and can't import from the caller's directory.
        rc, wall, t0 = _run(cmd, env, str(Path(__file__).parents[1]), log_path)
        proof_p = os.path.join(out, PROOF_NAME)
        proof = (
            json.load(open(proof_p))
            if os.path.isfile(proof_p)
            else {"ok": False, "error": "The environment check did not finish. See stock.log."}
        )
        _report.emit(_report.stock_line(proof))
        ready = first_design(out, problems, t0)
        if ready is not None:
            _report.emit(_report.ready_line(res.mode, ready[0], tag, ready[1]))
        man["stock"].update(
            {
                "rc": rc,
                "wall_s": round(wall, 2),
                "cmd": cmd,
                "proof": proof,
                "ready_s": round(ready[0], 2) if ready else None,
                "first_design": ready[1] if ready else None,
            }
        )
        if not proof.get("ok"):
            status, rc_all = "failed", EXIT_NOT_ACTIVE
        elif rc != 0:
            status, rc_all = "failed", EXIT_FAIL
            _report.emit(_report.failed_line(rc, log_path))
        elif m != "off" and "beam search" in stock_only(raw):
            # Rewrite upstream's rewards.csv to add rows from GPUs that finished after upstream wrote it.
            _outputs.write_rewards(out, problems)
    else:
        unserved = stock_only(raw)
        if log_dir is not None and not unserved:
            _report.emit(
                _report.note_line(
                    f"--log-dir is ignored in {m} mode. See {DRIVER_LOG}, {_manifest.NAME} and {TIMINGS_NAME} in {out}"
                )
            )
        if m == "exact" and req["generation"].get("compile") and not unserved:
            _report.emit(
                _report.note_line(
                    "generation.compile is ignored in exact mode. The designs will match the original Genie 3 "
                    "with compilation turned off."
                )
            )
        if m == "fast" and not man["weights"]["pinned"] and not unserved:
            _report.emit(
                _report.note_line(
                    "fast mode's accuracy with these weights is not checked. Compare design quality with --mode exact."
                )
            )
        from opt_core.mem.torch_alloc import keep_native

        env, _ = stack.driver_environment()
        keep_native(_report.TAG, env)
        man["env_dropped"] = sorted(os.environ.keys() - env.keys())

        def command(res) -> List[str]:
            return stack.driver_command(
                res,
                request_copy,
                out,
                own_timings,
                python,
                verbose=verbose,
                shard=(int(shard_id or 0), int(num_shards)) if sharded else None,
            )

        cmd = command(res)
        log_path = os.path.join(out, DRIVER_LOG)
        Path(timings).unlink(missing_ok=True)  # Remove timings left by an earlier pass in a reused directory.
        lines: List[str] = []  # Collect this run's lines here, since the log file also holds other runs' output.

        def on_line(line: str) -> None:
            lines.append(line)
            # Fallback message logged by opt_core.
            if failed := re.search(r"falling back to safe settings \(build_failed:(\w+)", line):
                line = (
                    f"{_report.PREFIX} WARNING: A kernel couldn't be built with its usual settings ({failed[1]}), so "
                    "it uses simpler ones, which may be slower."
                )
            if verbose or line.startswith(f"{_report.PREFIX} WARNING: "):
                with contextlib.suppress(OSError):  # A closed console must not end the run.
                    _report.emit(line)

        rc, wall, t0 = (0, 0, 0) if unserved else _run(cmd, env, root, log_path, on_line)
        T = read_timings(own_timings) if rc else {}
        if inaccurate := T.get("inaccurate") or m == "fast" and rc and _kernel_failure(rc, lines, T):
            res = effective("exact", b_pass)
            warning = _change_mode(man, res, [inaccurate])
            made = _outputs.list_outputs(out, problems, since=t_pass, names=rec.get("names_expected"))
            if made["n_pdb"]:
                warning += (
                    " It starts again. The designs made so far are kept in "
                    f"{_outputs.keep_copies(out, made['problems'])}"
                )
            _report.emit(warning)
            Path(own_timings).unlink(missing_ok=True)
            lines.clear()
            cmd = command(res)
            rc, wall, t0 = _run(cmd, env, root, log_path, on_line)
        if rc:
            T = read_timings(own_timings)
            unserved = T.get("refused") or _early_failure(rc, lines, T)
        if unserved:
            Path(own_timings).unlink(missing_ok=True)
            if not falls_back:
                own.close()
                _manifest.finish(dict(man, status="refused"), out)
                return _refuse(f"This run needs off mode because of {'; '.join(unserved)}.", activation=rep)
            res = resolve("off")
            if req["generation"].get("compile"):
                unserved.append(OFF_COMPILES)
            if _run_as_off(man, unserved, python, request_copy, env, root, on_line):
                status, rc_all = "failed", EXIT_FAIL
    if res.attach == "driver":
        ev = read_evidence(lines, own_timings, list(res.levers))
        _report.emit(_report.evidence_line(ev["applied"], ev["missing"], ev["forbidden"]))
        T = read_timings(own_timings)
        if os.path.isfile(own_timings):
            _outputs.replace(own_timings, timings)
        for lid, why in ev["declined"].items():
            _report.emit(_report.lever_skipped_line(res.mode, lid, why))
        stack.record_pass(ev)
        word, why_num = numerics_verdict(T, list(res.levers)) if rc == 0 else (precision_of(res), None)
        if why_num or _report.verbose() or T.get("stock_batch") not in (None, man["batch_size"]):
            _report.emit(
                _report.numerics_line(
                    res.mode, word, numerics_live(T), why_num, batch=T.get("stock_batch"), planned=man["batch_size"]
                )
            )
        ready = first_design(out, problems, t0)
        if ready is not None:
            _report.emit(_report.ready_line(res.mode, ready[0], tag, ready[1]))
        _report.add_tally_source(tag, timings)
        man["driver_pass"] = {
            "tag": tag,
            "rc": rc,
            "wall_s": round(wall, 2),
            "cmd": cmd,
            "cwd": root,
            "log": log_path,
            "timings_json": timings if T else None,
            "timings": timings_figures(T),
            "evidence": ev,
            "ready_s": round(ready[0], 2) if ready else None,
            "first_design": ready[1] if ready else None,
        }
        man["levers_missing"] = sorted(ev["missing"])
        man["levers_broken"] = [lid for lid in ev["missing"] if (LEVERS[lid].evidence or ("",))[0] == "judged"]
        man["forbidden_lines"] = len(ev["forbidden"])
        man["levers_declined"] = list(ev["declined"])
        man["driver_pass"]["numerics"] = {
            "line": word,
            "live": numerics_live(T),
            "verdict": "ok" if why_num is None else why_num,
        }
        cap = (T.get("lever") or {}).get("capacity_refused")
        if not cap and (rc != 0 or not _at(T, ("lever", "finished"))):  # Upstream exits with 0 on some errors.
            _report.emit(_report.failed_line(rc, log_path, lines))
        if cap:  # The driver rejected this batch size as too large for GPU memory.
            advice = (
                (
                    f"Set --batch_size or generation.dataset.batch_size to {cap.get('suggest_batch')} or "
                    "less, or try --mode off."
                )
                if cap.get("suggest_batch")
                else "This input doesn't fit even at batch size 1. Try --mode off."
            )
            man["capacity_note"] = (
                f"Not enough GPU memory: batch size {cap.get('batch')} with {cap.get('n_token')} tokens needs about "
                f"{cap.get('need_gb')} GB. {advice}"
            )
            _report.emit(
                f"{_report.PREFIX} CAPACITY mode={res.mode} batch={cap.get('batch')} n_token={cap.get('n_token')} "
                f"need_gb={cap.get('need_gb')} verdict=refused suggest_batch={cap.get('suggest_batch')}"
            )
            _report.emit(f"{_report.PREFIX} NOT ACTIVE: {man['capacity_note']}")
        if cap:
            status, rc_all = "refused", EXIT_NOT_ACTIVE
        elif rc != 0 or not _at(T, ("lever", "finished")):
            status, rc_all = "failed", EXIT_FAIL
        elif why_num is not None:  # The recorded TF32 settings are missing or don't match the mode.
            status, rc_all = "failed", EXIT_FAIL
            man["numerics_note"] = why_num
        elif (
            T.get("stock_batch") is not None
            and man["batch_size"] is not None
            and int(T["stock_batch"]) != int(man["batch_size"])
        ):
            status, rc_all = "failed", EXIT_FAIL
            man["numerics_note"] = f"ran with batch size {T['stock_batch']} instead of {man['batch_size']}"
        elif man["forbidden_lines"]:
            status, rc_all = "failed", EXIT_FAIL
            _report.emit(_report.forbidden_line(len(ev["forbidden"])))
        elif man["levers_broken"]:
            status, rc_all = "failed", EXIT_FAIL
            _report.emit(_report.broken_line(",".join(man["levers_broken"])))
        elif man["levers_missing"]:
            cause = _at(T, ("trimul", "gate", "reason")) if "L7" in ev["missing"] else None
            _report.emit(_report.levers_lost_line(res.mode, ",".join(ev["missing"]), cause))
    if status == "ok" and "beam search" in stock_only(raw):
        rewards = _outputs.beam_rewards(out, problems, t_pass)
        if unscored := rewards.count("-inf"):  # Upstream only logs a failure to score a candidate.
            if unscored == len(rewards) and m != "off":
                status, rc_all = "failed", EXIT_FAIL
                if sharded:  # Upstream has marked the shard as done, so a retry would skip it.
                    for marker in shard_done(out, int(shard_id or 0), int(num_shards), problems) or ():
                        os.remove(marker)
            _report.emit(
                f"{_report.PREFIX} {'FAILED' if rc_all else 'WARNING'}: Beam search couldn't score {unscored} of its "
                f"{len(rewards)} candidates, so it may not have kept the best designs. Genie 3's log in "
                f"{log_dir or os.path.join(out, 'logs')} has the cause."
            )
    man["outputs"] = _outputs.list_outputs(out, problems, since=t_pass, names=rec.get("names_expected"))
    if n_designs is None:
        _report.emit(
            _report.note_line(
                f"Wrote {man['outputs']['n_pdb']} design(s). The expected number is unknown, because "
                f"{man['designs_expected_unknown']}."
            )
        )
    if n_designs is not None and man["outputs"]["n_pdb"] != n_designs:
        share = (
            f"n_sample {rec['n_sample']}"
            if not sharded
            else (
                f"designs {rec['design_indices'][0]}..{rec['design_indices'][1] - 1} of n_sample "
                f"{rec['n_sample']}, shard {man['shard']}"
            )
        )
        man["incomplete"] = f"{man['outputs']['n_pdb']}/{n_designs}"
        man["outputs_note"] = (
            f"expected {n_designs} PDB files ({len(problems)} problems x {share}) from this run, found "
            f"{man['outputs']['n_pdb']}"
        )
        if status == "ok":
            status, rc_all = "incomplete", EXIT_FAIL
            _report.emit(
                f"{_report.PREFIX} incomplete: {man['incomplete']} expected PDB files were "
                f"written. Check the log in {out}"
            )
    if sharded and status == "ok" and res.attach == "driver":
        man["shard_markers"] = shard_marker(out, int(shard_id or 0), int(num_shards), problems)
    man["status"] = status
    _manifest.finish(man, out)
    if out_dir is None:
        _save_from_container(out, man["outputs"])
    own.close()
    return rc_all, man
