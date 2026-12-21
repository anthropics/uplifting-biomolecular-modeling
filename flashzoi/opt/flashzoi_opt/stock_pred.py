#!/usr/bin/env python3
"""Run upstream borzoi-pytorch predictions for mode `off` without importing kit code.

    python flashzoi/opt/flashzoi_opt/stock_pred.py --input <dir of <item>.npy> --out <dir> [--det] [--items a,b] [--tracks SPEC]

Each input is a [4, 524288] one-hot array with rows A, C, G, T. Weights load from the Hugging Face
cache and are checked against the hashes in `stock/PINS.json`.

Runs upstream's call verbatim, following its README:

    from borzoi_pytorch import Borzoi
    from borzoi_pytorch.pytorch_borzoi_helpers import predict_tracks
    models = [Borzoi.from_pretrained(f"johahi/flashzoi-replicate-{k}", revision=<pin>).to("cuda").eval() for k in range(4)]
    with torch.autocast("cuda"):
        y = predict_tracks(models, sequence_one_hot, slices)
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time

PREFIX = "[flashzoi original]"
PRED_FMT = "{prefix} predicted {item} in {wall:.3f}s"
EXIT_FMT = "{prefix} done: {ok} of {items} sequences predicted in {wall:.1f}s, {failed} failed"
READY_FMT = "{prefix} loaded {n} replicates in {t:.2f}s"
PROOF_FMT = "{prefix} mode=off, checking that no optimizations are loaded: {status}"
MANIFEST = "opt_manifest.json"
REFUSED_FMT = "{prefix} ERROR: {reason}"

# Package directory, removed from sys.path so its files can't be imported as top-level modules.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]
TREE = os.path.dirname(os.path.dirname(HERE))
PINS_PATH = os.path.join(TREE, "stock", "PINS.json")
FORBIDDEN_ENV = ("FLASHZOI_OPT",)  # Environment variable that selects the kit's mode.
DET_ENV, DET_VALUE, DET_ACCEPTED = "CUBLAS_WORKSPACE_CONFIG", ":4096:8", (":4096:8", ":16:8")
KIT_MODULE_ROOTS = ("flashzoi_engines",)
PACKAGE_ROOT = "flashzoi_opt"
# Modules the installed .pth file imports at interpreter startup.
PTH_SHIM_MODULES = ("flashzoi_opt", "flashzoi_opt._autoload")
KIT_PATH_MARKER = os.path.join("flashzoi_engines", "flashzoi", "kits")
PINNED_DISTS = ("borzoi-pytorch", "torch", "triton", "flash-attn", "transformers", "numpy")
HF_REPO_FMT = "johahi/flashzoi-replicate-{k}"
N_REPLICATES, SEQ_LEN, N_BINS, N_TRACKS = 4, 524288, 6144, 7611
OUTPUT_SHAPE, OUTPUT_DTYPE = (1, N_REPLICATES, N_BINS, N_TRACKS), "float32"
WEIGHTS_FILE, CONFIG_FILE = "model.safetensors", "config.json"
T0 = time.perf_counter()
ITEMS = {"items": 0, "ok": 0, "failed": 0}


def say(line):
    print(line, file=sys.stderr, flush=True)


def _forbidden(environ, spec):
    hits = set()
    for s in spec:
        for k in environ:
            if k.startswith(s) if s.endswith("_") else k == s:
                hits.add(k)
    return sorted(hits)


def env_proof(det):
    """Check for active kit modules, paths and environment variables."""
    env_hits = _forbidden(os.environ, FORBIDDEN_ENV)
    det_env = os.environ.get(DET_ENV)
    kit_mods = sorted(m for m in sys.modules if m.split(".")[0] in KIT_MODULE_ROOTS)
    pkg_mods = sorted(m for m in sys.modules if m == PACKAGE_ROOT or m.startswith(PACKAGE_ROOT + "."))
    pkg_beyond_shim = [m for m in pkg_mods if m not in PTH_SHIM_MODULES]
    finder = [type(f).__name__ for f in sys.meta_path if type(f).__module__.startswith(PACKAGE_ROOT)]
    kit_paths = sorted(p for p in sys.path if os.path.isdir(os.path.join(p or ".", KIT_PATH_MARKER)))
    versions = {}
    for d in PINNED_DISTS:
        try:
            versions[d] = importlib.metadata.version(d)
        except importlib.metadata.PackageNotFoundError:
            versions[d] = None
    reasons = []
    if env_hits:
        reasons.append(f"unset these environment variables to run the original code: {env_hits}")
    if det_env is not None and not det:
        reasons.append(f"{DET_ENV}={det_env!r} is set without --det. Unset it or pass --det")
    if kit_mods:
        reasons.append(f"optimized modules are already imported: {kit_mods[:5]}")
    if pkg_beyond_shim:
        reasons.append(f"flashzoi_opt modules are already imported: {pkg_beyond_shim}")
    if finder:
        reasons.append(f"flashzoi_opt's import hook is installed: {finder}")
    if kit_paths:
        reasons.append(f"remove the optimized code from the Python path: {kit_paths}")
    return {
        "pass": not reasons,
        "reasons": reasons,
        "env_checked": list(FORBIDDEN_ENV),
        "env_hits": env_hits,
        "det": det,
        DET_ENV: det_env,
        "kit_modules_loaded": kit_mods,
        "flashzoi_opt_modules_loaded": pkg_mods,
        "pth_shim_modules": list(PTH_SHIM_MODULES),
        "finder_installed": finder,
        "kit_roots_on_sys_path": kit_paths,
        "sys_path": list(sys.path),
        "versions": versions,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "argv": list(sys.argv),
        "pid": os.getpid(),
        "script": os.path.abspath(__file__),
        "pins_path": PINS_PATH,
    }


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def list_items(input_dir, only=None):
    if not os.path.isdir(input_dir):
        raise ValueError(f"--input {input_dir} is not a directory of .npy files")
    files = set(os.listdir(input_dir))
    # Skip macOS metadata files.
    files -= {
        f for f in files & {"._" + name for name in files} if os.path.getsize(os.path.join(input_dir, f)) < 4 * SEQ_LEN
    }
    names = sorted(f[:-4] for f in files if f.endswith(".npy"))
    if only:
        want = [s.strip() for s in only.split(",") if s.strip()]
        missing = [w for w in want if w not in names]
        if missing:
            raise ValueError(f"--items: not found in the input directory: {missing}")
        names = [n for n in names if n in want]
    if not names:
        raise ValueError(f"--input {input_dir} has no .npy files to predict")
    return [(n, os.path.join(input_dir, n + ".npy")) for n in names]


def load_onehot(path, np):
    x = np.load(path, allow_pickle=False)
    if x.shape != (4, SEQ_LEN):
        raise ValueError(f"{path}: shape is {x.shape}, expected (4, {SEQ_LEN})")
    if x.dtype == np.bool_:
        x = x.astype(np.uint8)
    if not np.isin(x, (0, 1)).all():
        raise ValueError(f"{path}: not one-hot encoded (it has values other than 0 and 1)")
    u = np.ascontiguousarray(x.astype(np.uint8))
    if (u.sum(axis=0) > 1).any():
        raise ValueError(f"{path}: not one-hot encoded (a position has more than one 1)")
    return u


def write_row(out_dir, row):
    with open(os.path.join(out_dir, "rows.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def keep_manifest(out_dir):
    """Rename an earlier run's manifest so it can't be taken for this run's."""
    path = os.path.join(out_dir, MANIFEST)
    try:
        os.rename(path, f"{path}.{os.urandom(4).hex()}.old")
    except OSError:
        pass


# Row logged before a result is replaced, so an interrupted run can't leave the result mislabeled.
REPLACING = {"ok": False, "error": "being replaced by a result with other tracks"}


def note_earlier_results(out_dir, items, tracks, prefix=PREFIX):
    """Warn about earlier results in `out_dir`."""
    tracks, differs, path = "all" if isinstance(tracks, slice) else tracks, {}, os.path.join(out_dir, "rows.jsonl")
    with open(path if os.path.isfile(path) else os.devnull, "rb") as rows:
        for line in rows:
            try:
                if (row := json.loads(line))["ok"]:
                    differs[row["item"]] = row.get("tracks") != tracks
            except (ValueError, KeyError, TypeError):
                pass
    others, replaced = (
        sum(os.path.exists(os.path.join(out_dir, f"{item}.npy")) for item in some)
        for some in (filter(differs.get, differs), dict(items))
    )
    if others:
        say(
            f"{prefix} WARNING: {out_dir} already holds {others} result(s) for other or unrecorded tracks, which "
            "could be mistaken for this run's. Use another folder to keep them apart."
        )
    if replaced:
        say(
            f"{prefix} NOTE: {out_dir} already has results for {replaced} of these sequences. Each is replaced in "
            "turn, so one that fails or isn't reached keeps its old file."
        )
    return tracks, set(filter(differs.get, differs))


def write_json(path, obj):
    tmp = f"{path}.{os.urandom(4).hex()}.tmp"  # Unique temp name, since several runs may share the directory.
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)


def resolve_cached(repo, filename, revision):
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"{repo}@{revision[:12]} {filename} was not found in the Hugging Face cache. Download it with 'run.sh "
            f"install --weights DIR' and set FLASHZOI_WEIGHTS=DIR (HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')!r}, "
            f"HF_HOME={os.environ.get('HF_HOME')!r}): {type(e).__name__}: {str(e)[:200]}"
        ) from e


WEIGHTS_WORDS = ("pinned", "not pinned")
WEIGHTS_NOTICE = "differs from the original weights, which are the ones that were tested"


def assert_pins(pins, repo):
    """Hash a replicate's cached files and warn if they differ from its pin.

    Raise RuntimeError if the pin is incomplete or a file is unavailable.
    """
    w = (pins.get("weights") or {}).get(repo) or {}
    if not w.get("revision") or not w.get("model.safetensors_sha256"):
        raise RuntimeError(f"{PINS_PATH} is missing the revision or checksum for {repo}")
    rev = w["revision"]
    p = resolve_cached(repo, WEIGHTS_FILE, rev)
    n = os.path.getsize(p)
    sha = sha256_file(p)
    rec = {
        "repo": repo,
        "revision": rev,
        "model.safetensors": os.path.realpath(p),
        "model.safetensors_sha256": sha,
        "pinned_sha256": w["model.safetensors_sha256"],
        "snapshot": os.path.dirname(p),
        "bytes": n,
    }
    # Skip macOS metadata files named ._NAME.
    differs = [
        f"{name}: unexpected file"
        for name in sorted(os.listdir(rec["snapshot"]))
        if name.endswith(".json") and name != CONFIG_FILE and not name.startswith("._")
    ]
    if w.get("bytes") is not None and int(w["bytes"]) != n:
        differs.append(f"{WEIGHTS_FILE}: {n} bytes, expected {w['bytes']}")
    if sha != w["model.safetensors_sha256"]:
        differs.append(f"{WEIGHTS_FILE}: sha256 {sha[:16]}, expected {w['model.safetensors_sha256'][:16]}")
    if pins.get("config_json_sha256"):
        c = resolve_cached(repo, CONFIG_FILE, rev)
        csha = sha256_file(c)
        rec["config.json_sha256"] = csha
        if csha != pins["config_json_sha256"]:
            differs.append(f"{CONFIG_FILE}: sha256 {csha[:16]}, expected {pins['config_json_sha256'][:16]}")
    rec["differs"] = differs
    rec["word"] = WEIGHTS_WORDS[1] if differs else WEIGHTS_WORDS[0]
    if differs:
        say(f"{PREFIX} WARNING: checkpoint {sha[:12]} {WEIGHTS_NOTICE} ({repo}@{rev[:12]}: " + "; ".join(differs) + ")")
    else:
        say(f"{PREFIX} loading {repo}@{rev[:12]} (checksum {sha[:12]} OK)")
    return rec


def load_models(pins, device, torch, Borzoi):
    """Load the four replicates at their pinned revisions."""
    from huggingface_hub.constants import HF_HUB_CACHE

    models, recs = [], []
    for k in range(N_REPLICATES):
        repo = HF_REPO_FMT.format(k=k)
        rec = assert_pins(pins, repo)
        t0 = time.perf_counter()
        # Without cache_dir, TRANSFORMERS_CACHE would take priority.
        m = Borzoi.from_pretrained(repo, revision=rec["revision"], cache_dir=HF_HUB_CACHE).to(device).eval()
        rec.update(replicate=k, load_s=round(time.perf_counter() - t0, 3))
        models.append(m)
        recs.append(rec)
    return models, recs


def numerics_default(torch):
    """Reset cuDNN and determinism flags to torch's defaults, leaving TF32 untouched."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)


def numerics_det(torch):
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_back(torch):
    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "autocast_gpu_dtype": str(torch.get_autocast_dtype("cuda")) if hasattr(torch, "get_autocast_dtype") else None,
        DET_ENV: os.environ.get(DET_ENV),
    }


def parse_tracks(spec):
    """Parse --tracks into a slice or a list of track indices."""
    spec = (spec or "all").strip()
    if spec == "all":
        return slice(None)
    if spec.startswith("@"):
        with open(spec[1:], encoding="utf-8") as fh:
            entries = [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]
    else:
        entries = [e.strip() for e in spec.split(",") if e.strip()]
    idx = []
    for e in entries:
        lo, sep, hi = e.partition("-")
        try:
            a, b = (int(lo), int(hi)) if sep else (int(e), int(e))
        except ValueError:
            raise ValueError(f"--tracks: {e!r} is not a track index or a range such as 10-20") from None
        if a > b or a < 0 or b >= N_TRACKS:
            raise ValueError(f"--tracks: {e!r} must be within 0-{N_TRACKS - 1}, with the lower index first")
        idx += range(a, b + 1)
    if not idx:
        raise ValueError("--tracks: no tracks were given")
    if idx != sorted(set(idx)):
        say(
            f"{PREFIX} NOTE: tracks are returned in the order given in --tracks, including repeats. Earlier versions "
            "sorted them and dropped repeats."
        )
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python flashzoi/opt/flashzoi_opt/stock_pred.py",
        description="Predict tracks with the original borzoi-pytorch code.",
    )
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--det", action="store_true")
    ap.add_argument("--items", default=None)
    ap.add_argument(
        "--tracks",
        default="all",
        help="tracks to return: all (default), indices and ranges such as 5,10-20, or @file with one entry per line",
    )
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    if os.path.realpath(a.input) == os.path.realpath(a.out):
        say(
            f"{PREFIX} ERROR: {a.out} is both the input and the output directory, so the results "
            "would overwrite the inputs."
        )
        return 2
    os.makedirs(a.out, exist_ok=True)
    if a.det and os.environ.get(DET_ENV) not in DET_ACCEPTED:
        os.environ[DET_ENV] = DET_VALUE  # Must be set before CUDA initializes.
    proof = env_proof(a.det)
    try:
        tracks = parse_tracks(a.tracks)
    except (ValueError, OSError) as e:
        say(f"{PREFIX} ERROR: {e}")
        return 2
    n_tracks = N_TRACKS if isinstance(tracks, slice) else len(tracks)
    ppath = os.path.join(a.out, MANIFEST)
    record = {
        "mode": "off",
        "route": "opt/flashzoi_opt/stock_pred.py",
        "script": os.path.abspath(__file__),
        "argv": list(sys.argv),
        "det": a.det,
        "tracks": {"spec": a.tracks, "n": n_tracks},
        "stock_env_proof": proof,
    }
    keep_manifest(a.out)
    write_json(ppath, record)
    say(PROOF_FMT.format(prefix=PREFIX, status="PASS" if proof["pass"] else "FAIL", path=ppath))
    if not proof["pass"]:
        say(REFUSED_FMT.format(prefix=PREFIX, reason="; ".join(proof["reasons"])))
        say(EXIT_FMT.format(prefix=PREFIX, wall=time.perf_counter() - T0, **ITEMS))
        return 3
    try:
        items = list_items(a.input, a.items)
    except ValueError as e:
        say(f"{PREFIX} ERROR: {e}")
        return 2
    columns, stale = note_earlier_results(a.out, items, tracks)
    import numpy as np
    import torch
    from borzoi_pytorch import Borzoi
    from borzoi_pytorch.pytorch_borzoi_helpers import predict_tracks

    numerics_default(torch)
    if a.det:
        numerics_det(torch)
    pins = json.load(open(PINS_PATH, encoding="utf-8"))
    t0 = time.perf_counter()
    try:
        models, wrecs = load_models(pins, "cuda", torch, Borzoi)
    except Exception as e:  # noqa: BLE001
        say(REFUSED_FMT.format(prefix=PREFIX, reason=f"could not load the models: {type(e).__name__}: {str(e)[:300]}"))
        say(EXIT_FMT.format(prefix=PREFIX, wall=time.perf_counter() - T0, **ITEMS))
        return 3
    torch.cuda.synchronize()
    say(READY_FMT.format(prefix=PREFIX, n=len(models), t=time.perf_counter() - t0))
    write_json(
        ppath,
        {
            **record,
            "device": "cuda",
            "numerics_read_back": read_back(torch),
            "weights": wrecs,
            "versions": proof["versions"],
            "python": proof["python"],
            "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
            "pins_path": PINS_PATH,
        },
    )
    slices = tracks if isinstance(tracks, slice) else np.asarray(tracks, dtype=np.int64)
    expected = OUTPUT_SHAPE[:3] + (n_tracks,)
    rc = 0
    for item, path in items:
        ITEMS["items"] += 1
        try:
            x = torch.from_numpy(load_onehot(path, np)).to("cuda").float()  # [4, 524288] one-hot, float32 on the GPU.
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.autocast("cuda"):  # Upstream's documented call.
                y = predict_tracks(models, x, slices)
            wall = time.perf_counter() - t1  # Includes the transfer of the result to host.
            y = np.ascontiguousarray(y)
            if tuple(y.shape) != expected or str(y.dtype) != OUTPUT_DTYPE:
                raise RuntimeError(f"predict_tracks returned {y.shape} {y.dtype}, expected {expected} {OUTPUT_DTYPE}")
            p = os.path.join(a.out, item + ".npy")
            if item in stale:
                write_row(a.out, {"item": item, **REPLACING})
            with open(p + ".tmp", "wb") as fh:
                np.save(fh, y)
            os.replace(p + ".tmp", p)
            row = {
                "item": item,
                "shape": list(y.shape),
                "dtype": str(y.dtype),
                "tracks": columns,
                "wall_s": round(wall, 4),
                "ok": True,
            }
            write_row(a.out, row)
            say(PRED_FMT.format(prefix=PREFIX, item=item, wall=wall))
            ITEMS["ok"] += 1
            del y
        except Exception as e:  # noqa: BLE001
            write_row(a.out, {"item": item, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            say(f"{PREFIX} FAILED {item}: {type(e).__name__}: {str(e)[:300]}")
            ITEMS["failed"] += 1
            rc = 1
    say(EXIT_FMT.format(prefix=PREFIX, wall=time.perf_counter() - T0, **ITEMS))
    return rc


if __name__ == "__main__":
    sys.exit(main())
