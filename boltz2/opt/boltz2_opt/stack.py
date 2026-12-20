"""Locate kit files, check whether this machine can run a mode, and prepare its worker.

Also check the worker's log to confirm that the mode's optimizations ran.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

from opt_core import gates as core_gates, home as core_home, instances as core_instances

from . import digest_memo, modes, registry, report as rep, tp

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
PYPROJECT = os.path.join(os.path.dirname(PKG_DIR), "pyproject.toml")


def opt_dir() -> str:
    """Return $MODEL_OPT/opt, or boltz2/opt if MODEL_OPT is unset or points to another kit."""
    return core_home.opt_home(__file__)


def tree_dir() -> str:
    return core_home.tree_home(__file__)


def kit_path(rel: str) -> str:
    return core_home.kit_path(opt_dir(), rel)


def pins_path() -> str:
    return os.path.join(tree_dir(), "stock", "PINS.json")


def load_pins() -> dict:
    return json.load(open(pins_path()))


sha256_file = core_gates.sha256_file

# Glob patterns skipped when listing kit files.
_IGNORED_DIRS = (
    "__pycache__", "*.egg-info", ".venv", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".ipynb_checkpoints",
    ".idea", ".vscode", ".git",
)
_IGNORED_FILES = ("*.py[cod]", ".python-version", ".env", ".env.*", "*.pem", "*.key", ".DS_Store")


def _tree_files(root: str) -> List[str]:
    import fnmatch

    out = []
    for d, dns, fns in os.walk(root):
        dns[:] = sorted(x for x in dns if not any(fnmatch.fnmatchcase(x, p) for p in _IGNORED_DIRS + _IGNORED_FILES))
        out += [
            os.path.relpath(os.path.join(d, f), root)
            for f in fns
            if not any(fnmatch.fnmatchcase(f, p) for p in _IGNORED_FILES)
        ]
    return sorted(out)


def read_sums() -> Dict[str, str]:
    """Return {path relative to opt/: sha256} for files under opt/forward/."""
    root = os.path.join(opt_dir(), "forward")
    return {f"forward/{rel}": sha256_file(os.path.join(root, rel)) for rel in _tree_files(root)}


def check_kit_files(rels: Optional[List[str]] = None) -> Tuple[List[str], Dict[str, str]]:
    """Check that the kit files exist and return (problems, {path: sha256})."""
    rels = list(rels) if rels is not None else sorted(read_sums())
    problems, got = [], {}
    for rel in rels:
        p = os.path.join(opt_dir(), rel)
        if os.path.isfile(p):
            got[rel] = sha256_file(p)
        else:
            problems.append(f"{rel}: missing")
    return problems, got


def gpu_probe() -> Optional[dict]:
    """Return the first GPU's name, memory, driver and compute capability, or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if out.returncode != 0:  # Older drivers lack the compute_cap field.
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=120,
            )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # If nvidia-smi reports an NVML error, query the GPU through CUDA instead.
    if "NVML" in out.stdout and (gpu := core_gates.nvidia_smi_probe())["name"]:
        return {"name": gpu["name"], "memory_mib": gpu["memory_mib"], "driver": None, "compute_capability": gpu["cc"]}
    if out.returncode != 0 or not out.stdout.strip():
        return None
    parts = [x.strip() for x in core_gates.row_of_cuda_0(out.stdout.strip().splitlines()).split(",")]
    d = {"name": parts[0]}
    try:
        d["memory_mib"] = int(float(parts[1]))
    except (IndexError, ValueError):
        d["memory_mib"] = None
    d["driver"] = parts[2] if len(parts) > 2 else None
    d["compute_capability"] = parts[3] if len(parts) > 3 and re.fullmatch(r"\d+\.\d+", parts[3] or "") else None
    return d


def visible_gpus() -> Optional[int]:
    """Count GPUs visible to this process, honoring CUDA_VISIBLE_DEVICES.

    Returns None if nvidia-smi is missing or fails.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    devs = [l for l in out.stdout.splitlines() if l.strip()]
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return len(devs)
    want = [x.strip() for x in cvd.split(",") if x.strip()]
    return min(len(want), len(devs))


# Target GPU classes, with nvidia-smi memory totals in MiB.
GPU_CLASSES = {
    "H100": {"compute_capability": "9.0", "memory_mib": 81559, "memory_mib_members": (81559,)},
    "A100": {"compute_capability": "8.0", "memory_mib": 81920, "memory_mib_members": (81920, 40960)},
}
GPU_MEMORY_TOLERANCE_MIB = 1024
# Needed by the kit's Triton kernels and upstream's kernel path (boltz2.py: use_kernels).
MIN_COMPUTE_CAPABILITY = (8, 0)


def parse_cc(text) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(text or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def card_class_of(gpu: Optional[dict]) -> Optional[str]:
    cc = (gpu or {}).get("compute_capability")
    for name, cls in GPU_CLASSES.items():
        if cc and cls["compute_capability"] == cc and name.lower() in ((gpu or {}).get("name") or "").lower():
            return name
    for name, cls in GPU_CLASSES.items():
        if cc and cls["compute_capability"] == cc:
            return name
    return None


def capability_reasons(gpu: Optional[dict]) -> List[str]:
    """Check that the GPU's compute capability is high enough for the kit."""
    cc = parse_cc((gpu or {}).get("compute_capability"))
    if cc is not None and cc < MIN_COMPUTE_CAPABILITY:
        return [
            f"GPU {gpu.get('name')} has compute capability {cc[0]}.{cc[1]}, but the kit requires "
            f"{MIN_COMPUTE_CAPABILITY[0]}.{MIN_COMPUTE_CAPABILITY[1]} or newer (Ampere or later)"
        ]
    return []


def gpu_class_check(gpu: Optional[dict], target: Optional[str]) -> dict:
    """Compare the probed GPU with the class named by MODEL_OPT_TARGET_GPU."""
    gpu = gpu or {}
    out = {
        "target": target or None,
        "class_memory_mib": None,
        "class_compute_capability": None,
        "name": gpu.get("name"),
        "memory_mib": gpu.get("memory_mib"),
        "compute_capability": gpu.get("compute_capability"),
        "card_class": card_class_of(gpu) if gpu else None,
        "name_match": None,
        "memory_match": None,
        "capability_match": None,
        "supported": None,
    }
    if not target or not gpu:
        return out
    cls = GPU_CLASSES.get(target.upper())
    out["name_match"] = target.lower() in (gpu.get("name") or "").lower()
    if cls is None:
        return out
    out["class_memory_mib"] = cls["memory_mib"]
    out["class_compute_capability"] = cls["compute_capability"]
    mem = gpu.get("memory_mib")
    out["memory_match"] = mem is not None and any(
        abs(int(mem) - m) <= GPU_MEMORY_TOLERANCE_MIB for m in cls["memory_mib_members"]
    )
    if gpu.get("compute_capability"):
        out["capability_match"] = gpu["compute_capability"] == cls["compute_capability"]
        out["supported"] = bool(out["capability_match"])
    else:
        out["supported"] = bool(out["name_match"] and out["memory_match"])
    return out


def gpu_class_note(chk: dict) -> Optional[str]:
    if not chk.get("target") or chk.get("name") is None:
        return None
    parts = []
    if chk.get("capability_match") is False:
        parts.append(
            f"the GPU {chk.get('name')} has compute capability {chk.get('compute_capability')} instead of "
            f"{chk.get('class_compute_capability')}"
        )
    elif not chk.get("name_match"):
        parts.append(f"the GPU is {chk.get('name')}")
    if chk.get("memory_match") is False:
        parts.append(f"the GPU memory is {chk.get('memory_mib')} MiB instead of {chk.get('class_memory_mib')} MiB")
    if not parts:
        return None
    return (
        f"MODEL_OPT_TARGET_GPU={chk.get('target')} but "
        + " and ".join(parts)
        + ": not the GPU this configuration targets"
    )


def pins_check(ckpt: bool = False) -> Tuple[List[str], dict]:
    p = os.path.join(tree_dir(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("boltz2_stock_check_pins", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check(mod.pins(), ckpt=ckpt)


def cache_dir() -> Optional[str]:
    c = os.environ.get("BOLTZ_CACHE")
    from opt_core.weights_folder import _absolute

    return _absolute(os.path.expanduser(c)) if c else None


# Files required in BOLTZ_CACHE, checked up front so upstream doesn't download them.
CACHE_FILES = ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "ccd.pkl", "mols", "mols.tar")


WEIGHTS_FILE = "boltz2_conf.ckpt"  # Structure prediction checkpoint.


WEIGHTS_DIGEST_DIR_ENV = "MODEL_OPT_WEIGHTS_DIGEST_DIR"


def weights_memo_dir() -> str:
    """Return the directory where checkpoint hashes are cached.

    BOLTZ_CACHE is not used, since it may hold hashes cached by another user.
    """
    o = os.environ.get(WEIGHTS_DIGEST_DIR_ENV) or os.environ.get("TRITON_CACHE_DIR")
    if o:
        return os.path.abspath(os.path.expanduser(o))
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "boltz2_opt")


def warn_of_failed_files() -> None:
    from opt_core import weights_folder
    from .report import PREFIX

    weights_folder.warn_of_failed(PREFIX, [f"{cache_dir()}/{name}" for name in CACHE_FILES])


def weights_status(
    cache: Optional[str] = None, pinned: Optional[str] = None, refresh: bool = False, memo_dir: Optional[str] = None
) -> dict:
    """Compare the checkpoint's sha256 with the pinned hash.

    `status` is pinned, unknown or absent. An unpinned checkpoint is reported, not rejected.
    """
    cache = cache if cache is not None else cache_dir()
    if pinned is None:
        pinned = ((load_pins().get("weights") or {}).get("files") or {}).get(WEIGHTS_FILE, {}).get("sha256")
    path = os.path.join(cache or "", WEIGHTS_FILE)
    if not cache or not os.path.isfile(path):
        return {
            "file": path,
            "status": "absent",
            "sha256": None,
            "pinned_sha256": pinned,
            "cached_utc": None,
            "memo": None,
        }
    md = memo_dir if memo_dir is not None else weights_memo_dir()
    computed = {}

    def _hasher(p):
        computed["sha256"] = digest_memo.sha256_file(p)
        return computed["sha256"]

    memo_note = None
    try:
        digest, cached_utc = digest_memo.digest(path, md, refresh=refresh, hasher=_hasher)
    except OSError as e:  # If the hash cache can't be written, use the freshly computed hash.
        if "sha256" not in computed:
            raise
        digest, cached_utc = computed["sha256"], None
        memo_note = (
            f"failed to write the checksum cache ({os.path.join(md or '', digest_memo.MEMO_NAME)}: "
            f"{e.strerror or type(e).__name__}), computed the checksum directly"
        )
    return {
        "file": path,
        "status": "pinned" if pinned and digest == pinned else "unknown",
        "sha256": digest,
        "pinned_sha256": pinned,
        "cached_utc": cached_utc,
        "memo": os.path.join(md or "", digest_memo.MEMO_NAME),
        "refreshed": bool(refresh),
        "memo_note": memo_note,
    }


def weights_line(w: dict) -> str:
    word = digest_memo.word(w["status"], w.get("cached_utc"))
    tail = f"; {w['memo_note']}" if w.get("memo_note") else ""
    if w["status"] == "pinned":
        return f"[boltz2-opt] WEIGHTS {word} sha256={w['sha256'][:16]} file={w['file']} (expected checkpoint){tail}"
    if w["status"] == "unknown":
        return (
            f"[boltz2-opt] WEIGHTS {word} sha256={w['sha256'][:16]} file={w['file']} (expected sha256 "
            f"{str(w['pinned_sha256'])[:16]}). WARNING: checkpoint checksum does not match, continuing "
            f"with this checkpoint{tail}"
        )
    return f"[boltz2-opt] WEIGHTS absent file={w['file']}"


def cache_check() -> List[str]:
    """Check that BOLTZ_CACHE is set and contains every file in CACHE_FILES."""
    c = cache_dir()
    if not c:
        return [
            "BOLTZ_CACHE is not set. It must point to the Boltz-2 cache directory containing "
            + ", ".join(CACHE_FILES)
            + ". The original Boltz-2 CLI would download them into ~/.boltz"
        ]
    missing = [f for f in CACHE_FILES if not os.path.exists(os.path.join(c, f))]
    return [f"BOLTZ_CACHE={c} is missing {', '.join(missing)} (automatic download by the original Boltz-2 CLI is not supported)"] if missing else []


def attachment_problems(mode: str) -> List[str]:
    """Return problems with the modules that the mode attaches to its worker."""
    from .worker_launch import ATTACH

    out = []
    for name in modes.attachments(mode):
        if name not in ATTACH:
            out.append(f"attachment {name}: unknown attachment in this checkout")
            continue
        module = ATTACH[name]["module"]
        contract = "GUARDS" if ATTACH[name].get("kind") == "guard" else "LEVERS"
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError:
            spec = None
        if spec is None:
            out.append(f"attachment {name}: failed to import {module}")
            continue
        mod = importlib.import_module(module)
        if not getattr(mod, contract, ()):
            out.append(f"attachment {name}: {module} has no {contract.lower()} installed, so this mode is unavailable")
        probe = getattr(mod, "problems", None)
        env = dict(os.environ)
        env.update(modes.env_row(mode) if hasattr(modes, "env_row") else modes.resolve(mode)["env"])
        if callable(probe):
            out += [f"attachment {name}: {p}" for p in probe(env)]
        for sw, w in ROW_WORDS_REFUSED.get(name, {}).items():  # Reject option values that this kit does not support.
            got = [t.strip().lower() for t in (env.get(sw) or "").split(",") if t.strip()]
            bad = [t for t in got if t in w]
            if bad:
                out += [f"attachment {name}: {sw}={env.get(sw)!r} contains invalid value {t} ({w[t]})" for t in bad]
    return out


DITEXACT_GLUE_PER_CALL = 120  # Fused elementwise kernel launches per denoiser call (5 per layer, 24 layers).
DITEXACT_LAYERS = 24  # Depth of the diffusion token transformer (boltz2 2.2.1 token_transformer).
MSA2_DECLARED_FALLBACKS = frozenset(
    {"training", "autocast_off", "capture_unverified", "dims", "dtype", "device", "ln_affine", "batch", "shape", "tiny"}
)
# Prefixes of `msa2` fallback reasons that still leave the run valid.
MSA2_DECLARED_PREFIXES = ("bitcmp_failed:", "pin:", "small_class:", "undetermined:")
ROW_WORDS_REFUSED: Dict[str, Dict[str, Dict[str, str]]] = {
    "msa2": {"BOLTZ_MSA2": {"hoist": "not an optimization in this kit", "probe": "an unsupported debugging option"}},
    "pairfuse": {"BOLTZ_PAIRFUSE": {"fp32": "fp32 is not supported and fast mode uses bf16"}},
}


def gate(
    mode: str,
    need_gpu: bool = True,
    need_cache: bool = True,
    check_pins: bool = True,
    n_gpu=1,
    refresh_weights: bool = False,
) -> dict:
    """Return the launch plan for `mode` on this machine.

    An empty `reasons` list means the mode can launch here.
    """
    gpu = gpu_probe()
    # Register the GPU before resolve() so the mode omits unsupported optimizations.
    modes.set_card(
        (gpu or {}).get("compute_capability") if need_gpu else None, (gpu or {}).get("memory_mib") if need_gpu else None
    )
    row = modes.resolve(mode)
    plan = {
        "mode": row["mode"],
        "tier": row["tier"],
        "route": row["route"],
        "levers": list(row["levers"]),
        "env": dict(row["env"]),
        "card_off": dict(row.get("card_off") or {}),
        "off": dict(row.get("off") or {}),
        "worker_base": row.get("worker_base"),
        "stage": modes.stage_files(row["mode"]),
        "cli_route": row["cli_route"],
        "reasons": [],
        "gpu": gpu,
        "n_gpu": None,
        "visible": None,
        "pins": None,
        "cache": None,
        "kit_ok": None,
    }
    try:
        p_req = tp.parse(n_gpu)
    except ValueError as e:
        plan["reasons"].append(f"cannot start: {e}")
        p_req = None
    except tp.Refused as e:
        plan["reasons"].append(str(e))
        p_req = None
    if row["mode"] == "off":
        if p_req is not None and p_req > 1:
            try:
                tp.check(p_req, "off")
            except tp.Refused as e:
                plan["reasons"].append(str(e))
        else:
            plan["n_gpu"] = p_req
        return plan
    if p_req is not None:
        try:
            plan["visible"] = visible_gpus() if (need_gpu and p_req > 1) else None
            plan["n_gpu"] = tp.check(p_req, row["mode"], visible=plan["visible"])
        except tp.Refused as e:
            plan["reasons"].append(str(e))
    problems, _ = check_kit_files(plan["stage"])
    plan["kit_ok"] = not problems
    plan["reasons"] += [f"kit file {p}" for p in problems]
    plan["reasons"] += attachment_problems(mode)
    if check_pins:
        bad, detail = pins_check()
        plan["pins"] = detail
        plan["reasons"] += [f"required version: {b}" for b in bad]
    if need_cache:
        c = cache_check()
        plan["cache"] = cache_dir()
        plan["reasons"] += c
        if not c:
            warn_of_failed_files()
            plan["weights"] = weights_status(plan["cache"], refresh=refresh_weights)
            if (
                plan["weights"]["status"] != "pinned"
                or plan["weights"].get("memo_note")
                or os.environ.get("MODEL_OPT_VERBOSE") == "1"
            ):
                print(weights_line(plan["weights"]), flush=True)
    if need_gpu and plan["gpu"] is None:
        plan["reasons"].append("no NVIDIA GPU found by nvidia-smi. The kit worker requires a CUDA GPU")
    if need_gpu:
        plan["reasons"] += capability_reasons(plan["gpu"])
    return plan


MODEL_CLASS = ("boltz.model.models.boltz2", "Boltz2")


def arm_instance_counter() -> None:
    core_instances.register_instance_counter(*MODEL_CLASS)


def kit_lever_applied() -> List[str]:
    """Return kit optimization modules already applied in this process."""
    out = []
    m = sys.modules.get("boltz_trunk_levers")
    if m is not None and getattr(m, "_STATE", {}).get("applied"):
        out.append("boltz_trunk_levers")
    m = sys.modules.get("boltz_graph_patch")
    if m is not None and getattr(m, "_APPLIED", {}).get("done"):
        out.append("boltz_graph_patch")
    m = sys.modules.get("boltz_dit_hoist")
    if m is not None and (getattr(m, "STATS", {}).get("level") or 0):
        out.append("boltz_dit_hoist")
    m = sys.modules.get("boltz_flash_triattn_patch")
    if m is not None and getattr(m, "_STATE", {}).get("applied"):
        out.append("boltz_flash_triattn_patch")
    return out


def late_activation_block() -> Optional[str]:
    """Return why it is too late to enable a mode in this process, or None."""
    built = core_instances.instance_check(*MODEL_CLASS)["built"]
    if built:
        return f"a Boltz2 model instance already exists in this process ({built} created since activation was enabled)"
    applied = kit_lever_applied()
    if applied:
        return f"a kit optimization is already applied in this process ({', '.join(applied)})"
    return None


def stripped_env(base: Optional[dict] = None) -> Dict[str, str]:
    """Return the environment without kit variables, using prefixes from stock/PINS.json."""
    prefixes = tuple(load_pins()["stock_environment"]["must_be_absent_prefixes"])
    return {k: v for k, v in (os.environ if base is None else base).items() if not k.startswith(prefixes)}


def child_env(mode: str, base: Optional[dict] = None, n_gpu: int = 1) -> Dict[str, str]:
    """Return the worker's environment with the mode's kit variables.

    Kit variables from the caller's environment are removed so they cannot change the mode.
    """
    env = stripped_env(base)
    env.pop("BOLTZ2_OPT", None)
    from opt_core.mem import torch_alloc

    env.update(torch_alloc.with_callers(modes.env_row(mode), env, rep.TAG))
    torch_alloc.keep_native(rep.TAG, env)
    env.update(modes.EVIDENCE_ENV.get(modes.resolve(mode)["mode"], {}))
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if int(n_gpu or 1) > 1:
        env[registry.LEVERS["rowpair_tp"]["switch"]] = str(int(n_gpu))
        env[RANK_TAG_ENV] = rep.TAG
        env[registry.LEVERS["rowpair_tp"]["sync_switch"]] = registry.LEVERS["rowpair_tp"]["sync_default"]
        for k, v in modes.TP_EXPORTS.items():
            env[k] = v
    return env


def tp_exports(env: dict, n_gpu: int) -> Dict[str, str]:
    """Return the multi-GPU settings in `env`, or {} for one GPU."""
    if int(n_gpu or 1) <= 1:
        return {}
    return {k: str(env[k]) for k in modes.TP_EXPORTS if k in env}


def stage(mode: str, workdir: str) -> dict:
    """Copy the mode's kit files into `workdir` and build its worker script."""
    row = modes.resolve(mode)
    rels = modes.stage_files(mode)
    problems, shas = check_kit_files(rels)
    if problems:
        raise RuntimeError("kit files are missing: " + "; ".join(problems))
    os.makedirs(workdir, exist_ok=True)
    files = {}
    for rel in rels:
        dst = os.path.join(workdir, os.path.basename(rel))
        shutil.copyfile(kit_path(rel), dst)
        files[os.path.basename(rel)] = shas[rel]
    base = os.path.join(workdir, os.path.basename(row["worker_base"]))
    worker = os.path.join(workdir, "bz_worker.py")
    if row.get("variant") == "bz2dit":
        r = subprocess.run(
            [sys.executable, os.path.join(workdir, "make_worker_variant.py"), base, worker],
            capture_output=True,
            text=True,
            cwd=workdir,
        )
        if r.returncode != 0 or not os.path.isfile(worker):
            raise RuntimeError(f"make_worker_variant.py rc={r.returncode}: {(r.stdout + r.stderr).strip()[-400:]}")
        variant_line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    elif row.get("variant") is None:
        shutil.copyfile(base, worker)
        variant_line = f"{os.path.basename(base)} as shipped (no variant)"
    else:
        raise RuntimeError(f"unknown worker variant {row.get('variant')!r} for mode {row['mode']}")
    return {
        "files": files,
        "worker": worker,
        "variant_line": variant_line,
        "variant_sha256": sha256_file(worker),
        "routed": route_kernels(modes.routed_kernels(mode)),
    }


def route_kernels(names: List[str]) -> dict:
    """Check that each kernel resolves to opt_core's copy, before any GPU work.

    Raises RuntimeError if a check fails.
    """
    from opt_core import kernels as core_kernels
    from . import report as rep

    routed = {}
    for name in names:
        core_kernels.route(name)
        exported = core_kernels.exports(name, **{k: kit_path(v) for k, v in modes.kernel_exports(name).items()})
        g = core_kernels.route_check(name, environ={**os.environ, **exported})
        if not g.ok:
            raise RuntimeError(f"kernel routing failed: {g.reason}")
        d = g.details
        doc = core_kernels.sums(name)
        routed[name] = {
            "resolved": os.path.abspath(d["resolved"]),
            "core_copy": os.path.abspath(d["core_copy"]),
            "kind": doc["kind"],
            "version": doc.get("version"),
            "files": len(doc["files"]),
            "runtime_imports": d["runtime_imports"],
        }
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            rep.say(rep.route_line(name, routed[name]))
    return routed


def worker_name(mode: str) -> str:
    row = modes.resolve(mode)
    base = os.path.basename(row["worker_base"])
    return f"{base}+bz2dit" if row.get("variant") == "bz2dit" else base


def write_batch(
    workdir: str, tag: str, items: List[dict], seeds: List[int], out_dir: str, settings: Optional[dict] = None
) -> str:
    """Write the worker's batch JSON to `workdir` and return its path."""
    from . import settings as _settings

    eff = settings if settings is not None else _settings.worker_settings("exact", None)
    cache = cache_dir()
    opts = dict(eff.get("options") or {})
    bj = {
        "tag": tag,
        "items": [
            {
                "name": it["name"],
                "uid": it.get("uid", it["name"]),
                "yaml": os.path.abspath(it["yaml"]),
                "seeds": list(seeds),
                **({"digest": it["digest"]} if "digest" in it else {}),
            }
            for it in items
        ],
        "seeds": list(seeds),
        "cache": cache,
        "checkpoint": opts.pop("checkpoint", None) or os.path.join(cache, "boltz2_conf.ckpt"),
        "out_dir": os.path.abspath(out_dir),
        "kit_dir": os.path.abspath(workdir),
        "write_full_pae": bool(eff["write_full_pae"]),
        "write_full_pde": bool(eff["write_full_pde"]),
        "output_format": str(eff["output_format"]),
        "step_scale": float(eff["step_scale"]),
        "predict": {k: int(eff[k]) for k in _settings.PREDICT_FLAGS},
        "override": bool(eff.get("override")),
        "options": {
            **{k: v for k, v in opts.items() if k not in _settings.AFFINITY_KNOBS},
            "affinity": {k: v for k, v in opts.items() if k in _settings.AFFINITY_KNOBS},
        },
    }
    for item in bj["items"] if eff.get("unseeded") else ():
        item["drawn"] = secrets.randbits(32)
    p = os.path.join(workdir, f"batch_{tag}.json")
    json.dump(bj, open(p, "w"), indent=1)
    return p


TP_ATTACHMENT = "tp"  # `--attach` name for the row-sharded pair stack, used only when n_gpu > 1.
RANK_TAG_ENV = "ROWPAIR_TAG"  # Must match opt_core.mem.rowpair.launch.ENV_TAG.


def worker_command(
    batch_json: str, mode: str, n_gpu: int = 1, settings_word: str = "defaults", num_workers: Optional[int] = None
) -> List[str]:
    """Return the command that runs the mode's worker."""
    a = modes.worker_args(mode)
    cmd = [
        "bz_worker.py", "--batch", batch_json, "--mode", a["mode"], "--kernels", a["kernels"],
        "--num_workers", str(num_workers) if num_workers is not None else a["num_workers"], "--pipeline", a["pipeline"],
        "--keep_on_gpu", a["keep_on_gpu"],
    ]
    opts = launch_opts(mode, n_gpu, settings_word)
    if opts:
        return [sys.executable, "-m", "boltz2_opt.worker_launch"] + opts + ["--"] + cmd
    return [sys.executable] + cmd


def launch_opts(mode: str, n_gpu: int = 1, settings_word: str = "defaults") -> List[str]:
    """Return the worker_launch options for the mode."""
    routed, attached = modes.routed_kernels(mode), list(modes.attachments(mode))
    if int(n_gpu or 1) > 1:
        attached = attached + [TP_ATTACHMENT]
    return (
        (["--route", ",".join(routed)] if routed else [])
        + (["--attach", ",".join(attached)] if attached else [])
        + kernels_opts(mode, n_gpu, settings_word)
    )


def kernels_opts(mode: str, n_gpu: int = 1, settings_word: str = "defaults") -> List[str]:
    """Return the worker_launch `--kernels-*` options."""
    from . import kernels

    P = int(n_gpu or 1)
    return [
        "--kernels-route",
        kernels.route_word(modes.resolve(mode)["mode"], P),
        "--kernels-expect",
        kernels.format_expect(modes.kernels_expected(mode, n_gpu=P)),
        "--kernels-settings",
        settings_word,
        "--kernels-ngpu",
        str(P),
        "--kernels-mode",
        modes.resolve(mode)["mode"],
    ]


FORBIDDEN_LOG_PATTERNS = ("not applied", "[boltz2-opt attach] REFUSED")
# Memory optimizations and the xl_report.stats counters that show they ran.
XL_ACTIVITY = {
    "xl_trans": "trans_rowchunked_calls",
    "xl_cond": "cond_rowchunked_calls",
    "xl_free": "free_events",
    "relpos_lazy": "relpos_lazy_released",
}


def _templ_all_elided(worker_log) -> bool:
    """Return True if the template module was skipped on every call."""
    r = (worker_log or {}).get("templskip_report") or {}
    c = r.get("census") or {}
    return (
        "templ_skip" in (r.get("applied") or [])
        and int(c.get("skipped") or 0) > 0
        and not int(c.get("live") or 0)
        and not int(c.get("no_mask") or 0)
        and not int(c.get("errors") or 0)
    )


F2_REPORT_PREFIX = "[boltz_flash_triattn_patch] "


def read_worker_log(path: str) -> Optional[dict]:
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def f2_report(stdout_text: str) -> Optional[dict]:
    """Return the last flash tri-attention JSON report in the worker's stdout, or None."""
    for line in reversed(stdout_text.splitlines()):
        s = line.strip()
        if s.startswith(F2_REPORT_PREFIX) and s[len(F2_REPORT_PREFIX) :].lstrip().startswith("{"):
            try:
                return json.loads(s[len(F2_REPORT_PREFIX) :])
            except ValueError:
                return None
    return None


def f2_summary(rep: dict) -> dict:
    """Summarize the flash tri-attention report's call counts and fallbacks."""
    stats = rep.get("stats") or {}
    min_tokens = rep.get("min_tokens")
    out = {
        "flash_calls": int(rep.get("n_flash") or stats.get("flash_calls") or 0),
        "stock_calls": int(rep.get("n_stock") or stats.get("stock_calls") or 0),
        "min_tokens": min_tokens,
        "exceptions": {},
        "stock_above_gate": {},
        "errors": list(rep.get("errors") or []),
    }
    for k, v in stats.items():
        if "exception:" in k:
            out["exceptions"][k] = int(v)
            continue
        if k.startswith("stock|"):
            parts = k.split("|")
            why = parts[1] if len(parts) > 1 else ""
            n = None
            for p in parts:
                if p.startswith("N="):
                    try:
                        n = int(p[2:])
                    except ValueError:
                        n = None
            if why.startswith("n<"):
                continue
            if n is None or min_tokens is None or n >= int(min_tokens):
                out["stock_above_gate"][k] = int(v)
    return out


def partial_activation(mode: str, ev: dict) -> Tuple[List[str], Dict[str, str]]:
    """Return (fallbacks, gates) for the mode's optimizations from the worker's report.

    `gates` lists optimizations skipped for lack of memory, which is not an error.
    """
    levers = modes.levers(mode)
    fallbacks: List[str] = []
    gates: Dict[str, str] = {}
    masks = [l for l in ("mask2",) if l in levers]
    if masks and ev.get("mask_scope_errors"):
        fallbacks.append(
            f"{','.join(masks)}: {ev['mask_scope_errors']} calls could not classify the pair mask (mask_scope_error) "
            "and used the original mask computation"
        )
    # Kernels that used safe settings instead of tuned ones.
    for lever, cell in sorted((ev.get("safe_nets") or {}).items()):
        # Other GPUs have no tuned settings, so only a failed build is a loss there.
        if modes.card() in (None, "9.0", *modes.CARD_DROPS) or "build_failed:" in cell:
            fallbacks.append(f"{lever}:safe({cell})")
    if ev.get("tp_placement_fallbacks"):
        fallbacks.append("rowpair_tp: " + "; ".join(ev["tp_placement_fallbacks"]))
    sampler = [l for l in ("rollout", "graph_sampler", "dit_hoist") if l in levers]
    if sampler and ev.get("headroom_gated"):
        last = ev.get("headroom_last") or {}
        gates[",".join(sampler)] = (
            f"memory_headroom: {ev['headroom_gated']}/{ev.get('n_items')} predictions used the original sampler "
            f"because the projected {last.get('projected_gib')} GiB working set, with margin, did not fit in the "
            f"{last.get('free_gib')} GiB of free GPU memory" + ". Outputs are identical" * (mode == "exact")
        )
    return fallbacks, gates


def rowpair_tpx_words(tpx) -> List[str]:
    """List the requested fused kernels that opt_core could not provide."""
    out = []
    for kind, ent in sorted((tpx or {}).items()):
        if isinstance(ent, dict) and ent.get("state") == "unavailable":
            out.append(f"{ent.get('env')}={ent.get('word')}:unavailable:{ent.get('reason')}")
    return out


# Log lines showing that opt_core ran an optimization with safe settings.
SAFE_NET_RE = re.compile(r"settings=safe:([^\s]+)")
SAFE_KEY_RE = re.compile(r"keys=([^\s]*(?:\+safe|:safe)[^\s]*)")
CORE_LINE_LEVER = {
    "F5.transition": "fused_transition",
    "F1.pairblock": "pairblock",
    "F2.fpf_trimul": "fpf_trimul",
    "F2.trimul": "fpf_trimul",
}
REPORT_LEVER = {
    "transition_report": "fused_transition",
    "pairblock_report": "pairblock",
    "trimul_report": "fpf_trimul",
    "pairfuse_report": "pairfuse",
}


def safe_net_findings(mode: str, worker_log: Optional[dict], stdout_text: str = "") -> Dict[str, str]:
    """Return {optimization: reason} for kernels that fell back to safe settings."""
    found: Dict[str, str] = {}
    row = set(modes.levers(mode)) if mode in modes.MODE_NAMES else set()

    def lever_of(line: str, default: str) -> str:
        m = re.search(r"name=([A-Za-z0-9_.]+)", line or "")
        lv = CORE_LINE_LEVER.get(m.group(1), default) if m else default
        if lv == "fpf_trimul" and "fpf_trimul_exact" in row and "fpf_trimul" not in row:
            lv = "fpf_trimul_exact"
        return lv

    def scan(line: str, default: str) -> None:
        if not isinstance(line, str):
            return
        m = SAFE_NET_RE.search(line)
        k = SAFE_KEY_RE.search(line)
        if m or k:
            found.setdefault(lever_of(line, default), (m.group(1) if m else k.group(1)).rstrip(";,"))

    for key, lever in REPORT_LEVER.items():
        r = (worker_log or {}).get(key) or {}
        lines = r.get("line")
        for ln in lines if isinstance(lines, list) else [lines]:
            scan(ln, lever)
    for ln in (stdout_text or "").splitlines():
        if "settings=safe:" in ln or "+safe" in ln:
            scan(ln, "core")
    return found


def _served_total(served) -> int:
    if isinstance(served, dict):
        return int(sum(served.values()))
    try:
        return int(served or 0)
    except (TypeError, ValueError):
        return 0


# Forward functions that the trunk CUDA graphs capture under BOLTZ_PAIRFUSE.
GRAPH_PAIRFUSE_BODIES = {"pf": "pairfuse.pfm_forward", "pfnoseq": "pairfuse.pfnm_forward"}


def graph_bodies_expected(env: dict) -> Dict[str, str]:
    """Return the forward function expected for each pair-stack CUDA graph in BOLTZ_GRAPH_TRUNK."""
    units = [u.strip() for u in (env.get("BOLTZ_GRAPH_TRUNK") or "").split(",") if u.strip()]
    pf = str(env.get("BOLTZ_PAIRFUSE") or "").strip().lower() not in ("", "0", "off", "none")
    return {u: (GRAPH_PAIRFUSE_BODIES[u] if pf else "stock") for u in units if u in ("pf", "pfnoseq")}


BITCMP_STATES = ("comparing", "proven", "refused", "floor")
BITCMP_BUDGET = 10**6  # Default number of output elements that must match upstream before a shape is `proven`.


def bitcmp_findings(worker_log: Optional[dict]) -> List[str]:
    """Return problems in the worker log's bit-comparison counters."""
    out: List[str] = []
    for key, rep in sorted((worker_log or {}).items()):
        if not (key.endswith("_report") and isinstance(rep, dict)):
            continue
        tables = []
        if isinstance(rep.get("classes"), dict):
            tables.append((key, rep["classes"]))
        for ck, cv in rep.items():
            if ck.endswith("_census") and isinstance(cv, dict):
                for tk in ("classes", "selftest"):
                    if isinstance(cv.get(tk), dict):
                        tables.append((f"{key}.{ck}.{tk}", cv[tk]))
        for where, classes in tables:
            for cls, c in sorted(classes.items(), key=lambda kv: str(kv[0])):
                if not (isinstance(c, dict) and "state" in c):
                    continue
                st = str(c.get("state"))
                budget = int(c.get("budget") or BITCMP_BUDGET)
                if st not in BITCMP_STATES:
                    out.append(f"{where} shape {cls}: state {st!r} is not one of {BITCMP_STATES}")
                elif int(c.get("served_uncompared") or 0) > 0 and st != "proven":
                    out.append(
                        f"{where} shape {cls}: returned unverified output for {c.get('served_uncompared')} call(s) "
                        f"while in state {st} (compared_elems={c.get('compared_elems')} < budget {budget})"
                    )
                elif st == "proven" and int(c.get("compared_elems") or 0) < budget and not c.get("every_call_compared"):
                    out.append(
                        f"{where} shape {cls}: marked verified after only {c.get('compared_elems')} compared output "
                        f"elements, below the budget of {budget} (compared_calls={c.get('compared_calls')})"
                    )
    return out


def evidence(
    mode: str,
    worker_log: Optional[dict],
    stdout_text: str = "",
    attached: bool = True,
    n_gpu: int = 1,
    rank_worker_logs: Optional[Dict[int, Optional[dict]]] = None,
    sampling_steps: Optional[int] = None,
) -> Tuple[dict, List[str]]:
    """Check the worker's log against what `mode` requires.

    Returns (details, problems).
    """
    row = modes.resolve(mode)
    env = row["env"]
    problems = []
    from . import templates as templ_guard

    ev = {
        "levers": [],
        "graph_mode": None,
        "hoist_level": None,
        "f2": None,
        "f2_report": None,
        "n_items": 0,
        "n_replay": None,
        "captured_with_cache": None,
        "xl_report": None,
        "trimul_report": None,
        "opm_report": None,
        "transition_report": None,
        "pairblock_report": None,
        "triattn_exact_report": None,
        "exactln_report": None,
        "sampler_report": None,
        "ditexact_report": None,
        "graph_report": None,
        "pairfuse_report": None,
        "atom_report": None,
        "waste_report": None,
        "msa2_report": None,
        "conf_report": None,
        "precision_report": None,
        "templ_report": None,
        "prefetch_report": None,
        "writer_report": None,
        "has_worker_log": worker_log is not None,
        "forbidden_lines": [l.strip() for l in stdout_text.splitlines() if any(p in l for p in FORBIDDEN_LOG_PATTERNS)],
        "template_all_dummy": [
            l.strip() for l in stdout_text.splitlines() if l.strip().startswith(templ_guard.ALL_DUMMY_MARK)
        ],
        "template_dropped": [
            l.strip() for l in stdout_text.splitlines() if l.strip().startswith(templ_guard.DROPPED_MARK)
        ],
    }
    if ev["forbidden_lines"]:
        problems.append("the kit reported an optimization not applied: " + " | ".join(ev["forbidden_lines"][:3]))
    from . import kernels as _kernels

    ev["kernels_lines"] = [
        l.strip() for l in stdout_text.splitlines() if _kernels.LINE_MARK in l and _kernels.REFUSED_MARK not in l
    ]
    ev["kernels_refused_lines"] = [l.strip() for l in stdout_text.splitlines() if _kernels.REFUSED_MARK in l]
    ev["kernels"] = (_kernels.find_lines(stdout_text) or [None])[0]
    if worker_log is None:
        problems.append("worker log (<tag>_worker_log.json) not found: the kit worker did not finish")
        return ev, problems

    if attached and "templ" in modes.attachments(row["mode"]):
        tr = worker_log.get("templ_report")
        ev["templ_report"] = tr
        if not tr or not tr.get("installed"):
            problems.append(
                "templ_report not found in the worker log (or installed=false): the template guard was not "
                "enabled in the worker process"
            )
    ev["tp_report"] = worker_log.get("tp_report")
    ev["tp_peaks"] = None
    if int(n_gpu or 1) > 1:  # Multi-GPU: each rank's own tp_report is required.
        logs = dict(rank_worker_logs or {})
        logs[0] = worker_log
        peaks = []
        placement: List[str] = []
        for rk in range(int(n_gpu)):
            tr = (logs.get(rk) or {}).get("tp_report") if logs.get(rk) is not None else None
            if not tr or not tr.get("installed"):
                problems.append(
                    f"reason=n_gpu_mismatch requested={n_gpu} active="
                    f"{sum(1 for x in range(int(n_gpu)) if ((logs.get(x) or {}).get('tp_report') or {}).get('installed'))}: "
                    f"rank {rk} has no tp_report (or installed=false) in its worker log, so the row-sharded pair "
                    "stack was not enabled on that rank"
                )
                continue
            calls = tr.get("calls") or {}
            if int(calls.get("trunk_rows", 0)) == 0:
                problems.append(
                    f"n_gpu={n_gpu}: rank {rk} did not run the row-sharded trunk (tp_report.calls.trunk_rows=0)"
                )
            for seam, key in (
                ("diffusion conditioning rows", "zcond_rows"),
                ("DiffusionTransformer local rows", "dit_blocks_sharded"),
                ("confidence rows", "conf_rows"),
            ):
                if int(calls.get("trunk_rows", 0)) and int(calls.get(key, 0)) == 0:
                    problems.append(
                        f"n_gpu={n_gpu}: rank {rk}: the sharded step for {seam} did not run (tp_report.calls.{key}=0)"
                    )
            idle = [k for k in (tr.get("required_calls") or ()) if int(calls.get(k, 0)) < 1]
            if int(calls.get("trunk_rows", 0)) and idle:
                problems.append(
                    f"n_gpu={n_gpu}: rank {rk}: enabled row-sharded steps did not run: "
                    f"{','.join(idle)} (tp_report.calls)"
                )
            # A whole N x N pair tensor on a rank is a failure.
            for key in ("gathers_in_trunk", "gathers_named", "whole_named"):
                if int(calls.get(key, 0)):
                    problems.append(
                        f"n_gpu={n_gpu}: rank {rk}: {key}={calls.get(key)} (a full pair tensor was "
                        "materialized on the rank)"
                    )
            if int(tr.get("n_gpu") or 0) != int(n_gpu):
                problems.append(
                    f"reason=n_gpu_mismatch requested={n_gpu} active={tr.get('n_gpu')}: rank {rk}'s model process "
                    f"reports n_gpu={tr.get('n_gpu')}"
                )
            rc_ = tr.get("rows_census") or {}
            if rc_ and not rc_.get("rows_tiled", False):
                problems.append(
                    f"n_gpu={n_gpu}: rank {rk}: the row counts show the ranks' rows do not cover "
                    f"0:N exactly once ({rc_})"
                )
            if tr.get("errors"):
                problems.append(f"n_gpu={n_gpu}: rank {rk} tp_report errors: {'; '.join(map(str, tr['errors']))[:300]}")
            fb, pb = modes.placement_findings(tr.get("tp_exports") or {}, tr.get("schedule") or {})
            fb = list(fb) + rowpair_tpx_words(tr.get("tpx"))
            placement.extend(f"r{rk}: {f}" for f in fb)
            problems.extend(f"n_gpu={n_gpu}: rank {rk}: {p}" for p in pb)
            peaks.append(f"r{rk}:{tr.get('peak_alloc_gib')}")
        ev["tp_peaks"] = ",".join(peaks) if peaks else None
        ev["tp_placement_fallbacks"] = placement
    elif (worker_log.get("tp_report") or {}).get("installed"):
        problems.append(
            "n_gpu=1 but the worker log contains an installed tp_report. The row-sharded pair stack must "
            "not be installed at n_gpu=1"
        )
    if env.get("BOLTZ_TRIATTN") == "flash":
        f2r = f2_report(stdout_text)
        if f2r is None:
            problems.append(
                "flash triangle attention report ([boltz_flash_triattn_patch] {…}, printed at exit when "
                "BOLTZ_TRIATTN_REPORT=1) not found in the worker output, so the optimization cannot be verified"
            )
        else:
            s = f2_summary(f2r)
            ev["f2_report"] = s
            if s["exceptions"] or s["errors"]:
                problems.append(
                    "flash triangle attention fell back to the original implementation at run time: "
                    f"{s['exceptions'] or s['errors'][:2]} (flash_calls={s['flash_calls']}, "
                    f"stock_calls={s['stock_calls']})"
                )
            if s["flash_calls"] == 0 and s["stock_above_gate"]:
                problems.append(
                    "flash triangle attention was never used, even for calls at or above the size "
                    f"threshold: {s['stock_above_gate']}"
                )
    wenv = worker_log.get("env") or {}
    rep = worker_log.get("lever_report") or {}
    ev["levers"] = list(wenv.get("boltz_levers") or rep.get("levers") or [])
    st = rep.get("stats") or {}
    # Calls that fell back because the pair mask couldn't be inspected.
    ev["mask_scope_errors"] = int(st.get("mask_scope_error") or 0)
    ev["graph_mode"] = wenv.get("graph_diffusion")
    ev["hoist_level"] = wenv.get("dit_hoist")
    ev["f2"] = wenv.get("f2_patch_active")
    items = [it for it in worker_log.get("per_item") or [] if not (it.get("upstream_skipped") or it.get("no_features"))]
    ev["n_items"] = len(items)
    if env.get("BOLTZ_LEVERS"):
        want = _expand_levers(env["BOLTZ_LEVERS"])
        missing = [l for l in want if l not in ev["levers"]]
        if missing:
            problems.append(
                f"trunk optimizations not reported applied by the worker: {','.join(missing)} (worker "
                f"env.boltz_levers={ev['levers']})"
            )
    if env.get("BOLTZ_GRAPH_DIFFUSION") and ev["graph_mode"] != env["BOLTZ_GRAPH_DIFFUSION"]:
        problems.append(
            f"graph sampler not applied (worker env.graph_diffusion={ev['graph_mode']!r}, expected "
            f"{env['BOLTZ_GRAPH_DIFFUSION']!r})"
        )
    if env.get("BOLTZ_DIT_HOIST") and str(ev["hoist_level"]) != env["BOLTZ_DIT_HOIST"]:
        problems.append(
            f"hoist not applied at level {env['BOLTZ_DIT_HOIST']} (worker env.dit_hoist={ev['hoist_level']!r})"
        )
    if env.get("BOLTZ_TRIATTN") == "flash" and ev["f2"] is not True:
        problems.append(f"flash tri-attention patch not active (worker env.f2_patch_active={ev['f2']!r})")
    if env.get("BOLTZ_FPF_TRIMUL") in ("1", "exact"):
        tr = worker_log.get("trimul_report") or {}
        ev["trimul_report"] = tr
        want_tm = "fpf_trimul" if env["BOLTZ_FPF_TRIMUL"] == "1" else "fpf_trimul_exact"
        if not tr:
            problems.append("trimul_report not found in the worker log, so the fused TriMul cannot be verified")
        else:
            if want_tm not in (tr.get("applied") or []):
                problems.append(
                    f"fused TriMul {want_tm} not reported applied (trimul_report.applied={tr.get('applied')})"
                )
            g = tr.get("gate") or {}
            ev["trimul_idle"] = bool(g.get("idle"))
            if not g.get("ok"):
                problems.append(
                    f"fused TriMul gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(census={tr.get('census')})"
                )
    for sw, key, lever, what in (
        ("BOLTZ_TRANSITION", "transition_report", "fused_transition", "fused transition"),
        ("BOLTZ_PAIRBLOCK", "pairblock_report", "pairblock", "fused triangle-attention block"),
        ("BOLTZ_TRIATTN_EXACT", "triattn_exact_report", "triattn_exact", "exact triangle-attention binding"),
        ("BOLTZ_EXACTLN", "exactln_report", "exactln", "ATen layer_norm replica"),
        ("BOLTZ_TEMPL_SKIP", "templskip_report", "templ_skip", "dummy-template elision"),
    ):
        if env.get(sw):
            r = worker_log.get(key) or {}
            ev[key] = r
            if not r:
                problems.append(f"{key} not found in the worker log, so the {what} cannot be verified")
            else:
                if lever not in (r.get("applied") or []):
                    problems.append(f"{what} not reported applied ({key}.applied={r.get('applied')})")
                if r.get("variant") != env[sw]:
                    problems.append(f"{what} variant {r.get('variant')!r} does not match the mode's {sw}={env[sw]!r}")
                g = r.get("gate") or {}
                ev[key[:-7] + "_idle"] = bool(g.get("idle"))
                if not g.get("ok"):
                    problems.append(
                        f"{what} gate refused: {g.get('reason') or 'no check result in the report'} "
                        f"(census={r.get('census')})"
                    )
                elif (
                    items
                    and not g.get("idle")
                    and _served_total((r.get("census") or {}).get("served")) == 0
                    and not (env.get("BOLTZ_PAIRFUSE") and lever != "exactln")
                ):
                    # BOLTZ_PAIRFUSE takes over the 128-channel pair stacks, so optimizations other
                    # than exactln may go unused.
                    problems.append(
                        f"{what} installed but served no calls across {len(items)} input(s) "
                        f"({key}.census={r.get('census')})"
                    )
    if env.get("BOLTZ_PAIRFUSE"):
        r = worker_log.get("pairfuse_report") or {}
        ev["pairfuse_report"] = r
        if not r:
            problems.append(
                "pairfuse_report not found in the worker log, so the PAIRFUSE layer driver cannot be verified"
            )
        else:
            if "pairfuse" not in (r.get("applied") or []):
                problems.append(
                    f"PAIRFUSE layer driver not reported applied (pairfuse_report.applied={r.get('applied')})"
                )
            if r.get("variant") != env["BOLTZ_PAIRFUSE"]:
                problems.append(
                    f"PAIRFUSE value {r.get('variant')!r} does not match the mode's "
                    f"BOLTZ_PAIRFUSE={env['BOLTZ_PAIRFUSE']!r}"
                )
            g = r.get("gate") or {}
            ev["pairfuse_idle"] = bool(g.get("idle"))
            if not g.get("ok"):
                problems.append(
                    f"PAIRFUSE gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(census={r.get('census')})"
                )
            elif items and not g.get("idle") and _served_total((r.get("census") or {}).get("served")) == 0:
                problems.append(
                    f"PAIRFUSE installed but served no pair stack across {len(items)} input(s) "
                    f"(pairfuse_report.census={r.get('census')})"
                )
    if env.get("BOLTZ_SAMPLER_ROLLOUT") or env.get("BOLTZ_SAMPLER_ALIGN") or env.get("BOLTZ_SAMPLER_DIT"):
        from . import sampler as _SM

        r = worker_log.get("sampler_report") or {}
        ev["sampler_report"] = r
        if not r:
            problems.append(
                "sampler_report not found in the worker log, so the sampler optimizations cannot be verified"
            )
        else:
            want_sm = [
                lv
                for lv, sw_ in (
                    ("rollout", "BOLTZ_SAMPLER_ROLLOUT"),
                    (
                        {"jacobi64": "align_jacobi64", "aligncap": "align_aligncap"}.get(
                            env.get("BOLTZ_SAMPLER_ALIGN", ""), "align_" + env.get("BOLTZ_SAMPLER_ALIGN", "")
                        ),
                        "BOLTZ_SAMPLER_ALIGN",
                    ),
                    ("dit_fused", "BOLTZ_SAMPLER_DIT"),
                )
                if env.get(sw_)
            ]
            missing = [n for n in want_sm if n not in (r.get("applied") or [])]
            if missing:
                problems.append(
                    f"sampler optimizations not reported applied: {','.join(missing)} "
                    f"(sampler_report.applied={r.get('applied')} levers={r.get('levers')})"
                )
            g = r.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    f"sampler optimizations gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(stats={((r.get('module') or {}).get('stats') or {}).get('scope')})"
                )
    if env.get("BOLTZ_DIT_EXACT"):
        from . import ditexact as _DX

        dr = worker_log.get("ditexact_report") or {}
        ev["ditexact_report"] = dr
        want_dx = [_DX.LEVER_OF[w] for w in _DX.words(env)]
        if not dr:
            problems.append(
                "ditexact_report not found in the worker log, so the token-transformer schedule cannot be verified"
            )
        else:
            missing = [l for l in want_dx if l not in (dr.get("applied") or [])]
            if missing:
                problems.append(
                    f"DITEXACT optimizations not reported applied: {missing} "
                    f"(ditexact_report.applied={dr.get('applied')})"
                )
            g = dr.get("gate") or {}
            ev["ditexact_idle"] = bool(g.get("idle"))
            if not g.get("ok"):
                problems.append(
                    f"DITEXACT gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(census={dr.get('census')})"
                )
            c = dr.get("census") or {}
            ws_ = set(_DX.words(env))
            calls = int(c.get("calls") or 0)
            L = DITEXACT_LAYERS
            if c.get("sba_torch_by"):
                problems.append(
                    f"DITEXACT sba ran in torch for {c.get('sba_torch_by')} "
                    f"(sba_fused={c.get('sba_fused')}, calls={calls})"
                )
            if "smx" in ws_:  # Check that each layer used the fused softmax or fell back for an expected reason.
                bc = c.get("smx_bitcmp") or {}
                dec = dict(c.get("smx_declined_by") or {})
                declared = tuple(getattr(_DX, "SMX_DECLARED", ()) or ())
                undeclared = {k: v for k, v in dec.items() if k not in declared}
                n_dec = sum(int(v or 0) for k, v in dec.items() if k in declared)
                if calls and int(c.get("smx_fused") or 0) + n_dec != L * calls:
                    problems.append(
                        f"DITEXACT smx_fused={c.get('smx_fused')} + expected fallbacks {n_dec} "
                        f"({ {k: v for k, v in dec.items() if k in declared} }) != {L}*calls={L * calls}"
                    )
                if any(v != "served" for v in bc.values()) or (calls and int(c.get("smx_fused") or 0) > 0 and not bc):
                    problems.append(f"DITEXACT smx bit comparison incomplete for some shapes: smx_bitcmp={bc}")
                if undeclared:
                    problems.append(
                        f"DITEXACT smx declined for an unexpected reason: {undeclared} (expected: {declared})"
                    )
            elif "sba" in ws_ and calls and int(c.get("sba_fused") or 0) != L * calls:
                problems.append(f"DITEXACT sba_fused={c.get('sba_fused')} != {L}*calls={L * calls}")
            if "glue" in ws_:  # Report any fallback of the fused elementwise ops.
                gb = c.get("glue_bitcmp") or {}
                if calls and int(c.get("glue_fused") or 0) != DITEXACT_GLUE_PER_CALL * calls:
                    problems.append(
                        f"DITEXACT glue_fused={c.get('glue_fused')} != "
                        f"{DITEXACT_GLUE_PER_CALL}*calls={DITEXACT_GLUE_PER_CALL * calls}"
                    )
                if (
                    any(v != "served" for v in gb.values())
                    or (calls and int(c.get("glue_fused") or 0) > 0 and not gb)
                    or c.get("glue_declined_by")
                ):
                    problems.append(
                        "DITEXACT glue bit comparison incomplete for some shapes, or calls declined: "
                        f"glue_bitcmp={gb} glue_declined_by={c.get('glue_declined_by')}"
                    )
            if c.get("cc_refused"):
                problems.append(f"DITEXACT options not supported on this GPU at install: {c.get('cc_refused')}")
    if env.get("BOLTZ_GRAPH_TRUNK", "").strip().lower() not in ("", "0", "off", "none"):
        r = worker_log.get("graph_report") or {}
        ev["graph_report"] = r
        if not r:
            problems.append(
                "graph_report not found in the worker log, so the trunk CUDA-graph optimization cannot be verified"
            )
        else:
            if "graph_trunk" not in (r.get("applied") or []):
                problems.append(
                    "trunk CUDA-graph optimization not reported applied "
                    f"(graph_report.applied={r.get('applied')}, units={r.get('units')})"
                )
            g = r.get("gate") or {}
            ev["graph_idle"] = bool(g.get("idle"))
            if not g.get("ok"):
                problems.append(
                    "trunk CUDA-graph optimization check failed, gate refused: "
                    f"{g.get('reason') or 'no check result in the report'} (census={r.get('census')})"
                )
            if r.get("errors"):
                problems.append(f"trunk CUDA-graph optimization errors: {r.get('errors')}")
            want_bodies = graph_bodies_expected(env)
            got_bodies = {u: str(b) for u, b in (r.get("bodies") or {}).items() if u in want_bodies}
            ev["graph_bodies"] = dict(r.get("bodies") or {})
            if "bodies" not in r:
                problems.append(
                    "graph_report has no `bodies` table, so the captured CUDA graph bodies cannot be verified"
                )
            elif got_bodies != {u: b for u, b in want_bodies.items() if u in (r.get("units") or want_bodies)}:
                problems.append(
                    f"trunk CUDA-graph bodies {got_bodies} do not match the expected {want_bodies} "
                    f"(BOLTZ_PAIRFUSE={env.get('BOLTZ_PAIRFUSE') or '-'})"
                )
            if items and not g.get("idle"):
                cz = r.get("census") or {}
                served_by_graph = sum(
                    int((cz.get(u) or {}).get(w) or 0) for u in ("pf", "pfnoseq") for w in ("replayed", "captured")
                )
                ev["graph_served_pf"] = served_by_graph
                pf_units = [u for u in ("pf", "pfnoseq") if u in (r.get("units") or [])]
                if {w: n for w, n in (cz.get("pf") or {}).items() if w != "eager:above_max_tokens"} == {
                    "eager:warm": 2
                }:
                    pf_units = []  # With --recycling_steps 0 each stack runs once, but graph capture needs a second call.
                if pf_units and served_by_graph == 0 and not env.get("BOLTZ_PAIRFUSE"):
                    problems.append(
                        f"trunk CUDA-graph optimizations {pf_units} were neither captured nor replayed across "
                        f"{len(items)} input(s), although not reported as idle (census={cz})"
                    )
                if pf_units and env.get("BOLTZ_PAIRFUSE"):
                    pr_ = worker_log.get("pairfuse_report") or {}
                    pserved = (
                        sum(((pr_.get("census") or {}).get("served") or {}).values())
                        if isinstance((pr_.get("census") or {}).get("served"), dict)
                        else 0
                    )
                    pfb = (pr_.get("census") or {}).get("fallback") or {}
                    # Every stack fell back to the per-layer path for lack of a kernel on this GPU.
                    handed_off = bool(pfb) and all(str(k).startswith("no_cell:") for k in pfb) and pserved == 0
                    ev["pairfuse_handed_off"] = handed_off
                    if not ((pr_.get("gate") or {}).get("ok") and (pserved > 0 or served_by_graph > 0 or handed_off)):
                        problems.append(
                            f"trunk CUDA-graph optimizations {pf_units} under the PAIRFUSE driver: pairfuse "
                            f"gate={(pr_.get('gate') or {}).get('ok')} served={pserved} and graphs "
                            f"replayed+captured={served_by_graph}. Neither the driver nor its captured graphs "
                            "handled the C=128 stacks"
                        )
    if env.get("BOLTZ_ATOM"):
        from . import atom as _AT

        ar_ = worker_log.get("atom_report") or {}
        ev["atom_report"] = ar_
        want_units = _AT.units(env)
        want_levers = [_AT.UNITS[u]["lever"] for u in want_units] + (
            [_AT.GEMM_LEVER["lever"]] if _AT.gemm_word(env) != "ieee" else []
        )
        if not ar_:
            problems.append(
                "atom_report not found in the worker log, so the atom-attention optimizations cannot be verified"
            )
        else:
            missing = [n for n in want_levers if n not in (ar_.get("applied") or [])]
            if missing:
                problems.append(
                    f"atom-attention optimizations not reported applied: {','.join(missing)} "
                    f"(atom_report.applied={ar_.get('applied')})"
                )
            if (ar_.get("variant") or "") != ",".join(want_units):
                problems.append(
                    f"atom-attention variant {ar_.get('variant')!r} does not match the mode's BOLTZ_ATOM value "
                    f"{','.join(want_units)!r}"
                )
            if (ar_.get("gemm") or "ieee") != _AT.gemm_word(env):
                problems.append(
                    f"atom-attention gemm value {ar_.get('gemm')!r} does not match the mode's "
                    f"BOLTZ_ATOM_GEMM {_AT.gemm_word(env)!r}"
                )
            g = ar_.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    f"atom-attention optimizations gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(units={ {u: (r or {}).get('census') for u, r in (ar_.get('units') or {}).items()} })"
                )
            elif items:
                for u in want_units:
                    c = ((ar_.get("units") or {}).get(u) or {}).get("census") or {}
                    if int(c.get("served") or 0) == 0 and not (
                        u == "keys" and all(it.get("hoist_headroom_gated") for it in items)
                    ):
                        problems.append(
                            f"atom-attention optimization {u} installed but served no calls across {len(items)} "
                            f"input(s) (atom_report.units.{u}.census={c})"
                        )
    if env.get("BOLTZ_WASTE"):
        from . import waste as _WS

        wr_ = worker_log.get("waste_report") or {}
        ev["waste_report"] = wr_
        want_units = _WS.units(env)
        if not wr_:
            problems.append("waste_report not found in the worker log, so the WASTE hoists cannot be verified")
        else:
            st_ = (wr_.get("module") or {}).get("state") or {}
            for u in want_units:
                us = st_.get(u) or {}
                if us.get("state") not in ("on", "skipped"):
                    problems.append(
                        f"BOLTZ_WASTE optimization {u} was not reported as on or skipped "
                        f"(waste_report.module.state.{u}={us or None}, applied={wr_.get('applied')})"
                    )
                elif us.get("state") == "skipped" and not (us.get("reason") or us.get("skipped")):
                    problems.append(
                        f"BOLTZ_WASTE optimization {u} skipped without a reason (waste_report.module.state.{u}={us})"
                    )
            g = wr_.get("gate") or {}
            ev["waste_idle"] = bool(g.get("idle"))
            if not g.get("ok"):
                problems.append(
                    f"WASTE gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(stats={(wr_.get('module') or {}).get('stats')})"
                )
    if env.get("BOLTZ_MSA2"):
        from . import msa2 as _M2

        mr2 = worker_log.get("msa2_report") or {}
        ev["msa2_report"] = mr2
        want_units = _M2.requested(env)
        if not mr2:
            problems.append(
                "msa2_report not found in the worker log, so the fused dim-64 transition cannot be verified"
            )
        else:
            for u in want_units:
                us = (mr2.get("units") or {}).get(u) or {}
                if u not in (mr2.get("applied") or []) or us.get("state", "on") != "on":
                    problems.append(
                        f"MSA2 optimization {u} not applied "
                        f"(msa2_report.applied={mr2.get('applied')} units.{u}={us or None})"
                    )
            c = mr2.get("trans2_census") or {}
            fb = dict(c.get("fallback_by") or {})
            ev["msa2_fallback_by"] = fb
            bad = {
                w: n
                for w, n in fb.items()
                if w.split(":")[0] not in MSA2_DECLARED_FALLBACKS and not w.startswith(MSA2_DECLARED_PREFIXES)
            }
            if bad:
                problems.append(
                    f"MSA2 fused transition fell back for an unexpected reason: {bad} (expected: "
                    f"{sorted(MSA2_DECLARED_FALLBACKS)}, "
                    f"trans2_census={ {k: v for k, v in c.items() if k != 'shapes'} })"
                )
            # `trans2x` is exempt because it may fall back on every call for small inputs.
            if items and "trans2" in want_units and int(c.get("served") or 0) == 0 and int(c.get("calls") or 0) > 0:
                problems.append(
                    f"MSA2 fused transition installed but handled none of {c.get('calls')} dim-64 transition "
                    f"call(s) (fallback_by={fb})"
                )
            if "trans2x" in want_units and int(c.get("calls") or 0) != int(c.get("served") or 0) + int(
                c.get("compared") or 0
            ) + int(c.get("fallback") or 0):
                problems.append(
                    f"MSA2 trans2x accounting: calls={c.get('calls')} != served {c.get('served')} + compared "
                    f"{c.get('compared')} + fallback {c.get('fallback')}"
                )
            if (
                "trans2x" in want_units
                and int(c.get("served") or 0) > 0
                and not any(
                    (v or {}).get("state") == "proven"
                    for v in (c.get("selftest") or {}).values()
                    if isinstance(v, dict)
                )
            ):
                problems.append(
                    f"MSA2 trans2x returned output for {c.get('served')} call(s) without any verified shape "
                    f"(selftest={c.get('selftest')})"
                )
            if "pwa2x" in want_units:
                c2 = mr2.get("pwa2_census") or {}
                fb2 = dict(c2.get("fallback_by") or {})
                ev["msa2_pwa2_fallback_by"] = fb2
                if "pwa2_census" not in mr2:
                    problems.append(
                        "MSA2 fused pair-weighted averaging (pwa2x) is enabled but msa2_report contains no "
                        "pwa2_census, so it cannot be verified"
                    )
                bad2 = {
                    w: n
                    for w, n in fb2.items()
                    if w.split(":")[0] not in MSA2_DECLARED_FALLBACKS and not w.startswith(MSA2_DECLARED_PREFIXES)
                }
                if bad2:
                    problems.append(
                        f"MSA2 fused pair-weighted averaging fell back for an unexpected reason: {bad2} "
                        f"(pwa2_census={ {k: v for k, v in c2.items() if k != 'classes'} })"
                    )
                if int(c2.get("calls") or 0) != int(c2.get("served") or 0) + int(c2.get("compared") or 0) + int(
                    c2.get("fallback") or 0
                ):
                    problems.append(
                        f"MSA2 pwa2x accounting: calls={c2.get('calls')} != served {c2.get('served')} + compared "
                        f"{c2.get('compared')} + fallback {c2.get('fallback')}"
                    )
                if int(c2.get("served") or 0) > 0 and not any(
                    (v or {}).get("state") == "proven"
                    for v in (c2.get("classes") or {}).values()
                    if isinstance(v, dict)
                ):
                    problems.append(
                        f"MSA2 pwa2x returned output for {c2.get('served')} call(s) without any verified shape "
                        f"(classes={c2.get('classes')})"
                    )
    if env.get("BOLTZ_PRECISION"):
        from . import precision as _PR

        pr_ = worker_log.get("precision_report") or {}
        ev["precision_report"] = pr_
        want_on, want_off = _PR.parse(env)
        if want_on and not pr_:
            problems.append(
                "precision_report not found in the worker log, so the precision optimizations cannot be verified"
            )
        elif pr_:
            missing = [u for u in want_on if u not in (pr_.get("applied") or [])]
            if missing:
                problems.append(
                    f"precision optimizations not reported applied: {','.join(missing)} "
                    f"(precision_report.applied={pr_.get('applied')})"
                )
            stray = [u for u in want_off if ((pr_.get("units") or {}).get(u) or {}).get("state") != "off"]
            if stray:
                problems.append(
                    f"precision optimizations set to off were not reported as off: {','.join(stray)} "
                    "(precision_report.units="
                    f"{ {u: (r or {}).get('state') for u, r in (pr_.get('units') or {}).items()} })"
                )
            g = pr_.get("gate") or {}
            if want_on and not g.get("ok"):
                problems.append(
                    "precision optimization check failed, gate refused: "
                    f"{g.get('reason') or 'no check result in the report'} "
                    f"(units={ {u: (r or {}).get('census') for u, r in (pr_.get('units') or {}).items()} })"
                )
            if "dit_tf32" in want_on:  # allow_tf32 must be restored after every call and match upstream at exit.
                c = ((pr_.get("units") or {}).get("dit_tf32") or {}).get("census") or {}
                if not c.get("calls") or c.get("flag_restored") != c.get("calls"):
                    problems.append(
                        f"dit_tf32: flag_restored={c.get('flag_restored')} != calls={c.get('calls')} "
                        "(torch.backends.cuda.matmul.allow_tf32 must be restored after every score-model call)"
                    )
                b = pr_.get("bundle") or {}
                if b and (b.get("tf32_flag_now") is not False or b.get("matmul_precision") != "highest"):
                    problems.append(
                        "dit_tf32: the matmul precision settings differ from the original Boltz-2 settings at exit "
                        f"(allow_tf32={b.get('tf32_flag_now')}, "
                        f"float32_matmul_precision={b.get('matmul_precision')!r}, expected False and 'highest')"
                    )
            # When `BOLTZ_PRECISION` enables a unit, the fused transition must keep its default settings.
            if want_on and env.get("BOLTZ_TRANSITION"):
                tline = (worker_log.get("transition_report") or {}).get("line") or ""
                m_ = re.search(r"\bsettings=(\S+)", tline)
                if m_ and m_.group(1) != "defaults" and modes.card() in (None, "9.0", *modes.CARD_DROPS):
                    problems.append(
                        f"fused transition used non-default settings ({m_.group(1)}) for an untuned shape while a "
                        "precision optimization was enabled"
                    )
    if env.get("BOLTZ_CONF"):
        from . import conf as _CF

        cr_ = worker_log.get("conf_report") or {}
        ev["conf_report"] = cr_
        want_cf = _CF.parse_words(env["BOLTZ_CONF"])
        if not cr_:
            problems.append(
                "conf_report not found in the worker log, so the BOLTZ_CONF optimizations cannot be verified"
            )
        else:
            missing = [w for w in want_cf if w not in (cr_.get("applied") or [])]
            if missing:
                problems.append(
                    f"BOLTZ_CONF optimizations not reported applied: {','.join(missing)} "
                    f"(conf_report.applied={cr_.get('applied')})"
                )
            g = cr_.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    "BOLTZ_CONF optimization check failed, gate refused: "
                    f"{g.get('reason') or 'no check result in the report'} (census={cr_.get('census')})"
                )
    if env.get("BOLTZ_FPF_MSA"):
        from . import msa_kernels as _MK

        mr_ = worker_log.get("msa_report") or {}
        ev["msa_report"] = mr_
        want_units = _MK.units(env)
        want_levers = [_MK.UNITS[u]["lever"] for u in want_units]
        if not mr_:
            problems.append(
                "msa_report not found in the worker log, so the fused MSA-module kernels cannot be verified"
            )
        elif int(n_gpu or 1) > 1:
            # With n_gpu > 1 the row-sharded trunk replaces these kernels, so none should be installed.
            ex_ = mr_.get("execution") or {}
            wrong = [u for u in want_units if ex_.get(u) != _MK.REPLACED]
            ev["msa_execution"] = dict(ex_)
            if wrong:
                problems.append(
                    f"fused MSA-module kernels at n_gpu={n_gpu}: {','.join(wrong)} not reported as {_MK.REPLACED} "
                    f"(msa_report.execution={ex_}, applied={mr_.get('applied')})"
                )
            if mr_.get("applied"):
                problems.append(
                    f"fused MSA-module kernels installed at n_gpu={n_gpu} (msa_report.applied={mr_.get('applied')}), "
                    "but they must not run when n_gpu > 1"
                )
        else:
            ev["msa_execution"] = dict(mr_.get("execution") or {})
            missing = [n for n in want_levers if n not in (mr_.get("applied") or [])]
            if missing:
                problems.append(
                    f"fused MSA-module kernels not reported applied: {','.join(missing)} "
                    f"(msa_report.applied={mr_.get('applied')})"
                )
            if (mr_.get("variant") or "") != ",".join(want_units):
                problems.append(
                    f"fused MSA-module kernel variant {mr_.get('variant')!r} does not match the mode's BOLTZ_FPF_MSA "
                    f"value {','.join(want_units)!r}"
                )
            g = mr_.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    f"fused MSA-module kernels gate refused: {g.get('reason') or 'no check result in the report'} "
                    f"(units={ {u: (r or {}).get('census') for u, r in (mr_.get('units') or {}).items()} })"
                )
            elif items:
                for u in want_units:
                    ur = (mr_.get("units") or {}).get(u) or {}
                    c = ur.get("census") or {}
                    sk = sum(int(v) for v in (ur.get("skipped_by_name") or {}).values())
                    ev.setdefault("msa_skipped_by_name", {})[u] = dict(ur.get("skipped_by_name") or {})
                    if int(c.get("served") or 0) == 0 and sk == 0:
                        problems.append(
                            f"fused MSA-module kernel {u} installed but served no calls across {len(items)} input(s) "
                            f"(msa_report.units.{u}.census={c})"
                        )
    if env.get("BOLTZ_WRITER"):
        wr = worker_log.get("writer_report") or {}
        ev["writer_report"] = wr
        if not wr:
            problems.append("writer_report not found in the worker log, so the background writer cannot be verified")
        elif wr.get("installed"):
            g = wr.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    "writer_overlap: "
                    + ("; ".join(g.get("why") or []) or "gate refused")
                    + f" (served={wr.get('served')}/{wr.get('submitted')} "
                    f"moves={wr.get('moves_done')}/{wr.get('moves')} failed={wr.get('failed')} "
                    f"fallback={wr.get('fallback')}"
                    + (f" fallback_by={wr.get('fallback_by')}" if wr.get("fallback_by") else "")
                    + (f" errors={list(wr.get('errors') or [])[:2]}" if wr.get("errors") else "")
                    + ")"
                )
        elif not wr.get("disposition"):
            problems.append(
                "writer_overlap: BOLTZ_WRITER is set, but the background writer was not installed "
                "and no reason was reported"
            )
    if env.get("BOLTZ_PREFETCH"):
        pr = worker_log.get("prefetch_report") or {}
        ev["prefetch_report"] = pr
        if not pr:
            problems.append(
                "prefetch_report not found in the worker log, so the persistent featurizer cannot be verified"
            )
        elif pr.get("installed"):
            g = pr.get("gate") or {}
            if not g.get("ok"):
                problems.append(
                    "persistent featurizer gate refused: "
                    f"{','.join(g.get('why') or []) or 'no check result in the report'} (served={pr.get('served')} "
                    f"fallback_by={pr.get('fallback_by')} bit_compare={pr.get('bit_compare')})"
                )
        elif not pr.get("disposition"):
            problems.append(
                "persistent featurizer was not installed and no reason was reported "
                f"(prefetch_report={ {k: pr.get(k) for k in ('installed', 'disposition', 'switch')} })"
            )
    if env.get("BOLTZ_XL") and "xl" in map(modes.LEVER_ATTACH.get, row["levers"]):
        from . import registry

        xr = worker_log.get("xl_report") or {}
        ev["xl_report"] = xr
        want = [n for n in row["levers"] if n in registry.MEMORY_LEVERS]
        if not xr:
            problems.append("xl_report not found in the worker log, so the memory optimizations cannot be verified")
        else:
            applied = list(xr.get("applied") or [])
            missing = [n for n in want if n not in applied]
            if missing:
                problems.append(
                    f"memory optimizations not reported applied: {','.join(missing)} "
                    f"(xl_report.applied={applied}{'; ' + str(xr['error']) if xr.get('error') else ''})"
                )
            stray = [n for n in applied if n not in want]
            if stray:
                problems.append(
                    f"memory optimizations applied outside the mode: {','.join(map(str, stray))} "
                    f"(mode's optimizations {want})"
                )
            st = xr.get("stats") or {}
            if items:
                replaced = (
                    set(((worker_log.get("tp_report") or {}).get("replaced_levers") or []))
                    if int(n_gpu or 1) > 1
                    else set()
                )
                # With `BOLTZ_PAIRFUSE` on and templates skipped on every pass, `xl_trans` may go unused.
                elided = bool(env.get("BOLTZ_PAIRFUSE")) and _templ_all_elided(worker_log)
                if elided and not st.get(XL_ACTIVITY["xl_trans"]):
                    ev["xl_trans_idle_by"] = "pairfuse@c128+templ_skip"
                idle = [
                    n
                    for n in want
                    if n in XL_ACTIVITY
                    and not st.get(XL_ACTIVITY[n])
                    and n not in replaced
                    and not (n == "xl_trans" and elided)
                ]
                ev["tp_replaced_levers"] = sorted(n for n in want if n in replaced)
                if idle:
                    problems.append(
                        "memory optimizations never ran although inputs were processed (size threshold "
                        f"BOLTZ_XL_MIN_TOKENS={env.get('BOLTZ_XL_MIN_TOKENS')}): {','.join(idle)} (stats={st})"
                    )
            rec = xr.get("record") or {}
            if rec.get("refused"):
                problems.append(
                    "memory optimizations failed to apply: "
                    + "; ".join(f"{r.get('lever')}: {r.get('precondition')}: {r.get('reason')}" for r in rec["refused"])
                )
            ex = xr.get("exit") or {}
            if not ex:
                problems.append("no exit check in xl_report, so the memory optimizations cannot be verified")
            elif ex.get("partial"):
                replaced = (
                    set(((worker_log.get("tp_report") or {}).get("replaced_levers") or []))
                    if int(n_gpu or 1) > 1
                    else set()
                )
                partial = [n for n in ex["partial"] if n not in replaced]
                if partial:
                    why = "; ".join(f"{n}: {(ex.get('reasons') or {}).get(n) or 'no reason recorded'}" for n in partial)
                    problems.append(f"memory optimizations only partly applied, per the adapter's exit check: {why}")
            if env.get("PYTORCH_CUDA_ALLOC_CONF") and env["PYTORCH_CUDA_ALLOC_CONF"] not in (
                (xr.get("env") or {}).get("PYTORCH_CUDA_ALLOC_CONF") or ""
            ):
                problems.append(
                    "PYTORCH_CUDA_ALLOC_CONF in the worker process is missing the expected setting "
                    f"(xl_report.env.PYTORCH_CUDA_ALLOC_CONF={(xr.get('env') or {}).get('PYTORCH_CUDA_ALLOC_CONF')!r})"
                )
            elif env.get("PYTORCH_CUDA_ALLOC_CONF") and str((xr.get("env") or {}).get("alloc_effective")) == "false":
                problems.append(
                    "allocator setting not in effect in the worker process (xl_report.env.alloc_effective=false: "
                    "expandable_segments is not enabled)"
                )
    if items:
        modes_seen = {it.get("graph_sampler_mode") for it in items}
        replays = {it.get("graph_n_replay") for it in items}
        cwc = [it.get("hoist_captured_with_cache") for it in items]
        ev["n_replay"] = sorted(r for r in replays if r is not None)[0] if any(r is not None for r in replays) else None
        ev["captured_with_cache"] = min((c for c in cwc if c is not None), default=None)
        ev["released"] = sum(1 for it in items if it.get("graph_released"))
        ev["cache_released"] = sum(1 for it in items if it.get("hoist_cache_released"))
        rmt = {it.get("graph_release_min_tokens") for it in items if it.get("graph_release_min_tokens") is not None}
        ev["release_min_tokens"] = sorted(rmt)[0] if rmt else None
        tgated = [it for it in items if it.get("hoist_token_gated")]
        ev["token_gated"] = len(tgated)
        mts = {it.get("hoist_max_tokens") for it in items if it.get("hoist_max_tokens")}
        ev["sampler_max_tokens"] = (
            sorted(mts)[0]
            if mts
            else ((worker_log.get("sampler_report") or {}).get("levers") or {}).get("rollout", {}).get("max_tokens")
        )
        hgated = [it for it in items if it.get("graph_headroom_gated") or it.get("hoist_headroom_gated")]
        ev["headroom_gated"] = len(hgated)
        # Predictions over the token limit or short of memory skip the checks below.
        gated = hgated + [it for it in tgated if it not in hgated]
        last = (gated or items)[-1]
        ev["headroom_last"] = {
            "projected_gib": last.get("graph_projected_gib", last.get("hoist_projected_cache_gib")),
            "free_gib": last.get("graph_free_gib", last.get("hoist_free_gib")),
        }
        if env.get("BOLTZ_GRAPH_DIFFUSION") == "graph":
            from . import settings as _settings

            S = int(sampling_steps if sampling_steps is not None else _settings.stock_defaults()["sampling_steps"])
            # Step 0 runs eagerly, and steps 1..S-1 replay the graph.
            bad = [
                it
                for it in items
                if it not in gated and (it.get("graph_sampler_mode") != "graph" or it.get("graph_n_replay") != S - 1)
            ]
            if bad:
                problems.append(
                    f"{len(bad)}/{len(items)} inputs did not report sampler_mode=graph and n_replay={S - 1} "
                    f"(sampling_steps {S}, modes {sorted(map(str, modes_seen))}, replays {sorted(map(str, replays))})"
                )
        if env.get("BOLTZ_DIT_HOIST") and not env.get("BOLTZ_SAMPLER_ROLLOUT"):
            bad = [it for it in items if it not in gated and ((it.get("hoist_captured_with_cache") or 0) < 1 or (it.get("hoist_capture_stock_fallbacks") or 0) != 0)]
            if bad:
                problems.append(
                    f"{len(bad)}/{len(items)} inputs did not report captured_with_cache>=1 and "
                    "capture_stock_fallbacks=0 for dit_hoist"
                )
        elif env.get("BOLTZ_DIT_HOIST"):
            bad = [it for it in items if it not in gated and (it.get("hoist_capture_stock_fallbacks") or 0) != 0]
            if bad:
                problems.append(
                    f"{len(bad)}/{len(items)} inputs with capture_stock_fallbacks!=0 (DiT hoist "
                    "combined with graph sampling)"
                )
            sr = worker_log.get("sampler_report") or {}
            st = (sr.get("module") or {}).get("stats") or {}
            from . import settings as _settings

            S = int(sampling_steps if sampling_steps is not None else _settings.stock_defaults()["sampling_steps"])
            # Calls that fell back to upstream's sampler, e.g. because steering was on.
            n_scoped = sum(int(n) for k, n in (st.get("scope") or {}).items() if k != "above_max_tokens")
            n_in = len([it for it in items if it not in gated]) - n_scoped
            want_k = {"aligncap": "aligncap", "jacobi64": "device"}.get(env.get("BOLTZ_SAMPLER_ALIGN") or "", "torch")
            if env.get("BOLTZ_SAMPLER_ROLLOUT") == "graph" and n_in > 0 and st.get("kabsch") != want_k:
                problems.append(
                    f"sampling alignment: kabsch={st.get('kabsch')} but the mode's "
                    f"BOLTZ_SAMPLER_ALIGN={env.get('BOLTZ_SAMPLER_ALIGN') or '-'} expects {want_k} (the alignment "
                    "optimization is not in use)"
                )
            if (
                env.get("BOLTZ_SAMPLER_ROLLOUT") == "graph"
                and n_in > 0
                and (st.get("captures", 0) < n_in or st.get("replays", 0) < n_in * (S - 1))
            ):
                problems.append(
                    f"sampling graph: captures={st.get('captures', 0)} replays={st.get('replays', 0)} for {n_in} "
                    f"input(s) at {S} steps (expected >= {n_in} captures and {n_in * (S - 1)} replays, "
                    f"scope={st.get('scope')})"
                )
    ev["safe_nets"] = safe_net_findings(mode, worker_log, stdout_text)
    findings = bitcmp_findings(worker_log)
    if findings:
        ev["bitcmp"] = findings
        problems.extend(f"msa2 check: {x}" for x in findings)
    return ev, problems


def _expand_levers(spec: str) -> List[str]:
    """Split a BOLTZ_LEVERS value into trunk optimization names."""
    return [t.strip().lower() for t in spec.replace(";", ",").split(",") if t.strip()]


def rank_dir(kit_dir: str, rank: int) -> str:
    """Return the output directory for a nonzero rank."""
    return os.path.join(kit_dir, "ranks", f"rank{int(rank)}")


def worker_log_path(kit_dir: str, tag: str) -> str:
    return os.path.join(kit_dir, f"{tag}_worker_log.json")


def rank_batch(batch_json: str, rank: int) -> str:
    """Write a batch JSON for `rank` with its own output directory."""
    b = json.load(open(batch_json))
    b["out_dir"] = b["kit_dir"] = rank_dir(b["kit_dir"], rank)
    os.makedirs(b["out_dir"], exist_ok=True)
    path = (
        batch_json[:-5] + f".rank{int(rank)}.json" if batch_json.endswith(".json") else batch_json + f".rank{int(rank)}"
    )
    with open(path, "w") as fh:
        json.dump(b, fh, indent=1)
    return path


def rank_logs(batch_json: str, n_gpu: int) -> Dict[int, Optional[dict]]:
    """Read each rank's worker log, or None where unreadable."""
    b = json.load(open(batch_json))
    out = {0: read_worker_log(worker_log_path(b["kit_dir"], b["tag"]))}
    for r in range(1, int(n_gpu)):
        out[r] = read_worker_log(worker_log_path(rank_dir(b["kit_dir"], r), b["tag"]))
    return out


def run_worker(
    mode: str,
    workdir: str,
    batch_json: str,
    log_path: str,
    env: Optional[dict] = None,
    n_gpu: int = 1,
    settings_word: str = "defaults",
    num_workers: Optional[int] = None,
) -> int:
    """Run the worker, log its output to `log_path`, and return its exit code.

    With n_gpu > 1, start one process per rank. A failed rank stops the others.
    """
    P = int(n_gpu or 1)
    cmd = worker_command(batch_json, mode, P, settings_word, num_workers)
    env = dict(env or child_env(mode, n_gpu=P))
    from .worker_launch import CALLER_CWD_ENV, FIXES_ENV, WORKDIR_ENV

    env[FIXES_ENV] = "1" * (mode in ("fast", "big"))
    # Keep the caller's directory off sys.path.
    env.update({WORKDIR_ENV: os.path.dirname(os.path.abspath(batch_json)), "PYTHONSAFEPATH": "1"})
    env[CALLER_CWD_ENV] = os.getcwd()  # The worker changes to the caller's directory so relative input paths resolve.
    with open(log_path, "w") as lf:
        lf.write("$ " + " ".join(cmd) + (f"   # x{P} ranks (opt_core.mem.rowpair.launch)" if P > 1 else "") + "\n")
        lf.flush()
        from opt_core.mem.rowpair import launch as tp_launch

        if P == 1:  # The worker must not outlive this process, which holds the output directory's locks.
            return subprocess.run(
                cmd, cwd=workdir, env=env, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=tp_launch._pdeathsig
            ).returncode
        argv = {
            0: cmd,
            **{r: worker_command(rank_batch(batch_json, r), mode, P, settings_word, num_workers) for r in range(1, P)},
        }
        cwd = os.getcwd()
        try:
            os.chdir(workdir)
            recs = tp_launch.run_rank_processes(
                P,
                argv_of=lambda r: argv[r],
                mode=tp.family().MEMORY_MODE,
                env=env,
                log_dir=os.path.join(env[WORKDIR_ENV], "ranks"),
                isolate_devices=True,
                nccl_timeout_s=tp.COLLECTIVE_TIMEOUT_S,
                run_timeout_s=None,
                finish_grace_s=3600.0,  # Rank 0 can still be writing large outputs long after the other ranks exit.
                on_line=lambda ln: (lf.write(ln if ln.endswith("\n") else ln + "\n"), lf.flush()),
            )
        except tp_launch.RankFailed as e:
            lf.write(f"\n[boltz2-opt] RANK FAILED: {e}\n")
            rcs = [int(r.get("rc") or 0) for r in getattr(e, "records", []) or []]
            return next((rc for rc in rcs if rc not in (0, -9, -15)), 1)
        finally:
            os.chdir(cwd)
        if len(recs) != P:
            lf.write(
                "\n"
                f"[boltz2-opt] NOT ACTIVE: reason=n_gpu_mismatch requested={P} active={len(recs)}: the launcher "
                f"returned {len(recs)} rank records\n"
            )
            return 3
        return max((int(r.get("rc") or 0) for r in recs), default=0)


def output_files(out_dir: str, name: str, seed: int) -> List[str]:
    d = os.path.join(out_dir, "by_seed", name, f"s{seed}")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []
