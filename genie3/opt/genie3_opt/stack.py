"""Resolve, check and enable a Genie 3 mode, and report the result.

The optimizations run in the kit's driver process, so enabling a mode here only checks this machine
and records the mode.
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from typing import Dict, List, Optional, Tuple

from . import ActivationError, __version__
from . import _core
from . import report as _report
from .modes import (
    DEFAULT_MODE,
    MODE_NAMES,
    ModeError,
    Resolution,
    batch_size,
    effective,
    precision_of,
    resolve,
    trimul_of,
)
from .registry import KIT, KIT_DIRS, PACKAGE

ENV_MODE, ENV_HOME = "GENIE3_OPT", "GENIE3_OPT_HOME"
ENV_TREE = "MODEL_OPT"  # Set by run.sh to this model's directory.
ENV_CALLER_DIR = "GENIE3_OPT_CALLER_DIR"  # Directory that `genie3 generate` was run from.
# Upstream checkout, and the directory holding the checkpoint and config.yaml.
ENV_ROOT, ENV_WEIGHTS = "GENIE3_ROOT", "GENIE3_WEIGHTS"
ENV_TRITON_CACHE, ENV_TARGET_GPU = "TRITON_CACHE_DIR", "MODEL_OPT_TARGET_GPU"
UPSTREAM_DIST = "genie3"
MODEL_MODULE, MODEL_CLASS = "genie3.generation.model.implementation.base", "Denoiser"
KIT_PATCH_MODULE = "g3fast_patches"  # Kit module that patches upstream, detected by kit_levers_applied().
PAIR_MODULE, GEO_MODULE = "genie3.generation.model.embedder.pair.v1", "genie3.generation.utils.geo_utils"
# Variables removed from the driver's environment so they can't override the mode, e.g. by enabling TF32.
DROP_ENV_PREFIXES = ("GENIE3_OPT", "TORCH_ALLOW_TF32_")
DROP_ENV_NAMES = ("NVIDIA_TF32_OVERRIDE",)
KEEP_ENV = (ENV_ROOT, ENV_WEIGHTS)  # Exempt from DROP_ENV_PREFIXES.
# (name, compute capability, min GiB, max GiB)
GPU_CLASSES: Tuple[Tuple[str, str, float, float], ...] = (
    ("H200", "9.0", 130.0, 200.0),
    ("H100NVL", "9.0", 90.0, 100.0),
    ("H100", "9.0", 75.0, 85.0),
    ("L40S", "8.9", 40.0, 50.0),
    ("A100", "8.0", 35.0, 90.0),
    ("A10", "8.6", 20.0, 30.0),
    ("B200", "10.0", 150.0, 300.0),
)
MAX_CC_OF_STACK = 9.0  # The pinned torch wheels include kernels up to sm_90.
WEIGHT_FILES = ("checkpoints/step=600000.ckpt", "config.yaml")  # Relative to GENIE3_WEIGHTS.
# Upstream config keys that name the two weight files.
WEIGHT_KEYS = (("generation", "base", "checkpoint"), ("generation", "base", "config"))

_STATE: Dict[str, object] = {"report": None}
ACTIVATING = threading.Lock()


def absolute(*parts) -> str:
    """Join a path and make it absolute.

    Use realpath when the path has '..', since abspath collapses 'link/..' incorrectly.
    """
    path = os.path.join(*parts)
    return os.path.realpath(path) if ".." in path.split(os.sep) else os.path.abspath(path)


def tree_root() -> str:
    """Return the genie3/ directory from the environment, else from this package's location."""
    for var in (ENV_HOME, ENV_TREE):
        v = os.environ.get(var)
        # MODEL_OPT may point to another kit's directory.
        if v and (var == ENV_HOME or os.path.isdir(os.path.join(v, "opt", "genie3_opt"))):
            return absolute(v)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def kit_dir(kit: str = KIT) -> str:
    return os.path.join(tree_root(), *KIT_DIRS[kit].split("/"))


def kit_file(rel: str, kit: str = KIT) -> str:
    return os.path.join(kit_dir(kit), *rel.split("/"))


def chain_file(kit: str, rel: str) -> str:
    """Return the path of a driver file in a kit or in this package."""
    if kit == PACKAGE:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), *rel.split("/"))
    return kit_file(rel, kit)


def pins_path() -> str:
    return os.path.join(tree_root(), "stock", "PINS.json")


def pins() -> dict:
    return json.load(open(pins_path(), encoding="utf-8"))


def _check_pins_module():
    path = os.path.join(tree_root(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("genie3_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def genie3_root() -> Optional[str]:
    """Return the upstream checkout: GENIE3_ROOT, else pip's editable install location."""
    cp = _check_pins_module()
    root, _ = cp.find_root(None)
    return root


def genie3_root_env() -> Optional[str]:
    v = os.environ.get(ENV_ROOT)
    return absolute(v) if v else None


def weights_dir() -> Optional[str]:
    """Return GENIE3_WEIGHTS, else the checkout's pretrained/v1 if it has the checkpoint."""
    w = os.environ.get(ENV_WEIGHTS)
    if w:
        # Make the path absolute, since the child process may run in another directory.
        return w if os.path.isabs(w) else os.path.join(os.getcwd(), w)
    root = genie3_root()
    if root and os.path.isfile(os.path.join(root, "pretrained", "v1", *WEIGHT_FILES[0].split("/"))):
        return os.path.join(root, "pretrained", "v1")
    return None


def loader_edited(rep: dict) -> bool:
    return "src/genie3/config/loader.py" in rep["pins"].get("detail", {}).get("checkout", {}).get("files_differ", ())


def left_to_edited_loader(rep: dict) -> List[bool]:
    """Return, for each weight file, whether an edited config/loader.py may set its path."""
    if any(rep["weights_named"]):
        return [loader_edited(rep) and not named for named in rep["weights_named"]]
    if os.environ.get(ENV_WEIGHTS) or not loader_edited(rep):
        return [False, False]
    with open(os.path.join(rep["genie3_root"], "src/genie3/config/loader.py"), errors="replace") as loader:
        code = "".join(line.partition("#")[0] for line in loader).replace("'", '"')
    return [any(f'"pretrained/v1/{name}"' not in code for name in WEIGHT_FILES)] * 2


def weights_gate(rep: dict) -> List[str]:
    """Record weight file hashes on the report and return errors for missing files.

    Hashes that differ from the pinned ones are not errors.
    """
    from .manifest import weights_record

    if any(unknown := left_to_edited_loader(rep)):
        rep.update(weights=None, weights_paths=[None if unknown[k] else rep["weights_paths"][k] for k in (0, 1)])
    rec = weights_record(rep.get("weights"), paths=rep.get("weights_paths"), refresh=bool(rep.get("dry_run")))
    rep["weights_pinned"] = rec["pinned"]
    rep["weights_files"] = {
        os.path.basename(rel): ({"sha256": f["sha256"], "pinned": f["pinned"]} if "sha256" in f else {"missing": True})
        for rel, f in rec["files"].items()
    }
    rep["weights_lines"] = rec["lines"]
    if rec["missing"]:
        advice = (
            "Check generation.base in the config"
            if rep.get("weights_paths")
            else f"Run 'bash run.sh install --weights DIR' and set {ENV_WEIGHTS}=DIR/pretrained/v1"
        )
        return [f"Weights not found: {', '.join(rec['missing'])}. {advice}"]
    return []


def check_pins(stack: bool = True, root: Optional[str] = None) -> Tuple[List[str], dict]:
    cp = _check_pins_module()
    p = pins()
    found, _ = cp.find_root(root)
    return cp.check(p, found, stack)


def dist_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def upstream_version() -> Optional[str]:
    return dist_version(UPSTREAM_DIST)


def stock_exe(python: Optional[str] = None) -> Optional[str]:
    """Find upstream's `genie3` console script next to the interpreter, else on PATH."""
    cand = os.path.join(os.path.dirname(os.path.abspath(python or sys.executable)), "genie3")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    return shutil.which("genie3")


def gpu_probe() -> dict:
    """Query the first GPU with nvidia-smi, without importing torch."""
    out = {"name": None, "mem_gib": None, "cc": None, "sm": None, "source": None}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            r = subprocess.run(
                [smi, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            line = (r.stdout or "").strip().splitlines()
            if r.returncode == 0 and line:
                name, mem, cc = [x.strip() for x in line[0].split(",")[:3]]
                out.update(name=name, cc=str(float(cc)), sm="sm" + cc.replace(".", ""), source="nvidia-smi")
                # Set last, since nvidia-smi may report a non-numeric memory value.
                out["mem_gib"] = round(float(mem) / 1024.0, 1)
        except Exception:  # noqa: BLE001
            pass
    return out


def gpu_class(gpu: dict) -> Optional[str]:
    cc, mem = gpu.get("cc"), gpu.get("mem_gib")
    if cc is None or mem is None:
        return None
    for cls, c, lo, hi in GPU_CLASSES:
        if cc == c and lo <= float(mem) < hi:
            return cls
    return None


def kernel_key(gpu: dict) -> Optional[str]:
    tv = dist_version("triton")
    if not gpu.get("cc") or not tv:
        return None
    return f"{gpu['cc']}|{'.'.join(tv.split('.')[:2])}"


def jit_cache_key(gpu: Optional[dict] = None) -> str:
    """Return the JIT cache key, e.g. torch2.7.1-cu126-sm90, without importing torch."""
    _core.ensure_importable()
    from opt_core.jit_cache import key

    tv = dist_version("torch") or "unknown:PackageNotFoundError"
    ver, _, local = tv.partition("+")
    cu = local[2:] if local.startswith("cu") else None
    if cu is None:  # PyPI torch wheels have no local tag, so use the CUDA runtime's version.
        rt = dist_version("nvidia-cuda-runtime-cu12") or dist_version("nvidia-cuda-runtime-cu11")
        cu = "".join(rt.split(".")[:2]) if rt else "unknown:no-cuda-runtime"
    g = gpu_probe() if gpu is None else gpu
    cc = (
        g.get("cc")
        or ((g.get("sm") or "")[2:] if str(g.get("sm") or "").startswith("sm") else None)
        or "unknown:no-gpu"
    )
    return key(version=ver, cuda=cu, cc=cc)


def tools(python: Optional[str] = None) -> dict:
    return {"genie3": stock_exe(python), "python": python or sys.executable, "nvidia-smi": shutil.which("nvidia-smi")}


def instance_check() -> dict:
    """Count live upstream Denoiser instances in this process."""
    mod = sys.modules.get(MODEL_MODULE)
    if mod is None:
        return {"module_imported": False, "instances": 0}
    cls = getattr(mod, MODEL_CLASS, None)
    if cls is None:
        return {"module_imported": True, "instances": 0, "class_missing": True}
    n = sum(1 for o in gc.get_objects() if isinstance(o, cls))
    return {"module_imported": True, "instances": n}


def kit_levers_applied() -> List[str]:
    """List the kit patches already applied in this process."""
    out = []
    pair = sys.modules.get(PAIR_MODULE)
    cls = getattr(pair, "V1PairFeatureNet", None) if pair is not None else None
    if cls is not None and getattr(cls, "_g3fast_patched", False):
        out.append(f"{PAIR_MODULE}.V1PairFeatureNet._g3fast_patched")
    geo = sys.modules.get(GEO_MODULE)
    fn = getattr(geo, "batched_gather", None) if geo is not None else None
    if fn is not None and getattr(fn, "__module__", "") == KIT_PATCH_MODULE:
        out.append(f"{GEO_MODULE}.batched_gather<-{KIT_PATCH_MODULE}")
    return out


def mode_from_env(mode: Optional[str]) -> Optional[str]:
    if mode is not None and str(mode).strip():
        return str(mode).strip().lower()
    v = os.environ.get(ENV_MODE)
    return v.strip().lower() if v and v.strip() else None


def child_environment(environ=None) -> Tuple[Dict[str, str], List[str]]:
    """Return the filtered environment and the names of the removed variables."""
    environ = os.environ if environ is None else environ
    env, dropped = {}, []
    for k, v in environ.items():
        if (k.startswith(DROP_ENV_PREFIXES) and k not in KEEP_ENV) or k in DROP_ENV_NAMES:
            dropped.append(k)
            continue
        env[k] = v
    return env, sorted(dropped)


def driver_environment(environ=None) -> Tuple[Dict[str, str], List[str]]:
    return child_environment(environ)


def driver_command(
    res: Resolution,
    request_path: str,
    out_dir: str,
    timings_json: Optional[str] = None,
    python: Optional[str] = None,
    verbose: bool = False,
    shard: Optional[Tuple[int, int]] = None,
) -> List[str]:
    """Build the driver's command line.

    `shard` is (shard_id, num_shards).
    """
    chain = [chain_file(kit, rel) for kit, rel in res.driver]
    cmd = [python or sys.executable] + chain + ["--config", request_path, "--outdir", out_dir] + list(res.flags)
    if timings_json:
        cmd += ["--timings", timings_json]
    if verbose:
        cmd += ["--verbose"]
    if shard is not None and int(shard[1]) > 1:
        cmd += ["--shard-id", str(int(shard[0])), "--num-shards", str(int(shard[1]))]
    return cmd


def triton_fault(capability) -> Optional[str]:
    """Return why Triton can't run here, or None."""
    from opt_core.oom import is_oom

    if capability < (7, 0):
        return "this GPU is too old for Triton"
    try:
        import triton

        triton.runtime.driver.active.get_current_target()
    except Exception as error:
        if is_oom(error):
            raise
        cause = (
            f"{error.cmd[0]} failed; see design.log"
            if hasattr(error, "cmd")
            else str(error).strip().partition("\n")[0][:200]
        )
        return f"Triton couldn't run ({cause}). Check for a C compiler, Python's headers and a writable cache"
    return None


def lever_notes(res: Resolution, gpu: dict) -> List[str]:
    """Return notes on the fused TriangleMultiplication kernel for this GPU."""
    from .modes import TRIMUL_LEVER

    if TRIMUL_LEVER not in res.levers or not gpu.get("cc"):
        return []
    if gpu["cc"].startswith(("5.", "6.", "7.")):
        return [
            "On this GPU, fast mode runs without the fused triangle multiplication (L7), so --mode exact may be faster."
        ]
    from . import trimul

    if trimul.cell_row(gpu["cc"]):
        return []
    return [
        f"The fused triangle multiplication isn't tuned for this GPU (compute capability {gpu['cc']}). "
        "If it can't run with default settings, fast mode will warn and run as exact."
    ]


def hardware_notes(gpu: dict) -> List[str]:
    """Return a note if the GPU is newer than the pinned torch wheels support."""
    notes = []
    if gpu.get("cc") and float(gpu["cc"]) > MAX_CC_OF_STACK:
        torch_pinned = (pins().get("pinned_stack") or {}).get("torch")
        notes.append(
            f"This GPU (compute capability {gpu['cc']}) is newer than torch {torch_pinned} supports (up to "
            f"{MAX_CC_OF_STACK}). The kernels have not been tested on it."
        )
    return notes


def _gate(res: Resolution, rep: dict, gpu: dict) -> List[str]:
    """Return reasons this machine cannot run the kit's driver, or an empty list."""
    why = []
    for kit, rel in res.driver:
        if kit == PACKAGE:
            if not os.path.isfile(chain_file(kit, rel)):
                why.append(f"File not found: {PACKAGE}/{rel}. Restore it from the repository")
        elif not os.path.isdir(kit_dir(kit)):
            why.append(f"Directory not found: {KIT_DIRS[kit]} in {tree_root()}. Restore it from the repository")
    if not gpu.get("name"):
        why.append("No NVIDIA GPU found. Check that nvidia-smi lists one")
    if not rep.get("genie3_root"):
        why.append(f"Genie 3 source directory not found. Set {ENV_ROOT} to its path")
    why += weights_gate(rep)
    return why


def activate(
    mode: Optional[str],
    *,
    dry_run: bool = False,
    strict: bool = False,
    trigger: Optional[str] = None,
    python: Optional[str] = None,
    batch: Optional[int] = None,
    weights_paths: Optional[Tuple[str, str]] = None,
    weights_named=(False, False),
) -> dict:
    """Check `mode`, enable it unless `dry_run` is set, and return the report.

    Once a mode is active, enabling it again returns its report, and enabling another mode replaces it.
    With `strict`, raise ActivationError if enabling fails.
    """
    m = mode_from_env(mode)
    if trigger == "enable()" and not dry_run and mode:
        _STATE["enabled"] = m
    prev = _STATE["report"]
    if prev is not None and prev.get("active") and not dry_run:
        if prev.get("mode") == m or m is None:
            res = effective(prev["mode"], batch)
            rep = dict(
                prev,
                weights=weights_dir(),
                weights_paths=weights_paths,
                weights_named=weights_named,
                flags=list(res.flags),
                batch_size=batch_size(res),
                line=res.line,
            )
            if why := weights_gate(rep):
                return _finish(dict(rep, active=False, would_refuse=why, reason="; ".join(why)), strict, dry_run)
            # Ignore `weights_lines`, which change once checksums are cached.
            if dict(rep, weights_lines=prev["weights_lines"]) == prev:
                return prev
            prev.update(rep)
            return _finish(prev, strict, dry_run)
    defaulted = m is None
    if defaulted:
        m = DEFAULT_MODE
    rep = {
        "active": False,
        "dry_run": bool(dry_run),
        "mode": m,
        "mode_defaulted": defaulted,
        "package_version": __version__,
        "trigger": trigger,
        "genie3_version": upstream_version(),
        "gpu": None,
        "stack": None,
        "pins": {},
        "tools": tools(python),
        "tree": tree_root(),
        "genie3_root": None,
        "weights": weights_dir(),
        "weights_paths": weights_paths,
        "weights_named": weights_named,
        "opt_core": None,
        "reason": None,
        "notes": [],
    }
    try:
        res = effective(m, batch)
    except ModeError as e:
        rep["reason"] = str(e)
        return _finish(rep, strict, dry_run)
    core = _core.core_gate()
    rep["opt_core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    rep.update(
        tier=res.tier,
        attach=res.attach,
        levers_planned=list(res.levers),
        flags=list(res.flags),
        batch_size=batch_size(res),
        precision=precision_of(res),
        trimul=trimul_of(res),
        driver=[f"{KIT_DIRS.get(k, 'opt/' + k)}/{r}" for k, r in res.driver],
        line=res.line,
        # Filled in from the driver's results by record_pass, except `levers_fallback`.
        levers_applied=[],
        levers_fallback=[],
        levers_unavailable=[],
        partial=False,
    )
    try:
        bad, detail = check_pins(stack=(res.attach == "driver"))
        rep["pins"] = {"bad": bad, "detail": detail}
        rep["genie3_root"] = (detail.get("checkout") or {}).get("root")
    except Exception as e:  # noqa: BLE001
        rep["pins"] = {"bad": [f"Couldn't check the Genie 3 installation: {e!r}"], "detail": {}}
        rep["genie3_root"] = genie3_root_env()
    gpu = gpu_probe()
    gpu["class"] = gpu_class(gpu)
    gpu["key"] = kernel_key(gpu)
    rep["gpu"] = gpu
    rep["notes"] = hardware_notes(gpu) + list(rep["pins"].get("bad") or []) + lever_notes(res, gpu)
    sor = pins().get("pinned_stack", {})
    rep["stack"] = {
        "torch": dist_version("torch"),
        "lightning": dist_version("lightning"),
        "triton": dist_version("triton"),
        "numpy": dist_version("numpy"),
        "pinned": all(
            (dist_version(n) or "").split("+")[0] == str(sor.get(n, "")).split("+")[0]
            for n in ("torch", "lightning", "numpy")
        ),
        "id": sor.get("id"),
    }
    target = os.environ.get(ENV_TARGET_GPU)
    if target and gpu.get("class") and target.upper() != gpu["class"].upper():
        rep["target_gpu_mismatch"] = f"{ENV_TARGET_GPU}={target} but the GPU found is {gpu['class']}"
    if res.attach == "stock-cli":
        why = []
        if not rep.get("genie3_root"):
            why.append(f"Genie 3 source directory not found. Set {ENV_ROOT} to its path")
        if not rep["tools"].get("genie3"):
            why.append("The genie3 command was not found. Activate the environment where Genie 3 is installed")
        why += weights_gate(rep)
        rep["would_refuse"] = why
        if why:
            rep["reason"] = "; ".join(why)
        else:
            rep["active"] = not dry_run
        return _finish(rep, strict, dry_run)
    why = _gate(res, rep, gpu)
    late = []
    if not dry_run:
        ic = instance_check()
        if ic.get("instances"):
            late.append(
                f"{ic['instances']} Genie 3 model(s) already exist in this process. Call "
                "genie3_opt.enable() before creating one"
            )
        applied = kit_levers_applied()
        if applied:
            late.append(
                f"Genie 3 is already patched in this process ({', '.join(applied)}). Start a new Python process"
            )
    rep["would_refuse"] = why
    if why or late:
        rep["reason"] = "; ".join(late + why)
        return _finish(rep, strict, dry_run)
    if not dry_run:
        rep["active"] = True
        _env, dropped = driver_environment()
        rep["env_dropped"] = dropped
    return _finish(rep, strict, dry_run)


def _finish(rep: dict, strict: bool, dry_run: bool) -> dict:
    if not dry_run:
        _STATE["report"] = rep
    for line in rep.get("weights_lines") or []:
        _report.emit(f"{_report.PREFIX} {line}")
    for note in rep.get("notes") or []:
        _report.emit(_report.note_line(note))
    if (torch := dist_version("torch")) and not torch.startswith("2.7."):
        _report.emit(
            f"{_report.PREFIX} WARNING: torch {torch} is installed, but Genie 3 requires 2.7.1. Differences in "
            "torch.linalg.eigh between versions may lower design quality in every mode. Install torch 2.7.1."
        )
    _report.emit(_report.activation_line(rep))
    if strict and not rep.get("active") and not dry_run:
        raise ActivationError(rep.get("reason") or "not active")
    return rep


def enabled_mode() -> Optional[str]:
    """Return the mode last passed to enable()."""
    return _STATE.get("enabled")


def status() -> dict:
    rep = _STATE["report"]
    return rep if rep is not None else {"active": False, "reason": "enable() has not run in this process"}


def record_pass(evidence: dict) -> Optional[dict]:
    """Merge the driver's optimization results into the active report.

    Return None if no mode is active.
    """
    rep = _STATE["report"]
    if rep is None or not rep.get("active"):
        return None
    applied = registry_order(set(rep.get("levers_applied", [])) | set(evidence.get("applied", [])))
    rep["levers_applied"] = applied
    rep["levers_unavailable"] = registry_order(
        set(rep.get("levers_unavailable", [])) | set(evidence.get("missing", []))
    )
    rep["levers_declined"] = registry_order(set(rep.get("levers_declined", [])) | set(evidence.get("declined") or ()))
    rep["partial"] = bool(rep.get("partial")) or bool(evidence.get("missing")) or bool(evidence.get("forbidden"))
    return rep


def registry_order(ids) -> List[str]:
    """Sort optimization ids in registry order, with unknown ids last."""
    from .registry import LEVERS

    rank = {lid: i for i, lid in enumerate(LEVERS)}
    return sorted(ids, key=lambda lid: (rank.get(lid, len(rank)), lid))


def reset_for_tests() -> None:
    _STATE.update(report=None, enabled=None)
