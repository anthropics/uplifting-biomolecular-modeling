"""Resolve, check and enable an RFdiffusion optimization mode.

The optimizations run in a separate driver process, so `activate()` only checks and records the mode.
"""

from __future__ import annotations

import contextlib
import glob
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

from opt_core import gates as core_gates, instances as core_instances, jit_cache as core_jit_cache

from . import ActivationError, __version__
from . import report as _report, upstream_args
from ._core_gate import gate as core_gate
from .modes import DRIVER_FIXED, MODE_NAMES, ModeError, Resolution, default_mode, numerics, resolve, tf32_forced
from .registry import KIT_BASE, KIT_DIRS, LEVERS, PKG

ENV_MODE, ENV_HOME = "RFDIFFUSION1_OPT", "RFDIFFUSION1_OPT_HOME"
ENV_TREE = "MODEL_OPT"
ENV_RFD_ROOT, ENV_WEIGHTS = "RFD_ROOT", "WEIGHTS"
ENV_TRITON_CACHE, ENV_TARGET_GPU = "TRITON_CACHE_DIR", "MODEL_OPT_TARGET_GPU"
DRIVER_GPU_OVERRIDE = ("ALLOW_ANY_GPU", "1")
UPSTREAM_DIST = "rfdiffusion"
DGL_BACKEND = ("DGLBACKEND", "pytorch")
MODEL_MODULE, MODEL_CLASS = "rfdiffusion.RoseTTAFoldModel", "RoseTTAFoldModule"
KIT_LEVER_MODULES = ("rfd_fullgraph", "rfd_fastpath", "rfd_prep", "rfd_einsum", "rfd_layernorm")
# Removed from the driver's environment so they can't override the mode. `exact` keeps the TF32 variables.
DROP_ENV_PREFIXES = ("RFD_FG_", "RFD_PDBIO", "RFD_PREP", "RFD_SE3FAST", "RFD_TRITON_LN", "RFDIFFUSION1_")
DROP_ENV_NAMES = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
KEEP_ENV = (ENV_RFD_ROOT,)
UNVERIFIED = ".failed-check"  # Suffix of the empty file that install leaves beside a checkpoint that failed its check.
# (class, compute capability, min GiB, max GiB)
GPU_CLASSES: Tuple[Tuple[str, str, float, float], ...] = (
    ("H200", "9.0", 130.0, 200.0),
    ("H100NVL", "9.0", 90.0, 100.0),
    ("H100", "9.0", 75.0, 85.0),
    ("L40S", "8.9", 40.0, 50.0),
    ("A100", "8.0", 35.0, 90.0),
    ("A10", "8.6", 20.0, 30.0),
    ("B200", "10.0", 150.0, 300.0),
)
MAX_CC_OF_STACK = 9.0  # Highest compute capability with kernels in the pinned torch.
CC_NOTE_FMT = (
    "this GPU (compute capability {cc}) is newer than torch {torch} supports (up to sm_{sm}), so the run may fail."
)
# Launcher script that runs several workers on one GPU under CUDA MPS.
PACK_LAUNCHER = ("common", "mps_packing", "mps_workers.sh")
MPS_CONTROL = "nvidia-cuda-mps-control"

_STATE: Dict[str, object] = {"report": None, "weights": None}
ENABLED_SETTINGS: List[str] = []  # The overrides last given to enable().


def tree_root() -> str:
    """Return the rfdiffusion1/ directory."""
    for var in (ENV_HOME, ENV_TREE):
        v = os.environ.get(var)
        # Another kit's config may have set MODEL_OPT.
        if v and (var == ENV_HOME or os.path.isdir(os.path.join(v, "opt", "rfdiffusion1_opt"))):
            return os.path.abspath(v)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def kit_dir(kit: str) -> str:
    return os.path.join(tree_root(), *KIT_DIRS[kit].split("/"))


def pack_launcher() -> str:
    return os.path.join(os.path.dirname(os.path.realpath(tree_root())), *PACK_LAUNCHER)


def pins_path() -> str:
    return os.path.join(tree_root(), "stock", "PINS.json")


def pins() -> dict:
    return json.load(open(pins_path(), encoding="utf-8"))


def _check_pins_module():
    path = os.path.join(tree_root(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("rfdiffusion1_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rfd_root() -> Optional[str]:
    cp = _check_pins_module()
    root, _ = cp.find_root(None)
    return root


def weights_dir(typed: Optional[str] = None) -> Optional[str]:
    return typed or _STATE["weights"] or os.environ.get(ENV_WEIGHTS)


@contextlib.contextmanager
def mode_set_aside():
    """Temporarily clear the active mode so one call can use another mode."""
    report, _STATE["report"] = _STATE["report"], None
    try:
        yield
    finally:
        _STATE["report"] = report


def keep_weights(overrides) -> None:
    _STATE["weights"] = (
        upstream_args.parse([str(o) for o in overrides or []]).value("inference.model_directory_path")
        or _STATE["weights"]
    )


def hydra_path(weights: Optional[str]) -> Optional[str]:
    """Quote a weights path if needed so Hydra reads it verbatim."""
    if weights and os.path.isdir(weights) and not re.fullmatch(r"[\w./-]*/[\w./-]*", weights, re.ASCII):
        # In a quoted Hydra value, a backslash is special only before a quote.
        return "'" + re.sub(r"(\\+)(?='|\Z)", r"\1\1", weights).replace("'", r"\'") + "'"
    return weights


def check_pins(stack: bool = True, root: Optional[str] = None) -> Tuple[List[str], dict]:
    cp = _check_pins_module()
    p = pins()
    found, _ = cp.find_root(root)
    return cp.check(p, found, stack)


def pins_report(root: Optional[str] = None) -> dict:
    """Compare the checkout and installed library versions with stock/PINS.json, for reporting only."""
    try:
        bad, detail = check_pins(stack=True, root=root)
    except Exception as e:  # noqa: BLE001
        bad, detail = [f"could not check the installed versions: {e!r}"], {}
    p = {}
    try:
        p = pins()
    except Exception:  # noqa: BLE001
        pass
    up = (p.get("upstream") or {}).get(UPSTREAM_DIST) or {}
    head = (
        f"{_report.PREFIX} PINS upstream={up.get('repo')}@{str(up.get('commit') or '')[:8]} "
        f"stack={(p.get('pinned_stack') or {}).get('id')} pinned={not bad}"
    )
    return {
        "pinned": not bad,
        "findings": list(bad),
        "detail": detail,
        "lines": [head] + [f"{_report.PREFIX} PINS warning: {b}" for b in bad],
    }


def opt_home() -> str:
    return os.path.join(tree_root(), "opt")


dist_version = core_gates.dist_version


def upstream_version() -> Optional[str]:
    return dist_version(UPSTREAM_DIST)


def gpu_probe() -> dict:
    g = core_gates.nvidia_smi_probe()
    out = {"name": g.get("name"), "mem_gib": None, "cc": g.get("cc"), "sm": g.get("sm"), "source": None}
    if g.get("name"):
        out["source"] = g.get("probe")
        if g.get("memory_mib") is not None:
            out["mem_gib"] = round(float(g["memory_mib"]) / 1024.0, 1)
    else:
        out["error"] = str(g.get("probe") or "nvidia-smi found none")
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
    """Return the JIT cache key, e.g. torch2.4.0-cu121-sm90."""
    tv = dist_version("torch")
    if not tv:
        raise RuntimeError("could not name the compile cache, because torch is not installed")
    ver, _, local = tv.partition("+")
    cu = local[2:] if local.startswith("cu") else None
    if cu is None:  # PyPI torch wheels have no +cu tag, so use the CUDA runtime's version.
        rt = dist_version("nvidia-cuda-runtime-cu12") or dist_version("nvidia-cuda-runtime-cu11")
        if not rt:
            raise RuntimeError(f"could not name the compile cache, because the CUDA version of torch {tv} is unknown")
        cu = "".join(rt.split(".")[:2])
    g = gpu_probe() if gpu is None else gpu
    return core_jit_cache.key(version=ver, cuda=cu, cc=g.get("cc") or "NA")


def tools() -> dict:
    return {"python": sys.executable, "mps_control": shutil.which(MPS_CONTROL)}


def instance_check() -> dict:
    """Count upstream model instances alive in this process."""
    mod = sys.modules.get(MODEL_MODULE)
    if mod is None:
        return {"module_imported": False, "instances": 0}
    if getattr(mod, MODEL_CLASS, None) is None:
        return {"module_imported": True, "instances": 0, "class_missing": True}
    c = core_instances.instance_check(MODEL_MODULE, MODEL_CLASS)
    return {"module_imported": True, "instances": int(c["n"]), "method": c["method"]}


def kit_levers_applied() -> List[str]:
    """Return the optimization modules already applied in this process."""
    out = []
    for name in KIT_LEVER_MODULES:
        m = sys.modules.get(name)
        if m is None:
            continue
        try:
            st = m.stats() if callable(getattr(m, "stats", None)) else getattr(m, "STATS", None)
        except Exception:  # noqa: BLE001
            st = None
        applied = bool(getattr(m, "_APPLIED", None)) or (isinstance(st, dict) and any(bool(v) for v in st.values()))
        if applied:
            out.append(name)
    return out


def _mode_from_env(mode: Optional[str]) -> Optional[str]:
    if mode is not None and str(mode).strip():
        return str(mode).strip().lower()
    v = os.environ.get(ENV_MODE)
    return v.strip().lower() if v and v.strip() else None


def unless_shared(tmp: str) -> str:
    """Return `tmp`, or a writable home directory if `tmp` is world-writable and not sticky."""
    home = os.path.expanduser("~")
    return home if os.path.isdir(tmp) and os.stat(tmp).st_mode & 0o1002 == 0o0002 and os.access(home, os.W_OK) else tmp


def private_tmp(longest: int = sys.maxsize) -> str:
    """Return a temporary directory in which other users can't replace our files, preferring a short, local one."""
    folders = tempfile.gettempdir(), "/tmp", os.path.expanduser("~")
    safe = [d for d in folders if os.access(d, os.W_OK) and os.stat(d).st_mode & 0o1002 != 0o0002]
    return min(safe, key=lambda d: len(os.fsencode(d)) > longest, default=folders[0])


def child_environment(environ=None, keep=()) -> Tuple[Dict[str, str], List[str]]:
    environ = os.environ if environ is None else environ
    env, dropped = {}, []
    for k, v in environ.items():
        if (k.startswith(DROP_ENV_PREFIXES) and k not in KEEP_ENV) or (k in DROP_ENV_NAMES and k not in keep):
            dropped.append(k)
            continue
        env[k] = v
    return env, sorted(dropped)


def driver_environment(res: Resolution, gpu: dict, environ=None) -> Tuple[Dict[str, str], List[str]]:
    """Return the driver's environment and the names of dropped variables."""
    # `exact` keeps the TF32 variables because upstream obeys them.
    env, dropped = child_environment(environ, keep=DROP_ENV_NAMES if res.mode == "exact" else ())
    env.update(res.env)
    env.setdefault(*DGL_BACKEND)
    env["PYTHONSAFEPATH"] = "1"  # Keep the working directory off sys.path.
    if (tmp := private_tmp()) != tempfile.gettempdir():  # Triton builds code there.
        env["KIT_TMPDIR"] = tmp  # Leave TMPDIR alone, since the user's settings may read it.
    if res.mode == "fast" and "PYTORCH_CUDA_ALLOC_CONF" in env:  # Triton graph capture needs the native allocator.
        env["PYTORCH_CUDA_ALLOC_CONF"] = env["PYTORCH_CUDA_ALLOC_CONF"].replace("cudaMallocAsync", "native")
    if gpu.get("name") and "H100" not in str(gpu.get("name")):
        env[DRIVER_GPU_OVERRIDE[0]] = DRIVER_GPU_OVERRIDE[1]
    return env, sorted(dropped)


def driver_command(
    res: Resolution,
    cases_path: str,
    out_dir: str,
    tag: str,
    rfd: Optional[str] = None,
    weights: Optional[str] = None,
    python: Optional[str] = None,
    compose: Optional[List[str]] = None,
) -> List[str]:
    """Build the command that runs the kit driver for `res`."""
    chain = [os.path.join(kit_dir(kit), *rel.split("/")) for kit, rel in res.driver_chain]
    fixed = [o for o in res.settings.compose_overrides if o.split("=", 1)[0] in DRIVER_FIXED]
    carried = [o for o in res.settings.compose_overrides if o.split("=", 1)[0] not in DRIVER_FIXED] + list(
        compose or []
    )
    wrap = (
        ["-m", "rfdiffusion1_opt.driver_run"]
        + [x for o in fixed for x in ("--fixed", o)]
        + ["--cases", cases_path]
        + [x for o in carried for x in ("--compose", o)]
    )
    return (
        [python or sys.executable]
        + wrap
        + chain
        + ["--rfd-root", rfd or rfd_root() or "", "--weights", hydra_path(weights or weights_dir()) or "null"]
        + list(res.flags)
        + list(res.settings.driver_flags)
        + ["--cases", cases_path, "--out", out_dir, "--tag", tag]
    )


def _has_weights(rep: dict) -> bool:
    """Return whether a weights directory or checkpoint is set, or the checkout has `models/`."""
    root, checkpoint = (
        rep.get("rfd_root"),
        upstream_args.parse(rep.get("overrides") or []).value("inference.ckpt_override_path"),
    )
    return bool(
        rep.get("weights") or checkpoint not in (None, "null") or root and os.path.isdir(os.path.join(root, "models"))
    )


def _gate(res: Resolution, rep: dict, gpu: dict) -> List[str]:
    """Return any reasons the mode cannot run on this machine."""
    why = []
    rep.setdefault("notes", [])
    if res.mode == "exact" and tf32_forced():
        _report.emit(
            f"{_report.PREFIX} WARNING: "
            "NVIDIA_TF32_OVERRIDE or TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is 1. Like the original, exact mode then uses "
            "lower precision, for coordinates too, and E_einsum is off. Unset it for full precision."
        )
    if res.mode == "fast" and "cudaMallocAsync" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        rep["notes"].append("fast mode can't use cudaMallocAsync, so it uses PyTorch's default allocator.")
    for kit in list(
        dict.fromkeys([k for k, _rel in res.driver_chain] + [LEVERS[i].kit for i in res.levers if LEVERS[i].kit != PKG])
    ):
        if not os.path.isdir(kit_dir(kit)):
            why.append(f"{KIT_DIRS[kit]} is missing from {tree_root()}")
    needs_triton = [l for l in ("T2", "K2") if l in res.levers]
    if needs_triton and not (rep.get("stack") or {}).get("triton"):
        why.append("fast mode needs Triton, which is not installed. Use --mode exact")
    if not gpu.get("name"):
        why.append("no CUDA device visible (" + (gpu.get("error") or "nvidia-smi found none") + ")")
    elif gpu.get("cc") and float(gpu["cc"]) > MAX_CC_OF_STACK:
        rep["notes"].append(
            CC_NOTE_FMT.format(cc=gpu["cc"], torch=pins()["pinned_stack"]["torch"], sm=int(MAX_CC_OF_STACK * 10))
        )
    if not rep.get("rfd_root"):
        why.append("RFdiffusion not found. Set RFD_ROOT to its directory")
    if not _has_weights(rep):
        why.append("model weights not found. Set WEIGHTS to the directory that contains them")
    if res.served:
        if not os.path.isfile(pack_launcher()):
            why.append(f"--pack needs {pack_launcher()}, which is missing")
        if not rep["tools"].get("mps_control"):
            why.append(f"--pack needs {MPS_CONTROL}, which is not on PATH")
    return why


def activate(
    mode: Optional[str],
    overrides=None,
    *,
    dry_run: bool = False,
    strict: bool = False,
    trigger: Optional[str] = None,
    served: bool = False,
    det: bool = False,
) -> dict:
    """Resolve, check and, unless `dry_run`, enable `mode` for this process.

    Once a mode is enabled, switching to another mode or `served` value is rejected.
    """
    m = _mode_from_env(mode)
    if trigger is not None:
        return warn_at_trigger(m, trigger, strict)
    s = [str(o) for o in (overrides or [])]
    typed_weights = upstream_args.parse(s).value("inference.model_directory_path")
    prev = _STATE["report"]
    if prev is not None and prev.get("active") and not dry_run:
        if prev.get("mode") == (m or default_mode(served)) and bool(prev.get("served")) == bool(served):
            if (prev["weights"], prev["rfd_root"]) == (weights_dir(typed_weights), rfd_root()):
                return prev
        else:
            rep = dict(
                prev,
                active=False,
                reason=(
                    f"this process already activated mode '{prev.get('mode')}' "
                    f"{'with' if prev.get('served') else 'without'} --pack. Start a new process "
                    "to change either setting"
                ),
            )
            return _finish(rep, strict, dry_run)
    defaulted = m is None
    if defaulted:
        m = default_mode(served)
    rep = {
        "active": False,
        "dry_run": bool(dry_run),
        "mode": m,
        "mode_defaulted": defaulted,
        "overrides": list(s),
        "package_version": __version__,
        "trigger": trigger,
        "rfdiffusion_version": upstream_version(),
        "gpu": None,
        "stack": None,
        "tools": tools(),
        "tree": tree_root(),
        "rfd_root": rfd_root(),
        "weights": weights_dir(typed_weights),
        "det": int(bool(det)),
        "reason": None,
        "core": None,
        "served": bool(served),
        "pack_launcher": pack_launcher() if served else None,
    }
    core = core_gate(__file__, tag=_report.TAG)
    rep["core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    try:
        res = resolve(m, s, served=served, det=det)
    except ModeError as e:
        rep["reason"] = str(e)
        return _finish(rep, strict, dry_run)
    rep.update(numerics=numerics(res.mode, levers=res.levers))
    rep.update(
        mode=res.mode,
        tier=res.tier,
        attach=res.attach,
        levers_planned=list(res.levers),
        env=dict(res.env),
        flags=list(res.flags),
        driver_chain=[f"{KIT_DIRS[k]}/{r}" for k, r in res.driver_chain],
        line=res.line,
        overrides=list(res.settings.stock_overrides),
        served=bool(res.served),
        compose=list(res.settings.compose_overrides) if res.attach == "driver" else [],
        levers_applied=[],
        levers_fallback=[],
        levers_unavailable=[],
        partial=False,
    )
    folder = (rep["weights"] or os.path.join(rep["rfd_root"] or "", "models")).strip("'\"")
    chosen = (upstream_args.parse(s).value("inference.ckpt_override_path") or "").strip("'\"")
    for mark in [chosen + UNVERIFIED] if os.path.isfile(chosen) else glob.glob(f"{glob.escape(folder)}/*{UNVERIFIED}"):
        if os.path.exists(name := mark.removesuffix(UNVERIFIED)) and os.path.isfile(mark) and not os.path.getsize(mark):
            _report.emit(f"{_report.PREFIX} WARNING: {name} failed install's check. If you trust it, delete {mark}.")
    gpu = gpu_probe()
    gpu["class"] = gpu_class(gpu)
    gpu["key"] = kernel_key(gpu)
    rep["gpu"] = gpu
    sor = pins().get("pinned_stack", {})
    rep["stack"] = {
        "torch": dist_version("torch"),
        "dgl": dist_version("dgl"),
        "triton": dist_version("triton"),
        "pinned": all(
            (dist_version(n) or "").split("+")[0] == str(sor.get(n, "")).split("+")[0] for n in ("torch", "dgl")
        ),
        "id": sor.get("id"),
    }
    target = os.environ.get(ENV_TARGET_GPU)
    if target and gpu.get("class") and target.upper() != gpu["class"].upper():
        rep["target_gpu_mismatch"] = f"{ENV_TARGET_GPU}={target} but this GPU is {gpu['class']}"
    if res.attach == "stock-cli":
        why = []
        if not rep.get("rfd_root"):
            why.append("RFdiffusion not found. Set RFD_ROOT to its directory")
        if not _has_weights(rep):
            why.append("model weights not found. Set WEIGHTS to the directory that contains them")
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
                f"this process has already created {ic['instances']} {MODEL_CLASS} model(s). Call enable() first"
            )
        applied = kit_levers_applied()
        if applied:
            late.append("this process has already applied these optimizations: " + ", ".join(applied))
    rep["would_refuse"] = why
    rep["driver_gate_override"] = (
        dict([DRIVER_GPU_OVERRIDE]) if (gpu.get("name") and "H100" not in str(gpu["name"])) else {}
    )
    if why or late:
        rep["reason"] = "; ".join(late + why)
        return _finish(rep, strict, dry_run)
    if not dry_run:
        rep["active"] = True
        env, dropped = driver_environment(res, gpu)
        rep["env_dropped"] = dropped
    return _finish(rep, strict, dry_run)


def warn_at_trigger(mode: Optional[str], trigger: str, strict: bool = True) -> dict:
    """Warn that a mode requested by the import hook has no effect."""
    from . import schedules
    from ._autoload import ENV, FACT

    reason = FACT.format(mode=mode, trigger=trigger, env=ENV)
    rep = {
        "active": False,
        "dry_run": False,
        "mode": mode,
        "trigger": trigger,
        "attach": "stock-cli",
        "package_version": __version__,
        "reason": reason,
    }
    # Don't let scripts load a world-writable schedule cache.
    for package in getattr(sys.modules.get(trigger), "__path__", ()):
        cache = os.path.join(os.path.dirname(os.path.realpath(package)), "schedules")
        if strict and schedules.open_to_all(cache):
            reason = (
                f"the script was stopped because {cache} is writable by all users, so its pickle files aren't safe to "
                "load. Use 'rfdiffusion1-opt design', which avoids them."
            )
            _report.emit(_report.not_active_line(reason))
            raise ActivationError(reason)
    _report.emit(f"{_report.PREFIX} WARNING: {reason}")
    return rep


def _finish(rep: dict, strict: bool, dry_run: bool) -> dict:
    # A rejected activation doesn't replace an active mode.
    if not dry_run and (rep.get("active") or not status().get("active")):
        _STATE["report"] = rep
    for note in rep.get("notes") or []:
        _report.emit(_report.note_line(note))
    if rep.get("active") and not dry_run:
        rep["proven"] = False  # Report PLAN until the mode is confirmed to have run.
        # Show the plan prominently if the GPU or library versions are unexpected.
        unusual = rep.get("target_gpu_mismatch") or (rep.get("stack") or {}).get("pinned") is False
        (_report.emit if unusual else _report.detail)(_report.activation_line(rep, word="PLAN"))
    else:
        _report.emit(_report.activation_line(rep))
    if strict and not rep.get("active") and not dry_run:
        raise ActivationError(rep.get("reason") or "not active")
    return rep


def confirm_active(evidence: str) -> bool:
    """Print the ACTIVE line once, when the mode is first confirmed to have run."""
    rep = _STATE.get("report")
    if not rep or not rep.get("active") or rep.get("proven"):
        return False
    rep["proven"] = True
    rep["proven_by"] = evidence
    _report.emit(_report.activation_line(rep))
    return True


def status() -> dict:
    rep = _STATE["report"]
    return rep if rep is not None else {"active": False, "reason": "enable() has not run in this process"}


def record_pass(evidence: dict) -> Optional[dict]:
    """Update the active report with the optimizations a driver pass applied."""
    rep = _STATE["report"]
    if rep is None or not rep.get("active"):
        return None
    applied = sorted(set(rep.get("levers_applied", [])) | set(evidence.get("applied", [])))
    rep["levers_applied"] = applied
    rep["levers_unavailable"] = sorted(set(rep.get("levers_unavailable", [])) | set(evidence.get("missing", [])))
    rep["partial"] = bool(rep.get("partial")) or bool(evidence.get("missing")) or bool(evidence.get("forbidden"))
    return rep


def reset_for_tests() -> None:
    _STATE.update(report=None, weights=None)
    ENABLED_SETTINGS.clear()
