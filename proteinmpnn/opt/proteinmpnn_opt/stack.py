"""Activate a ProteinMPNN mode after checking kit files, upstream pins and the GPU."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from opt_core import home as core_home

from . import ActivationError, __version__, core_gate
from . import modes, upstream

ENV_MODE = "PROTEINMPNN_OPT"
ENV_VARIANT = "PROTEINMPNN_VARIANT"
ENV_HOME = "PROTEINMPNN_OPT_HOME"
ENV_MPNN_DIR = "MPNN_DIR"
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
ENV_TARGET_GPU_MEM = "MODEL_OPT_TARGET_GPU_MEM_MIB"  # Expected GPU memory in MiB, as nvidia-smi reports it.
ENV_ALLOW_PARTIAL = "PROTEINMPNN_OPT_ALLOW_PARTIAL"  # Set to 1 to allow partial activation, like --allow-partial.
# This package's own variables, removed from subprocess environments.
PACKAGE_ENV: Tuple[str, ...] = (ENV_MODE, ENV_VARIANT, ENV_HOME, ENV_ALLOW_PARTIAL)
DATA_ENV: Tuple[str, ...] = (ENV_MPNN_DIR,)
# PYTHONSAFEPATH would stop upstream scripts from importing their sibling modules.
INTERPRETER_ENV: Tuple[str, ...] = ("PYTHONSAFEPATH",)

PINS = os.path.join("stock", "PINS.json")
CHECK_PINS = os.path.join("stock", "check_pins.py")

_STATE: Dict[str, object] = {"report": None, "launched": 0}


def tree_home() -> str:
    # Ignore MODEL_OPT if it points to another kit.
    ours = os.path.isdir(os.path.join(os.environ.get("MODEL_OPT", ""), "opt/forward/mpnn_exact_worker"))
    return core_home.tree_home(__file__, env_home=ENV_HOME, env_tree="MODEL_OPT" if ours else None)


def kit_home() -> str:
    return os.path.join(tree_home(), "opt", "forward")


def worker_dir() -> str:
    return os.path.join(kit_home(), modes.WORKER_DIR)


def parser_dir() -> str:
    return os.path.join(kit_home(), modes.PARSER_DIR)


def stock_dir() -> str:
    return os.path.join(tree_home(), "stock")


def mpnn_dir() -> Optional[str]:
    return os.environ.get(ENV_MPNN_DIR) or None


def pins() -> dict:
    with open(os.path.join(tree_home(), PINS), encoding="utf-8") as fh:
        return json.load(fh)


# Kit files that must exist before activation.
KIT_REQUIRED_FILES: Dict[str, Tuple[str, ...]] = {
    modes.PARSER_DIR: ("kit/fast_parse.py",),
    modes.WORKER_DIR: ("addon/mpnn_worker2.py",),
}


def check_kits() -> Tuple[int, List[str]]:
    """Return (n_present, missing) for the kit's required files."""
    bad: List[str] = []
    n_ok = 0
    for sub, rels in KIT_REQUIRED_FILES.items():
        for rel in rels:
            if os.path.exists(os.path.join(kit_home(), sub, rel)):
                n_ok += 1
            else:
                bad.append(f"{sub}/{rel}: missing")
    return n_ok, bad


def check_pins(variant: str, model_name: Optional[str] = None, weights_file: Optional[str] = None) -> dict:
    """Run stock/check_pins.py in an isolated subprocess and return its JSON result."""
    cmd = [sys.executable, "-I", os.path.join(tree_home(), CHECK_PINS), "--variant", variant, "--json", "--quiet"]
    if model_name:
        cmd += ["--model-name", str(model_name)]
    if weights_file:
        cmd += ["--weights-file", str(weights_file)]
    env = {k: v for k, v in os.environ.items() if k not in PACKAGE_ENV}
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        return {"pinned": False, "findings": [f"check_pins.py could not run: {e!r}"], "detail": {}}
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        return {
            "pinned": False,
            "findings": [f"check_pins.py failed with exit code {out.returncode}: {out.stderr.strip()[-400:]}"],
            "detail": {},
        }


def users_code(parser_too: bool = True) -> List[str]:
    """List edited upstream scripts and any Python startup files that may patch ProteinMPNN.

    Return an empty list if MPNN_DIR is not set.
    """
    return (
        upstream.edited_scripts(mpnn_dir(), os.path.join(stock_dir(), "src"), parser_too) + upstream.model_hooks()
        if mpnn_dir()
        else []
    )


def edited_run_script() -> str:
    return "".join(
        Path(path).read_text(errors="replace")
        for path in users_code(parser_too=False)
        if path.endswith("protein_mpnn_run.py")
    )


def commit8(detail: dict) -> Optional[str]:
    c = detail.get("head")
    return c[:8] if c else "unknown"


def gpu_info() -> Optional[dict]:
    """Return nvidia-smi details for the GPUs, or None if that fails or all are hidden."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    rows = [r.strip() for r in out.stdout.strip().splitlines() if r.strip()]
    name, mem, cc = [x.strip() for x in rows[0].split(",")][:3]
    name = " or ".join(dict.fromkeys(row.split(",")[0] for row in rows))
    sm = "sm_" + cc.replace(".", "") if cc else None
    try:
        mem_mib = int(float(mem))
    except ValueError:
        mem_mib = None
    return {"name": name, "mem_mib": mem_mib, "cc": cc or None, "sm": sm, "count": len(rows)}


def gpu_matches_target(
    gpu: Optional[dict], target: Optional[str], target_mem_mib: Optional[int] = None, tolerance: float = 0.01
) -> Optional[bool]:
    """Match the GPU name and, if given, memory size against the target.

    Return None without a target or a GPU.
    """
    if not target or not gpu:
        return None
    name_ok = target.replace("-", " ").lower() in (gpu.get("name") or "").replace("-", " ").lower()
    if not name_ok:
        return False
    if target_mem_mib:
        mem = gpu.get("mem_mib")
        if mem is None:
            return False
        return abs(int(mem) - int(target_mem_mib)) <= tolerance * int(target_mem_mib)
    return True


def target_gpu_mem_mib() -> Optional[int]:
    v = os.environ.get(ENV_TARGET_GPU_MEM)
    try:
        return int(v) if v else None
    except ValueError:
        return None


def stack_key(gpu: Optional[dict] = None) -> str:
    """Return a key for the torch version, CUDA build and GPU architecture.

    Raises PackageNotFoundError if torch isn't installed.
    """
    ver = md.version("torch")
    base, _, local = ver.partition("+")
    key = f"torch{base}" + (f"-{local}" if local else "")
    if gpu and gpu.get("cc"):
        key += "-sm" + gpu["cc"].replace(".", "")
    return key


def _refuse_late(what: str) -> None:
    if int(_STATE["launched"]) > 0:
        raise ActivationError(
            f"can't call {what} because this process has already started a design run. Start a new Python process"
        )


def allow_partial_env() -> bool:
    return os.environ.get(ENV_ALLOW_PARTIAL, "") == "1"


def activate(
    mode: Optional[str],
    variant: Optional[str],
    dry_run: bool = False,
    model_name: Optional[str] = None,
    opt_out: Optional[List[str]] = None,
    weights_file: Optional[str] = None,
    bb_batch: Optional[int] = None,
    allow_partial: Optional[bool] = None,
) -> dict:
    """Resolve the mode, run the checks and return the activation report.

    Raises ActivationError if a check fails. A dry run reports the failure in `reason` instead.
    """
    try:
        res = modes.resolve(mode, variant, opt_out=opt_out, bb_batch=bb_batch)
    except modes.ModeError as e:
        if dry_run:
            return {
                "active": False,
                "dry_run": True,
                "mode": mode,
                "variant": variant,
                "reason": str(e),
                "package_version": __version__,
            }
        raise ActivationError(str(e)) from e
    rep: dict = {
        "active": False,
        "dry_run": dry_run,
        "mode": res.mode,
        "variant": res.variant,
        "route": res.route,
        "line": modes.describe_line(res),
        "executable": res.executable,
        "flags": list(res.flags),
        "levers_applied": list(res.levers),
        "levers_fallback": [],
        "levers_unavailable": [],
        "partial": [],
        "allow_partial": allow_partial_env() if allow_partial is None else bool(allow_partial),
        "opted_out": list(res.opted_out),
        "bb_batch": res.bb_batch,
        "package_version": __version__,
        "weights": None,
        "applied": None,
        "reason": None,
        "tree_home": tree_home(),
    }
    reasons: List[str] = []
    core = core_gate()
    rep["opt_core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    if res.route != "stock":
        n_ok, bad = check_kits()
        rep["kits"] = {"n_files": n_ok + len(bad), "present": not bad, "bad": bad[:10]}
        if bad:
            reasons.append(
                f"the installation in {kit_home()} is incomplete ({', '.join(bad)}). Download this package again"
            )
    # Check upstream pins in every mode, since `off` runs the pinned checkout and `exact` aims to match its outputs.
    pc = check_pins(res.variant, model_name, weights_file)
    changed = users_code()
    rep["pins"] = dict(pc, pinned=pc.get("pinned") and not changed)
    if not pc.get("pinned"):
        reasons.append("setup check failed: " + "; ".join(pc.get("findings") or ["unknown"]))
    detail = pc.get("detail") or {}
    rep["weights"] = weights = detail.get("weights")
    if weights and weights["pinned"] and changed:
        weights.update(
            pinned=None,
            verdict="unchecked",
            line=(
                f"weights UNCHECKED: the changes in {changed[0]} may load a file other than {weights['file']} "
                f"(sha256={weights['sha256'][:12]})"
            ),
        )
    rep["proteinmpnn_version"] = commit8(detail)
    rep["mpnn_dir"] = mpnn_dir()
    gpu = gpu_info()
    rep["gpu"] = gpu
    rep["target_gpu"] = os.environ.get(ENV_TARGET_GPU)
    rep["target_gpu_mem_mib"] = target_gpu_mem_mib()
    rep["gpu_matches_target"] = gpu_matches_target(gpu, rep["target_gpu"], rep["target_gpu_mem_mib"])
    rep["stack_key"] = stack_key(gpu)
    if res.route == "worker":
        if gpu is None:
            rep["levers_unavailable"] = [l for l in res.levers if l in modes.NEED_A_GPU]
            rep["partial"] = list(rep["levers_unavailable"])
            if rep["partial"] and not rep["allow_partial"]:
                reasons.append(
                    f"{res.mode} mode needs a GPU, but none is visible. To design on the CPU, use --mode "
                    "off or add --allow-partial"
                )
        rep["probe"] = {
            "requested": res.hybrid_gemm,
            "verdict": "not requested" if not res.hybrid_gemm else "measured at launch",
        }
    else:
        rep["probe"] = {"requested": False, "verdict": "not applicable"}
    if reasons:
        rep["reason"] = "; ".join(reasons)
        if not dry_run:
            raise ActivationError(rep["reason"])
        return rep
    rep["active"] = not dry_run
    rep["applied"] = "armed" if not dry_run else None
    return rep


def enable(
    mode: Optional[str] = None,
    variant: Optional[str] = None,
    model_name: Optional[str] = None,
    opt_out: Optional[List[str]] = None,
    weights_file: Optional[str] = None,
    bb_batch: Optional[int] = None,
    allow_partial: Optional[bool] = None,
) -> dict:
    mode = modes.check_mode(mode if mode is not None else os.environ.get(ENV_MODE))
    variant = modes.check_variant(variant if variant is not None else os.environ.get(ENV_VARIANT))
    _refuse_late(f"enable({mode!r}, {variant!r})")
    prev = _STATE["report"]
    if isinstance(prev, dict) and prev.get("active"):
        if (prev["mode"], prev["variant"]) != (mode, variant) or bb_batch not in (None, prev.get("bb_batch")):
            raise ActivationError(
                f"can't call enable({mode!r}, {variant!r}) because {prev['mode']} mode (variant {prev['variant']}) is "
                "already active. Start a new Python process to use different settings"
            )
        if model_name is None:
            return prev
    rep = activate(
        mode,
        variant,
        dry_run=False,
        model_name=model_name,
        opt_out=opt_out,
        weights_file=weights_file,
        bb_batch=bb_batch,
        allow_partial=allow_partial,
    )
    _STATE["report"] = rep
    return rep


def status() -> dict:
    rep = _STATE["report"]
    if isinstance(rep, dict):
        return rep
    return {"active": False, "reason": "not activated: enable(mode, variant) has not been called in this process"}


def mark_launched(n: int = 1) -> None:
    _STATE["launched"] = int(_STATE["launched"]) + n
    rep = _STATE["report"]
    if isinstance(rep, dict):
        rep["applied"] = "launched"


def reset_for_tests() -> None:
    _STATE["report"] = None
    _STATE["launched"] = 0


def temp_root() -> Optional[str]:
    """Prefer the home directory if the temp directory is writable by other users and not sticky."""
    shared = 0 < os.stat(tempfile.gettempdir()).st_mode & 0o1022 < 0o1000
    return home if shared and os.access(home := os.path.expanduser("~"), os.W_OK) else None


def kit_env(base: Optional[dict] = None) -> dict:
    """Return the environment for a kit executable, without this package's variables."""
    env = {
        k: v
        for k, v in (base if base is not None else os.environ).items()
        if k not in PACKAGE_ENV and k not in INTERPRETER_ENV
    }
    if mpnn_dir():
        env[ENV_MPNN_DIR] = mpnn_dir()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def resolve_mode_and_variant(cli_mode: Optional[str], cli_variant: Optional[str]) -> Tuple[str, str]:
    """Return (mode, variant) from the command line or the environment.

    Raises ActivationError if the two disagree.
    """
    env_mode, env_var = os.environ.get(ENV_MODE), os.environ.get(ENV_VARIANT)
    if cli_mode and env_mode and cli_mode != env_mode:
        raise ActivationError(
            f"--mode {cli_mode} conflicts with {ENV_MODE}={env_mode} from the environment. Remove "
            f"--mode or unset {ENV_MODE}"
        )
    if cli_variant and env_var and cli_variant != env_var:
        raise ActivationError(
            f"--variant {cli_variant} conflicts with {ENV_VARIANT}={env_var} from the environment. Remove "
            f"--variant or unset {ENV_VARIANT}"
        )
    variant = modes.check_variant(cli_variant or env_var)
    return modes.check_mode(cli_mode or env_mode), variant
