"""Launch each mode's design run in an isolated subprocess with its own environment."""

from __future__ import annotations

import ctypes
import json
import os
import re
import signal
import site
import subprocess
import sys
import time
from importlib import metadata
from typing import Dict, List, Optional

from . import report as R
from .modes import (
    JIT_CACHE_VAR,
    JIT_DIR_VARS,
    JIT_LOCAL_ROOT_VAR,
    JIT_SHARED_ROOT_VAR,
    KIT_SWITCH,
    Mode,
    jit_cache_dirs,
    jit_cache_form,
    jit_cache_state,
    kit_paths,
)

PACKAGE_VARS = ("EF2INV_OPT",)
LEVERS_OFF_VAR = "MODEL_OPT_LEVERS_OFF"
# With --det >= 1, make every process compile the same Inductor kernels.
DET_PINS = {"TORCHINDUCTOR_SHAPE_PADDING": "0", "TORCHINDUCTOR_DETERMINISTIC": "1"}
# Expandable segments reduce fragmentation around CUDA graph pools.
KIT_ALLOCATOR = ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PASS_THROUGH_DATA = ("HF_HOME", "HF_HUB_OFFLINE", "ESMCFOLD_CCD_PATH", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
# Not passed to the subprocess, since they override HF_HOME and would load unverified weights.
OVER_HF_HOME = (
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "PYTORCH_TRANSFORMERS_CACHE",
    "PYTORCH_PRETRAINED_BERT_CACHE",
)


def arm_env(mode: Mode, prefixes: List[str], base: Optional[Dict[str, str]] = None, det: int = 0) -> Dict[str, str]:
    """Build the environment for one mode's subprocess."""
    base = dict(os.environ if base is None else base)
    env = {}
    for k, v in base.items():
        if k in PACKAGE_VARS or k in OVER_HF_HOME:
            continue
        if k in PASS_THROUGH_DATA:
            env[k] = v
            continue
        if any((k.startswith(p) if p.endswith("_") else k == p) for p in prefixes):
            continue
        env[k] = v
    env.pop(LEVERS_OFF_VAR, None)
    if mode.kit_switch:
        env[KIT_SWITCH] = mode.kit_switch
        if (base.get(LEVERS_OFF_VAR) or "").strip():
            env[LEVERS_OFF_VAR] = base[LEVERS_OFF_VAR].strip()
        # The tuning tables must be named before cuEquivariance is imported.
        if "cueq_tiles" not in env.get(LEVERS_OFF_VAR, "") and not any(k.startswith("CUEQ_TRITON_") for k in env):
            from opt_core.home import tree_home

            env["CUEQ_TRITON_CACHE_DIR"] = os.path.join(kit_paths(tree_home(__file__))["design_kit"], "cueq_tiles")
        for name in (KIT_ALLOCATOR[0], "PYTORCH_ALLOC_CONF"):
            if "cudaMallocAsync" in env.get(name, ""):
                del env[name]
                print(
                    f"[ef2inv-opt] NOTE {name} is ignored: it asks for cudaMallocAsync, and the kit "
                    "needs torch's own allocator",
                    file=sys.stderr,
                )
        name, setting = KIT_ALLOCATOR
        if env.setdefault(name, setting) == setting:  # PyTorch reads only `name` if both are set.
            for item in re.findall(r"\w+:(?:\[.*?\]|[^,]+)", env.get("PYTORCH_ALLOC_CONF", "").replace(" ", "")):
                if item.startswith(("per_process_memory_fraction", "garbage_collection_threshold")):
                    env[name] += f",{item}"
                elif item != setting:
                    print(
                        f"[ef2inv-opt] NOTE {item} in PYTORCH_ALLOC_CONF is ignored, because large designs could run "
                        f"out of memory. To use it anyway, put it in {name}",
                        file=sys.stderr,
                    )
    # Keep .pyc files out of the kit directories. The `-I` subprocess ignores this, but its children inherit it.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("HF_HUB_OFFLINE", "1")  # Run offline by default, as the configs do.
    if int(det or 0) >= 1:
        env.update(DET_PINS)
        if det_cache(base, det)["form"] == "per-box":
            env.update(jit_cache_dirs("per-box", local_root=base.get(JIT_LOCAL_ROOT_VAR)))
    return env


def isolation_flag() -> str:
    """Return Python's flag for a subprocess, which sees pip's per-user folder if the kit is installed only there."""
    found = metadata.distributions(name="ef2inv_opt", path=[site.getusersitepackages()])
    elsewhere = metadata.distributions(name="ef2inv_opt", path=site.getsitepackages())
    return "-EP" if site.ENABLE_USER_SITE and any(found) and not any(elsewhere) else "-I"


def env_words(env: Dict[str, str], det: int) -> str:
    pins = ",".join(f"{k}={env.get(k)}" for k in DET_PINS if int(det or 0) >= 1 and k in env) or "none"
    return f" det_pins={pins} allocator={env.get(KIT_ALLOCATOR[0]) or 'unset'}"


# PyTorch's default TORCHINDUCTOR_CACHE_DIR, which is treated as unset.
TORCH_DEFAULT_INDUCTOR_RE = re.compile(r"^/tmp/torchinductor_[^/]+/?$")


def launch_base(environ: Optional[Dict[str, str]] = None):
    """Copy the environment and, if only one shared JIT cache directory is set, fill in the other.

    Call before importing torch, which sets TORCHINDUCTOR_CACHE_DIR when it is unset.
    """
    base = dict(os.environ if environ is None else environ)
    notes = []
    read = {v: base.get(v) or None for v in JIT_DIR_VARS}
    eff = {
        v: (None if d is None or (v == "TORCHINDUCTOR_CACHE_DIR" and TORCH_DEFAULT_INDUCTOR_RE.match(d)) else d)
        for v, d in read.items()
    }
    have = [v for v, d in eff.items() if d]
    lack = [v for v, d in eff.items() if not d]
    shared_root = (base.get(JIT_SHARED_ROOT_VAR) or "").rstrip("/")
    if shared_root and len(have) == 1 and len(lack) == 1:
        sv, uv = have[0], lack[0]
        sd = eff[sv]
        root = shared_root + "/"
        if (sd.rstrip("/") + "/").startswith(root):
            key = sd[len(root) :].split("/")[0]
            if key:
                sibling = jit_cache_dirs("shared", key=key, shared_root=shared_root)[uv]
                base[uv] = sibling
                was = "unset" if read[uv] is None else f"= {read[uv]} (torch's default, = unset)"
                notes.append((f"{uv} {was}", f"keyed alongside {sv}={sd}: {uv}={sibling}"))
    return base, notes


def arm_jit_view(base: Dict[str, str], env: Dict[str, str]) -> Dict[str, str]:
    view = {k: v for k, v in base.items() if k not in JIT_DIR_VARS}
    view.update({v: env[v] for v in JIT_DIR_VARS if env.get(v)})
    return view


def det_cache(base: Dict[str, str], det: int) -> Dict[str, object]:
    switch = base.get(JIT_CACHE_VAR)
    if switch is not None:
        return {"form": jit_cache_form(switch), "explicit": True}
    if int(det or 0) >= 1:
        return {"form": "per-box", "explicit": False}
    return {"form": jit_cache_state(base)["form"], "explicit": False}


def argv_for(
    mode: Mode,
    model_opt: str,
    *,
    cookbook_stock: str,
    target_name: str,
    target_sequence: Optional[str] = None,
    binder_len: Optional[int],
    seed: int,
    out: str,
    target_hotspot_ids: Optional[List[str]] = None,
    det: int = 0,
    python: Optional[str] = None,
    chunk_size: object = "shipped",
    kernel_backend: object = "shipped",
    binder_name: Optional[str] = None,
    require_fast_env: int = 0,
    batch_size: int = 1,
    is_antibody: Optional[int] = None,
    epitope_contact_distance: float = 12.0,
    binder_sequence: Optional[str] = None,
    use_scaling_critics: int = 0,
    upstream_fix: Optional[List[str]] = None,
) -> List[str]:
    kp = kit_paths(model_opt)
    cookbook = cookbook_stock
    binder = ["--binder-len", str(int(binder_len))] if binder_len is not None else []
    if binder_name is not None:
        binder += ["--binder-name", str(binder_name)]
    elif binder_len is None and binder_sequence is None:
        binder += ["--binder-name", "minibinder"]  # Same as settings.STOCK_BINDER_NAME.
    argv = [
        python or sys.executable, isolation_flag(), "-m", "ef2inv_opt.stock_design",
        "--mode", mode.name, "--cookbook", cookbook,
        "--pins", os.path.join(model_opt, "stock", "PINS.json"), "--target-name", str(target_name),
        *(["--target-sequence", str(target_sequence)] if target_sequence is not None else []),
        *binder, "--seed", str(seed), "--out", out, "--det", str(det),
    ]
    if target_hotspot_ids:
        argv += ["--target-hotspot-ids", *[str(h) for h in target_hotspot_ids]]
    if mode.is_kit:
        argv += ["--kit-dir", kp["k_dir"]]
    if int(batch_size) != 1:
        argv += ["--batch-size", str(int(batch_size))]
    if is_antibody is not None:
        argv += ["--is-antibody", str(int(is_antibody))]
    if float(epitope_contact_distance) != 12.0:
        argv += ["--epitope-contact-distance", str(float(epitope_contact_distance))]
    if binder_sequence is not None:
        argv += ["--binder-sequence", str(binder_sequence)]
    if int(use_scaling_critics):
        argv += ["--use-scaling-critics", "1"]
    if int(require_fast_env or 0):
        argv += ["--require-fast-env", "1"]
    if chunk_size != "shipped":
        argv += ["--chunk-size", "none" if chunk_size is None else str(chunk_size)]
    if kernel_backend != "shipped":
        argv += ["--kernel-backend", "None" if kernel_backend is None else str(kernel_backend)]
    if upstream_fix:
        argv += ["--upstream-fix", ",".join(upstream_fix)]
    return argv


def run(argv: List[str], env: Dict[str, str], log_path: str, timeout_s: Optional[float] = None) -> dict:
    """Run argv, teeing its output to log_path."""
    t0 = time.time()
    with open(log_path, "ab") as logf:
        logf.write(("[ef2inv-opt launch] " + " ".join(argv) + "\n").encode())
        prctl = ctypes.CDLL(None).prctl
        # PR_SET_PDEATHSIG: kill the child if this process dies.
        p = subprocess.Popen(
            argv,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=lambda: prctl(1, signal.SIGKILL),
        )
        timed_out = False
        try:
            while True:
                line = p.stdout.readline()
                if not line:
                    break
                logf.write(line)
                logf.flush()
                R.show(line.decode(errors="replace"))
                if timeout_s and time.time() - t0 > timeout_s:
                    timed_out = True
                    os.killpg(p.pid, signal.SIGKILL)
                    break
            rc = p.wait()
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
    if timed_out:
        rc = 124
    return {"exit_code": rc, "wall_s": round(time.time() - t0, 3), "timed_out": timed_out, "argv": argv}
