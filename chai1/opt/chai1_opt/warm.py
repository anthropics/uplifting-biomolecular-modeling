"""Warm up a mode by running one short prediction through `pred` in a subprocess.

With `--crops`, fold one synthetic protein per crop size instead, to fill the kernel caches.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional

from . import report as _report, settings, stack

PUBLIC_INPUT_RELPATH = os.path.join("tests", "public_inputs", "1BRS_1to1.fasta")
WARM_FOLD = {"num_diffn_samples": 1, "low_memory": False}

CROPS = (256, 384, 512, 768, 1024, 1536, 2048)  # Crop sizes from chai_lab 0.6.1 AVAILABLE_MODEL_SIZES.
# Same shapes as a real fold, but with few diffusion steps and recycles.
CACHE_FOLD = {"num_diffn_timesteps": 2, "num_trunk_recycles": 1, "use_esm_embeddings": False, "low_memory": False}
CROP_MARGIN = 16
ACTIVE_LINE = re.compile(re.escape(_report.PREFIX) + " (ACTIVE |Running with --mode (?!off))")


def parse_crops(word: Optional[str]) -> tuple:
    """Parse `--crops` into a tuple of crop sizes."""
    if not word:
        return ()
    if word.strip().lower() == "all":
        return CROPS
    out = []
    for w in word.replace(" ", "").split(","):
        if not w:
            continue
        n = int(w)
        if n not in CROPS:
            raise ValueError(f"--crops: {n} is not one of chai-lab's model sizes {CROPS}")
        if n not in out:
            out.append(n)
    return tuple(out)


def crop_inputs(dirpath: str, crops) -> str:
    """Write one poly-alanine FASTA per crop and return the items JSON path."""
    import json

    os.makedirs(dirpath, exist_ok=True)
    items = []
    for c in crops:
        fa = os.path.join(dirpath, f"warm_crop{c}.fasta")
        with open(fa, "w", encoding="utf-8") as f:
            f.write(f">protein|name=warm-crop{c}\n" + "A" * (int(c) - CROP_MARGIN) + "\n")
        items.append({"fasta": fa, "seeds": [0]})
    path = os.path.join(dirpath, "warm_crops.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"items": items}, f, indent=1)
    return path


def public_input() -> str:
    p = os.path.join(stack.kit_home(), PUBLIC_INPUT_RELPATH)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"bundled test input not found: {p}")
    return p


def pred_command(
    mode: str, *, input_path: str, out_dir: str, tag: str, det_level: int, seeds: str = "0", fold: Optional[dict] = None
) -> list:
    from . import settings

    return (
        [sys.executable, "-m", "chai1_opt", "pred", "--mode", mode]
        + settings.fold_flags(WARM_FOLD if fold is None else fold)
        + [
            "--input", input_path, "--seeds", str(seeds), "--out_dir", out_dir, "--tag", tag,
            "--det", str(int(det_level)),
        ]
    )


def run(
    mode: str, *, det_level: int = 0, log_path: Optional[str] = None, echo: bool = True, keep: bool = False, crops=()
) -> dict:
    tmp = tempfile.mkdtemp(prefix="chai1_opt_warm_")
    out_dir = os.path.join(tmp, "out")
    log_path = log_path or os.path.join(tmp, "warm.log")
    crops = tuple(crops or ())
    if crops:
        cmd = pred_command(
            mode,
            input_path=crop_inputs(os.path.join(tmp, "inputs"), crops),
            out_dir=out_dir,
            tag="warm",
            det_level=det_level,
            seeds="0",
            fold=CACHE_FOLD,
        )
    else:
        cmd = pred_command(mode, input_path=public_input(), out_dir=out_dir, tag="warm", det_level=det_level, seeds="0")
    phases = {}
    t0 = time.time()
    activation = None
    ready = None
    lines = []
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for ln in p.stdout:
            lines.append(ln)
            log.write(ln)
            log.flush()
            if echo and (keep or " Results are in " not in ln):
                sys.stderr.write(ln)
                sys.stderr.flush()
            if ACTIVE_LINE.search(ln) or (_report.PREFIX + " NOT ACTIVE") in ln or "WARNING: the kit failed" in ln:
                activation = ln.strip()
            if " ready route=" in ln:
                ready = ln.strip()
            if " FORWARD item=" in ln and "warm_crop" in ln and "forward_s=" in ln:
                m = re.search(r"warm_crop(\d+)\b.*?forward_s=([\d.]+)", ln)
                if m:
                    phases[int(m.group(1))] = float(m.group(2))
        rc = p.wait()
    wall = time.time() - t0
    n_cif = len(glob.glob(os.path.join(out_dir, "warm", "*", "seed_0", "pred.model_idx_*.cif")))
    partial = " PARTIAL " in (activation or "")  # A partial activation counts as a failed warm-up.
    want = len(crops) if crops else 1
    res = {
        "status": "PASS"
        if (rc == 0 and n_cif >= want and not partial and (mode == "off" or ACTIVE_LINE.search(activation or "")))
        else "FAIL",
        "mode": mode,
        "fold": dict(CACHE_FOLD if crops else WARM_FOLD),
        "det": int(det_level),
        "activation": activation,
        "ready": ready,
        "exit_code": rc,
        "wall_s": round(wall, 1),
        "log": log_path,
        "predictions": n_cif,
        "command": cmd,
        "crops": {c: phases.get(c) for c in crops},
    }
    if rc == 3:
        res["reason"] = (
            f"pred could not enable the optimizations (exit code 3): {activation or 'no NOT ACTIVE line captured'}"
        )
    elif partial:
        res["reason"] = f"partial activation: {activation}"
    elif rc != 0:
        res["reason"] = f"pred exited {rc}"
    elif n_cif == 0:
        res["reason"] = "no prediction written"
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        res["out_dir"] = out_dir
    return res


def summary_line(res: dict) -> str:
    crops = res.get("crops") or {}
    cw = (
        (" crops=" + ",".join(f"{c}:{('%.0fs' % t) if t is not None else '?'}" for c, t in crops.items()))
        if any(crops.values())
        else ""
    )
    return (
        f"{_report.PREFIX} WARM {res.get('status')} mode={res.get('mode')} predictions={res.get('predictions')} "
        f"rc={res.get('exit_code')} wall={res.get('wall_s')}s{cw} log={res.get('log')}"
        + (f" reason={res['reason']}" if res.get("reason") else "")
    )
