"""Build and initialize the RFdiffusion3 model once in a subprocess without running a design.

Mode `off` runs with optimization variables removed and fails if rfd3 is patched. In other modes, a
missing `RFD3_HOIST` optimization is reported as a partial activation.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

from . import modes, registry, stack
from .report import PREFIX, TAG
from .stock_design import PREFIX as STOCK_PREFIX

ACTIVATION_RX = f"{PREFIX} ACTIVE "
APPLIED_RX = f"{PREFIX} APPLIED "
APPLIED_NONE_RX = f"{PREFIX} APPLIED none"
NOT_ACTIVE_RX = f"{PREFIX} NOT ACTIVE"
STOCK_RX = f"{STOCK_PREFIX} STOCK "
NOT_STOCK_RX = f"{STOCK_PREFIX} NOT STOCK"
INIT_RX = f"[{TAG} warm] init "  # Must match the init line that CHILD prints.

CHILD = r'''
import sys, time, os
mode = sys.argv[1]; ckpt = sys.argv[2]
import rfdiffusion3_opt
from rfdiffusion3_opt._autoload import EXIT_NOT_ACTIVE, TAG  # This does not import opt_core, whose version enable() checks first.
try:
    rep = rfdiffusion3_opt.enable(mode, strict=True, hook=False)
except rfdiffusion3_opt.ActivationError:
    sys.exit(EXIT_NOT_ACTIVE)
if mode == "off":  # Check the environment before importing upstream.
    from rfdiffusion3_opt import stock_design
    proof = stock_design.env_proof(core_allowed=stock_design.GATE_CORE_MODULES)
    for note in stock_design.pins_note_lines(proof):
        stock_design.emit(note)
    if not proof["ok"]:
        stock_design.emit(stock_design.not_stock_line(proof))
        sys.exit(stock_design.EXIT_NOT_STOCK)
    stock_design.emit(stock_design.stock_line(proof))
t0 = time.time()
from rfd3.engine import RFD3InferenceEngine, RFD3InferenceConfig
from rfdiffusion3_opt import stack
cfg = RFD3InferenceConfig(ckpt_path=ckpt, diffusion_batch_size=1, skip_existing=False, seed=None, verbose=False, compile_model=False)
engine = RFD3InferenceEngine(**cfg)
engine.initialize()  # This builds the model.
try:
    import torch
    torch.cuda.synchronize()
except Exception:
    pass
stack.report_applied()  # Must follow initialize().
print("[%s warm] init %.1f s ckpt=%s" % (TAG, time.time() - t0, engine.ckpt_path), flush=True)
'''


def child_env(mode: str) -> dict:
    """Return the subprocess environment without `RFDIFFUSION3_OPT`.

    Mode `off` also removes the kit's optimization variables.
    """
    env = stack.stock_python_env() if mode == "off" else dict(os.environ)
    env.pop("RFDIFFUSION3_OPT", None)
    env["MODEL_OPT_VERBOSE"] = "1"  # run() parses the status lines that the subprocess prints.
    return env


def run(mode: str, ckpt: str, *, python: Optional[str] = None, allow_partial: bool = False) -> dict:
    if not ckpt or not os.path.isfile(ckpt):
        return {
            "status": "FAIL",
            "mode": mode,
            "error": "CheckpointMissing",
            "reason": f"checkpoint not found: {ckpt!r} (set RFD3_CKPT or pass --ckpt)",
            "exit_code": None,
        }
    python = python or sys.executable
    descriptor, log_path = tempfile.mkstemp(prefix="rfd3_warm_", suffix=".log")
    env = child_env(mode)
    cmd = [python, "-P", "-c", CHILD, mode, registry.absolute(ckpt)]
    t0 = time.time()
    with open(descriptor, "w+", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        proc.wait()
        log.seek(0)
        lines = log.read().splitlines()
    wall = time.time() - t0
    activation = next((l for l in lines if l.startswith(ACTIVATION_RX) or l.startswith(NOT_ACTIVE_RX)), None)
    stock_proof = next((l for l in lines if l.startswith(STOCK_RX) or l.startswith(NOT_STOCK_RX)), None)
    applied = next((l for l in lines if l.startswith(APPLIED_RX)), None)
    init_line = next((l for l in lines if l.startswith(INIT_RX)), None)
    init_s = float(init_line.split()[3]) if init_line else None
    ran = proc.returncode == 0 and init_line is not None
    partial, partial_reason = [], None
    if mode == "off":
        ok = (
            ran
            and stock_proof is not None
            and stock_proof.startswith(STOCK_RX)
            and applied is not None
            and applied.startswith(APPLIED_NONE_RX)
        )
    else:
        ok = ran and applied is not None and "RFD3_HOIST=True" in applied
        if ran and not ok:  # The model was built without the hoist optimization, so activation is partial.
            partial = [modes.KIT_SWITCH]  # Optimizations other than the hoist are not checked here.
            partial_reason = (
                f"{modes.KIT_HOIST_MODULE} was never imported"
                if applied is None or applied.startswith(APPLIED_NONE_RX)
                else f"{modes.KIT_SWITCH} was turned off after {mode} mode was enabled"
            )
    res = {
        "status": "PASS" if ok or (ran and partial) else "FAIL",
        "mode": mode,
        "activation": activation,
        "stock_proof": stock_proof,
        "applied": applied,
        "exit_code": proc.returncode,
        "wall_s": round(wall, 1),
        "init_s": init_s,
        "log": log_path,
        "command": cmd[:2] + ["<child>", mode, ckpt],
        "python": python,
        "partial": partial,
        "partial_reason": partial_reason,
        "allow_partial": bool(allow_partial),
    }
    if proc.returncode == 3 and activation and activation.startswith(NOT_ACTIVE_RX) and mode != "off":
        res["error"], res["reason"] = "NotActive", activation[len(PREFIX) + 1 :]
    elif proc.returncode == 3 and stock_proof and stock_proof.startswith(NOT_STOCK_RX):
        res["error"], res["reason"] = "NotStock", stock_proof[len(STOCK_PREFIX) + 1 :]
    elif proc.returncode != 0:
        res["reason"] = f"loading the model failed with exit code {proc.returncode}. See {log_path}"
    elif init_line is None:
        res["reason"] = "the model didn't finish loading"
    elif not ok and mode == "off":
        res["reason"] = (
            "couldn't confirm that RFdiffusion3 is unpatched"
            if not (stock_proof or "").startswith(STOCK_RX)
            else (
                "the kit's patches were loaded. Set RFDIFFUSION3_STOCK_PYTHON to a Python that has "
                "an unpatched RFdiffusion3"
            )
        )
    elif partial:
        res["reason"] = partial_reason
    return res


def summary_line(res: dict) -> str:
    return (
        f"{PREFIX} WARM {res.get('status')} mode={res.get('mode')} init={res.get('init_s')}s "
        f"rc={res.get('exit_code')} wall={res.get('wall_s')}s log={res.get('log')}"
        + (f" error={res['error']}" if res.get("error") else "")
        + (f" reason={res['reason']}" if res.get("reason") else "")
    )
