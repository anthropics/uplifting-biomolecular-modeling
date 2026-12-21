"""Write and read opt_manifest.json, the run record saved with `design` and `warm` outputs."""

from __future__ import annotations

import datetime as _dt
import json
import os
import platform
from typing import Optional

from opt_core import gates as core_gates, manifest as core_manifest

from . import __version__, det, stack
from .inputs import own_name

FILENAME = "opt_manifest.json"
SCHEMA = "proteinmpnn_opt/opt_manifest/1"
EXCLUDED_REPORT_KEYS = ("tree_home",)


def build(
    report: Optional[dict],
    command: str,
    argv: Optional[list] = None,
    exit_code: Optional[int] = None,
    stock_args: Optional[list] = None,
    inputs: Optional[dict] = None,
    outputs: Optional[dict] = None,
    kit: Optional[dict] = None,
    stock: Optional[dict] = None,
    wall_s: Optional[float] = None,
    extra: Optional[dict] = None,
) -> dict:
    rep = {k: v for k, v in (report or {}).items() if k not in EXCLUDED_REPORT_KEYS}
    pins = rep.get("pins") or {}
    man = {
        "schema": SCHEMA,
        "written_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "wall_s": round(wall_s, 3) if wall_s is not None else None,
        "mode": rep.get("mode"),
        "variant": rep.get("variant"),
        "route": rep.get("route"),
        "line": rep.get("line"),
        "active": bool(rep.get("active")),
        "applied": rep.get("applied"),
        "levers_applied": list(rep.get("levers_applied") or []),
        "levers_fallback": list(rep.get("levers_fallback") or []),
        "levers_unavailable": list(rep.get("levers_unavailable") or []),
        "levers_unobserved": list(rep.get("levers_unobserved") or []),  # Requested but not reported by the worker.
        "partial": list(rep.get("partial") or []),  # Requested but not applied, excluding those in `gated`.
        "allow_partial": bool(rep.get("allow_partial")),
        "partial_detection": rep.get("partial_detection"),
        "opted_out": rep.get("opted_out") or [],
        "refused": rep.get("refused") or [],
        "gated": rep.get("gated") or {},  # Optimizations rejected by the worker's startup check.
        "bb_batch": rep.get("bb_batch"),
        "probe": rep.get("probe"),
        "reason": rep.get("reason"),
        "gpu": rep.get("gpu"),
        "target_gpu": rep.get("target_gpu"),
        "gpu_matches_target": rep.get("gpu_matches_target"),
        "stack_key": rep.get("stack_key"),
        "proteinmpnn_version": rep.get("proteinmpnn_version"),
        "package_version": rep.get("package_version") or __version__,
        "core": core_manifest.core_block(),  # Version and location of the imported opt_core.
        "det": det.describe(),
        # `detail.weights` records the loaded weights file and its check result.
        "pins": {
            "pinned": pins.get("pinned"),
            "detail": pins.get("detail"),
            "findings": pins.get("findings"),
            "notes": pins.get("notes"),
        },
        "kits": rep.get("kits"),
        "stock_args": list(stock_args) if stock_args is not None else None,
        "inputs": inputs,
        "outputs": outputs,
        "kit": kit,
        "stock": stock,
        "env": {
            stack.ENV_MODE: os.environ.get(stack.ENV_MODE),
            stack.ENV_VARIANT: os.environ.get(stack.ENV_VARIANT),
            stack.ENV_ALLOW_PARTIAL: os.environ.get(stack.ENV_ALLOW_PARTIAL),
            stack.ENV_MPNN_DIR: os.environ.get(stack.ENV_MPNN_DIR),
        },
        "python": platform.python_version(),
        "torch": core_gates.dist_version("torch"),
        "numpy": core_gates.dist_version("numpy"),
        "activation_report": rep,
    }
    if extra:
        man.update(extra)
    return man


def write(out_dir: str, report: Optional[dict], **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FILENAME)
    man = build(report, **kw)
    tmp = own_name(path)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
