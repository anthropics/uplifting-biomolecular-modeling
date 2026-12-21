"""Write and read `opt_manifest.json`, recording a run's settings, environment and results."""

from __future__ import annotations

import json
import os
import platform
import sys
from typing import Optional

from opt_core import manifest as core_manifest

from . import modes, stack

FILENAME = "opt_manifest.json"
SCHEMA = 1


def build(
    rep: Optional[dict],
    command: str,
    argv=None,
    exit_code=None,
    extra: Optional[dict] = None,
    designs: Optional[dict] = None,
) -> dict:
    rep = dict(rep or {})
    p = stack.pins()
    man = {
        "schema": SCHEMA,
        "package": "boltzgen_opt",
        "package_version": rep.get("package_version") or stack.package_version(),
        "core": core_manifest.core_block(),
        "mode": rep.get("mode"),
        "form": rep.get("form"),
        "active": bool(rep.get("active")),
        "levers_applied": rep.get("levers_applied"),
        "levers_fallback": rep.get("levers_fallback"),
        "fallback_reasons": rep.get("fallback_reasons"),
        "levers_unavailable": rep.get("levers_unavailable"),
        "partial": stack.partial_levers(rep),  # Optimizations that could not run.
        "designs": designs,  # Counts of designs and skipped batches.
        "switches": rep.get("switches"),
        "boltzgen": {"version": rep.get("boltzgen_version") or stack.boltzgen_version(), "pin": p["boltzgen_version"]},
        "gpu": rep.get("gpu"),
        "gpu_gate": rep.get("gpu_gate"),
        "stack_key": rep.get("stack_key"),
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "boltzgen_opt_env": os.environ.get(modes.ENV),
        "cache": os.environ.get(stack.ENV_CACHE),
        "python": platform.python_version(),
        "torch": rep.get("torch") or getattr(sys.modules.get("torch"), "__version__", None),
        "activation_report": rep,
    }
    if extra:
        man.update(extra)
    return man


def write(out_dir: str, rep: Optional[dict], **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FILENAME)
    man = build(rep, **kw)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
