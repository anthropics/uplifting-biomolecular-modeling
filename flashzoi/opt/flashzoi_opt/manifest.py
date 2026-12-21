"""Write and read opt_manifest.json, which records how a set of outputs was produced.

The file is written next to the outputs.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import sys

from . import stock_pred

SCHEMA = "flashzoi_opt.opt_manifest/1"
FILENAME = "opt_manifest.json"
DROP_KEYS = ("resolution",)  # In-memory objects that do not serialize to JSON.


def _torch_version():
    m = sys.modules.get("torch")
    return getattr(m, "__version__", None) if m is not None else None


def build(
    report: dict | None,
    *,
    command: str,
    argv=None,
    exit_code=None,
    settings: dict | None = None,
    det: dict | None = None,
    weights: list | None = None,
    items: dict | None = None,
    replicates: list | None = None,
    extra: dict | None = None,
) -> dict:
    rep = {k: v for k, v in (report or {}).items() if k not in DROP_KEYS}
    gpu = rep.get("gpu")
    man = {
        "schema": SCHEMA,
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "mode": rep.get("mode"),
        "active": bool(rep.get("active")),
        "components_applied": rep.get("components_applied") or [],
        "components_fallback": rep.get("components_fallback") or [],
        "components_unavailable": rep.get("components_unavailable") or [],
        "partial": bool(rep.get("partial")),
        "partial_detection": rep.get("partial_detection"),
        "reason": rep.get("reason"),
        "package_version": rep.get("package_version"),
        "gpu": gpu if isinstance(gpu, dict) else ({"name": gpu} if gpu else None),
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "python": platform.python_version(),
        "torch": _torch_version(),
        "flashzoi_opt_env": os.environ.get("FLASHZOI_OPT"),
        "stack_key": rep.get("stack_key"),
        "kit_arm": rep.get("kit_arm"),
        "device_class": rep.get("device_class"),
        "drift": list(rep.get("drift") or []),
        "pins": rep.get("pins"),
        "weights": weights,
        "settings": settings,
        "det": det,
        "items": items,
        "replicates": replicates,
        "activation_report": rep,
    }
    if extra:
        man.update(extra)
    return man


def write(out_dir: str, report: dict | None, **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FILENAME)
    man = build(report, **kw)
    tmp = f"{path}.{os.urandom(4).hex()}.tmp"  # Unique temp name, since several runs may share the directory.
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str, sort_keys=False)
        fh.write("\n")
    stock_pred.keep_manifest(out_dir)
    os.replace(tmp, path)
    return path


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
