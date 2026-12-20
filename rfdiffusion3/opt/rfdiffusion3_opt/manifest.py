"""Record a run's mode, versions, checkpoint and outputs in opt_manifest.json."""

from __future__ import annotations

import contextlib
import datetime as _dt
import glob
import json
import os
import platform
import sys
from typing import Dict, List, Optional, Tuple

from . import registry

# Re-exported for callers of this module.
from .registry import CACHE_ENV, checkpoint_sha256, digest_cache_path  # noqa: F401

SCHEMA = "rfdiffusion3_opt.manifest/3"
FILENAME = "opt_manifest.json"
EXCLUDED_REPORT_KEYS = ("resolution",)
OUTPUT_GLOBS = ("*.cif.gz", "*.json")
NOT_OUTPUTS = (FILENAME,)  # The manifest itself is not a design output.
# Report keys copied to the manifest's top level.
LEVER_KEYS = ("levers_applied", "levers_fallback", "levers_unavailable", "partial", "partial_reason", "allow_partial")
# Defaults for reports that lack these keys.
_LEVER_DEFAULTS = {"partial": False, "partial_reason": None, "allow_partial": False}


def _dist_version(name: str) -> Optional[str]:
    from opt_core.gates import dist_version

    return dist_version(name)


def package_version() -> Optional[str]:
    v = _dist_version("rfdiffusion3_opt") or _dist_version("rfdiffusion3-opt")
    if v:
        return v
    pkg = sys.modules.get("rfdiffusion3_opt")
    return getattr(pkg, "__version__", None) if pkg is not None else None


def upstream_versions() -> dict:
    return {
        "rc-foundry": _dist_version("rc-foundry"),
        "torch": _dist_version("torch"),
        "triton": _dist_version("triton"),
        "atomworks": _dist_version("atomworks"),
        "biotite": _dist_version("biotite"),
        "lightning": _dist_version("lightning"),
        "numpy": _dist_version("numpy"),
        "hydra-core": _dist_version("hydra-core"),
    }


def _core_block() -> dict:
    """Return the version record of the imported opt_core."""
    from opt_core.manifest import core_block

    return core_block()


def checkpoint_info(path: Optional[str], pins: Optional[dict] = None, hash_it: bool = True) -> Optional[dict]:
    if not path:
        return None
    if os.path.isfile(path) and (why := registry.unsteady(path)):
        return {"path": path, "exists": True, "unchecked": f"the path {why}"}
    info: Dict[str, object] = {"path": registry.absolute(path), "exists": os.path.isfile(path)}
    if info["exists"]:
        info["bytes"] = os.path.getsize(path)
        if hash_it:
            info["sha256"], info["sha256_source"] = checkpoint_sha256(path)
    if pins:
        want = pins.get("checkpoint", {})
        info["pinned_sha256"] = want.get("sha256")
        info["source_filename"] = want.get("source_filename")
        if info.get("sha256"):
            info["is_pinned_checkpoint"] = info["sha256"] == want.get("sha256")
    return info


def spec_info(spec: Optional[str]) -> Optional[dict]:
    """Describe the `inputs=` value, adding its path and size when it names a file."""
    if not spec:
        return None
    info: Dict[str, object] = {"value": spec, "is_file": os.path.isfile(spec)}
    if info["is_file"]:
        info["path"], info["bytes"] = os.path.abspath(spec), os.path.getsize(spec)
    return info


def output_listing(out_dir: str) -> List[dict]:
    files = []
    for pat in OUTPUT_GLOBS:
        for p in sorted(glob.glob(os.path.join(glob.escape(out_dir), pat))):
            if os.path.basename(p) in NOT_OUTPUTS:
                continue
            with contextlib.suppress(FileNotFoundError):  # Another process may have removed the file.
                files.append(
                    {"file": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": registry.sha256_of(p)}
                )
    return files


def build(
    report: Optional[dict],
    *,
    settings: Optional[dict] = None,
    command: Optional[List[str]] = None,
    argv: Optional[List[str]] = None,
    exit_code: Optional[int] = None,
    checkpoint: Optional[str] = None,
    spec: Optional[str] = None,
    out_dir: Optional[str] = None,
    pins: Optional[dict] = None,
    stock_env_proof: Optional[dict] = None,
    extra: Optional[dict] = None,
    hash_checkpoint: bool = True,
    kernels: Optional[dict] = None,
) -> dict:
    rep = {k: v for k, v in (report or {}).items() if k not in EXCLUDED_REPORT_KEYS}
    man = {
        "schema": SCHEMA,
        "written_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "mode": rep.get("mode"),
        "active": rep.get("active"),
        "env_delta": rep.get("env"),
        **{k: rep.get(k, _LEVER_DEFAULTS.get(k, [])) for k in LEVER_KEYS},
        "interpreter": rep.get("interpreter"),
        "kit": rep.get("kit"),
        "kit_version": rep.get("kit_version"),
        "core": _safe(_core_block),
        "package_version": rep.get("package_version") or package_version(),
        "upstream": upstream_versions(),
        "pins": rep.get("pins"),
        "gpu": rep.get("gpu"),
        "checkpoint": checkpoint_info(checkpoint, pins, hash_checkpoint),
        "spec": spec_info(spec),
        "settings": settings,
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "outputs": output_listing(out_dir) if out_dir else None,
        "stock_env_proof": stock_env_proof,
        "kernels": kernels,  # Which kernels the run used, from census.record().
        "rfdiffusion3_opt_env": os.environ.get("RFDIFFUSION3_OPT"),
        "python": platform.python_version(),
        "activation_report": rep,
    }
    if extra:
        man.update(extra)
    return man


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def write(out_dir: str, report: Optional[dict], **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, FILENAME)
    man = build(report, out_dir=kw.pop("out_dir", out_dir), **kw)
    tmp = f"{path}.{os.urandom(8).hex()}.tmp"  # Unique temp name, since several calls may share out_dir.
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
