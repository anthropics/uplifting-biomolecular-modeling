"""Write and read `opt_manifest.json`, which records a run's mode, options and versions."""

from __future__ import annotations

import os
import platform
import sys
import time

from opt_core import manifest as _core_manifest

from .outputs import MANIFEST_NAME

FILENAME = MANIFEST_NAME
SCHEMA = "pxdesign_opt.opt_manifest.v3"
NOT_RECORDED = ("logged", "exit_judged", "exit_problems")  # Activation report keys to omit from the manifest.


def _torch_version():
    t = sys.modules.get("torch")
    return getattr(t, "__version__", None) if t else None


def stack_block(rep: dict | None) -> dict:
    """Return installed library versions and the JIT cache key for the manifest."""
    rep = rep or {}
    gpu = rep.get("gpu") or {}
    key = os.environ.get("MODEL_OPT_STACK_KEY")
    if key is None and gpu.get("torch"):
        from .modes import jit_cache_key

        # For display only. GPU fields that could not be detected become `unknown`.
        key = jit_cache_key(gpu.get("torch"), gpu.get("cuda"), gpu.get("cc"), strict=False)
    return _core_manifest.stack_block(
        gpu=gpu or None, torch_version=_torch_version() or gpu.get("torch"), cuda=gpu.get("cuda"), stack_key=key
    )


def build(
    report: dict | None,
    *,
    mode: str,
    command: str,
    argv=None,
    exit_code=None,
    options=None,
    outputs=None,
    timings=None,
    stock_proof=None,
    stamps=None,
    extra=None,
) -> dict:
    from . import __version__

    rep = {k: v for k, v in dict(report or {}).items() if k not in NOT_RECORDED}
    man = {
        "schema": SCHEMA,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "package": "pxdesign_opt",
        "package_version": rep.get("package_version") or __version__,
        "mode": mode,
        "tier": rep.get("tier"),
        "active": bool(rep.get("active")),
        "levers_planned": rep.get("levers_planned") or [],
        "levers_applied": rep.get("levers_applied") or [],
        "levers_fallback": rep.get("levers_fallback") or [],
        "levers_skipped": rep.get("levers_skipped") or [],
        "env_exported": rep.get("env") or {},
        "applications": rep.get("applications") or [],
        "reason": rep.get("reason"),
        "upstream": rep.get("upstream"),
        "gpu": rep.get("gpu"),
        "stack": stack_block(rep),
        "options": options,
        "timings": timings,
        "outputs": outputs,
        "stock_env_proof": stock_proof,
        "stamps": stamps,
        "command": command,
        "argv": list(argv) if argv is not None else None,
        "exit_code": exit_code,
        "pxdesign_opt_env": os.environ.get("PXDESIGN_OPT"),
        "python": platform.python_version(),
        "torch": _torch_version(),
        "activation_report": rep or None,
    }
    if extra:
        man.update(extra)
    return man


def write(out_dir: str, report: dict | None, **kw) -> str:
    path = os.path.join(out_dir, FILENAME)
    return _core_manifest.write(path, build(report, **kw))


def read(out_dir_or_path: str) -> dict:
    path = out_dir_or_path if out_dir_or_path.endswith(".json") else os.path.join(out_dir_or_path, FILENAME)
    return _core_manifest.read(path)
