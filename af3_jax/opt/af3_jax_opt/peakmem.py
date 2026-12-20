"""Measure peak allocator memory of a prediction pass via a sitecustomize hook.

Under JAX's preallocated pool, nvidia-smi shows the pool rather than the peak.
"""

from __future__ import annotations

import os
import tempfile
import re

from opt_core.mem import peak as _peak

from . import report as _report

RECORD = "peak_mem.json"
PEAK_RX = re.compile(
    re.escape(_report.PREFIX)
    + r" PEAK-NOTE scope=pass status=(?P<status>\w+)(?: peak_alloc_gib=(?P<peak_alloc_gib>[\d.]+) kind=(?P<kind>\S+) bytes_limit_gib=(?P<bytes_limit_gib>[\d.]+|none)"
    r" device=(?P<device>\S+) processes=(?P<processes>\d+) backend_records=(?P<backend_records>\d+) loaders=(?P<loaders>\S+))?(?: detail=(?P<detail>\S+))?\s*$"
)
_WORDS_RX = re.compile(r"[^A-Za-z0-9_.,:/=+-]+")


def arm(env: dict) -> dict:
    """Install the peak-memory hook in a temporary directory and enable it in `env`.

    The hook directory goes last on PYTHONPATH so it shadows none of the kit's own modules.
    """
    hook = _peak.write_hook(tempfile.mkdtemp(prefix="af3_jax_opt_hook_"))
    d = os.path.join(hook["dir"], "records")
    os.makedirs(d, exist_ok=True)
    env["PYTHONPATH"] = (env["PYTHONPATH"] + os.pathsep if env.get("PYTHONPATH") else "") + hook["dir"]
    env[_peak.ENV_PATH] = os.path.join(d, RECORD)
    env[_peak.ENV_PER_PROCESS] = "1"
    return {
        "dir": d,
        "hook": hook["dir"],
        "instrument_sha256": hook["sha256"],
        "record": env[_peak.ENV_PATH],
        "loader": "sitecustomize",
    }


def _words(s: str) -> str:
    return _WORDS_RX.sub("_", str(s)).strip("_")[:240] or "none"


def collect(hook: dict) -> dict:
    """Summarize the per-process peak-memory records in the hook's directory."""
    d = hook["dir"]
    if not os.path.isdir(d) or not _peak.per_process_files(d, RECORD.rsplit(".", 1)[0]):
        return {"status": "no_probe_record", "detail": _words("memory tracking did not start in the model process")}
    try:
        _, doc = _peak.reduce_dir(d)
    except _peak.PeakRefusal as e:
        return {"status": "unreadable", "detail": _words(e)}
    rec = {
        "status": "ok" if doc.get("peak_alloc_gb") is not None and doc.get("backend_records") else "no_backend_record",
        "peak_alloc_gb": doc.get("peak_alloc_gb"),
        "kind": doc.get("peak_alloc_kind"),
        "bytes_limit_gb": doc.get("jax_bytes_limit_gb"),
        "device": doc.get("device_name") or doc.get("device"),
        "processes": doc.get("records"),
        "backend_records": doc.get("backend_records"),
        "loaders": doc.get("loaders") or [],
        "window": doc.get("window"),
        "samples": doc.get("samples"),
        "xla_effective": doc.get("xla_effective"),
        "instrument": (doc.get("instrument") or {}).get("sha256"),
    }
    if rec["status"] != "ok":
        rec["detail"] = _words(doc.get("error") or "no process started a JAX backend")
    return rec


def line(rec: dict) -> str:
    if rec.get("status") == "ok":
        return _report.line(
            "PEAK-NOTE",
            scope="pass",
            status="ok",
            peak_alloc_gib=f"{gib(rec['peak_alloc_gb']):.2f}",
            kind=rec.get("kind") or "none",
            bytes_limit_gib=f"{gib(rec['bytes_limit_gb']):.2f}" if rec.get("bytes_limit_gb") is not None else "none",
            device=_words(rec.get("device") or "none"),
            processes=rec.get("processes") or 0,
            backend_records=rec.get("backend_records") or 0,
            loaders=",".join(rec.get("loaders") or []) or "none",
        )
    return _report.line(
        "PEAK-NOTE", scope="pass", status=rec.get("status") or "unreadable", detail=rec.get("detail") or "none"
    )


def gib(gb) -> float:
    """Convert GB (1e9 bytes) to GiB (2**30 bytes)."""
    return float(gb) * 1e9 / 2**30
