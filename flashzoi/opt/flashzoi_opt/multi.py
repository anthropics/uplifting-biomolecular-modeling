"""Run many `pred --jobs` jobs in one process, loading weights once."""

from __future__ import annotations

import time

from . import inputs, loop, report
from . import settings as _settings


def plan(jobs: list) -> list:
    """Resolve every job's items before loading weights."""
    return [(inp, out, inputs.list_items(inp)) for inp, out in jobs]


def run_jobs(
    models, planned: list, settings: _settings.Settings = _settings.DEFAULT, device: str = "cuda", after_job=None
) -> dict:
    """Run the planned jobs in order, calling `after_job` after each one."""
    n = len(planned)
    per_job, ok_jobs, items_total = [], 0, 0
    for i, (inp, out, items) in enumerate(planned, 1):
        t0 = time.perf_counter()
        counts = loop.run_items(models, items, out, settings, device)
        if after_job is not None:
            after_job(i, inp, out, counts, time.perf_counter() - t0)
        wall = time.perf_counter() - t0
        rec = {
            "index": i,
            "input": inp,
            "out": out,
            "items": counts["items"],
            "ok": counts["ok"],
            "failed": counts["failed"],
            "wall_s": round(float(wall), 4),
        }
        per_job.append(rec)
        items_total += counts["items"]
        ok_jobs += int(counts["failed"] == 0)
        report.emit(report.multi_item_line(i, n, out, counts, wall))
    return {"jobs": n, "ok": ok_jobs, "failed": n - ok_jobs, "items": items_total, "per_job": per_job}
