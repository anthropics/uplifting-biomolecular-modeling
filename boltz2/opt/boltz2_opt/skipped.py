"""Detect and report inputs and batches that upstream Boltz skips."""

from __future__ import annotations

import json
import os
import re
from typing import Callable, List, Optional

PREFIX = "[boltz2-opt]"
MARK = "SKIPPED item="
LINE_RE = r"\[boltz2-opt\] SKIPPED item=.*"
FAILED_MARK = "FAILED item="
# Matches the skip message that boltz/main.py process_input prints to stdout.
STOCK_SKIP_RE = re.compile(r"^Failed to process (?P<path>.+?)\. Skipping\. Error: (?P<error>.*)\.\s*$", re.M)
TRACEBACK_LAST_RE = re.compile(
    r"^(?P<exc>[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)): (?P<msg>.*)$", re.M
)
REASON = "the Boltz parser skipped the input"
# Upstream skips batches that run out of memory, as in boltz2.py:1123-1128.
OOM_REASON = "Boltz skipped the batch: CUDA out of memory"
STOCK_OOM_RE = r"\| WARNING: ran out of memory, skipping batch.*"  # Boltz's stdout warning for a skipped batch.


def oom_reason(peak_alloc_gb=None) -> str:
    peak = f"; peak allocated {float(peak_alloc_gb):.1f} GB" if peak_alloc_gb is not None else ""
    return (
        f"{OOM_REASON} (no new structure was written for this input and seed{peak}. Another process or earlier inputs "
        "in this run may have filled the GPU, so run this input and seed again on their own. If that also fails, the "
        "input is too large for this mode: try --mode big, then --mode big --n_gpu 2)"
    )


def upstream_skipped(digs: Optional[dict]) -> Optional[str]:
    d = digs or {}
    return oom_reason(d.get("peak_mem_GB")) if d.get("upstream_skipped") else None


def reason(error: Optional[str] = None) -> str:
    err = (error or "").strip()
    return (
        f"{REASON} ({err})"
        if err
        else (
            f'{REASON} (no record in processed/manifest.json. The parser error is in the '
            '"Failed to process … Skipping" line above)'
        )
    )


def line(name: str, why: str) -> str:
    return f"{PREFIX} {MARK}{name} reason={why}"


def failed_line(name: str, seed, why: str) -> str:
    return f"{PREFIX} {FAILED_MARK}{name} seed={seed} reason={why}"


def stock_error(stdout_text: str, stderr_text: str = "", stem: Optional[str] = None) -> Optional[str]:
    hit = None
    for m in STOCK_SKIP_RE.finditer(stdout_text or ""):
        p = m.group("path")
        if stem is None or os.path.splitext(os.path.basename(p))[0] == stem:
            hit = m
            break
    if hit is None:
        return None
    tb = [m for m in TRACEBACK_LAST_RE.finditer(stderr_text or "")]
    return f"{tb[-1].group('exc')}: {tb[-1].group('msg')}".strip() if tb else (hit.group("error").strip() or "?")


def record_ids(manifest_path: str) -> Optional[List[str]]:
    if not os.path.isfile(manifest_path):
        return None
    try:
        return [str(r.get("id")) for r in (json.load(open(manifest_path)).get("records") or [])]
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def stock_results_manifest(out_dir: str, yaml_path: str) -> str:
    stem = os.path.splitext(os.path.basename(yaml_path))[0]
    return os.path.join(out_dir, f"boltz_results_{stem}", "processed", "manifest.json")


def next_ready(k: int, n: int, skipped_at: Callable[[int], bool]) -> int:
    """Return the first index in [k, n) that is not skipped, else n.

    `skipped_at` may parse inputs as a side effect.
    """
    while k < n and skipped_at(k):
        k += 1
    return k


FINITE_KEYS = ("coords", "confidence_score", "plddt", "pae", "pde")


def one_gpu() -> bool:
    return int(os.environ.get("BOLTZ_TP") or 1) == 1


def trunk_check(found: List[str]) -> Callable:
    """Return a pre-hook that zeroes both trunk outputs if either is non-finite.

    Boltz's sampler fails on NaN inputs. Each case is recorded in `found`.
    """

    def hook(module, args, kwargs) -> None:
        trunk = [kwargs[k] if k in kwargs else args[i] for i, k in enumerate(("s_trunk", "z_trunk"))]
        # Check the sum so that no temporary the size of z is allocated.
        if not all(bool(t.sum().isfinite()) for t in trunk):
            found.append("trunk output")
            for t in trunk:
                t.zero_()

    return hook


def not_finite(pred) -> List[str]:
    return [
        k
        for k in FINITE_KEYS
        if isinstance(pred, dict) and pred.get(k) is not None and not bool(pred[k].isfinite().all())
    ]


def not_finite_reason(keys: List[str]) -> str:
    return (
        f"the prediction contains NaN or infinity ({', '.join(keys)}), so nothing was written for this input and "
        "seed. In fast or big mode, run it again with --mode exact (or --mode big --n_gpu 2 if it is too large). In "
        "exact mode, try another seed"
    )


class NoFeatures(RuntimeError):
    """Raised when Boltz's featurizer fails on an input."""


def one_try(dataset):
    def again(_):
        raise NoFeatures("see the error above")

    dataset.__getitem__ = again  # Called by upstream's retry when featurization fails, not by `dataset[i]`.
    return dataset


def failed_reason(digs: Optional[dict]) -> Optional[str]:
    if (digs or {}).get("no_features"):
        return (
            "the Boltz featurizer failed on this input (see the worker log for details). Other inputs are not affected"
        )
    keys = (digs or {}).get("not_finite")
    return not_finite_reason(keys) if keys else upstream_skipped(digs)


def with_every_rank(unit: int) -> None:
    """Raise unless every rank failed on this unit, so other ranks don't hang."""
    from datetime import timedelta

    from torch.distributed import distributed_c10d as ranks

    keys, store = [f"failed/{unit}/{rank}" for rank in range(ranks.get_world_size())], ranks._get_default_store()
    try:
        store.set(keys[ranks.get_rank()], "yes"), store.wait(keys, timedelta(seconds=30))
    except RuntimeError:  # Don't use SystemExit, after which this rank would wait for the others at shutdown.
        raise RuntimeError("An input failed on only some of the GPUs, so the run cannot continue") from None


def units(
    items: list, seeds: list, skipped: dict, missing: Callable[[str, int], Optional[str]], failed: Optional[dict] = None
) -> dict:
    """Count ok and failed (item, seed) units with a reason for each failure."""
    ok = 0
    failed_units = []
    named = failed or {}
    for it in items:
        for s in seeds:
            lack = missing(it["name"], s)
            # Outputs left by an earlier run do not make a failed unit ok.
            if lack is None and (it["name"], int(s)) not in named and it["name"] not in skipped:
                ok += 1
            else:
                why = (
                    skipped.get(it["name"])
                    or named.get((it["name"], int(s)))
                    or f"missing outputs ({lack} not found in by_seed/{it['name']}/s{s}/)"
                )
                failed_units.append({"name": it["name"], "seed": s, "reason": why})
    n = ok + len(failed_units)
    return {
        "expected": n,
        "ok": ok,
        "failed": len(failed_units),
        "status": "complete" if not failed_units else "incomplete",
        "failed_units": failed_units,
        "skipped": [{"name": k, "reason": v} for k, v in skipped.items()],
        "all_skipped": bool(items) and all(it["name"] in skipped for it in items),
    }


def skipped_from_log(wlog: Optional[dict]) -> dict:
    out = {}
    for e in (wlog or {}).get("skipped") or []:
        if isinstance(e, dict) and e.get("name"):
            out[str(e["name"])] = str(e.get("reason") or reason())
    return out


def failed_from_log(wlog: Optional[dict]) -> dict:
    out = {}
    for e in (wlog or {}).get("failed") or []:
        if isinstance(e, dict) and e.get("name") and e.get("seed") is not None:
            try:
                out.setdefault((str(e["name"]), int(e["seed"])), str(e.get("reason") or oom_reason()))
            except (TypeError, ValueError):
                continue
    return out
