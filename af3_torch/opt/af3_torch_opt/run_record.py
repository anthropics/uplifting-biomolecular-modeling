"""Record of one `pred` run, kept in memory for `cli.last_run()`."""

from __future__ import annotations

from typing import List, Optional


def build(
    report: dict,
    steps: List[dict],
    items: List[dict],
    inputs: List[str],
    argv: List[str],
    ok: bool,
    proof: Optional[dict] = None,
    partial: Optional[dict] = None,
    reports: Optional[dict] = None,
) -> dict:
    return {
        "activation": report,
        "stock_proof": proof,
        "partial": partial,  # If set, the mode was only partly applied.
        "census": report.get("census"),
        "graph_resets": report.get("graph_resets"),
        "graph_captures": report.get("graph_captures"),
        "fallbacks_expected": report.get("fallbacks_expected"),
        "kernel_routes": report.get("kernel_routes"),
        "big": report.get("big"),
        "big_record": report.get("big_record"),
        "inputs": list(inputs),
        "argv": list(argv),
        "steps": steps,
        "reports": dict(reports or {}),
        "items": items,  # One dict per input, with per-seed forward results.
        "ok": ok,
    }
