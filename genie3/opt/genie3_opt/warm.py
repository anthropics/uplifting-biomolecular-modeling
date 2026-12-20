"""Warm up a mode by running upstream's binder-design example once."""

from __future__ import annotations

import os
from typing import Optional

from . import design as _design, report as _report, stack

PUBLIC_REQUEST = "examples/binder_design/experiment.yaml"


def warm_line(res_out: dict) -> str:
    """Format the one-line WARM summary of a warm-up result."""
    fd = res_out.get("first_design") or {}
    return (
        f"{_report.PREFIX} WARM {res_out.get('status')} mode={res_out.get('mode')} rc={res_out.get('rc')} "
        f"first_design={fd.get('n_pdb')} levers_missing={','.join(fd.get('levers_missing') or []) or 'none'} "
        f"levers_declined={','.join(fd.get('levers_declined') or []) or 'none'} out={res_out.get('out_dir')}"
    )


def run(
    mode: Optional[str], out_dir: str, request_path: Optional[str] = None, n: int = 1, python: Optional[str] = None
) -> dict:
    """Run the warm-up design and return a dict describing the result."""
    out_dir = stack.absolute(out_dir)
    rep = stack.activate(mode, dry_run=True, python=python)
    res_out = {"out_dir": out_dir, "mode": rep.get("mode"), "activation": rep, "status": "refused"}
    if rep.get("would_refuse") or rep.get("reason"):
        res_out["reason"] = rep.get("reason") or "; ".join(rep["would_refuse"])
        _report.emit(f"{_report.PREFIX} WARM refused: {res_out['reason']}")
        return res_out
    if request_path is None:
        request_path = os.path.join(rep["genie3_root"], *PUBLIC_REQUEST.split("/"))
    rc, man = _design.run(
        request_path, os.path.join(out_dir, "first_design"), rep["mode"], tag="warm", n_sample=n, python=python
    )
    res_out["first_design"] = {
        "rc": rc,
        "status": man.get("status"),
        "out_dir": os.path.join(out_dir, "first_design"),
        "n_pdb": (man.get("outputs") or {}).get("n_pdb"),
        "ready_s": (man.get("driver_pass") or man.get("stock") or {}).get("ready_s"),
        "levers_missing": man.get("levers_missing") or [],
        "levers_declined": man.get("levers_declined") or [],
        "incomplete": man.get("incomplete"),
        "reason": man.get("reason"),
    }
    res_out["mode"] = man.get("mode", rep["mode"])
    res_out["status"] = "ok" if rc == 0 else (man.get("status") or "failed")
    res_out["rc"] = rc
    _report.emit(warm_line(res_out))
    return res_out
