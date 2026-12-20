"""Warm the Triton and cuEquivariance JIT caches with one design on the bundled example spec.

Unless `out_dir` is given, outputs go to a temporary directory that is removed if the run passes.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import Optional

from . import TAG, print_fresh
from . import design, modes, stack

SPEC_REL = os.path.join("tests", "specs", "pdl1_ref.yaml")
SPEC_DIR_REL = os.path.join("tests", "specs")
N_DESIGNS = 1
SEED = 0
# One design, running only two pipeline steps.
CONFIGURE_ARGS = ("--num_designs", str(N_DESIGNS), "--steps", "design", "inverse_folding")


def spec_dir() -> str:
    return os.path.join(stack.kit_dir(modes.KIT_INFERENCE), SPEC_DIR_REL)


def run(mode: Optional[str], out_dir: Optional[str] = None, echo: bool = True, gpu: Optional[dict] = None) -> dict:
    """Run one warm-up design in `mode` and return a dict of results."""
    from . import cli as _cli, manifest as _manifest

    mode = modes.check_mode(mode)
    res = modes.resolve(mode, stack.opt_home())
    cache = os.environ.get(stack.ENV_CACHE)
    seed = SEED
    src = spec_dir()
    if not os.path.isfile(os.path.join(src, "pdl1_ref.yaml")):
        return {
            "status": "FAIL",
            "rc": 1,
            "exit": _cli.EXIT_FAIL,
            "reason": f"bundled example spec not found: {os.path.join(src, 'pdl1_ref.yaml')}",
        }
    tmp = out_dir or tempfile.mkdtemp(prefix="boltzgen_opt_warm_")
    os.makedirs(tmp, exist_ok=True)
    work = os.path.join(tmp, "inputs")
    if os.path.isdir(work):
        shutil.rmtree(work)
    shutil.copytree(src, work)  # The spec refers to its PDB by a relative path.
    run_dir = os.path.join(tmp, "warm")
    t0 = time.time()
    out = {"mode": mode, "out_dir": tmp, "run_dir": run_dir, "spec": os.path.join(work, "pdl1_ref.yaml")}
    try:
        conf = design.configure(out["spec"], run_dir, list(CONFIGURE_ARGS), cache)
        out["configure"] = conf
        if res.active:
            r = design.run_kit(res, run_dir, seed, echo=echo)
            if why := design.missing_kernels(r):
                print_fresh(f"[{TAG}] WARNING: warming up without the cuEquivariance kernels. Cause: {why}")
                design.configure(out["spec"], run_dir, [*CONFIGURE_ARGS, "--use_kernels", "false"], cache)
                r = design.run_kit(res, run_dir, seed, echo=echo)
        else:
            r = design.run_stock(run_dir, seed, echo=echo)
        r["designs"] = design.account_designs(run_dir, r)
        out["run"] = {k: v for k, v in r.items() if k not in ("inproc_times", "designs")}
        out["designs"] = r["designs"]
        out["rc"] = r["rc"]
        rep = design.process_report(res, r, gpu)
        out["exit"] = _cli.exit_for(r["rc"], rep)
        out["status"] = {_cli.EXIT_OK: "PASS", _cli.EXIT_NOT_ACTIVE: "NOT ACTIVE"}.get(out["exit"], "FAIL")
        out["kernels"] = r.get("kernels")
        out["levers_applied"], out["levers_fallback"], out["fallback_reasons"] = (
            r.get("levers_applied"),
            r.get("levers_fallback"),
            r.get("fallback_reasons"),
        )
        out["partial"] = stack.partial_levers(rep)
        out["manifest"] = _manifest.write(
            run_dir,
            rep,
            command="warm",
            exit_code=out["exit"],
            designs=r["designs"],
            extra={"seed": seed, "configure": conf, "warm": {"spec": out["spec"], "n_designs": N_DESIGNS}},
        )
    except design.DesignError as e:
        out.update(status="FAIL", rc=1, exit=_cli.EXIT_FAIL, reason=str(e))
    out["wall_s"] = round(time.time() - t0, 1)
    if out.get("status") == "PASS" and out_dir is None:
        shutil.rmtree(tmp, ignore_errors=True)
        out["removed"] = True
    return out


def summary_line(res: dict) -> str:
    return (
        f"warm mode={res.get('mode')}: {res.get('status')} rc={res.get('rc')} wall={res.get('wall_s')}s "
        f"levers={','.join(res.get('levers_applied') or []) or 'none'}"
        + (f" partial={','.join(res['partial'])}" if res.get("partial") else "")
        + (f" — {res['reason']}" if res.get("reason") else "")
    )
