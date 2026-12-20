"""Time one design to measure start-up, first-call and steady per-step costs.

By default this runs BindCraft's bundled PDL1 example. Outputs go to `<out>/warm/`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable, Optional

from opt_core.modes import levers_label

from . import names, outputs, report


class WarmError(RuntimeError):
    pass


def example_case(tree: str) -> dict:
    """Return BindCraft's bundled example case as read from its settings file."""
    path = os.path.join(tree, names.EXAMPLE_SETTINGS)
    try:
        with open(path, encoding="utf-8") as fh:
            s = json.load(fh)
        case = {
            "name": str(s["binder_name"]),
            "target": os.path.join(tree, names.EXAMPLE_DIR, os.path.basename(str(s["starting_pdb"]))),
            "chains": str(s["chains"]),
            "hotspot": str(s["target_hotspot_residues"]).strip() or None,
            "binder_len": int(s["lengths"][0]),
            "settings": names.EXAMPLE_SETTINGS.replace(os.sep, "/"),
        }
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        raise WarmError(f"could not read the example settings file {path}: {type(e).__name__}: {e}") from None
    if not os.path.isfile(case["target"]):
        raise WarmError(f"example target not found: {case['target']} (starting_pdb in {case['settings']})")
    return case


def run(
    mode: Optional[str],
    out_dir: str,
    params_dir: Optional[str],
    *,
    target: Optional[str] = None,
    chain: Optional[str] = None,
    binder_len: Optional[int] = None,
    seed: int = 0,
    log: Callable[[str], None] = report.log,
) -> dict:
    """Run one design and return its timing, status and output hashes."""
    from . import cli, stack  # Imported here because cli imports this module.

    out_dir = names.absolute(out_dir)
    design_dir = os.path.join(out_dir, "warm")
    os.makedirs(out_dir, exist_ok=True)
    res = {"status": "FAIL", "mode": mode, "levers": None, "out_dir": design_dir, "seed": seed, "settings": None}
    t0 = time.perf_counter()
    if target is None:
        if chain is not None or binder_len is not None:
            raise WarmError("--chains and --binder-len can only be used with --starting-pdb")
        case = example_case(stack.tree_home())
        target, chain, binder_len, hotspot = case["target"], case["chains"], case["binder_len"], case["hotspot"]
        log(
            f"Warming up with BindCraft's example ({case['settings']}): {os.path.basename(target)}, chains {chain}, "
            f"hotspot {hotspot or 'none'}, binder length {binder_len}"
        )
    else:
        if chain is None or binder_len is None:
            raise WarmError("--starting-pdb needs --chains and --binder-len")
        case, hotspot, target = None, None, names.absolute(target)
    res["input"] = {
        "target": target,
        "chains": chain,
        "binder_len": int(binder_len),
        "hotspot": hotspot,
        "seed": seed,
        "case": case,
        "target_sha256": outputs.sha256_file(target) if os.path.isfile(target) else None,
    }
    argv = [
        "--starting-pdb", target, "--chains", chain, "--binder-len", str(binder_len), "--seed", str(seed),
        "--out", design_dir, "--binder-name", "warm",
    ]
    if hotspot:
        argv += ["--target-hotspot-residues", hotspot]
    if mode is not None:
        argv += ["--mode", mode]
    if params_dir is not None:
        argv += ["--params-dir", params_dir]
    rec = cli.design_argv(argv)
    rc = rec["exit_code"]
    res["exit_code"] = rc
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    act = rec.get("activation") or {}
    if act:
        verdict = rec.get("verdict") or {}
        res.update(
            {
                "mode": act.get("mode", mode),
                "levers": act.get("levers"),
                "evidence": (rec.get("evidence") or {}).get("state"),
                "activation_line": report.active_line(act),
                "gpu": act.get("gpu"),
                "case": rec.get("case"),
                "partial": verdict.get("partial") or {},
                "gated": verdict.get("gated") or {},
            }
        )
    runs = rec.get("runs") or []
    if runs:
        run_rec = runs[-1]
        t = run_rec.get("timing") or {}
        res["tokens"] = run_rec.get("tokens")
        res["timing"] = {k: t.get(k) for k in ("ready_s", "first_calls_s", "phase_steady_s", "steady_s", "total_s")}
        res["steps"] = run_rec.get("steps")
        res["files"] = {k: v.get("sha256") for k, v in (rec.get("files") or {}).items()}
    res["status"] = "PASS" if rc == 0 else ("NOT ACTIVE" if rc == cli.EXIT_NOT_ACTIVE else "FAIL")
    if rc == 0 and not res.get("timing"):
        res["status"], res["reason"] = "FAIL", "the design did not report its timings"
    log(summary_line(res))
    return res


def _fmt(x, nd=1) -> str:
    if x is None:
        return "none"
    if isinstance(x, (list, tuple)):
        return ",".join(_fmt(v, nd) for v in x)
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def summary_line(res: dict) -> str:
    t = res.get("timing") or {}
    return (
        f"WARM {res.get('status')} mode={res.get('mode')} levers={levers_label(tuple(res.get('levers') or ()))} "
        f"tokens={res.get('tokens')} ready={_fmt(t.get('ready_s'))} first_calls={_fmt(t.get('first_calls_s'))} "
        f"steady={_fmt(t.get('steady_s'), 3)} total={_fmt(t.get('total_s'))} rc={res.get('exit_code')} "
        f"out={res.get('out_dir')}"
        + (f" reason={res['reason']}" if res.get("reason") else "")
        + (f" partial={','.join(res['partial'])}" if res.get("partial") else "")
    )
