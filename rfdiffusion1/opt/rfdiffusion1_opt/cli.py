"""python -m rfdiffusion1_opt {design,check,warm} [--mode off|exact|fast] [KEY=VALUE ...]

Run RFdiffusion designs with or without the kit's optimizations.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import sys
from typing import List, Optional

from . import __version__
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, PREFIX, emit

VERBS = ("design", "check", "warm")
VALUE_FLAGS = ("--mode", "--pack", "--det", "--out_dir")
# Estimated GPU memory per `--pack` worker, in GB.
PACK_WORKER_GB_ENV, PACK_WORKER_GB_DEFAULT = "MODEL_OPT_PACK_WORKER_GB", 10.0


def _worker_gb() -> float:
    v = os.environ.get(PACK_WORKER_GB_ENV)
    try:
        return float(v) if v and v.strip() else PACK_WORKER_GB_DEFAULT
    except ValueError:
        return PACK_WORKER_GB_DEFAULT


def _common(p: argparse.ArgumentParser) -> None:
    from .modes import MODE_NAMES, default_mode

    p.add_argument("--mode", default=None, help=f"one of {', '.join(MODE_NAMES)} (default: $RFDIFFUSION1_OPT, or else {default_mode()})")
    p.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help=(
            "the same settings as RFdiffusion's scripts/run_inference.py. With some, such as symmetry, design "
            "warns and uses --mode off."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rfdiffusion1-opt", description="Run RFdiffusion faster.")
    ap.add_argument("--version", action="version", version=f"rfdiffusion1_opt {__version__}")
    sub = ap.add_subparsers(dest="verb")
    d = sub.add_parser("design", help="generate designs")
    _common(d)
    d.add_argument("--pack", type=int, default=None, metavar="K", help="split the designs among K workers on one GPU, using CUDA MPS (exact and fast modes only). inference.num_designs must be a multiple of K.")
    d.add_argument("--det", type=int, default=0, choices=[0, 1], help="1 seeds each design with its index, like inference.deterministic=True (default: 0)")
    d.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    c = sub.add_parser("check", help="check the GPU and the installed software without running the model")
    _common(c)
    c.add_argument("--pack", type=int, default=None, metavar="K", help="also check that --pack can run")
    c.add_argument("--json", action="store_true", help="print the full report as JSON")
    w = sub.add_parser("warm", help="fill the caches by making one test design for each example target")
    _common(w)
    w.add_argument("--out_dir", required=True, help="directory for the test designs")
    return ap


def cmd_design(a) -> int:
    from . import edits, fallback

    if edits.need_stock(a.mode):
        a.mode, a.pack = "off", None
    if a.pack and (
        os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "") not in ("", "100")
        or os.environ.get("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT")
    ):
        emit(
            f"{PREFIX} WARNING: ignoring --pack because this job is limited to part of a GPU. To use "
            "--pack, request a whole GPU."
        )
        a.pack = None
    pack = None if a.pack is None else {"k": a.pack, "worker_gb": _worker_gb()}
    rc, man = fallback.run(a.mode, a.overrides, pack, dry_run=a.dry_run, det_flag=bool(a.det))
    if man.get("status") in ("refused", "usage"):
        return EXIT_USAGE if man.get("status") == "usage" else EXIT_NOT_ACTIVE
    if a.dry_run:
        print(
            json.dumps(
                {
                    k: man.get(k)
                    for k in (
                        "status", "reason", "mode", "line", "levers_planned", "env_row", "driver_cmd",
                        "stock_cmds", "serve", "cases",
                    )
                },
                indent=1,
                default=str,
            )
        )
        return EXIT_OK if man.get("status") == "dry-run" else EXIT_NOT_ACTIVE
    print(
        json.dumps(
            {
                "status": man.get("status"),
                "reason": man.get("reason"),
                "out_dir": man.get("out_dir"),
                "n_pdb": (man.get("outputs") or {}).get("n_pdb"),
                "levers_evidenced": man.get("levers_evidenced"),
                "levers_missing": man.get("levers_missing"),
                "manifest": os.path.join(man.get("log_dir") or "", "opt_manifest.json"),
            },
            indent=1,
        )
    )
    return rc


def cmd_check(a) -> int:
    from . import design, modes, stack

    mode, pack = a.mode, a.pack
    _, refused, overrides = design.request(mode, a.overrides)
    if refused:
        return EXIT_NOT_ACTIVE
    rep = stack.activate(mode, overrides, dry_run=True, served=pack is not None)
    pins = stack.pins_report()  # Report upstream and library version pins without failing on mismatch.
    for line in pins.get("lines") or []:
        sys.stderr.write(line + "\n")
    folder = (rep.get("weights") or "").strip("'\"")
    if folder and not glob.glob("*.pt", root_dir=folder):
        emit(
            f"{PREFIX} WARNING: no checkpoints were found in {folder}. To download them, run: bash run.sh install "
            f"--weights {shlex.quote(folder)}"
        )
    if a.json:
        print(json.dumps({"report": rep, "pins": pins, "mode_table": modes.table()}, indent=1, default=str))
    if rep.get("reason") or rep.get("would_refuse"):  # Unknown mode, or the mode cannot run on this machine.
        return EXIT_NOT_ACTIVE
    return EXIT_OK


def cmd_warm(a) -> int:
    from . import warm

    res = warm.run(a.mode, a.out_dir, a.overrides)
    print(json.dumps({k: res.get(k) for k in ("status", "reason", "first_designs")}, indent=1, default=str))
    if "rc" in res:
        return res["rc"]
    return EXIT_OK if res.get("status") == "ok" else (EXIT_NOT_ACTIVE if res.get("status") == "refused" else EXIT_FAIL)


def main(argv: Optional[List[str]] = None) -> int:
    from .upstream_args import is_override, split_hydra_flags

    ap = build_parser()
    # Separate out Hydra's own flags, which argparse would reject.
    hydra_flags, rest = split_hydra_flags(list(sys.argv[1:] if argv is None else argv))
    upstream, ours, prev = [], [], ""
    for t in rest:  # Collect Hydra overrides from any position unless they are a flag's value.
        (upstream if is_override(t) and prev not in VALUE_FLAGS else ours).append(t)
        prev = t
    a = ap.parse_args(ours)
    if hasattr(a, "overrides"):
        a.overrides = hydra_flags + upstream + list(a.overrides)
        if a.verb in ("design", "warm"):
            from . import schedules

            # Fall back to a per-user schedule cache if upstream's default directory is unusable.
            a.overrides += schedules.override(a.overrides, dry_run=bool(getattr(a, "dry_run", False)))
    elif hydra_flags or upstream:
        ap.error(f"RFdiffusion settings ({' '.join(hydra_flags + upstream)}) need a command: design, check or warm")
    if not a.verb:
        ap.print_help()
        return EXIT_USAGE
    try:
        return {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}[a.verb](a)
    except KeyboardInterrupt:
        return 130
