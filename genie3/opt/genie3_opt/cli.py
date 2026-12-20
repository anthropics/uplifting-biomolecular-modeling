"""Run Genie 3 design, setup checks and warmup under a chosen optimization mode.

Usage:
    python -m genie3_opt {design,check,warm} [--mode off|exact|fast] ...
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .codes import EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE, TAG

VERBS = ("design", "check", "warm")


def _common(p: argparse.ArgumentParser) -> None:
    from .modes import DEFAULT_MODE

    p.add_argument(
        "--mode",
        default=None,
        help=(
            "off (the original Genie 3), exact (faster, with the same outputs for the same seed) or fast (fastest, "
            f"with lower precision). Default: GENIE3_OPT if set, otherwise {DEFAULT_MODE}."
        ),
    )


def _stock_flags(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("options from 'genie3 generate'")
    g.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed progress in the terminal. In off mode, it goes to stock.log instead.",
    )
    g.add_argument(
        "--log-dir",
        dest="log_dir",
        default=None,
        help="Directory for Genie 3's run logs in off mode (default: logs/ in the output directory).",
    )
    g.add_argument(
        "--num-devices",
        dest="num_devices",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Number of GPUs to use (overrides runtime.num_devices). With more than one, the exact and fast modes run "
            "as off or tell you to use it. To keep their speedup, run one shard on each GPU."
        ),
    )
    g.add_argument(
        "--shard-id",
        dest="shard_id",
        type=int,
        default=None,
        help="Zero-based index of the shard to generate (default: 0).",
    )
    g.add_argument(
        "--num-shards",
        dest="num_shards",
        type=int,
        default=None,
        help="Number of shards to split each problem's designs into (default: 1).",
    )


def build_parser() -> argparse.ArgumentParser:
    from . import det

    ap = argparse.ArgumentParser(prog="genie3-opt", description="Faster inference for Genie 3.", allow_abbrev=False)
    ap.add_argument("--version", action="version", version=f"genie3_opt {__version__}")
    sub = ap.add_subparsers(dest="verb")
    d = sub.add_parser("design", help="Generate designs from an experiment configuration file.", allow_abbrev=False)
    _common(d)
    d.add_argument(
        "--input",
        "-c",
        "--config",
        dest="input",
        required=True,
        help=(
            "Path to the Genie 3 experiment configuration file. With run.sh, use --input or -c, because its "
            "--config selects GPU settings."
        ),
    )
    d.add_argument(
        "--out_dir",
        default=None,
        help="Output directory (default: paths.rootdir or generation.io.outdir in the config).",
    )
    d.add_argument(
        "--tag", default="run", help="Label for this run in status lines and opt_manifest.json (default: run)."
    )
    d.add_argument(
        "--n", type=int, default=None, help="Number of designs per problem (overrides generation.dataset.n_sample)."
    )
    d.add_argument(
        "--selections",
        default=None,
        help="Comma-separated names of the problems to run (overrides generation.dataset.selections).",
    )
    d.add_argument(
        "--seed", type=int, default=None, help="Random seed (default: experiment.seed in the config, or no seed)."
    )
    d.add_argument(
        "--batch_size",
        dest="batch_size",
        type=int,
        default=None,
        metavar="B",
        help="Number of designs per batch (default: generation.dataset.batch_size in the config, or 1).",
    )
    d.add_argument(
        "--det",
        type=int,
        default=det.DEFAULT_LEVEL,
        choices=det.LEVELS,
        help="Set to 1 to use seed 0 when neither --seed nor the config sets a seed (default: 0).",
    )
    _stock_flags(d)
    c = sub.add_parser(
        "check", help="Check the GPU, Genie 3 installation and weights without running the model.", allow_abbrev=False
    )
    _common(c)
    c.add_argument("--json", action="store_true", help="Print the results as JSON.")
    w = sub.add_parser("warm", help="Run a small job to fill the compile caches.", allow_abbrev=False)
    _common(w)
    w.add_argument("--out_dir", required=True, help="Output directory.")
    w.add_argument(
        "--input",
        default=None,
        help="Path to an experiment configuration file (default: Genie 3's binder design example).",
    )
    w.add_argument("--n", type=int, default=1, help="Number of designs per problem (default: 1).")
    return ap


def cmd_design(a) -> int:
    from . import design, report

    report.register_exit_tally()
    rc, man = design.run(
        a.input,
        a.out_dir,
        a.mode,
        tag=a.tag,
        seed=a.seed,
        n_sample=a.n,
        selections=a.selections,
        det_level=a.det,
        batch=a.batch_size,
        verbose=bool(a.verbose),
        log_dir=a.log_dir,
        num_devices=a.num_devices,
        shard_id=a.shard_id,
        num_shards=a.num_shards,
    )
    if rc == EXIT_NOT_ACTIVE:
        print(f"[{TAG}] refused: {man.get('reason') or man.get('capacity_note') or man.get('status')}", file=sys.stderr)
    return rc


def cmd_check(a) -> int:
    from . import modes, stack

    rep = stack.activate(a.mode, dry_run=True)
    ok = not rep.get("reason") and not rep.get("would_refuse")
    if a.json:
        print(
            json.dumps(
                {
                    "activation": rep,
                    "mode_table": modes.table(),
                    "default_mode": modes.DEFAULT_MODE,
                    "would_activate": ok,
                },
                indent=1,
                default=str,
            )
        )
    else:
        from .report import note_line

        w = rep.get("would_refuse") or ([rep["reason"]] if rep.get("reason") else [])
        for line in w:
            print(f"[{TAG}] cannot run: {line}")
        for note in rep.get("notes") or []:
            print(note_line(note))
        co = ((rep.get("pins") or {}).get("detail") or {}).get("checkout") or {}
        print(
            f"[{TAG}] pins checkout={co.get('root')} pinned={co.get('pinned')} "
            f"files_checked={co.get('files_checked')} git_head={co.get('git_head')} "
            f"modified={len(co.get('git_modified') or [])} "
            f"differences={len((rep.get('pins') or {}).get('bad') or [])} weights_pinned={rep.get('weights_pinned')}"
        )
        print(
            f"[{TAG}] check mode={rep.get('mode')} would_activate={ok} gpu={(rep.get('gpu') or {}).get('name')} "
            f"class={(rep.get('gpu') or {}).get('class')} key={(rep.get('gpu') or {}).get('key')} "
            f"pinned_stack={(rep.get('stack') or {}).get('pinned')} genie3_root={rep.get('genie3_root')} "
            f"weights={rep.get('weights')} line={rep.get('line')}"
        )
    return EXIT_OK if ok else EXIT_NOT_ACTIVE


def cmd_warm(a) -> int:
    from . import warm

    res = warm.run(a.mode, a.out_dir, request_path=a.input, n=a.n)
    return int(res["rc"]) if "rc" in res else EXIT_NOT_ACTIVE  # No `rc` means the request was rejected before running.


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.verb not in VERBS:
        ap.print_usage(sys.stderr)
        return EXIT_USAGE
    return {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}[a.verb](a)


if __name__ == "__main__":
    sys.exit(main())
