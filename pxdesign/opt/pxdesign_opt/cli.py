"""Command-line interface for the PXDesign kit.

Usage:
    python -m pxdesign_opt {design,check,warm} [--mode exact|fast|big|off] ...
"""

from __future__ import annotations

from . import core_gate

core_gate()  # Check that opt_core is compatible before importing it, since this module can run as a script.

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from opt_core import report as _core_report  # noqa: E402

from . import manifest, options, report  # noqa: E402
from .modes import DEFAULT_MODE, MODES, check_mode  # noqa: E402

from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE  # noqa: E402

PROG = "python -m pxdesign_opt"

USAGE = f"""usage: {PROG} <command> [--mode exact|fast|big|off] ...

Commands:
  design                     Run one design job with the options and defaults of pxdesign infer.
  check                      Check whether the mode can be enabled here, without applying it.
  warm                       Run one design on a public input, which builds the fast LayerNorm
                             extension and runs the sampler once.

Options for all commands:
  --mode M                   exact, fast, big or off. Default: PXDESIGN_OPT if set, else {DEFAULT_MODE}.
                             If both --mode and PXDESIGN_OPT are set, they must agree.
                             Mode off runs the original PXDesign code in a clean subprocess.
                             Modes exact, fast and big run in-process, with the optimizations
                             enabled after the checkpoint loads. After most edits in pxdesign/model
                             or protenix/model, they warn and run without the optimizations.

design options:
  -i, --input FILE           Task list (JSON or YAML). Required. Alias: --tasks.
  -o, --dump_dir DIR         Output directory. Required. Alias: --out_dir.
  --load_checkpoint_dir DIR  Checkpoint directory. Alias: --ckpt_dir.
  --seeds S[,S...]           Comma-separated seeds. Default: one seed derived from the clock.
  --N_step 400, --N_sample 5, --dtype bf16, --eta_type const, --eta_min 2.5, --eta_max 2.5,
  --num_workers 16, --use_msa true
                             Options of pxdesign infer, shown with their defaults.
  --use_fast_ln true         true sets LAYERNORM_TYPE=fast_layernorm and false unsets it (plain
                             LayerNorm), before Protenix reads it, in every mode. Default: true.
                             If its extension can't be built, modes other than off warn and use
                             plain LayerNorm.
  --det 0|1                  1 runs deterministically. In mode off, 0 runs the pxdesign console
                             script and 1 runs in-process. Default: 0.
  <other arguments>          Passed to pxdesign infer unchanged.

  design writes <dump_dir>/<task>/seed_<s>/predictions/*.cif and opt_manifest.json (plus
  stock_env_proof.json in mode off).

check options:
  --json                     Print the result as JSON.

warm options:
  --out_dir DIR              Output directory.
  --timeout S                Timeout in seconds. Default: 1800.
  --N_sample 1               Number of designs to sample. Default: 1.

Exit codes:
  0  Success, including a run that only lost a speed-up (see the WARNING line).
  1  warm failed, or fewer designs than tasks x seeds x N_sample (see the INCOMPLETE line).
  2  Usage error.
  3  Optimizations not active: they could not be enabled, or their results may be wrong
     (see the NOT ACTIVE line). For check, the mode cannot be enabled here.
     Also returned when the environment check of the mode off subprocess fails.
"""


def _mode_arg(ap):
    ap.add_argument(
        "--mode",
        default=None,
        help=f"Mode to run: {'|'.join(MODES)}. Default: PXDESIGN_OPT if set, else {DEFAULT_MODE}.",
    )


def _resolve_mode(args) -> str:
    """Return the selected mode, exiting if --mode and PXDESIGN_OPT disagree."""
    env = (os.environ.get("PXDESIGN_OPT") or "").strip().lower() or None
    mode = (args.mode or "").strip().lower() or None
    if mode and env and mode != env:
        print(
            f"{report.PREFIX} --mode {mode} disagrees with PXDESIGN_OPT={env}. Set only one of them.", file=sys.stderr
        )
        raise SystemExit(EXIT_USAGE)
    try:
        return check_mode(mode or env or DEFAULT_MODE)
    except ValueError as e:
        print(f"{report.PREFIX} {e}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)


def build_parser():
    ap = argparse.ArgumentParser(prog=PROG, usage=USAGE, add_help=True)
    sub = ap.add_subparsers(dest="command", prog=PROG)
    d = sub.add_parser("design")
    _mode_arg(d)
    d.add_argument("-i", "--input", "--tasks", dest="tasks", required=True, metavar="FILE")
    d.add_argument("-o", "--dump_dir", "--out_dir", dest="out_dir", required=True, metavar="DIR")
    options.add_arguments(d)
    d.add_argument("--det", type=int, choices=(0, 1), default=0)
    d.add_argument("--load_checkpoint_dir", "--ckpt_dir", dest="ckpt_dir", default=None, metavar="DIR")
    d.set_defaults(extra=[])
    c = sub.add_parser("check")
    _mode_arg(c)
    c.add_argument("--json", action="store_true")
    w = sub.add_parser("warm")
    _mode_arg(w)
    w.add_argument("--out_dir", default=None)
    w.add_argument("--timeout", type=float, default=1800)
    w.add_argument("--N_sample", type=int, default=1)
    w.add_argument("--no-echo", action="store_true")
    return ap


def _clean_env(pins: dict, det: int = 0, environ=None) -> dict:
    """Build the upstream subprocess environment, without kit variables or kit paths on PYTHONPATH."""
    from opt_core import stock_proof
    from . import det as _det, stack

    se = pins["stock_environment"]
    prefixes = list(se["must_be_absent_prefixes"]) + ["PXDESIGN_OPT"]
    env, _dropped = stock_proof.strip_env(
        os.environ if environ is None else environ, prefixes, names=list(_det.RECIPE_ENV)
    )
    pp, _removed = stock_proof.strip_pythonpath(env.get("PYTHONPATH"), stack.kit_dirs())
    if pp:
        env["PYTHONPATH"] = pp
    else:
        env.pop("PYTHONPATH", None)
    _det.apply_env(det, env)
    return env


def stock_command(
    tree: str, tasks: str, out_dir: str, *, opts, det: int, ckpt_dir=None, extra=(), python: str = None
) -> list:
    """Build the command line that runs upstream in a clean subprocess for mode `off`."""
    cmd = [
        python or sys.executable, *["-s"] * sys.flags.no_user_site, "-m", "pxdesign_opt.stock_infer", "--tree", tree,
        "--tasks", tasks, "--out_dir", out_dir, "--det", str(det),
    ]
    cmd += options.given_argv(opts)
    if ckpt_dir:
        cmd += ["--ckpt_dir", ckpt_dir]
    if extra:
        cmd += ["--extra", *extra]
    return cmd


def _complete_ckpt_dir(args, extra: list, weights: dict) -> None:
    """Point `args.ckpt_dir` at a temporary folder of links, adding any checkpoints that PXDesign would download."""
    from . import stamps

    model = stamps.option_value(extra, "model_name") or weights["model_name"]
    if "../" in model:  # This would lead out of the temporary folder.
        return
    missing = [f for f in (f"{model}.pt", *weights["required_in_dir"]["files"]) if not Path(args.ckpt_dir, f).is_file()]
    official = os.environ.get(weights["root_env"])
    if official and all(Path(official, f).is_file() for f in missing):
        files = {f.name: f for f in Path(args.ckpt_dir).glob("*")} | {f: Path(official, f) for f in missing}
        args.links = tempfile.TemporaryDirectory()  # Lasts as long as `args`.
        args.ckpt_dir = args.links.name
        for name, file in files.items():
            Path(args.ckpt_dir, name).symlink_to(file.absolute())


def _follow_upstreams_edits(args, extra: list, pins: dict) -> None:
    """Apply option defaults edited in the user's PXDesign source."""
    from . import stack

    content = stack.pins_report(pins)["detail"].get("pxdesign", {}).get("content") or {}
    edited = sorted(
        {"configs/configs_infer.py", "runner/cli.py", *["runner/inference.py"] * args.det}.intersection(
            content.get("differ", ())
        )
    )
    for file in edited:
        report.log(
            f"WARNING: PXDesign's {file} is modified, but the design command may ignore some of your changes. To use "
            "all of them, run 'pxdesign infer --load_checkpoint_dir $PXDESIGN_CKPT_DIR'."
        )
    if edited:
        options.add_arguments(parser := argparse.ArgumentParser(exit_on_error=False))
        parser.add_argument("--ckpt_dir")
        typed_dir = args.ckpt_dir
        for name, value in options.edited_defaults(pins, _clean_env(pins), extra).items():
            if name == "model_name":  # The check of the weights reads this flag. A later one, if typed, wins.
                extra[:0] = ["--model_name", value]
            elif getattr(args, name) is None:
                # Skip defaults that the design command doesn't accept.
                with contextlib.suppress(argparse.ArgumentError):
                    parser.parse_args([f"--{name}={value}"], args)
                    report.log(f"Your copy of PXDesign sets the default --{name} to {value}")
        if args.ckpt_dir != typed_dir:
            _complete_ckpt_dir(args, extra, pins["weights"])


def cmd_design(args) -> int:
    from . import host, stack, stamps, outputs, infer_loop

    mode = _resolve_mode(args)
    pins = stack.read_pins()
    extra = list(getattr(args, "extra", None) or [])
    out_dir, tasks = args.out_dir, os.path.normpath(args.tasks)
    # Unlike upstream, follow symlinks before resolving `..` in the input path.
    if (
        mode in ("fast", "big")
        and os.path.exists(args.tasks)
        and os.path.realpath(tasks) != os.path.realpath(args.tasks)
    ):
        tasks = os.path.relpath(
            os.path.join(os.path.realpath(os.path.dirname(args.tasks)), os.path.basename(args.tasks))
        )
    t0 = time.perf_counter()
    if mode == "off":
        _follow_upstreams_edits(args, extra, pins)
    args.N_sample = stamps.option_value(extra, "sample_diffusion.N_sample") or args.N_sample
    st = options.from_args(args, pins=pins)
    n_sample = int(st.values["N_sample"])
    infer_loop.warn_of_failed_weights(args.ckpt_dir)
    if mode == "off":
        cmd = stock_command(
            stack.tree_home(), tasks, out_dir, opts=st, det=args.det, ckpt_dir=args.ckpt_dir, extra=extra
        )
        env = _clean_env(pins, det=args.det)
        options.apply_layernorm_env(st, env)  # Protenix reads LAYERNORM_TYPE at import.
        rep = stack.activate("off")
        existed = outputs.dumped_pairs(out_dir)  # Outputs that already exist, which upstream skips.
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            report.log(f"stock caller: {' '.join(cmd)}")
        from opt_core.process import sigterm_on_parent_exit

        rc = subprocess.call(cmd, env=env, preexec_fn=sigterm_on_parent_exit())
        proof_path = os.path.join(out_dir, outputs.STOCK_PROOF_NAME)
        proof = None
        if os.path.isfile(proof_path):
            with open(proof_path, "r", encoding="utf-8") as fh:
                proof = json.load(fh)
        # Use the given seeds, else any that the subprocess recorded.
        summ = outputs.summarize(
            out_dir,
            tasks,
            list(st.seeds) or ((proof or {}).get("run") or {}).get("seeds") or (proof or {}).get("seeds_run"),
            n_sample,
            existed=existed,
        )
        timings = _timings(
            summ, time.perf_counter() - t0, (proof or {}).get("run", {}).get("load_s") if proof else None
        )
        v = _conclude(
            "off",
            rc,
            summ,
            [],
            timings,
            out_dir,
            notes=[f"{outputs.STOCK_PROOF_NAME} written by the mode off subprocess of this run"] if proof else None,
        )
        if not summ["nothing_ran"]:  # If upstream skipped the whole job, keep the earlier run's manifest.
            manifest.write(
                out_dir,
                rep,
                mode="off",
                command="design",
                argv=sys.argv[1:],
                exit_code=v["exit_code"],
                options=st.as_dict(),
                outputs=summ,
                timings=timings,
                stock_proof={
                    "path": proof_path,
                    **{
                        k: proof.get(k)
                        for k in (
                            "det", "route", "layernorm_class", "layernorm_kind", "layernorm_source", "layernorm_env",
                            "deviations", "violations",
                        )
                    },
                }
                if proof
                else {"path": proof_path, "missing": True},
                stamps=(proof or {}).get("stamps"),
                extra={"incomplete": v["incomplete"]},
            )
        return v["exit_code"]
    try:
        stack.activate(mode, strict=True)
    except stack.ActivationError:
        return EXIT_NOT_ACTIVE
    # Check that the weights and CCD cache exist. Nothing is downloaded.
    pre = infer_loop.preflight(pins, args.ckpt_dir, out_dir, stamps.option_value(extra, "model_name"))
    options.apply_layernorm_env(st, os.environ)  # LAYERNORM_TYPE must be set before Protenix is imported.
    build_start = time.perf_counter()
    host.load_fast_layernorm()
    build_s = time.perf_counter() - build_start
    ckpt_dir = args.ckpt_dir or os.environ.get(infer_loop.CKPT_ENV)
    argv = infer_loop.upstream_argv(tasks, out_dir, ckpt_dir, st.argv(), st.seeds_arg(), extra)
    existed = outputs.dumped_pairs(out_dir)
    rc, res, stamps_rec = EXIT_OK, None, None
    try:
        with host.design_process():
            res = infer_loop.run(argv, list(st.seeds), args.det, log=report.log)
        stamps_rec = infer_loop.split_stamps(res)
    except stack.ActivationError as e:
        if not (stack.status() or {}).get("refusal_logged"):
            report.log(f"NOT ACTIVE: {e}")
        rc = EXIT_NOT_ACTIVE
    except SystemExit as e:
        if isinstance(e.code, str):
            raise
        rc = int(e.code) if isinstance(e.code, int) else EXIT_FAIL
    # Fall back to the given seeds if the run stopped early.
    summ = outputs.summarize(out_dir, tasks, (res or {}).get("seeds") or list(st.seeds), n_sample, existed=existed)
    census = stack.exit_census(produced=summ["produced"])  # Check that the mode's optimizations took effect.
    load_s = (res or {}).get("load_s")
    timings = _timings(summ, time.perf_counter() - t0, None if load_s is None else load_s + build_s)
    v = _conclude(mode, rc, summ, census["problems"], timings, out_dir)
    if not summ["nothing_ran"]:
        manifest.write(
            out_dir,
            stack.status(),
            mode=mode,
            command="design",
            argv=sys.argv[1:],
            exit_code=v["exit_code"],
            options=st.as_dict(),
            outputs=summ,
            timings=timings,
            stamps=stamps_rec,
            extra={
                "preflight": pre,
                "upstream_argv": argv,
                "run": res,
                "det": int(args.det),
                "package_census": census["package_census"],
                "package_gate": census["problems"],
                "precision": census["precision"],
                "incomplete": v["incomplete"],
            },
        )
    return v["exit_code"]


def _conclude(mode: str, rc: int, summ: dict, problems, timings: dict, out_dir: str, notes=None) -> dict:
    """Decide the design command's exit code and log the result line."""
    incomplete = None if summ.get("complete") else f"designs {summ.get('n_designs')}/{summ.get('expected')}"
    v = _core_report.verdict(rc, {"partial": list(problems)}, allow_partial=False, incomplete=incomplete)
    if problems:
        sentences = "; ".join(str(p) for p in problems)
        if rc == EXIT_OK and v["exit_code"] == EXIT_NOT_ACTIVE:
            report.log(f"NOT ACTIVE: optimization runtime check failed: {sentences}. Exit code {EXIT_NOT_ACTIVE}")
        else:
            report.log(
                f"optimization runtime issues (exit code {v['exit_code']} is set by "
                f"{'the INCOMPLETE count' if rc == EXIT_OK else 'the run'}): {sentences}"
            )
    report.log_done(
        dict(
            timings,
            mode=mode,
            n_designs=summ.get("n_designs"),
            n_tasks=summ.get("n_tasks"),
            n_seeds=summ.get("n_seeds"),
            out_dir=out_dir,
            scope=summ.get("scope"),
            expected=summ.get("expected"),
            skipped_existing=summ.get("skipped_existing"),
            n_pairs=summ.get("n_pairs"),
            nothing_ran=summ.get("nothing_ran"),
            complete=summ.get("complete"),
            nothing_ran_notes=list(notes or []),
        )
    )
    return v


TIMINGS_NOTE = (
    "s_per_design and s_per_task cover only the sampling phase (wall_s minus load_s). load_s is the one-time cost of "
    "imports, CCD, checkpoint and, if it is not cached yet, the fast LayerNorm build (run warm first). No per-design "
    "figure is given when load_s cannot be measured (the console script in a subprocess)"
)


def _timings(summ: dict, wall: float, load_s) -> dict:
    """Return wall, load and sampling times."""
    n_designs, n_tasks = summ.get("n_designs") or 0, summ.get("n_tasks") or 0
    known = load_s is not None
    sampling = (wall - load_s) if known else None
    per_design = round(sampling / n_designs, 3) if (known and n_designs) else None
    per_task = (
        round(sampling / (n_tasks * max(1, summ.get("n_seeds") or 1)), 3) if (known and n_tasks and n_designs) else None
    )
    return {
        "wall_s": round(wall, 2),
        "load_s": (round(load_s, 2) if known else None),
        "sampling_s": (round(sampling, 2) if known else None),
        "s_per_design": per_design,
        "s_per_task": per_task,
        "note": TIMINGS_NOTE,
    }


def cmd_check(args) -> int:
    from . import stack
    from .modes import lever_table

    mode = _resolve_mode(args)
    rep = stack.activate(mode, dry_run=True)
    pins_rep = stack.pins_report()
    if (
        rep.get("would_refuse")
        or not pins_rep.get("pinned")
        or (pins_rep.get("stack") or {}).get("differs")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        report.log(stack.pins_line(pins_rep))
    else:
        report.log("Check finished.")
    if args.json:
        out = dict(rep, pins_check=pins_rep, lever_table=lever_table())
        print(json.dumps(out, indent=1, default=str))
    return EXIT_NOT_ACTIVE if rep.get("would_refuse") else EXIT_OK


def cmd_warm(args) -> int:
    from . import warm

    mode = _resolve_mode(args)
    res = warm.run(
        mode,
        out_dir=args.out_dir,
        timeout=args.timeout,
        n_sample=args.N_sample,
        echo=not args.no_echo,
        keep=bool(args.out_dir),
    )
    if res["status"] != "PASS" or res.get("reason") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(warm.summary_line(res), file=sys.stderr)
    else:
        print(f"{report.PREFIX} Warm-up finished.", file=sys.stderr, flush=True)
    if res["status"] == "PASS":
        return EXIT_OK
    return EXIT_NOT_ACTIVE if (res.get("exit_code") == EXIT_NOT_ACTIVE and not res.get("killed")) else EXIT_FAIL


def main(argv=None) -> int:
    ap = build_parser()
    args, rest = ap.parse_known_args([x for x in (sys.argv[1:] if argv is None else argv) if x != "--"])
    if not args.command:
        print(USAGE, file=sys.stderr)
        return EXIT_USAGE
    if rest and args.command != "design":
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "design":
        args.extra = rest  # Forward unrecognized arguments to `pxdesign infer`.
    return {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
