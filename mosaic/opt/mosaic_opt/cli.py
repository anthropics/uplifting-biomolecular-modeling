"""Command-line interface for the Mosaic kit.

Usage:
    python -m mosaic_opt {design,check,warm} [--mode MODE] ...

`design` runs one binder design, `check` reports a mode's plan without running it, and `warm`
prepares a shape's caches.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import sys

from . import __version__, det, driver, inputs, outputs, report, settings, stack, warm
from .levers import ENV_LEVERS_OFF
from .modes import DEFAULT_MODE, MODES, describe_line, resolve, unknown_mode_message

PROG = "python -m mosaic_opt"
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE
from .report import allow_partial, exit_for

KERNEL_FAILED = re.compile(r"^[\w.]+Error: .*(Shared memory size limit|Triton|Pallas|ptxas).*", re.M)
USAGE = f"""usage: {PROG} <command> [options]

commands:
  design               Design one binder. Writes results.json, pssm_seed<S>.npz and
                       refold_seed<S>.npz to <out>/<tag>/.
  check                Check the installation, cache and GPU without running a design.
  warm                 Download any missing weights and fill the cache for these inputs.
                       For mode exact, run this once for each set of inputs and GPU type.

modes (--mode M, or MOSAIC_OPT; the default is {DEFAULT_MODE}, or exact for warm):
  fast                 Fastest, with small numerical differences from the original.
  exact                The original's arithmetic, with a faster start.
  big                  Lowest GPU memory, for large inputs. Small numerical differences, as in fast.
  off                  The original mosaic, with no optimizations.

inputs (all commands):
  --target-fasta FILE  FASTA file with one target sequence. Default is the example target, barstar.
  --first-record       Use the first sequence of a FASTA file that has several.
  --msa FILE|empty     The target's alignment (.a3m or Boltz .csv), or "empty" to run without one.
                       Required with --target-fasta.
  --epitope LIST       Target residues that the binder should contact, numbered from 1, such as
                       12,15,40-48. Applies to every copy of the target.
  --binder-length L    Number of residues in the binder. Default is 80.
  --target-copies N    Number of copies of the target. Default is 1.

other options:
  --out DIR            Output directory (required for design, optional for warm).
  --seed S             Random seed (design, warm). By default, design draws one and warm uses 0.
  --det 0|1            Use 1 for unbuffered log output (design, warm). Default is 0.
  --tag T              Name of the output subdirectory (design).
  --steps1 N           Number of steps in the first stage (design). Default is 75.
  --steps2 N           Number of steps in the second stage (design). Default is 50.
  --allow-partial      Don't exit with 3 if results.json has no record of an optimization.
  --json               Print the full report as JSON (check).

environment variables:
  MOSAIC_CACHE_DIR       Directory with the Boltz-2 weights.
  MOSAIC_OPT_CACHE_ROOT  Directory for compiled programs and saved features.
  MODEL_OPT              This repository's mosaic/ directory, if it isn't found automatically.

exit codes: 0 success, 1 failure, 2 usage error, 3 the mode could not be enabled, or results.json
has no record of an optimization (see partial= on the DONE line). A lost speed-up only gives a warning.
"""


class CliError(Exception):
    def __init__(self, msg, code=EXIT_USAGE):
        super().__init__(msg)
        self.code = code


COLD_SHAPE_REASON = "shape not warm: run.sh warm"
P1_MODE = next(m for m in MODES if stack.mode_needs(m)["populate"])  # Default mode for `warm`, currently `exact`.


def _mode_arg(value):
    m = (value or os.environ.get(stack.ENV_MODE) or DEFAULT_MODE).strip().lower()
    if m not in MODES:
        raise CliError(unknown_mode_message(m))
    return m


def _add_common(ap):
    ap.add_argument("--mode", default=None)
    ap.add_argument("--binder-length", type=int, default=None)
    ap.add_argument("--target-copies", type=int, default=None)
    ap.add_argument("--target-fasta", default=None)
    ap.add_argument("--first-record", action="store_true")
    ap.add_argument("--msa", default=None)
    ap.add_argument("--epitope", default=None)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog=PROG, add_help=False, usage=USAGE)
    ap.add_argument("-h", "--help", action="store_true")
    sub = ap.add_subparsers(dest="command")
    d = sub.add_parser("design", add_help=False)
    _add_common(d)
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int)
    d.add_argument("--tag", default=None)
    d.add_argument("--steps1", type=int, default=None)
    d.add_argument("--steps2", type=int, default=None)
    d.add_argument("--det", choices=("0", "1"), default=str(det.DEFAULT_LEVEL))
    d.add_argument("--allow-partial", action="store_true")
    c = sub.add_parser("check", add_help=False)
    _add_common(c)
    c.add_argument("--allow-partial", action="store_true")
    c.add_argument("--json", action="store_true")
    w = sub.add_parser("warm", add_help=False)
    _add_common(w)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--out", default=None)
    w.add_argument("--det", choices=("0", "1"), default=str(det.DEFAULT_LEVEL))
    w.add_argument("--allow-partial", action="store_true")
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        raise CliError(USAGE)
    if a.help or not a.command:
        raise CliError(USAGE, EXIT_OK if a.help else EXIT_USAGE)
    return a


def _shape(a):
    try:
        shape = inputs.shape_from_args(
            a.binder_length,
            a.target_copies,
            settings.driver_defaults(stack.kit_home()),
            target_fasta=a.target_fasta,
            msa=a.msa,
            kit_home=stack.kit_home(),
            first_record=a.first_record,
            epitope=a.epitope,
        )
    except (ValueError, FileNotFoundError) as e:
        # Input errors are usage errors (exit 2), raised before any model work.
        raise CliError(str(e))
    if a.target_fasta and a.msa is None:
        raise CliError(
            "--target-fasta needs --msa (the original method uses an MSA of the target). To run "
            "without one, give --msa empty"
        )
    return shape


def _tag(a, mode, shape):
    return a.tag or f"{mode}_{shape.key}_s{a.seed}"


def cmd_design(a) -> int:
    mode = _mode_arg(a.mode)
    lv = det.level(a.det)
    shape = _shape(a)
    kit = stack.kit_home()
    eff = settings.effective(kit, a.steps1, a.steps2)
    if a.steps2 is not None and a.steps2 < 1:
        raise CliError(
            "--steps2 must be at least 1, since the second stage turns each position's mixture of amino acids into one",
            EXIT_USAGE,
        )
    out_dir = stack.absolute(a.out)
    os.makedirs(out_dir, exist_ok=True)
    if a.seed is None:
        a.seed = secrets.randbelow(2**31)
        report.log(f"{report.PREFIX} No --seed given, so using --seed {a.seed}")
    tag = _tag(a, mode, shape)
    why = det.precision_refusal()
    if why:
        raise CliError(why, EXIT_NOT_ACTIVE)
    p = stack.pins()
    # The pin check applies to mode `off` too.
    ok, pin_detail, why = stack.pins_gate(p, force=bool(os.environ.get(stack.ENV_FORCE)))
    if not ok:
        raise CliError(why, EXIT_NOT_ACTIVE)
    why, notes = stack.data_path_gate()
    if why:
        raise CliError(why, EXIT_USAGE)
    if mode != "off":
        try:
            off = stack.levers_off()  # Optimizations disabled by MODEL_OPT_LEVERS_OFF.
        except stack.ActivationError as e:
            raise CliError(str(e), EXIT_NOT_ACTIVE) from None
        needs = stack.mode_needs(mode, off)
        rep = stack.activate(mode, dry_run=True, shape=shape)
        if rep.get("would_refuse"):
            rep["reason"] = rep["would_refuse"]
            rep["dry_run"] = False
            report.log_activation(rep)
            return EXIT_NOT_ACTIVE
        root = stack.cache_root()
        pinned = needs["p1_form"] == "pinned"
        # Skip the compilation cache if no cache root is set.
        aside = stack.P1_ASIDE_REASON if (needs["p1"] and not root) else None
        if aside and pinned:
            report.warn_unrepeatable(aside)
        # Precomputed input features written by `warm` for this shape.
        feats = inputs.features_path(root, shape) if needs["features"] and root else None
        fs = inputs.features_state(feats)
        d = None
        if needs["p1"] and not aside:
            # `fast` and `big` each fill their own cache directory on first use.
            d = inputs.p1_dir(root, shape) if pinned else inputs.p1_dir(root, shape, mode)
            if not pinned:
                aside = stack.transparent_dir_unusable(d)  # Skip the cache if the directory can't be created.
                d = None if aside else d
        st = stack.p1_state(d, needs["p1_form"] or "pinned")
        cold = {}
        if (needs["features"] and not fs["present"]) or (pinned and not st["autotune_present"]):
            # An unwarmed shape is a cache miss, not an error: compile and featurize as upstream does.
            why = COLD_SHAPE_REASON
            cold = {l: why for l in ("P1", "P3") if l in stack.KIT_MODES[mode]["levers"]}
            report.log(
                f"{report.PREFIX} No finished warm-up for {shape.key} in {root or stack.ENV_CACHE_ROOT} (features "
                f"{'present' if fs['present'] else 'absent'}, autotune file "
                f"{'present' if st['autotune_present'] else 'absent'}). Running without {','.join(cold)}, so this "
                "design compiles and computes features as the original does. To fill the cache, run `bash run.sh "
                f"warm --mode {mode}` with the same inputs."
            )
            d = None
            feats = None
            st = stack.p1_state(None, "pinned")
            fs = inputs.features_state(None) if "P3" in cold else fs
        res = resolve(
            mode,
            cache_dir=st["cache_dir"] if needs["p1"] else None,
            features=feats if needs["features"] else None,
            features_sha=fs["sha256"] if needs["features"] else None,
            phase="warm",
            levers_off=off,
            p1_aside=aside,
            aside=cold,
        )
        argv, env, cnotes = driver.compose(
            res,
            seed=a.seed,
            out_dir=out_dir,
            tag=tag,
            shape_flags=shape.flags(),
            settings_flags=settings.flags(eff),
            det_level=lv,
        )
        aside = aside or cold.get("P1")
        p1_rep = (
            (dict(st, autotune="load") if pinned else dict(st))
            if (needs["p1"] and not aside)
            else ({"aside": aside} if aside else {})
        )
        act = dict(
            rep,
            active=True,
            dry_run=False,
            route="driver",
            row=res.row,
            row_line=describe_line(res),
            levers_applied=list(res.levers),
            levers_unavailable=[],
            partial=False,
            p1=p1_rep,
            features=fs if needs["features"] else None,
            env=res.env,
            flags=res.flags,
            levers_off=list(res.levers_off),
            levers_aside=dict(res.aside),
            notes=list(rep.get("notes") or []) + [n for n in res.notes if n not in (rep.get("notes") or [])],
        )
        report.log_activation(act)
        if dropped := [name for name in cnotes["dropped"] if not name.startswith("MOSAIC_OPT")]:
            report.log(
                f"{report.PREFIX} These environment variables are not passed to the design process: {','.join(dropped)}"
            )
        rc, killed = driver.launch(
            argv, env, cwd=cnotes["cwd"], timeout=None, on_line=lambda s: report.log(report.relay(s))
        )
        results = outputs.read_results(out_dir, tag)
        failure = KERNEL_FAILED.search((results or {}).get("error", "")) if rc == 1 else None
        if failure and (kernels := [lever for lever in ("K1", "F8", "F9") if lever in res.levers]):
            report.warn_slower(", ".join(kernels), f"will be off for a second try after this error ({failure[0]})")
            os.environ[ENV_LEVERS_OFF] = ",".join([*off, *kernels])
            return cmd_design(a)
        run = outputs.run_summary(results)
        shown = outputs.classify(results)
        # Requested optimizations that results.json has no record of.
        missing = (
            [k for k in res.levers if not (shown.get(k) or outputs.lost(results, k))]
            if rc == 0 and not killed and results
            else []
        )
        incomplete = outputs.incomplete(rc, killed, results)  # Set if the driver exited 0 without writing results.
        act.update(levers_fallback=missing, partial=bool(missing), levers_record=outputs.levers_record(results))
        allowed = allow_partial(a.allow_partial)
        exit_code = exit_for(
            rc, killed or bool(incomplete), act, allowed, what=f"see {outputs.results_path(out_dir, tag)}"
        )
        report.register_exit_tally(
            lambda: report.tally_line(mode, "driver", st["cache_dir"], autotune=st["autotune"], why_none=aside)
        )
        report.log(report.done_line(mode, run, out_dir, exit_code, act, incomplete))
        if incomplete:
            report.log(
                f"{report.PREFIX} design FAILED: the design process finished without writing "
                f"{outputs.results_path(out_dir, tag)}"
            )
        return exit_code
    # Mode `off`: run upstream in a clean subprocess.
    res = resolve("off")
    argv, env, cnotes = driver.compose(
        res,
        seed=a.seed,
        out_dir=out_dir,
        tag=tag,
        shape_flags=shape.flags(),
        settings_flags=settings.flags(eff),
        det_level=lv,
    )
    cmd = [
        argv[0], "-s", "-m", "mosaic_opt.stock_design", "--driver", argv[1], "--pins", stack.pins_path(), "--",
    ] + argv[2:]
    # Let the subprocess import the same mosaic_opt and opt_core as this process.
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    import opt_core

    core_parent = os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(
        [pkg_parent, core_parent] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    # Check the installed `mosaic.fast` files, which the driver imports even in mode `off`.
    fc = stack.installed_fast_check(kit)
    if not fc["clean"]:
        raise CliError(stack.installed_fast_refusal(fc), EXIT_NOT_ACTIVE)
    act = {
        "active": False,
        "mode": "off",
        "route": "driver",
        "row": res.row,
        "row_line": describe_line(res),
        "levers_applied": [],
        "levers_unavailable": [],
        "partial": False,
        "p1": {},
        "gpu": stack.gpu_identity(),
        "upstream": stack.upstream_versions(),
        "package_version": __version__,
        "pins": pin_detail,
        "kit_install": fc,
        "reason": "mode off runs the original mosaic",
        "notes": notes,
        "forced": stack.forced_word(pin_detail) if os.environ.get(stack.ENV_FORCE) else None,
    }
    report.log_activation(act)
    report.log(
        f"{report.PREFIX} stock subprocess: {' '.join(cmd[:5])} ... (env stripped of "
        f"{','.join(stack.stock_env_absent(p))}; dropped {','.join(cnotes['dropped']) or 'nothing'})"
    )
    if dropped := [name for name in cnotes["dropped"] if not name.startswith("MOSAIC_OPT")]:
        report.log(
            f"{report.PREFIX} These environment variables are not passed to the design process: {','.join(dropped)}"
        )
    rc, killed = driver.launch(cmd, env, cwd=cnotes["cwd"], timeout=None, on_line=lambda s: report.log(report.relay(s)))
    results = outputs.read_results(out_dir, tag)
    run = outputs.run_summary(results)
    shown = outputs.classify(results)
    on = [k for k, v in shown.items() if v]
    if on:
        report.log(
            f"{report.PREFIX} WARNING: the mode is off, but the results show that {','.join(on)} ran (see "
            f"{outputs.results_path(out_dir, tag)})"
        )
    incomplete = outputs.incomplete(rc, killed, results)
    exit_code = EXIT_FAIL if (killed or rc != 0 or incomplete) else EXIT_OK
    report.register_exit_tally(lambda: report.tally_line("off", "driver", None))
    report.log(report.done_line("off", run, out_dir, exit_code, act, incomplete))
    if incomplete:
        report.log(
            f"{report.PREFIX} design FAILED: the design process finished without writing "
            f"{outputs.results_path(out_dir, tag)}"
        )
    return exit_code


def cmd_check(a) -> int:
    mode = _mode_arg(a.mode)
    shape = _shape(a)
    rep = stack.activate(mode, dry_run=True, shape=shape)
    allowed = allow_partial(a.allow_partial)
    if rep.get("partial"):
        rep["allow_partial"] = allowed
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    report.log_activation(rep)
    if rep.get("would_refuse"):
        return EXIT_NOT_ACTIVE
    return exit_for(0, False, rep, allowed, what="check")


def cmd_warm(a) -> int:
    mode = _mode_arg(a.mode or os.environ.get(stack.ENV_MODE) or P1_MODE)
    lv = det.level(a.det)
    shape = _shape(a)
    why = det.precision_refusal()
    if why:
        raise CliError(why, EXIT_NOT_ACTIVE)
    rep = stack.activate(mode, dry_run=True, shape=shape)
    # Ignore dry-run errors that `warm` fixes or reports itself.
    would = [
        w
        for w in (rep.get("would_refuse_all") or [])
        if "not warm" not in w and stack.WEIGHTS_MISSING_MARKER not in w and stack.P1_ASIDE_REASON not in w
    ]
    if would:
        rep["reason"] = would[0]
        rep["dry_run"] = False
        report.log_activation(rep)
        return EXIT_NOT_ACTIVE
    try:
        res = warm.warm(
            mode,
            shape,
            seed=a.seed,
            out_dir=a.out,
            det_level=lv,
            log=report.log,
            allow_partial=allow_partial(a.allow_partial),
        )
    except warm.AlreadyWarm as e:
        raise CliError(str(e), EXIT_USAGE)
    except (ValueError, stack.ActivationError) as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE)
    report.log(warm.summary_line(res))
    return res.get("exit", EXIT_FAIL)


COMMANDS = {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}


def main(argv=None) -> int:
    stack._disarm_autoload()  # Otherwise MOSAIC_OPT would start JAX here and take the design's GPU memory.
    try:
        a = parse_args(argv)
        return COMMANDS[a.command](a)
    except CliError as e:
        stream = sys.stdout if e.code == EXIT_OK else sys.stderr
        print(
            str(e)
            if e.code in (EXIT_OK, EXIT_USAGE) and str(e).startswith("usage:")
            else f"{report.PREFIX} {'NOT ACTIVE: ' if e.code == EXIT_NOT_ACTIVE else ''}{e}",
            file=stream,
            flush=True,
        )
        return e.code
    except FileNotFoundError as e:
        print(f"{report.PREFIX} {e}", file=sys.stderr, flush=True)
        return EXIT_NOT_ACTIVE
