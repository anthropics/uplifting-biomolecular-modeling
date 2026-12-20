"""Run BindCraft binder designs with the ColabDesign optimizations, or check a mode.

Usage:
    python -m colabdesign_opt {design,check,warm} ...

Set the mode with --mode or COLABDESIGN_OPT. If both are set, they must agree.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from typing import List, Optional

from . import driver, evidence, inputs, modes, names, outputs, report, settings, stack

PROG = "colabdesign-opt"
ENV_PARAMS = "COLABDESIGN_PARAMS_DIR"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    report.EXIT_OK,
    report.EXIT_FAIL,
    report.EXIT_USAGE,
    report.EXIT_NOT_ACTIVE,
)


class CliError(Exception):
    def __init__(self, msg: str, code: int = EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog=PROG, description="Run BindCraft's binder design step with a faster ColabDesign.")
    sub = ap.add_subparsers(dest="command", required=True)

    d = sub.add_parser("design", help="design one binder (one BindCraft trajectory)")
    d.add_argument(
        "--mode", default=None, help=f"{'|'.join(modes.MODES)} (default: {modes.ENV} or {modes.DEFAULT_MODE})"
    )
    d.add_argument("--starting-pdb", required=True, help="target PDB file (BindCraft's starting_pdb)")
    d.add_argument("--chains", required=True, help="target chain(s): A or A,B,C (BindCraft's chains)")
    d.add_argument("--binder-len", type=int, required=True, help="binder length in residues (a single number)")
    d.add_argument(
        "--target-hotspot-residues",
        default=None,
        help=(
            "hotspot residues in BindCraft's format, such as '56', '31,33,57', 'A31,A33' or 'A1-10,56' (default: none)"
        ),
    )
    d.add_argument("--seed", type=int, default=None, help="the design's seed (default: random)")
    d.add_argument(
        "--advanced",
        default=None,
        metavar="FILE",
        help=(
            "BindCraft advanced settings file (default: "
            "stock/src/bindcraft/settings_advanced/default_4stage_multimer.json)"
        ),
    )
    d.add_argument(
        "--filters",
        default=None,
        metavar="FILE",
        help=(
            "BindCraft filters file; it rejects no design here (default: "
            "stock/src/bindcraft/settings_filters/default_filters.json)"
        ),
    )
    d.add_argument("--out", required=True, help="output directory (created)")
    d.add_argument(
        "--params-dir",
        default=None,
        help=(
            f"AlphaFold weights directory (default: af_params_dir in the --advanced file, then {ENV_PARAMS}, "
            "then stock/src/bindcraft)"
        ),
    )
    d.add_argument(
        "--binder-name",
        default="design",
        help="binder name; the trajectory is named <binder-name>_l<binder-len>_s<seed>",
    )

    c = sub.add_parser("check", help="check the installation, GPU and weights without running a design")
    c.add_argument("--mode", default=None)
    c.add_argument("--json", action="store_true", help="print the full report as JSON")
    c.add_argument(
        "--params-dir", default=None, help=f"AlphaFold weights directory to verify by checksum (default: {ENV_PARAMS})"
    )

    w = sub.add_parser(
        "warm", help="run one design (default: BindCraft's example) to fill the compile cache and report startup times"
    )
    w.add_argument("--mode", default=None)
    w.add_argument("--out", required=True, help="output directory; files are written to <out>/warm/")
    w.add_argument(
        "--params-dir",
        default=None,
        help=f"AlphaFold weights directory (default: {ENV_PARAMS}, then stock/src/bindcraft)",
    )
    w.add_argument(
        "--starting-pdb",
        default=None,
        help="target PDB file to use instead of the example (requires --chains and --binder-len)",
    )
    w.add_argument("--chains", default=None)
    w.add_argument("--binder-len", type=int, default=None)
    w.add_argument("--seed", type=int, default=0)

    try:
        return ap.parse_args(argv)
    except SystemExit as e:
        raise CliError("usage", EXIT_USAGE if e.code else EXIT_OK)


def _mode_arg(mode: Optional[str]) -> Optional[str]:
    env = modes.mode_from_env()
    if mode and env and mode.strip().lower() != env:
        raise CliError(
            f"--mode {mode} disagrees with {modes.ENV}={env} in the environment. Remove one of them.", EXIT_USAGE
        )
    return mode or env


def _holds_weights(root: str) -> bool:
    return os.path.isdir(os.path.join(root, "params")) or bool(
        glob.glob(os.path.join(glob.escape(root), "params_model_*"))
    )


def _params_dir(arg: Optional[str], in_settings: Optional[str] = None) -> str:
    """Return the AlphaFold params root, defaulting to BindCraft's folder.

    The default follows functions/generic_utils.py:241-242.
    """
    v = arg or in_settings or os.environ.get(ENV_PARAMS) or os.path.join(stack.tree_home(), "stock", "src", "bindcraft")
    if not _holds_weights(v):
        raise CliError(
            f"the weights folder {v} has no params/ directory and no params_model_* files. Set the folder with "
            f"--params-dir, af_params_dir in the --advanced file, or {ENV_PARAMS} (the first one set is used)",
            EXIT_USAGE,
        )
    return names.absolute(v)


def _resolve(mode) -> modes.Resolved:
    try:
        return modes.resolve(_mode_arg(mode))
    except ValueError as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE)


def cmd_check(a) -> int:
    res = _resolve(a.mode)
    rep = stack.activate(res.mode, route="check", dry_run=True, settings=settings.NAME)
    report.log(report.active_line(rep))
    params = a.params_dir or os.environ.get(ENV_PARAMS)
    if params and _holds_weights(params):  # Check weight checksums against pinned values without failing.
        cert, unc = weights_words(names.absolute(params), cached=False)
        rep["weights"] = cert + unc
        for line in cert + unc:
            report.log(line)
    else:
        report.log(f"weights=not checked (set --params-dir or {ENV_PARAMS} to the directory that contains params/)")
    if a.json:
        print(json.dumps(rep, indent=1, default=str))
    return EXIT_OK if rep.get("active") else EXIT_NOT_ACTIVE


def check_pins_module():
    """Return the `check_pins` module and the pinned values."""
    return stack.load_check_pins(), stack.pins()


def weights_words(params_dir: str, cached: bool = True) -> tuple:
    """Check the weights against their pinned checksums and return (OK lines, warning lines)."""
    m, pins = check_pins_module()
    _absent, detail = m.check_weights(pins, params_dir, cache=m.WEIGHTS_CACHE if cached else None)
    return m.weights_lines(detail)


def _kernel_error(result: dict) -> Optional[str]:
    """Return the error message if the design failed to build a GPU kernel in its first step."""
    if any(re.match(r"\d+ models ", line) for line in result["lines"]):
        return None
    error = "\n".join(
        line for line in result["lines"] if not line.startswith(("[", "NAMED_FALLBACK:", "UNCOVERED_CELL:"))
    ).partition("Traceback (most recent call last)")[2]
    if (
        result["exit_code"] != 1
        or re.search("CUDA_ERROR|Out of memory", error)
        or not re.search(r"/pallas\w*/|Triton|ptxas|Shared memory", error)
    ):
        return None
    return (re.findall(r"^[\w.]+: .*", error, re.M) or ["see the error above"])[-1][:300]


def design(a) -> dict:
    """Run one binder design in a subprocess and return its record."""
    res = _resolve(a.mode)
    try:
        S = settings.load(stack.tree_home(), a.advanced, a.filters)
    except settings.SettingsError as e:
        raise CliError(str(e), EXIT_NOT_ACTIVE)
    params_dir = _params_dir(a.params_dir, S["advanced"].get("af_params_dir"))
    try:
        tgt = inputs.target(a.starting_pdb, a.chains)
    except (ValueError, FileNotFoundError) as e:
        raise CliError(str(e), EXIT_USAGE)
    for warning in inputs.misread(tgt, a.target_hotspot_residues):
        report.log(f"WARNING: {warning}")
    if a.seed is None:
        a.seed = random.randrange(999999)
    out_dir = names.absolute(a.out)
    os.makedirs(out_dir, exist_ok=True)
    case = inputs.case(
        tgt, a.binder_len, a.seed, res.mode, settings.iteration_counts(S["advanced"]), hotspot=a.target_hotspot_residues
    )
    rep = stack.activate(res.mode, route="subprocess", dry_run=True, settings=S["name"])
    report.log(report.active_line(rep))
    rec = {
        "exit_code": EXIT_NOT_ACTIVE,
        "activation": rep,
        "case": case,
        "mode": res.mode,
        "levers": list(res.levers),
        "evidence": None,
        "verdict": {"partial": {}, "gated": {}, "skipped": {}},
        "runs": [],
        "files": {},
        "out_dir": out_dir,
    }
    if not rep.get("active"):
        return rec
    out_dir, _reserved = outputs.claim(out_dir)
    if out_dir != rec["out_dir"]:
        rec["out_dir"] = out_dir
        report.log(f"NOTE: another run is using --out, so this one writes to {out_dir}")
    report.log(report.run_line(case))
    for line in weights_words(params_dir)[1]:  # Warn about unpinned weights but continue the design.
        report.log(line)
    if a.filters:
        report.log("NOTE: --filters rejects no design here, because this command runs only BindCraft's design step.")
    hotspot_args = ["--target-hotspot-residues", a.target_hotspot_residues] if a.target_hotspot_residues else []
    # Pass any given settings files by absolute path.
    settings_args = [
        *(["--advanced", S["path"]] if a.advanced else []),
        *(["--filters", S["filters"]] if a.filters else []),
    ]
    script_args = [
        "--starting-pdb", tgt.path, "--chains", ",".join(tgt.chains), "--binder-len", str(a.binder_len),
        *hotspot_args, "--seed", str(a.seed), "--params-dir", params_dir, "--out", out_dir,
        "--binder-name", a.binder_name, *settings_args,
    ]
    if kept := outputs.keep_earlier(out_dir):
        report.log(f"NOTE: --out already contained a design. A copy is in {kept}")

    def launch():
        argv, env, notes = driver.compose(res, script_args, out_dir=out_dir)
        if S["advanced"].get("dssp_path"):
            env["PWD"] = os.getcwd()  # Relative `dssp_path` resolves from the caller's directory.
        # Run in configs/ to keep the user's files off sys.path, since Python 3.10 has no PYTHONSAFEPATH.
        ours = os.path.join(stack.tree_home(), "configs")
        return driver.launch(
            argv,
            {**env, "MODEL_OPT_VERBOSE": "1"},
            echo=report.echo,
            cwd=ours,
            log_path=os.path.join(out_dir, names.RUN_LOG),
            timeout=None,
        )

    result = launch()
    if res.mode == "fast" and (cause := _kernel_error(result)):
        os.replace(os.path.join(out_dir, names.RUN_LOG), os.path.join(out_dir, "run.fast.log"))
        report.log(
            "WARNING: a GPU kernel could not be built (see run.fast.log), so the design starts again in mode exact, "
            f"which is slower. Cause: {cause}"
        )
        res = modes.resolve("exact")
        rec.update(
            mode=res.mode,
            levers=list(res.levers),
            activation=stack.activate(res.mode, route="subprocess", dry_run=True, settings=S["name"]),
        )
        result = launch()
    rec["runs"] = report.run_lines(result["lines"], result["stamps"])
    rc = result["exit_code"]
    ev = None
    if res.route == "kit":
        ev = evidence.classify(result["lines"], res.levers, res.ablated, getattr(res, "restored", ()))
        if report.verbose():
            report.log(report.evidence_line(ev))
    else:
        stock_lines = evidence.stock_lever_lines(result["lines"])
        if stock_lines:
            report.log(
                f"NOT ACTIVE reason=the stock arm printed {len(stock_lines)} LEVER line(s), but mode off should not "
                f"use any optimizations: {stock_lines[0][:120]}"
            )
            rc = EXIT_NOT_ACTIVE if rc == 0 else rc
    fs = outputs.files(out_dir)
    missing = outputs.complete(fs)
    if rc == 0 and result["timed_out"]:
        rc = EXIT_FAIL
    verdict = evidence.verdict(ev) if ev is not None else {"partial": {}, "gated": {}, "skipped": {}}
    # Exit code precedence: failed run, then missing or invalid optimization status, then missing files.
    rc = partial_exit(rc, verdict)
    if rc == 0 and missing:
        report.log(f"design incomplete: missing {','.join(missing)}")
        rc = EXIT_FAIL
    rec.update({"exit_code": rc, "evidence": ev, "verdict": verdict, "files": fs})
    report.log(report.exit_line(rc, res, ev, out_dir))
    return rec


def cmd_design(a) -> int:
    return design(a)["exit_code"]


def partial_exit(rc: int, verdict: dict) -> int:
    """Return EXIT_NOT_ACTIVE if `rc` is 0 but an optimization's status is missing or invalid.

    An optimization that fell back to slower code only logs a warning.
    """
    for lever, why in verdict["gated"].items() if report.verbose() else ():
        report.log(f"gated: {lever}: {why}")
    for lever, why in (verdict.get("skipped") or {}).items():
        # Don't warn about skips for `cell_*` or `small_call`.
        lost = why.startswith("aside:") and not re.match(r"aside:((cell_\w+|small_call):\d+,?)+ ", why)
        report.log(f"{'WARNING: ' if lost else ''}skipped: {lever}: {why}")
    wrong = {}
    for lever, why in verdict["partial"].items():
        if rc == 0 and why.startswith(("missing: turned on", "fallback: turned on", "fallback: undeclared")):
            report.log(f"WARNING: the speed-up {lever} left some or all of its work to slower code ({why})")
        else:
            wrong[lever] = why
    if not wrong:
        return rc
    what = ", ".join(f"{k}: {v}" for k, v in wrong.items())
    if rc != 0:
        report.log(f"PARTIAL: {what} (the design process failed, rc={rc})")
        return rc
    report.log(report.partial_line(what))
    return EXIT_NOT_ACTIVE


def cmd_warm(a) -> int:
    from . import warm

    mode = _mode_arg(a.mode)
    try:
        res = warm.run(
            mode, a.out, a.params_dir, target=a.starting_pdb, chain=a.chains, binder_len=a.binder_len, seed=a.seed
        )
    except warm.WarmError as e:
        raise CliError(str(e), EXIT_USAGE)
    return res["exit_code"] if res["exit_code"] != 0 else (EXIT_OK if res["status"] == "PASS" else EXIT_FAIL)


COMMANDS = {"design": cmd_design, "check": cmd_check, "warm": cmd_warm}


def _dispatch(argv: Optional[List[str]]) -> tuple:
    """Run one command line and return (exit_code, record)."""
    try:
        a = parse_args(argv)
        if a.command == "design":
            rec = design(a)
            return rec["exit_code"], rec
        return COMMANDS[a.command](a), None
    except CliError as e:
        if str(e) == "usage":
            return e.code, None
        report.log(f"{'NOT ACTIVE reason=' if e.code == EXIT_NOT_ACTIVE else ''}{e}")
        return e.code, None
    except FileNotFoundError as e:
        report.log(f"NOT ACTIVE reason={e}")
        return EXIT_NOT_ACTIVE, None


def main(argv: Optional[List[str]] = None) -> int:
    return _dispatch(argv)[0]


def design_argv(args: List[str]) -> dict:
    """Run `design` from CLI arguments and return its record.

    Return only {"exit_code": rc} if the arguments or inputs are rejected.
    """
    rc, rec = _dispatch(["design", *args])
    return rec if rec is not None else {"exit_code": rc}
