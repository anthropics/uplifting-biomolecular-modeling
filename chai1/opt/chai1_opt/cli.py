"""Command-line interface for the Chai-1 kit.

Usage:
    python -m chai1_opt {pred,check,warm} --mode off|exact|fast|big ...
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from . import _core, det as _det, inputs, modes, ngpu, pitfalls, report, settings, stack, warm

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3

USAGE = f"""usage: chai1-opt <command> --mode {'|'.join(modes.MODES)} [options]

Commands:
  pred    Run predictions.
          --input <items.json|PACK.json|x.fasta> --out_dir <dir> [prediction flags]
          [--seed S | --seeds S,S] [--msa_dir|--msa-directory <dir>] [--tag <name>]
          [--det 0|1] [--n_gpu {'|'.join(str(p) for p in ngpu.SUPPORTED)}]
  check   Check whether the mode can be enabled, without running a prediction.
          [prediction flags] [--n_gpu P] [--json]
  warm    Fill the kernel caches for the mode ahead of time.
          [--det 0|1] [--keep] [--json] [--crops all|N,N]

Options:
  --mode MODE             Mode to use. Default: the CHAI1_OPT variable, else {modes.DEFAULT_MODE}. See README.md.
  --input PATH            Input: items JSON, pack JSON or FASTA file.
  --out_dir DIR           Output directory.
  --seed S, --seeds S,S   Seed, or comma-separated seeds, to run for each input. Default: the
                          seeds given in the input. Without any, the run is unseeded.
  --msa_dir DIR           MSA directory with .aligned.pqt files. Alias: --msa-directory.
  --tag NAME              Name of the output subdirectory. Default: the mode.
  --det 0|1               1 applies deterministic settings, 0 does not.
  --n_gpu P               GPUs per prediction. Supported: {','.join(str(p) for p in ngpu.SUPPORTED)}. Default: 1.
  --json                  Also print the result as JSON.
  --crops all|N,N         Also warm up these model sizes: all, or a comma-separated list of
                          256, 384, 512, 768, 1024, 1536, 2048.

Prediction flags (as in `chai-lab fold`, with the same defaults, in every mode):
  --num-trunk-recycles N                              Default: 3.
  --num-diffn-timesteps N                             Default: 200.
  --num-diffn-samples N                               Default: 5.
  --num-trunk-samples N                               Default: 1.
  --recycle-msa-subsample N                           Default: 0.
  --use-esm-embeddings | --no-use-esm-embeddings      Default: on.
  --low-memory | --no-low-memory                      Default: on.
  --use-msa-server | --no-use-msa-server              Default: off.
  --use-templates-server | --no-use-templates-server  Default: off.
  --msa-server-url URL
  --constraint-path PATH
  --template-hits-path PATH
  --device DEV                                        Default: cuda:0.

Outputs are written per seed to <key>/seed_<s>/, or to <key>/seed_none/ without a seed.
Exit codes: 0 success, 1 failure, 2 usage error, 3 not active (a check of the install,
weights, GPU or settings failed). With the official weights, a prediction that only loses
optimizations warns, and exits with 0.
"""


class CliError(Exception):
    def __init__(self, msg, code=EXIT_USAGE):
        super().__init__(msg)
        self.code = code


def resolve_mode(cli_mode: Optional[str]) -> str:
    env_mode = (os.environ.get(modes.ENV) or "").strip().lower() or None
    m = (cli_mode or "").strip().lower() or None
    if m and env_mode and m != env_mode:
        raise CliError(f"--mode {m} disagrees with {modes.ENV}={env_mode}. Set only one of them.")
    m = m or env_mode or modes.DEFAULT_MODE
    if m not in modes.MODES:
        raise CliError(f"invalid mode {m!r}, expected one of {'|'.join(modes.MODES)}")
    return m


def resolve_n_gpu(cli_n_gpu, mode: str) -> tuple:
    """Return (n_gpu, None) or (None, reason) for --n_gpu."""
    try:
        return ngpu.resolve(cli_n_gpu, mode), None
    except ValueError as e:
        raise CliError(str(e)) from None
    except Exception as e:  # noqa: BLE001
        reason = getattr(e, "reason", None)
        if reason is None:
            raise
        return None, str(reason)


def _argparser(cmd: str):
    import argparse

    ap = argparse.ArgumentParser(prog=f"chai1-opt {cmd}", add_help=True)
    # Remove login credentials from argparse error messages.
    ap.error = lambda message, error=ap.error: error(report.without_login(message))
    ap.add_argument("--mode", default=None)
    if cmd in ("pred", "check"):
        ap.add_argument("--n_gpu", default=None, help=f"Number of GPUs per prediction. Supported: {ngpu.SUPPORTED}. Default: 1.")
    if cmd in ("pred", "check"):
        settings.add_fold_arguments(ap)
    if cmd in ("pred", "warm"):
        ap.add_argument("--det", type=int, default=_det.DEFAULT_LEVEL, choices=list(_det.LEVELS))
    if cmd == "pred":
        ap.add_argument("--no-compile", action="store_true", help="Disable the compiled denoiser step in fast and big mode (same as MODEL_OPT_LEVERS_OFF=compiled). The first input of each crop size "
                        "skips the compile, and all inputs run uncompiled")
        ap.add_argument("--allow-partial", action="store_true", help="Rarely needed, since a run that loses optimizations usually warns and continues.")
        ap.add_argument("--input", required=True)
        ap.add_argument("--out_dir", required=True)
        ap.add_argument("--seed", "--seeds", dest="seeds", default=None, metavar="S[,S…]", help="Seed, or comma-separated seeds, to run for each input. Default: the seeds given in the input. Without any, the run is unseeded.")
        ap.add_argument("--msa_dir", "--msa-directory", dest="msa_dir", default=None, help="Directory containing the .aligned.pqt MSA files (chai-lab's --msa-directory).")
        ap.add_argument("--tag", default=None)
    if cmd == "warm":
        ap.add_argument("--crops", default=None, help="Also fill the kernel caches under the JIT root for these model sizes: all, or a comma-separated list of 256, 384, 512, 768, 1024, 1536, "
                        "2048.")
        ap.add_argument("--keep", action="store_true")
        ap.add_argument("--quiet", action="store_true")
        ap.add_argument("--log", default=None)
    if cmd in ("check", "warm"):
        ap.add_argument("--json", action="store_true")
    return ap


def _kit_proto():
    """Import the kit's chai_proto from the bundled kit directory."""
    ok, why = stack.kit_present()
    if not ok:
        raise CliError(why, EXIT_NOT_ACTIVE)
    kit_pkg = stack.kit_pkg_dir()
    if kit_pkg not in sys.path:
        sys.path.insert(0, kit_pkg)
    import chai_proto

    return chai_proto


def cmd_pred(argv: List[str]) -> int:
    a = _argparser("pred").parse_args(argv)
    mode = resolve_mode(a.mode)
    if getattr(a, "no_compile", False) and mode != "exact":  # `exact` never compiles.
        modes.no_compile_to_env()
    env_off = modes.apply_levers_off()  # Disable the optimizations named in MODEL_OPT_LEVERS_OFF.
    if env_off and mode == "off":
        sys.stderr.write(
            f"{report.PREFIX} NOTE {modes.ENV_LEVERS_OFF}={os.environ.get(modes.ENV_LEVERS_OFF)!r} is ignored with "
            "--mode off, which runs the original code with no optimizations\n"
        )
    optin = modes.with_implied(mode, ())
    n_gpu, why_ngpu = resolve_n_gpu(a.n_gpu, mode)
    if why_ngpu:
        report.print_activation({"mode": mode, "reason": why_ngpu})
        return EXIT_NOT_ACTIVE
    st = settings.from_args(a)
    lv = _det.level(a.det)
    tag = a.tag or mode
    out_dir = os.path.realpath(a.out_dir)
    its, stack.NO_ESM = inputs.load(a.input), not st["fold"]["use_esm_embeddings"]
    inputs.resolve_keys(its, _kit_proto())
    cli_seeds = settings.parse_seeds(a.seeds)
    seeds_by_item = {it.key: settings.seeds_for(cli_seeds, it.seeds) for it in its.items}
    if sum(word.partition("=")[0] == "--input" for word in argv) > 1:
        pitfalls.warn("only the last --input is used. To run several inputs, give an items file")
    if lv and not all(seeds_by_item.values()):
        pitfalls.warn(
            "--det 1 does not set a seed. For repeatable results, give every input a seed, with "
            "--seed or in the items file"
        )
    trunks = st["fold"]["num_trunk_samples"]
    if any(
        0 < high - low < trunks
        for seeds in map(sorted, filter(None, seeds_by_item.values()))
        for low, high in zip(seeds, seeds[1:])
    ):
        pitfalls.warn(
            "some predictions will repeat others, because trunk sample i uses its seed plus i. Choose "
            f"seeds at least {trunks} apart"
        )
    if st["fold"]["recycle_msa_subsample"] not in (0, 1, 4096):
        pitfalls.warn(
            "chai-lab treats --recycle-msa-subsample only as on or off. When on, it keeps up to 4,096 MSA rows"
        )
    given = a.msa_dir or its.msa_dir
    if a.use_msa_server and (given or a.msa_dir == ""):
        raise CliError(
            f"chai-lab accepts an MSA directory (here '{given or ''}') or --use-msa-server, but not both. "
            "Nothing was sent to the server.",
            EXIT_USAGE,
        )
    # argparse accepts prefixes, so require the full flag before sending sequences to a server.
    for key in ("use_msa_server", "use_templates_server"):
        flag = settings.STOCK_FLAGS[key]
        if getattr(a, key) and any(
            word.startswith("--use-") and flag[:-1].startswith(word.partition("=")[0]) for word in argv
        ):
            raise CliError(
                f"{flag} must be written in full, since it sends your sequences to a server and any template hit IDs "
                "to RCSB. Nothing was sent.",
                EXIT_USAGE,
            )
    msa_dir = inputs.absolute(given) if given else None
    if msa_dir and not os.path.exists(msa_dir):
        sys.stderr.write(
            f"{report.PREFIX} WARNING: MSA directory {given} not found, so the run continues without MSAs.\n"
        )
        msa_dir = os.path.join(out_dir, "msa_missing")
    os.makedirs(os.path.join(out_dir, tag), exist_ok=True)
    why = modes.refusal(mode) or modes.optin_refusal(mode, optin)
    if why:
        report.print_activation({"mode": mode, "reason": why})
        return EXIT_NOT_ACTIVE
    if mode != "off" and str(st.get("device")).startswith("cpu"):
        from opt_core import lost

        lost.as_off(report.PREFIX, mode, "the kit requires a GPU", loses_fixes=False)
        return _pred_stock(its, seeds_by_item, st, lv, msa_dir, out_dir, tag, asked_mode=mode)
    if mode == "off":
        return _pred_stock(its, seeds_by_item, st, lv, msa_dir, out_dir, tag)
    msa_dir = driver_msa_dir(msa_dir, out_dir)  # The driver requires an MSA directory, even an empty one.
    with _checking_gpu(a.device):
        rep = stack.activate(mode, dry_run=True, trigger="pred", det=lv, optin=optin, n_gpu=n_gpu)
    if rep.get("mode") == "off":
        return _pred_stock(its, seeds_by_item, st, lv, msa_dir, out_dir, tag)
    if rep.get("reason"):
        return EXIT_NOT_ACTIVE
    # The mode may fall back to `exact` without a C compiler.
    asked_mode, mode, optin = mode, rep["mode"], modes.with_implied(rep["mode"], ())
    groups, rcs = {}, []
    for it in its.items:
        asked = seeds_by_item[it.key] or ["none"]
        seeds = tuple(s for s in asked if _unused(os.path.join(out_dir, tag, it.key, f"seed_{s}")))
        if len(seeds) < len(asked):
            rcs.append(EXIT_FAIL)
        if seeds:
            groups.setdefault(seeds, []).append(it)
    # The driver gets its mode from the command line, not CHAI1_OPT.
    env = dict(os.environ)
    env.pop(modes.ENV, None)
    device = _as_first_gpu(st.get("device"), env)
    if device != a.device:
        sys.stderr.write(
            f"{report.PREFIX} NOTE running on {a.device} with the other GPUs hidden, so messages "
            "below refer to it as cuda:0\n"
        )
    from opt_core.mem import torch_alloc
    from opt_core.oom import is_oom

    try:
        # Pass PyTorch's allocator settings to the driver subprocess.
        env.update(torch_alloc.with_callers(stack.optin_env(optin), env, report.TAG))
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise  # noqa: E701  # Don't report out-of-memory errors as activation failures.
        report.print_activation({"mode": mode, "optin": list(optin), "reason": str(e)})
        return EXIT_NOT_ACTIVE
    batches = [(seeds, some) for seeds, group in groups.items() for some in inputs.batches(group)]
    for done, (seeds, items) in enumerate(batches):
        cmd = (
            [sys.executable, "-m", "chai1_opt.driver", "--mode", mode]
            + st["flags"]
            + (["--device", device] if device else [])
            + [
                "--uids", inputs.uids_arg(items), "--seeds", ",".join(str(s) for s in seeds), "--out_dir", out_dir,
                "--tag", tag, "--msa_dir", msa_dir, "--det", str(lv), "--n_gpu", str(n_gpu),
            ]
            + (["--optin", ",".join(optin)] if optin else [])
            + (["--allow-partial"] if a.allow_partial else [])
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(f"{report.PREFIX} driver: {' '.join(map(report.without_login, cmd[2:]))}\n")
        sys.stderr.flush()
        rcs.append(
            _child(
                cmd + ["--asked-mode", asked_mode] * (asked_mode != mode) + ["--or-off"] * stack.official_weights(rep),
                env,
            )
        )
        if (ran := rcs[-1] == report.EXIT_SHORT) or rcs[-1] == report.EXIT_USE_OFF:
            rest = {
                it.key: None if todo == ["none"] else todo
                for wanted, some in ([(seeds, items)] if ran else batches[done:])
                for it in some
                if (todo := [s for s in wanted if not (ran and any(Path(out_dir, tag, it.key).glob(f"seed_{s}/*")))])
            }
            left = dataclasses.replace(its, items=[it for it in its.items if it.key in rest])
            rcs[-1] = _pred_stock(left, rest, st, lv, msa_dir, out_dir, tag, asked_mode=asked_mode)
            if not ran:
                break
        if rcs[-1] < 0:
            sys.stderr.write(
                f"{report.PREFIX} ERROR: the prediction process (seeds {','.join(str(s) for s in seeds)}) was "
                f"terminated by signal {_signal_name(-rcs[-1])} (exit code {rcs[-1]}).\n"
            )
            sys.stderr.flush()
    if any(rc == EXIT_NOT_ACTIVE for rc in rcs):
        return EXIT_NOT_ACTIVE
    if not any(rcs):
        print(f"{report.PREFIX} Results are in {a.out_dir}", file=sys.stderr, flush=True)
    return EXIT_OK if all(rc == 0 for rc in rcs) else EXIT_FAIL


def _unused(folder: str) -> bool:
    """Return False and print an error if a seed's output folder is not empty."""
    if os.path.isdir(folder) and os.listdir(folder):
        sys.stderr.write(
            f"{report.PREFIX} ERROR: {folder} is not empty, so this seed is skipped. Remove that directory, or use "
            "another --tag or --out_dir.\n"
        )
        return False
    return True


def _as_first_gpu(device: Optional[str], env: dict) -> Optional[str]:
    """Hide other GPUs in `env` so cuda:N becomes cuda:0, which the optimized modes require."""
    asked = re.fullmatch(r"cuda:([1-9]\d*)", device or "")
    if not asked:
        return device
    visible = env.get("CUDA_VISIBLE_DEVICES")
    cards = [asked[1]] if visible is None else visible.split(",")[int(asked[1]) :]
    if not cards:
        raise CliError(f"--device {device} does not exist under CUDA_VISIBLE_DEVICES={visible}")
    env["CUDA_VISIBLE_DEVICES"] = cards[0]
    return "cuda:0"


@contextlib.contextmanager
def _checking_gpu(device: Optional[str]):
    """Make --device the first visible GPU inside this block.

    The activation checks inspect the first visible GPU, so it must be the requested one.
    """
    visible = {name: value for name, value in os.environ.items() if name == "CUDA_VISIBLE_DEVICES"}
    with contextlib.suppress(CliError):
        _as_first_gpu(device, os.environ)
    try:
        yield
    finally:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ.update(visible)


def _signal_name(num: int) -> str:
    try:
        import signal

        return signal.Signals(num).name
    except Exception:  # noqa: BLE001
        return f"signal {num}"


def _child(cmd: List[str], env: dict, **more) -> int:
    """Run `cmd` in the current directory without adding that directory to sys.path."""
    from opt_core import process

    # Use a non-interactive Matplotlib backend for the MSA plot.
    env = dict(env, PYTHONSAFEPATH="1", MPLBACKEND="Agg")
    return subprocess.call(cmd, preexec_fn=process.sigterm_on_parent_exit(), env=env, **more)


def driver_msa_dir(msa_dir: Optional[str], out_dir: str) -> str:
    d = msa_dir or os.path.join(out_dir, "msa_empty")
    os.makedirs(d, exist_ok=True)
    return d


def _pred_stock(its, seeds_by_item, st, lv, msa_dir, out_dir, tag, asked_mode="off") -> int:
    from . import stock_fold

    rep = stack.base_report("off", trigger="pred", dry_run=False, det=lv)
    rep.update(route="stock", levels=None, asked_mode=asked_mode)
    why = stack.gates(rep, need_gpu=not str(st.get("device")).startswith("cpu"), use_torch=False)
    if why:
        rep.update(active=False, reason=why)
        report.print_activation(rep)
        return EXIT_NOT_ACTIVE
    rep.update(active=False, reason="off: original code, no optimizations applied and no environment variables set")
    report.print_activation(rep)
    env = stock_fold.clean_environment()
    # Fold every item, in order, in one clean upstream process.
    plan = inputs.to_plan(its, list(its.items), seeds_by_item, st, lv, msa_dir)
    # The plan's file has no name, so even a killed run doesn't leave it behind.
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fh:
        json.dump(dict(plan, asked_mode=asked_mode), fh, indent=1)
        fh.seek(0)
        cmd = [sys.executable, "-s", "-m", "chai1_opt.stock_fold", "--plan", str(fh.fileno())]
        cmd += ["--out_dir", out_dir, "--tag", tag]
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(f"{report.PREFIX} stock: {' '.join(cmd[1:])} (items={len(its.items)}, one process)\n")
        sys.stderr.flush()
        rc_stock = _child(cmd, env, pass_fds=[fh.fileno()])
    if rc_stock not in (0, 2) and asked_mode != "off":  # stock_fold prints its own error before exiting with 2.
        sys.stderr.write(f"{report.PREFIX} ERROR: the prediction process failed with exit code {rc_stock}.\n")
    rc = EXIT_OK if rc_stock == 0 else EXIT_FAIL
    return rc


def cmd_check(argv: List[str]) -> int:
    a = _argparser("check").parse_args(argv)
    mode = resolve_mode(a.mode)
    n_gpu, why_ngpu = resolve_n_gpu(a.n_gpu, mode)
    if why_ngpu:
        rep = {"mode": mode, "reason": why_ngpu, "active": False}
        report.print_activation(rep)
        if a.json:
            print(json.dumps(rep, indent=1, default=str), flush=True)
        return EXIT_NOT_ACTIVE
    # Strip the login, since `check` prints the URL but never connects to it.
    a.msa_server_url = a.msa_server_url and report.without_login(a.msa_server_url)
    st = settings.from_args(a)
    with _checking_gpu(a.device):
        rep = stack.activate(mode, dry_run=True, trigger="check", n_gpu=n_gpu)
    if a.json:
        rep = dict(
            rep,
            settings=dict(
                st,
                library_defaults=settings.library_defaults(),
                library_defaults_installed=settings.installed_signature_defaults(),
            ),
        )
        print(json.dumps(rep, indent=1, default=str), flush=True)
    if not rep.get("optin" if mode == "off" else "reason"):
        print(f"{report.PREFIX} Check finished.", file=sys.stderr, flush=True)
    if mode == "off":
        return EXIT_NOT_ACTIVE if rep.get("optin") else EXIT_OK
    return EXIT_OK if not rep.get("reason") else EXIT_NOT_ACTIVE


def cmd_warm(argv: List[str]) -> int:
    a = _argparser("warm").parse_args(argv)
    mode = resolve_mode(a.mode)
    try:
        crops = warm.parse_crops(a.crops)
    except ValueError as e:
        sys.stderr.write(f"{report.PREFIX} {e}\n")
        return 2
    if a.json:  # Enable verbose output so the JSON includes the `pred` status lines.
        os.environ["MODEL_OPT_VERBOSE"] = "1"
    res = warm.run(mode, det_level=a.det, log_path=a.log, echo=not a.quiet, keep=a.keep, crops=crops)
    if res["status"] != "PASS" or res.get("reason") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(warm.summary_line(res), flush=True)
    if res["status"] == "PASS":  # Compile the denoiser step ahead of time for this GPU, if applicable.
        from . import warm_aoti

        res["aoti"] = warm_aoti.step(mode, echo=not a.quiet)
        if (
            res["aoti"].get("status") == "failed"
            or (res["aoti"].get("status") == "skipped" and mode in ("fast", "big"))
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            print(warm_aoti.step_line(res["aoti"]), flush=True)
        else:
            print(f"{report.PREFIX} Warm-up finished.", file=sys.stderr, flush=True)
    if a.json:
        print(json.dumps(res, indent=1, default=str), flush=True)
    return EXIT_OK if res["status"] == "PASS" and (res.get("aoti") or {}).get("status") != "failed" else EXIT_FAIL


COMMANDS = {"pred": cmd_pred, "check": cmd_check, "warm": cmd_warm}


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return EXIT_OK if argv else EXIT_USAGE
    cmd = report.without_login(argv[0])
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"{report.PREFIX} unknown command {cmd!r}\n{USAGE}", end="", file=sys.stderr)
        return EXIT_USAGE
    try:
        _core.entry_gate()  # Exit 3 if opt_core is missing or out of date.
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_NOT_ACTIVE
    try:
        return fn(argv[1:])
    except CliError as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return e.code
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"{report.PREFIX} ERROR: {e}", file=sys.stderr, flush=True)
        return EXIT_USAGE
