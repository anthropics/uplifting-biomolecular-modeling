"""Run Boltz-2 with inference optimizations.

Set BOLTZ_CACHE to the weights directory in every shell that runs pred, check or warm.
Run 'boltz2-opt pred --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.
Note that --use_msa_server sends your sequences to a server, and --override overwrites earlier results.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error or results could not be verified, 5 required GPU kernel unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote

from opt_core import stock_proof, weights_folder

from . import det, kernels, manifest as mf, modes, prep, registry, report as rep, settings, skipped, sources, stack, tp


def _mode_arg(p):
    p.add_argument(
        "--mode",
        default=None,
        help=(
            f"Optimization mode, one of {'|'.join(modes.MODE_NAMES)}. Default: BOLTZ2_OPT if set, "
            f"otherwise {modes.DEFAULT_MODE}."
        ),
    )
    p.add_argument(
        "--n_gpu",
        type=int,
        default=1,
        metavar="P",
        help=(
            f"Number of GPUs per prediction. Supported: {','.join(map(str, tp.SUPPORTED_P))}. Values above 1 work "
            "only with --mode big and need that many visible GPUs. Default: 1."
        ),
    )
    p.add_argument(
        "--no-compile",
        dest="no_compile",
        action="store_true",
        help=f"Disable torch.compile, same as {modes.LEVERS_OFF_ENV}={modes.COMPILE_WORD}. Has no effect in this kit.",
    )


def resolve_mode(arg: Optional[str]) -> str:
    # Reject unknown BOLTZ2_OPT* and BOLTZ2_BIG_* variables rather than ignore them.
    bad = sorted(k for k in os.environ if (k.startswith("BOLTZ2_OPT") and k != "BOLTZ2_OPT") or k.startswith(BIG_WORD))
    if bad:
        raise SystemExit(
            _usage(
                f"unsupported environment variable(s): {', '.join(bad)}. The only supported BOLTZ2_OPT* variable is "
                f"BOLTZ2_OPT, and big mode cannot be configured with {BIG_WORD}* variables"
            )
        )
    env = modes.env_mode()
    m = (arg or env or modes.DEFAULT_MODE).strip().lower()
    if env and arg and arg.strip().lower() != env:
        raise SystemExit(_usage(f"--mode {arg} disagrees with BOLTZ2_OPT={env}. Set only one of them"))
    modes.resolve(m)
    return m


def _usage(msg: str) -> int:
    print(f"{rep.PREFIX} usage: {msg}", file=sys.stderr)
    return rep.EXIT_USAGE


def _path(word: str) -> str:
    """Resolve symlinks before `..` as the OS does, unlike os.path.abspath."""
    return weights_folder._absolute(word) if ".." in word.split(os.sep) else word


OTHER_OPTIONS = ("cache", "devices", "accelerator", "model", *prep.MSA_LOGIN)


def take_other_options(a, mode: str) -> Optional[str]:
    """Handle OTHER_OPTIONS and --no_kernels, returning an error message or None."""
    given = {name: getattr(a, name) for name in OTHER_OPTIONS if getattr(a, name) is not None}
    if (given.get("model", "boltz2"), given.get("accelerator", "gpu")) != ("boltz2", "gpu"):
        return "this kit is for Boltz-2 on a GPU. For another --model or --accelerator, run `boltz predict` itself"
    if "cache" in given:
        os.environ["BOLTZ_CACHE"] = os.path.realpath(os.path.expanduser(given.pop("cache")))
    if mode == "off":
        a.stock_args += [word for name, value in given.items() for word in (f"--{name}", value)]
        return None
    # The kit writes its options to a file for the worker, so pass a login through the environment.
    os.environ.update({variable: given[name] for name, variable in prep.MSA_LOGIN.items() if name in given})
    if (url := re.fullmatch(r"(\w+://)([^:/?#\\]+):([^/?#\\]+)@(.+)", a.msa_server_url or "")) and not any(
        map(os.environ.get, prep.MSA_LOGIN.values())
    ):
        os.environ.update(BOLTZ_MSA_USERNAME=unquote(url[2]), BOLTZ_MSA_PASSWORD=unquote(url[3]))
        a.msa_server_url = url[1] + url[4]
    a.msa_server_url = a.msa_server_url and re.sub(r"^(\w+://)[^:/?#\\]+@", r"\1", a.msa_server_url)
    if "@" in (a.msa_server_url or "") and not re.match(r"\w+://([^:/?#@]+|\[[^\]@]*\])(:\d+)?/", a.msa_server_url):
        return "this kit can't use the login in --msa_server_url. Put it in ~/.netrc instead"
    if given.get("devices", "1") != "1":
        rep.say(
            f"{rep.PREFIX} WARNING: --devices is ignored. To spread inputs over GPUs, start one call for each, "
            "with CUDA_VISIBLE_DEVICES"
        )
    if a.no_kernels and mode == "exact":
        rep.say(f"{rep.PREFIX} WARNING: --no_kernels also turns off exact mode's optimizations")
    elif a.no_kernels:
        rep.say(f"{rep.PREFIX} WARNING: --no_kernels is ignored: {mode} chooses its own kernels")
        a.no_kernels = False
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="boltz2-opt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pred", help="Predict structures. Mode off runs the original boltz predict.")
    _mode_arg(p)
    p.add_argument("--input", nargs="+", action="extend", required=True, type=_path)
    p.add_argument("--out_dir", required=True, type=_path)
    p.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds to run in one pass (not for --mode off). Default: no seed, as in Boltz.",
    )
    defaults = settings.stock_defaults()
    for knob, kind in settings.KNOBS:
        f_, h = (
            settings.flag(knob),
            f"Same as boltz predict's {settings.flag(knob)} (Boltz default: {defaults.get(knob)!r})",
        )
        if kind == "flag":
            p.add_argument(f_, dest=knob, action="store_true", default=False, help=h)
        elif isinstance(kind, tuple):
            p.add_argument(f_, dest=knob, choices=list(kind), default=None, help=h)
        else:
            p.add_argument(
                f_,
                dest=knob,
                type=_path if kind == "path" else kind,
                default=None,
                help=h + (". Equivalent to --seeds S in exact, fast and big modes." if knob == "seed" else ""),
            )
    for name in OTHER_OPTIONS:
        p.add_argument(f"--{name}", help=f"Same as boltz predict's --{name}.")
    p.add_argument(
        "--det",
        type=int,
        default=None,
        help=(
            "Set to 1 to add the deterministic settings (--num_workers 1 --no_kernels) if not already "
            "given. Only with --mode off."
        ),
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Not needed: a run that only loses an optimization usually warns and continues (not for --mode off).",
    )
    p.add_argument(
        "stock_args", nargs=argparse.REMAINDER, help="Extra boltz predict arguments, after --. Only with --mode off."
    )
    p = sub.add_parser("check", help="Check the installation and GPU for the chosen mode, without running the model.")
    _mode_arg(p)
    p.add_argument("--json", action="store_true", help="Also print the plan as JSON.")
    p.add_argument("--allow-partial", action="store_true", help="Has no effect.")
    p = sub.add_parser(
        "warm",
        help=(
            "Run four predictions of the bundled inputs/1BRS_*.yaml examples (398 to 1056 "
            "tokens) in one worker process."
        ),
    )
    _mode_arg(p)
    p.add_argument("--out", required=True, type=_path)
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Not needed: a run that only loses an optimization usually warns and continues.",
    )
    return ap


BIG_WORD = "BOLTZ2_BIG_"  # Environment variables with this prefix are rejected.
# Kernel usage record of an upstream run, relative to out_dir.
KERNELS_CENSUS = os.path.join("_kit", f"kernels_census_{os.urandom(4).hex()}.json")


def stock_command(
    yaml_path: str,
    out_dir: str,
    flags: Optional[dict] = None,
    extra: Optional[List[str]] = None,
    order: Optional[List[str]] = None,
    det_level: Optional[int] = None,
) -> tuple:
    """Return (argv, env) to run upstream `boltz predict` in a clean subprocess.

    The environment drops kit variables and PYTHONPATH entries inside kit directories.
    """
    pins = stack.load_pins()
    se = pins["stock_environment"]
    args = ["predict", os.path.abspath(yaml_path), "--out_dir", os.path.abspath(out_dir)]
    extra_args = [a for a in (extra or []) if a != "--"]
    args += settings.stock_argv(flags, order)
    args += det.stock_args(det_level, args + extra_args)
    args += extra_args
    kit_dirs = [stack.kit_path("forward")]
    env = stack.stripped_env()
    pp, _ = stock_proof.strip_pythonpath(env.get("PYTHONPATH"), kit_dirs)
    if pp:
        env["PYTHONPATH"] = pp
    else:
        env.pop("PYTHONPATH", None)
    census = os.path.join(os.path.abspath(out_dir), KERNELS_CENSUS)
    argv = [
        sys.executable, "-s", "-m", "boltz2_opt.stock_pred", "--env-absent", ",".join(se["must_be_absent_prefixes"]),
        "--kit-modules", ",".join(se["kit_module_prefixes"]), "--kit-dirs", ",".join(kit_dirs),
        "--pins", stack.pins_path(), "--kernels-route", kernels.route_word("off"),
        "--kernels-settings", settings.settings_word(flags) + (f"+det{int(det_level)}" if det_level else ""),
        "--kernels-expect", kernels.format_expect(modes.kernels_expected("off", stock_args=args)),
        "--kernels-json", census, "--",
    ] + args
    return argv, env


def cmd_pred_off(a) -> int:
    rep.arm_tally("off", "stock_cli")
    try:  # Upstream runs a prediction on a single GPU.
        tp.check(a.n_gpu, "off")
    except tp.Refused as e:
        rep.set_rc(rep.EXIT_NOT_ACTIVE)
        rep.say(rep.not_active_line(str(e)))
        return rep.EXIT_NOT_ACTIVE
    except ValueError as e:
        rep.set_rc(rep.EXIT_USAGE)
        return _usage(f"--n_gpu: {e}")
    if len(a.input) != 1:
        rep.set_rc(rep.EXIT_USAGE)
        return _usage(
            "--mode off takes one input path (a YAML or FASTA file, or a directory of them), as boltz predict does"
        )
    if a.seeds is not None:
        rep.set_rc(rep.EXIT_USAGE)
        return _usage("--seeds is not supported with --mode off. Use boltz predict's --seed S instead")
    flags = knob_flags(a)
    try:
        given = settings.given(flags)
        detl = det.describe(a.det)
        det.stock_args(a.det, [])
    except ValueError as e:
        rep.set_rc(rep.EXIT_USAGE)
        return _usage(str(e))
    frozen = stack.cache_check()  # Upstream downloads whatever its cache lacks, so check the cache first.
    if frozen:
        rep.set_rc(rep.EXIT_NOT_ACTIVE)
        rep.say(rep.not_active_line("weights cache check failed: " + "; ".join(frozen)))
        return rep.EXIT_NOT_ACTIVE
    stack.warn_of_failed_files()
    weights = stack.weights_status()
    if weights.get("status") != "pinned" or weights.get("memo_note") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        rep.say(stack.weights_line(weights))  # Print whether the checkpoint matches the pinned hash.
    argv, env = stock_command(a.input[0], a.out_dir, flags, a.stock_args, getattr(a, "knob_order", None), a.det)
    if ("--accelerator", "cpu") in zip(argv, argv[1:]) or "--accelerator=cpu" in argv:
        rep.say(f"{rep.PREFIX} WARNING: on a CPU, Boltz runs its sampler in bfloat16, which distorts bonds. Use a GPU")
    words = [part for word in argv for part in (word.split("=", 1) if word.startswith("--") else [word])]
    options = {word[2:]: value for word, value in zip(words, [*words[1:], "last"]) if word.startswith("--")}
    stem, out = Path(os.path.abspath(a.input[0])).stem, Path(options["out_dir"]).expanduser()
    try:
        sources.keep_private([stem], out, options, by_boltz=True)
    except sources.Refusal as e:
        rep.set_rc(rep.EXIT_USAGE)
        rep.say(rep.not_active_line(str(e)))
        return rep.EXIT_USAGE
    os.makedirs(a.out_dir, exist_ok=True)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        rep.say(rep.not_active_line("mode off: stock Boltz-2 in a separate process"))
    else:
        rep.say(f"{rep.PREFIX} Running with --mode off.")
    census_path = os.path.join(os.path.abspath(a.out_dir), KERNELS_CENSUS)
    finished = 0 if "--override" in argv else stock_unit_account(a.out_dir, a.input[0], a.seed, 0)["ok"]
    import time as _time

    t0 = _time.time()
    with sources.noting_public(Path(os.path.abspath(a.input[0])), out, options):
        r = subprocess.run(argv, env=env)
    try:
        census = kernels.read_record(census_path, since=t0)  # Ignore records written before this launch.
        rc = r.returncode
        name = os.path.splitext(os.path.basename(os.path.normpath(a.input[0])))[0]
        acct = stock_unit_account(a.out_dir, a.input[0], a.seed, rc)
        for u in acct["skipped"]:
            rep.say(skipped.line(u["name"], u["reason"]))
        for u in acct["failed_units"]:
            rep.say(skipped.failed_line(u["name"], u["seed"], u["reason"]))
        rep.count(ok=acct["ok"], failed=acct["failed"])
        # With multiple devices, Boltz predicts in child processes whose kernel usage isn't recorded.
        if dict(zip(argv, argv[1:])).get("--devices", "1") == "1":
            # Kernels aren't expected to run if every input was skipped or already finished.
            rc = rep.kernels_exit(
                "off",
                rc,
                [census] if census else [],
                where=KERNELS_CENSUS,
                all_skipped=finished + len(acct["skipped"]) == acct["expected"] > 0,
            )
        if rc == 0 and acct["failed"]:
            rc = rep.EXIT_FAILED  # Upstream exited 0, but some inputs produced no prediction.
        rep.set_rc(rc)
        mf.record(
            mf.build(
                "pred",
                "off",
                report={"active": False, "reason": "mode off"},
                inputs=mf.input_records([{"name": name, "yaml": a.input[0]}]),
                settings={
                    "given": given,
                    "defaults": "Boltz defaults (boltz/main.py)",
                    "extra": [x for x in a.stock_args if x != "--"],
                },
                det=detl,
                command=argv[argv.index("--") + 1 :],
                rc=rc,
                kernels_census=census,
                outputs={
                    "out_dir": os.path.abspath(a.out_dir),
                    "predictions": _stock_outputs(a.out_dir),
                    **{k: acct[k] for k in ("expected", "ok", "failed", "status", "failed_units", "skipped")},
                },
            )
        )
        return rc if rc in (0, 1, 2, 3, rep.EXIT_KERNELS) else rep.EXIT_FAILED
    finally:
        try:
            os.remove(census_path)
        except OSError:
            pass
        try:
            os.rmdir(os.path.dirname(census_path))
        except OSError:
            pass


def _lacks_affinity(results: str, name: str) -> bool:
    """Return whether affinity was requested but Boltz wrote no affinity file."""
    try:
        asked = json.loads(Path(results, "processed", "records", f"{name}.json").read_text()).get("affinity")
    except (OSError, ValueError):
        return False
    return bool(asked) and not os.path.isfile(os.path.join(results, "predictions", name, f"affinity_{name}.json"))


def stock_unit_account(out_dir: str, input_path: str, seed, rc: int) -> dict:
    """Summarize which inputs of an upstream run succeeded.

    Success means `rc` is 0, predictions/<name>/<name>_model_0.cif or .pdb exists, and any requested
    affinity file exists.
    """
    from .worker import expand_inputs

    # Boltz writes to out_dir / f"boltz_results_{stem}".
    root = os.path.splitext(os.path.basename(os.path.normpath(input_path)))[0]
    names = (
        [os.path.splitext(os.path.basename(f))[0] for f in expand_inputs([input_path])]
        if os.path.exists(input_path)
        else [root]
    )
    # `ids` is None if the manifest is missing or unreadable.
    ids = skipped.record_ids(os.path.join(out_dir, f"boltz_results_{root}", "processed", "manifest.json"))
    seed_word = seed if seed is not None else "-"
    failed_units, skipped_units, ok = [], [], 0
    for name in names:
        have = any(
            os.path.isfile(os.path.join(out_dir, f"boltz_results_{root}", "predictions", name, f"{name}_model_0.{ext}"))
            for ext in ("cif", "pdb")
        )
        skip = skipped.reason(None) if (rc == 0 and not have and ids is not None and name not in ids) else None
        if rc == 0 and have and _lacks_affinity(os.path.join(out_dir, f"boltz_results_{root}"), name):
            failed_units.append(
                {
                    "name": name,
                    "seed": seed_word,
                    "reason": f"output not found: boltz_results_{root}/predictions/{name}/affinity_{name}.json",
                }
            )
            continue
        if rc == 0 and have:
            ok += 1
            continue
        why = skip or (
            f"the original Boltz process exited with code {rc}"
            if rc != 0
            else f"output not found: boltz_results_{root}/predictions/{name}/{name}_model_0.cif|.pdb"
        )
        failed_units.append({"name": name, "seed": seed_word, "reason": why})
        if skip:
            skipped_units.append({"name": name, "reason": skip})
    n = ok + len(failed_units)
    return {
        "expected": n,
        "ok": ok,
        "failed": len(failed_units),
        "status": "complete" if not failed_units else "incomplete",
        "failed_units": failed_units,
        "skipped": skipped_units,
        "all_skipped": bool(names) and len(skipped_units) == len(names),
    }


def _stock_outputs(out_dir: str) -> dict:
    recs = {}
    for root, _d, files in os.walk(out_dir):
        if os.path.basename(os.path.dirname(root)) == "predictions":
            recs[os.path.relpath(root, out_dir)] = {f: mf.sha256_of(os.path.join(root, f)) for f in sorted(files)}
    return recs


def cmd_check(a) -> int:
    m = resolve_mode(a.mode)
    # Rehash the checkpoint instead of using the cached hash.
    plan = stack.gate(m, need_gpu=True, n_gpu=a.n_gpu, refresh_weights=True)
    modes.set_original_weights((plan.get("weights") or {}).get("status") == "pinned")
    modes.set_n_gpu(plan["n_gpu"] or 1)
    row = modes.resolve(m)
    line_report = {
        "mode": m,
        "route": row["route"],
        "gpu": (plan["gpu"] or {}).get("name"),
        "n_gpu": plan["n_gpu"] or a.n_gpu,
        "levers": list(row["levers"]) + (["rowpair_tp"] if (plan["n_gpu"] or 1) > 1 else []),
        "env": row["env"],
        "card_off": dict(row.get("card_off") or {}),
        "off": dict(row.get("off") or {}),
        "tp_off": dict(row.get("tp_off") or {}),
    }
    gpu_class = stack.gpu_class_check(plan["gpu"], os.environ.get("MODEL_OPT_TARGET_GPU"))
    if a.json:
        print(
            json.dumps(
                {
                    **plan,
                    "target_gpu": gpu_class["target"],
                    "gpu_class": gpu_class,
                    "gpu_supported": gpu_class["supported"],
                },
                indent=1,
                default=str,
            )
        )
    if m == "off":
        if a.allow_partial:
            return _usage("--allow-partial cannot be used with --mode off")
        rep.say(rep.dry_run_line(line_report))
        return rep.EXIT_OK
    if plan["reasons"]:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            rep.say(rep.dry_run_line(line_report))
        rep.say(rep.not_active_line("; ".join(plan["reasons"])))
        return rep.EXIT_NOT_ACTIVE
    note = stack.gpu_class_note(gpu_class)
    if note:
        rep.say(f"{rep.PREFIX} note: {note}")
    if line_report["card_off"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        rep.say(rep.dry_run_line(line_report))
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        rep.say(
            f"{rep.PREFIX} DRY-RUN ok: worker={stack.worker_name(row['mode'])} kit_files={len(plan['stage'])} "
            f"boltz={plan['pins']['version']} cache={plan['cache']}"
        )
    else:
        rep.say(f"{rep.PREFIX} Check finished.")
    return rep.EXIT_OK


def knob_flags(a) -> dict:
    """Return the parsed `boltz predict` options as a dict."""
    return {k: getattr(a, k, None) for k in settings.KNOB_NAMES}


def knob_order(argv: List[str]) -> List[str]:
    """Return option names in command-line order, stopping at `--`."""
    out = []
    for tok_ in argv:
        if tok_ == "--":
            break
        # For example, --preprocessing-threads becomes preprocessing_threads.
        name = tok_[2:].split("=", 1)[0].replace("-", "_") if tok_.startswith("--") else None
        if name in settings.KNOB_NAMES and name not in out:
            out.append(name)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    # argparse accepts prefixes, so require the full flag.
    if getattr(a, "use_msa_server", None) and "--use_msa_server" not in argv:
        return _usage("--use_msa_server must be written in full, because it sends your sequences to a server")
    a.knob_order = knob_order(argv)
    if getattr(a, "no_compile", False):
        # Set this before the mode is resolved or any child process starts.
        modes.add_levers_off_word(modes.COMPILE_WORD)
    try:
        m = resolve_mode(a.mode)
    except ValueError as e:
        return _usage(str(e))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else rep.EXIT_USAGE
    if m != "off" and (own := ", ".join(word for word in modes.levers_off_words() if word in registry.LEVERS)):
        return _usage(
            f"{modes.LEVERS_OFF_ENV} contains {own}, but this kit cannot disable individual optimizations. Nothing "
            f"was run. Remove {own} from {modes.LEVERS_OFF_ENV}, or choose another --mode (off, exact, fast, big)"
        )
    if a.cmd == "check":
        return cmd_check(a)
    if a.cmd == "pred":
        if why := take_other_options(a, m):
            return _usage(why)
        if a.checkpoint:
            rep.say(
                f"{rep.PREFIX} NOTE with --checkpoint, Boltz predicts with {a.checkpoint} instead of the "
                "checkpoint in BOLTZ_CACHE"
            )
        if m == "off":
            if a.allow_partial:
                return _usage("--allow-partial cannot be used with --mode off")
            return cmd_pred_off(a)
        stray = ["--det"] if a.det is not None else []
        stray += ["`-- <stock args>`"] if [x for x in a.stock_args if x != "--"] else []
        if stray:
            return _usage(
                f"{', '.join(stray)} can only be used with --mode off. With --mode {m}, the supported options are "
                f"boltz predict's --{' --'.join(k for k in settings.KNOB_NAMES if k not in settings.WORKER_REFUSED)}, "
                "plus --seeds and --allow-partial"
            )
        if a.seed is not None and a.seeds is not None:
            return _usage("--seed S is the same as --seeds S. Give --seed or --seeds, not both")
        from . import worker

        seeds = [int(a.seed)] if a.seed is not None else worker.parse_seeds(a.seeds or "0")
        if not seeds:
            return _usage("--seeds contains no seed")
        return worker.run(
            m,
            a.input,
            a.out_dir,
            seeds,
            allow_partial=a.allow_partial,
            n_gpu=a.n_gpu,
            settings=knob_flags(a),
            unseeded=a.seed is None and not a.seeds,
        )
    if a.cmd == "warm":
        from . import warm

        return warm.run(m, a.out, allow_partial=a.allow_partial, n_gpu=a.n_gpu)
    return _usage(f"unknown command {a.cmd}")
