"""Command-line interface for AF2 initial guess with optional optimizations.

Usage:
    python -m af2ig_opt {pred,check,warm} [--mode MODE] ...
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import List, Optional, Tuple

from opt_core import report as _core_report, stock_proof as _core_stock_proof

from . import registry, TAG, __version__, det, manifest, modes, report as _report, seed as _seed, stack, stock_cli

COMMANDS = ("pred", "check", "warm")
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_INACTIVE = (
    _core_report.EXIT_OK,
    _core_report.EXIT_FAIL,
    _core_report.EXIT_USAGE,
    _core_report.EXIT_NOT_ACTIVE,
)
TIMERS_FILE = "timers.jsonl"  # Timer records from the driver (predict_pdb.py), relayed to stdout.


class Relay(threading.Thread):
    """Echo each complete line appended to the timers file to `stream`."""

    def __init__(self, path: str, stream=None):
        super().__init__(daemon=True)
        self.path, self.stream, self.stop, self.n = path, stream or sys.stdout, threading.Event(), 0

    def run(self):
        pos = 0
        while True:
            last = self.stop.is_set()  # Check before reading so the last pass sees every line.
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    fh.seek(pos)
                    for line in fh:
                        if not line.endswith("\n"):
                            break
                        pos += len(line.encode("utf-8"))
                        self.n += 1
                        print(line.rstrip("\n"), file=self.stream, flush=True)
            except FileNotFoundError:
                pass
            if last:
                return
            self.stop.wait(0.2)

    def finish(self):
        self.stop.set()
        self.join(timeout=5.0)


def mode_from(args) -> str:
    """Return the mode from --mode, else AF2IG_OPT, else the package default."""
    env = (os.environ.get(modes.ENV) or "").strip().lower() or None
    if args.mode and env and args.mode != env:
        raise SystemExit(f"{_report.PREFIX} --mode {args.mode} disagrees with {modes.ENV}={env}. Set only one of them.")
    mode = args.mode or env or modes.DEFAULT_MODE
    if mode not in modes.MODES:
        raise SystemExit(f"{_report.PREFIX} unknown mode {mode!r} (choose from {', '.join(modes.MODES)})")
    return mode


def allow_partial_from(args) -> bool:
    return bool(getattr(args, "allow_partial", False))


def driver_args(in_dir: str, out_dir: str, params: str, timers: str) -> List[str]:
    """Return the driver's I/O arguments, with outputs under `out_dir`."""
    return [
        "-pdbdir", glob.escape(in_dir), "-outpdbdir", os.path.join(out_dir, manifest.PDB_DIR),
        "-scorefilename", os.path.join(out_dir, manifest.SCORE_FILE),
        "-checkpoint_name", os.path.join(out_dir, manifest.CHECKPOINT), "-af2_dir", params, "-timers", timers,
    ]


def child_env(det_level: Optional[int]) -> Tuple[dict, List[str]]:
    """Return the child process environment and the variable names removed from it."""
    prefixes, _, _ = stock_cli.stock_environment(stack.pins())
    env, stripped = _core_stock_proof.strip_env(os.environ, prefixes)
    if det_level is not None:
        env.update(det.env(det_level, env))
    return env, stripped


def own_paths(extra: List[str]) -> argparse.Namespace:
    """Parse the path flags passed to the driver after `--`."""
    ap = argparse.ArgumentParser(add_help=False)
    for flag in ("-runlist", "-scorefilename", "-outpdbdir", "-checkpoint_name", "-af2_dir", "-timers"):
        ap.add_argument(flag, nargs="?")
    return ap.parse_known_args(extra)[0]


def requested(in_dir: str, runlist: Optional[str] = None) -> dict:
    """Map tags to PDB paths in `in_dir`, filtered by `runlist` unless it is empty."""
    paths = {os.path.basename(p)[: -len(".pdb")]: p for p in glob.glob(os.path.join(glob.escape(in_dir), "*.pdb"))}
    if not runlist or not os.path.isfile(runlist):
        return paths
    with open(runlist) as fh:
        names = {line.strip() for line in fh} - {""}
    if absent := sorted(names - paths.keys()):
        say(
            f"WARNING: {len(absent)} of the {len(names)} names in the -runlist file, such as {absent[0]}, have no PDB "
            "file in --pdbdir. They aren't run or counted."
        )
    return {tag: path for tag, path in paths.items() if tag in names or not names}


def say(text: str) -> None:
    print(f"{_report.PREFIX} {text}", file=sys.stderr, flush=True)


def lacks_side_chains(path: str) -> bool:
    try:
        text = pathlib.Path(path).read_bytes()
    except OSError:
        return False
    first = re.search(rb"(?m)^ATOM.{17}(.)", text)
    target = first and re.search(rb"\nATOM.{17}(?!%s)" % re.escape(first[1]), text)
    for part in (text[: target.start()], text[target.start() :]) if target else (text,):
        atoms = b"".join(
            re.findall(rb"ATOM.{8}( C[ABG].|C[ABG]. |  C[ABG])[ A](?!GLY|(?<!CA..).{13}(?:  [ -]0\.000){3})", part)
        )
        # ALA, SER and CYS lack CG.
        if atoms.count(b"CB") < atoms.count(b"CA") or 2 * atoms.count(b"CG") < atoms.count(b"CB") - sum(
            map(part.count, (b"CB  ALA", b"CB  SER", b"CB  CYS"))
        ):
            return True
        if (
            sum(
                part.count(b"CG  " + name) - 2 * part.count(b"CD  " + name) for name in (b"ARG", b"GLN", b"GLU", b"LYS")
            )
            > 0
        ):
            return True
    return False


def models_overlap(path: str) -> bool:
    try:
        models = [model for model in pathlib.Path(path).read_bytes().split(b"\nEND") if b"\nATOM" in model]
    except OSError:
        return False
    residues = [
        residue
        for model in models
        if len(models) > 1
        for residue in set(re.findall(rb"\nATOM.{17}(.{6})", b"\n" + model))
    ]
    return len(set(residues)) < len(residues)


def order_unclear(path: str) -> bool:
    """Return whether the file has insertion codes and a residue whose lines aren't contiguous."""
    try:
        runs = [
            residue
            for residue, _ in itertools.groupby(
                re.findall(rb"\nATOM.{17}(.{6})", b"\n" + pathlib.Path(path).read_bytes())
            )
        ]
    except OSError:
        return False
    return len(set(runs)) < len(runs) and not all(residue.endswith(b" ") for residue in runs)


def count_done(inputs: dict, items: List[dict], records: List[dict]) -> int:
    """Count inputs that finished, excluding any that failed in this run.

    A design that failed in this run may have incomplete or stale output files.
    """
    # A `failed` record may give the input's path or its tag, so check both.
    written, failed = ({r.get("tag") for r in records if r.get("kind") == kind} for kind in ("design", "failed"))
    written |= {it["tag"].removesuffix("_af2pred") for it in items if it["ok"]}
    return sum(tag in written and failed.isdisjoint((tag, path)) for tag, path in inputs.items())


# Non-int sentinel for `--precompile` given without a value, so no typed N can match it.
PRECOMPILE_DEFAULT_N = ("default N",)


def precompile_from(args, mode: str):
    """Parse `--precompile [N]` into (threads, ok), where threads is 0 if N is omitted."""
    v = getattr(args, "precompile", None)
    if v is None:
        return None, True
    if mode == "off":
        print(
            f"{_report.PREFIX} --precompile cannot be used with --mode off. Remove it, or use "
            "--mode exact, fast or big.",
            file=sys.stderr,
        )
        return None, False
    if v is PRECOMPILE_DEFAULT_N:
        return 0, True
    if v < 1:
        print(f"{_report.PREFIX} --precompile must be at least 1, got {v}", file=sys.stderr)
        return None, False
    return v, True


def no_compile_from(args) -> None:
    """Add `compile` to MODEL_OPT_LEVERS_OFF if --no-compile is set."""
    if getattr(args, "no_compile", False):
        cur = [w for w in os.environ.get(registry.LEVERS_OFF_ENV, "").split(",") if w]
        if registry.COMPILE_WORD not in cur:
            os.environ[registry.LEVERS_OFF_ENV] = ",".join(cur + [registry.COMPILE_WORD])


KERNELS = (registry.L8, registry.L10, registry.L11, registry.L19)
RESTART_WITHOUT = {
    modes.EXIT_NO_KERNELS: KERNELS,
    modes.EXIT_LAYER_REPLACED: (*KERNELS, registry.L9, registry.L12, registry.TRIMUL, "L13"),
}
# Errors from reading or writing a file, which a second try would not cure.
BAD_FILE = (
    r"(Exception|(Index|UnicodeDecode|OS|Permission|FileNotFound|IsADirectory)Error)\("
    r"|ValueError\(.(could not conv|invalid literal for int)"
)


def cmd_pred(args, without: tuple = (), failed: tuple = ()) -> int:
    mode = mode_from(args)
    no_compile_from(args)
    # Use realpath, not abspath, so '..' after a symlink resolves correctly.
    in_dir, out_dir = os.path.realpath(args.in_dir), os.path.realpath(args.out_dir)
    if not os.path.isdir(in_dir):
        print(f"{_report.PREFIX} --pdbdir {in_dir}: not a directory", file=sys.stderr)
        return EXIT_USAGE
    own = own_paths(args.extra)
    if own.runlist and pathlib.Path(own.runlist).is_fifo():  # A pipe can be read only once, so copy it for the driver.
        copy = tempfile.NamedTemporaryFile(prefix="af2ig_runlist_")
        copy.write(pathlib.Path(own.runlist).read_bytes())
        copy.flush()
        own.runlist = copy.name
        args.extra += ["-runlist", copy.name]
    inputs = requested(in_dir, own.runlist)
    if (
        not own.runlist
        and in_dir == os.path.realpath(own.outpdbdir or os.path.join(out_dir, "pdbs"))
        and (earlier := inputs.keys() & {tag + "_af2pred" for tag in inputs})
    ):
        say(
            f"NOTE: the predictions are written into the input folder, so {len(earlier)} file(s) named *_af2pred.pdb "
            "are left out of the inputs. Move them away before you use another --out."
        )
        inputs, rest = (
            {tag: path for tag, path in inputs.items() if tag not in earlier},
            tempfile.NamedTemporaryFile("w", prefix="af2ig_runlist_"),
        )
        print(*inputs, sep="\n", file=rest, flush=True)
        args.extra += ["-runlist", rest.name]
    n_in = len(inputs)
    if n_in == 0:
        print(
            f"{_report.PREFIX} --pdbdir {in_dir}: no *.pdb file"
            + " that the -runlist file names. Write one name on each line, without .pdb" * bool(own.runlist),
            file=sys.stderr,
        )
        return EXIT_USAGE
    precompile, ok = precompile_from(args, mode)
    if not ok:
        return EXIT_USAGE
    # Make activation check the weights that the driver will read.
    environ = os.environ if own.af2_dir is None else {**os.environ, stack.ENV_AF2_PARAMS: own.af2_dir or "."}
    if without:
        environ = {**environ, modes.ENV_LEVERS_OFF: ",".join([*modes.levers_off_from(environ), *without])}
    rep = stack.activate(mode, route="cli", environ=environ, precompile=precompile, det=args.det)
    refused = rep.get("gates") is None or any(
        not g["ok"] and not g.get("forced") and not g.get("aside") for g in rep["gates"].values()
    )
    if refused or (mode != "off" and not rep.get("active")):
        _report.log_activation(rep)
        return EXIT_INACTIVE
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        say(
            "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong "
            "with no error. On those GPUs, request a whole GPU."
        )
    timers_dir = tempfile.mkdtemp(prefix="af2ig_opt_timers_")  # Keep timer records out of the output directory.
    timers = os.path.join(timers_dir, TIMERS_FILE)
    dargs = driver_args(in_dir, out_dir, stack.params_dir(environ), timers) + list(args.extra or [])
    relays = [Relay(timers)]
    if own.timers:  # The driver writes timer records to a temporary file, so copy them to the user's `-timers` file.
        os.makedirs(os.path.dirname(os.path.realpath(own.timers)), exist_ok=True)
        relays.append(Relay(timers, open(own.timers, "a")))
    if own.timers is not None:
        dargs += ["-timers", timers]
    env, stripped = child_env(args.det)
    if mode != "off":  # Mode `off` never gets JAX's persistent compilation cache.
        env.update(rep.get("cache_env") or {})
        # Put the kit's flags first so the user's XLA flags take precedence.
        env["XLA_FLAGS"] = f"{modes.XLA_GRAPHS} {env.get('XLA_FLAGS', '')}".strip()
        env[modes.ENV_TIER] = mode if mode in modes.TIER_WORDS else "exact"
        env.update(rep.get("l19_env") or {})  # Set the triangle attention core dtype.
        # Keep the caller's own choice of precision, unless it would turn bf16 triangle attention back on.
        env.update(stack.lever_words_env() if rep.get("l19_env") or rep.get("l19_word_off") else {})
    if rep.get("memory_env"):
        env.update(rep.get("memory_env") or {})
    driver = os.path.join(stack.af2ig_dir(), stack.DRIVER)
    os.makedirs(out_dir, exist_ok=True)
    seeded = None
    if args.seed:  # The driver hardcodes seed 0, so other seeds need a patched temporary copy.
        try:
            seeded = _seed.seeded_dir(stack.af2ig_dir())
        except RuntimeError as e:
            print(f"{_report.PREFIX} {e}", file=sys.stderr)
            return EXIT_FAIL
        driver = seeded["driver"]
        dargs += [_seed.FLAG, str(args.seed)]
        rep["seed"] = args.seed
    if args.det is not None and _report.verbose():
        det.print_line(args.det, env)
    for relay in relays:
        relay.start()
    t0 = time.time()
    try:
        if mode == "off":
            child = [
                sys.executable, "-I", "-m", "af2ig_opt.stock_cli",
                "--pins", os.path.join(stack.tree_home(), "stock", "PINS.json"), "--det", str(args.det or 0),
                "--python", sys.executable, "--driver", driver, "--",
            ] + dargs
            rep["line_run"] = "none (the driver with no lever flag)"
            if _report.verbose():
                print(
                    f"{_report.PREFIX} STOCK line={' '.join(dargs)!r} "
                    f"det={'level=' + str(args.det) if args.det else 'off'} stripped={','.join(stripped) or 'none'}"
                    + (f" seed={args.seed}" if seeded else ""),
                    file=sys.stderr,
                    flush=True,
                )
            rc = subprocess.run(child, env=env).returncode
        else:
            _report.log_activation(rep)
            for lever, why in (rep.get("skipped") or {}).items():
                if lever != registry.L19:  # `L19` is tied to `L10`, so it gets no separate warning.
                    say(
                        f"WARNING: optimization {lever} ({registry.LEVERS[lever].switch}) is unavailable "
                        f"({why}). Continuing without it."
                    )
            child = [sys.executable, "-I", "-u", driver] + dargs + list(rep["resolution"].flags)
            rc = subprocess.run(child, env=env).returncode
    finally:
        if seeded:
            _seed.remove(seeded)
    wall = time.time() - t0
    for relay in relays:
        relay.finish()
    if rc in RESTART_WITHOUT and mode != "off" and not without:
        # The retry skips these failed inputs.
        failed = tuple(r for r in stack.timer_records(timers) if r.get("kind") == "failed")
        shutil.rmtree(timers_dir, ignore_errors=True)
        without = tuple(lever for lever in RESTART_WITHOUT[rc] if lever in (*rep["levers_planned"], *rep["skipped"]))
        return cmd_pred(args, without=without or KERNELS, failed=failed)
    records = [*failed, *stack.timer_records(timers)]
    errors = {r["tag"]: r["err"] for r in records if r.get("kind") == "failed" and not re.match(BAD_FILE, r["err"])}
    # A runlist has one stripped name per line, so it can't name every file.
    again = {tag: path for tag, path in inputs.items() if path in errors and tag.strip().splitlines() == [tag]}
    if again and rc == 0 and mode in ("fast", "big") and set(without) <= set(KERNELS):
        say(
            f"WARNING: {len(again)} design(s) failed, the first with {errors[next(iter(again.values()))][:500]}. "
            "Trying them again with AlphaFold's own layers, which is slower."
        )
        without = (*KERNELS, registry.L9, registry.L12, *[registry.L18] * (mode == "fast"))
        with tempfile.NamedTemporaryFile("w", prefix="af2ig_runlist_") as names:
            print(*again, sep="\n", file=names, flush=True)
            args.extra = [*args.extra, "-runlist", names.name, "-checkpoint_name", os.devnull]
            retry_rc = cmd_pred(args, without=without)
        if len(again) == n_in:  # The second run has reported on every input.
            shutil.rmtree(timers_dir, ignore_errors=True)
            return retry_rc
        if retry_rc == EXIT_OK:
            records = [r for r in records if r.get("kind") != "failed" or r["tag"] not in again.values()]
    n_ok = count_done(inputs, manifest.read_items(out_dir, own.scorefilename, own.outpdbdir) or [], records)
    incomplete = f"{n_ok}/{n_in}" if n_ok < n_in else None  # Missing outputs fail the run, even with --allow-partial.
    allow_partial = allow_partial_from(args)
    if mode != "off":
        rep.update(stack.applied(rep, timers))
        rep["allow_partial"] = allow_partial
    run_rc = (
        EXIT_OK
        if rc == 0
        else (EXIT_INACTIVE if rc == stock_cli.EXIT_REFUSED and (mode == "off" or n_ok == 0) else EXIT_FAIL)
    )
    partial, lost = [lever for lever in rep.get("partial") or [] if lever not in without], stack.lost(rep, records)
    for lever in lost if any(r.get("kind") == "design" for r in records) else ():
        say(
            f"WARNING: optimization {lever} ({registry.LEVERS[lever].switch}) didn't fully run, so this run was "
            f"slower: {rep['partial_reasons'][lever]}"
        )
    v = _core_report.verdict(
        run_rc, dict(rep, partial=[lever for lever in partial if lever not in lost]), allow_partial, incomplete
    )
    if _report.verbose():
        _report.print_lever_lines(rep)
        _report.print_peak_lines(records)
    partial_line = _core_report.partial_line(TAG, v, rep.get("partial_reasons"))
    if partial_line:
        print(partial_line, file=sys.stderr, flush=True)
    ran = [inputs[r["tag"]] for r in records if r.get("kind") == "design" and r["tag"] in inputs]
    if bare := sorted(filter(lacks_side_chains, ran)):
        say(
            f"WARNING: side chains are missing in {len(bare)} of {len(ran)} inputs, such as {bare[0]}. They were "
            "added, but the target's side-chain positions are only a guess. Scores can be much worse if backbone N, "
            "CA or C atoms are missing or at 0,0,0. If you correct the inputs, rerun with a new --out."
        )
    if several := sorted(filter(models_overlap, ran)):
        say(
            f"WARNING: {len(several)} input(s), such as {several[0]}, have the same residues in several MODELs. Often "
            "only the last coordinates are used, so scores can be wrong. "
            "Give each model its own file, or each copy of a "
            "chain its own id, and rerun with a new --out."
        )
    if modified := [r["tag"] for r in records if r.get("residues_left_out")]:
        say(
            f"WARNING: {len(modified)} input(s), such as {modified[0]}, have modified amino acids. Each is read as "
            "its standard residue or as glycine, or is left out, so the scores may be wrong."
        )
    if unknown := [r["tag"] for r in records if r.get("unknown_residues")]:
        say(
            f"WARNING: {len(unknown)} input(s), such as {unknown[0]}, have residues with unknown names. Those "
            "residues are missing from the predicted structures, and can distort every score. Give them standard "
            "names or delete them, and rerun with a new --out."
        )
    if mixed := sorted(filter(order_unclear, ran)):
        say(
            f"WARNING: {len(mixed)} input(s), such as {mixed[0]}, have insertion codes and don't keep each residue's "
            "atoms together. Residues may be read out of order, so check the predicted sequence."
        )
    if bad := [r["tag"] for r in records if r.get("bad_atoms")]:
        say(
            f"WARNING: in {len(bad)} input(s), such as {bad[0]}, a residue lacks its N, CA or C atom, or has an atom "
            "that isn't 1 to 10 Angstroms from its CA. Their scores can be much worse. Add or correct those atoms "
            "(misplaced side-chain atoms can just be deleted), and rerun with a new --out."
        )
    _report.print_exit(
        mode,
        route="cli",
        items=f"{n_ok}/{n_in}",
        det="on" if args.det else "off",
        driver_rc=rc,
        wall_s=f"{wall:.1f}",
        partial=",".join([*without, *partial]) or "none",
        allow_partial="on" if allow_partial else "off",
        **({"seed": args.seed} if seeded else {}),
    )
    shutil.rmtree(timers_dir, ignore_errors=True)
    return v["exit_code"]


def cmd_check(args) -> int:
    mode = mode_from(args)
    precompile, ok = precompile_from(args, mode)
    if not ok:
        return EXIT_USAGE
    no_compile_from(args)
    rep = stack.activate(mode, route="cli", dry_run=True, precompile=precompile, det=getattr(args, "det", None))
    _report.log_activation(rep)
    if args.json:
        print(json.dumps({k: v for k, v in rep.items() if k != "resolution"}, indent=1, default=str))
    return EXIT_INACTIVE if rep.get("would_refuse") else EXIT_OK


def cmd_warm(args) -> int:
    from . import warm

    os.environ["PYTHONSAFEPATH"] = "1"  # Keep the current directory off sys.path in `warm` subprocesses.
    mode = mode_from(args)
    no_compile_from(args)
    os.environ.pop(modes.ENV, None)  # Unset AF2IG_OPT so it can't conflict with the subprocess's --mode.
    if args.lengths:  # Compile the given lengths ahead of time so later runs hit the caches.
        try:
            lengths = warm.parse_lengths(args.lengths)
        except ValueError as e:
            say(str(e))
            return EXIT_USAGE
        r = warm.run_lengths(lengths, mode=mode, det=args.det, out_dir=args.out_dir)
    else:
        r = warm.run(out_dir=args.out_dir, det=args.det)
    return EXIT_OK if r["ok"] else (EXIT_INACTIVE if r.get("inactive") else EXIT_FAIL)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="af2ig-opt", description="Predict and score binder-target complexes with AlphaFold 2 initial guess."
    )
    ap.add_argument("--version", action="version", version=f"af2ig_opt {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument(
            "--mode",
            choices=modes.MODES,
            default=None,
            help=f"default: {modes.ENV} if set, otherwise {modes.DEFAULT_MODE}",
        )
        p.add_argument(
            "--no-compile",
            dest="no_compile",
            action="store_true",
            help="accepted for compatibility with the other kits, and has no effect",
        )

    p = sub.add_parser("pred", help="predict a directory of binder/target complexes")
    common(p)
    p.add_argument("--pdbdir", dest="in_dir", required=True)
    p.add_argument("--out", dest="out_dir", required=True)
    p.add_argument(
        "--det", type=int, choices=sorted(det.LEVELS), default=None, help="1 makes results reproducible from run to run"
    )
    p.add_argument(
        "--precompile",
        type=int,
        nargs="?",
        const=PRECOMPILE_DEFAULT_N,
        default=None,
        metavar="N",
        help=(
            f"compile the model for up to N input lengths in parallel (default: {modes.PRECOMPILE_THREADS}). Not "
            "available with --mode off"
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for the input features and the model (default: 0, as in the original)",
    )
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help=f"don't exit with {EXIT_INACTIVE} when a speed-up could not be confirmed to have run",
    )
    p.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="options for predict_pdb.py, after -- (for example -recycle N or -runlist FILE)",
    )
    p.set_defaults(fn=cmd_pred)

    p = sub.add_parser("check", help="check the setup without running a prediction")
    common(p)
    p.add_argument("--json", action="store_true")
    p.add_argument("--precompile", type=int, nargs="?", const=PRECOMPILE_DEFAULT_N, default=None, metavar="N")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("warm", help="run one example in mode off, or compile ahead of time with --lengths")
    common(p)
    p.add_argument("--out", dest="out_dir", default=None)
    p.add_argument("--det", type=int, choices=sorted(det.LEVELS), default=None)
    p.add_argument(
        "--lengths",
        default=None,
        metavar="L1,L2,…",
        help=(
            "total lengths (binder plus target residues) to compile for. Use the same --config, --mode and "
            "--det as for your predictions"
        ),
    )
    p.set_defaults(fn=cmd_warm)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else EXIT_USAGE
    undeclared = stack.undeclared_env()
    if undeclared:
        print(
            f"{_report.PREFIX} unknown environment variable(s): {', '.join(undeclared)}. Fix the spelling or unset "
            f"them. Valid names: {', '.join(stack.DECLARED_ENV)}",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if getattr(args, "extra", None) and args.extra[:1] == ["--"]:
        args.extra = args.extra[1:]
    if getattr(args, "extra", None):
        bad = stock_cli.forbidden(args.extra)
        if bad:
            print(
                f"{_report.PREFIX} {', '.join(bad)} cannot follow --. Use --mode to choose the optimizations.",
                file=sys.stderr,
            )
            return EXIT_USAGE
    try:
        return int(args.fn(args))
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return EXIT_USAGE
        return int(e.code or 0)
