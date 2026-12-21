"""Command-line interface for ESM-IF1 sequence sampling and setup checks.

Usage:
    esm_if1-opt design (PDBFILE | --input PATH) [--mode off|fast] [options]
    esm_if1-opt check [--mode off|fast]
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from opt_core import gates, stock_proof, weights_folder
from opt_core.home import HomeError

from . import ActivationError, batched, inputs, lines, manifest, modes, outputs, report, settings, stack, upstream_fix

VERBS = ("design", "check")
PROOF_FILE = "stock_env_proof.json"
USAGE = """\
usage: esm_if1-opt design (PDBFILE | --input PATH) [--outpath FILE | --out DIR] [--mode off|fast]
                          [--chain C] [--temperature T] [--num-samples N] [--seed N] [--det [0|1]]
                          [--batch_size B] [--multichain-backbone | --singlechain-backbone] [--nogpu]
       esm_if1-opt check [--mode off|fast]

Use 'design' to sample sequences, or 'check' to check the installation. Add --help to either for details.
"""


def _usage(msg: str) -> int:
    report.emit(f"{report.PREFIX} ERROR: {msg}")
    return report.EXIT_USAGE


def sigterm_on_parent_exit():
    """Return a preexec_fn that sends the child SIGTERM when its parent exits (Linux only)."""
    prctl, set_parent_death_signal = getattr(ctypes.CDLL(None), "prctl", None), 1
    return prctl and (lambda: prctl(set_parent_death_signal, int(signal.SIGTERM), 0, 0, 0))


def cmd_design(tokens: List[str]) -> int:
    t0 = time.time()
    p = settings.parser()
    mode = None
    try:
        ns = p.parse_args(tokens)
        script = stack.stock_script()
        edited = gates.sha256_file(script) != stack.SCRIPT_SHA256
        if defaults := edited and stack.script_defaults(script):
            p.set_defaults(**defaults | ({"outpath": None} if ns.out else {}))
            ns = p.parse_args(tokens)
        ns.pdbfile, ns.input, ns.out, ns.outpath = map(stack.followed, (ns.pdbfile, ns.input, ns.out, ns.outpath))
        # Upstream accepts --out as an abbreviation of --outpath.
        if not (ns.outpath or os.path.isdir(ns.pdbfile or ".") or os.path.isdir(ns.out or ".")) and str(
            ns.out
        ).endswith((".fasta", ".fa")):
            ns.out, ns.outpath = None, ns.out
        mode = modes.resolve(ns.mode)
        # Default to `DEFAULT_SEED` for `--det` and for mode `off`, which ignores the seed.
        if ns.seed == p.get_default("seed") and (ns.det or mode == modes.OFF):
            ns.seed = batched.DEFAULT_SEED
        kit = settings.check_values(ns)
        input_path = inputs.input_arg(ns)  # Exactly one of the positional PDB file or --input.
        files, stems = inputs.resolve(input_path)
        out_dir, fasta_paths = outputs.plan(ns.out, ns.outpath, files, stems)
        if edited and not defaults:
            ignored = "" if mode == modes.OFF else ", but --mode fast ignores this script. To run it, use --mode off"
            report.emit(
                f"{report.PREFIX} WARNING: {script} has been modified{ignored}. Changes to its defaults for "
                "--temperature, --num-samples and --outpath have no effect in either mode."
            )
        if mode != modes.OFF and Path(files[0]).is_fifo():
            report.emit(
                f"{report.PREFIX} WARNING: SPEED-UP OFF: the input is a pipe, but --mode fast needs a regular file. "
                "Switching to --mode off."
            )
            mode = modes.OFF
        fixes = upstream_fix.resolve(upstream_fix.parse(ns.upstream_fix), stack.tree_home())
        rep = stack.enable(mode, environ={})
        if stack.refusal():
            raise ActivationError(stack.refusal())
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else report.EXIT_USAGE
    except (
        modes.ModeError,
        settings.SettingsError,
        inputs.InputError,
        outputs.OutputError,
        upstream_fix.UnknownUpstreamFix,
    ) as e:
        return _usage(str(e))
    except (ActivationError, HomeError) as e:
        report.emit(report.refused(str(e), mode))
        return report.EXIT_NOT_ACTIVE
    route = modes.route_of(mode)
    fix_tokens = upstream_fix.child_tokens(fixes)
    outpath = None if ns.out else fasta_paths[stems[0]]
    if mode == modes.OFF:
        report.emit(report.not_active_stock())
        ignored = [("seed", kit["seed"]), ("batch_size", kit["batch"])] + ([("det", 1)] if kit["det"] else [])
        report.emit(
            report.not_applied(
                route,
                ignored,
                "--mode off runs the original script, which sets no seed and samples one sequence at a time",
            )
        )
    else:
        report.emit(
            report.active_line(
                rep,
                batch_size=kit["batch"],
                seed=kit["seed"],
                det=kit["det"],
                multichain=bool(ns.multichain_backbone),
                nogpu=bool(ns.nogpu),
            )
        )
        if kit["det"]:
            report.emit(
                report.not_applied(
                    route,
                    [("det", 1)],
                    f"--det only sets the default seed to {batched.DEFAULT_SEED}; PyTorch's deterministic algorithms "
                    "are not enabled or needed",
                )
            )
    weights = stack.stage_torch_home()
    report.emit(report.weights_line(weights))
    weights_folder.warn_of_failed(report.PREFIX, [stack.weights_env() or os.path.realpath(stack.hub_entry())])
    stack.warn_of_download()
    th = weights["torch_home"]
    for d in {os.path.dirname(p) for p in fasta_paths.values()} | {out_dir}:
        os.makedirs(d, exist_ok=True)
    record_dir, started = out_dir, t0
    try:
        # Some file systems can't stat deleted files.
        with tempfile.TemporaryFile(dir=out_dir) as probe, contextlib.suppress(OSError):
            started = os.fstat(probe.fileno()).st_mtime  # File system time may lag the local clock.
        for stale in (manifest.TIMING, manifest.FILENAME, PROOF_FILE):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(os.path.join(out_dir, stale))
    except OSError:  # The output folder is read-only or has another user's records.
        if not os.access(outpath or "", os.W_OK):
            # Fail here, before the run, if the output folder is not writable.
            tempfile.TemporaryFile(dir=out_dir).close()
        record_dir = os.path.abspath(tempfile.mkdtemp(prefix="esm_if1_run-", dir=stack.temp_root()))
    proof_json = os.path.join(record_dir, PROOF_FILE)
    if mode == modes.OFF:
        env, removed = stack.stock_env(record_dir, dict(os.environ, TORCH_HOME=th))
    else:
        env, removed = stack.kit_env(record_dir, dict(os.environ, TORCH_HOME=th)), []
    children, ends_with_us = [], sigterm_on_parent_exit()
    if mode == modes.OFF:  # Mode `off` runs upstream's script once per structure.
        for f, stem in zip(files, stems):
            cmd = stock_proof.stock_command(
                sys.executable,
                report.STOCK_CHILD,
                proof_json=proof_json,
                env_absent=stack.MUST_BE_ABSENT_PREFIXES,
                kit_dirs=[],
                module_prefixes=[],
                args=fix_tokens + [script] + settings.script_argv(ns, os.path.abspath(f), fasta_paths[stem]),
            )
            if cmd[1] == "-s":  # Let upstream import from the user's site-packages.
                del cmd[1]
            launch_ts = time.time()
            rc = subprocess.run(
                cmd, env=env, cwd=stack.tree_home(), preexec_fn=ends_with_us, close_fds=False
            ).returncode
            exit_ts = time.time()
            children.append(
                {
                    "name": stem,
                    "argv": cmd,
                    "launch_ts": round(launch_ts, 3),
                    "exit_ts": round(exit_ts, 3),
                    "wall_s": round(exit_ts - launch_ts, 3),
                    "rc": rc,
                }
            )
            lines.emit(
                report.invocation_line(
                    route, stem, os.path.basename(script), launch_ts, exit_ts, rc, stack.cache_word(th)
                ),
                always=rc != 0,
            )
            if rc == stock_proof.EXIT_NOT_STOCK and not manifest.proof_ok(proof_json):
                return report.EXIT_NOT_ACTIVE  # The child found a modified environment and ran nothing.
    else:
        if ns.seed == p.get_default("seed"):
            env[batched.UNSEEDED_ENV] = "1"
        cmd = (
            [sys.executable, "-m", report.KIT_CHILD]
            + fix_tokens
            + settings.driver_argv(ns, os.path.abspath(input_path), out_dir=out_dir, outpath=outpath)
        )
        launch_ts = time.time()
        rc = subprocess.run(cmd, env=env, cwd=stack.tree_home(), preexec_fn=ends_with_us, close_fds=False).returncode
        exit_ts = time.time()
        children.append(
            {
                "name": "pass",
                "argv": cmd,
                "launch_ts": round(launch_ts, 3),
                "exit_ts": round(exit_ts, 3),
                "wall_s": round(exit_ts - launch_ts, 3),
                "rc": rc,
            }
        )
        lines.emit(
            report.invocation_line(route, "pass", report.KIT_CHILD, launch_ts, exit_ts, rc, stack.cache_word(th))
        )
    rc = next((c["rc"] for c in children if c["rc"] != 0), 0)
    if (
        weights["hub_entry"] == "linked"
        and os.path.isfile(stack.hub_entry(th))
        and not os.path.islink(stack.hub_entry(th))
    ):
        report.emit(
            f"{report.PREFIX} FAILED: {stack.weights_env()} or its link in {th} disappeared during the run, "
            "so fair-esm downloaded the official checkpoint and used that instead. Make sure the file "
            "exists, then run the command again."
        )
        rc = rc or 1
    cache = stack.cache_word(th)
    census = outputs.census_paths(fasta_paths, int(ns.num_samples), since=started if rc else 0)
    if n_long := census.pop("n_items_long"):
        report.emit(
            f"{report.PREFIX} NOTE: the designs for {n_long} of {len(files)} inputs are longer than {outputs.LONG} "
            f"residues. Residues past the {outputs.LONG}th may be unreliable."
        )
    v = report.verdict(rc, rep, census["incomplete"])
    census["pass_status"] = "ok" if v["exit_code"] == 0 else ("failed" if rc != 0 else "incomplete")
    records = manifest.read_records(os.path.join(record_dir, manifest.TIMING))
    if outpath and not rc and (outpath == "/dev/stdout" or not os.path.isfile(outpath)):
        # A pipe can't be read back, so go by the input's length, which only `fast` records.
        if max((r["length"] for r in records if "length" in r), default=float("inf")) > outputs.LONG:
            report.emit(f"{report.PREFIX} NOTE: any residues past the {outputs.LONG}th of a design may be unreliable.")
    batch = {"value": kit["batch"], "applied": mode != modes.OFF}
    if mode != modes.OFF:
        # Report what the child actually ran, according to its records.
        if reduced := [r["batch"] for r in records if r.get("parent") == os.getpid()]:
            batch["reduced_to"] = min(reduced)
        for text in report.lever_lines(rep, batch_size=kit["batch"], records=records):
            lines.emit(text + (f" reduced_to={min(reduced)}" if reduced else ""))
    kit_block = {
        "route": route,
        "levers": list(rep.get("levers_applied") or []),
        "device": manifest.device_of(records),
        "settings": {
            "num_samples": int(ns.num_samples),
            "temperature": float(ns.temperature),
            "chain": ns.chain,
            "multichain_backbone": bool(ns.multichain_backbone),
            "nogpu": bool(ns.nogpu),
        },
        "seed": {"value": kit["seed"], "applied": mode != modes.OFF},
        "batch": batch,
        "det": {"requested": kit["det"], "applied": False},
        "upstream_fix": [fid for fid, _ in fixes],
        "inputs": {"path": os.path.abspath(input_path), "n": len(files), "stems": list(stems)},
        "outputs": {
            "dir": out_dir,
            "seqs": (outputs.SEQS_DIR if ns.out else ""),
            "files": [os.path.relpath(fasta_paths[s], out_dir) for s in stems],
        },
        "weights": dict(weights, cache=cache),
        "children": children,
        "environment_removed": {"variables": removed},
        "proof": manifest.read_proof(proof_json) if mode == modes.OFF else None,
        "script": script if mode == modes.OFF else None,
    }
    path = manifest.write_run(
        record_dir,
        mode=mode,
        route=route,
        report_=rep,
        command=list(sys.argv),
        kit=kit_block,
        census=census,
        exit_=v,
        wall_s=time.time() - t0,
        records=records,
    )
    report.emit(manifest.line(path))
    lines.emit(
        report.exit_line(
            mode=mode,
            route=route,
            rc=rc,
            inputs=len(files),
            n_fasta=census["n_items_complete"],
            designs_written=census["n_records"],
            designs_expected=len(files) * int(ns.num_samples),
            wall=time.time() - t0,
            incomplete=census["incomplete"],
            exit_code=v["exit_code"],
        ),
        always=v["exit_code"] != 0,
    )
    return int(v["exit_code"])


def cmd_check(tokens: List[str]) -> int:
    p = argparse.ArgumentParser(
        prog="esm_if1-opt check",
        description="Show the installed packages, the checkpoint's checksum and the GPU without running the model.",
    )
    p.add_argument(
        "--mode",
        default=None,
        metavar="MODE",
        help=(
            f"mode to check: {' or '.join(modes.MODES)} (default: ${modes.ENV_MODE} if set, "
            f"otherwise {modes.DEFAULT_MODE})"
        ),
    )
    try:
        ns = p.parse_args(tokens)
        mode = modes.resolve(ns.mode)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else report.EXIT_USAGE
    except modes.ModeError as e:
        return _usage(str(e))
    try:
        f = stack.facts()
    except HomeError as e:
        report.emit(report.refused(str(e), mode))
        return report.EXIT_NOT_ACTIVE
    g = stack.gpu()
    tm = stack.target_match(g)
    wpath = (
        f["weights"]["env"]
        if f["weights"]["env_is_file"]
        else (f["weights"]["hub_entry"] if f["weights"]["hub_entry_present"] else None)
    )
    size = os.path.getsize(wpath) if wpath else None
    digest = gates.sha256_file(wpath) if wpath else None
    if detour := wpath and stack.detour(wpath):
        report.emit(f"{report.PREFIX} WARNING: {detour}")
        digest = None
    report.emit(
        report.line(
            "CHECK",
            upstream=f"facebookresearch/esm@{stack.UPSTREAM_COMMIT[:8]}",
            fair_esm=f["upstream"]["installed"] or "none",
            carried=stack.FAIR_ESM_VERSION,
            archive=stack.ARCHIVE,
            torch=f["torch"] or "none",
            stack=f["stack_key"],
            python=sys.executable,
        )
    )
    report.emit(
        report.line(
            "CHECK",
            weights=stack.WEIGHTS_FILE,
            path=wpath or "none",
            bytes=size if size is not None else "none",
            expected_bytes=stack.WEIGHTS_BYTES,
            sha256=digest or "none",
            expected_sha256=stack.WEIGHTS_SHA256,
            match=("none" if digest is None else str(digest == stack.WEIGHTS_SHA256)),
            torch_home=f["weights"]["torch_home"],
        )
    )
    ok = bool(f["upstream"]["installed"] and f["torch"])
    why = (
        stack.refusal() or stack.known_problem(g)
        if ok
        else "fair-esm or torch is missing from this Python environment. See README.md for setup instructions"
    )
    try:
        if not stack.script_defaults(script := stack.stock_script()) and mode != modes.OFF:
            report.emit(
                f"{report.PREFIX} WARNING: {script} has been modified, but --mode fast ignores this script. "
                "To run it, use --mode off."
            )
    except HomeError as e:
        why = why or str(e)
    ok = not why
    report.emit(
        report.dry_run_line(
            mode=mode,
            route=modes.route_of(mode),
            levers=(",".join(modes.levers(mode)) or "none"),
            esm=f["upstream"]["installed"] or "none",
            torch=f["torch"] or "none",
            gpu=report.gpu_word(g),
            target=tm["target"] or "none",
            match=("none" if tm["match"] is None else str(tm["match"])),
            weights=(
                "env" if f["weights"]["env_is_file"] else ("hub" if f["weights"]["hub_entry_present"] else "absent")
            ),
            ok=str(ok),
        )
    )
    stack.warn_of_download()
    if (biotite := gates.dist_version("biotite")) and not biotite.startswith("0."):
        report.emit(
            f"{report.PREFIX} WARNING: fair-esm needs biotite older than 1.0, but {biotite} is installed, so the "
            "design command may fail."
        )
    if not ok:
        report.emit(report.refused(why, mode))
        return report.EXIT_NOT_ACTIVE
    return report.EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        sys.stderr.write(USAGE)
        return report.EXIT_OK
    if not argv or argv[0] not in VERBS:
        sys.stderr.write(USAGE)
        return report.EXIT_USAGE
    verb, tokens = argv[0], argv[1:]
    return cmd_design(tokens) if verb == "design" else cmd_check(tokens)


if __name__ == "__main__":
    sys.exit(main())
