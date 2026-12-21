"""Run Flashzoi predictions, check the setup, or warm up the Triton cache."""

from __future__ import annotations

import argparse
import importlib.util
import os
import site
import subprocess
import sys
import tempfile
import time

from . import __version__, report
from .det import CUBLAS_ENV as DET_ENV
from .modes import ENV_MODE, MODES, check_mode

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
COMMANDS = ("pred", "check", "warm")


class CliError(ValueError):
    """A usage error (exit 2)."""


def effective_mode(flag: str | None) -> str:
    """Resolve the mode from --mode or $FLASHZOI_OPT, rejecting a conflict."""
    env = (os.environ.get(ENV_MODE) or "").strip().lower()
    if flag is not None and env and flag.strip().lower() != env:
        raise CliError(f"--mode {flag} conflicts with {ENV_MODE}={env} in the environment. Set only one of them.")
    try:
        return check_mode(flag)
    except ValueError as e:
        raise CliError(str(e)) from e


# Script that runs upstream Flashzoi for `--mode off`.
STOCK_SCRIPT_RELPATH = os.path.join("opt", "flashzoi_opt", "stock_pred.py")
ALLOW_PARTIAL_HELP = "has no effect (kept for compatibility)"


def stock_script() -> str:
    from . import stack

    p = os.path.join(stack.tree_home(), STOCK_SCRIPT_RELPATH)
    if not os.path.isfile(p):
        raise CliError(f"{p} was not found. Set MODEL_OPT to the flashzoi/ directory.")
    return p


def stock_env(det: bool) -> dict:
    """Return the environment for the upstream subprocess, without FLASHZOI_OPT."""
    from . import stack

    env = {k: v for k, v in os.environ.items() if k not in stack.STRIPPED_ENV}
    if not det:
        env.pop(DET_ENV, None)
    return env


def stock_command(a) -> list:
    cmd = [sys.executable, "-s", stock_script(), "--input", a.input, "--out", a.out]
    # Hide pip's per-user folder, unless borzoi-pytorch itself is installed there.
    origin = getattr(importlib.util.find_spec("borzoi_pytorch"), "origin", None) or ""
    if site.ENABLE_USER_SITE and origin.startswith(site.getusersitepackages() + os.sep):
        cmd.remove("-s")
    if a.det:
        cmd.append("--det")
    if getattr(a, "items", None):
        cmd += ["--items", a.items]
    if getattr(a, "tracks", None) and a.tracks != "all":
        cmd += ["--tracks", a.tracks]
    return cmd


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="flashzoi-opt", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"flashzoi_opt {__version__}")
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("pred", help="predict tracks for one-hot encoded sequences")
    p.add_argument("--mode", default=None, help=f"{'|'.join(MODES)} (default: $FLASHZOI_OPT if set, otherwise exact)")
    p.add_argument(
        "--input",
        default=None,
        help="directory of one-hot encoded sequences, one <name>.npy each (required unless you use --jobs)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="output directory for <name>.npy, rows.jsonl and opt_manifest.json (required unless you use --jobs)",
    )
    p.add_argument("--det", action="store_true", help="use PyTorch's deterministic algorithms")
    p.add_argument(
        "--items", default=None, help="predict only these sequences (comma-separated file names, without .npy)"
    )
    p.add_argument(
        "--tracks",
        default="all",
        help="tracks to return: all (default), indices and ranges such as 5,10-20, or @file with one entry per line",
    )
    p.add_argument(
        "--jobs",
        default=None,
        help="file with one 'input<TAB>out' pair of directories per line, used instead of --input, --out and --items",
    )
    p.add_argument("--allow-partial", action="store_true", help=ALLOW_PARTIAL_HELP)
    for name in ("check", "warm"):
        q = sub.add_parser(name)
        q.add_argument("--mode", default=None)
        if name == "warm":
            q.add_argument("--allow-partial", action="store_true", help=ALLOW_PARTIAL_HELP)
        if name == "check":
            q.add_argument("--json", action="store_true")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = _parser()
    if not argv:
        ap.print_usage(sys.stderr)
        return EXIT_USAGE
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_OK if e.code == 0 else EXIT_USAGE
    if a.command not in COMMANDS:
        ap.print_usage(sys.stderr)
        return EXIT_USAGE
    try:
        mode = effective_mode(a.mode)
    except CliError as e:
        sys.stderr.write(f"flashzoi-opt: {e}\n")
        return EXIT_USAGE
    try:
        if a.command == "pred":
            return cmd_pred(a, mode)
        if mode == "off":
            sys.stderr.write(f"flashzoi-opt: --mode off only works with pred\n")
            return EXIT_USAGE
        if a.command == "check":
            return cmd_check(a, mode)
        return cmd_warm(a, mode)
    except CliError as e:
        sys.stderr.write(f"flashzoi-opt: {e}\n")
        return EXIT_USAGE


def _refuse_in_place(inp, out) -> None:
    if inp and out and os.path.realpath(inp) == os.path.realpath(out):
        raise CliError(
            f"{out} is both the input and the output directory, so the results would overwrite the inputs. Choose "
            "another output directory."
        )


def _multi_jobs(a) -> list | None:
    """Return the planned (input, out, items) jobs for `pred --jobs`, or None without --jobs."""
    from . import multi, stack

    if not a.jobs:
        return None
    on_line = [f for f, v in (("--input", a.input), ("--out", a.out), ("--items", a.items)) if v]
    if on_line:
        why = f"--jobs cannot be combined with {', '.join(on_line)}, because the jobs file lists every input and output"
        report.log_refusal(why)
        raise _NotActive(why)
    try:
        jobs = stack.read_multi_jobs(a.jobs)
        for job in jobs:
            _refuse_in_place(*job)
        return multi.plan(jobs)
    except Exception as e:  # noqa: BLE001
        why = f"--jobs {a.jobs}: {str(e)[:400]}"
        report.log_refusal(why)
        raise _NotActive(why) from e


class _NotActive(RuntimeError):
    """An error that has already been logged (exit 3)."""


def settled_rc(counts: dict) -> int:
    return EXIT_OK if counts["failed"] == 0 else EXIT_FAILED


def partial_detail(rep: dict, where: str = "") -> str:
    return f"{','.join(rep.get('components_fallback') or [])}{where}"


def partial_allowed(rep: dict, where: str = "") -> str:
    """Warn that some optimizations may not have run."""
    return report.log_partial(partial_detail(rep, where))


def run_extra(counts: dict, allow_partial: bool) -> dict:
    """Return extra fields for the manifest."""
    return {
        "allow_partial": bool(allow_partial),
        **({"incomplete": f"{counts['ok']}/{counts['items']}"} if counts["failed"] else {}),
    }


def cmd_pred(a, mode: str) -> int:
    from . import inputs
    from . import stack

    if not a.jobs:
        _refuse_in_place(a.input, a.out)
    if mode == "off":
        stack.warn_of_transformers_5()
        try:
            planned = _multi_jobs(a)
        except _NotActive:
            return EXIT_NOT_ACTIVE
        if planned is None and not (a.input and a.out):
            raise CliError("pred needs --input and --out")
        if planned is None:
            r = subprocess.run(stock_command(a), env=stock_env(a.det), close_fds=False)
            return r.returncode
        worst = EXIT_OK  # With --jobs, run upstream once per job and return the worst exit code.
        # Copy a non-regular file such as a pipe, since every job rereads it.
        if a.tracks.startswith("@") and not os.path.isfile(a.tracks[1:]):
            copy = tempfile.NamedTemporaryFile()
            try:
                with open(a.tracks[1:], "rb") as fh:
                    copy.write(fh.read())
            except OSError as e:
                raise CliError(f"--tracks: {e}") from e
            copy.flush()
            a.tracks = "@" + copy.name
        for inp, out, items in planned:
            job = argparse.Namespace(input=inp, out=out, det=a.det, items=None, tracks=a.tracks)
            r = subprocess.run(stock_command(job), env=stock_env(a.det))
            worst = max(worst, r.returncode if r.returncode >= 0 else 128 - r.returncode)
        return worst
    try:
        planned = _multi_jobs(a)
    except _NotActive:
        return EXIT_NOT_ACTIVE
    items = None
    if planned is None:
        if not (a.input and a.out):
            raise CliError("pred needs --input and --out")
        try:
            items = inputs.list_items(a.input)
            if a.items:
                want = [x.strip() for x in a.items.split(",") if x.strip()]
                missing = [w for w in want if w not in {i for i, _ in items}]
                if missing:
                    raise CliError(f"--items: not found in the input directory: {missing}")
                items = [(i, p) for i, p in items if i in want]
                if not items:
                    raise CliError("--items names no sequences")
        except inputs.InputError as e:
            raise CliError(str(e)) from e
    from . import det as _det, loop, manifest, multi, weights
    from . import settings as _settings

    st = _settings.DEFAULT if (a.tracks or "all") == "all" else _settings.Settings(slices=a.tracks)
    try:
        st.n_tracks()  # Reject a bad --tracks before loading weights.
    except (ValueError, OSError) as e:
        raise CliError(str(e)) from e
    if a.det:
        _det.export_env()  # Set the `--det` environment before importing torch.
    rep = stack.activate(mode, strict=False, trigger="pred", jobs=(len(planned) if planned is not None else None))
    if not (rep.get("active") or rep.get("ran_original")):
        return EXIT_NOT_ACTIVE
    import torch

    numerics = _settings.apply_numerics(st)
    det_rec = _det.apply() if a.det else None
    pins = stack.read_pins()
    out_dirs = [a.out] if planned is None else [out for _, out, _ in planned]
    t0 = time.perf_counter()
    try:
        models, wrecs = weights.load_replicates(
            pins,
            st.replicates,
            "cuda",
            after_each=lambda m, rec: rep.get("active") and stack.apply_to(m, trigger="pred"),
        )
    except Exception as e:  # noqa: BLE001
        reason = f"{type(e).__name__}: {str(e)[:300]}"
        if not isinstance(e, stack.ActivationError):
            report.log_refusal(f"could not load the models: {reason}")
        for out in out_dirs:
            manifest.write(
                out,
                dict(stack.status(), active=False, reason=reason),
                command="pred",
                argv=sys.argv,
                exit_code=EXIT_NOT_ACTIVE,
                settings=dict(st.as_dict(), numerics_read_back=numerics),
                det=det_rec,
                weights=None,
                items=None,
            )
        return EXIT_NOT_ACTIVE
    torch.cuda.synchronize()
    load_once = time.perf_counter() - t0
    report.emit(report.ready_line(len(models), load_once))
    if planned is None:
        counts = loop.run_items(models, items, a.out, st, "cuda")
        rep = stack.settle()
        rc = settled_rc(counts)
        manifest.write(
            a.out,
            rep,
            command="pred",
            argv=sys.argv,
            exit_code=rc,
            settings=dict(st.as_dict(), numerics_read_back=_settings.read_back()),
            det=det_rec,
            weights=wrecs,
            items=counts,
            replicates=rep.get("models"),
            extra=run_extra(counts, a.allow_partial),
        )
        if rep.get("partial") and counts["ok"]:
            partial_allowed(rep)
        return rc
    n = len(planned)
    items_file = stack.absolute(a.jobs)
    report.emit(report.multi_ready_line(mode, load_once, n))

    partial_jobs = []

    def after_job(i, inp, out, counts, wall):
        rep = stack.settle()
        rc = settled_rc(counts)
        if rep.get("partial") and counts["ok"]:
            partial_jobs.append((i, rep))
        manifest.write(
            out,
            rep,
            command="pred",
            argv=sys.argv,
            exit_code=rc,
            settings=dict(st.as_dict(), numerics_read_back=_settings.read_back()),
            det=det_rec,
            weights=wrecs,
            items=counts,
            replicates=rep.get("models"),
            extra={
                "multi": {
                    "on": True,
                    "jobs": n,
                    "job_index": i,
                    "input": inp,
                    "items_file": items_file,
                    "load_once_s": round(float(load_once), 4),
                    "items_wall_s": round(float(wall), 4),
                },
                **run_extra(counts, a.allow_partial),
            },
        )

    t1 = time.perf_counter()
    res = multi.run_jobs(models, planned, st, "cuda", after_job=after_job)
    rc = EXIT_OK if res["failed"] == 0 else EXIT_FAILED
    report.emit(report.multi_done_line(n, res["ok"], res["failed"], load_once, time.perf_counter() - t1))
    if partial_jobs:
        where = f" in {len(partial_jobs)}/{n} job(s) ({','.join(str(i) for i, _ in partial_jobs)})"
        partial_allowed(partial_jobs[-1][1], where=where)
    return rc


def cmd_check(a, mode: str) -> int:
    import json
    from . import stack

    rep = stack.activate(mode, dry_run=True, trigger="check")
    report.emit(report.dry_run_line(rep))
    if getattr(a, "json", False):
        print(json.dumps({k: v for k, v in rep.items() if k != "resolution"}, indent=1, default=str))
    return EXIT_NOT_ACTIVE if rep.get("would_refuse") else EXIT_OK


def cmd_warm(a, mode: str) -> int:
    from . import warm

    res = warm.run(mode, allow_partial=a.allow_partial)
    report.emit(report.warm_line(res))
    if res.get("status") == "NOT ACTIVE":
        return EXIT_NOT_ACTIVE
    if res.get("status") == "PARTIAL":
        partial_allowed(res)
        return EXIT_OK
    return EXIT_OK if res.get("status") == "PASS" else EXIT_FAILED
