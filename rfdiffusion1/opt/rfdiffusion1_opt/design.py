"""Run RFdiffusion designs from upstream's run_inference.py Hydra overrides.

Mode `off` runs upstream's script for each case in a clean subprocess. Other modes run all cases in
one driver process, unless `apart` asks to separate those that could affect each other.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import glob
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from . import configured, det, manifest as _manifest, outputs as _outputs, report as _report, stack, upstream_args
from .modes import numerics
from .modes import MODE_NAMES, MODES, Resolution, default_mode, resolve
from .registry import FORBIDDEN_LINES, KIT_DIRS, LEVERS
from opt_core.process import sigterm_on_parent_exit
from opt_core.oom import is_oom
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE  # noqa: F401

NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
NULL = "null"
UNSERVED_FMT = "{mode} mode does not support {reasons}. Use --mode off to run the original RFdiffusion."


class DesignError(ValueError):
    """Raised when a design input is rejected."""


class UsageError(DesignError):
    """Raised when a command-line target is missing or not allowed."""


def case_from_overrides(overrides, cwd: Optional[str] = None) -> dict:
    """Build one case from upstream's run_inference.py Hydra overrides."""
    ua = upstream_args.parse([str(o) for o in (overrides or [])])
    t = upstream_args.target(ua, cwd)
    if (
        t.pdb == NULL
        and t.contigs == NULL
        and not ua.flags
        and not upstream_args.switched_on("scaffoldguided.scaffoldguided", ua.value("scaffoldguided.scaffoldguided"))
    ):
        raise UsageError(
            "no target was given. Pass RFdiffusion's settings, such as inference.input_pdb=FILE and "
            "'contigmap.contigs=[...]'."
        )
    row = {
        "name": NAME_RE.sub("_", t.name) if not NAME_RE.match(t.name) else t.name,
        "pdb": t.pdb,
        "contigs": t.contigs,
        "hotspots": t.hotspots,
        "num_designs": t.num_designs,
        "startnum": t.startnum,
        "prefix": t.prefix,
        "startnum_compose": ua.value("inference.design_startnum"),
    }
    if t.ckpt_override:
        row["ckpt_path"] = t.ckpt_override
    return row


def write_cases(cases: List[dict], directory: str, out_dir: str, name: str = "cases.json") -> str:
    os.makedirs(directory, exist_ok=True)
    p = os.path.join(directory, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump([dict(c, prefix=_outputs.case_prefix(c, out_dir)) for c in cases], fh, indent=1)
    return p


def scratch_dir(tag: str) -> str:
    work = tempfile.mkdtemp(prefix=f"rfdiffusion1_opt_{tag}_", dir=stack.unless_shared(tempfile.gettempdir()))
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    return work


def refusals(mode: Optional[str], overrides) -> List[str]:
    """Return the reasons `mode` cannot run this request, or [] if it can."""
    if (mode or default_mode()) == "off":
        return []
    return upstream_args.refused(upstream_args.parse([str(o) for o in (overrides or [])]))


def refuse_unserved(mode: Optional[str], overrides) -> Optional[Tuple[int, dict]]:
    """Report an unsupported request and return (exit code, record), or None if it is supported."""
    m = mode or default_mode()
    why = refusals(m, overrides)
    if not why:
        return None
    reason = UNSERVED_FMT.format(mode=m, reasons="; ".join(why))
    _report.emit(_report.not_active_line(reason))
    return EXIT_NOT_ACTIVE, {"status": "refused", "reason": reason, "mode": m, "refused": why}


def compose_overrides(mode: Optional[str], overrides) -> List[str]:
    ov = [str(o) for o in (overrides or [])]
    return ov if (mode or default_mode()) == "off" else upstream_args.parse(ov).compose_tokens()


def request(mode: Optional[str], overrides) -> Tuple[str, Optional[Tuple[int, dict]], Optional[List[str]]]:
    """Return (mode, rejection or None, composed overrides) for a request."""
    m = stack._mode_from_env(mode) or default_mode()
    refused = refuse_unserved(m, overrides)
    return m, refused, (None if refused or overrides is None else compose_overrides(m, overrides))


def kit_dir_of(prefix_case: dict, out_dir: str) -> str:
    return out_dir if prefix_case.get("prefix") else os.path.join(out_dir, prefix_case["name"])


def stock_overrides(case: dict, out_dir: str, weights: str, res: Resolution, det_flag: bool = False) -> List[str]:
    """Return upstream's overrides for one case.

    Overrides for cases without a `prefix` follow rfd_bench.py:133-143, build_conf.
    """
    typed = list(res.settings.stock_overrides)
    typed_keys = {o.split("=", 1)[0] for o in typed}
    weights = stack.hydra_path(weights)
    if case.get("prefix"):
        ov = [o for o in typed if o != configured.LEFT_TO_CONFIG]
        # Match either = or : because users may write KEY=, ++KEY= or {KEY: ...}.
        if weights and not any(re.search(r"model_directory_path\s*[=:]", o) for o in typed):
            ov.append(f"inference.model_directory_path={weights}")
        return ov + det.stock_overrides(det_flag, typed)
    prefix = _outputs.case_prefix(case, out_dir)
    ov = [
        f"inference.input_pdb={case['pdb']}",
        f"inference.output_prefix={prefix}",
        f"inference.model_directory_path={weights}",
        f"inference.num_designs={case['num_designs']}",
        f"inference.design_startnum={case.get('startnum', 0)}",
        f"contigmap.contigs={case['contigs']}",
        f"ppi.hotspot_res={case['hotspots']}",
    ]
    ov += det.stock_overrides(det_flag, typed)
    ov += typed
    if case.get("ckpt"):
        ov.append(f"inference.ckpt_override_path={os.path.join(weights, case['ckpt'])}")
    return ov


def with_overrides(cases: List[dict], *args) -> List[dict]:
    return [dict(c, overrides=stock_overrides(c, *args)) if c.get("prefix") else c for c in cases]


def process_groups(res: Resolution, cases: List[dict], tag: str) -> Dict[str, List[dict]]:
    """Split the cases into groups that can share a driver process, each with its own tag.

    Hotspots decide the default checkpoint, which upstream loads only once. Its rounding also depends on what ran
    earlier, so `exact` runs each seeded case alone, as `off` does.
    """

    def key(case):
        if res.mode == "exact" and det.SEED_OVERRIDE in res.settings.compose_overrides:
            return object()
        return case.get("ckpt"), str(case["hotspots"]).strip().lower() == NULL

    return {f"{tag}_{i + 1}" if i else tag: list(group) for i, (_, group) in enumerate(itertools.groupby(cases, key))}


def stock_environment(environ=None) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Return (env, removed names, forbidden prefixes) for upstream's clean subprocess."""
    environ = os.environ if environ is None else environ
    se = stack.pins()["stock_environment"]
    absent, allowed = list(se["must_be_absent_prefixes"]), list(se.get("allowed_exceptions", []))
    env, stripped = {}, []
    for k, v in environ.items():
        hit = (
            any(((n.endswith("_") or n.startswith("RFD_")) and k.startswith(n)) or k == n for n in absent)
            and k not in allowed
        )
        if hit:
            stripped.append(k)
            continue
        env[k] = v
    env.setdefault(*stack.DGL_BACKEND)
    env["PYTHONSAFEPATH"] = "1"  # Keep the working directory off sys.path for `python -m`.
    kits = [stack.kit_dir(k) for k in KIT_DIRS]
    if env.get("PYTHONPATH"):
        keep = [
            p
            for p in env["PYTHONPATH"].split(os.pathsep)
            if p and not any(os.path.realpath(p).startswith(os.path.realpath(d)) for d in kits)
        ]
        env["PYTHONPATH"] = os.pathsep.join(keep)
        if not env["PYTHONPATH"]:
            del env["PYTHONPATH"]
    return env, sorted(stripped), absent


def stock_command(
    case: dict,
    out_dir: str,
    rfd: str,
    weights: str,
    res: Resolution,
    python: Optional[str] = None,
    det_flag: bool = False,
) -> List[str]:
    import sysconfig

    se = stack.pins()["stock_environment"]
    proof = os.path.join(kit_dir_of(case, out_dir), "stock_env_proof.json")
    kits = os.pathsep.join(stack.kit_dir(k) for k in KIT_DIRS)
    # Hide stray packages in the user's site-packages, unless RFdiffusion or this kit is installed there.
    hide = [] if glob.glob("rfdiffusion*", root_dir=sysconfig.get_path("purelib", "posix_user")) else ["-s"]
    return [
        python or sys.executable, *hide, "-m", "rfdiffusion1_opt.stock_cli", "--proof-json", proof,
        "--env-absent", ",".join(se["must_be_absent_prefixes"]),
        "--allowed", ",".join(se.get("allowed_exceptions", [])), "--kit-dirs", kits, "--rfd-root", rfd, "--",
    ] + stock_overrides(case, out_dir, weights, res, det_flag)


# Final counter checks per optimization, as (timings file key, counter, predicate, error message).
COUNTER_RULES = {
    "W1": (("fullgraph_final", "eager_fallback_calls", lambda v: v == 0, "the model ran without CUDA graphs after a failed capture"),
           ("fullgraph_final", "capture_errors", lambda v: not v, "a CUDA graph could not be captured"),
           ("fullgraph_final", "n_capture", lambda v: v >= 1, "no CUDA graph was captured")),
    "K2": (("triton_ln_final", "n_triton", lambda v: v > 0, "the Triton LayerNorm was never used"),
           ("triton_ln_final", "reason", lambda v: not v, "the Triton LayerNorm reported a problem")),
}


def numerics_defects(num: Optional[dict]) -> List[str]:
    """Return messages if the recorded TF32 settings are missing or differ from the mode's."""
    if num is None:
        return ["could not check the precision, because the run did not record it"]
    if num.get("source") != "torch":
        return []
    return [
        f"could not check the precision, because the run did not record {k}" for k in (num.get("missing") or [])
    ] + [
        f"the precision setting {k} was {num.get(k)!r}, but should be {NUMERICS_DECL(num, k)!r}"
        for k in (num.get("mismatch") or [])
    ]


def NUMERICS_DECL(num: dict, key: str):
    from .modes import NUMERICS

    pol = num.get("policy")
    for m, d in NUMERICS.items():
        if d.get("policy") == pol:
            return d.get(key) if key != "dtype" else "torch.float32"
    return None


def designs_computed(timings_path: str) -> Optional[Tuple[int, int]]:
    """Return (computed, skipped) design counts from the timings file, or None."""
    try:
        with open(timings_path, encoding="utf-8") as fh:
            r = json.load(fh)
    except (OSError, ValueError):
        return None
    cases = [c for c in (r.get("cases") or []) if isinstance(c, dict)]
    return (sum(len(c.get("designs") or []) for c in cases), sum(len(c.get("skipped_existing") or []) for c in cases))


def all_skipped(timings_path: str) -> bool:
    """Return True if every requested design already existed, so none ran."""
    n = designs_computed(timings_path)
    return n is not None and n[0] == 0 and n[1] > 0


K2_MIN_LENGTH = 46  # Shorter designs have no LayerNorm large enough for the Triton kernel.


def counter_defects(timings_path: str, levers: List[str]) -> List[str]:
    """Return a message for each counter that is missing or fails its rule."""
    gated = [l for l in levers if l in COUNTER_RULES]
    if not gated:
        return []
    try:
        r = json.load(open(timings_path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{l}: could not read {timings_path} ({e!r})" for l in gated]
    if (
        "K2" in gated
        and 0
        < max((d.get("L", 0) for c in r.get("cases", []) for d in c.get("designs", [])), default=0)
        < K2_MIN_LENGTH
    ):
        gated.remove("K2")
    out = []
    for l in gated:
        for key, counter, ok, words in COUNTER_RULES[l]:
            block = r.get(key)
            if not isinstance(block, dict) or counter not in block:
                out.append(f"{l}: the run did not record {key}.{counter}")
                continue
            v = block[counter]
            try:
                good = bool(ok(v))
            except (TypeError, ValueError):
                good = False
            if not good:
                out.append(f"{l}: {words} ({key}.{counter}={v!r})")
    return out


IO_FINAL = "PDBIO_FINAL"


def io_counters(log_path: str) -> Optional[dict]:
    """Return the PDB writer's counters from the last PDBIO_FINAL log line, or None."""
    try:
        text = open(log_path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    found = None
    for line in text.splitlines():
        k = line.find(IO_FINAL + " {")
        if k >= 0:
            try:
                found = json.loads(line[k + len(IO_FINAL) + 1 :])
            except ValueError:
                found = None
    return found if isinstance(found, dict) else None


def io_defects(counters: Optional[dict], levers: List[str]) -> List[str]:
    """Return a message for each failed check of the PDB writer's counters."""
    if "IO1" not in levers:
        return []
    if counters is None:
        return ["IO1: the run ended before the PDB writer reported its checks"]
    out = []
    if counters.get("n_mismatch"):
        out.append(
            f"IO1: the faster PDB writer differed from the original {counters.get('n_mismatch')!r} time(s): "
            f"{counters.get('mismatches')}"
        )
    if not counters.get("n_verified"):
        out.append("IO1: the faster PDB writer was never compared with the original")
    return out


_COMMANDS = set()  # Commands this process logged.


def since_last_call(lines: List[str]) -> List[str]:
    """Return log lines since this process's last logged command.

    Earlier lines come from earlier runs.
    """
    return lines[max((i for i, ln in enumerate(lines) if ln.strip() in _COMMANDS), default=0) :]


def show_error(log_path: str) -> None:
    with contextlib.suppress(OSError), open(log_path, encoding="utf-8", errors="replace") as log:
        lines = [
            ln for ln in log.read().split("\n$ ")[-1].splitlines() if ln.strip() and not ln.startswith(_report.PREFIX)
        ]
        first = max((i for i, ln in enumerate(lines) if ln.startswith('  File "')), default=-6)
        first = next((max(i - 2, 1) for i, ln in enumerate(lines) if ln.startswith("Fatal Python error")), first)
        _report.emit("\n    ".join([f"{_report.PREFIX} FAILED. From {log_path}:", *lines[first:][:6]]))


def show_warnings(*log_paths: str) -> None:
    lines = []
    for path in filter(os.path.isfile, log_paths):
        with open(path, encoding="utf-8", errors="replace") as log:
            lines += since_last_call(log.read().splitlines())
    for line in dict.fromkeys(ln for ln in lines if ln.startswith(f"{_report.PREFIX} WARNING: ")):
        _report.emit(line)


def problems(ev: dict) -> str:
    """Describe what went wrong with a run's optimizations."""
    missing = [f"the log does not show {', '.join(ev['missing'])}"] if ev["missing"] else []
    return "; ".join(missing + ev["forbidden"][:3])


# Problems that only cost speed.
ONLY_SLOWER = re.compile(r"W1: [^(]*CUDA graph|K2: .*(was never used|fast launch unavailable)")


def only_slower(passes: List[dict]) -> bool:
    """Return True if all optimizations applied and every reported problem only costs speed."""
    return all(not p["evidence"]["missing"] and all(map(ONLY_SLOWER.match, p["evidence"]["forbidden"])) for p in passes)


def refusal_of(ev: dict) -> Optional[str]:
    return next(
        (ln.partition("REFUSED: ")[2] for ln in ev["forbidden"] if "REFUSED: this mode does not support" in ln), None
    )


def read_evidence(log_path: str, levers: List[str]) -> dict:
    """Find which optimizations logged that they were applied, and any forbidden or OOM lines."""
    log_error = None
    try:
        text = open(log_path, encoding="utf-8", errors="replace").read()
    except OSError as e:
        text, log_error = "", repr(e)
    lines = text.splitlines()
    applied, missing = [], []
    for lid in levers:
        lv = LEVERS[lid]
        if not lv.evidence:
            continue
        rx = re.compile(lv.evidence)
        (applied if any(rx.search(ln) for ln in lines) else missing).append(lid)
    forbidden = [
        ln
        for ln in since_last_call(lines)
        if any(re.search(f, ln) for f in FORBIDDEN_LINES) or is_oom(RuntimeError(ln))
    ]
    return {
        "applied": applied,
        "missing": missing,
        "forbidden": forbidden[:20],
        "n_lines": len(lines),
        "log_error": log_error,
    }


def _run(
    cmd: List[str], env: Dict[str, str], cwd: str, log_path: str, timeout: Optional[float], preexec_fn=None
) -> Tuple[int, float, float]:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    t0 = time.time()
    env = dict(env, KIT_CALLER_PID=str(os.getpid()))  # Driver stops between designs if this process exits.
    with open(log_path, "ab") as log:
        _COMMANDS.add(("$ " + " ".join(cmd)).splitlines()[0].strip())
        log.write(("$ " + " ".join(cmd) + "\n").encode())
        log.flush()
        try:
            p = subprocess.run(
                cmd, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, preexec_fn=preexec_fn
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            log.write(f"\n{_report.PREFIX} TIMEOUT after {timeout}s\n".encode())
            rc = 124
    return rc, time.time() - t0, t0


def prepare(overrides) -> Tuple[List[dict], str]:
    case = case_from_overrides(overrides)
    return [case], os.path.dirname(case["prefix"])


def with_exit_stack(run):
    @functools.wraps(run)
    def call(*args, **kwargs):
        with contextlib.ExitStack() as at_end:
            return run(*args, at_end=at_end, **kwargs)

    return call


# Touch the lock files until the parent process ends or is killed, and then remove them.
HOLD_LOCK = """
import os, select, signal, sys
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGHUP, signal.SIGINT, signal.SIGTERM])
try:
    while os.utime(sys.argv[1]) or not select.select([0], [], [], 10)[0]:
        pass
except OSError:
    os.read(0, 1)
for path in dict.fromkeys(reversed(sys.argv[1:])):
    os.remove(path)
"""


def log_dir(out_dir: str, at_end: contextlib.ExitStack) -> str:
    os.makedirs(out_dir, exist_ok=True)
    try:
        for log in filter(
            os.path.exists, (os.path.join(out_dir, name) for name in ("run.log", "stock.log", "mps_workers.log"))
        ):
            # Check that existing logs can be appended to, since some mounted filesystems can't append.
            open(log, "ab").close()
        mark = claim = os.path.join(out_dir, ".kit_running")
        # A running job keeps touching this file. If it has stopped, let exactly one new job take its place.
        with contextlib.suppress(FileNotFoundError):
            if time.time() - (touched := os.path.getmtime(mark)) > 120:
                claim = f"{mark}.{touched:.0f}"
        open(claim, "x").close()
    except OSError as error:
        os.makedirs(own := os.path.join(out_dir, "kit_logs", time.strftime("%Y%m%d-%H%M%S-") + os.urandom(4).hex()))
        why = (
            f"another run is using this output folder (if not, delete {mark})"
            if isinstance(error, FileExistsError)
            else f"{error.filename} can't be written"
        )
        _report.emit(_report.note_line(f"{why}, so this run's log and summary files will be saved in {own}"))
        return own
    remover = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", HOLD_LOCK, mark, claim],
        stdin=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # Keep running if the job is paused or killed.
    )
    at_end.callback(remover.communicate, b"\n")
    return out_dir


@with_exit_stack
def run(
    mode: Optional[str],
    overrides=None,
    *,
    at_end: contextlib.ExitStack,
    cases: Optional[List[dict]] = None,
    out_dir: Optional[str] = None,
    tag: str = "run",
    timeout: Optional[float] = None,
    python: Optional[str] = None,
    dry_run: bool = False,
    det_flag: bool = False,
    apart: bool = False,
    on_failure=None,
) -> Tuple[int, dict]:
    """Run one design pass and return (exit code, manifest)."""
    try:
        if cases is None:
            overrides = configured.spelled_out(mode, overrides, python)
            cases, out_dir = prepare(overrides)
        else:
            out_dir = os.path.abspath(out_dir)
    except UsageError as e:
        sys.stderr.write(f"rfdiffusion1-opt design: {e}\n")
        return EXIT_USAGE, {"status": "usage", "reason": str(e)}
    except DesignError as e:
        _report.emit(_report.not_active_line(str(e)))
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(e)}
    m, refused, overrides = request(mode, overrides)
    if refused:
        return refused
    typed_det = upstream_args.parse(overrides or []).value(det.SEED_KEY)
    if det_flag and typed_det is not None and not upstream_args.as_bool(typed_det, True):
        _report.emit(
            _report.note_line(f"the designs are not seeded, because {det.SEED_KEY}={typed_det} overrides --det 1.")
        )
    rep = stack.activate(mode, overrides, dry_run=dry_run, det=det_flag)
    if rep.get("reason") or rep.get("would_refuse") or not (rep.get("active") or dry_run):
        return EXIT_NOT_ACTIVE, {
            "status": "refused",
            "reason": rep.get("reason") or "; ".join(rep.get("would_refuse") or []),
            "activation": rep,
        }
    res = resolve(rep["mode"], overrides if overrides is not None else stack.ENABLED_SETTINGS, det=det_flag)
    rfd, weights = rep.get("rfd_root"), rep.get("weights")
    n_designs = sum(c["num_designs"] for c in cases)
    man = _manifest.start(rep, res, cases, out_dir, tag, det=det_flag)
    man["det_effective"] = (
        int(upstream_args.as_bool(typed_det, bool(det_flag))) if typed_det is not None else int(bool(det_flag))
    )
    work = scratch_dir(tag)
    cases_file = os.path.join(work, "cases.json")
    if dry_run:
        man["status"] = "dry-run"
        if res.attach == "driver":
            man["driver_cmd"] = stack.driver_command(res, cases_file, out_dir, tag, rfd, weights, python)
        else:
            man["stock_cmds"] = [stock_command(c, out_dir, rfd, weights, res, python, det_flag) for c in cases]
        return EXIT_OK, man
    logs = man["log_dir"] = log_dir(out_dir, at_end)
    _report.register_exit_tally()
    _report.emit(
        _report.run_line(
            res.mode, len(cases), n_designs, out_dir, "per-case" if res.attach == "stock-cli" else "resident"
        )
    )
    failed = not_active = None
    partial, partial_reasons = [], []
    stock_rc = None
    if res.attach == "stock-cli":
        env, stripped, absent = stock_environment()
        man["stock"] = {"env_stripped": stripped, "must_be_absent": absent, "det": bool(det_flag), "passes": []}
        for c in cases:
            case_dir = kit_dir_of(c, logs)
            os.makedirs(case_dir, exist_ok=True)
            cmd = stock_command(c, logs, rfd, weights, res, python, det_flag)
            rc, wall, t0 = _run(
                cmd,
                env,
                os.getcwd() if c.get("prefix") else case_dir,
                os.path.join(case_dir, "stock.log"),
                timeout,
                sigterm_on_parent_exit(),
            )
            if {"--cfg", "-c", "--info", "-i", "--hydra-help"} & {word.partition("=")[0] for word in overrides or ()}:
                with open(os.path.join(case_dir, "stock.log"), encoding="utf-8", errors="replace") as log:
                    _report.emit("\n".join(since_last_call(log.read().splitlines())[1:]))
            proof_p = os.path.join(case_dir, "stock_env_proof.json")
            proof = (
                json.load(open(proof_p))
                if os.path.isfile(proof_p)
                else {"ok": False, "error": "the environment check wrote no result"}
            )
            man["stock"]["passes"].append(
                {"case": c["name"], "rc": rc, "cmd": cmd, "proof": proof, "log": os.path.join(case_dir, "stock.log")}
            )
            if proof.get("ok"):
                stack.confirm_active(f"{c['name']}: the environment check passed")
            if not proof.get("ok"):
                not_active = (
                    "could not confirm that the original RFdiffusion would run unmodified "
                    f"({proof.get('error') or proof.get('findings') or proof})"
                )
                _report.emit(_report.not_active_line(not_active))
                break
            if rc != 0:
                show_error(os.path.join(case_dir, "stock.log"))
                failed = f"RFdiffusion exited with code {rc}"
                stock_rc = rc
                break
    else:
        env, dropped = stack.driver_environment(res, rep["gpu"])
        man["env_dropped"] = dropped
        man["driver_passes"] = []
        cwd = os.getcwd()  # Run where upstream would, so relative paths resolve the same.
        for tag, group in (process_groups(res, cases, tag) if apart else {tag: cases}).items():
            write_cases(with_overrides(group, out_dir, weights, res, det_flag), work, out_dir)
            cmd = stack.driver_command(res, cases_file, logs, tag, rfd, weights, python)
            log_path = os.path.join(logs, f"{tag}.log")
            rc, wall, t0 = _run(cmd, env, cwd, log_path, timeout)
            if rc in (EXIT_FAIL, EXIT_NOT_ACTIVE, -signal.SIGABRT, -signal.SIGSEGV) and on_failure:
                on_failure([*(p["log"] for p in man["driver_passes"]), log_path], overrides, cases)
            timings = os.path.join(logs, f"{tag}_timings.json")
            ev = read_evidence(log_path, list(res.levers))
            io = io_counters(log_path)
            n_run = designs_computed(timings)
            # Skip the counter checks if every requested design already existed and none ran.
            if any(c["num_designs"] for c in group) and not all_skipped(timings):
                ev["forbidden"] += io_defects(io, [l for l in res.levers if l in ev["applied"]])
                ev["forbidden"] += counter_defects(timings, [l for l in res.levers if l in ev["applied"]])
            observed = _report.numerics_from_timings(timings)
            num = numerics(res.mode, observed, levers=res.levers) if "error" not in observed else None
            if rc == 0 or os.path.isfile(timings):
                ev["forbidden"] += numerics_defects(num)
            _report.detail(_report.evidence_line(ev["applied"], ev["missing"], ev["forbidden"], ev.get("log_error")))
            stack.record_pass(ev)
            _report.add_tally_source(tag, timings, log_path)
            _report.detail(_report.numerics_line(tag, observed, num))
            if "IO1" in res.levers:
                _report.detail(_report.io_line(tag, io))
            man["driver_passes"].append(
                {
                    "designs_computed": (
                        {"computed": n_run[0], "skipped_existing": n_run[1]} if n_run is not None else None
                    ),
                    "tag": tag,
                    "cases": [c["name"] for c in group],
                    "rc": rc,
                    "cmd": cmd,
                    "log": log_path,
                    "timings_json": timings if os.path.isfile(timings) else None,
                    "evidence": ev,
                    "io": io,
                    "numerics": num if num is not None else {"source": "unreadable", "error": observed.get("error")},
                }
            )
            show_warnings(log_path)
            not_active = refusal_of(ev)
            if ev["applied"] and not not_active:
                stack.confirm_active(f"the log shows {','.join(ev['applied'])}")
            if rc != 0 and not not_active:
                show_error(log_path)
            if not_active:
                _report.emit(_report.not_active_line(not_active))
            elif rc != 0 and not ev["applied"]:  # Report NOT ACTIVE if it fails before any optimization applies.
                not_active = f"the run exited with code {rc} before any optimization was applied. See {log_path}."
                _report.emit(_report.not_active_line(not_active))
            elif rc != 0:
                failed = f"the run exited with code {rc}"
            elif ev["missing"] or ev["forbidden"]:
                partial += [l for l in ev["missing"] if l not in partial]
                partial_reasons.append(problems(ev))
            if failed or not_active:
                break
    man["outputs"] = _outputs.list_outputs(cases, out_dir)
    v = _report.verdict(
        failed=failed,
        not_active=not_active,
        only_slower=only_slower(man.get("driver_passes", [])),
        partial=partial,
        partial_reason="; ".join(partial_reasons) or None,
        n_pdb=man["outputs"]["n_pdb"],
        expected=n_designs if res.attach == "driver" else None,
    )
    if stock_rc is not None:
        v["exit_code"] = stock_rc  # Pass through upstream's own exit code.
    man.update(
        status=v["status"],
        partial=v["partial"],
        partial_reason=v["partial_reason"],
        incomplete=v["incomplete"],
        exit_code=v["exit_code"],
    )
    if v["reason"]:
        man["reason"] = v["reason"]
    if v["incomplete"]:
        man["outputs_note"] = f"expected {n_designs} designs, found {man['outputs']['n_pdb']}"
    _report.emit_verdict(v)
    _manifest.finish(man, logs)
    return v["exit_code"], man
