"""Run `design --pack K`, with K workers sharing one GPU under CUDA MPS.

Workers split each case's designs evenly and write disjoint design indices in upstream's output layout.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import re
import shlex
import shutil
import tempfile
from typing import Dict, List, Optional, Tuple

from . import configured, design, manifest as _manifest, outputs as _outputs, report as _report, stack
from .modes import numerics, resolve
from .registry import LEVERS
from .report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE  # noqa: F401

WORKER_SLOT = "w{W}"  # The launcher (mps_workers.sh) replaces {W} with the worker index.
WORKER_LOG = "mps_worker_{W}.log"
LAUNCHER_LOG = "mps_workers.log"
LAUNCHER_LINE_RE = re.compile(r"^\[mps_workers\] ")
LAUNCHER_RC: Dict[int, str] = {
    4: "--pack needs nvidia-cuda-mps-control, which is not on PATH.",
    5: "CUDA MPS could not be started. Run without --pack.",
    6: "a worker ran out of GPU memory, so the results may be affected. Use a smaller --pack.",
}
LAUNCHER_REFUSALS: Tuple[Tuple[int, str], ...] = (
    (4, "[mps_workers] nvidia-cuda-mps-control not found"),
    (5, "[mps_workers] MPS control daemon failed to start"),
)
LAUNCHER_NOTE_PREFIX = "[mps_workers] NOTE: "
MEMORY_NOTE = "the workers may not fit in this GPU's memory. If one runs out, use a smaller --pack."
LAUNCHER_OOM_LINE = "[mps_workers] WARNING: OOM text found in a worker log"
WORKER_RC_RE = re.compile(r"^\[mps_workers\] worker (?P<w>\d+) rc=(?P<rc>\d+)\s*$")


class ServeError(ValueError):
    """Raised when K < 1 or designs cannot be split evenly across K workers."""


def slice_cases(cases: List[dict], k: int) -> List[List[dict]]:
    """Split each case's designs evenly across K workers."""
    if k < 1:
        raise ServeError(f"--pack must be at least 1, got {k}")
    out: List[List[dict]] = [[] for _ in range(k)]
    for c in cases:
        n, base = int(c["num_designs"]), int(c.get("startnum", 0))
        if n % k:
            raise ServeError(f"with --pack {k}, inference.num_designs must be a multiple of {k}, got {n}")
        per = n // k
        for w in range(k):
            d = dict(c)
            d["num_designs"], d["startnum"] = per, base + w * per
            out[w].append(d)
    return out


def worker_template(
    res, out_dir: str, work_dir: str, rfd: str, weights: str, python: Optional[str] = None
) -> Tuple[str, List[str]]:
    """Return the per-worker shell command template, with `w{W}` placeholders, and its argv."""
    cases = os.path.join(work_dir, WORKER_SLOT, "cases.json")
    argv = stack.driver_command(res, cases, out_dir, WORKER_SLOT, rfd, weights, python)
    # Preserve the user's values of environment variables that the launcher also uses.
    env = stack.driver_environment(res, {})[0]
    yours = [f"{name}={shlex.quote(env[name])}" for name in ("K", "LOG_DIR", "PYTORCH_CUDA_ALLOC_CONF") if name in env]
    return " ".join(["unset K LOG_DIR;", *yours, *map(shlex.quote, argv)]), argv


def launcher_command(k: int, template: str) -> List[str]:
    return ["bash", stack.pack_launcher(), template]


def launcher_environment(base_env: Dict[str, str], k: int, worker_gb: float, out_dir: str) -> Dict[str, str]:
    env = dict(base_env)
    # Use a temporary MPS_DIR_ROOT to keep MPS sockets out of the output directory.
    tmp = stack.private_tmp(longest=34)  # A socket's whole path must fit in 107 bytes.
    env.update(
        {
            "K": str(int(k)),
            "WORKER_GB": f"{float(worker_gb):g}",
            "LOG_DIR": out_dir,
            "MPS_DIR_ROOT": tempfile.mkdtemp(prefix="rfdiffusion1_mps_", dir=tmp),
        }
    )
    if tmp != tempfile.gettempdir():  # Nothing else may clean up there.
        atexit.register(shutil.rmtree, env["MPS_DIR_ROOT"], ignore_errors=True)
    return env


def launcher_lines(log_path: str) -> List[str]:
    try:
        return [
            ln.rstrip("\n") for ln in open(log_path, encoding="utf-8", errors="replace") if LAUNCHER_LINE_RE.match(ln)
        ][:40]
    except OSError as e:
        return [f"<launcher log unreadable: {e!r}>"]


@design.with_exit_stack
def run(
    mode: Optional[str],
    overrides=None,
    *,
    at_end,
    k: int = 1,
    worker_gb: float = 10.0,
    tag: str = "run",
    timeout: Optional[float] = None,
    python: Optional[str] = None,
    dry_run: bool = False,
    det_flag: bool = False,
    on_failure=None,
) -> Tuple[int, dict]:
    """Run the design job on `k` MPS workers and return (exit_code, manifest)."""
    try:
        overrides = configured.spelled_out(mode, overrides, python)
        cases, out_dir = design.prepare(overrides)
        slices = slice_cases(cases, k)
    except design.UsageError as e:
        sys.stderr.write(f"rfdiffusion1-opt design --pack: {e}\n")
        return design.EXIT_USAGE, {"status": "usage", "reason": str(e)}
    except (design.DesignError, ServeError) as e:
        _report.emit(_report.not_active_line(str(e)))
        return EXIT_NOT_ACTIVE, {"status": "refused", "reason": str(e)}
    m, refused, overrides = design.request(mode, overrides)
    if refused:
        return refused
    rep = stack.activate(mode, overrides, dry_run=dry_run, served=True, det=det_flag)
    if rep.get("reason") or rep.get("would_refuse") or not (rep.get("active") or dry_run):
        return EXIT_NOT_ACTIVE, {
            "status": "refused",
            "reason": rep.get("reason") or "; ".join(rep.get("would_refuse") or []),
            "activation": rep,
        }
    res = resolve(rep["mode"], overrides if overrides is not None else rep.get("overrides"), served=True, det=det_flag)
    rfd, weights = rep.get("rfd_root"), rep.get("weights")
    wgb = float(worker_gb)
    work = design.scratch_dir(tag)
    logs = out_dir if dry_run else design.log_dir(out_dir, at_end)
    template, argv = worker_template(res, logs, work, rfd, weights, python)
    n_designs = sum(c["num_designs"] for c in cases)
    man = _manifest.start(rep, res, cases, out_dir, tag, det=det_flag)
    man["log_dir"] = logs
    man["serve"] = {
        "k": int(k),
        "worker_gb": wgb,
        "launcher": stack.pack_launcher(),
        "launcher_cmd": launcher_command(k, template),
        "template": template,
        "template_argv": argv,
        "worker_slot": WORKER_SLOT,
        "worker_log": WORKER_LOG,
        "slices": [
            [{"name": c["name"], "startnum": c["startnum"], "num_designs": c["num_designs"]} for c in s] for s in slices
        ],
        "driver_pythonpath": None,
    }
    if dry_run:
        man["status"] = "dry-run"
        return EXIT_OK, man
    for w, s in enumerate(slices):
        design.write_cases(
            design.with_overrides([dict(c, packed=k > 1) for c in s], out_dir, weights, res, det_flag),
            os.path.join(work, WORKER_SLOT.format(W=w)),
            out_dir,
        )
    env, dropped = stack.driver_environment(res, rep["gpu"])
    man["env_dropped"] = dropped
    man["serve"]["driver_pythonpath"] = env.get("PYTHONPATH")
    lenv = launcher_environment(env, k, wgb, logs)
    man["serve"]["launcher_env"] = {
        n: lenv[n] for n in ("K", "WORKER_GB", "HEADROOM_GB", "LOG_DIR", "MPS_DIR_ROOT") if n in lenv
    }
    _report.register_exit_tally()
    _report.emit(_report.run_line(res.mode, len(cases), n_designs, out_dir, f"served K={k}"))
    log_path = os.path.join(logs, LAUNCHER_LOG)
    # Run in the current directory so relative paths resolve as they do upstream.
    rc, wall, t0 = design._run(launcher_command(k, template), lenv, os.getcwd(), log_path, timeout)
    if rc and on_failure:
        ran = [os.path.join(logs, WORKER_LOG.format(W=w)) for w in range(k) if worker_rc(log_path, w) is not None]
        on_failure(ran if len(ran) == k else [log_path], overrides, cases)  # May raise fallback.Retry.
    man["serve"].update(
        rc=rc, wall_s=round(wall, 2), t0=t0, log=log_path, lines=launcher_lines(log_path), rc_fact=LAUNCHER_RC.get(rc)
    )
    man["serve"]["notes"] = launcher_notes(log_path)
    for ln in man["serve"]["notes"]:
        _report.emit(_report.note_line(f"{MEMORY_NOTE} (launcher: {ln[len(LAUNCHER_NOTE_PREFIX) :].split(' — ')[0]})"))
    man["driver_passes"] = []
    names = [c["name"] for c in cases]
    refusal = launcher_refusal(log_path)
    man["serve"]["refusal_line"] = refusal[1] if refusal else None
    if refusal is not None:
        man["status"], man["reason"] = (
            "refused",
            LAUNCHER_RC[refusal[0]] + (f" (launcher rc={rc})" if rc != refusal[0] else ""),
        )
        man["outputs"] = {"n_pdb": 0, "expected": n_designs, "per_worker": {}}
        _report.emit(_report.not_active_line(man["reason"]))
        _manifest.finish(man, logs)
        return EXIT_NOT_ACTIVE, man
    failed = None
    partial, partial_reasons = [], []
    if launcher_oom(log_path) or rc == 6:
        failed = LAUNCHER_RC[6]
    for w in range(k):
        wtag = WORKER_SLOT.format(W=w)
        wlog = os.path.join(logs, WORKER_LOG.format(W=w))
        timings = os.path.join(logs, f"{wtag}_timings.json")
        ev = design.read_evidence(wlog, list(res.levers))
        io = design.io_counters(wlog)
        n_run = design.designs_computed(timings)
        # Skip the counter checks when every design's output already existed, since no forward calls ran.
        if n_designs and not design.all_skipped(timings):
            ev["forbidden"] += design.io_defects(io, [l for l in res.levers if l in ev["applied"]])
            ev["forbidden"] += design.counter_defects(timings, [l for l in res.levers if l in ev["applied"]])
        observed = _report.numerics_from_timings(timings)
        num = numerics(res.mode, observed, levers=res.levers) if "error" not in observed else None
        if os.path.isfile(timings):
            ev["forbidden"] += design.numerics_defects(num)
        _report.detail(_report.evidence_line(ev["applied"], ev["missing"], ev["forbidden"], ev.get("log_error")))
        _report.detail(_report.numerics_line(wtag, observed, num))
        if "IO1" in res.levers:
            _report.detail(_report.io_line(wtag, io))
        stack.record_pass(ev)
        if ev["applied"]:
            stack.confirm_active(f"{wtag}: applied-lines {','.join(ev['applied'])}")
        _report.add_tally_source(wtag, timings, wlog)
        wrc = worker_rc(log_path, w)
        man["driver_passes"].append(
            {
                "designs_computed": (
                    {"computed": n_run[0], "skipped_existing": n_run[1]} if n_run is not None else None
                ),
                "tag": wtag,
                "io": io,
                "cases": names,
                "rc": wrc,
                "cmd": template.replace("{W}", str(w)),
                "log": wlog,
                "timings_json": timings if os.path.isfile(timings) else None,
                "evidence": ev,
                "numerics": num if num is not None else {"source": "unreadable", "error": observed.get("error")},
                "outputs": _outputs.list_outputs(slices[w], out_dir),
            }
        )
        if wrc != 0 and failed is None:
            design.show_error(wlog)
            failed = (
                f"worker {wtag}: rc={wrc}"
                if wrc is not None
                else f"worker {wtag} did not report its exit code (the launcher exited with code {rc})"
            )
            failed = design.refusal_of(ev) or failed
        if ev["missing"] or ev["forbidden"]:
            partial += [l for l in ev["missing"] if l not in partial]
            partial_reasons.append(f"worker {wtag}: {design.problems(ev)}")
    design.show_warnings(*(p["log"] for p in man["driver_passes"]))
    if rc != 0 and failed is None:
        failed = f"launcher rc={rc}"
    n_pdb = sum((p["outputs"] or {}).get("n_pdb", 0) for p in man["driver_passes"])
    man["outputs"] = {
        "n_pdb": n_pdb,
        "expected": n_designs,
        "per_worker": {p["tag"]: p["outputs"] for p in man["driver_passes"]},
    }
    v = _report.verdict(
        failed=failed,
        only_slower=design.only_slower(man["driver_passes"]),
        partial=partial,
        partial_reason="; ".join(partial_reasons) or None,
        n_pdb=n_pdb,
        expected=n_designs,
    )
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
        man["outputs_note"] = f"expected {n_designs} designs over {k} workers, found {n_pdb}"
    _report.emit_verdict(v)
    _manifest.finish(man, logs)
    return v["exit_code"], man


def launcher_notes(launcher_log: str) -> List[str]:
    """Return the launcher's NOTE lines, such as the memory estimate warning."""
    return [ln for ln in _launcher_lines(launcher_log) if ln.startswith(LAUNCHER_NOTE_PREFIX)]


def launcher_refusal(launcher_log: str) -> Optional[Tuple[int, str]]:
    """Return (code, line) if the launcher failed before any worker started, else None."""
    lines = _launcher_lines(launcher_log)
    if any(WORKER_RC_RE.match(ln) for ln in lines):
        return None
    for code, head in LAUNCHER_REFUSALS:
        for ln in lines:
            if ln.startswith(head):
                return code, ln
    return None


def launcher_oom(launcher_log: str) -> bool:
    """Return True if the launcher found OOM text in a worker log."""
    return any(ln.startswith(LAUNCHER_OOM_LINE) for ln in _launcher_lines(launcher_log))


def _launcher_lines(launcher_log: str) -> List[str]:
    try:
        return design.since_last_call([ln.strip() for ln in open(launcher_log, encoding="utf-8", errors="replace")])
    except OSError:
        return []


def worker_rc(launcher_log: str, w: int) -> Optional[int]:
    """Return worker W's exit code from the launcher log, or None if missing."""
    rx = re.compile(rf"^\[mps_workers\] worker {w} rc=(\d+)\s*$")
    try:
        for ln in _launcher_lines(launcher_log):
            m = rx.match(ln.strip())
            if m:
                return int(m.group(1))
    except Exception:  # noqa: BLE001
        pass
    return None
