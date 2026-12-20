# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run a design job more slowly, with a warning, if it can't run as requested."""

import contextlib
import functools
import itertools
import os
import re
import tempfile
import textwrap

from opt_core.oom import is_oom

from . import design, manifest, outputs, serve, stack, upstream_args
from .modes import default_mode, tf32_forced
from .report import PREFIX, emit

OFF_LACKS = (
    " Like the original, off mode doesn't warn of missing atoms or very large designs, and can leave a partly "
    "written design if interrupted."
)
OFF_TF32 = (
    "NVIDIA_TF32_OVERRIDE or TORCH_ALLOW_TF32_CUBLAS_OVERRIDE is 1, so off mode computes coordinates in lower "
    "precision, which can distort bonds. Unset it for full precision."
)
# Log lines that give a written design's file, and a written or skipped design's index.
WROTE = r"\] Wrote (.*\.pdb) \(\d+ residues, \d+ steps\)"
DONE = r"\] (?:Wrote|\(cautious mode\) Skipping) .*_(-?\d+)\.pdb "
# Traceback frames of optimizations that only fast mode uses, and of those that exact mode uses too.
FAST_CODE = r"/triton/(backends|compiler|runtime)/|/rfd_se3fast/|/rfd_(layernorm|tf32)\.py"
EXACT_CODE = r"/(rfd_(einsum|fastpath|fullgraph)|pdbio)\.py| in preprocess_fast\n"


class Retry(Exception):
    """Request a rerun in another mode, or in the same mode without --pack.

    If some designs are finished, `rest` has the overrides for each range of those that remain.
    """

    def __init__(self, mode, why, rest=None, cases=None, written=()):
        super().__init__(why)
        self.mode, self.rest, self.cases, self.written = mode, rest, cases, written


def check_request(mode, overrides, pack):
    if mode not in ("exact", "fast"):
        return
    if (why := design.refusals(mode, overrides)) and not upstream_args.parse(overrides).stray:
        raise Retry("off", f"{mode} mode does not support {'; '.join(why)}")
    if mode == "fast" and not stack.dist_version("triton"):
        raise Retry("exact", "fast mode needs Triton, which is not installed")
    if pack and not stack.tools().get("mps_control"):
        raise Retry(mode, f"it needs {stack.MPS_CONTROL}, which is not on PATH")


def last_call(log_path):
    with open(log_path, encoding="utf-8", errors="replace") as log:
        return "\n".join(design.since_last_call(log.read().splitlines()))


def last_traceback(log):
    if fatal := re.search(r"^(Fatal Python error: .*)\n(?:.*\n)*?Current thread .*\n((?: .*\n?)+)", log, re.M):
        return fatal[2], fatal[1]
    return (re.findall(r"^Traceback \(most recent call last\):\n((?: .*\n)+)(.*)", log, re.M) or [("", "")])[-1]


def out_of_memory(message):
    return is_oom(RuntimeError(message)) or "CUBLAS_STATUS_ALLOC_FAILED" in message


def diagnose(mode, pack, path, log):
    """Return a mode that may avoid the log's failure and the reason to use it, or None."""
    frames, error = last_traceback(log)
    if refused := re.search(r"REFUSED: this mode (does not support .*)\. Use --mode off", log):
        return "off", f"{mode} mode {refused[1]}"
    if out_of_memory(error):
        return (mode, "a worker ran out of GPU memory") if pack else ("off", f"{mode} mode ran out of GPU memory")
    if advice := re.search(r"(?:REFUSED|RuntimeError): (.*)\. Use --mode (exact|off)\.$", log, re.M):
        if advice[2] != mode:
            return advice[2], textwrap.shorten(advice[1], 300)
    if "/triton/" not in frames and re.search(r"^    (import|from) |importlib\._bootstrap", frames, re.M):
        frames = ""  # Don't blame our code for a library that can't be imported, which would stop any mode.
    if mode == "fast" and re.search(FAST_CODE, frames):
        cause = (re.findall(r"(?:fatal error|/ld): (.*)", log) or [error])[0]  # Prefer the compiler's own message.
        what = "Triton could not start its kernels" if "/triton/" in frames else "fast mode failed"
        return "exact", f"{what} ({textwrap.shorten(cause, 300)})"
    if pack and ("[mps_workers] MPS control daemon failed to start" in log or " MPS " in error):
        return mode, f"CUDA MPS could not be started. See {path}"
    if re.search(EXACT_CODE, frames) and "[Errno " not in error:  # A full disk would stop any mode.
        return "off", f"{mode} mode failed ({textwrap.shorten(error, 300)})"


def can_resume(log):
    """Return whether the finished designs are beyond doubt, and a new process wouldn't repeat them."""
    error = last_traceback(log)[1]
    message = log[log.rindex(error) :]
    gpu_fault = re.search("CUDA|Fatal Python error", message) and not out_of_memory(message)
    repeats = "Scaffold constrained" in log and "The scaffolds are drawn independently" not in log
    return not (gpu_fault or repeats or ": MISMATCH for " in log)


def check_failure(mode, pack, log_paths, overrides, cases):
    logs = {path: last_call(path) for path in log_paths if os.path.isfile(path)}
    slower, why = next(filter(None, (diagnose(mode, pack, *item) for item in logs.items())), (None, None))
    if not slower:
        return
    rest, left = [], 0
    if any(re.search(WROTE, log) for log in logs.values()):
        if len(cases) > 1 or len(logs) < len(log_paths) or not all(map(can_resume, logs.values())):
            return
        for (case,), log in zip(serve.slice_cases(cases, len(logs)), logs.values()):
            # Match the designs by name and index, since another job may share the log.
            done = set(re.findall(re.escape(f"[{case['name']}") + DONE, log))
            if todo := list(itertools.dropwhile(lambda i: str(i) in done, outputs.case_indices(case))):
                part = f"inference.design_startnum={todo[0]}", f"inference.num_designs={len(todo)}"
                rest, left = [*rest, [*(overrides or ()), *part]], left + len(todo)
        if not rest:
            return
        launcher_log = os.path.join(os.path.dirname(log_paths[0]), serve.LAUNCHER_LOG)
        if pack and (serve.launcher_oom(launcher_log) or any(map(out_of_memory, logs.values()))):
            emit(f"{PREFIX} WARNING: {serve.LAUNCHER_RC[6]}")
        why += (
            f" after {cases[0]['num_designs'] - left} of {cases[0]['num_designs']} designs. As after any restart, "
            "later designs can differ from an uninterrupted run's, even with --det 1"
        )
    if slower == "off" or rest:
        design.show_warnings(*logs)
    raise Retry(slower, why, rest, cases, re.findall(WROTE, "\n".join(logs.values())))


def hydra_logs(overrides):
    if os.access(".", os.W_OK) or any(re.search(r"^[+~]*hydra\b|\$\{hydra:", o) for o in overrides):
        return []
    folder = tempfile.mkdtemp(prefix="rfdiffusion1_hydra_", dir=stack.unless_shared(tempfile.gettempdir()))
    return [f"hydra.run.dir={folder!r}", f"hydra.sweep.dir={folder!r}", "hydra.job.chdir=False"]


def run(mode, overrides, pack=None, **options):
    """Run the job, retrying more slowly if needed, and return (exit code, manifest)."""
    asked, typed = stack._mode_from_env(mode) or default_mode(), [str(o) for o in overrides or ()]
    on_failure = functools.partial(check_failure, asked, pack)
    try:
        check_request(asked, typed, pack)
        return (serve if pack else design).run(mode, overrides, on_failure=on_failure, **(pack or {}), **options)
    except Retry as error:
        retry = error
    more = []
    if retry.mode == "off":
        emit(
            f"{PREFIX} WARNING: using --mode off{' without --pack' if pack else ''}, which is slower, "
            f"because {retry}.{OFF_LACKS}"
        )
        if tf32_forced():
            emit(f"{PREFIX} WARNING: {OFF_TF32}")
        more, pack = hydra_logs(typed), None
    elif retry.mode == asked:
        emit(f"{PREFIX} WARNING: ignoring --pack because {retry}.")
        pack = None
    else:
        unpacked = " without --pack" if pack and retry.rest else ""
        emit(f"{PREFIX} WARNING: using --mode {retry.mode}{unpacked}, which is slower, because {retry}.")
    with stack.mode_set_aside():
        for part in retry.rest or [typed]:
            rc, man = run(retry.mode, part + more, None if retry.rest else pack, **options)
            if rc:
                break
    if "outputs" in man:  # Make the manifest describe the whole job.
        step = {"mode": asked, "reason": str(retry), "designs": list(retry.written)}
        man["fallbacks"] = [step, *man.get("fallbacks", ())]
        if retry.rest:
            man.update(cases=retry.cases, outputs=outputs.list_outputs(retry.cases, man["out_dir"]))
        with contextlib.suppress(OSError):  # Some mounts can't overwrite files.
            manifest.write(man, man["log_dir"])
    return rc, man
