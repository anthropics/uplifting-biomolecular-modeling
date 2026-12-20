# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Decide whether a run only lost optimizations or may have wrong results."""

import re
from pathlib import Path

# Optimizations that fall back to slower code without changing the call's inputs, with their names in problem messages.
HAND_BACK = {
    "trimul": "fused TriMul",
    "transition": "fused transition",
    "pairblock": "fused triangle-attention block",
    "triattn_exact": "exact triangle-attention binding",
    "templskip": "dummy-template elision",
    "msa": "fused MSA-module kernel",
    "exactln": "ATen layer_norm replica",
    "pairfuse": "PAIRFUSE",
    "ditexact": "DITEXACT",
    "prefetch": "persistent featurizer",
    "writer": "writer_overlap",
}
# Errors that may mean wrong results or an interrupt, not only a lost optimization.
GRAVE = (
    r"(?i)(?<!pin_)mismatch|non-finite|sha256|digest|checksum|outside the kit package|was imported from"
    r"|illegal|misaligned|launch[ _]failure|device-side|ECC[ _]error|no_cuda\b"
    r"|ERROR_(LAUNCH_(FAILED|TIMEOUT)|ASSERT|INVALID_PC|UNKNOWN)|STATUS_(EXECUTION_FAILED|INTERNAL_ERROR)|uncorrectable"
    r"|launch timed out|unknown error|hardware.(stack|error)|program counter|address.space|DataLoader worker"
    r"|cusolverDnSgesvd (failed|status)|KeyboardInterrupt"
)
# Errors that also stop Boltz's own kernels from running.
NO_KERNELS = (
    r"Ampere or later|C compiler|CalledProcessError(?!.*ptxas)|KERNELS-REFUSED|No module named '(triton|cuequivariance)"
)
# Worker log lines showing that an optimization or kernel could not start.
CANNOT_START = (
    r"\[boltz2-opt attach\] REFUSED (?!(?:templ|kernels|writer|prefetch|tp):).*",
    r"RuntimeError: .* Cannot fall back to the original code partway through a layer.*",
    r"\[boltz2-opt [^\]]*\] KERNELS-REFUSED route=.*",
    r"triton\.[\w.]*(?:CompilationError|PTXASError|OutOfResources): .*",
    r"subprocess\.CalledProcessError: .*triton.*",
    r"[\w.]*Error: .*(?:C compiler|(?i:nvrtc)|cannot open shared object|No module named '(?:triton|cuequivariance)).*",
)


def _handed_back(name: str, report: dict) -> str:
    """Return why `name` fell back to slower code, or an empty string."""
    gate = report.get("gate") or {}
    reason = "" if gate.get("ok") else gate.get("reason") or ""
    if name == "prefetch":
        harmless = {"fallbacks", "unserved_iterators", *(() if report.get("served") else ["bit_compare_not_run"])}
        return (
            ", ".join(report.get("fallback_by") or ()) if gate.get("why") and harmless.issuperset(gate["why"]) else ""
        )
    if name == "writer":
        harmless = {"fallbacks", "dead", "failed_writes", "unserved"}  # An unwritten prediction fails on its own.
        why = "its helper process died" if "dead" in gate.get("why", ()) else ", ".join(report.get("fallback_by") or ())
        return why if harmless.issuperset(gate.get("why", ())) else ""
    if name == "exactln" and report.get("disabled"):
        return f"it does not support this GPU and PyTorch version ({report['disabled'][name]})"
    own = {"exactln": "errors:|undeclared_fallback:", "pairfuse": "fallback:", "ditexact": "(smx|glue):no_nvrtc$"}
    return reason if re.match(own.get(name, ".*(kernel error|unexpected fallback)|errors="), reason) else ""


def on_ranks(rank_logs: list, worker_logs: dict) -> dict:
    """Return the kernels that each rank of a multi-GPU run lost, with causes."""
    said = r"(?m)^\[opt_core\.rowpair\] triatt core kernel=\S+ is unavailable \((.*?)(?:\), falling back.*)?$"
    lost = {
        f"triangle attention on {Path(log).stem}": why
        for log in rank_logs
        for why in re.findall(said, Path(log).read_text(errors="replace"))
    }
    for rank, log in worker_logs.items():
        schedule = ((log or {}).get("tp_report") or {}).get("schedule") or {}
        if str(schedule.get("dit_rows_core")).startswith("unavailable"):
            lost[f"the sampler's attention on rank{rank}"] = schedule["dit_rows_core"]
        # `only_lost` checks rank 0.
        if rank and (why := _handed_back("exactln", (log or {}).get("exactln_report") or {})):
            lost[f"exactln on rank{rank}"] = why
    return lost


def only_lost(worker_log: dict, text: str, problems: list, large: bool) -> tuple:
    """Return lost optimizations with causes, and the problems they don't explain."""
    # Search the log text, because the reports keep only each error's type.
    errors = re.findall(r"(?im)^\[.*(?:kernel error|templ_skip: failed to) .*", text)
    if re.search(GRAVE, " ".join(errors)):
        return {}, problems
    lost, left = {}, []
    for name in "prefetch", "writer":
        disposition = (worker_log.get(f"{name}_report") or {}).get("disposition") or ""
        if found := re.match("skipped_by_name:(no_zygote|spawn_failed|helper_(?!RowpairRefused).*)", disposition):
            lost[name] = f"its helper process did not start ({found[1]})"
    for why in re.findall(r"kernels\.trimul: (kernel \S+ failed to launch .*?)\. It is disabled", text):
        lost["trimul"] = why
    for name, why in re.findall(r"\[opt_core/(\S+)\] falling back to safe settings \((build_failed:\w+)", text):
        lost[name] = f"it fell back to slower settings ({why})"
    kernel = ((worker_log.get("triattn_exact_report") or {}).get("census") or {}).get("kernel") or {}
    if not kernel.get("served") and (
        why := ", ".join(word for word in kernel.get("refused", ()) if "capture" not in word)
    ):
        lost["triattn_exact"] = f"its kernel declined every call ({why})"
    # GPU fallback code may give wrong results on very large inputs.
    names = ["prefetch", "writer"] if large else HAND_BACK
    causes = {name: why for name in names if (why := _handed_back(name, worker_log.get(f"{name}_report") or {}))}
    # An item without features failed on its own, not because of `prefetch`.
    if any(unit.get("no_features") for unit in worker_log.get("per_item", ())):
        causes.pop("prefetch", None)
    # These kernels decline a call before they run, so upstream's code gets its inputs unchanged.
    declined = r"MSA2 .*?(pin:[\w.]+|fell back for an unexpected reason: .*?[]}]|handled none of \d+ .*? call\(s\))"
    for problem in problems:
        if not large and (found := re.match(declined, problem)):
            lost.setdefault("msa2", f"it declined this setup or input ({found[1]})")
            continue
        name = (
            "pairfuse"
            if "pairfuse gate=False" in problem
            else next((n for n in causes if problem.startswith(HAND_BACK[n])), None)
        )
        explained = re.search(
            " gate refused: | installed but served no |^DITEXACT (smx|glue)|pairfuse gate=False|replica (not "
            "reported applied|variant)|^writer_overlap: ",
            problem,
        )
        if name in causes and explained and not re.search(GRAVE, f"{problem} {causes[name]}"):
            lost[name] = (
                next((line for line in errors if name in line.lower().replace("templ_", "templ")), causes[name])
                .split(". Falling back")[0]
                .split("] ", 1)[-1]
            )
        else:
            left.append(problem)
    return lost, left


def _raised_in_an_optimization(text: str, staged: str) -> list:
    """Return the last traceback's error if it ends in the kit's GPU code.

    Frames in libraries such as PyTorch and Triton are ignored.
    """
    traceback = text.rpartition("Traceback (most recent call last):")[2]
    ours = rf"/opt/forward/|/opt_core/(?:kernels|attn|ops)/|/trimul_fused\.py|^{re.escape(staged)}/(?!bz_worker)"
    others = r"/boltz/(?:model/|data/|main\.py)|cuequivariance|/boltz2_opt/|bz_worker"
    files = [file for file in re.findall(r'(?m)^  File "(.*)", line', traceback) if re.search(f"{ours}|{others}", file)]
    return re.findall(r"(?m)^\S.*", traceback)[:1] if files and re.search(ours, files[-1]) else []


def cannot_start(worker_log: dict, texts: list, staged: str) -> str:
    """Return the line of any GPU's log that shows an optimization could not start."""
    lines = re.findall("(?m)^(?:" + "|".join(CANNOT_START) + ")$", "\n".join(texts))
    errors = re.findall(r"(?m)^[\w.]*Error: .*", "\n".join(texts))
    gate = (worker_log.get("pairfuse_report") or {}).get("gate") or {}
    # A pairfuse kernel raised the last error in the log.
    if errors and gate.get("reason") == "errors:" + errors[-1].split(":")[0].split(".")[-1]:
        lines.append(errors[-1])
    lines += (line for text in texts for line in _raised_in_an_optimization(text, staged))
    return lines[0] if lines and not re.search(GRAVE, " ".join(lines + errors)) else ""


def failed_capture(text: str) -> str:
    """Return why a CUDA graph could not be captured, or an empty string.

    After a failed capture, the run's results can't be trusted.
    """
    trunk = re.findall(r"(?m)^\[boltz_graph_trunk\] capture of .*? failed \((.*)\)\. Inputs", text)
    sampler = re.findall(r"(?m)^[\w.]*Error\b.*", text.partition("[bz_sampler] CUDA graph capture failed")[2])
    if not trunk + sampler or re.search(GRAVE, " ".join(trunk + re.findall(r"(?m)^[\w.]*Error: .*", text))):
        return ""
    return f"a CUDA graph could not be captured ({(trunk + sampler)[0]})"


def before_the_failure(worker_log: dict, text: str, problems: list) -> set:
    """Return each (input, seed) that was predicted before an optimization failed, unless another check failed too."""
    left_by_it = (
        r"PAIRFUSE gate refused: errors:|writer_overlap: not_joined "
        r"|persistent featurizer gate refused: unserved_iterators "
        r"|sampler optimizations gate refused: capture_failed|sampling graph: captures="
        r"|trunk CUDA-graph optimization (check failed, gate refused: capture_error|errors:)"
    )
    if "writer] FAILED" in text or not all(re.match(left_by_it, problem) for problem in problems):
        return set()
    sound = re.split(r"\[boltz_graph_trunk\] capture of |\[bz_sampler\] CUDA graph capture failed", text, maxsplit=1)[0]
    units = worker_log.get("per_item", [])[: len(re.findall(r"\[worker .*'predict_s': ", sound))]
    return {(unit["name"], unit["seed"]) for unit in units}
