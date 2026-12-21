"""Format genie3_opt's stderr status lines, including a timing summary at exit."""

from __future__ import annotations

import atexit
import json
import os
import sys
from typing import Dict, List, Optional

from .codes import TAG

PREFIX = f"[{TAG}]"
STATUS_LINES = tuple(
    f"{PREFIX} {word} "
    for word in ("RUN", "STOCK proof=ok", "EVIDENCE", "KERNELS", "LEVER lever=L7", "LEVER lever=L16", "EXIT")
)
TALLY_KEYS = (
    "n_designs", "model_setup_s", "featurize_s", "sampling_loop_s", "s_per_design_sampling", "total_s",
    "global_state_checks_passed", "shard", "matmul_precision", "seed",
)

_TALLY: Dict[str, object] = {"sources": [], "registered": False, "printed": False}


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def emit(line: str) -> None:
    if line.startswith(STATUS_LINES) and not verbose():
        return
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


NOTE_HEAD = f"{PREFIX} NOTE "


def note_line(text: str) -> str:
    return NOTE_HEAD + str(text)


def levers_lost_line(mode: str, levers: str, cause: Optional[str] = None) -> str:
    why = f" Cause: {cause}." if cause else ""
    return f"{PREFIX} WARNING: {mode} mode ran more slowly, without some optimizations ({levers}).{why} See design.log."


def broken_line(levers: str) -> str:
    return (
        f"{PREFIX} FAILED: Some optimizations failed their self-check ({levers}), so the designs may be "
        "wrong. Rerun with --mode off."
    )


def forbidden_line(n: int) -> str:
    return f"{PREFIX} FAILED: The run logged {n} error line(s), so the designs may be wrong. See design.log."


def _join(items) -> str:
    return ",".join(str(x) for x in items) if items else "none"


def gpu_label(gpu) -> str:
    if not isinstance(gpu, dict) or not gpu.get("name"):
        return "none"
    bits = [b for b in (gpu.get("sm"), gpu.get("key")) if b]
    return f"{gpu['name']}({','.join(bits)})" if bits else str(gpu["name"])


def _stack(rep: dict) -> str:
    st = rep.get("stack") or {}
    return (
        f"torch={st.get('torch')} lightning={st.get('lightning')} triton={st.get('triton')} pinned={st.get('pinned')}"
    )


def activation_line(rep: Optional[dict]) -> str:
    rep = rep or {}
    head = f"mode={rep.get('mode')}"
    if rep.get("active") or (rep.get("dry_run") and not rep.get("reason")):
        body = (
            f"{head} attach={rep.get('attach')} tier={rep.get('tier')} "
            f"genie3={rep.get('genie3_version')} {_stack(rep)} gpu={gpu_label(rep.get('gpu'))} "
            f"levers={_join(rep.get('levers_planned'))} line={rep.get('line')}"
        )
        if not (rep.get("dry_run") or verbose()):
            body = f"{head} gpu={(rep.get('gpu') or {}).get('name') or 'none'}"
        if rep.get("target_gpu_mismatch"):
            body += f" note={rep['target_gpu_mismatch']}"
        return f"{PREFIX} {'DRY-RUN' if rep.get('dry_run') else 'ACTIVE'} {body}"
    return f"{PREFIX} NOT ACTIVE: {rep.get('reason')} ({head})"


def run_line(
    mode: str,
    n_problems: int,
    n_designs,
    seed,
    out_dir: str,
    batch="request",
    precision: str = "fp32",
    shard: Optional[str] = None,
) -> str:
    return (
        f"{PREFIX} RUN mode={mode} problems={n_problems} designs={n_designs} seed={seed} batch={batch} "
        f"precision={precision} out={out_dir}" + (f" shard={shard}" if shard else "")
    )


def numerics_line(mode: str, word: str, live: Optional[dict], why: Optional[str], batch=None, planned=None) -> str:
    """Format the driver's matmul precision settings and whether they match the mode."""
    live = live or {}
    return (
        f"{PREFIX} NUMERICS mode={mode} line={word} matmul_tf32={live.get('matmul_tf32')} matmul={live.get('matmul')} "
        f"cudnn_tf32={live.get('cudnn_tf32')} batch={batch}/{planned} "
        f"verdict={'ok' if why is None else 'FAIL: ' + str(why)}"
    )


def evidence_line(applied: List[str], missing: List[str], forbidden: List[str]) -> str:
    return f"{PREFIX} EVIDENCE levers={_join(applied)} missing={_join(missing)} forbidden={len(forbidden)}"


def lever_skipped_line(mode: str, lever: str, reason: str) -> str:
    return f"{PREFIX} LEVER lever={lever} state=skipped reason={reason} mode={mode} served_by=module_forward"


def ready_line(mode: str, t_first_s: float, pass_tag: str, first: str) -> str:
    """Format the seconds from subprocess launch to the first written PDB."""
    return f"{PREFIX} ready mode={mode} t={float(t_first_s):.2f} pass={pass_tag} first={first}"


def kernels_line(census: dict) -> str:
    """Format the matmul settings of the `off` run."""
    ov = census.get("overrides") or {}
    return (
        f"{PREFIX} KERNELS route=stock tf32_matmul={census.get('tf32_matmul')} cudnn_tf32={census.get('cudnn_tf32')} "
        f"float32_matmul_precision={census.get('float32_matmul_precision')} torch={census.get('torch')} "
        f"overrides={','.join(sorted(ov)) if ov else 'none'} source={census.get('source')}"
    )


def stock_line(proof: dict) -> str:
    """Format the environment check read back from the `off` run's stock_env_proof.json."""
    co = ((proof.get("pins_check") or {}).get("detail") or {}).get("checkout") or {}
    line = (
        f"{PREFIX} STOCK proof={'ok' if proof.get('ok') else 'FAIL'} pinned={co.get('pinned')} "
        f"files_checked={co.get('files_checked')} git_head={co.get('git_head')} "
        f"modified={len(co.get('git_modified') or [])} forbidden_env={len(proof.get('forbidden_env_present') or [])} "
        f"kit_modules={len(proof.get('kit_modules_loaded') or [])} "
        f"kit_dirs={len(proof.get('kit_dirs_on_sys_path') or [])} autoload={proof.get('autoload_armed')} "
        f"torch={proof.get('torch_imported')} genie3={proof.get('genie3_imported')}"
    )
    if proof.get("error"):
        line += f" error={proof['error']}"
    return line


def tally_from_timings(path: str) -> dict:
    """Return summary statistics from the driver's timings JSON, or {} if unreadable."""
    try:
        r = json.load(open(path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    out = {k: r[k] for k in TALLY_KEYS if k in r}
    if isinstance(r.get("graph_capture_s"), list):
        out["graph_captures"] = len(r["graph_capture_s"])
    if isinstance(r.get("per_batch"), list) and r["per_batch"]:
        out["batches"] = len(r["per_batch"])
        out["max_batch"] = max(len(b.get("names") or []) for b in r["per_batch"])
    return out


def failed_line(rc: int, log_path: str, lines=()) -> str:
    """Format the error for a child that exited early, with its last non-status output lines."""
    said = [line for line in lines if line and not line.startswith(PREFIX)][-6:]
    return "\n    ".join([f"{PREFIX} FAILED: Generation stopped early with exit code {rc}. See {log_path}", *said])


def add_tally_source(tag: str, timings_json: Optional[str]) -> None:
    _TALLY["sources"].append({"tag": tag, "timings": timings_json})


def exit_tally_line(pid: Optional[int] = None) -> str:
    pid = os.getpid() if pid is None else pid
    parts = []
    for src in _TALLY["sources"]:
        stats = tally_from_timings(src["timings"]) if src.get("timings") and os.path.isfile(src["timings"]) else {}
        if stats:
            parts.append(f"{src['tag']}:" + "{" + ",".join(f"{k}={v}" for k, v in stats.items()) + "}")
        else:
            parts.append(
                f"{src['tag']}: no driver figures (the driver wrote no timings JSON; stock, or the pass did not finish)"
            )
    if not parts:
        return f"{PREFIX} EXIT pid={pid} no driver figures: no driver pass ran in this process"
    return f"{PREFIX} EXIT pid={pid} source=timings-json " + " | ".join(parts)


def _print_exit_tally() -> None:
    if _TALLY["printed"]:
        return
    _TALLY["printed"] = True
    try:
        emit(exit_tally_line())
    except Exception as e:  # noqa: BLE001
        emit(f"{PREFIX} EXIT tally failed: {e!r}")


def register_exit_tally() -> None:
    """Print the timing summary once at interpreter exit, if MODEL_OPT_VERBOSE=1."""
    if _TALLY["registered"]:
        return
    _TALLY["registered"] = True
    atexit.register(_print_exit_tally)


def reset_for_tests() -> None:
    _TALLY["sources"] = []
    _TALLY["printed"] = False
