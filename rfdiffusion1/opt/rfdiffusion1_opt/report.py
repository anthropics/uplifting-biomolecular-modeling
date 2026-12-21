"""Status lines, exit codes and the exit-time counter summary for rfdiffusion1_opt.

All lines go to stderr, prefixed `[rfdiffusion1-opt]`.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

TAG = "rfdiffusion1-opt"
PREFIX = "[" + TAG + "]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3  # Must equal the exit codes in opt_core.report.
NOT_ACTIVE_FMT = "{prefix} NOT ACTIVE: {reason}"
NOT_ACTIVE_PARTIAL_FMT = (
    "some optimizations did not run as expected ({detail}). The designs were kept, but check "
    "opt_manifest.json before using them."
)
NOTE_FMT = "{prefix} NOTE: {text}"
STATUS_WORDS = ("ok", "partial", "failed", "incomplete", "refused", "dry-run")  # Values of the manifest `status` field.
TALLY_MAX_FIELDS = 40
STATS_KEYS = ("fullgraph_final", "prep_final", "einsum_route_final", "triton_ln_final")
_P = re.escape(PREFIX)
NOT_ACTIVE_RE = re.compile(_P + r" NOT ACTIVE: (?P<reason>.*)$", re.M)
NOT_ACTIVE_PARTIAL_RE = re.compile(
    _P + r" NOT ACTIVE: some optimizations did not run as expected \((?P<detail>.*)\)\. The designs were kept"
)

_TALLY: Dict[str, object] = {"sources": [], "registered": False, "printed": False}


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def detail(line: str) -> None:
    """Print a diagnostic line, but only if MODEL_OPT_VERBOSE=1."""
    if verbose():
        emit(line)


def emit(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def not_active_line(reason: str) -> str:
    return NOT_ACTIVE_FMT.format(prefix=PREFIX, reason=reason)


def note_line(text: str) -> str:
    """Return an informational NOTE line."""
    return NOTE_FMT.format(prefix=PREFIX, text=text)


def partial_detail(levers: Sequence[str], reason: Optional[str]) -> str:
    return reason or f"missing optimizations: {', '.join(levers)}"


def not_active_partial_line(levers: Sequence[str], reason: Optional[str]) -> str:
    """Return the NOT ACTIVE line for optimizations that did not run as configured."""
    return not_active_line(NOT_ACTIVE_PARTIAL_FMT.format(detail=partial_detail(levers, reason)))


def verdict(
    *,
    failed: Optional[str] = None,
    not_active: Optional[str] = None,
    partial: Sequence[str] = (),
    partial_reason: Optional[str] = None,
    n_pdb: Optional[int] = None,
    expected: Optional[int] = None,
    only_slower: bool = False,
) -> dict:
    """Return the status, exit code and reason for a finished pass."""
    partial = list(partial)
    incomplete = None if (n_pdb is None or expected is None or n_pdb == expected) else f"{n_pdb}/{expected}"
    if not_active:
        status, code, reason = "failed", EXIT_NOT_ACTIVE, not_active
    elif failed:
        status, code, reason = "failed", EXIT_FAIL, failed
    elif incomplete:
        status, code, reason = "incomplete", EXIT_FAIL, f"only {incomplete} designs were written"
    elif partial or partial_reason:
        status, code, reason = (
            "partial",
            EXIT_OK if only_slower else EXIT_NOT_ACTIVE,
            partial_detail(partial, partial_reason),
        )
    else:
        status, code, reason = "ok", EXIT_OK, None
    return {
        "status": status,
        "exit_code": code,
        "reason": reason,
        "partial": partial,
        "partial_reason": partial_reason,
        "incomplete": incomplete,
    }


def emit_verdict(v: dict) -> None:
    """Print the partial-activation line, if any, for a `verdict()` result."""
    if v["status"] == "partial" and v["exit_code"] == EXIT_OK:
        emit(
            f"{PREFIX} WARNING: all designs were written, but more slowly, because some optimizations could not "
            f"be used ({v['reason']})."
        )
    elif v["status"] == "partial":
        emit(not_active_partial_line(v["partial"], v["partial_reason"]))
    elif v["partial"] or v["partial_reason"]:  # Still report the partial activation when a worse status wins.
        emit(
            f"{PREFIX} PARTIAL: some optimizations did not run as expected "
            f"({partial_detail(v['partial'], v['partial_reason'])}). Run status: {v['status']} ({v['reason']}), "
            f"exit code {v['exit_code']}."
        )


def _join(items) -> str:
    return ",".join(str(x) for x in items) if items else "none"


def gpu_label(gpu) -> str:
    if not isinstance(gpu, dict) or not gpu.get("name"):
        return "none"
    bits = [b for b in (gpu.get("sm"), gpu.get("key")) if b]
    return f"{gpu['name']}({','.join(bits)})" if bits else str(gpu["name"])


def _stack(rep: dict) -> str:
    st = rep.get("stack") or {}
    return f"torch={st.get('torch')} dgl={st.get('dgl')} triton={st.get('triton')} pinned={st.get('pinned')}"


def activation_line(rep: Optional[dict], word: Optional[str] = None) -> str:
    """Format the ACTIVE, PLAN, DRY-RUN or NOT ACTIVE line for an activation report."""
    rep = rep or {}
    head = f"mode={rep.get('mode')}" + (" route=served" if rep.get("served") else "")
    if rep.get("active") or (rep.get("dry_run") and not rep.get("reason")):
        env = _join(f"{k}={v}" for k, v in (rep.get("env") or {}).items())
        body = (
            f"{head} attach={rep.get('attach')} tier={rep.get('tier')} rfdiffusion={rep.get('rfdiffusion_version')} "
            f"{_stack(rep)} gpu={gpu_label(rep.get('gpu'))} levers={_join(rep.get('levers_planned'))}"
            + f" {_kv(numerics_words(rep.get('numerics')))} "
            f"env={env} overrides={','.join(rep.get('overrides') or []) or 'none'}"
            + (f" replaced={_join(rep.get('compose'))}" if rep.get("compose") else "")
            + f" line={rep.get('line')}"
        )
        if not verbose():
            body = f"mode={rep.get('mode')}"
            if (rep.get("stack") or {}).get("pinned") is False:
                body += f" {_stack(rep)}"
            body += f" gpu={(rep.get('gpu') or {}).get('name') or 'none'}"
        if rep.get("target_gpu_mismatch"):
            body += f" note={rep['target_gpu_mismatch']}"
        return f"{PREFIX} {word or ('DRY-RUN' if rep.get('dry_run') else 'ACTIVE')} {body}"
    return not_active_line(f"{rep.get('reason')} ({head})")


def run_line(mode: str, n_cases: int, n_designs: int, out_dir: str, process: str) -> str:
    if not verbose():
        return f"{PREFIX} RUN mode={mode} designs={n_designs} out={out_dir}"
    return f"{PREFIX} RUN mode={mode} cases={n_cases} designs={n_designs} process={process} out={out_dir}"


def evidence_line(applied: List[str], missing: List[str], forbidden: List[str], log_error: Optional[str] = None) -> str:
    return f"{PREFIX} EVIDENCE levers={_join(applied)} missing={_join(missing)} forbidden={len(forbidden)}" + (
        f" log_unreadable={log_error}" if log_error else ""
    )


def _fmt(d: dict, budget: int) -> str:
    items = [(k, v) for k, v in d.items() if not isinstance(v, (dict, list))][:budget]
    return "{" + ",".join(f"{k}={v}" for k, v in items) + "}"


def tally_from_timings(path: str) -> Dict[str, dict]:
    """Read the driver's final counters from its timings JSON."""
    try:
        r = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"error": repr(e)}
    return {k: r[k] for k in STATS_KEYS if isinstance(r.get(k), dict)}


def numerics_from_timings(path: str) -> Dict[str, object]:
    """Return the torch precision settings shared by every case, or an error."""
    try:
        r = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"error": repr(e)}
    precs = [
        c.get("precision")
        for c in (r.get("cases") if isinstance(r, dict) else r) or []
        if isinstance(c, dict) and c.get("precision")
    ]
    if not precs:
        return {"error": "the timings file has no precision settings"}
    if any(p != precs[0] for p in precs):
        return {"error": f"the precision settings differ between targets: {precs}"}
    return dict(precs[0])


def _onoff(v) -> str:
    return "none" if v is None else ("on" if v is True else ("off" if v is False else str(v)))


def _kv(parts: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in parts.items())


def numerics_words(num: Optional[dict]) -> dict:
    """Return the numerics fields for the status lines."""
    if not num:
        return {}
    out = {"numerics": num.get("policy"), "numerics_source": num.get("source", "declared")}
    if num.get("policy") != "untouched":
        out.update(
            matmul=num.get("matmul"),
            matmul_tf32=_onoff(num.get("matmul_tf32")),
            cudnn_tf32=_onoff(num.get("cudnn_tf32")),
            autocast=_onoff(num.get("autocast")),
        )
        if num.get("mismatch"):
            out["numerics_mismatch"] = ",".join(num["mismatch"])
    return out


def numerics_line(pass_tag: str, record: Dict[str, object], num: Optional[dict]) -> str:
    """Format one pass's recorded numerics as a NUMERICS line."""
    if "error" in record:
        return f"{PREFIX} NUMERICS pass={pass_tag} numerics_source=unreadable ({record['error']})"
    return f"{PREFIX} NUMERICS pass={pass_tag} {_kv(numerics_words(num))}"


def io_line(pass_tag: str, counters: Optional[dict]) -> str:
    if not counters:
        return f"{PREFIX} IO pass={pass_tag} io=unreadable"
    return (
        f"{PREFIX} IO pass={pass_tag} io=numpy confirmed={counters.get('n_verified')} "
        f"mismatches={counters.get('n_mismatch')} calls={counters.get('n_calls')} "
        f"seconds={float(counters.get('seconds') or 0.0):.2f}"
    )


def add_tally_source(tag: str, timings_json: Optional[str], log: Optional[str]) -> None:
    _TALLY["sources"].append({"tag": tag, "timings": timings_json, "log": log})


def exit_tally_line(pid: Optional[int] = None) -> str:
    pid = os.getpid() if pid is None else pid
    parts = []
    for src in _TALLY["sources"]:
        stats = {}
        if src.get("timings") and os.path.isfile(src["timings"]):
            stats.update(tally_from_timings(src["timings"]))
        if stats:
            parts.append(
                f"{src['tag']}:"
                + " ".join(f"{k}={_fmt(v, TALLY_MAX_FIELDS // max(1, len(stats)))}" for k, v in stats.items())
            )
        else:
            parts.append(f"{src['tag']}: no counters were recorded")
    if not parts:
        return f"{PREFIX} EXIT pid={pid} no optimized run was started"
    return f"{PREFIX} EXIT pid={pid} source=driver-files " + " | ".join(parts)


def _exit_tally_at_exit() -> str:
    _TALLY["printed"] = True
    return exit_tally_line()


def register_exit_tally() -> None:
    """Print the counter summary once at interpreter exit, if MODEL_OPT_VERBOSE=1."""
    if _TALLY["registered"] or not verbose():
        return
    _TALLY["registered"] = True
    from opt_core.report import register_exit_tally as _register

    _register(TAG, _exit_tally_at_exit)


def reset_for_tests() -> None:
    _TALLY["sources"] = []
    _TALLY["printed"] = False
