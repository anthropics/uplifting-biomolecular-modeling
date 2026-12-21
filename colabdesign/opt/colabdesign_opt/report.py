"""Format and parse the log lines that colabdesign_opt prints to stderr."""

from __future__ import annotations

import os
import re
import sys
from typing import Callable, List, Optional, Sequence

from opt_core import report as _core_report

from .names import PREFIX, DESIGN_PDB

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = (
    _core_report.EXIT_OK,
    _core_report.EXIT_FAIL,
    _core_report.EXIT_USAGE,
    _core_report.EXIT_NOT_ACTIVE,
)


def verbose() -> bool:
    # Show the status line from the COLABDESIGN_OPT_LOWERCACHE check.
    return os.environ.get("MODEL_OPT_VERBOSE") == "1" or "COLABDESIGN_OPT_LOWERCACHE" in os.environ


def status(line: str) -> str:
    if verbose():
        print(line, file=sys.stderr, flush=True)
    return line


FAILED_KERNEL = (
    "NAMED_FALLBACK:.*(_failed|:error:|cannot.load|missing_on_disk|cannot_be_used|digest:|payload:|loadcheck)"
)


def echo(line: str) -> None:
    """Print a line to stderr, hiding some status lines unless verbose."""
    if not verbose() and re.match(FAILED_KERNEL, line):
        log(f"WARNING: a GPU kernel failed, so a slower one was used: {line}")
    elif verbose() or not re.match(
        r"\[colabdesign-opt[ a-z]*\] (LEVER|SETTINGS|ENV-CLEAN ok)\b|\[opt_core\] CELLS |UNCOVERED_CELL:|NAMED_FALLBACK:.* refused=\w+:head_dim_",
        line,
    ):
        print(line, file=sys.stderr, flush=True)


def log(line: str, *, stream=None) -> None:
    (stream or sys.stderr).write(f"{PREFIX} {line}\n")
    (stream or sys.stderr).flush()


def _after_prefix(template: str, detail: str) -> str:
    """Format an opt_core log template without the prefix, which `log` adds."""
    return template.format(prefix=PREFIX, detail=detail)[len(PREFIX) + 1 :]


PARTIAL_HEAD = _after_prefix(_core_report.PARTIAL_REFUSED, "\0").split("\0")[0]
PARTIAL_TAIL = "; exit 3"


def partial_line(detail: str) -> str:
    """Format the error for optimizations whose status is missing or invalid."""
    return f"{PARTIAL_HEAD}{detail}{PARTIAL_TAIL}"


def _join(items) -> str:
    items = [str(x) for x in (items or []) if x is not None and str(x) != ""]
    return ",".join(items) if items else "none"


def gpu_label(gpu: Optional[dict]) -> str:
    """Format a GPU as `<name>(smNN,<MiB>MiB)`, or `none` without one."""
    if not gpu or not gpu.get("name"):
        return "none"
    name = str(gpu["name"]).replace(" ", "-")
    bits = []
    if gpu.get("cc"):
        bits.append(f"sm{str(gpu['cc']).replace('.', '')}")
    if gpu.get("memory_mib"):
        bits.append(f"{int(gpu['memory_mib'])}MiB")
    return f"{name}({','.join(bits)})" if bits else name


def active_line(rep: dict) -> str:
    up = rep.get("upstream") or {}
    cd = up.get("colabdesign") or {}
    cd_s = f"{cd.get('version') or '?'}@{(cd.get('commit') or '?')[:8]}"
    if not rep.get("active"):
        return f"NOT ACTIVE reason={rep.get('reason') or 'unknown'}"
    drift = (
        f" stack_drift={','.join(f'{k}:{v}' for k, v in rep['stack_drift'].items())}" if rep.get("stack_drift") else ""
    )
    if not verbose():
        return (
            f"ACTIVE mode={rep.get('mode')} gpu={gpu_label(rep.get('gpu'))}"
            + (f" skipped={_join(rep['skipped'])}" if rep.get("skipped") else "")
            + drift
        )
    # Ablation fields, present only for `<mode>-no-<optimization>` mode names.
    abl = f" base={rep.get('base')} ablated={_join(rep.get('ablated'))}" if rep.get("ablated") else ""
    abl += f" restored={_join(rep.get('restored'))}" if rep.get("restored") else ""
    return (
        f"ACTIVE mode={rep.get('mode')}{abl} route={rep.get('route')} "
        f"tier={rep.get('tier') if rep.get('tier') is not None else 'none'} "
        f"class={rep.get('numerics_class') if rep.get('numerics_class') is not None else 'stock'} colabdesign={cd_s} "
        f"jax={up.get('jax') or '?'} haiku={up.get('dm-haiku') or '?'} gpu={gpu_label(rep.get('gpu'))} "
        f"levers={_levers(rep.get('levers'))} skipped={_join(rep.get('skipped'))} arm={rep.get('arm') or '?'} "
        f"settings={rep.get('settings') or '?'} line={rep.get('line')}" + drift
    )  # `stack_drift` lists packages whose versions differ from the pinned ones.


def _levers(levers) -> str:
    from opt_core.modes import levers_label

    return levers_label(tuple(levers or ()))


def run_line(case: dict) -> str:
    return (
        f"RUN mode={case.get('mode')} target={case.get('target')} chains={case.get('chains')} "
        f"binder_len={case.get('binder_len')} tokens={case.get('tokens')} hotspot={case.get('hotspot') or 'none'} "
        f"seed={case.get('seed')} steps<={case.get('steps')} greedy_rounds={case.get('greedy_rounds')}"
    )


def _na(v):
    return "n/a" if v is None else v


def _fb(d) -> str:
    """Format fallback counts by reason as `reason:n,...`."""
    if d is None:
        return "n/a"
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"


def _hits_of(ev: dict) -> str:
    r, h = ev.get("compile_requests"), ev.get("compile_hits")
    return "n/a" if r is None else f"{h if h is not None else 0}/{r}"


def evidence_line(ev: dict) -> str:
    from .evidence import CENSUS_LEVERS

    fb = ev.get("pallas_fallback_by") or {}
    abl = f" ablated={_join(ev.get('ablated'))}" if ev.get("ablated") else ""
    abl += f" restored={_join(ev.get('restored'))}" if ev.get("restored") else ""
    return (f"EVIDENCE levers={_join(ev.get('applied'))}{abl} gated={_join(ev.get('gated'))} fallback={_join(ev.get('fallback'))} "
            f"missing={_join(ev.get('missing'))} skipped={_join(ev.get('skipped'))} grad_subbatch={_na(ev.get('grad_subbatch'))} fn_subbatch={_na(ev.get('fn_subbatch'))} compile_cache={_hits_of(ev)} "
            f"compile_threads={_na(ev.get('parcompile_threads'))} prev_on_device={_na(ev.get('prev_device_steps'))} "
            + "".join(f"{l}_served={_na(ev.get(l + '_served'))} {l}_fallback_by={_fb(ev.get(l + '_fallback_by'))} " for l in CENSUS_LEVERS) +
            f"pallas_served={_na(ev.get('pallas_served'))} pallas_fallback={_na(ev.get('pallas_fallback'))} "
            f"pallas_fallback_by={','.join(f'{k}:{v}' for k, v in sorted(fb.items())) or 'none'}")


SETTINGS_HEAD = "SETTINGS "
RUN_HEAD = "[run] "
# Step-count fields of the `[run]` line, in printed order.
N_STEPS_WORDS = ("soft", "temp", "hard", "greedy_rounds", "greedy_forward")
PHASES_TIMED = ("soft", "temp", "hard", "greedy_forward")  # Timed phases of the `[run]` line, in printed order.


def settings_line(S: dict, derived: dict, hotspot: Optional[str]) -> str:
    """Format the SETTINGS line printed just before each design call."""
    return (
        f"{SETTINGS_HEAD}{S['name']} file={S['file']} sha256={S['sha256'][:16]} "
        f"design_models={derived['design_models']} helicity={derived['helicity_value']} hotspot={hotspot or 'none'} "
        f"trajectory={derived['design_name']}"
    )


def _f(x, nd=3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "nan"


def _recycles_int(v):
    """Return num_recycles as an int, accepting NumPy and device scalars."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f == f else None


def work_segments(grads: list) -> tuple:
    """Return timings per (phase, num_recycles) and step ranges of constant num_recycles."""
    cells, order, runs = {}, [], []
    for i, r in enumerate(grads):
        rc = _recycles_int(r.get("recycles"))
        key = (r.get("phase"), rc)
        if key not in cells:
            cells[key] = []
            order.append(key)
        if not r.get("first_call"):
            cells[key].append(float(r["wall_s"]))
        k = r.get("k", i)
        k = int(k) if isinstance(k, (int, float)) else i
        if runs and runs[-1]["recycles"] == rc:
            runs[-1]["k1"] = k
        else:
            runs.append({"recycles": rc, "k0": k, "k1": k})
    counts = {}
    for r in grads:
        rc = _recycles_int(r.get("recycles"))
        counts[(r.get("phase"), rc)] = counts.get((r.get("phase"), rc), 0) + 1
    segs = [
        {"phase": ph, "recycles": rc, "n": counts[(ph, rc)], "steady_s": _median_or_none(cells[(ph, rc)])}
        for ph, rc in order
    ]
    return segs, runs


def _median_or_none(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _rc(v) -> str:
    return "na" if v is None else str(int(v))


def segments_words(t: dict) -> str:
    """Format the `recycles=` and `segments=` fields from a timing dict."""
    rec = t.get("recycles") or []
    seg = t.get("segments") or []
    w1 = ",".join(f"{_rc(x.get('recycles'))}:{x.get('k0')}-{x.get('k1')}" for x in rec) or "none"
    w2 = (
        ",".join(f"{x.get('phase')}/r{_rc(x.get('recycles'))}:{x.get('n')}@{_f(x.get('steady_s'))}" for x in seg)
        or "none"
    )
    return f"recycles={w1} segments={w2}"


def parse_segments_words(recycles: str, segments: str) -> tuple:
    """Parse the output of `segments_words`."""
    rec, seg = [], []
    if recycles and recycles != "none":
        for w in recycles.split(","):
            r_, span = w.split(":", 1)
            k0, k1 = span.split("-", 1)
            rec.append({"recycles": None if r_ == "na" else int(r_), "k0": int(k0), "k1": int(k1)})
    if segments and segments != "none":
        for w in segments.split(","):
            head, val = w.split("@", 1)
            cell, n = head.rsplit(":", 1)
            ph, r_ = cell.rsplit("/r", 1)
            seg.append(
                {"phase": ph, "recycles": None if r_ == "na" else int(r_), "n": int(n), "steady_s": _float_word(val)}
            )
    return rec, seg


def run_summary_line(tag: str, run: dict) -> str:
    t = run.get("timing") or {}
    fc = t.get("first_calls_s") or []
    ph = t.get("phase_steady_s") or {}
    fin = run.get("final") or {}
    ns = run.get("n_steps") or {}
    term = run.get("terminate") or {}
    verdict = term.get("gate") or term.get("verdict") or ""
    return (
        f"{RUN_HEAD}{tag}: tokens {run.get('tokens')} steps {run.get('steps')} "
        f"({' '.join(f'{k} {ns.get(k)}' for k in N_STEPS_WORDS)}) "
        f"terminate={('terminated:' + verdict) if verdict else 'complete'} steady {_f(t.get('steady_s'))} s/step "
        f"{' '.join(f'{k} {_f(ph.get(k))}' for k in PHASES_TIMED)} first_calls "
        f"{','.join(_f(x, 1) for x in fc) or 'none'} total {_f(t.get('total_s'), 1)} s "
        f"loss[-1]={_f(fin.get('loss'), 4)} plddt={_f(fin.get('plddt'), 4)} i_ptm={_f(fin.get('i_ptm'), 4)} "
        f"design.pdb sha256={(run.get('files') or {}).get(DESIGN_PDB, {}).get('sha256', '?')[:16]} {segments_words(t)}"
        + "".join(f" design_{k}={_f(v, 4)}" for k, v in run.get("design", {}).items())
    )


# Parses lines written by `run_summary_line`. Keep the two in sync.
RE_RUN = re.compile(
    re.escape(RUN_HEAD) + r"(?P<tag>\S+): tokens (?P<tokens>\S+) steps (?P<steps>\S+) "
    r"\(" + " ".join(rf"{k} (?P<{k}>\S+)" for k in N_STEPS_WORDS) + r"\) "
    r"terminate=(?P<terminate>\S+) steady (?P<steady>\S+) s/step "
    + " ".join(rf"{k} (?P<p_{k}>\S+)" for k in PHASES_TIMED)
    + " "
    r"first_calls (?P<first_calls>\S+) total (?P<total>\S+) s "
    r"loss\[-1\]=(?P<loss>\S+) plddt=(?P<plddt>\S+) i_ptm=(?P<i_ptm>\S+) design\.pdb sha256=(?P<pdb16>\S+)"
    r"(?: recycles=(?P<recycles>\S+) segments=(?P<segments>\S+))?"
)


def _int_word(s: str) -> Optional[int]:
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def _float_word(s: str) -> Optional[float]:
    """Parse a number printed by `_f`, reading `nan` as None."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def parse_run_line(line: str) -> Optional[dict]:
    """Parse a `[run]` line into a dict, or return None if it isn't one."""
    m = RE_RUN.search(str(line).rstrip("\n"))
    if not m:
        return None
    g = m.groupdict()
    fc = [] if g["first_calls"] == "none" else [_float_word(x) for x in g["first_calls"].split(",")]
    return {
        "tag": g["tag"],
        "tokens": _int_word(g["tokens"]),
        "steps": _int_word(g["steps"]),
        "n_steps": {k: _int_word(g[k]) for k in N_STEPS_WORDS},
        "terminate": g["terminate"],
        "timing": {
            "steady_s": _float_word(g["steady"]),
            "phase_steady_s": {k: _float_word(g["p_" + k]) for k in PHASES_TIMED},
            "first_calls_s": fc,
            "total_s": _float_word(g["total"]),
            **dict(
                zip(("recycles", "segments"), parse_segments_words(g.get("recycles") or "", g.get("segments") or ""))
            ),
        },
        "final": {k: _float_word(g[k]) for k in ("loss", "plddt", "i_ptm")},
        "design_pdb_sha256_16": g["pdb16"],
    }


def is_settings_line(line: str) -> bool:
    """Return True for a SETTINGS line, with or without the package prefix."""
    line = str(line)
    return line.startswith(SETTINGS_HEAD) or f"{PREFIX} {SETTINGS_HEAD}" in line


def run_lines(lines: Sequence[str], stamps: Optional[Sequence[float]] = None) -> List[dict]:
    """Parse the `[run]` lines of a log, in order.

    If `stamps` is given, each run's `ready_s` is the timestamp of the preceding SETTINGS line.
    """
    if stamps is not None and len(stamps) != len(lines):
        raise ValueError(
            f"run_lines: expected one timestamp per line, but got {len(lines)} lines and {len(stamps)} timestamps"
        )
    out, started = [], None
    for i, line in enumerate(lines):
        if is_settings_line(line):
            started = stamps[i] if stamps is not None else None
            continue
        run = parse_run_line(line)
        if run is None:
            continue
        if stamps is not None:
            run["timing"]["ready_s"] = started
        out.append(run)
        started = None
    return out


def exit_line(rc: int, res, ev: Optional[dict], out_dir: str) -> str:
    if rc == EXIT_OK and not verbose():
        return f"EXIT rc={rc} mode={res.mode} out={out_dir}"
    evs = (
        "n/a"
        if ev is None
        else (
            f"applied={_join(ev.get('applied'))};fallback={_join(ev.get('fallback'))};missing="
            f"{_join(ev.get('missing'))}"
        )
    )
    abl = f" ablated={_join(res.ablated)}" if getattr(res, "ablated", ()) else ""
    abl += f" restored={_join(res.restored)}" if getattr(res, "restored", ()) else ""
    return f"EXIT rc={rc} mode={res.mode}{abl} levers={_levers(res.levers)} evidence={evs} out={out_dir}"


Logger = Callable[[str], None]
