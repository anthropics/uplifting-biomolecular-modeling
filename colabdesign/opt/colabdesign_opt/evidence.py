"""Classify each optimization's status from the log lines of a kit run.

Status lines look like `[colabdesign-opt] LEVER name=... state=...`.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional

from . import registry
from .registry import ORDER
from .names import (
    LEVER_COMPILECACHE,
    LEVER_LOWERCACHE,
    LEVER_HOIST_PREV,
    LEVER_PARCOMPILE,
    LEVER_NOSUB,
    LEVER_NOSUB_FN,
    LEVER_PALLAS,
    LEVER_TRIATT,
    LEVER_TRIMUL,
    LEVER_OPM_FOLD,
    LEVER_LN,
    LEVER_PROJ,
    LEVER_TXLA,
    LEVER_TRANSITION,
)
from .pallas import EXPECTED_FALLBACKS as DECLARED_FALLBACKS
from .levers import STEP_ASIDE_REASONS

LINE_NAMES = registry.line_names()  # Maps each optimization to the `name=` value of its status line.
TRIMUL_LINE_NAME = LINE_NAMES[LEVER_TRIMUL]
TRIMUL_DECLARED_FALLBACKS = ("not_fused", "shape", "dtype", "equation", "patched")
TRIATT_LINE_NAME = LEVER_TRIATT
TRIATT_DECLARED_FALLBACKS = (
    "below_keys_rule",
    "no_pair_bias",
    "key_dim_ne_value_dim",
    "bias_form",
    "below_size_rule",
    "head_dim_lt_16",
)
OPM_FOLD_LINE_NAME, OPM_FOLD_DECLARED_FALLBACKS = LEVER_OPM_FOLD, ("gated_s_gt_32",)
LN_LINE_NAME, LN_DECLARED_FALLBACKS = (
    LEVER_LN,
    ("channels_not_pow2", "channels_range", "rank", "axis", "param_axis", "dtype"),
)
PROJ_LINE_NAME, PROJ_DECLARED_FALLBACKS = (
    LEVER_PROJ,
    (
        "head_dim_lt_16",
        "no_gating",
        "no_pair_bias",
        "key_dim_ne_value_dim",
        "bias_form",
        "below_keys_rule",
        "below_size_rule",
    ),
)
TRANSITION_LINE_NAME, TRANSITION_DECLARED_FALLBACKS = (
    LEVER_TRANSITION,
    ("dtype_not_bf16", "channels", "intermediate_width", "rank", "patched"),
)
TXLA_LINE_NAME, TXLA_DECLARED_FALLBACKS = LEVER_TXLA, ("small_call", "refused")
GATED_REASON = "gated"  # Logged when the input is too small for an optimization.
CELL_FALLBACK_PREFIX = "cell_"  # Prefix of fallback reasons chosen by the kernel dispatcher's lookup table.


def _declared(word: str, declared) -> bool:
    """Return whether a fallback reason is expected."""
    return word in declared or word.startswith(CELL_FALLBACK_PREFIX)


CENSUS_LEVERS = {
    LEVER_TRIMUL: (TRIMUL_LINE_NAME, TRIMUL_DECLARED_FALLBACKS),
    LEVER_TRIATT: (TRIATT_LINE_NAME, TRIATT_DECLARED_FALLBACKS),
    LEVER_OPM_FOLD: (OPM_FOLD_LINE_NAME, OPM_FOLD_DECLARED_FALLBACKS),
    LEVER_LN: (LN_LINE_NAME, LN_DECLARED_FALLBACKS),
    LEVER_PROJ: (PROJ_LINE_NAME, PROJ_DECLARED_FALLBACKS),
    LEVER_TRANSITION: (TRANSITION_LINE_NAME, TRANSITION_DECLARED_FALLBACKS),
    LEVER_TXLA: (TXLA_LINE_NAME, TXLA_DECLARED_FALLBACKS),
}
PALLAS_LINE_NAME = LINE_NAMES[LEVER_PALLAS]
ABLATED_REASON = "ablated"  # Reason on the status line of an optimization removed from the mode.
RE_LEVER = re.compile(r"\[colabdesign-opt\] LEVER (name=\S+ state=\S+.*)$")
RE_KV = re.compile(r"(\S+?)=(\S+)")
STATES = ("applied", "gated", "fallback", "missing", "skipped")


def lever_lines(lines: Iterable[str]) -> List[dict]:
    """Parse each optimization status line into a dict of its key=value fields."""
    out = []
    for raw in lines:
        m = RE_LEVER.search(str(raw).rstrip("\n"))
        if m:
            d = dict(RE_KV.findall(m.group(1)))
            d["_line"] = m.group(0)
            out.append(d)
    return out


def _fallback_by(text: Optional[str]) -> Dict[str, int]:
    if not text or text in ("{}", "none"):
        return {}
    out = {}
    for part in text.strip("{}").split(","):
        if ":" in part:
            k, v = part.rsplit(":", 1)
            try:
                out[k.strip().strip("'\" ")] = int(v)
            except ValueError:
                pass
    return out


def _int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def classify(
    lines: Iterable[str], levers: Iterable[str], ablated: Iterable[str] = (), restored: Iterable[str] = ()
) -> Dict[str, object]:
    """Classify each requested optimization from a run's log lines.

    `ablated` lists optimizations removed from the mode, which are recorded but not classified.
    """
    lines = list(lines)
    ll = lever_lines(lines)
    by_name = {}
    for d in ll:
        by_name[d.get("name")] = d
    want = list(levers)
    rec: Dict[str, object] = {
        "requested": want,
        "ablated": list(ablated),
        "restored": list(restored),
        "state": {},
        "applied": [],
        "gated": [],
        "fallback": [],
        "missing": [],
        "skipped": [],
        "skipped_by": {},
        "tokens": None,
        "grad_subbatch": None,
        "grad_subbatch_source": None,
        "fn_subbatch": None,
        "fn_subbatch_source": None,
        "triatt_served": None,
        "triatt_fallback": None,
        "trimul_served": None,
        "trimul_fallback": None,
        "trimul_fallback_by": None,
        "trimul_impl": None,
        "trimul_precision": None,
        "pallas_served": None,
        "pallas_fallback": None,
        "pallas_fallback_by": None,
        "pallas_impl": None,
        "pallas_shapes": None,
        "compile_requests": None,
        "compile_hits": None,
        "lowercache_calls": None,
        "lowercache_loads": None,
        "lowercache_stores": None,
        "parcompile_threads": None,
        "compile_misses": None,
        "compile_dir_source": None,
        "prev_device_steps": None,
        "prev_stock_path": None,
        "lever_lines": [d["_line"] for d in ll],
        "off": sorted(d.get("name") for d in ll if d.get("state") == "off"),
    }
    aside: Dict[str, str] = {}  # Optimizations that declined to install, with their reasons.
    for lever in want:
        mine = [d for d in ll if d.get("name") == LINE_NAMES.get(lever, lever)]
        stepped = [d for d in mine if d.get("state") == "skipped" and d.get("reason") in STEP_ASIDE_REASONS]
        if stepped and mine[-1].get("state") != "on":
            aside[lever] = f"{stepped[-1].get('reason')}: {stepped[-1].get('detail', 'none')}"
    rec["skipped_by"] = dict(aside)
    named_aside: Dict[str, str] = {}
    live = [l for l in want if l not in aside]
    if LEVER_COMPILECACHE in live:  # A design run always compiles, so zero requests counts as `missing`.
        d = by_name.get(LEVER_COMPILECACHE)
        if d is None or d.get("state") != "on":
            state = "missing"
        else:
            rec["compile_requests"], rec["compile_hits"], rec["compile_misses"] = (
                _int(d.get("requests")),
                _int(d.get("hits")),
                _int(d.get("misses")),
            )
            rec["compile_dir_source"] = d.get("dir_source")
            state = "applied" if (rec["compile_requests"] or 0) > 0 else "missing"
        rec["state"][LEVER_COMPILECACHE] = state
    if LEVER_LOWERCACHE in live:  # A design run always calls the model, so zero calls counts as `missing`.
        d = by_name.get(LEVER_LOWERCACHE)
        if d is None or d.get("state") != "on":
            state = "missing"
        else:
            rec["lowercache_calls"], rec["lowercache_loads"], rec["lowercache_stores"] = (
                _int(d.get("calls")),
                _int(d.get("loads")),
                _int(d.get("stores")),
            )
            state = "applied" if (rec["lowercache_calls"] or 0) > 0 else "missing"
        rec["state"][LEVER_LOWERCACHE] = state
    if LEVER_PARCOMPILE in live:
        d = by_name.get(LEVER_PARCOMPILE)
        if d is None or d.get("state") != "on":
            state = "missing"
        else:
            rec["parcompile_threads"] = _int(d.get("threads"))
            state = "applied"
        rec["state"][LEVER_PARCOMPILE] = state
    if LEVER_HOIST_PREV in live:
        d = by_name.get(LEVER_HOIST_PREV)
        if d is None or d.get("state") != "on":
            state = "missing"
        else:
            rec["prev_device_steps"], rec["prev_stock_path"], runs = (
                _int(d.get("device_prev_steps")),
                _int(d.get("multi_model_stock_path")),
                _int(d.get("run_calls")),
            )
            if (rec["prev_device_steps"] or 0) > 0:
                state = "applied"
            elif (runs or 0) > 0 and (rec["prev_stock_path"] or 0) > 0:
                named_aside[LEVER_HOIST_PREV] = (
                    f"aside:multi_model_stock_path:{rec['prev_stock_path']} (every step ran several models, so "
                    "the original code was used)"
                )
                state = "skipped"
            else:
                state = "fallback" if (runs or 0) > 0 else "missing"
        rec["state"][LEVER_HOIST_PREV] = state
    if LEVER_NOSUB in live:
        d = by_name.get(LEVER_NOSUB)
        if d is None or d.get("state") == "off":
            state = "missing"
        else:
            rec["tokens"] = int(d["tokens"]) if str(d.get("tokens", "")).isdigit() else None
            rec["grad_subbatch"], rec["grad_subbatch_source"] = d.get("grad_subbatch"), d.get("grad_subbatch_source")
            rec["fn_subbatch"], rec["fn_subbatch_source"] = d.get("fn_subbatch"), d.get("fn_subbatch_source")
            if d.get("state") == "on":
                state = "applied"
            elif d.get("reason") == "gated":
                state = "gated"
            else:
                state = "fallback"
        rec["state"][LEVER_NOSUB] = state
    if LEVER_NOSUB_FN in live:
        d = by_name.get(LEVER_NOSUB_FN)
        if d is None or d.get("state") == "off":
            state = "missing"
        else:
            if rec["tokens"] is None:
                rec["tokens"] = int(d["tokens"]) if str(d.get("tokens", "")).isdigit() else None
            # This line's `fn_subbatch` values replace those from LEVER_NOSUB.
            rec["fn_subbatch"], rec["fn_subbatch_source"] = d.get("fn_subbatch"), d.get("fn_subbatch_source")
            if d.get("state") == "on":
                state = "applied"
            elif d.get("reason") == "gated":
                state = "gated"
            else:
                state = "fallback"
        rec["state"][LEVER_NOSUB_FN] = state
    # A kernel counts as applied only if it ran with no undeclared fallbacks.
    for lever, (line_name, declared) in CENSUS_LEVERS.items():
        if lever not in live:
            continue
        d = by_name.get(line_name)
        if d is None or d.get("state") == "off":
            state = "missing"
        else:
            served = int(d["served"]) if str(d.get("served", "")).isdigit() else 0
            fb = _fallback_by(d.get("fallback_by"))
            rec[f"{lever}_served"], rec[f"{lever}_fallback"], rec[f"{lever}_fallback_by"] = served, sum(fb.values()), fb
            rec[f"{lever}_impl"], rec[f"{lever}_precision"] = d.get("impl"), d.get("precision")
            unexpected = {r: v for r, v in fb.items() if not _declared(r, declared)}
            # All calls fell back for declared reasons, so report skipped.
            if (
                served == 0
                and fb
                and not unexpected
                and d.get("state") in ("on", "skipped")
                and d.get("reason") != GATED_REASON
            ):
                named_aside[lever] = (
                    "aside:" + ",".join(f"{r}:{v}" for r, v in fb.items()) + " (all calls used another implementation)"
                )
                state = "skipped"
            elif d.get("state") == "skipped" and d.get("reason") == GATED_REASON and not unexpected:
                state = "gated"
            else:
                state = (
                    "missing" if (served == 0 or d.get("state") != "on") else ("fallback" if unexpected else "applied")
                )
        rec["state"][lever] = state
    if LEVER_PALLAS in live:
        d = by_name.get(PALLAS_LINE_NAME)
        if d is None or d.get("state") == "off":
            state = "missing"
        else:
            served = int(d["served"]) if str(d.get("served", "")).isdigit() else 0
            fb = _fallback_by(d.get("fallback_by"))
            rec["pallas_served"], rec["pallas_fallback"], rec["pallas_fallback_by"] = served, sum(fb.values()), fb
            rec["pallas_impl"], rec["pallas_shapes"] = d.get("impl"), d.get("shapes")
            unexpected = {k: v for k, v in fb.items() if not _declared(k, DECLARED_FALLBACKS)}
            if served == 0 and fb and not unexpected:
                named_aside[LEVER_PALLAS] = (
                    "aside:" + ",".join(f"{r}:{v}" for r, v in fb.items()) + " (all calls used another implementation)"
                )
                state = "skipped"
            elif served == 0:
                state = "missing"
            elif unexpected:
                state = "fallback"
            else:
                state = "applied"
        rec["state"][LEVER_PALLAS] = state
    for lever in aside:
        rec["state"][lever] = "skipped"
    rec["skipped_by"].update(named_aside)
    for lever in [l for l in want if l in rec["state"]] + [l for l in rec["state"] if l not in want]:
        rec[rec["state"][lever]].append(lever)
    return rec


GATES = {
    LEVER_NOSUB: "not needed, because the original doesn't chunk the Evoformer at 384 residues or fewer",
    LEVER_NOSUB_FN: "not needed, because the original doesn't chunk the Evoformer at 384 residues or fewer",
}


def verdict(ev: Dict[str, object]) -> Dict[str, Dict[str, str]]:
    """Return a reason for each optimization that `classify` didn't mark as applied."""
    partial: Dict[str, str] = {}
    gated: Dict[str, str] = {}
    aside: Dict[str, str] = {}
    for lever, state in sorted(
        ev["state"].items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else len(ORDER)
    ):
        if state == "fallback" and lever == LEVER_NOSUB:
            partial[lever] = (
                f"fallback: grad_subbatch={ev.get('grad_subbatch')} "
                f"source={ev.get('grad_subbatch_source')} (unexpected chunk size)"
            )
        elif state == "fallback" and lever == LEVER_HOIST_PREV:
            partial[lever] = (
                "fallback: turned on, but the recycling state was never kept on the device (device_prev_steps=0, "
                f"multi_model_stock_path={ev.get('prev_stock_path')})"
            )
        elif state == "fallback" and lever in CENSUS_LEVERS:
            partial[lever] = (
                f"fallback: undeclared reason(s) {ev.get(lever + '_fallback_by')} (declared: "
                f"{','.join(CENSUS_LEVERS[lever][1])})"
            )
        elif state == "missing" and lever in CENSUS_LEVERS and ev.get(f"{lever}_served") == 0:
            partial[lever] = "missing: turned on, but never used (served=0)"
        elif state == "fallback":
            partial[lever] = (
                f"fallback: undeclared reason(s) {ev.get('pallas_fallback_by')} (declared: "
                f"{','.join(DECLARED_FALLBACKS)})"
            )
        elif state == "missing" and lever == LEVER_COMPILECACHE and ev.get("compile_requests") == 0:
            partial[lever] = "missing: turned on, but never used (requests=0)"
        elif state == "missing" and lever == LEVER_LOWERCACHE and ev.get("lowercache_calls") == 0:
            partial[lever] = "missing: turned on, but never used (calls=0)"
        elif state == "missing" and lever == LEVER_HOIST_PREV and ev.get("prev_device_steps") == 0:
            partial[lever] = "missing: turned on, but no design step used it (run_calls=0)"
        elif state == "missing" and lever == LEVER_PALLAS and ev.get("pallas_served") == 0:
            partial[lever] = "missing: turned on, but no attention call used it (served=0)"
        elif state == "missing":
            partial[lever] = (
                "missing: no valid status line in the log (the optimization did not run, or the "
                "process did not exit normally)"
            )
        elif state == "gated":
            gated[lever] = GATES[lever]
        elif state == "skipped":
            aside[lever] = (ev.get("skipped_by") or {}).get(lever) or "skipped at startup (no reason was given)"
    return {"partial": partial, "gated": gated, "skipped": aside}


def stock_lever_lines(lines: Iterable[str]) -> List[str]:
    """Return optimization status lines from an upstream run, which should have none."""
    return [d["_line"] for d in lever_lines(lines)]


def summary(rec: Optional[dict]) -> str:
    if not rec:
        return "n/a"
    return ";".join(f"{k}={v}" for k, v in (rec.get("state") or {}).items()) or "none"
