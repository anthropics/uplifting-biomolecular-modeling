"""Install the row-chunking optimizations for the row-sharded path on each rank.

Call after `rowpair.install`, which would shadow optimizations installed before it.
"""

from __future__ import annotations

import os
from typing import Dict, Sequence

# Must match `rowpair.FOR_ROUTE`, in install order.
MEMBERS = ("injrows", "confrows", "confbf16", "pdeskip", "confmem", "biasfree", "zbf16")
RIDES_ON_CONFROWS = ("confbf16", "pdeskip", "confmem", "zbf16")  # Options that require `confrows`.
# Options that each of these options requires.
RIDES_ON = {
    "confbf16": ("confrows", "confmem"),
    "pdeskip": ("confrows",),
    "confmem": ("confrows",),
    "zbf16": ("confrows",),
}
KNOBS = {
    "min_tokens": ("EF2_ROWPAIR_ROWCHUNK_MIN_TOKENS", 1024, int),
    "inject_mb": ("EF2_ROWPAIR_INJECT_MB", 512, float),
    "conf_mb": ("EF2_ROWPAIR_CONF_MB", 512, float),
    "zbf16_mb": ("EF2_ROWPAIR_ZBF16_MB", 1024, float),
}
STATE: Dict[str, object] = {"installed": False, "levers": {}, "why": {}, "knobs": {}, "P": 1}


def _refused(msg: str):
    from opt_core.mem.rowpair import RowpairRefused

    return RowpairRefused(msg)


def read_knobs(env=None) -> Dict[str, object]:
    """Read the row-chunking settings from the environment, rejecting non-positive values."""
    env = os.environ if env is None else env
    out: Dict[str, object] = {}
    for key, (var, default, conv) in KNOBS.items():
        raw = (env.get(var) or "").strip()
        if not raw:
            out[key] = conv(default)
            continue
        try:
            val = conv(raw)
        except (TypeError, ValueError):
            raise _refused(f"rowchunk: {var}={raw!r} does not parse as {conv.__name__}") from None
        if val <= 0:
            raise _refused(f"rowchunk: {var}={raw!r} must be positive")
        out[key] = val
    return out


def install(model, P: int, levers: Sequence[str] = MEMBERS) -> dict:
    """Enable the named optimizations on this rank if `P` > 1, and return a status record."""
    wanted = [n for n in MEMBERS if n in set(levers)]
    unknown = sorted(set(levers) - set(MEMBERS))
    if unknown:
        raise _refused(f"rowchunk: unknown optimization name(s) {unknown}, expected one of {list(MEMBERS)}")
    rec = {"levers": {n: False for n in MEMBERS}, "why": {}, "knobs": {}, "P": int(P)}
    if int(P) <= 1:
        rec["why"] = {n: "n_gpu=1: the multi-GPU code path is not installed" for n in wanted}
        STATE.update(installed=False, **{k: rec[k] for k in ("levers", "why", "knobs", "P")})
        return rec
    orphan = [n for n in wanted if n in RIDES_ON_CONFROWS and "confrows" not in wanted]
    if orphan:
        raise _refused(f"rowchunk: cannot enable {orphan} without confrows (disable them together)")
    for n in wanted:
        missing = [b for b in RIDES_ON.get(n, ()) if b not in wanted]
        if missing:
            raise _refused(f"rowchunk: cannot enable {n} without {', '.join(missing)} (disable them together)")
    knobs = read_knobs()
    rec["knobs"] = dict(knobs)
    for n in MEMBERS:
        if n not in wanted:
            rec["why"][n] = "not selected"
    from . import confmem, confrows, zbf16rows
    from .. import rowpair as RP

    if "injrows" in wanted:
        RP.INJ.update(on=True, mb=float(knobs["inject_mb"]), min_tokens=int(knobs["min_tokens"]))
        rec["levers"]["injrows"] = True
    else:
        RP.INJ.update(on=False)
    if "confrows" in wanted:
        try:
            r = confrows.apply(
                mb=float(knobs["conf_mb"]),
                min_N=int(knobs["min_tokens"]),
                bf16_pair=("confbf16" in wanted),
                pde_skip=("pdeskip" in wanted),
                confmem=("confmem" in wanted),
            )
        except confrows.ConfRowsRefused as e:
            raise _refused(f"rowchunk: failed to enable confrows: {e}") from e
        feats = set(r.get("features") or ()) if not r.get("already") else set(r.get("features") or ())
        rec["levers"]["confrows"] = True
        for flag, feat in (("confbf16", "confbf16"), ("pdeskip", "pdeskip"), ("confmem", "confmem")):
            if flag in wanted:
                rec["levers"][flag] = feat in feats
                if feat not in feats:
                    raise _refused(
                        f"rowchunk: {flag} was requested, but confrows did not enable it (features={sorted(feats)})"
                    )
    if "biasfree" in wanted:
        try:
            r = confmem.apply(model)
        except RuntimeError as e:
            raise _refused(f"rowchunk: failed to enable biasfree: {e}") from e
        # `apply` reports `biasfree` as False if `sample` was already wrapped, so also check `confmem._ORIG`.
        if not (bool((r or {}).get("biasfree")) or "sample" in confmem._ORIG):
            raise _refused("rowchunk: failed to enable biasfree: structure_head.sample was not wrapped")
        rec["levers"]["biasfree"] = True
    if "zbf16" in wanted:
        try:
            r = zbf16rows.apply(model=model, min_N=int(knobs["min_tokens"]), mb=float(knobs["zbf16_mb"]))
        except zbf16rows.ZBf16Refused as e:
            raise _refused(f"rowchunk: failed to enable zbf16: {e}") from e
        rec["levers"]["zbf16"] = True
    STATE.update(installed=True, **{k: rec[k] for k in ("levers", "why", "knobs", "P")})
    return rec


def levers_on() -> Dict[str, bool]:
    """Return which optimizations are enabled on this rank."""
    return {n: bool((STATE.get("levers") or {}).get(n)) for n in MEMBERS}


def evidence(name: str) -> Dict[str, object]:
    k = dict(STATE.get("knobs") or {})
    if not k or not levers_on().get(name):
        return {}
    ev: Dict[str, object] = {"min_tokens": int(k["min_tokens"])}
    if name == "injrows":
        ev["block_mb"] = k["inject_mb"]
    elif name in ("confrows", "confbf16", "confmem"):
        ev["block_mb"] = k["conf_mb"]
    elif name == "zbf16":
        ev["block_mb"] = k["zbf16_mb"]
    return {key: (int(v) if isinstance(v, float) and float(v).is_integer() else v) for key, v in ev.items()}


# Counter showing that each optimization actually ran.
ENGAGED_BY = {
    "injrows": "chunked",
    "confrows": "head_chunked",
    "confbf16": "prologue_calls",
    "pdeskip": "pde_skipped",
    "confmem": "wein_calls",
    "biasfree": "sample_calls",
    "zbf16": "conf_calls",
}
COUNTERS = {
    "injrows": ("calls", "chunked", "blocks", "rows_per_block", "floor_skips"),
    "confrows": (
        "calls", "head_calls", "head_chunked", "tm_chunked", "add_chunked", "row_blocks", "rows",
        "floor_skips", "dispatched_blocked",
    ),
    "confbf16": ("prologue_calls", "prologue_blocks", "pair_dtype"),
    "pdeskip": ("pde_skipped",),
    "confmem": ("wein_calls", "wein_blocks", "rap_calls", "rap_blocks"),
    "biasfree": ("sample_calls", "bias_frees", "bias_freed_GiB", "bias_free_errors"),
    "zbf16": ("calls", "conf_calls", "conf_blocks", "stock", "gib_avoided", "floor_skips"),
}
# Fold phase in which each optimization runs.
PHASE = {
    "injrows": "reached_inject",
    "biasfree": "reached_sample",
    "confrows": "reached_confidence",
    "confbf16": "reached_confidence",
    "pdeskip": "reached_confidence",
    "confmem": "reached_confidence",
    "zbf16": "reached_confidence",
}


def _module_stats() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    on = levers_on()
    try:
        from .. import rowpair as RP
        from . import confmem, confrows, zbf16rows

        src = {
            "injrows": RP.INJ_STATS,
            "confrows": confrows.STATS,
            "confbf16": confrows.STATS,
            "pdeskip": confrows.STATS,
            "confmem": confrows.STATS,
            "biasfree": confmem.STATS,
            "zbf16": zbf16rows.STATS,
        }
    except Exception:  # noqa: BLE001
        return out
    for n in MEMBERS:
        if on.get(n):
            out[n] = dict(src[n])
    return out


def counters():
    """Return flat counters for the exit summary, or None if not installed."""
    if not STATE.get("installed"):
        return None
    on = levers_on()
    out: dict = {"levers": "+".join(n for n in MEMBERS if on.get(n)) or "none"}
    out.update({k: v for k, v in (STATE.get("knobs") or {}).items()})
    for n, st in _module_stats().items():
        for c in COUNTERS[n]:
            v = st.get(c)
            if v is not None and not isinstance(v, (dict, list)):
                out[f"{n}_{c}"] = str(v).replace("torch.", "") if not isinstance(v, (int, float)) else v
    return out


def fold_fields(n_tokens: int) -> list:
    """Return key-value fields for the fold log line."""
    if not STATE.get("installed"):
        return [("rowchunk", "none")]
    on = levers_on()
    floor = int((STATE.get("knobs") or {}).get("min_tokens") or 0)
    pairs = [
        ("rowchunk", ",".join(n for n in MEMBERS if on.get(n)) or "none"),
        ("rowchunk_floor", floor),
        ("rowchunk_rows", "blocked" if int(n_tokens) >= floor else "whole:below_floor"),
    ]
    for n, st in _module_stats().items():
        for c in COUNTERS[n]:
            v = st.get(c)
            if v is not None and not isinstance(v, (dict, list)):
                pairs.append((f"rc_{n}_{c}", str(v).replace("torch.", "") if not isinstance(v, (int, float)) else v))
    return pairs


def expected_calls(folds, floor: int) -> Dict[str, int]:
    """Count how often each optimization's phase ran in folds of at least `floor` tokens."""
    above = [f for f in (folds or []) if int((f or {}).get("N") or 0) >= int(floor)]
    return {n: sum(int((f or {}).get(PHASE[n]) or 0) for f in above) for n in MEMBERS}


def engagement(folds=None) -> Dict[str, tuple]:
    """Report enabled optimizations that never ran although their phase ran.

    Counts only folds of at least `min_tokens` tokens.
    """
    if not STATE.get("installed"):
        return {}
    floor = int((STATE.get("knobs") or {}).get("min_tokens") or 0)
    if folds is None:
        try:
            from .. import rowpair as RP

            folds = list(RP.STATE.get("folds") or [])
        except Exception:  # noqa: BLE001
            folds = []
    exp = expected_calls(folds, floor)
    n_above = sum(1 for f in folds if int((f or {}).get("N") or 0) >= floor)
    out: Dict[str, tuple] = {}
    for n, st in _module_stats().items():
        c = ENGAGED_BY[n]
        if exp.get(n, 0) > 0 and int(st.get(c) or 0) == 0:
            out[n] = (
                "unreached",
                (
                    f"{c}=0 with {PHASE[n]}={exp[n]} over {n_above} prediction(s) at N>={floor} on this "
                    "rank: enabled but never used"
                ),
            )
    return out
