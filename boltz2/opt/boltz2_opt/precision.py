"""Install reduced-precision optimizations, called units, for Boltz-2.

BOLTZ_PRECISION is a comma-separated list of units to enable. An `off:<unit>` entry leaves that
unit uninstalled.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

TAG = "boltz2-opt"
SWITCH = "BOLTZ_PRECISION"
BUNDLE_FILE = "forward/precision/boltz2_precision.py"  # Path relative to opt/, loaded without touching sys.path.
MODULE_NAME = "boltz2_precision"
UNITS: Dict[str, dict] = {  # Maps each unit to its optimization name, strategy id and implementing function.
    "dit_bf16": {"lever": "dit_bf16", "strategy": "LOCAL.boltz2.precision_dit_bf16", "impl": f"{BUNDLE_FILE}:_dm_call"},
    "dit_tf32": {"lever": "dit_tf32", "strategy": "LOCAL.boltz2.precision_dit_tf32", "impl": f"{BUNDLE_FILE}:_dm_call"},
    "dit_attn_bf16": {
        "lever": "dit_attn_bf16",
        "strategy": "LOCAL.boltz2.precision_dit_attn_bf16",
        "impl": f"{BUNDLE_FILE}:_apb_token_bf16",
    },
    "seq_bf16": {
        "lever": "seq_bf16",
        "strategy": "LOCAL.boltz2.precision_seq_bf16",
        "impl": f"{BUNDLE_FILE}:_apb_call",
    },
}
LEVERS = tuple(u["lever"] for u in UNITS.values())
SERVED_KEY = {"dit_bf16": "calls", "dit_tf32": "calls", "dit_attn_bf16": "calls", "seq_bf16": "attn_calls"}
_STATE: Dict[str, Any] = {"mod": None, "on": [], "off": [], "applied": [], "variant": None, "error": None}


def _env(environ):
    return os.environ if environ is None else environ


def parse(environ=None) -> Tuple[List[str], List[str]]:
    """Parse BOLTZ_PRECISION into (on, off) unit lists, raising ValueError on invalid entries."""
    raw = [t.strip().lower() for t in (_env(environ).get(SWITCH) or "").split(",") if t.strip()]
    on: List[str] = []
    off: List[str] = []
    for t in raw:
        neg = t.startswith("off:")
        u = t[4:] if neg else t
        if u not in UNITS:
            raise ValueError(
                f"{SWITCH}={_env(environ).get(SWITCH)!r}: unknown optimization '{t}', expected one of "
                f"{'|'.join(UNITS)} (use off:<name> to disable one)"
            )
        bucket = off if neg else on
        if u not in bucket:
            bucket.append(u)
    both = [u for u in on if u in off]
    if both:
        raise ValueError(f"{SWITCH}={_env(environ).get(SWITCH)!r}: {both} cannot be both enabled and disabled")
    return on, off


def requested(environ=None) -> bool:
    on, off = parse(environ)
    return bool(on or off)


def levers_of(environ=None) -> List[str]:
    return [UNITS[u]["lever"] for u in parse(environ)[0]]


def off_levers(environ=None) -> Dict[str, str]:
    """Return {optimization: 'ablation'} for units disabled with `off:`."""
    return {UNITS[u]["lever"]: "ablation" for u in parse(environ)[1]}


def _load_bundle():
    if _STATE["mod"] is not None:
        return _STATE["mod"]
    from . import stack

    path = stack.kit_path(BUNDLE_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"kit file not found: {path}")
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    _STATE["mod"] = mod
    return mod


def apply(spec: Optional[str] = None) -> List[str]:
    """Install the requested units once and return their optimization names."""
    if _STATE["applied"]:
        return list(_STATE["applied"])
    env = None if spec is None else {SWITCH: spec}
    on, off = parse(env)
    _STATE["variant"] = _env(env).get(SWITCH, "")
    _STATE["on"], _STATE["off"] = list(on), list(off)
    if not on:
        for u in off:
            sys.stderr.write(line(u) + "\n")
        return []
    mod = _load_bundle()
    mod.enable(on)
    _STATE["applied"] = [UNITS[u]["lever"] for u in on]
    try:
        from opt_core import report as _report

        _report.register_exit_tally(TAG + "/precision", exit_lines)
    except Exception:  # noqa: BLE001
        pass
    for u in on + off:
        sys.stderr.write(line(u) + "\n")
    return list(_STATE["applied"])


def dispositions() -> Dict[str, str]:
    return {UNITS[u]["lever"]: "ablation" for u in _STATE["off"]}


def _census(u: str) -> Dict[str, Any]:
    mod = _STATE["mod"]
    if mod is None:
        return {}
    return dict((mod.report().get("census") or {}).get(u) or {})


def line(u: str) -> str:
    """Return the status log line for unit `u`."""
    from opt_core.report import lever_line

    row = UNITS[u]
    if u in _STATE["off"]:
        return lever_line(
            TAG,
            row["lever"],
            "off",
            reason="ablation",
            impl=row["impl"],
            origin="kit",
            strategy=row["strategy"],
            switch=f"{SWITCH}=off:{u}",
        )
    c = _census(u)
    served = int(c.get(SERVED_KEY[u], 0))
    fields = {"served": served}
    for k in sorted(c):
        if k in (SERVED_KEY[u], "facts"):
            continue
        fields[k] = c[k]
    for k, v in sorted((c.get("facts") or {}).items()):
        fields[k] = str(v).replace(" ", "")
    return lever_line(TAG, row["lever"], "on", impl=row["impl"], origin="kit", strategy=row["strategy"], **fields)


def exit_lines() -> str:
    return " | ".join(line(u) for u in _STATE["on"] + _STATE["off"])


def verdict() -> Dict[str, Any]:
    """Check that each installed unit ran and that global matmul settings match upstream's."""
    if _STATE["error"]:
        return {"ok": False, "idle": False, "reason": _STATE["error"]}
    if not _STATE["on"] and not _STATE["off"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    starving = [u for u in _STATE["on"] if int(_census(u).get(SERVED_KEY[u], 0)) == 0]
    if starving:
        return {"ok": False, "idle": False, "reason": f"enabled optimizations served no calls: {','.join(starving)}"}
    rep = _STATE["mod"].report() if _STATE["mod"] is not None else {}
    if rep.get("errors"):
        return {
            "ok": False,
            "idle": False,
            "reason": f"errors in the precision optimizations: {','.join(map(str, rep['errors']))[:200]}",
        }
    # Units must not leave TF32 enabled after they return.
    if rep.get("tf32_flag_now") is not False or rep.get("matmul_precision") != "highest":
        return {
            "ok": False,
            "idle": False,
            "reason": (
                "the matmul precision settings differ from the original Boltz-2 settings at exit "
                f"(allow_tf32={rep.get('tf32_flag_now')}, precision={rep.get('matmul_precision')})"
            ),
        }
    if "dit_tf32" in _STATE["on"] and int(_census("dit_tf32").get("flag_restored", 0)) != int(
        _census("dit_tf32").get("calls", 0)
    ):
        return {
            "ok": False,
            "idle": False,
            "reason": "dit_tf32: flag_restored count does not match the number of calls",
        }
    return {"ok": True, "idle": False, "idle_units": [], "reason": None}


def report() -> Dict[str, Any]:
    mod = _STATE["mod"]
    units = {}
    for u in _STATE["on"]:
        units[u] = {"state": "on", "lever": UNITS[u]["lever"], "census": _census(u)}
    for u in _STATE["off"]:
        units[u] = {"state": "off", "reason": "ablation", "lever": UNITS[u]["lever"]}
    try:
        import json as _json

        print(
            "[boltz2-opt] PRECISION_STATE "
            + _json.dumps(
                (_STATE["mod"].process_state() if _STATE.get("mod") and hasattr(_STATE["mod"], "process_state") else {})
            ),
            flush=True,
        )
    except Exception as _e:
        print(f"[boltz2-opt] PRECISION_STATE unavailable: {_e!r}", flush=True)
    return {
        "applied": list(_STATE["applied"]),
        "disabled": dispositions(),
        "variant": _STATE["variant"],
        "units": units,
        "lines": [line(u) for u in _STATE["on"] + _STATE["off"]],
        "line": exit_lines() if (_STATE["on"] or _STATE["off"]) else None,
        "gate": verdict(),
        "patched": [
            "DiffusionModule.__call__",
            "AttentionPairBias.__call__",
            "FourierEmbedding.__call__",
            "SingleConditioning.__call__",
            "DiffusionTransformerLayer.__call__",
        ]
        if _STATE["on"]
        else [],
        "bundle": (mod.report() if mod is not None else None),
    }
