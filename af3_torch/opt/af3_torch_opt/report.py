"""Format the activation, kernel and optimization report lines that the kit prints."""

from __future__ import annotations

import json
import os
import re
import sys

from typing import List, Optional, Tuple
from opt_core.report import dump, emit as _emit, kv, lever_line as _core_lever_line, prefix  # noqa: F401

from . import big as _big
from . import registry as _registry

TAG = "af3-torch-opt"
PREFIX = prefix(TAG)
RANKENV_MARK = f"{PREFIX} RANKENV "
ACTIVE, NOT_ACTIVE = "ACTIVE", "NOT ACTIVE"


def rowpair_state(rep: dict) -> Tuple[str, Optional[str], dict]:
    """Return (state, reason, stats) of the multi-GPU `rowpair` optimization."""
    from . import stack as _stack

    P = int(rep.get("n_gpu") or 1)
    fields = dict(_stack.n_gpu_fields(P))
    if P == 1:
        return "off", "n_gpu=1", fields
    rec = rep.get("rowpair_record") or {}
    if not rec:
        return "skipped", "no_rowpair_record(forward.json)", fields
    ev = dict(
        fields,
        ranks=rec.get("P"),
        align=rec.get("align"),
        trimul=rec.get("trimul"),
        triattn=rec.get("triattn"),
        heads=rec.get("heads"),
        diffusion=rec.get("diffusion"),
        dtk=rec.get("dtk"),
        core=rec.get("core_version"),
        prev_free=rec.get("prev_free") or 0,
        **{
            k: v
            for k, v in (rec.get("stats") or {}).items()
            if k
            in ("items", "pair_blocks", "presharded_calls", "gathers_in_trunk", "conf_rows", "zcond_rows", "dit_blocks")
        },
    )
    return "on", None, ev


VERBOSE_ONLY = tuple(
    f"{PREFIX} {tag} " for tag in "BIG CACHE FALLBACK ITEM KERNELS LEVER PEAK PHASE RANKENV SETTINGS STOCK".split()
)


def emit(text: str) -> None:
    """Print a line, hiding routine ones unless MODEL_OPT_VERBOSE=1 or they report a problem."""
    if (
        os.environ.get("MODEL_OPT_VERBOSE") == "1"
        or not text.startswith(VERBOSE_ONLY)
        or re.search(r" (agree=0|expected=0|ok=0|rc=(?!0))|FAILED", text)
    ):
        _emit(text)


def n_gpu_text(rep: dict) -> str:
    from . import stack as _stack  # Import here to avoid a circular import.

    return kv(*_stack.n_gpu_fields(int(rep.get("n_gpu") or 1)))


def compile_word(rep: dict) -> str:
    """Return a short label for the torch.compile state."""
    dead = (rep.get("dead") or {}).get("compile") if isinstance(rep.get("dead"), dict) else None
    if dead:
        return "stepped_aside:" + re.sub(r"[^A-Za-z0-9_.+-]", "", str(dead).split(":")[0].strip().replace(" ", "_"))
    if "compile" in (rep.get("levers") or ()):
        return "on"
    if "compile" in (rep.get("levers_off") or ()):
        return "off:user"
    return "off:mode"


def activation_line(rep: dict) -> str:
    """Return the ACTIVE or NOT ACTIVE line for a run."""
    if rep.get("active"):
        parts = [
            PREFIX,
            ACTIVE,
            f"mode={rep['mode']}",
            f"lever_set={rep.get('lever_set')}",
            f"levers={rep.get('levers_label')}",
            f"dtk={int(bool(rep.get('dtk')))}",
            n_gpu_text(rep),
            f"params={rep.get('params_dir')}",
            f"weights={rep.get('weights_word')}",
            f"torch_py={rep.get('torch_python')}",
            f"jax_py={rep.get('jax_python')}",
            f"cache={rep.get('cache_root')}",
            f"gpu_target={rep.get('gpu_target')}",
        ]
        # Add new fields after gpu_target so earlier fields keep their order.
        parts += [f"package={','.join(rep.get('package_levers') or ()) or 'none'}", f"padding={rep.get('padding')}"]
        parts.append(f"compile={compile_word(rep)}")
        if rep.get("levers_off"):
            parts.append(f"levers_off={','.join(rep['levers_off'])}")
        if os.environ.get("MODEL_OPT_VERBOSE") != "1":
            parts[2:] = [p for p in parts if p.startswith(("mode=", "weights=", "gpu_target=", "levers_off="))]
        return " ".join(parts)
    return f"{PREFIX} {NOT_ACTIVE} mode={rep.get('mode')} n_gpu={rep.get('n_gpu')} reason={rep.get('reason')}"


def line(tag: str, **kv) -> str:
    return " ".join([PREFIX, tag] + [f"{k}={v}" for k, v in kv.items()])


PHASES = ("lm", "trunk", "sampler", "conf")


def phase_fields(phase_s: dict, total_s) -> dict:
    """Return per-phase and total times for the PHASE line."""
    return {**{k + "_s": ("-" if phase_s.get(k) is None else phase_s[k]) for k in PHASES}, "total_s": total_s}


def arch_fields(census) -> dict:
    """Return the GPU architecture fields for the KERNELS line."""
    a = (census or {}).get("arch") if isinstance(census, dict) else None
    if not isinstance(a, dict):
        return {}
    notices = a.get("notices") or []
    return {"arch": a.get("cc"), "cells": "builtin" if any("FALLBACK CONFIG" in str(n) for n in notices) else "tuned"}


def kernels_line(routes: dict, names, census=None) -> str:
    """Return the KERNELS line: bundled kernels and their import sources."""
    names = list(names)
    if not routes:
        return f"{PREFIX} KERNELS " + kv(routed=None, expected=names, ok=0, **arch_fields(census))
    per, bypassed = {}, []
    for name, rec in routes.items():
        src, core = rec.get("imported_from"), rec.get("core_copy")
        where = (
            "none" if not src else ("core" if core and str(src).startswith(str(core).rstrip("/")) else f"OTHER:{src}")
        )
        if where.startswith("OTHER"):
            bypassed.append(name)  # Kernel was imported from outside the opt_core copy.
        ver = str(rec.get("version") or "none").split()[0]
        per[name] = f"{ver}:{where}"
    ok = int(all(bool(v.get("ok")) for v in routes.values()) and set(routes) == set(names) and not bypassed)
    return f"{PREFIX} KERNELS " + kv(routed=list(routes), ok=ok, **per, **arch_fields(census))


def lever_state(lever: str, rep: dict) -> tuple:
    """Return (state, reason, stats) for one optimization from a run's records."""
    kind = _registry.EVIDENCE[lever]
    if kind == "package":
        selected = lever in (rep.get("package_levers") or ())
        applied = lever in (rep.get("package_levers_applied") or ())
        if not selected and not applied:
            return "off", "not_in_arm_lever_set", {}
        if not applied:
            why = (rep.get("package_levers_skipped") or {}).get(lever)
            return "skipped", (f"skipped:{why}" if why else "absent_from_package_levers_applied(forward.json)"), {}
        c = rep.get(lever) or {}
        # Values in an optimization's report line cannot contain spaces.
        return (
            "on",
            None,
            {
                k: re.sub(r"\s", "%20", v) if isinstance(v, str) else v
                for k, v in c.items()
                if isinstance(v, (int, float, str))
            },
        )
    selected = bool(rep.get("dtk")) if kind == "dtk" else lever in (rep.get("levers") or ())
    applied = (rep.get("dtk_swap_s") is not None) if kind == "dtk" else lever in (rep.get("levers_applied") or ())
    dead = lever in (rep.get("dead") or {})
    if not selected and not applied:
        return "off", "not_in_arm_lever_set", {}
    if not applied:
        if kind == "dtk":
            return "skipped", ("dead:swap_failed" if dead else "no_dtk_swap_record(forward.json:dtk_swap_s)"), {}
        return "skipped", "absent_from_levers_applied(forward.json)", {}
    census = rep.get("census") or {}
    counts = census.get(lever) if isinstance(census.get(lever), dict) else {}
    if kind == "census":
        ev = {
            "served": sum(v for k, v in counts.items() if str(k).startswith("served")),
            "fallback": sum(v for k, v in counts.items() if str(k).startswith("fallback")),
            "kernel_error": int(counts.get("kernel_error") or 0),
            "dead": int(lever in (rep.get("dead") or {})),
        }
    elif kind == "graph_captures":
        ev = {"graph_captures": rep.get("graph_captures")}
    elif kind == "compiled":
        ev = {"compiled": rep.get("compiled")}
    elif kind == "dtk":
        ev = {"swap_s": rep.get("dtk_swap_s")}
    else:
        ev = {"record": "levers_applied"}
    routed = [k for k, r_ in _registry.KERNEL_ROUTES.items() if lever in r_["levers"]]
    if routed:
        ev["impl"] = routed
    if lever == "compile":
        ev["compile"] = compile_word(rep)
    if dead and kind != "census":
        ev["dead"] = 1
    return "on", None, ev


def lever_line(lever: str, rep: dict) -> tuple:
    """Return the report line for one optimization and its (state, reason)."""
    if lever in _big.LEVER_ORDER:
        state, reason, ev = _big.lever_state(lever, rep)
        fam = _registry.BIG_LEVERS[lever]["family"]
    elif lever in _registry.N_GPU_LEVER:
        state, reason, ev = rowpair_state(rep)
        fam = _registry.N_GPU_LEVER[lever]["family"]
    else:
        state, reason, ev = lever_state(lever, rep)
        fam = _registry.LEVERS[lever].get("family")
    if state == "off" and lever in (rep.get("levers_off") or ()):
        reason = _registry.LEVERS_OFF
    impl, origin = _registry.IMPL[lever]
    ev.pop("impl", None)
    return _core_lever_line(
        TAG,
        lever,
        state,
        ("strategy", _registry.STRATEGY[lever]),
        ("arm", rep.get("mode")),
        *ev.items(),
        reason=reason or None,
        impl=impl,
        origin=origin,
    ), (state, reason)


def big_line(rep: dict) -> str:
    """Return the BIG line, listing the enabled memory optimizations."""
    sel = rep.get("big") or {}
    from . import modes as _modes

    base = _modes.MODE_SETS.get("big")
    try:
        base_levers = _modes.kit_lever_sets().get(base, ())
    except Exception:  # noqa: BLE001  # Still print the BIG line if the kit's optimization sets fail to load.
        base_levers = ()
    gone = _big.dropped(base_levers, sel.get("levers", ()), sel.get("settings"))
    gate = (sel.get("settings") or {}).get("graph_drop_min_tokens") if "graph_drop" in sel.get("levers", ()) else None
    return f"{PREFIX} BIG " + kv(
        base=base,
        levers=sel.get("levers"),
        disabled=sel.get("disabled") or None,
        dropped=gone or None,
        kept=[k for v in _big.DROP.values() for k in v] if gone else None,
        graph_gate=(f"stepgraph<{gate}tok" if gate else None),
    )
