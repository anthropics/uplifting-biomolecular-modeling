"""The `big` memory mode: a modified `fast` mode plus this kit's memory optimizations.

They are applied right after `rf3.model.RF3` is imported.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Dict, Optional

from . import _core
from . import changes as _changes
from . import report as _report
from . import scripts as _scripts

PREFIX = "ROSETTAFOLD3"
TRIGGER = "rf3.model.RF3"
BASE = "fast"  # Mode that `big` builds on.
DISENGAGED = {  # Kernel components that `big` removes, with reasons.
    "tg": "memory_holder: the pairformer trunk CUDA graph keeps its own memory pool for each input",
    "xatt": (
        "site_owned:triatt_chunk — in big mode, the triatt_chunk memory optimization handles triangle attention "
        "instead of the xatt kernel"
    ),
}
UNIT_WORD = {  # Components replaced in `big`: (replacement, variants replaced, reason).
    "msa": (
        "msa.pwa",
        ("", "card", "both", "opm"),
        (
            "site_kept:opm_chunk -- in big mode, the outer product mean of the MSA module uses the opm_chunk memory "
            "optimization, and pair-weighted averaging uses msa.pwa"
        ),
    ),
}
TIER_WORD = {  # Components that switch from their `fast` variant to their `big` variant.
    "fast": ("fast", "big"),
    "apb": ("fast", "big"),
}
DISENGAGED_SWITCHES = {  # Environment variables from the base mode that `big` turns off.
    "RF3_CUDAGRAPH": (
        "cuda_graphs: big mode uses no CUDA graphs and runs the diffusion sampling steps eagerly (RF3_CUDAGRAPH=0, "
        "with the RF3_HOIST cache)"
    ),
}
DISENGAGED_KIT = {
    # Kit optimizations that `big` disables because they hold extra memory.
    "xtr": "memory_holder: the fused transition of opt_core keeps workspace memory for each call site",
    "mkdit": (
        "memory_holder: the megakernel keeps a pair-bias tensor that grows with the square of the token "
        "count, so dtk replaces it"
    ),
}
ARM_SERVES = {  # Memory optimizations skipped when a fused kernel handles the same layer.
    "transition_chunk": (
        "ttr",
        (
            "site_owned:fpf_ttr — fpf_ttr already runs Transition.forward with about the same memory use as "
            "transition_chunk. Disable fpf_ttr with MODEL_OPT_LEVERS_OFF to use transition_chunk instead"
        ),
    ),
}
TRI_GFLASH_GATE = 0  # Max tokens for fused triangle attention (`gflash`) in `big`. 0 disables that kernel.
# Per-GPU overrides: compute capability -> (max tokens, min memory in MiB). Only allow sizes where
# the fused kernel needs no more memory than the chunked path.
TRI_GFLASH_GATE_ROWS = {}


PACK_RESIDENCY = "lru"  # Keep only the most recent layer's packed transition weights.


def set_pack_residency(TR=None) -> str:
    """Set LRU caching for opt_core's packed transition weights, and return the status."""
    try:
        if TR is None:
            from opt_core.kernels import transition as TR
        fn = getattr(TR, "pack_residency", None)
        if fn is None:
            return "absent:opt_core.kernels.transition.pack_residency"
        fn(PACK_RESIDENCY)
        return PACK_RESIDENCY
    except Exception as e:
        return f"error:{type(e).__name__}"


def tri_gflash_gate(gpu: Optional[dict] = None) -> int:
    """Return the token limit for fused triangle attention on this GPU."""
    g = gpu or {}
    cc = g.get("cc")
    cc = f"{cc[0]}.{cc[1]}" if isinstance(cc, (tuple, list)) and len(cc) >= 2 else str(cc or "")
    row = TRI_GFLASH_GATE_ROWS.get(cc)
    try:
        mem = int(g.get("memory_mib") or 0)
    except (TypeError, ValueError):
        mem = 0
    if row and mem >= int(row[1]):
        return int(row[0])
    return TRI_GFLASH_GATE


REPLACED_KIT = {"mkdit": "dtk"}  # Optimizations that `big` replaces with lower-memory alternatives.
# Memory optimizations, applied in order. `feature_park` follows `confidence_offload` so that both
# share the pinned memory budget.
LEVERS = (
    "triatt_chunk",
    "transition_chunk",
    "atom_pair_local",
    "opm_chunk",
    "cond_chunk",
    "confidence_offload",
    "feature_park",
)
NEUTRAL_VS_FAST = ("atom_pair_local", "opm_chunk", "cond_chunk", "confidence_offload")
ROWS_OPM = 256
ROWS_COND = 512
STATE: dict = {
    "installed": False,
    "record": None,
    "line": None,
    "ctx": None,
    "units": 0,
    "trigger_fired": False,
    "reason": None,
    "exit": None,
    "module": None,
}


class BigError(RuntimeError):
    """Raised when `big` mode cannot be set up or applied."""


def _mem():
    try:
        return _core.load("mem")
    except ImportError as e:
        raise BigError(f"big: opt_core.mem not found in the installed opt_core ({e})") from e


def fpf_arm_for(base_arm) -> tuple:
    """Return `base_arm` with `big`'s changes applied, and the dropped components."""
    if not base_arm:
        return None, {}
    head, _, lev = base_arm.partition("@")
    parts = [p for p in head.split("+") if p]
    kept = [p for p in parts if p.partition(".")[0] not in DISENGAGED]
    kept = [
        UNIT_WORD[p.partition(".")[0]][0]
        if (p.partition(".")[0] in UNIT_WORD and p.partition(".")[2] in UNIT_WORD[p.partition(".")[0]][1])
        else p
        for p in kept
    ]
    kept = [
        p.partition(".")[0] + "." + TIER_WORD[p.partition(".")[0]][1]
        if (p.partition(".")[0] in TIER_WORD and p.partition(".")[2] == TIER_WORD[p.partition(".")[0]][0])
        else p
        for p in kept
    ]
    gone = {p.partition(".")[0]: DISENGAGED[p.partition(".")[0]] for p in parts if p.partition(".")[0] in DISENGAGED}
    if "RF3_CUDAGRAPH" in DISENGAGED_SWITCHES:  # Drop the `@` suffix, which would re-enable CUDA graphs.
        lev = ""
    return "+".join(kept) + (("@" + lev) if lev else ""), gone


def compose(environ=None):
    """Return the mode table with `big` added, and the configuration of `big`."""
    mem = _mem()
    modes = _core.load("modes")
    from .modes import DEFAULT_MODE, MODES

    table = modes.ModeTable(tuple(m for m in MODES if m != "big"), DEFAULT_MODE)
    new_table, line = mem.compose_big(table, base=BASE, levers=LEVERS)
    if tuple(new_table.modes) != tuple(MODES):
        raise BigError(f"big: the composed mode table {new_table.modes} is not modes.MODES {tuple(MODES)}")
    return new_table, line


ROWPAIR_OWNS = {  # Memory optimizations that row sharding replaces when n_gpu > 1.
    "triatt_chunk": "site_owned:rowpair — with --n_gpu>1, rowpair splits triangle attention by rows across GPUs",
    "opm_chunk": "site_owned:rowpair — with --n_gpu>1, rowpair computes the outer product mean by rows on each GPU",
    "cond_chunk": (
        "site_owned:rowpair — with --n_gpu>1, rowpair computes the diffusion pair conditioning by rows on each GPU"
    ),
    "confidence_offload": (
        "site_owned:rowpair — with --n_gpu>1, the pae/pde logits are computed by row blocks on each GPU, so "
        "there is nothing to offload"
    ),
}


# Set by `pred` and `warm` from `--allow-partial` for their fold processes.
ALLOW_PARTIAL_ENV = f"{PREFIX}_BIG_ALLOW_PARTIAL"


def allow_partial_of(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(ALLOW_PARTIAL_ENV, "0") == "1"


def selection(environ=None, n_gpu: int = 1):
    """Return the `big` optimizations to enable for this environment and GPU count."""
    mem = _mem()
    from . import levers  # noqa: F401

    _, line = compose(environ)
    return mem.selection(line.levers, switches=switches_for(n_gpu), allow_partial=allow_partial_of(environ))


def switches_for(n_gpu: int = 1) -> dict:
    out = {lv: False for lv in site_owned(n_gpu)}
    from . import leversoff as _leversoff

    out.update(_leversoff.big_switches())
    return out


def opt_out_of(environ=None) -> str:
    from . import stack as _stack

    env = os.environ if environ is None else environ
    return _mem().OPT_OUT if env.get(_stack.ENV_TALLY_FILE) else f"{ALLOW_PARTIAL_ENV}=1"


def _allow() -> bool:
    sel = STATE.get("selection")
    return bool(sel.allow_partial) if sel is not None else allow_partial_of()


def arm_components(environ=None) -> list:
    from . import leversoff as _leversoff
    from .modes import KIT_MODES, fpf_components

    arm, _gone = fpf_arm_for(KIT_MODES[BASE].fpf_arm)
    if not arm:
        return []
    off = {n[len("fpf_") :] for n in _leversoff.requested(environ) if n.startswith("fpf_")}
    return [c for c in fpf_components(arm)[0] if c not in off]


def arm_served(environ=None) -> dict:
    comps = set(arm_components(environ))
    return {lv: why for lv, (comp, why) in ARM_SERVES.items() if comp in comps}


def site_owned(n_gpu: int = 1, environ=None) -> dict:
    """Return `{name: reason}` for optimizations replaced by row sharding or fused kernels."""
    out = dict(ROWPAIR_OWNS) if int(n_gpu or 1) > 1 else {}
    for lv, why in arm_served(environ).items():
        out.setdefault(lv, why)
    return out


def expected_levers(environ=None, n_gpu: int = 1) -> list:
    return list(selection(environ, n_gpu).levers)


def install(rep: dict, arm: bool = True) -> dict:
    """Compose `big`, record it in `rep`, and schedule it to be applied."""
    from . import stack as _stack

    mem = _mem()
    table, line = compose()
    n_gpu = int(rep.get("n_gpu") or 1)
    sel = selection(n_gpu=n_gpu)
    if sel.refusals:
        raise BigError("big mode cannot be enabled: " + "; ".join(str(r) for r in sel.refusals))
    STATE.update({"installed": True, "line": line, "selection": sel, "n_gpu": n_gpu})
    from .modes import KIT_MODES

    arm, gone = fpf_arm_for(KIT_MODES[BASE].fpf_arm)
    rep["big"] = {
        "composition": line.as_dict(),
        "base": BASE,
        "base_fpf_arm": KIT_MODES[BASE].fpf_arm,
        "fpf_arm": arm,
        "disengaged": gone,
        "levers": list(LEVERS),
        "neutral_vs_fast": list(NEUTRAL_VS_FAST),
        "expected": list(sel.levers),
        "off_by_flag": [lv for lv in sel.off_by_flag if lv not in site_owned(n_gpu)],
        "on_by_flag": list(sel.on_by_flag),
        "flags": dict(sel.flags),
        "site_owned": site_owned(n_gpu),
        "n_gpu": n_gpu,
        "allow_partial": sel.allow_partial,
        "trigger": TRIGGER,
        "applied": "deferred",
        "allocator_writer": f"kit:mem={rep.get('mem', {}).get('policy')}",
    }
    if arm:
        _stack._install_watch(TRIGGER, lambda module: apply(rep, module), rep)
        atexit.register(_at_exit, rep)
    return rep["big"]


def _mod(name: str):
    """Return an upstream module, importing it if needed, or None on failure."""
    import importlib

    m = sys.modules.get(name)
    if m is not None:
        return m
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa: BLE001
        STATE.setdefault("import_errors", {})[name] = repr(e)
        return None


def _hooks() -> dict:
    dt = _mod("rf3.model.layers.af3_diffusion_transformer")
    pl = _mod("rf3.model.layers.pairformer_layers")
    op = _mod("rf3.model.layers.outer_product")
    rs = _mod("rf3.model.RF3_structure")
    rf = _mod("rf3.model.RF3")
    gf = _mod("rf3.graph_flags")
    ah = _mod("rf3.model.layers.af3_auxiliary_heads")
    pe = _mod("rf3.utils.predicted_error")
    me = _mod("rf3.metrics.predicted_error")
    sm = _mod("rf3.diffusion_samplers.inference_sampler")
    hooks = {
        "atom_pair_local": {
            "encoder_diffusion": getattr(dt, "AtomAttentionEncoderDiffusion", None),
            "encoder_pairformer": getattr(pl, "AtomAttentionEncoderPairformer", None),
            "attention": getattr(dt, "AttentionPairBiasDiffusion", None),
            "graph_flags": gf,
        },
        "opm_chunk": {"module": getattr(op, "OuterProductMean_AF3", None)},
        "cond_chunk": {"module": getattr(rs, "DiffusionConditioning", None), "graph_flags": gf},
        "confidence_offload": {
            "model": getattr(rf, "RF3WithConfidence", None),
            "head": getattr(ah, "ConfidenceHead", None),
            "predicted_error": pe,
            "metrics": me,
            "engine": sys.modules.get("rf3.inference_engines.rf3"),
        },
        "samples_per_pass": {"sampler": getattr(sm, "InferenceSampler", None)},
        "triatt_chunk": {"module": getattr(_mod("rf3.model.layers.attention"), "TriangleAttention", None)},
        "transition_chunk": {"module": getattr(_mod("rf3.model.layers.layer_utils"), "Transition", None)},
        "feature_park": {"model": getattr(rf, "RF3WithConfidence", None), "trunk": getattr(rf, "RF3", None)},
    }
    return hooks


def apply(rep: dict, module=None) -> dict:
    """Apply the optimizations once `rf3.model.RF3` has been imported.

    A repeat call is a no-op, or raises BigError if passed a different `module`. Some optimizations
    are derived from class source code and cannot be applied twice.
    """
    from . import levers as _levers  # noqa: F401

    mem = _mem()
    if STATE.get("record") is not None:
        first = STATE.get("module")
        if module is not None and first is not None and module is not first:
            rep["big"]["reapply"] = "refused:trigger_reexecuted"
            line = (
                f"{_report.PREFIX} NOT ACTIVE: big cannot be applied again because {TRIGGER} ran a second time in "
                f"this process (levers={','.join(STATE['record'].levers) or 'none'})"
            )
            STATE["reason"] = line
            print(line, file=sys.stderr, flush=True)
            raise BigError(line)
        rep["big"]["reapply"] = "skipped:already_applied"
        _report.print_status(
            f"{_report.PREFIX} BIG REAPPLY skipped=already_applied trigger={TRIGGER} "
            f"levers={','.join(STATE['record'].levers) or 'none'} (already applied)"
        )
        return rep["big"]
    STATE["trigger_fired"] = True
    if _changes.FAILED:  # Upstream code runs, and the user was already warned.
        return rep["big"]
    hooks = _hooks()
    rep["big"]["import_errors"] = dict(STATE.get("import_errors") or {})
    _report.print_status(f"[rosettafold3-opt] BIG PACK transition_pack_residency={set_pack_residency()}")
    ctx = mem.Ctx(
        prefix=PREFIX,
        tag=_report.TAG,
        framework="torch",
        hooks=hooks,
        settings={
            "opm_chunk": {"rows": ROWS_OPM},
            "cond_chunk": {"rows": ROWS_COND},
            "triatt_chunk": {"gate": tri_gflash_gate(rep.get("gpu"))},
        },
        environ=os.environ,
        graphs=True,
        opt_out=opt_out_of(),
        extra={
            "base": BASE,
            "fpf_arm_expected": rep["big"]["fpf_arm"],
            "disengaged": rep["big"]["disengaged"],
            "allocator_writer": rep["big"]["allocator_writer"],
            "kit_mode": rep.get("mode"),
            "base_switch_line": rep.get("switch_line"),
            "fpf_arm": (rep.get("fpf") or {}).get("arm"),
        },
    )
    try:
        record = mem.apply(
            STATE["line"], ctx, strict=True, switches=switches_for(int(STATE.get("n_gpu") or 1)), allow_partial=_allow()
        )
    except mem.Refused as e:
        rep["big"]["applied"] = "refused"
        rep["big"]["refused"] = [r.as_dict() for r in e.record.refused]
        STATE.update({"record": e.record, "ctx": ctx, "reason": str(e), "module": module})
        line = e.record.not_active_line(_report.TAG)
        print(line, file=sys.stderr, flush=True)
        raise BigError(line) from e
    STATE.update({"record": record, "ctx": ctx, "module": module})
    _levers.install_units(ctx)
    rep["big"]["applied"] = "configured"
    rep["big"]["record"] = record.manifest_block()
    _report.print_status(applied_line(record))
    return rep["big"]


def applied_line(record) -> str:
    ex = record.extra or {}
    return record.active_line(
        _report.TAG,
        line=f"big(base={ex.get('base')})",
        allocator_writer=ex.get("allocator_writer"),
        base_row=ex.get("base_switch_line"),
        fpf=ex.get("fpf_arm"),
    ).replace(" ACTIVE ", " BIG APPLIED ", 1)


def state() -> Optional[dict]:
    """Return the `big` block of the exit report, or None if not installed."""
    if not STATE["installed"]:
        return None
    sel = STATE.get("selection")
    out = {
        "base": BASE,
        "levers": list(LEVERS),
        "composition": STATE["line"].as_dict() if STATE["line"] else None,
        "trigger": TRIGGER,
        "trigger_fired": STATE["trigger_fired"],
        "reason": STATE["reason"],
        "units": STATE["units"],
        "n_gpu": int(STATE.get("n_gpu") or 1),
        "site_owned": site_owned(STATE.get("n_gpu") or 1),
    }
    rec = STATE["record"]
    if rec is not None:
        out["record"] = rec.manifest_block()
        out["census"] = rec.census()
        out["exit"] = STATE["exit"] if STATE["exit"] is not None else rec.exit_gate(0, allow_partial=_allow())
        lv = sys.modules.get(__name__.rsplit(".", 1)[0] + ".levers")
        if lv is not None:
            out["chunk"] = lv.chunk_summary()
            out["offload"] = lv.offload_counters()
            out["feature_park"] = lv.feature_park_counters()
    else:
        out["record"] = None
        out["census"] = None
        out["exit"] = {
            "exit_code": _report_exit_not_active(),
            "partial": list((STATE["selection"].levers if STATE.get("selection") else ())),
            "allow_partial": bool(STATE.get("selection") and STATE["selection"].allow_partial),
            "reasons": {
                "big": STATE["reason"] or f"{TRIGGER} was not run in this process, so no optimizations were applied"
            },
        }
    return out


def _report_exit_not_active() -> int:
    return _core.load("report").EXIT_NOT_ACTIVE


def _at_exit(rep: dict) -> None:
    """Record and print `big` usage counters and status at interpreter exit."""
    rec = STATE["record"]
    if rec is None:
        if STATE["trigger_fired"]:
            return
        _report.print_status(
            f"{_report.PREFIX} BIG EXIT: {TRIGGER} was not run in this process, so no optimizations were applied "
            "and no prediction ran here"
        )
        return
    v = rec.exit_gate(0, allow_partial=_allow())
    STATE["exit"] = v
    c = v["census"]
    _report.print_status(
        f"{_report.PREFIX} BIG EXIT mode={rec.mode_line()} units={c['n_units']} ok={c['n_ok']} "
        f"partial={c['n_partial']} per_lever={_json(c['per_lever'])} exit={v['exit_code']}"
    )
    line = rec.exit_line(_report.TAG, v)
    # Runs that lost only memory savings are warned about elsewhere.
    if line and not _scripts.STATE["as_stock"] and not _report.only_memory_lost(v, rep.get("n_gpu")):
        print(line, file=sys.stderr, flush=True)


def _json(o) -> str:
    import json

    return json.dumps(o, sort_keys=True, separators=(",", ":"))
