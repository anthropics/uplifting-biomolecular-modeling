"""Status lines for protenix_opt: activation, per-optimization state and exit counters."""

from __future__ import annotations

import atexit
import json
import os
import sys

from . import _core  # noqa: F401
from .registry import NOT_IN_ROW, STOCK_TRIATT
from opt_core import report as _core_report
from opt_core.mem import ngpu as _ngpu
from opt_core.report import gpu_label, join as _join, log_once  # noqa: F401

TAG = "protenix-opt"
PREFIX = "[protenix-opt]"  # Must match opt_core.report.prefix(TAG).

# Counters printed on the EXIT line.
TALLY_KEYS = (
    "blk_calls",
    "blk_calls_chunked",
    "blk_fallback",
    "blk2_tri_calls",
    "blk_att_k2b_calls",
    "blk_att_k2b_routed",
    "t1_fallback",
    "t2_calls",
    "zt_calls",
    "og_calls",
    "og_fallback",
    "portability_lines",
    "transition_core",  # Status record from the transition kernel dispatcher.
    "procuda",
)


def partial_phrase(rep: dict) -> str:
    """Return the note naming kernel optimizations unavailable on this GPU."""
    g = rep.get("gpu") or {}
    return (
        f"(partial on {g.get('name')}, compute capability {g.get('cc')}, kernel optimizations unavailable: "
        f"{', '.join(rep.get('levers_unavailable') or rep.get('levers_fallback') or [])})"
    )


def activation_line(rep: dict | None) -> str:
    """Return the one-line activation status for an activation report."""
    rep = rep or {}
    if rep.get("active"):
        if rep.get("partial"):
            return (
                f"{PREFIX} ACTIVE mode={rep.get('mode')} {ngpu_fields(rep)} {partial_phrase(rep)}{ablated_token(rep)}"
            )
        return (
            f"{PREFIX} ACTIVE mode={rep.get('mode')} {ngpu_fields(rep)} protenix={rep.get('protenix_version')} "
            f"gpu={gpu_label(rep.get('gpu'))} levers={_join(rep.get('levers_applied'))} "
            f"fallbacks={_join(rep.get('levers_fallback'))}{ablated_token(rep)}"
            + ("" if rep.get("reconciled") else " (optimizations enabled later are reported at the end of the run)")
        )
    reason = rep.get("reason") or "no reason given by protenix_opt.enable()"
    mode = rep.get("mode")
    if rep.get("dry_run") and rep.get("env") is not None:
        tg = rep.get("target_gpu")
        return (
            f"{PREFIX} DRY-RUN mode={mode} protenix={rep.get('protenix_version')} gpu={gpu_label(rep.get('gpu'))}"
            + (f" target_gpu={tg}" if tg else "")
            + f" levers={_join(rep.get('levers_applied'))} env_vars={len(rep.get('env') or {})}"
            + f" kernel_key={rep.get('kernel_key') or 'unknown'} prebuilt={rep.get('prebuilt') or 'none'}"
            + ablated_token(rep)
            + (f" {partial_phrase(rep)}" if rep.get("partial") else "")
            + (" notes=" + "; ".join(rep["notes"]) if rep.get("notes") else "")
        )
    return f"{PREFIX} NOT ACTIVE: {reason}" + (f" (mode={mode})" if mode else "")


def final_line(rep: dict) -> str:
    """Return the FINAL line with the state reconciled at the end of a run."""
    rc = rep.get("reconciled") or {}
    moves = rc.get("moves") or {}
    return (
        f"{PREFIX} FINAL mode={rep.get('mode')} {ngpu_fields(rep)} levers={_join(rep.get('levers_applied'))} "
        f"fallbacks={_join(rep.get('levers_fallback'))}{ablated_token(rep)} "
        f"partial={str(bool(rep.get('partial'))).lower()} reconciled_with={_join(rc.get('records'))}"
        + (" moves=" + ",".join(f"{k}:{v.replace(' ', '')}" for k, v in moves.items()) if moves else "")
        + templates_phrase(rep)
    )


def ablated_token(rep: dict | None) -> str:
    """Return ` ablated=<names>` for optimizations removed by MODEL_OPT_LEVERS_OFF, else ''."""
    names = list((rep or {}).get("levers_ablated") or [])
    return f" ablated={','.join(names)}" if names else ""


def ngpu_fields(rep: dict | None = None) -> str:
    """Return the `n_gpu=P sharding=<scheme>` fields."""
    rep = rep or {}
    n = int(rep.get("n_gpu") or RUN.get("n_gpu") or 1)
    return _ngpu.active_fields(n, rep.get("sharding") or RUN.get("sharding") or "rowpair")


RUN: dict = {"n_gpu": 1, "sharding": "rowpair"}  # Defaults for reports without `n_gpu` or `sharding`.


def templates_phrase(rep: dict) -> str:
    t = rep.get("templates") or {}
    if not t or not t.get("items"):
        return ""
    return (
        f" templ_items={t.get('items', 0)} templ_chains={t.get('chains_requested', 0)} templ_hits={t.get('hits', 0)} "
        f"templ_real={t.get('real', 0)} templ_dropped={t.get('dropped', 0)} "
        f"templ_all_dummy={t.get('all_dummy_items', 0)}"
    )


# Strategy ID of each optimization, used as `name=` on its status line.
STRATEGY_IDS = {
    "layernorm_fast": "LOCAL.layernorm_kernel",
    "cueq_tuned_tiles": "F2.cueq_tuned_tiles",
    "template_dedupe": "LOCAL.protenix_v2.template_dedupe",
    "t1_fused_transition": "LOCAL.fused_transition",
    "nomask": "F1.triatt_lean_exact",
    "blk2_block_path": "F1.triatt_lean_exact",
    "pwa_zcache": "LOCAL.protenix_v2.msa_pwa_zcache",
    "blk2_chunked_exact": "F7.chunked_eval",
    "deadskip": "LOCAL.deadskip",
    "lever_report": "LOCAL.protenix_v2.lever_report",
    "trimul_core_exact": "F2.fpf_trimul_exact",
    "trimul_core": "F2.fpf_trimul_fast",
    "stackgraph": "F3.cuda_graph_trunk",
    "sampler_graph": "F3.cuda_graph_sampler",
    "sampler_graph_cache_policy": "F3.graph_admission_policy",
    "sampler_prep": "LOCAL.protenix_v2.sampler_prep",
    "sampler_reach": "F3.graph_admission_policy",
    "sampler_fuse": "LOCAL.dit_fused_kernels",
    "fastln_prebuilt": "LOCAL.layernorm_kernel",
    "ln_core": "LOCAL.layernorm_kernel",
    "xl_policy": "F7.chunked_eval",
    "pad8": "F5.kernel_glue_gates",
    "glue_v2": "F5.kernel_glue_gates",
    "mk_pf": "LOCAL.protenix_v2.mk_pairformer",
    "guard_lift": "LOCAL.protenix_v2.guard_lift",
    "lazy_init": "F6.weights_residency_init",
    "blk2_chunked_k2b": "F1.flash_triatt",
    "k2b_flash_triattention": "F1.flash_triatt",
    "smalln_size_gate": "F5.kernel_glue_gates",
    "drop_bond_mask": "LOCAL.protenix_v2.drop_bond_mask",
    "cond_chunk": "F7.chunked_eval",
    "apb_bias_chunk": "F7.chunked_eval",
    "relp_lazy": "F7.chunked_eval",
    "msa_zfree": "F7.chunked_eval",
    "diffcache_free": "F7.chunked_eval",
    "cache_release": "LOCAL.protenix_v2.cache_release",
    "sampler_admit": "LOCAL.protenix_v2.sampler_admit",
    "pred_release": "LOCAL.protenix_v2.pred_release",
    "keep_pool": "LOCAL.protenix_v2.keep_pool",
    "summary_hostidx": "F6.host_sync_elimination",
    "dit_attn_exact": "LOCAL.protenix_v2.dit_attn_exact",
    "triatt_exact": "LOCAL.protenix_v2.triatt_exact",
    "templ_trimul_tmk3": "F2.fpf_trimul_exact",
    "templ_trimul_esm": "F2.fpf_trimul_fast",
    "templ_triatt_core": "F1.flash_triatt",
    "transition_core_exact": "LOCAL.fused_transition",
    "transition_core": "LOCAL.fused_transition",
    "triatt_prologue_cuda": "LOCAL.protenix_v2.triatt_prologue_cuda",
    "pf_attn": "LOCAL.protenix_v2.pf_attn",
    "opm_fused": "LOCAL.protenix_v2.opm_fused",
    "pwa_fused": "LOCAL.protenix_v2.pwa_fused",
    "cond_dedupe": "LOCAL.protenix_v2.cond_dedupe",
    "dit_fused": "LOCAL.protenix_v2.dit_fused",
    "dit_lowp": "F4.autocast_policy",
    "atom_fused": "LOCAL.protenix_v2.atom_fused",
    "atom_attn_exact": "LOCAL.protenix_v2.atom_attn_exact",
    "triattn_native": "F1.flash_triatt",
    "dit_attn": "F5.flash_attn_dense",
    "dit_attn_fp16": "F4.autocast_policy",
    "atom_attn": "F5.flash_attn_dense",
}
# (impl, origin) of each optimization. Origin `core` means opt_core.
IMPL = {
    "layernorm_fast": ("stock:protenix/model/layer_norm", "kit"),
    "cueq_tuned_tiles": ("forward/flashpairformer/levers_addon/extra_speedups/cueq_cache", "kit"),
    "template_dedupe": ("forward/flashpairformer/levers_addon/extra_speedups/ptx_addon_levers.py", "kit"),
    "t1_fused_transition": ("opt_core/kernels/fpf_transition", "core"),
    "nomask": ("forward/flashpairformer/src/ptx_trunk2_levers.py", "kit"),
    "blk2_block_path": ("opt_core/kernels/fpf_triatt_pro", "core"),
    "pwa_zcache": ("forward/flashpairformer/src/ptx_trunk2_levers.py", "kit"),
    "blk2_chunked_exact": ("forward/flashpairformer/src/ptx_trunk2_levers.py", "kit"),
    "deadskip": ("forward/flashpairformer/src/deadskip.py", "kit"),
    "lever_report": ("forward/flashpairformer/src/ptx_fpf_v02.py", "kit"),
    "trimul_core_exact": ("opt_core/kernels/trimul", "core"),
    "trimul_core": ("opt_core/kernels/trimul", "core"),
    "stackgraph": ("forward/flashpairformer/src/fpf_stackgraph", "kit"),
    "sampler_graph": ("forward/flashpairformer/src/fpf_clisampler", "kit"),
    "sampler_graph_cache_policy": ("forward/flashpairformer/src/infopt_graphs", "kit"),
    "sampler_prep": ("forward/flashpairformer/src/infopt_graphs", "kit"),
    "sampler_reach": ("forward/flashpairformer/src/infopt_graphs", "kit"),
    "sampler_fuse": ("forward/DIT_FUSE/tools/dit_fuse_patch.py", "kit"),
    "fastln_prebuilt": ("forward/flashpairformer/third_party/fastln_prebuilt", "kit"),
    "xl_policy": ("forward/flashpairformer/src/ptx_trunk2_levers.py", "kit"),
    "ln_core": ("opt_core.kernels.ln", "core"),
    "pad8": ("forward/flashpairformer/third_party/fpf_pad8exact", "kit"),
    "glue_v2": ("opt_core/kernels/fpf_glue_v2", "core"),
    "mk_pf": ("opt_core/kernels/fpf_mkpf", "core"),
    "guard_lift": ("protenix_opt/runner_hooks.py", "kit"),
    "lazy_init": ("forward/flashpairformer/src/ptx_lazy_init", "kit"),
    "blk2_chunked_k2b": ("opt_core/kernels/fpf_triatt_k2b", "core"),
    "k2b_flash_triattention": ("opt_core/kernels/fpf_triatt_k2b", "core"),
    "smalln_size_gate": ("forward/flashpairformer/third_party/fpf_smalln", "kit"),
    "drop_bond_mask": ("protenix_opt/big.py", "kit"),
    "cond_chunk": ("protenix_opt/big.py", "kit"),
    "apb_bias_chunk": ("protenix_opt/big.py", "kit"),
    "cache_release": ("opt_core.mem.allocator", "core"),
    "sampler_admit": ("forward/flashpairformer/src/fpf_clisampler/policy.py", "kit"),
    "pred_release": ("protenix_opt/pred_release.py", "kit"),
    "relp_lazy": ("protenix_opt/big.py", "kit"),
    "msa_zfree": ("protenix_opt/big.py", "kit"),
    "diffcache_free": ("protenix_opt/big.py", "kit"),
    "keep_pool": ("forward/flashpairformer/src/protenix_ptx_keep_pool.py", "kit"),
    "summary_hostidx": ("forward/flashpairformer/src/protenix_ptx_summary_host.py", "kit"),
    "triattn_native": ("opt_core.kernels.triattn", "core"),
    "dit_attn_exact": ("opt_core.kernels.apb", "core"),
    "triatt_exact": ("opt_core.kernels.triattn", "core"),
    "templ_trimul_tmk3": ("opt_core/kernels/trimul", "core"),
    "templ_trimul_esm": ("opt_core/kernels/trimul_esm_shapes", "core"),
    "templ_triatt_core": ("opt_core/kernels/triattn", "core"),
    "transition_core_exact": ("opt_core/kernels/transition", "core"),
    "transition_core": ("opt_core/kernels/transition", "core"),
    "triatt_prologue_cuda": ("forward/flashpairformer/third_party/protenix_fpf_triatt_procuda", "kit"),
    "pf_attn": ("opt_core.kernels.apb", "core"),
    "opm_fused": ("forward/flashpairformer/third_party/protenix_fpf_msa", "kit"),
    "pwa_fused": ("forward/flashpairformer/third_party/protenix_fpf_msa", "kit"),
    "cond_dedupe": ("forward/flashpairformer/third_party/protenix_fpf_ditfast", "kit"),
    "dit_fused": ("forward/flashpairformer/third_party/protenix_fpf_ditfast", "kit"),
    "dit_lowp": ("forward/flashpairformer/third_party/protenix_fpf_ditfast", "kit"),
    "atom_fused": ("forward/flashpairformer/third_party/protenix_fpf_ditfast", "kit"),
    "atom_attn_exact": ("opt_core.kernels.apb", "core"),
    "dit_attn": ("opt_core.kernels.apb", "core"),
    "dit_attn_fp16": ("opt_core.kernels.apb", "core"),
    "atom_attn": ("opt_core.kernels.apb", "core"),
}
# Must match the start of stack._classify's reason for an optimization turned off by its flag.
OFF_BY_FLAG = "off by flag"
ABLATED = "ablated"


def _token(v) -> str:
    """Return `v` with underscores for spaces."""
    return str(v).strip().replace(" ", "_")


def _evidence(name: str, rep: dict) -> list:
    """Return the key-value fields for an enabled optimization's status line."""
    if name == "sampler_fuse":
        from . import sampler_fuse

        return sampler_fuse.evidence()
    if name in ("cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact"):
        from . import sampler_levers

        return sampler_levers.evidence(name)
    if name in ("dit_attn", "dit_attn_fp16", "atom_attn", "pf_attn", "opm_fused", "pwa_fused"):
        from . import apb_levers

        return apb_levers.evidence(name)
    if name in TAIL_UNITS:
        return tail_evidence(name)
    if name == "triattn_native":
        return native_evidence()
    if name == "dit_attn_exact":
        return dit_attn_exact_evidence()
    if name == "triatt_exact":
        return triatt_exact_evidence(rep)
    if name in ("trimul_core", "trimul_core_exact"):
        return trimul_routes_evidence()
    if name in ("transition_core_exact", "transition_core"):
        return transition_core_evidence(rep)
    if name == "triatt_prologue_cuda":
        return procuda_evidence()
    if name == "ln_core":
        return ln_core_evidence()
    if name == "sampler_reach":
        return sampler_reach_evidence(rep)
    if name == "sampler_admit":
        return sampler_admit_evidence(rep)
    if name == "pred_release":
        from . import pred_release as _pr

        return _pr.evidence()
    if name == "sampler_prep":
        return sampler_prep_evidence(rep)
    rh = rep.get("runner_hooks") or {}
    if name == "guard_lift" and rh:
        return [("lift", int(bool(rh.get("lift")))), ("items", len(rh.get("items") or []))]
    from .modes import MEM_LEVERS

    if name in MEM_LEVERS and rep.get("big"):
        from . import big

        return big.evidence(name, rep["big"])
    return []


TAIL_UNITS = {
    "keep_pool": ("protenix_ptx_keep_pool", ("skipped_total", "passed_total", "errors")),
    "summary_hostidx": (
        "protenix_ptx_summary_host",
        ("calls", "samples", "delegated", "chains_max", "pairs", "d2h", "h2d", "errors"),
    ),
}


def tail_evidence(name: str) -> list:
    modname, keys = TAIL_UNITS[name]
    mod = sys.modules.get(modname)
    if mod is None or not hasattr(mod, "report"):
        return [("unit", "none")]
    try:
        r = dict(mod.report() or {})
    except Exception as e:  # noqa: BLE001
        return [("unit", "report_error"), ("error", _token(repr(e))[:80])]
    if not r.get("installed"):
        return [("unit", "none")]
    return [("installed", 1)] + [(k, int(r.get(k) or 0)) for k in keys]


PROCUDA_TALLY = ("cuda", "rm", "hm", "pad", "pass_shape", "pass_wx", "chk_eq", "chk_ne", "chk_defer", "chk_pending")


def ln_core_evidence() -> list:
    """Return `ln_core` status fields from the protenix_ptx_ln_core report()."""
    import sys as _sys

    m = _sys.modules.get("protenix_ptx_ln_core")
    r = m.report() if m is not None else {}
    if not r.get("installed"):
        return [("installed", 0)]
    rows = ",".join(f"{_tok(k)}:{v}" for k, v in sorted((r.get("rows") or {}).items())) or "none"
    unc = ",".join(sorted(r.get("uncovered") or {})) or "none"
    return [
        ("installed", int(bool(r.get("installed")))),
        ("word", r.get("word") or "none"),
        ("core", _token(r.get("opt_core") or "none")),
        ("calls", r.get("calls", 0)),
        ("served", r.get("core", 0)),
        ("rows", rows),
        ("byname", r.get("byname", 0)),
        ("byname_form", r.get("byname_form", 0)),
        ("byname_stock", r.get("byname_stock", 0)),
        ("byname_uncovered", r.get("byname_uncovered", 0)),
        ("byname_refused", r.get("byname_refused", 0)),
        ("classes", r.get("classes", 0)),
        ("uncovered", _token(unc)),
    ]


def procuda_evidence() -> list:
    """Return `triatt_prologue_cuda` status fields from the `procuda` counters in ptx_trunk2_levers."""
    mod = sys.modules.get("ptx_trunk2_levers")
    t = (getattr(mod, "_STATS", None) or {}).get("procuda") if mod is not None else None
    if not isinstance(t, dict):
        return [("tally", "none")]
    return [(k, int(t.get(k) or 0)) for k in PROCUDA_TALLY]


def transition_core_evidence(rep: dict | None) -> list:
    """Return `transition_core` status fields from the report, else from the live module."""
    r = None
    fpf = (rep or {}).get("fpf") if isinstance(rep, dict) else None
    if isinstance(fpf, dict):
        r = fpf.get("transition_core")
    if r is None:
        try:
            mod = sys.modules.get("ptx_transition_core")
            r = mod.report() if mod is not None else None
        except Exception as e:  # noqa: BLE001
            return [("unit", "report_error"), ("error", _token(repr(e))[:80])]
    if not isinstance(r, dict) or not r.get("installed"):
        return [("unit", "none")]
    rows = r.get("rows") if isinstance(r.get("rows"), dict) else {}
    why = r.get("module_reasons") if isinstance(r.get("module_reasons"), dict) else {}
    return [
        ("word", str(r.get("word"))),
        ("bind", "tier:%s" % r.get("word")),
        ("calls", int(r.get("calls") or 0)),
        ("served", int(r.get("served") or 0)),
        ("rows", _token(",".join(f"{k}:{v}" for k, v in sorted(rows.items()))) if rows else "none"),
        ("module", int(r.get("module") or 0)),
        ("module_reasons", _token(",".join(f"{k}:{v}" for k, v in sorted(why.items()))) if why else "none"),
        ("opt_core", _token(str(r.get("opt_core") or "?"))),
    ]


SAMPLER_PREP_STATS = (
    "key_shape_miss",
    "key_value_miss",
    "pool_chained",
    "pool_renewed",
    "poison_skipped",
    "rot_ring_waits",
)


def sampler_reach_evidence(rep: dict | None) -> list:
    """Return `sampler_reach` status fields from the clisampler record."""
    g = ((rep or {}).get("gates") or {}).get("clisampler") or {}
    if not g:
        return [("record", "none")]
    st = g.get("prep_stats") if isinstance(g.get("prep_stats"), dict) else {}
    word = str(g.get("reach") or "absent")
    pairs = [
        ("reach", "on" if word.startswith("on(") else _token(word)[:40]),
        ("floor", _token(word.split("floor=")[1].split(";")[0]) if "floor=" in word else "-"),
    ]
    pairs += [(k, int(st.get(k) or 0)) for k in ("reach_graph", "reach_hoist_eager", "reach_stock", "reach_released")]
    return pairs


def sampler_admit_evidence(rep: dict | None) -> list:
    """Return `sampler_admit` status fields from the clisampler policy summary."""
    g = ((rep or {}).get("gates") or {}).get("clisampler") or {}
    pol = g.get("policy") if isinstance(g.get("policy"), dict) else None
    if pol is None:
        return [("record", "none")]
    v = pol.get("verdicts") if isinstance(pol.get("verdicts"), dict) else {}
    model = pol.get("model") if isinstance(pol.get("model"), dict) else {}
    mod = sys.modules.get("fpf_clisampler.policy")
    # Keep the value one token, without spaces or '='.
    words = str(pol.get("words") or "-").replace("=", ":").replace(" ", ",")
    return [
        ("words", _token(words)[:60]),
        (
            "model",
            _token(str(pol.get("version") or getattr(mod, "POLICY_VERSION", None) or model.get("version") or "-")),
        ),
        ("graph", int(v.get("graph") or 0)),
        ("hoist_eager", int(v.get("hoist_eager") or 0)),
        ("stock", int(v.get("stock") or 0)),
        ("releases", int(pol.get("releases") or 0)),
        ("released_gib", _token(str(pol.get("released_gib") or 0))),
        ("misses", int(pol.get("admit_misses") or 0)),
    ]


def sampler_prep_evidence(rep: dict | None) -> list:
    """Return `sampler_prep` status fields from the clisampler end-of-run record."""
    g = ((rep or {}).get("gates") or {}).get("clisampler") or {}
    if "prep" not in g:
        return [("record", "none")]
    out = [("parts", str(g.get("prep") or "off").split(";")[0].strip()), ("poison", g.get("prep_poison") or "not-run")]
    st = g.get("prep_stats") if isinstance(g.get("prep_stats"), dict) else {}
    return out + [(k, int(st.get(k) or 0)) for k in SAMPLER_PREP_STATS]


def trimul_routes_evidence() -> list:
    """Return `trimul_core` status fields from the ptx_trimul_routes counters."""
    mod = sys.modules.get("ptx_trimul_routes")
    if mod is None:
        return [("tally", "none")]
    try:
        rep = mod.report()
    except Exception as e:  # noqa: BLE001
        return [("tally", "unreadable:" + _tok(repr(e))[:60])]
    c = rep.get("census") or {}
    fb = c.get("fallback") or {}
    fbt = (
        ",".join(f"{_tok(str(k))}:{int(v)}" for k, v in sorted(fb.items()))
        if isinstance(fb, dict) and fb
        else ("0" if isinstance(fb, dict) else _tok(str(fb)))
    )
    return [
        ("word", _tok(rep.get("word"))),
        ("bind", _tok(rep.get("bind"))),
        ("served", int(c.get("served") or 0)),
        ("fallback", fbt),
        ("passthrough", int(rep.get("passthrough") or 0)),
    ]


def _tok(x: str) -> str:
    return "".join(ch if ch not in " \t\n" else "_" for ch in x)


def lever_lines(rep: dict | None) -> list[str]:
    """Format one status line per registered optimization for an active report."""
    rep = rep or {}
    if not rep.get("active") or not rep.get("mode"):
        return []
    from .registry import LEVERS
    from .modes import MODES, big_levers

    mode = rep.get("mode")
    # Mode `big` derives its optimization list from `fast`.
    in_mode = set(big_levers() if mode == "big" else (MODES.get(mode) or []))
    on, fb = set(rep.get("levers_applied") or []), set(rep.get("levers_fallback") or [])
    nia, why = set(rep.get("levers_not_in_arm") or []), dict(rep.get("fallback_reasons") or {})
    abl = set(rep.get("levers_ablated") or [])
    subsumed = census_rebase(on)
    lines = []
    for name, lv in LEVERS.items():
        impl, origin = IMPL[name]
        reason, pairs = None, []
        if name in on:
            state, pairs = "on", _evidence(name, rep)
            pairs = (
                pairs
                + subsumption_pairs(name, pairs, subsumed)
                + ([("subsumes", ",".join(f"{l}:{c}" for l, c, _ in lv.subsumes))] if lv.subsumes else [])
            )
        elif name in fb:
            state, reason, pairs = (
                "skipped",
                "fallback",
                [("fallback_by", _token(why.get(name) or "no_reason_recorded"))],
            )
        elif name in nia:
            if str(why.get(name) or "").startswith(OFF_BY_FLAG):
                state, reason = "skipped", "off_by_flag"
            else:
                state, reason, pairs = "skipped", "not_in_arm", [("why", _token(why.get(name) or "no_reason_recorded"))]
        elif name in abl:
            state, reason = "off", ABLATED
        elif name in in_mode:  # Part of this mode, but missing from the report.
            state, reason = "skipped", "unaccounted"
        else:
            state, reason = "off", f"not_in_mode:{mode}"
        sid = STRATEGY_IDS[name]
        lines.append(
            _core_report.lever_line(
                TAG, sid, state, *pairs, reason=reason, impl=impl, origin=origin, strategy=sid, mode=mode, lever=name
            )
        )
    return lines


def native_state() -> dict:
    """Return ptx_native_core's report(), or {} if the module isn't loaded."""
    mod = sys.modules.get("ptx_native_core")
    if mod is None or not hasattr(mod, "report"):
        return {}
    try:
        return dict(mod.report())
    except Exception as e:  # noqa: BLE001
        return {"report_error": repr(e)}


def native_evidence() -> list:
    """Return `triattn_native` status fields, including call counts per kernel."""
    r = native_state()
    c = dict(r.get("counts") or {})
    kinds = ",".join(f"{k}:{n}" for k, n in sorted((r.get("refused_kinds") or {}).items())) or "none"
    sizes = ",".join(f"{k}:{n}" for k, n in (r.get("sizes") or {}).items()) or "none"
    rows = ",".join(f"{k}:{n}" for k, n in sorted((r.get("rows") or {}).items())) or "none"
    fbrows = ",".join(f"{k}:{n}" for k, n in sorted((r.get("fallback_rows") or {}).items())) or "none"
    forms = ",".join(f"{k}:{n}" for k, n in sorted((r.get("forms") or {}).items())) or "none"
    copies = ",".join(f"{k}:{n}" for k, n in sorted((r.get("pkg_fallbacks") or {}).items()) if n) or "none"
    return [
        ("installed", int(bool(r.get("installed")))),
        ("word", r.get("word") or "none"),
        ("prefer", "none"),
        ("bind", str(r.get("bind") or "none")),
        ("core", _token(str(r.get("opt_core") or "none"))),
        ("key", str(r.get("key") or "none").replace(" ", "")),
        ("native_pkg", str(r.get("native_pkg") or "none").replace(" ", "_")),
        ("min_tokens", 0),
        ("rows", rows),
        ("fallback_rows", fbrows),
        ("forms", forms),
        ("calls", int(c.get("calls") or 0)),
        ("native", int(c.get("native") or 0)),
        ("other_row", int(c.get("other_row") or 0)),
        ("refused", kinds),
        ("sizes", sizes),
        ("pkg_copies", copies),
    ]


def dit_attn_exact_evidence() -> list:
    """Return `dit_attn_exact` status fields from the apb_core report()."""
    mod = sys.modules.get("protenix_opt.apb_core")
    if mod is None or not hasattr(mod, "report"):
        return [("unit", "none")]
    try:
        r = dict(mod.report() or {})
    except Exception as e:  # noqa: BLE001
        return [("unit", "report_error"), ("error", _token(repr(e))[:80])]
    if not r.get("installed"):
        return [("unit", "none")]
    routes = dict(r.get("routes") or {})
    k = int(routes.pop("kernel", 0) or 0)
    lc = r.get("loadcheck") or {}
    pairs = [
        ("installed", 1),
        ("calls", int(r.get("calls") or 0)),
        ("kernel", k),
        ("other", int(sum(int(v or 0) for v in routes.values()))),
        (
            "loadcheck",
            (f"{lc.get('cases', 0)}cases" + ("-bit-equal" if lc.get("ok", lc.get("bit_equal", True)) else "-MISMATCH"))
            if lc
            else "none",
        ),
    ]
    if r.get("row"):
        pairs += [("row", _token(r["row"])), ("word", "exact")]
    return pairs


def triatt_exact_state(rep: dict | None = None) -> dict:
    """Return triatt_exact's record from the report, else from the live module."""
    fpf = (rep or {}).get("fpf") if isinstance(rep, dict) else None
    if isinstance(fpf, dict) and isinstance(fpf.get("triatt_exact"), dict):
        return dict(fpf["triatt_exact"])
    mod = sys.modules.get("fpf.triatt_exact")
    if mod is None or not hasattr(mod, "report"):
        return {}
    try:
        return dict(mod.report())
    except Exception as e:  # noqa: BLE001
        return {"report_error": repr(e)}


def triatt_exact_evidence(rep: dict | None = None) -> list:
    r = triatt_exact_state(rep)
    if "report_error" in r:
        return [("unit", "report_error"), ("error", _token(str(r["report_error"]))[:80])]
    if not r.get("installed"):
        return [("unit", "none")]
    m = r.get("member") if isinstance(r.get("member"), dict) else {}
    pairs_of = lambda d: ",".join(f"{k}:{n}" for k, n in sorted((d or {}).items())) or "none"
    select = ",".join(f"S{k}:{v}" for k, v in (r.get("select") or {}).items()) or "none"
    return [
        ("installed", 1),
        ("word", str(r.get("word") or "exact")),
        ("bind", str(r.get("bind") or "tier:exact")),
        ("sites", "+".join(r.get("sites") or []) or "none"),
        ("calls", int(r.get("calls") or 0)),
        ("provider", int(r.get("provider") or 0)),
        ("refused", _token(pairs_of(r.get("refused")))),
        ("passthrough", _token(pairs_of(r.get("passthrough")))),
        ("kernel", int(m.get("served") or 0)),
        ("kernel_refused", _token(pairs_of(m.get("refused")))),
        ("select", _token(select)),
        ("exact_stack", _token(str(r.get("exact_stack") or "none"))),
        ("opt_core", _token(str(r.get("opt_core") or "?"))),
    ]


def census_rebase(on) -> dict:
    """Return expected counters for optimizations with a call site taken over by an enabled one.

    Maps each such optimization to [(by, counter, expected), ...].
    """
    from .registry import LEVERS

    out: dict = {}
    for by in LEVERS:
        if by not in on:
            continue
        for lever, counter, expected in LEVERS[by].subsumes:
            out.setdefault(lever, []).append((by, counter, str(expected)))
    return out


def subsumption_pairs(name: str, pairs: list, subsumed: dict) -> list:
    """Return fields checking a subsumed optimization's counters against expected values."""
    rules = subsumed.get(name) or []
    if not rules:
        return []
    have = {k: v for k, v in pairs}
    out = [("subsumed_by", ",".join(f"{by}:{counter}(expected={exp})" for by, counter, exp in rules))]
    for by, counter, exp in rules:
        if counter in have:
            out.append((f"{counter}_expected", exp))
            out.append((f"{counter}_census", "ok" if str(have[counter]) == str(exp) else "rebased_mismatch"))
    return out


def log_lever_lines(rep: dict | None, stream=None) -> list[str]:
    return [_core_report.emit(line, stream) for line in lever_lines(rep)]


def warn_of_lost(rep: dict) -> None:
    if os.environ.get("PROTENIX_OPT_TP_ROUTE"):  # The multi-GPU launcher warns for all ranks.
        return
    from opt_core import lost

    why = rep.get("fallback_reasons") or {}
    # Skip `lever_report`, which only writes a log. stack.private_report_dir already logs why it is off.
    lost.go_on(
        PREFIX,
        rep.get("mode"),
        {name: why.get(name) for name in rep.get("levers_fallback") or () if name != "lever_report"},
    )


def partial_refusal_line(rep: dict, when: str) -> str:
    """Return the NOT ACTIVE line listing unavailable optimizations and the reasons."""
    why = rep.get("fallback_reasons") or {}
    fb = rep.get("levers_fallback") or rep.get("levers_unavailable") or []
    return (
        f"{PREFIX} NOT ACTIVE: some optimizations are unavailable ({when}): "
        + "; ".join(f"{n}: {why.get(n) or 'no reason recorded'}" for n in fb)
        + (
            ". The results may be wrong. Run it again, or use --mode off."
            if when.startswith("after the run")
            else ". Use --mode off to run the original Protenix."
        )
    )


def card_lever_set_line(rep: dict | None) -> str | None:
    """Format a line naming the mode's optimizations skipped on this GPU, or return None."""
    rep = rep or {}
    why = rep.get("fallback_reasons") or {}
    names = [
        n for n in (rep.get("levers_not_in_arm") or []) if str(why.get(n, "")).startswith((NOT_IN_ROW, STOCK_TRIATT))
    ]
    if not names or not (rep.get("active") or rep.get("dry_run")):
        return None
    return (
        f"{PREFIX} CARD LEVER SET kernel_key={rep.get('kernel_key') or 'unknown'}: optimizations not used on this GPU: "
        + "; ".join(f"{n} ({why[n]})" for n in names)
    )


def shortened(line: str) -> str:
    """Shorten non-partial ACTIVE lines unless MODEL_OPT_VERBOSE=1."""
    if os.environ.get("MODEL_OPT_VERBOSE") == "1" or not line.startswith(f"{PREFIX} ACTIVE ") or "(partial" in line:
        return line
    return line.partition(" sharding=")[0] + "".join(f" {word}" for word in line.split() if word.startswith("ablated="))


NEEDS_TESTED_TRITON = "they need Triton 3.7 to match the original Protenix's results, and another version is installed"
NEEDS_FUSED_NORM = (
    "LAYERNORM_TYPE was changed from its default, fast_layernorm, which they need to match the "
    "original Protenix's results"
)
SHOW_DRY_RUN = True  # Multi-GPU `pred` clears this unless MODEL_OPT_VERBOSE=1, as a real run follows.


def log_activation(rep: dict | None, stream=None) -> str:
    """Log the activation line once, and possibly a line naming optimizations skipped on this GPU."""
    fresh = not (rep or {}).get("logged")
    line = shortened(activation_line(rep))
    if SHOW_DRY_RUN or not line.startswith(f"{PREFIX} DRY-RUN ") or " ablated=" in line or " notes=" in line:
        line = log_once(rep, line, stream)
    reasons = (rep or {}).get("fallback_reasons") or {}
    if left_out := [name for name, why in reasons.items() if why in (NEEDS_FUSED_NORM, NEEDS_TESTED_TRITON)]:
        from opt_core import lost

        # Environment flags that force each optimization on.
        switches = {
            "mk_pf": "PTX_MK_PF",
            "triatt_prologue_cuda": "PTX_TRIATT_PROCUDA",
            "blockfuse_xl": "PTX_BLOCKFUSE_XL",
        }
        lost.go_on(
            PREFIX,
            rep["mode"],
            {
                name: reasons[left_out[0]]
                for name in [*left_out, "blockfuse_xl"]
                if os.environ.get(switches[name], "0") == "0"
            },
        )
    # PyTorch ignores PYTORCH_ALLOC_CONF when this is set.
    ours = ((rep or {}).get("env") or {}).get("PYTORCH_CUDA_ALLOC_CONF")
    applies = ours and "xl_policy" not in reasons and not rep.get("apply_failed")
    if fresh and applies and (os.environ.get("PYTORCH_ALLOC_CONF") or ours) != ours:
        print(
            f"{PREFIX} WARNING: this mode sets PYTORCH_CUDA_ALLOC_CONF={ours}, which overrides PYTORCH_ALLOC_CONF. "
            "To use your settings, put them in PYTORCH_CUDA_ALLOC_CONF.",
            file=sys.stderr,
            flush=True,
        )
    extra = card_lever_set_line(rep) if fresh else None
    if extra and ("no tuned configuration" in extra or os.environ.get("MODEL_OPT_VERBOSE") == "1"):
        print(extra, file=stream or sys.stderr, flush=True)
    return line


def _empty(v) -> bool:
    return v is None or v == [] or v == {} or v == ""


def read_lever_report(path: str | None, pid: int | None = None) -> dict | None:
    """Merge the report file's JSON lines for one pid, or for all pids if None.

    For each key the last non-empty value wins. Return None if no line matches.
    """
    if not path or not os.path.exists(path):
        return None
    merged: dict | None = None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                if pid is not None and rec.get("pid") != pid:
                    continue
                if merged is None:
                    merged = {"records": 0}
                merged["records"] += 1
                for k, v in rec.items():
                    if not _empty(v) or k not in merged:
                        merged[k] = v
    except OSError:
        return None
    return merged


def count_lines(path: str | None) -> int | None:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            return sum(1 for ln in fh if ln.strip())
    except OSError:
        return None


def tally_fields(rec: dict) -> list[str]:
    """Return the EXIT line's key=value fields from one report record."""
    out = [f"applied={_join(rec.get('applied'))}"]
    ds = rec.get("deadskip")
    if isinstance(ds, dict):
        out.append(f"deadskip={ds.get('n')}/{ds.get('n_expected')}")
    elif ds is not None:
        out.append(f"deadskip={ds}")
    for k in TALLY_KEYS:
        if k in rec:
            v = rec[k]
            out.append(f"{k}=" + (",".join(f"{a}:{b}" for a, b in v.items()) if isinstance(v, dict) else f"{v}"))
    v02 = rec.get("v02")
    if isinstance(v02, dict) and v02.get("applied"):
        out.append(f"v02={_join(v02.get('applied'))}")
    fpf = rec.get("fpf")
    if fpf:
        out.append(f"fpf_ops={fpf}")
    return out


def exit_tally_line(path: str | None, pid: int | None = None, memory_stats: dict | None = None) -> str:
    """Format the EXIT line from the report file, or else from memory_stats."""
    pid = os.getpid() if pid is None else pid
    rec = read_lever_report(path, pid=pid)
    if rec is not None:
        return f"{PREFIX} EXIT pid={pid} source=file report={path} " + " ".join(tally_fields(rec))
    n = count_lines(path)
    where = f"report={path or '<unset>'} lines_for_this_pid=0 lines_total={n if n is not None else 'file-missing'}"
    if memory_stats:
        return f"{PREFIX} EXIT pid={pid} source=memory {where} " + " ".join(tally_fields(memory_stats))
    return (
        f"{PREFIX} EXIT pid={pid} no counters: optimizations were not loaded in this process "
        f"(ptx_trunk2_levers not imported); {where}"
    )


def _memory_stats() -> dict | None:
    lev = sys.modules.get("ptx_trunk2_levers")
    stats = getattr(lev, "_STATS", None) if lev is not None else None
    if isinstance(stats, dict):
        out = dict(stats)
        v02 = sys.modules.get("ptx_fpf_v02")
        v02_stats = getattr(v02, "_STATS", None) if v02 is not None else None
        if isinstance(v02_stats, dict) and "v02" not in out:
            out["v02"] = dict(v02_stats)
        return out
    return None


# Under PROTENIX_OPT autoload, optimization states are recorded but don't change the exit code.
EXIT_GATE_ENV = "env-route-records"
_EXIT_GATE = {"value": EXIT_GATE_ENV}


def set_exit_gate(value: str) -> None:
    """Record which entry point, such as `cli`, decides the exit code."""
    _EXIT_GATE["value"] = value


def exit_gate() -> str:
    return _EXIT_GATE["value"]


def _activation_record() -> dict | None:
    """Return the reconciled activation report, trimmed for the report file."""
    try:
        from . import stack

        rep = stack.status()
        if rep and rep.get("active") and not rep.get("reconciled"):
            rep = stack.reconcile(rep, stack.late_records(os.environ.get("PTX_LEVER_REPORT"), os.getpid()))
    except Exception:
        return None
    if not rep or not rep.get("mode"):
        return None
    return {
        "mode": rep.get("mode"),
        "active": bool(rep.get("active")),
        "levers_applied": list(rep.get("levers_applied") or []),
        "levers_fallback": list(rep.get("levers_fallback") or []),
        "levers_not_in_arm": list(rep.get("levers_not_in_arm") or []),
        "partial": bool(rep.get("partial")),
        "fallback_reasons": dict(rep.get("fallback_reasons") or {}),
        "reconciled": rep.get("reconciled"),
        "gates": rep.get("gates"),
        "gate_overrides": rep.get("gate_overrides"),
        "exit_gate": exit_gate(),
        "package_version": rep.get("package_version"),
        "protenix_version": rep.get("protenix_version"),
        "gpu": rep.get("gpu"),
        **({"sampler_fuse": rep["sampler_fuse"]} if isinstance(rep.get("sampler_fuse"), dict) else {}),
        **({"apb_levers": rep["apb_levers"]} if isinstance(rep.get("apb_levers"), dict) else {}),
        **({"triattn_native": native_state()} if "ptx_native_core" in sys.modules else {}),
    }


def unit_record() -> dict | None:
    """Return this process's ptx_tp multi-GPU record, or None if ptx_tp.diffusion isn't loaded."""
    diff = sys.modules.get("ptx_tp.diffusion")
    unit = sys.modules.get("ptx_tp")
    if diff is None or unit is None:
        return None
    try:
        sd = (diff.report().get("modes") or {}).get("sample_diffusion")
        out = {
            "rank": os.environ.get("RANK"),
            "seams": unit.ledger() if hasattr(unit, "ledger") else None,
            "diffusion": None,
        }
        if isinstance(sd, dict):
            out["diffusion"] = {
                "mode": sd.get("mode"),
                "precision": "fp32" if sd.get("skip_amp") else "bf16",
                "skip_amp": bool(sd.get("skip_amp")),
                "N": sd.get("N"),
                "P": sd.get("P"),
                "N_sample": sd.get("N_sample"),
                "N_step": sd.get("N_step"),
            }
        return out
    except Exception as e:  # noqa: BLE001
        return {"rank": os.environ.get("RANK"), "error": f"{type(e).__name__}: {e}"[:160]}


def append_activation_record(path: str | None, pid: int | None = None) -> bool:
    """Append this process's activation record as one JSON line to the report file."""
    rec = _activation_record()
    if not path or rec is None:
        return False
    line = {"pid": os.getpid() if pid is None else pid, "protenix_opt": rec}
    unit = unit_record()
    if unit is not None:
        line["ptx_tp"] = unit
    try:
        with open(path, "a") as fh:
            fh.write(json.dumps(line, default=str) + "\n")
        return True
    except OSError:
        return False


def exit_line() -> str:
    """Build the end-of-run log lines and append the activation record to the report file."""
    path = os.environ.get("PTX_LEVER_REPORT")
    line = (
        exit_tally_line(path, pid=os.getpid(), memory_stats=_memory_stats()) + f" {ngpu_fields(_activation_record())}"
    )
    append_activation_record(path)
    if exit_gate() == EXIT_GATE_ENV:
        rec = _activation_record()
        if rec and rec.get("active"):
            warn_of_lost(rec)
            line = "\n".join([final_line(rec) + f" exit_gate={EXIT_GATE_ENV}"] + lever_lines(rec) + [line])
    return line


def _exit_quietly() -> None:
    """Append the activation record, printing the FINAL line only for a partial activation."""
    append_activation_record(os.environ.get("PTX_LEVER_REPORT"))
    if exit_gate() == EXIT_GATE_ENV and (rec := _activation_record()) and rec["active"] and rec["partial"]:
        print(final_line(rec), file=sys.stderr, flush=True)
        warn_of_lost(rec)


def register_exit_tally() -> bool:
    """Register the atexit hook, which prints the EXIT line if MODEL_OPT_VERBOSE=1.

    Call this before loading the optimizations, so their exit hooks run first (atexit is LIFO).
    """
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        return _core_report.register_exit_tally(TAG, exit_line)
    atexit.unregister(_exit_quietly)
    return bool(atexit.register(_exit_quietly))
