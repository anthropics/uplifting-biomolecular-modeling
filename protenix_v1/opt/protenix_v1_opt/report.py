"""Format the package's stderr log lines and decide the run's exit code."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from opt_core import lost as LOST
from opt_core import report as CORE
from opt_core.report import EXIT_FAIL, EXIT_NOT_ACTIVE, EXIT_OK, EXIT_USAGE  # noqa: F401

TAG = "protenix-v1-opt"
ABLATED = "ablated"  # Reason logged for optimizations disabled by MODEL_OPT_LEVERS_OFF.

# Strategy IDs shown in optimization status lines, by optimization name.
STRATEGY_IDS = {
    "exact": "F2.fpf_trimul_exact",
    "fast": "F2.fpf_trimul_fast",
    "gblock": "F1.triatt_lean_exact",  # Fused triangle-attention block around the cuEquivariance core.
    "gflash": "F1.flash_triatt",  # Fused triangle-attention block with a flash attention core.
    "tricuda": "F1.flash_triatt",
    "triexact": "F1.flash_triatt",
    "xtr": "LOCAL.fused_transition",  # Fused pair transition on upstream's LayerNorm output.
    "ttr": "LOCAL.fused_transition",  # Fused LayerNorm and SwiGLU transition.
    "sg": "F3.cuda_graph_sampler",  # CUDA-graphed diffusion denoiser step.
    "hoist": "LOCAL.step_invariant_hoist",  # Hoist the DiT pair bias out of the sampler loop.
    "summary_hostidx": "F6.host_sync_elimination",
    "ditattn": "F5.flash_attn_dense",
    "ditattnfp16": "F4.autocast_policy",
    "atomattn": "F5.flash_attn_dense",
    "dit_attn_exact": "LOCAL.protenix_v1.dit_attn_exact",
    "template_dedupe": "LOCAL.protenix_v1.template_dedupe",
    "tmpl_triatt": "LOCAL.protenix_v1.tmpl_triatt",
    "tmpl_xtr": "LOCAL.protenix_v1.tmpl_xtr",
    "tmpl_pairfused": "LOCAL.protenix_v1.tmpl_pairfused",
    "tmpl_trimul": "LOCAL.protenix_v1.tmpl_trimul",
    "tmpl_trimul_exact": "LOCAL.protenix_v1.tmpl_trimul_exact",
    "sampler_prep": "LOCAL.protenix_v1.sampler_prep",
    "lazy_init": "F6.weights_residency_init",  # Skip the unused random init at model construction.
    "keep_pool": "LOCAL.protenix_v1.keep_pool",  # Skip upstream's empty_cache calls inside the forward pass.
    "memory": "F7.chunked_eval",
    "det": "F4.det_recipe",
    "pfattn": "LOCAL.protenix_v1.pfattn",
    "opm_fused": "LOCAL.protenix_v1.opm_fused",
    "pwa_fused": "LOCAL.protenix_v1.pwa_fused",
    "cond_dedupe": "LOCAL.protenix_v1.cond_dedupe",
    "dit_fused": "LOCAL.protenix_v1.dit_fused",
    "dit_lowp": "F4.autocast_policy",
    "atom_fused": "LOCAL.protenix_v1.atom_fused",
    "atom_attn_exact": "LOCAL.protenix_v1.atom_attn_exact",
}
PREFIX = CORE.prefix(TAG)
ALLOW_PARTIAL_FLAG = "--allow-partial"

PARTIAL_EXIT_REASON_FMT = CORE.PARTIAL_REFUSED.split(" NOT ACTIVE: ", 1)[1]
PARTIAL_ALLOWED_FMT = CORE.PARTIAL_ALLOWED
PARTIAL_DETAIL_FMT = "{levers}: {reason}"


def gpu_label(gpu) -> str:
    """Return the `gpu='<name>' sm=<cc>` token pair."""
    if not gpu or "name" not in gpu:
        return "gpu=none"
    return f"gpu={gpu['name']!r} sm={gpu['sm']}"


def armed_line(rep: dict) -> str:
    return (
        f"{PREFIX} ARMED mode={rep.get('mode')} arm={rep.get('arm')} line={rep.get('line')} "
        f"tier={rep.get('tier')} det={int(bool(rep.get('det')))} protenix={rep.get('protenix_version')} "
        f"{gpu_label(rep.get('gpu'))} package={rep.get('package_version')}{ablated_token(rep)}{capped_token(rep)} "
        "(the levers apply when the stock runner is built)"
    )


def capped_token(rep: dict) -> str:
    """Return ` capped=<names>@<cap>` for optimizations disabled by the sampler graph's token cap."""
    capped = rep.get("levers_capped") or ()
    if not capped:
        return ""
    return f" capped={','.join(capped)}@{(rep.get('graph_cap') or {}).get('cap')}"


def ablated_token(rep: dict) -> str:
    """Return ` ablated=<names>` for optimizations disabled by MODEL_OPT_LEVERS_OFF."""
    from . import ablation as A

    return A.token(rep.get("levers_ablated") or ())


def kernels_line(rep: dict) -> str:
    """Return the KERNELS line listing the resolved path of each kernel."""
    routed = (rep.get("kernels") or {}).get("routed") or {}
    from opt_core import __version__ as core_version

    return (
        f"{PREFIX} KERNELS "
        + " ".join(f"{name}={v['resolved']}" for name, v in routed.items())
        + f" (opt_core {core_version})"
    )


def activation_line(rep: dict) -> str:
    cfg = rep.get("cfg") or {}
    on = ",".join(k for k, v in cfg.items() if v is True)
    lv = rep.get("levers") or {}
    smp = lv.get("sampler") or {}
    partial = ",".join(rep.get("partial") or []) or "-"
    return (
        f"{PREFIX} ACTIVE mode={rep.get('mode')} arm={rep.get('arm')} trimul={cfg.get('trimul')} levers={on or '-'} "
        f"sampler_graphs={smp.get('graphs')} hoist={smp.get('hoist_installed')} "
        f"fastln={(smp.get('fastln') or {}).get('how')} det={int(bool(rep.get('det')))} partial={partial} "
        f"{ngpu_fields(rep)} {gpu_label(rep.get('gpu'))}{smalln_token(rep)}{ablated_token(rep)}{capped_token(rep)}"
    )


def smalln_token(rep: dict) -> str:
    """Format flash triangle attention's minimum token count for the ACTIVE line."""
    floor = (rep.get("triattn_floor") or {}).get("exported")
    if not isinstance(floor, int) or not (rep.get("cfg") or {}).get("gflash"):
        return ""
    return f" smalln=gflash:cueq_core(N<{floor})"


def ngpu_fields(rep_or_p) -> str:
    """Return the `n_gpu=P sharding=...` tokens from a report dict or GPU count."""
    from . import ngpu

    p = rep_or_p.get("n_gpu", 1) if isinstance(rep_or_p, dict) else rep_or_p
    return ngpu.fields(p if p is not None else 1)


def exit_line(mode: str, rc, n_gpu=1) -> str:
    return f"{PREFIX} EXIT mode={mode} rc={rc} {ngpu_fields(n_gpu)}"


def log_armed(rep: dict, stream=None) -> str:
    return log(armed_line(rep), stream)


def log_activation(rep: dict, stream=None) -> str:
    return log(activation_line(rep), stream)


def log_kernels(rep: dict, stream=None) -> str:
    return log(kernels_line(rep), stream)


def memory_line(rep: dict) -> str:
    """Return the MEMORY line listing settings that `big` mode changed."""
    m = rep.get("memory") or {}
    parts = " ".join(f"{k}={v!r}(was {m.get('replaced', {}).get(k)!r})" for k, v in (m.get("applied") or {}).items())
    return f"{PREFIX} MEMORY mode={rep.get('mode')} {parts}"


def log_memory(rep: dict, stream=None) -> str:
    return log(memory_line(rep), stream)


def floor_line(evidence: Dict[str, dict]) -> Optional[str]:
    """Return a log line on flash triangle attention's minimum token count, or None."""
    g = evidence.get("gflash") or {}
    f = g.get("floor")
    if not f:
        return None
    return (
        f"{PREFIX} FLOOR gflash min_tokens={f['min_tokens']} items_atleast={f['items_atleast']} "
        f"items_below={f['items_below']}"
        f"{' items_unsized=' + str(f['items_unsized']) if f.get('items_unsized') else ''} "
        f"served={int(g.get('served') or 0)} state={f['state']}"
    )


def floor_note(evidence: Dict[str, dict]) -> Optional[str]:
    """Return a NOTE line when every item is below flash triangle attention's minimum size."""
    f = (evidence.get("gflash") or {}).get("floor")
    if not f or f.get("state") != "floor-off":
        return None
    return note_line(
        f"All inputs are too small for gflash (N_token < {f['min_tokens']}, items_below={f['items_below']}), so "
        "cuEquivariance attention was used instead. This is expected and does not count as a partial activation."
    )


def log_floor(v: dict, stream=None) -> Optional[str]:
    line = floor_line(v.get("evidence") or {})
    if not line:
        return None
    out = log(line, stream)
    note = floor_note(v.get("evidence") or {})
    if note:
        log(note, stream)
    return out


def lever_impl(lever: str) -> Tuple[str, str]:
    """Return an optimization's source path and origin (`core` or `kit`)."""
    own = {"memory": ("infer_setting", "kit"), "det": ("det.py", "kit")}
    if lever in own:
        return own[lever]
    from . import modes as M

    entry = (getattr(M, "LEVERS", {}) or {}).get(lever) or {}
    head = re.split(r"[\s,(]", str(entry.get("file") or "unknown").strip(), 1)[0].rstrip("/") or "unknown"
    return head, ("core" if head.startswith("opt_core") else "kit")


def _token(v) -> str:
    return re.sub(r"\s+", "_", str(v))


def lever_line(lever: str, state: str, reason: Optional[str] = None, **facts) -> str:
    """Format one optimization's status log line in the opt_core format."""
    impl, origin = lever_impl(lever)
    sid = STRATEGY_IDS.get(lever, lever)
    pairs = [(k, _token(CORE.kv(("x", v)).split("=", 1)[1])) for k, v in facts.items()] + [("lever", lever)]
    return CORE.lever_line(
        TAG, sid, state, *pairs, reason=(_token(reason) if reason else None), impl=impl, origin=origin, strategy=sid
    )


def _counter_facts(e: dict) -> dict:
    """Convert an optimization's counters into status line fields."""
    f = {"served": int(e.get("served") or 0)}
    for k in ("fallback", "gated", "retried"):
        d = e.get(k) or {}
        if d:
            f[k] = sum(int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 1 for v in d.values())
            f[k + "_by"] = d
    if e.get("floor"):
        f["min_tokens"] = e["floor"]["min_tokens"]
        f["floor"] = e["floor"]["state"]
    if e.get("rows"):
        if "min_rows" in e["rows"]:
            f["min_rows"] = e["rows"]["min_rows"]
            f["max_rows"] = e["rows"]["max_rows"]
        f["range"] = e["rows"]["state"]
        if e["rows"].get("why"):
            f["range_why"] = e["rows"]["why"]
    if (e.get("gate") or {}).get("state") == "gate-off":
        f["gate"] = e["gate"]["word"]
        f["n"] = e["gate"]["n_max"]
    if (e.get("ceiling") or {}).get("state") == "ceiling-off":
        f["ceiling"] = e["ceiling"]["tokens"]
        f["n"] = e["ceiling"]["n_min"]
    for k in ("construct_s", "patched", "recheck", "parts", "poison", "cell", "named"):
        if e.get(k) is not None:
            f[k] = e[k]
    if (e.get("card") or {}).get("state") == "card-off":
        f["card"] = e["card"]["why"]
    if e.get("subsumed_by"):
        f["subsumed_by"] = e["subsumed_by"]
    if (e.get("aside") or {}).get("state") == "aside" and not e.get("row") and "aside" not in f:
        f["aside"] = e["aside"]["word"]
    for k, v in sorted((e.get("wfacts") or {}).items()):
        f[k] = v
    if e.get("row"):
        f["row"] = e["row"]
        if e.get("served_by"):
            f["served_by"] = ",".join(f"{k}:{v}" for k, v in e["served_by"].items())
        if e.get("host"):
            f["host"] = e["host"]
        if e.get("aside"):
            f["aside"] = e["aside"]["word"]
        for fact in e.get("facts") or ():
            k, _, v = str(fact).partition("=")
            if k and v:
                f[k] = v
        if e.get("selections"):
            f["selections"] = ";".join(str(x) for x in e["selections"])
    else:
        for fact in e.get("facts") or ():
            k, _, v = str(fact).partition("=")
            if k and v and k not in f:
                f[k] = v
        if e.get("selections") and "selections" not in f:
            f["selections"] = ";".join(str(x) for x in e["selections"])
    if e.get("degraded"):
        f["degraded"] = sorted(e["degraded"])
    return f


def lever_lines(evidence: Dict[str, dict], rep: Optional[dict] = None) -> List[str]:
    """Return one status line per optimization after a run."""
    rep = rep or {}
    mode = rep.get("mode")
    ablated = tuple(rep.get("levers_ablated") or ())
    capped = tuple(rep.get("levers_capped") or ())
    gc = rep.get("graph_cap") or {}
    out = []
    for lv, e in evidence.items():
        facts = _counter_facts(e)
        by_design = (e.get("floor") or {}).get("state") == "floor-off" or (e.get("rows") or {}).get(
            "state"
        ) == "range-off"
        if e.get("fallback"):
            out.append(lever_line(lv, "skipped", reason="fallback", **facts))
        elif not e.get("served") and (e.get("gate") or {}).get("state") == "gate-off":
            out.append(lever_line(lv, "skipped", reason="below_gate", **facts))
        elif not e.get("served") and (e.get("ceiling") or {}).get("state") == "ceiling-off":
            out.append(lever_line(lv, "skipped", reason="above_ceiling", **facts))
        elif not e.get("served") and (e.get("card") or {}).get("state") == "card-off":
            out.append(lever_line(lv, "skipped", reason="card_off", **facts))
        elif not e.get("served") and (e.get("knob") or {}).get("state") == "knob-off":
            out.append(lever_line(lv, "skipped", reason="stock_knob:" + e["knob"]["flag"], **facts))
        elif not e.get("served") and (e.get("aside") or {}).get("state") == "aside":
            out.append(lever_line(lv, "skipped", reason="aside", **facts))
        elif not e.get("served") and not by_design:
            out.append(lever_line(lv, "skipped", reason="served0", **facts))
        else:
            out.append(lever_line(lv, "on", **facts))
    composed = set(evidence)
    for lv in (
        "exact", "fast", "gblock", "gflash", "triexact", "tricuda", "xtr", "ttr", "sg", "hoist", "keep_pool",
        "summary_hostidx", "dit_attn_exact", "ditattn", "ditattnfp16", "atomattn", "lazy_init", "template_dedupe",
        "tmpl_triatt", "tmpl_trimul", "tmpl_xtr", "tmpl_pairfused", "pfattn", "opm_fused", "pwa_fused", "sampler_prep",
        "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact", "tmpl_trimul_exact",
    ):
        if lv in ablated:
            out.append(lever_line(lv, "off", reason=ABLATED))
        elif lv in capped:
            from . import modes as _M

            out.append(
                lever_line(
                    lv,
                    "skipped",
                    reason=_M.CAP_REASON,
                    served=0,
                    gated_by=f"graph_cap:{gc.get('cap')}",
                    n=gc.get("n_token"),
                )
            )
        elif lv not in composed and not (lv in ("exact", "fast") and composed & {"exact", "fast"}):
            out.append(lever_line(lv, "off", reason=f"not_in_mode:{mode}"))
    from . import big as B

    out += B.lever_rows(mode, ablated=ablated)
    mem = rep.get("memory")
    if "chunk_pair" in ablated:  # The memory preset belongs to `chunk_pair` and is disabled along with it.
        out.append(lever_line("memory", "off", reason=ABLATED))
    else:
        out.append(
            lever_line("memory", "on", **{k.rsplit(".", 1)[-1]: v for k, v in (mem.get("applied") or {}).items()})
            if mem
            else lever_line("memory", "off", reason=f"not_in_mode:{mode}")
        )
    dr = rep.get("det_report")
    out.append(
        lever_line(
            "det",
            "on",
            det=1,
            det_scatter=int(bool(dr.get("det_scatter_active"))),
            warn_only=int(bool(dr.get("warn_only"))),
        )
        if dr
        else lever_line("det", "off", reason="det0")
    )
    return out


def log_levers(v: dict, rep: Optional[dict] = None, stream=None) -> Optional[List[str]]:
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        return [log(line, stream) for line in lever_lines(v.get("evidence") or {}, rep)]
    for line in lever_lines(v.get("evidence") or {}, rep):
        if CORE.is_shown(line) and "reason=card_off" not in line:
            log(line, stream)
    for key, why in (
        ("card", "have no kernel for this GPU or PyTorch version"),
        ("knob", "do not apply with your --dtype, --triatt_kernel or --trimul_kernel"),
    ):
        unused = [
            name
            for name, e in (v.get("evidence") or {}).items()
            if isinstance(e, dict) and e.get(key) and not e.get("served")
        ]
        if unused:
            log(note_line(f"These optimizations {why}: {', '.join(unused)}"), stream)


def degraded_lines(evidence: Dict[str, dict]) -> List[str]:
    """Return DEGRADED lines for optimizations that ran on a slower path with identical numerics."""
    out = []
    for lv, e in evidence.items():
        for path, d in (e.get("degraded") or {}).items():
            extra = " ".join(f"{k}={v}" for k, v in d.items() if k not in ("state", "why"))
            out.append(
                f"{PREFIX} DEGRADED {lv} {path}={d.get('state')} why={d.get('why')!r}" + (f" {extra}" if extra else "")
            )
    return out


def log_degraded(v: dict, stream=None) -> List[str]:
    return [log(line, stream) for line in degraded_lines(v.get("evidence") or {})]


def log_exit_lines(v: dict, rep: Optional[dict] = None, stream=None) -> None:
    """Log the end-of-run summary."""
    log_verdict(v, stream)
    log_floor(v, stream)
    log_degraded(v, stream)
    log_levers(v, rep, stream)
    if v.get("allow_partial") or not v.get("lost"):  # Otherwise, the `big` mode exit line would announce exit code 3.
        log_big_exit(stream)
    log_rowpair(stream)
    log_templates(stream)
    log_items((rep or {}).get("items_census"), stream)
    # After a failure, skip these so the last lines report it.
    if not v.get("items_failed") and v.get("exit_code") != EXIT_NOT_ACTIVE and (rep or {}).get("items"):
        LOST.repeat()
    if not v.get("items_failed"):
        log_lost((rep or {}).get("mode"), v.get("evidence") or {}, v.get("lost"))


def log_big_exit(stream=None) -> List[str]:
    """Print the `big` mode partial-activation line, if any."""
    from . import big as B

    return [log(line, stream) for line in B.exit_lines()]


def log_rowpair(stream=None) -> str:
    """Return the row-sharded pair stack's status line, printed only in verbose mode."""
    from . import rowpair

    line = rowpair.lever_line()
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(line, stream)
    rowpair.emit_kernel_lines()
    return line


def item_failed_line(rec: dict) -> str:
    return (
        f"{PREFIX} ITEM event=failed item={_token(rec.get('item') or '?')} N_token={_token(rec.get('N_token'))} "
        f"error={_token(rec.get('failed'))}"
    )


def items_line(census: dict) -> str:
    c = census or {}
    return (
        f"{PREFIX} ITEMS total={c.get('total', 0)} ok={c.get('ok', 0)} failed={c.get('failed', 0)} "
        f"open={c.get('open', 0)} failed_items={_token(','.join(c.get('failed_items') or []) or '-')}"
    )


def items_exit_code(rc: int, census: dict) -> int:
    """Return EXIT_FAIL if `rc` is 0 but an item failed or did not finish."""
    c = census or {}
    if rc == EXIT_OK and (c.get("failed", 0) or c.get("open", 0)):
        return EXIT_FAIL
    return rc


def log_items(census: dict, stream=None) -> str:
    if (census or {}).get("failed") or (census or {}).get("open") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        return log(items_line(census), stream)


def template_exit_line() -> str:
    from . import templates as T

    return f"{PREFIX} TEMPLATE event=exit " + " ".join(f"{k}={_token(v)}" for k, v in T.exit_fields().items())


def log_templates(stream=None) -> str:
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        return log(template_exit_line(), stream)


def note_line(text: str) -> str:
    return f"{PREFIX} NOTE {text}"


def not_active_line(reason: str) -> str:
    return CORE.not_active_line(TAG, reason)


def partial_detail(partial: List[str], reason: Optional[str]) -> str:
    return PARTIAL_DETAIL_FMT.format(levers=",".join(partial) or "-", reason=reason or "no reason recorded")


def partial_exit_reason(partial: List[str], reason: Optional[str]) -> str:
    """Return the NOT ACTIVE reason for a partial activation."""
    return PARTIAL_EXIT_REASON_FMT.format(detail=partial_detail(partial, reason))


def partial_exit_line(partial: List[str], reason: Optional[str]) -> str:
    return not_active_line(partial_exit_reason(partial, reason))


def partial_allowed_line(partial: List[str], reason: Optional[str]) -> str:
    return PARTIAL_ALLOWED_FMT.format(prefix=PREFIX, detail=partial_detail(partial, reason))


def log(line: str, stream=None) -> str:
    return CORE.log_once(None, line, stream)


def _split(
    counts: Dict[str, int], served_keys: Tuple[str, ...], fallback_keys: Tuple[str, ...]
) -> Tuple[int, dict, dict]:
    served = sum(v for k, v in counts.items() if k.startswith(served_keys))
    fallback = {k: v for k, v in counts.items() if k.startswith(fallback_keys) and v}
    gated = {k: v for k, v in counts.items() if k.startswith("stock:") and k not in fallback and v}
    return served, gated, fallback


def floor_state(served: int, min_tokens: Optional[int], items_: Optional[list]) -> Optional[dict]:
    """Compare the flash triangle-attention minimum token count with the run's item sizes."""
    if min_tokens is None:
        return None
    sizes = [it.get("N_token") for it in (items_ or [])]
    atleast = sum(1 for n in sizes if isinstance(n, int) and n >= min_tokens)
    below = sum(1 for n in sizes if isinstance(n, int) and n < min_tokens)
    unsized = len(sizes) - atleast - below
    state = "served" if served else ("floor-off" if below and not atleast and not unsized else "partial")
    return {
        "min_tokens": int(min_tokens),
        "items_atleast": atleast,
        "items_below": below,
        "items_unsized": unsized,
        "state": state,
    }


def gate_state(served: int, gate: Optional[dict], items_: Optional[list]) -> Optional[dict]:
    """Compare an optimization's lower size limit with the run's item sizes."""
    if not gate or not isinstance(gate.get("tokens"), int):
        return None
    t = int(gate["tokens"])
    sizes = [it.get("N_token") for it in (items_ or [])]
    above = sum(1 for n in sizes if isinstance(n, int) and n > t)
    atmost = sum(1 for n in sizes if isinstance(n, int) and n <= t)
    unsized = len(sizes) - above - atmost
    n_max = max((n for n in sizes if isinstance(n, int)), default=None)
    state = "served" if served else ("gate-off" if atmost and not above and not unsized else "partial")
    return {
        "word": gate["word"],
        "tokens": t,
        "items_above": above,
        "items_atmost": atmost,
        "items_unsized": unsized,
        "n_max": n_max,
        "state": state,
    }


def _kit_gates(levers: dict) -> Dict[str, dict]:
    """Return per-operation size limits, as token counts."""
    g = levers.get("gates") if isinstance(levers.get("gates"), dict) else {}
    out: Dict[str, dict] = {}
    if isinstance(g.get("trimul_tokens"), int):
        out["trimul"] = {"word": f"n<={g['trimul_tokens']}", "tokens": int(g["trimul_tokens"])}
    if isinstance(g.get("transition_rows"), int) and g["transition_rows"] > 0:
        import math

        # Largest N with N*N < rows is isqrt(rows - 1).
        out["transition"] = {
            "word": f"rows<{g['transition_rows']}",
            "tokens": math.isqrt(int(g["transition_rows"]) - 1),
        }
    if isinstance(g.get("triattn_gate_tokens"), int) and g["triattn_gate_tokens"] > 0:
        # At or below this size, upstream uses its own torch path.
        out["triattn"] = {"word": f"n<={g['triattn_gate_tokens']}", "tokens": int(g["triattn_gate_tokens"])}
    if isinstance(g.get("triattn_ceiling_tokens"), int) and g["triattn_ceiling_tokens"] > 0:
        # Above this size, attention falls back to upstream's chunked implementation.
        out["triattn_ceiling"] = {
            "word": f"n>{g['triattn_ceiling_tokens']}",
            "tokens": int(g["triattn_ceiling_tokens"]),
        }
    return out


def ceiling_state(served: int, ceiling: Optional[dict], items_: Optional[list]) -> Optional[dict]:
    """Compare the triangle-attention token ceiling with the run's item sizes."""
    if not ceiling or not isinstance(ceiling.get("tokens"), int):
        return None
    t = int(ceiling["tokens"])
    sizes = [it.get("N_token") for it in (items_ or [])]
    above = sum(1 for n in sizes if isinstance(n, int) and n > t)
    atmost = sum(1 for n in sizes if isinstance(n, int) and n <= t)
    unsized = len(sizes) - above - atmost
    n_min = min((n for n in sizes if isinstance(n, int)), default=None)
    state = "served" if served else ("ceiling-off" if above and not atmost and not unsized else "partial")
    return {
        "word": ceiling["word"],
        "tokens": t,
        "items_above": above,
        "items_atmost": atmost,
        "items_unsized": unsized,
        "n_min": n_min,
        "state": state,
    }


def _card_rows(levers: dict, lever: str) -> Optional[dict]:
    """Return the range of row counts `lever` supports on this GPU, or None."""
    cr = levers.get("card_rows") if isinstance(levers.get("card_rows"), dict) else {}
    r = cr.get(lever)
    return r if isinstance(r, dict) and "min_rows" in r else None


def range_state(served: int, counts: Dict[str, int], rows: Optional[dict]) -> Optional[dict]:
    """Summarize calls that fell outside the supported range of row counts."""
    if not rows or "min_rows" not in rows:
        return None
    below = int(counts.get(rows.get("below") or "", 0) or 0)
    above = int(counts.get(rows.get("above") or "", 0) or 0)
    state = "served" if served else ("range-off" if (below or above) else "partial")
    return {
        "min_rows": int(rows["min_rows"]),
        "max_rows": int(rows["max_rows"]),
        "calls_below": below,
        "calls_above": above,
        "state": state,
    }


# Maps each triangle-attention backend to (default mode, fused block that calls it).
CORE_HOSTS = {"tricuda": ("fast", "gflash"), "triexact": ("exact", "gblock")}


def core_evidence(lever: str, acct: Optional[dict]) -> dict:
    """Summarize call counts for the `tricuda` or `triexact` triangle-attention backend."""
    tier, host = CORE_HOSTS[lever]
    acct = acct if isinstance(acct, dict) else {}
    counts = acct.get("counts") if isinstance(acct.get("counts"), dict) else {}
    cfg = acct.get("cfg") if isinstance(acct.get("cfg"), dict) else {}
    c = counts.get("core:" + lever) if isinstance(counts.get("core:" + lever), dict) else {}
    # Keys without a colon are kernel names with their call counts.
    by = {k: int(v) for k, v in c.items() if ":" not in k and isinstance(v, int) and not isinstance(v, bool) and v}
    served = int(sum(by.values()))
    fallback = {k: v for k, v in c.items() if k.startswith("error:") and v}
    gated = {k: v for k, v in c.items() if ":" in k and not k.startswith("error:") and v}
    sels = (
        sorted((counts.get("coresel:" + lever) or {}).keys())
        if isinstance(counts.get("coresel:" + lever), dict)
        else []
    )
    facts = (
        sorted((counts.get("corefact:" + lever) or {}).keys())
        if isinstance(counts.get("corefact:" + lever), dict)
        else []
    )
    for fct in facts:
        k, _, v = str(fct).partition("=")
        if k == "tier" and v:
            tier = v
    facts = [f for f in facts if not str(f).startswith("tier=")]
    mem = counts.get("coremember:" + lever) if isinstance(counts.get("coremember:" + lever), dict) else {}
    if mem:
        facts.append("member=%d/%d" % (int(mem.get("served") or 0), int(mem.get("calls") or 0)))
        ref = {str(k).split(":", 1)[1]: int(v) for k, v in mem.items() if str(k).startswith("refused:") and v}
        if ref:
            facts.append(
                "member_refused=" + ",".join("%s:%d" % kv for kv in sorted(ref.items(), key=lambda kv: (-kv[1], kv[0])))
            )
    row = sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if by else "none"
    e = {
        "served": served,
        "gated": gated,
        "fallback": fallback,
        "retried": {},
        "row": row,
        "tier": tier,
        "host": host,
        "selections": sels,
        "facts": ["tier=%s" % tier] + facts,
    }
    if len(by) > 1:
        e["served_by"] = dict(sorted(by.items()))
    if not served and not fallback:
        if host in cfg and not cfg.get(host):
            word = "host_absent:%s" % host
        elif gated:
            word = sorted(gated.items(), key=lambda kv: (-int(kv[1]), kv[0]))[0][0]
        else:
            word = "no_core_call"
        e["aside"] = {"state": "aside", "word": word}
    return e


def kit_evidence(
    levers: Optional[dict], trimul: str, mode_levers, items_: Optional[list] = None, triattn_floor: Optional[int] = None
) -> Dict[str, dict]:
    """Return each optimization's `served`, `gated` and `fallback` counts.

    Expected fallbacks to upstream count as `gated`, and unexpected ones as `fallback`.
    """
    out: Dict[str, dict] = {}
    # `stock` means the main triangle multiplication optimization is off.
    has_trimul = bool(trimul) and trimul != "stock"
    want = ([trimul] if has_trimul else []) + [
        lv
        for lv in (mode_levers or ())
        if lv
        in (
            "gblock", "gflash", "tricuda", "triexact", "xtr", "ttr", "sg", "hoist", "keep_pool", "summary_hostidx",
            "ditattn", "ditattnfp16", "atomattn", "dit_attn_exact", "lazy_init", "template_dedupe", "tmpl_triatt",
            "tmpl_trimul", "tmpl_xtr", "tmpl_pairfused", "sampler_prep", "pfattn", "opm_fused", "pwa_fused",
            "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact", "tmpl_trimul_exact",
        )
    ]
    if not levers or levers.get("error") or not isinstance(levers, dict):
        why = (levers or {}).get("error") if isinstance(levers, dict) else None
        for lv in want:
            out[lv] = {
                "served": 0,
                "gated": {},
                "fallback": {"account": why or "optimization statistics not found"},
                "retried": {},
            }
        return out
    counts = levers.get("counts") or {}
    smp = levers.get("sampler") if isinstance(levers.get("sampler"), dict) else {}
    gates = _kit_gates(levers)
    c = counts.get("trimul") or {}
    served, gated, fallback = _split(c, (trimul,), ("error:", "stock:unsupported"))
    if has_trimul:
        out[trimul] = {"served": served, "gated": gated, "fallback": fallback, "retried": {}}
        if trimul in ("fast", "exact"):
            cf = counts.get("core:trimul_" + trimul) if isinstance(counts.get("core:trimul_" + trimul), dict) else {}
            self_ = (
                counts.get("coresel:trimul_" + trimul)
                if isinstance(counts.get("coresel:trimul_" + trimul), dict)
                else {}
            )
            by = {
                k: int(v) for k, v in cf.items() if isinstance(v, int) and v and not k.startswith(("next:", "error:"))
            }
            kit_n = max(0, int(served) - sum(by.values()))
            if kit_n and (by or cf):
                by["kit"] = by.get("kit", 0) + kit_n
            if by:
                out[trimul]["row"] = sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                if len(by) > 1:
                    out[trimul]["served_by"] = dict(sorted(by.items()))
            elif cf or self_:
                out[trimul]["row"] = "kit"
            nxt = {k: int(v) for k, v in cf.items() if k.startswith("next:") and v}
            err = {k: int(v) for k, v in cf.items() if k.startswith("error:") and v}
            if nxt:
                out[trimul]["gated"] = dict(out[trimul].get("gated") or {}, **nxt)
            if err:
                out[trimul]["fallback"] = dict(out[trimul].get("fallback") or {}, **err)
            if self_:
                out[trimul]["selections"] = sorted(self_)
            tf = levers.get("trimul_" + trimul) if isinstance(levers.get("trimul_" + trimul), dict) else {}
            facts = []
            if tf.get("env_word"):
                facts.append("word_env=%s" % tf["env_word"])
            if tf.get("bind"):
                facts.append("bind=%s" % tf["bind"])
            if facts:
                out[trimul]["facts"] = facts
        byname = {k: v for k, v in (out[trimul].get("gated") or {}).items() if str(k).startswith("stock:trimul:") and v}
        # Don't report partial activation just because opt_core had no suitable kernel.
        if not served and byname and not out[trimul].get("fallback"):
            out[trimul]["aside"] = {
                "state": "aside",
                "word": sorted(byname.items(), key=lambda kv: (-int(kv[1]), kv[0]))[0][0],
            }
        gs = gate_state(served, gates.get("trimul"), items_)
        if gs is not None:
            out[trimul]["gate"] = gs
    if "gflash" in want or "gblock" in want:
        lv = "gflash" if "gflash" in want else "gblock"
        c = counts.get("triattn") or {}
        served, gated, fallback = _split(c, (lv,), ("fallback:",))
        out[lv] = {
            "served": served,
            "gated": gated,
            "fallback": fallback,
            "retried": {k: v for k, v in c.items() if k.startswith("kernel-error") and v},
        }
        rs = range_state(served, c, _card_rows(levers, lv))
        if rs is not None:
            out[lv]["rows"] = rs
        cs = ceiling_state(served, gates.get("triattn_ceiling"), items_)
        if cs is not None:
            out[lv]["ceiling"] = cs
        gs = gate_state(served, gates.get("triattn"), items_)
        if gs is not None:
            out[lv]["gate"] = gs
        if lv == "gflash":
            out[lv]["floor"] = floor_state(int(c.get("gflash") or 0), triattn_floor, items_)
            gc = counts.get("gflash_core") if isinstance(counts.get("gflash_core"), dict) else {}
            if gc:
                out[lv]["facts"] = [
                    "cores=%s"
                    % ",".join(
                        "%s:%d" % (k, int(v)) for k, v in sorted(gc.items(), key=lambda kv: (-int(kv[1]), kv[0]))
                    )
                ]
            fl = levers.get("flash_triattn_launch") if isinstance(levers.get("flash_triattn_launch"), dict) else {}
            if fl.get("disabled"):  # The kernel fell back to Triton's slower JIT launcher, with identical results.
                out[lv]["degraded"] = {
                    "fast_launch": {
                        "state": "disabled",
                        "why": fl.get("why_disabled"),
                        "fast_launches": int(fl.get("fast_launches") or 0),
                        "jit_launches": int(fl.get("jit_launches") or 0),
                    }
                }
    for lv in ("triexact", "tricuda"):
        if lv not in want:
            continue
        out[lv] = core_evidence(lv, levers)
    if "xtr" in want or "ttr" in want:
        lv = "xtr" if "xtr" in want else "ttr"
        c = counts.get("transition") or {}
        served, gated, fallback = _split(c, (lv + ":",), ("fallback:",))
        out[lv] = {"served": served, "gated": gated, "fallback": fallback, "retried": {}}
        tv = levers.get("transition") if isinstance(levers.get("transition"), dict) else {}
        if tv.get("word"):
            out[lv]["facts"] = ["word=%s" % tv["word"]]
        if tv.get("selections"):
            out[lv]["selections"] = sorted((tv.get("selections") or {}).values())
        rs = range_state(served, c, _card_rows(levers, lv))
        if rs is not None:
            out[lv]["rows"] = rs
        gs = gate_state(served, gates.get("transition"), items_)
        if gs is not None:
            out[lv]["gate"] = gs
        byname = {k: v for k, v in gated.items() if str(k).startswith("stock:%s:row=" % lv) and v}
        if not served and byname and not fallback:
            out[lv]["aside"] = {
                "state": "aside",
                "word": sorted(byname.items(), key=lambda kv: (-int(kv[1]), kv[0]))[0][0],
            }
    if "sg" in want:
        s = smp.get("sampler") if isinstance(smp.get("sampler"), dict) else {}
        fallback = {k: s[k] for k in ("eager_steps",) if s.get(k)}
        if not smp.get("graphs"):
            fallback["graphs"] = "not installed"
        out["sg"] = {
            "served": int(s.get("replays") or 0),
            "gated": {k: s[k] for k in ("bypass",) if s.get(k)},
            "fallback": fallback,
            "retried": {},
        }
    if "hoist" in want:
        h = smp.get("hoist") if isinstance(smp.get("hoist"), dict) else {}
        fallback = {} if smp.get("hoist_installed") else {"hoist_installed": "not installed"}
        out["hoist"] = {
            "served": int(h.get("hits") or 0) + int(h.get("records") or 0),
            "gated": {k: h[k] for k in ("bypass",) if h.get(k)},
            "fallback": fallback,
            "retried": {},
        }
    if "keep_pool" in want:
        kp = levers.get("keep_pool") if isinstance(levers.get("keep_pool"), dict) else {}
        fallback = {} if kp.get("installed") else {"keep_pool_installed": kp.get("error") or "not installed"}
        if int(kp.get("errors") or 0):
            fallback = dict(fallback, bookkeeping_errors=int(kp["errors"]))
        out["keep_pool"] = {
            "served": int(kp.get("skipped_total") or 0),
            "gated": ({"passed": int(kp["passed_total"])} if kp.get("passed_total") else {}),
            "fallback": fallback,
            "retried": {},
        }
    if "summary_hostidx" in want:
        sh = levers.get("summary_hostidx") if isinstance(levers.get("summary_hostidx"), dict) else {}
        gated = {k: int(sh[k]) for k in ("delegated",) if sh.get(k)}
        if sh.get("stepped_aside"):
            gated["stepped_aside"] = 1
        fallback = (
            {}
            if (sh.get("installed") or sh.get("stepped_aside"))
            else {"summary_hostidx_installed": sh.get("error") or "not installed"}
        )
        if int(sh.get("errors") or 0):
            fallback = dict(fallback, errors=int(sh["errors"]))
        out["summary_hostidx"] = {
            "served": int(sh.get("samples") or 0),
            "gated": gated,
            "fallback": fallback,
            "retried": {},
        }
    apb = levers.get("apb") if isinstance(levers.get("apb"), dict) else {}
    for lv in ("ditattn", "ditattnfp16", "atomattn"):
        if lv not in want:
            continue
        f = apb.get("atom" if lv == "atomattn" else "dit") or {}
        c = counts.get("atom" if lv == "atomattn" else "dit") or {}
        served, gated, fallback = _split(c, ("apb:",), ("error:",))
        gated = dict(gated, **{k: v for k, v in c.items() if k.startswith("named:") and v})
        if lv == "ditattnfp16" and not f.get("fp16"):
            served = 0
        if not f.get("engaged"):
            fallback = dict(fallback, engaged="not installed: %s" % (f.get("named") or "not requested"))
        out[lv] = {
            "served": served,
            "gated": gated,
            "fallback": fallback,
            "retried": {},
            "cell": "%s@%s" % (f.get("opd"), f.get("cell_key")),
            "installed_on": f.get("installed_on"),
            "calls": f.get("calls"),
            **({"named": f["named"]} if f.get("named") else {}),
        }
    if "dit_attn_exact" in want:
        dx = levers.get("dit_attn_exact") if isinstance(levers.get("dit_attn_exact"), dict) else {}
        routes = dict(dx.get("routes") or {})
        served = int(routes.pop("kernel", 0) or 0)
        gated = {k: int(v) for k, v in routes.items() if v}
        e = {"served": served, "gated": gated, "fallback": {}, "retried": {}}
        if dx.get("card_off"):
            e["card"] = {"state": "card-off", "why": str(dx["card_off"])}
        elif not dx.get("installed"):
            e["fallback"] = {"dit_attn_exact_installed": dx.get("error") or "not installed"}
        elif not served and (why := gated.keys() & {"dtype", "bias_layout"}):
            # Expected skips: upstream's sampler uses bfloat16 above 3,840 tokens, and another bias
            # layout under --enable_fusion false.
            e["aside"] = {"state": "aside", "word": min(why)}
        out["dit_attn_exact"] = e
    if "lazy_init" in want:
        lz = levers.get("lazy_init") if isinstance(levers.get("lazy_init"), dict) else {}
        e = {
            "served": int(lz.get("constructs") or 0),
            "gated": {},
            "fallback": {},
            "retried": {},
            "construct_s": lz.get("lazy_construct_s"),
            "patched": lz.get("patched"),
        }
        rc = lz.get("recheck") if isinstance(lz.get("recheck"), dict) else None
        if rc and rc.get("verdict"):
            e["recheck"] = f"{rc.get('verdict')}:{rc.get('n_equal')}/{rc.get('n_tensors')}"
            if rc.get("verdict") != "IDENTICAL":  # Treat a mismatch with the upstream-initialized model as a failure.
                e["fallback"] = {"recheck": e["recheck"]}
        if not lz.get("installed"):
            e["fallback"] = dict(e["fallback"], lazy_init_installed=lz.get("error") or "not installed")
        out["lazy_init"] = e
    if "sampler_prep" in want:
        smp = levers.get("sampler") if isinstance(levers.get("sampler"), dict) else {}
        pr = smp.get("prep") if isinstance(smp.get("prep"), dict) else {}
        st_ = pr.get("stats") if isinstance(pr.get("stats"), dict) else {}
        sm = smp.get("sampler") if isinstance(smp.get("sampler"), dict) else {}
        served = (int(sm.get("captures") or 0) + int(sm.get("replays") or 0)) if pr.get("on") else 0
        gated = {
            k: int(st_[k]) for k in ("key_value_miss", "pool_chained", "pool_renewed", "poison_skipped") if st_.get(k)
        }
        e = {
            "served": served,
            "gated": gated,
            "fallback": {},
            "retried": {},
            "parts": pr.get("parts") or "-",
            "poison": pr.get("poison") or "-",
        }
        if pr.get("aside"):
            e["rows"] = {"state": "range-off", "why": str(pr["aside"])}
        elif not pr.get("on"):
            e["fallback"] = {"sampler_prep": "not installed"}
        elif pr.get("parts") != "rot_async+keycheck+warmup1+poison_once+pool_chain+stepvec":
            e["fallback"] = {"parts": pr.get("parts")}
        elif str(pr.get("poison") or "").startswith("failed"):
            e["fallback"] = {"poison": pr.get("poison")}
        out["sampler_prep"] = e
    tp_ = levers.get("templ") if isinstance(levers.get("templ"), dict) else {}
    if "template_dedupe" in want:
        td = tp_.get("template_dedupe") if isinstance(tp_.get("template_dedupe"), dict) else {}
        fallback = {} if td.get("installed") else {"template_dedupe_installed": td.get("error") or "not installed"}
        out["template_dedupe"] = {
            "served": int(td.get("evaluated") or 0),
            "gated": {
                **{("stock_" + k): v for k, v in (td.get("stock") or {}).items()},
                **({"reused": int(td["reused"])} if td.get("reused") else {}),
            },
            "fallback": fallback,
            "retried": {},
        }
        if td.get("installed") and not int(td.get("calls") or 0):
            out["template_dedupe"]["rows"] = {"state": "range-off", "why": "not_on_path"}
    if "tmpl_triatt" in want:
        tt = tp_.get("tmpl_triatt") if isinstance(tp_.get("tmpl_triatt"), dict) else {}
        gated = {("stock_" + k.replace(":", "_")): v for k, v in (tt.get("stock") or {}).items()}
        out["tmpl_triatt"] = {
            "served": int(tt.get("routed_total") or 0),
            "gated": gated,
            "fallback": {} if tt.get("on") else {"tmpl_triatt": "not set"},
            "retried": {},
        }
        if not out["tmpl_triatt"]["served"] and tt.get("on"):
            out["tmpl_triatt"]["rows"] = {"state": "range-off", "why": ",".join(sorted(gated)) or "not_on_path"}
    if "tmpl_trimul" in want:
        tm = tp_.get("tmpl_trimul") if isinstance(tp_.get("tmpl_trimul"), dict) else {}
        gated = {("stock_" + k.replace(":", "_")): v for k, v in (tm.get("stock") or {}).items()}
        fallback = (
            {"tmpl_trimul": tm.get("error")}
            if tm.get("error")
            else ({} if tm.get("on") else {"tmpl_trimul": "not set"})
        )
        out["tmpl_trimul"] = {
            "served": int(tm.get("routed_total") or 0),
            "gated": gated,
            "fallback": fallback,
            "retried": {},
        }
        if not out["tmpl_trimul"]["served"] and tm.get("on") and not tm.get("error"):
            out["tmpl_trimul"]["rows"] = {"state": "range-off", "why": ",".join(sorted(gated)) or "not_on_path"}
    if "tmpl_trimul_exact" in want:
        tm = tp_.get("tmpl_trimul_exact") if isinstance(tp_.get("tmpl_trimul_exact"), dict) else {}
        gated = {("stock_" + k.replace(":", "_")): v for k, v in (tm.get("stock") or {}).items()}
        fallback = (
            {"tmpl_trimul_exact": tm.get("error")}
            if tm.get("error")
            else ({} if tm.get("on") else {"tmpl_trimul_exact": "not set"})
        )
        out["tmpl_trimul_exact"] = {
            "served": int(tm.get("routed_total") or 0),
            "gated": gated,
            "fallback": fallback,
            "retried": {},
        }
        if not out["tmpl_trimul_exact"]["served"] and tm.get("on") and not tm.get("error"):
            out["tmpl_trimul_exact"]["rows"] = {"state": "range-off", "why": ",".join(sorted(gated)) or "not_on_path"}
    if "tmpl_xtr" in want:
        tx = tp_.get("tmpl_xtr") if isinstance(tp_.get("tmpl_xtr"), dict) else {}
        gated = {("stock_" + k.replace(":", "_")): v for k, v in (tx.get("stock") or {}).items()}
        gated.update(_failures({"fallback": {}, "gated": tx.get("provider") or {}}))
        fb = {("fallback_" + k.replace(":", "_")): v for k, v in (tx.get("fallback") or {}).items()}
        if not tx.get("on"):
            fb = {"tmpl_xtr": "not set"}
        out["tmpl_xtr"] = {"served": int(tx.get("routed_total") or 0), "gated": gated, "fallback": fb, "retried": {}}
        if not out["tmpl_xtr"]["served"] and tx.get("on") and not fb:
            out["tmpl_xtr"]["rows"] = {"state": "range-off", "why": ",".join(sorted(gated)) or "not_on_path"}
    if "tmpl_pairfused" in want:
        tf = tp_.get("tmpl_pairfused") if isinstance(tp_.get("tmpl_pairfused"), dict) else {}
        out["tmpl_pairfused"] = {
            "served": int(tf.get("calls") or 0),
            "gated": {},
            "fallback": {} if tf.get("on") else {"tmpl_pairfused": "not set"},
            "retried": {},
        }
        if not out["tmpl_pairfused"]["served"] and tf.get("on"):
            out["tmpl_pairfused"]["rows"] = {"state": "range-off", "why": "no_routed_template_calls"}
    # Skipped by design when every input exceeds the CUDA graph token cap.
    for lv in out.keys() & {"sg", "hoist", "sampler_prep"}:
        if not out[lv]["served"] and out.get("sg", {}).get("gated", {}).get("bypass"):
            out[lv]["aside"] = {"state": "aside", "word": "no_sampler_graph"}
    t2 = levers.get("trunk2") if isinstance(levers.get("trunk2"), dict) else {}
    for lv, kind in (("pfattn", "pf"), ("opm_fused", "opm"), ("pwa_fused", "pwa")):
        if lv not in want:
            continue
        f = t2.get(kind) or {}
        c = counts.get(kind) or {}
        served, gated, fallback = _split(c, ("t2:",), ("error:",))
        gated = dict(gated, **{k: v for k, v in c.items() if k.startswith("named:") and v})
        # Some models have no MSAPairWeightedAveraging.
        if not f.get("engaged") and not str(f.get("named")).startswith("no MSAPairWeightedAveraging"):
            fallback = dict(fallback, engaged="not installed: %s" % (f.get("named") or "not requested"))
        e = {
            "served": served,
            "gated": gated,
            "fallback": fallback,
            "retried": {},
            "cell": "%s@%s" % (kind, f.get("cell_key")),
            "installed_on": f.get("installed_on"),
            "calls": f.get("calls"),
            **({"named": f["named"]} if f.get("named") else {}),
        }
        if not served and not fallback and not any(str(k).startswith("stock:") for k in gated):
            # The optimized module was never called, e.g. for an input without MSA features.
            e["aside"] = {"state": "aside", "word": "no_call"}
        out[lv] = e
    df = levers.get("ditfast") if isinstance(levers.get("ditfast"), dict) else {}
    dfw = df.get("words") if isinstance(df.get("words"), dict) else {}
    for lv in ("cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact"):
        if lv not in want:
            continue
        a = dfw.get(lv) if isinstance(dfw.get(lv), dict) else {}
        e = {
            "served": int(a.get("served") or 0),
            "gated": dict(a.get("gated") or {}),
            "fallback": dict(a.get("fallback") or {}),
            "retried": {},
            "wfacts": {k2: v2 for k2, v2 in (a.get("facts") or {}).items() if v2 is not None},
        }
        if not a:
            e["fallback"] = {"account_missing": 1}
        elif a.get("card"):
            e["card"] = {"state": "card-off", "why": str(a["card"])}
        elif a.get("aside"):
            e["aside"] = {"state": "aside", "word": _token(str(a["aside"]))[:120]}
        out[lv] = e
    # Count a fused optimization's calls toward the attention optimizations it includes.
    for fused, base_words in (("dit_fused", ("ditattn", "ditattnfp16")), ("atom_fused", ("atomattn",))):
        a = dfw.get(fused) if isinstance(dfw.get(fused), dict) else {}
        if not (a and a.get("state") == "on"):
            continue
        for b in base_words:
            eb = out.get(b)
            if eb is None or eb["fallback"] or eb["served"]:
                continue
            if b == "ditattnfp16" and not ((apb.get("dit") or {}).get("fp16")):
                continue
            eb["served"] = int(a.get("served") or 0)
            eb["subsumed_by"] = fused
    return out


# Upstream kernel and dtype defaults that the optimizations support.
STOCK_KNOB_DEFAULTS = {"triatt_kernel": "cuequivariance", "trimul_kernel": "cuequivariance", "dtype": "bf16"}
KNOB_LEVERS = {  # Optimizations that may be bypassed when a setting differs from its default.
    "triatt_kernel": ("gblock", "gflash", "tricuda", "triexact", "tmpl_triatt", "tmpl_pairfused"),
    "trimul_kernel": ("exact", "fast", "tmpl_trimul"),
    "dtype": (
        "gblock", "gflash", "tricuda", "triexact", "xtr", "ttr", "pfattn", "opm_fused", "pwa_fused", "exact", "fast",
        "tmpl_triatt", "tmpl_pairfused", "tmpl_trimul", "tmpl_xtr", "ditattn", "ditattnfp16", "atomattn",
        "dit_attn_exact", "atom_attn_exact", "dit_fused", "dit_lowp", "atom_fused", "cond_dedupe",
    ),
}


def stock_knobs(rep: Optional[dict]) -> Dict[str, str]:
    """Return upstream kernel and dtype settings that differ from STOCK_KNOB_DEFAULTS."""
    k = (rep or {}).get("stock_knobs") if isinstance((rep or {}).get("stock_knobs"), dict) else {}
    return {
        n: str(k[n]) for n in STOCK_KNOB_DEFAULTS if n in k and k[n] is not None and str(k[n]) != STOCK_KNOB_DEFAULTS[n]
    }


def knob_states(evidence: Dict[str, dict], rep: Optional[dict]) -> Dict[str, dict]:
    """Mark optimizations bypassed by a user's upstream kernel or dtype setting as skipped."""
    knobs = stock_knobs(rep)
    if not knobs:
        return evidence
    for knob, value in knobs.items():
        for lv in KNOB_LEVERS.get(knob, ()):
            e = evidence.get(lv)
            if not isinstance(e, dict) or e.get("served") or e.get("fallback") or e.get("knob"):
                continue
            e["knob"] = {"state": "knob-off", "flag": f"{knob}:{value}", "knob": knob, "value": value}
    return evidence


def partial_of(evidence: Dict[str, dict]) -> Tuple[List[str], Optional[str]]:
    """Return (names, reason) for optimizations that fell back or unexpectedly handled no calls."""
    partial, why = [], []
    for lv, e in evidence.items():
        if e["fallback"]:
            partial.append(lv)
            why.append(f"{lv} fallback {e['fallback']}")
        elif not e["served"]:
            if (e.get("floor") or {}).get("state") == "floor-off":
                continue
            if (e.get("rows") or {}).get("state") == "range-off":
                continue
            if (e.get("gate") or {}).get("state") == "gate-off":
                continue
            if (e.get("card") or {}).get("state") == "card-off":
                continue
            if (e.get("aside") or {}).get("state") == "aside":
                continue
            if (e.get("ceiling") or {}).get("state") == "ceiling-off":
                continue
            if (e.get("knob") or {}).get("state") == "knob-off":
                continue
            partial.append(lv)
            why.append(f"{lv} served 0 calls (skipped by checks: {e['gated'] or '{}'})")
    return partial, ("; ".join(why) or None)


# Prefixes and suffixes of fallback keys whose calls still ran on other code. Other fallback keys
# may mean wrong results.
HANDED_BACK = ("error:", "fallback:", "fallback_", "stock:unsupported", "bookkeeping_errors", "eager_steps")
NOT_INSTALLED = (
    "_installed", "install", "requires", "engaged", "graphs", "sampler_prep", "tmpl_trimul",
    "tmpl_trimul_exact", "tmpl_xtr",
)


def _failures(e: dict) -> dict:
    failed = re.compile("(?i)error|build_failed|failed_to_build|loadcheck_failed|refused_at_install")
    return {**e["fallback"], **{word: n for word, n in e["gated"].items() if failed.search(word)}}


def log_lost(mode: Optional[str], evidence: Dict[str, dict], also: Optional[dict] = None) -> None:
    lost = {**only_lost([name for name, e in evidence.items() if _failures(e)], None, evidence), **(also or {})}
    LOST.go_on(PREFIX, mode, {"trimul" if name in ("exact", "fast") else name: cause for name, cause in lost.items()})


def in_doubt(evidence: Dict[str, dict]) -> bool:
    return not all(
        word.startswith(HANDED_BACK) or word.endswith(NOT_INSTALLED)
        for e in evidence.values()
        for word in e["fallback"]
    )


def only_lost(partial: List[str], reason: Optional[str], evidence: Dict[str, dict]) -> Dict[str, str]:
    """Return {optimization: cause} for a partial activation with sound results, else {}."""
    if in_doubt(evidence):
        return {}

    def cause(e: Optional[dict]) -> Optional[str]:
        if e is None or e["served"] and not _failures(e):
            return reason
        for word, detail in _failures(e).items():
            if word == "requires":
                return "it needs " + re.sub(r"^requires:|^rides_|\(.*", "", detail)
            return detail if isinstance(detail, str) else f"some calls fell back to slower code ({word})"
        return "none of this run's calls could use it" + (f" ({', '.join(e['gated'])})" if e["gated"] else "")

    return {name: cause(evidence.get(name)) for name in partial}


def verdict(rep: dict, trimul: Optional[str], mode_levers, allow_partial: bool, run_ok: bool = True) -> dict:
    """Compute the exit code and the partial-activation state for a run.

    If the run or any item failed, exit_code is None.
    """
    if rep.get("without_levers") and rep.get("items"):
        trimul, mode_levers = None, ()
    floor = (rep.get("triattn_floor") or {}).get("exported")
    census = rep.get("items_census") or {}
    items_failed = list(census.get("failed_items") or []) + ["?:open"] * int(census.get("open", 0) or 0)
    if items_failed:  # A failed item takes precedence over partial activation.
        run_ok = False
    evidence = (
        kit_evidence(
            rep.get("levers"), trimul, mode_levers, rep.get("items"), floor if isinstance(floor, int) else None
        )
        if (trimul and trimul != "stock") or mode_levers
        else {}
    )
    evidence = knob_states(evidence, rep)
    for e in evidence.values():
        # With --cycle 0 or --step 1, some optimizations are never called.
        if rep.get("little_work") and not e["served"]:
            e.setdefault("aside", {"state": "aside", "word": "no_call"})
    partial, reason = partial_of(evidence)
    from . import big as B  # Imported here to avoid a circular import.

    partial, reason = B.exit_join(partial, reason, evidence, bool(allow_partial), run_ok)
    act = list(rep.get("partial") or [])
    if act:
        partial = act + [p for p in partial if p not in act]
        reason = "; ".join(x for x in (rep.get("partial_reason"), reason) if x) or None
    # Empty runs and possibly modified models fail on partial activation unless --allow-partial is
    # set. The optimizations that did run might not account for model changes.
    lost = {} if rep.get("items") == [] or rep.get("may_be_changed") else only_lost(partial, reason, evidence)
    code = None if not run_ok else (EXIT_NOT_ACTIVE if partial and not (allow_partial or lost) else EXIT_OK)
    return {
        "partial": partial,
        "partial_reason": reason,
        "evidence": evidence,
        "allow_partial": bool(allow_partial),
        "exit_code": code,
        "items_failed": items_failed,
        "lost": lost,
    }


def log_verdict(v: dict, stream=None) -> Optional[str]:
    """Log the partial-activation line, or a note instead when items failed."""
    if not v.get("partial"):
        return None
    if v.get("items_failed"):
        return log(items_failed_note_line(v["partial"], v["items_failed"]), stream)
    if v.get("lost") and not v.get("allow_partial"):
        return None
    line = (
        partial_allowed_line(v["partial"], v.get("partial_reason"))
        if v.get("allow_partial")
        else partial_exit_line(v["partial"], v.get("partial_reason"))
    )
    return log(line, stream)


def items_failed_note_line(partial: List[str], failed_items: List[str]) -> str:
    """Format the note logged instead of the partial-activation line when items failed."""
    return note_line(
        f"{len(failed_items)} input(s) failed or did not finish ({_token(','.join(failed_items))}), so "
        f"optimization usage was not checked. {','.join(partial)} did not run after the failure. Exiting with code "
        f"{EXIT_FAIL}."
    )
