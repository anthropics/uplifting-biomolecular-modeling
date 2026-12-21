"""Format the kit's status lines on stdout and define its exit codes."""

from __future__ import annotations

import os

import atexit
import sys
from typing import List, Optional

PREFIX = "[boltz2-opt]"
TAG = "boltz2-opt"  # opt_core.report.prefix(TAG) must equal PREFIX.
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NOT_ACTIVE = 0, 1, 2, 3
from . import affinity_leg  # noqa: E402
from .kernels import EXIT_KERNELS  # noqa: E402  # Exit code 5: the KERNELS check failed.

# Status lines for a partial activation, where at least one optimization fell back.
PARTIAL_REFUSED_FMT = (
    "{prefix} NOT ACTIVE: mode only partly applied: {detail}; exit {code}. Use --allow-partial to continue anyway."
)
PARTIAL_ALLOWED_FMT = "{prefix} PARTIAL allowed: {detail} (--allow-partial, recorded)"

_TALLY = {
    "armed": False,
    "mode": None,
    "route": None,
    "n_gpu": 1,
    "predictions": 0,
    "ok": 0,
    "failed": 0,
    "rc": None,
    "printed": False,
    "headroom_gated": 0,
}
HEADROOM_LEVERS = ("rollout", "dit_hoist")  # Sampler optimizations that the memory-headroom check can bypass.


def _fmt(items) -> str:
    return ",".join(str(x) for x in items) if items else "-"


def ngpu_tokens(n_gpu=1) -> str:
    """Return `n_gpu=` and `sharding=` fields, or a placeholder if `opt_core.mem.ngpu` is absent."""
    from . import tp

    try:
        return " ".join(f"{k}={v}" for k, v in tp.fields(int(n_gpu or 1)))
    except tp.Refused:
        return f"n_gpu=<core_missing:{tp.WORDS_MODULE}>"


def active_line(report: dict) -> str:
    from . import settings  # noqa: PLC0415

    return (
        f"{PREFIX} ACTIVE mode={report.get('mode')} route={report.get('route')} gpu={report.get('gpu') or '-'} "
        f"{ngpu_tokens(report.get('n_gpu', 1))} levers={_fmt(report.get('levers_applied'))} "
        f"fallbacks={_fmt(report.get('levers_fallback'))} worker={report.get('worker') or '-'} {version_tokens()} "
        f"kernels={report.get('kernels') or '-'} compile={compile_token(report)}"
        + (
            f" {settings.settings_tokens(report['settings'])}"
            if report.get("settings") and settings.settings_tokens(report["settings"])
            else ""
        )
        + card_off_token(report)
    )


def compile_token(report: dict) -> str:
    """Return the `compile=` value, preferring one stored in the report."""
    from .modes import compile_word  # noqa: PLC0415

    return report.get("compile") or compile_word()


def version_tokens() -> str:
    """Return the kit and opt_core versions, or `opt_core=absent` if it fails to import."""
    from . import __version__ as kit  # noqa: PLC0415

    try:
        from opt_core import __version__ as core  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        core = "absent"
    return f"kit={kit} opt_core={core}"


def card_off_token(report: dict) -> str:
    """Return the fields that list disabled optimizations and why each is off."""
    from .modes import OFF_KEYS  # noqa: PLC0415

    out = ""
    for key in OFF_KEYS:
        off = report.get(key) or {}
        if off:
            out += f" {key}=" + ",".join(f"{k}:{v}" for k, v in off.items())
    return out


off_token = card_off_token


def _f2(evidence: dict) -> str:
    f2 = evidence.get("f2")
    if f2 is None:
        return "-"
    r = evidence.get("f2_report")
    if not r:
        return str(f2)
    return (
        f"{f2}(flash_calls={r.get('flash_calls', 0)},stock_calls={r.get('stock_calls', 0)}"
        f",fallbacks={sum((r.get('exceptions') or {}).values())})"
    )


def applied_line(evidence: dict) -> str:
    return (
        f"{PREFIX} APPLIED levers={_fmt(evidence.get('levers'))} graph={evidence.get('graph_mode') or '-'} "
        f"hoist={evidence.get('hoist_level') or '-'} f2={_f2(evidence)} items={evidence.get('n_items', 0)} "
        f"n_replay={evidence.get('n_replay') or '-'} captured_with_cache="
        f"{evidence.get('captured_with_cache') if evidence.get('captured_with_cache') is not None else '-'}"
        + _xl(evidence)
        + f" templates={_templates(evidence)}"
    )


def template_lines(evidence: dict) -> List[str]:
    """Return the worker's per-input TEMPLATES lines for this process to print."""
    tr = evidence.get("templ_report") or {}
    items = tr.get("per_item") or []
    if not items:
        return []
    from . import templates  # noqa: PLC0415

    return [line for r in items for line in templates.item_lines(r)]


def _templates(evidence: dict) -> str:
    """Summarize template usage as `none` or `declared:K,live:J,items:n`."""
    tr = evidence.get("templ_report") or {}
    if not tr or not tr.get("declared"):
        return "none"
    return f"declared:{tr.get('declared', 0)},live:{tr.get('live', 0)},items:{tr.get('items_checked', 0)}"


def _xl(evidence: dict) -> str:
    """Format the `xl` fields for the memory optimizations, or return '' if there is no report."""
    xr = evidence.get("xl_report")
    if not xr:
        return ""
    from .stack import XL_ACTIVITY

    st = xr.get("stats") or {}
    applied = list(xr.get("applied") or [])
    calls = ",".join(f"{n}:{st.get(XL_ACTIVITY[n], 0)}" for n in applied if n in XL_ACTIVITY)
    ex = xr.get("exit") or {}
    gate = (
        "-"
        if not ex
        else (
            "allowed" if ex.get("partial") and ex.get("allow_partial") else ("partial" if ex.get("partial") else "ok")
        )
    )
    return f" xl={_fmt(applied)} xl_calls={calls or '-'} xl_units={xr.get('n_units', '-')} xl_exit={gate}"


def partial_detail(fallbacks: List[str]) -> str:
    return "; ".join(fallbacks)


def partial_reason(fallbacks: List[str]) -> str:
    """Return the report's reason for a rejected partial activation."""
    return f"mode only partly applied: {partial_detail(fallbacks)}"


def partial_line(fallbacks: List[str], allow_partial: bool) -> str:
    """Return the status line for an allowed or rejected partial activation."""
    fmt = PARTIAL_ALLOWED_FMT if allow_partial else PARTIAL_REFUSED_FMT
    return fmt.format(prefix=PREFIX, detail=partial_detail(fallbacks), code=EXIT_NOT_ACTIVE)


def run_exit(
    report: dict, ev: dict, problems: List[str], fallbacks: List[str], rc: int, n_fail: int, allow_partial: bool
) -> int:
    """Print the post-run status lines, record the exit code and return it."""
    partial_refused = bool(fallbacks) and not allow_partial
    if problems or partial_refused:
        report["active"] = False
        report["reason"] = "; ".join(problems + ([partial_reason(fallbacks)] if partial_refused else []))
        exit_code = EXIT_NOT_ACTIVE if rc == 0 else EXIT_FAILED
        if problems:
            say(not_active_line(report["reason"]))
        if partial_refused and exit_code == EXIT_NOT_ACTIVE:
            say(partial_line(fallbacks, False))
    else:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            say(applied_line(ev))
        exit_code = EXIT_OK if n_fail == 0 else EXIT_FAILED
        for line in partial_lines(report):
            say(line)
    for line in template_lines(ev):
        say(line)
    if ev.get("has_worker_log"):
        from opt_core.report import is_shown

        for line in lever_lines(report.get("mode"), ev, report):
            if (
                any(
                    word in line
                    for word in (
                        "guidance_",
                        "bitcmp_failed:",
                        "reason=no_zygote",
                        "reason=spawn_failed",
                        "reason=helper_",
                        "cannot_prepare_here",
                    )
                )
                or is_shown(line)
                or os.environ.get("MODEL_OPT_VERBOSE") == "1"
            ):
                say(line)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            for line in xfer_lines(ev):
                say(line)
    set_rc(exit_code)
    return exit_code


def kernels_exit(mode: str, rc: int, records: List[dict], where: str, all_skipped: bool = False) -> int:
    """Adjust the exit code using the KERNELS check records."""
    if rc == EXIT_KERNELS:
        say(
            f"{PREFIX} KERNELS REQUIRE ERROR: the kernel check failed in the model process (exit {EXIT_KERNELS}). See "
            "its KERNELS-REFUSED line for details."
        )
        return EXIT_KERNELS
    if rc != 0:
        return rc
    if not records:
        say(
            not_active_line(
                f"no KERNELS record found ({where}): the kernel check did not run in the model process, so the "
                "accelerators used could not be verified"
            )
        )
        return EXIT_NOT_ACTIVE
    bad = [r for r in records if (r or {}).get("verdict") != "PASS"]
    if bad and all_skipped and all((r or {}).get("verdict") == "NO-STEP" for r in records):
        say(
            f"{PREFIX} KERNELS census verdict=NO-STEP ({where}): no input reached predict_step. Every requested input "
            "was skipped (see the SKIPPED lines above) or already finished."
        )
        return rc
    if bad:
        r = bad[0]
        detail = ", ".join(
            f"{x.get('accelerator')}={x.get('word')} (expected {x.get('expected')})" for x in (r.get("refused") or [])
        ) or " ".join(f"{a}={w}" for a, w in (r.get("words") or {}).items())
        say(
            f"{PREFIX} KERNELS REQUIRE ERROR: route={r.get('route')} verdict={r.get('verdict')} "
            f"{detail}, exit {EXIT_KERNELS}"
        )
        return EXIT_KERNELS
    return rc


def _tok(v) -> str:
    """Replace spaces so the value stays one whitespace-separated field."""
    return str(v).replace(" ", "_")


MSA2_BITCMP_KEY = "selftest"  # Stats key for msa2's per-shape bitwise self-test results.


def _kv(d) -> str:
    return ",".join(f"{k}>={v}" for k, v in d.items()) if isinstance(d, dict) else (str(d) if d is not None else "-")


def _bitcmp_pairs(classes: dict) -> list:
    """Summarize per-shape bitwise comparison state as status fields."""
    cl = {k: v for k, v in (classes or {}).items() if isinstance(v, dict) and "state" in v}
    counts = [
        (f"classes_{st}", sum(1 for v in cl.values() if v.get("state") == st))
        for st in ("proven", "comparing", "floor", "refused")
    ]
    words = ";".join(
        f"{k}:{v.get('state')}:cand{v.get('candidates_tested', 0)}/und{v.get('undetermined', 0)}"
        f"/calls{v.get('compared_calls', 0)}/elems{v.get('compared_elems', 0)}"
        + (f":sel={str(v.get('sel')).replace(' ', '')}" if v.get("sel") is not None else "")
        for k, v in sorted(cl.items(), key=lambda kv: str(kv[0]))
    )
    return counts + [("classes", words or "-")]


def _superseded(name: str, ev: dict) -> list:
    """Return a `superseded_by` field if `pairfuse` runs the 128-channel pair stacks instead."""
    out = []
    pr = ev.get("pairfuse_report") or {}
    if name in ("pairblock", "fused_transition", "fpf_trimul", "fpf_trimul_exact", "xl_trans") and "pairfuse" in (
        pr.get("applied") or []
    ):
        out.append(("superseded_by", ((ev.get("xl_trans_idle_by") if name == "xl_trans" else None) or "pairfuse@c128")))
    return out


def lever_state(name: str, ev: dict, report: dict) -> tuple:
    """Return `(state, reason, fields)` for one optimization from the worker's statistics."""
    fb = [f for f in (report.get("levers_fallback") or []) if f.split(":")[0].strip() == name]
    if fb:
        return "skipped", _tok(fb[0].split(":", 1)[1].strip() if ":" in fb[0] else fb[0]), []
    if name in ("resid", "mask2"):
        return (
            ("on", None, []) if name in (ev.get("levers") or []) else ("skipped", "not_in_worker_env.boltz_levers", [])
        )
    if name == "rowpair_tp":  # Row-sharded multi-GPU execution, used only when n_gpu > 1.
        tr = ev.get("tp_report") or {}
        if int(report.get("n_gpu") or 1) <= 1:
            return "skipped", "n_gpu=1", []
        if not tr.get("installed"):
            return "skipped", "tp_report.installed_false", []
        calls = tr.get("calls") or {}
        return (
            "on",
            None,
            [
                ("n_gpu", tr.get("n_gpu")),
                ("sharded", ",".join(tr.get("sharded") or []) or "-"),
                ("replicated", ",".join(tr.get("replicated") or []) or "-"),
                ("trunk_rows", int(calls.get("trunk_rows", 0))),
                ("zcond_rows", int(calls.get("zcond_rows", 0))),
                ("dit_blocks_sharded", int(calls.get("dit_blocks_sharded", 0))),
                ("conf_rows", int(calls.get("conf_rows", 0))),
                ("gathers_named", int(calls.get("gathers_named", 0))),
                ("noise_sync", tr.get("sync_policy")),
                ("diff_noise", tr.get("diff_noise")),
                ("rng_bcast_corrected", int(calls.get("rng_bcast_corrected", 0))),
                ("layers", calls.get("layers", 0)),
                ("rows_tiled", (tr.get("rows_census") or {}).get("rows_tiled")),
                ("peak_alloc_gib_ranks", ev.get("tp_peaks") or "-"),
                # How ranks get input features, e.g. broadcast from rank 0.
                ("data_form", ((tr.get("msa_host") or {}).get("source") or {}).get("form") or "-"),
                # GiB of features rank 0 sent for the last batch.
                ("feats_bcast_gib", ((tr.get("msa_host") or {}).get("source") or {}).get("gib", "-")),
                # Batches whose feature hash matched on all ranks / batches checked.
                (
                    "entry_inputs_equal",
                    (
                        f"{(tr.get('guards') or {}).get('inputs_equal', 0)}/"
                        f"{(tr.get('guards') or {}).get('inputs_checked', 0)}"
                    ),
                ),
                # Rank 0 runs the affinity step and sends results to the other ranks.
                ("affinity_leg", affinity_leg.TP_FORM),
                ("rng_state_checked", (tr.get("guards") or {}).get("rng_checked", 0)),
                ("park_z_init", (tr.get("schedule") or {}).get("park_z_init", "-")),
                ("msa_host", (tr.get("schedule") or {}).get("msa_host", "-")),
                ("msa_rows", (tr.get("schedule") or {}).get("msa_rows", "-")),
                ("msa_m", (tr.get("schedule") or {}).get("msa_m", "-")),
                ("msa_cols", (tr.get("schedule") or {}).get("msa_cols", "-")),
                ("msa_m_gib", (tr.get("schedule") or {}).get("msa_m_gib", "-")),
                ("pwa_s_chunk", (tr.get("schedule") or {}).get("pwa_s_chunk", "-")),
                ("opm_b_gather_gib", (tr.get("schedule") or {}).get("opm_b_gather_gib", "-")),
                ("msa_host_cycle_gib", (tr.get("schedule") or {}).get("msa_host_cycle_gib", "-")),
                ("conf_ztrunk_entry", (tr.get("schedule") or {}).get("conf_ztrunk_entry", "-")),
                ("conf_ztrunk", (tr.get("schedule") or {}).get("conf_ztrunk", "-")),
                ("conf_ztrunk_host_gib", (tr.get("schedule") or {}).get("conf_ztrunk_host_gib", "-")),
                ("conf_pairstack", (tr.get("schedule") or {}).get("conf_pairstack", "-")),
                ("pairstack_transpose", (tr.get("schedule") or {}).get("pairstack_transpose", "-")),
                ("msa_z_entry", (tr.get("schedule") or {}).get("msa_z_entry", "-")),
                ("templ_rows", (tr.get("schedule") or {}).get("templ_rows", "ran")),
                ("feats_diet", (tr.get("schedule") or {}).get("feats_diet", "-")),
                ("feats_diet_saved_gib", (tr.get("schedule") or {}).get("feats_diet_saved_gib", "-")),
                ("dit_rows_core", (tr.get("schedule") or {}).get("dit_rows_core", "-")),
                ("dit_rows_core_served", (tr.get("schedule") or {}).get("dit_rows_core_served", "-")),
                ("dit_rows_core_stock", (tr.get("schedule") or {}).get("dit_rows_core_stock", "-")),
                ("dit_rows_core_maxdiff", (tr.get("schedule") or {}).get("dit_rows_core_maxdiff", "-")),
                ("disto_zT", (tr.get("schedule") or {}).get("disto_zT", "whole")),
                ("pde_zT", (tr.get("schedule") or {}).get("pde_zT", "whole")),
                ("zcond_released_gib", (tr.get("schedule") or {}).get("zcond_released_gib", "-")),
                ("triatt_stage", (tr.get("schedule") or {}).get("triatt_stage", "-")),
                ("triatt_stage_planes", (tr.get("schedule") or {}).get("triatt_stage_planes", "-")),
                ("triatt_stage_aside", (tr.get("schedule") or {}).get("triatt_stage_aside", "-")),
                ("errors", len(tr.get("errors") or [])),
            ],
        )
    if name == "graph_sampler":
        ok = ev.get("graph_mode") == "graph"
        # `headroom_gated` counts items that the memory-headroom check sent to the upstream sampler.
        pairs = [
            ("n_replay", ev.get("n_replay")),
            ("items", ev.get("n_items", 0)),
            ("release_min_tokens", ev.get("release_min_tokens")),
            ("released", ev.get("released")),
            ("headroom_gated", ev.get("headroom_gated")),
            ("projected_gib", (ev.get("headroom_last") or {}).get("projected_gib")),
            ("free_gib", (ev.get("headroom_last") or {}).get("free_gib")),
        ]
        if ok and ev.get("n_items") and ev.get("headroom_gated") == ev.get("n_items"):
            return "skipped", "memory_headroom", pairs
        return (
            ("on" if ok else "skipped"),
            (None if ok else _tok(f"worker_env.graph_diffusion={ev.get('graph_mode')}")),
            pairs,
        )
    if name == "dit_hoist":
        ok = str(ev.get("hoist_level") or "") not in ("", "0", "None")
        pairs = [
            ("level", ev.get("hoist_level")),
            ("captured_with_cache", ev.get("captured_with_cache")),
            ("cache_released", ev.get("cache_released")),
            ("headroom_gated", ev.get("headroom_gated")),
            ("max_tokens", ev.get("sampler_max_tokens") or "-"),
            ("token_gated", ev.get("token_gated", 0)),
        ]
        if ok and ev.get("n_items") and ev.get("headroom_gated") == ev.get("n_items"):
            return "skipped", "memory_headroom", pairs
        # Every prediction exceeded the sampler token limit.
        if ok and ev.get("n_items") and ev.get("token_gated") == ev.get("n_items"):
            return "skipped", f"above_big_tokens:{ev.get('sampler_max_tokens')}", pairs
        return ("on" if ok else "skipped"), (None if ok else "worker_env.dit_hoist_unset"), pairs
    if name == "flash_triattn":
        pb = ev.get("pairblock_report")
        if pb is not None:
            served = (pb.get("census") or {}).get("served") or {}
            ok = "flash_triattn" in (pb.get("applied") or [])
            return (
                ("on" if ok else "skipped"),
                (None if ok else "not_in_pairblock_report.applied"),
                [
                    ("core", pb.get("variant")),
                    ("flash_calls", sum(n for k, n in served.items() if k != "cueq_below_gate" and k != "cueq")),
                    ("cueq_below_gate", served.get("cueq_below_gate", 0)),
                    ("min_tokens", pb.get("min_tokens")),
                ],
            )
        r = ev.get("f2_report") or {}
        ok = ev.get("f2") is True
        tpx = ((ev.get("tp_report") or {}).get("tpx") or {}).get("triatt") or {}
        tword = str(tpx.get("word") or "")
        # With n_gpu > 1 and the flash patch inactive, the row-sharded trunk reports its own triangle-attention kernel.
        if not ok and int(report.get("n_gpu") or 1) > 1 and (tword == "flash_triattn" or tword.startswith("tier:")):
            return (
                ("on" if tpx.get("state") == "on" else "skipped"),
                (None if tpx.get("state") == "on" else _tok(tpx.get("reason") or f"rowpair_triatt_{tpx.get('state')}")),
                [("host", "rowpair_tp"), ("core", tword), ("env", tpx.get("env"))],
            )
        return (
            ("on" if ok else "skipped"),
            (None if ok else "patch_not_active"),
            [
                ("flash_calls", r.get("flash_calls", 0)),
                ("stock_calls", r.get("stock_calls", 0)),
                ("fallback", sum((r.get("exceptions") or {}).values())),
                ("min_tokens", r.get("min_tokens")),
            ],
        )
    if name == "templ_skip":  # Optimization that skips dummy templates.
        tr = ev.get("templskip_report") or {}
        ok = "templ_skip" in (tr.get("applied") or [])
        c = tr.get("census") or {}
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_templskip_report.applied"),
            [
                ("served", c.get("skipped")),
                ("templated_passes", c.get("live")),
                ("skipped", c.get("skipped")),
                ("capturing", c.get("capturing")),
                ("no_mask", c.get("no_mask")),
                ("errors", c.get("errors")),
            ],
        )
    if name == "pairblock_c64":  # Triangle attention kernel for the 64-channel template stack.
        pb = ev.get("pairblock_report") or {}
        ok = "pairblock_c64" in (pb.get("applied") or [])
        shapes = (pb.get("census") or {}).get("shapes") or {}
        c64_served = (
            sum(n for k, n in shapes.items() if str(k).split("/")[0].endswith("x64"))
            if isinstance(shapes, dict)
            else None
        )
        c64_kept = ((pb.get("census") or {}).get("fallback") or {}).get("kept_out:64x4x32", 0)
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_pairblock_report.applied"),
            [
                ("core", pb.get("variant")),
                ("c64_served", c64_served),
                ("c64_kept_out", c64_kept),
                ("min_tokens", pb.get("c64_core_min_tokens") if pb.get("variant") != "cueq" else "-"),
            ],
        )
    if name in ("rollout", "align_jacobi64", "align_aligncap", "dit_fused"):
        sr = ev.get("sampler_report") or {}
        lv = (sr.get("levers") or {}).get(name) or {}
        st = (sr.get("module") or {}).get("stats") or {}
        if name not in (sr.get("applied") or []):
            return "skipped", _tok(lv.get("reason") or "not_in_sampler_report.applied"), []
        pairs = [("word", lv.get("word"))]
        rl = (sr.get("levers") or {}).get("rollout") or {}
        if (
            name == "align_jacobi64"
            and rl.get("max_tokens")
            and st.get("calls")
            and st.get("token_gated") == st.get("calls")
            and not st.get("samples")
        ):
            return "skipped", f"above_big_tokens:{rl.get('max_tokens')}", pairs + [("rides", "rollout")]
        if name == "rollout":
            cs = st.get("capture_s") or []
            pairs += [
                ("calls", st.get("calls", 0)),
                ("samples", st.get("samples", 0)),
                ("replays", st.get("replays", 0)),
                ("captures", st.get("captures", 0)),
                ("capture_s_total", round(sum(cs), 3) if isinstance(cs, list) else cs),
                ("capture_s_max", (max(cs) if cs else 0) if isinstance(cs, list) else "-"),
                ("capture_failed", st.get("capture_failed", 0)),
                ("kabsch", st.get("kabsch")),
                ("predraw", st.get("predraw") or "-"),
                ("div_recipe", st.get("div_recipe")),
                ("scope", ",".join(f"{k}:{n}" for k, n in (st.get("scope") or {}).items()) or "-"),
                ("guard_prints", st.get("guard_prints", 0)),
                # Rollout token limit and the number of calls above it.
                ("max_tokens", lv.get("max_tokens") or "-"),
                ("token_gated", st.get("token_gated", 0)),
                (
                    "gate",
                    "ok"
                    if (sr.get("gate") or {}).get("ok")
                    else _tok((sr.get("gate") or {}).get("reason") or "refused"),
                ),
            ]
            if (
                lv.get("max_tokens")
                and st.get("calls")
                and st.get("token_gated") == st.get("calls")
                and not st.get("samples")
            ):
                return "skipped", f"above_big_tokens:{lv.get('max_tokens')}", pairs
        elif name == "dit_fused":
            ds = ((sr.get("module") or {}).get("dit") or {}).get("stats") or {}
            pairs += [
                ("numerics", f"{ds.get('gemm')}_token_transformer"),
                ("gemm", ds.get("gemm")),
                ("attn", ds.get("attn")),
                ("layers", ds.get("layers")),
                ("launches_per_layer", ds.get("launches_per_layer")),
                ("calls", ds.get("calls", 0)),
                ("served", ds.get("served", 0)),
                ("scope", ",".join(f"{k}:{n}" for k, n in (ds.get("scope") or {}).items()) or "-"),
                ("packs", ds.get("packs", 0)),
                ("pack_gib_last", ds.get("pack_gib")),
                ("weights_mib", ds.get("weights_mib")),
                ("weights", ds.get("weights") or "resident"),
                ("weights_builds", ds.get("weights_builds", "-")),
                (
                    "host",
                    (
                        "eager"
                        if ((sr.get("levers") or {}).get("rollout") or {}).get("state") != "on"
                        or (st.get("calls") and st.get("token_gated") == st.get("calls"))
                        # Which loop ran the DiT: captured rollout, upstream eager loop, or both.
                        else "rollout"
                        if not st.get("token_gated")
                        else "rollout+eager"
                    ),
                ),
                ("out_dtype_probe", ds.get("out_dtype_probe")),
                ("mask_fold", ds.get("mask_fold")),
                (
                    "gate",
                    "ok"
                    if (sr.get("gate") or {}).get("ok")
                    else _tok((sr.get("gate") or {}).get("reason") or "refused"),
                ),
            ]
        return "on", None, pairs
    if name in ("dit_par", "dit_mask", "dit_sba", "dit_smx", "dit_glue"):
        dr = ev.get("ditexact_report") or {}
        c = dr.get("census") or {}
        g = dr.get("gate") or {}
        if name in (dr.get("refused") or {}):  # Not supported on this GPU.
            return (
                "off",
                _tok(str(dr["refused"][name])),
                [
                    ("words", ",".join(dr.get("words") or []) or "-"),
                    ("cc_refused", dict(sorted((c.get("cc_refused") or {}).items()))),
                ],
            )
        ok = name in (dr.get("applied") or [])
        pairs = [
            ("words", ",".join(dr.get("words") or []) or "-"),
            ("installed", c.get("installed", 0)),
            ("calls", c.get("calls", 0)),
            ("calls_par", c.get("calls_par", 0)),
            ("mask_skipped", c.get("mask_skipped", 0)),
            ("mask_applied", c.get("mask_applied", 0)),
            ("sba_fused", c.get("sba_fused", 0)),
            ("sba_torch_by", dict(sorted((c.get("sba_torch_by") or {}).items()))),
            ("smx_fused", c.get("smx_fused", 0)),
            ("smx_bitcmp", dict(sorted((c.get("smx_bitcmp") or {}).items()))),
            ("smx_declined_by", dict(sorted((c.get("smx_declined_by") or {}).items()))),
            ("glue_fused", c.get("glue_fused", 0)),
            ("glue_bitcmp", dict(sorted((c.get("glue_bitcmp") or {}).items()))),
            ("glue_declined_by", dict(sorted((c.get("glue_declined_by") or {}).items()))),
            ("cc_refused", dict(sorted((c.get("cc_refused") or {}).items()))),
            ("calls_prev", c.get("calls_prev", 0)),
            ("class_forward_by", dict(sorted((c.get("prev_by") or {}).items()))),
            ("capturing_calls", c.get("capturing_calls", 0)),
            ("n_spath", (dr.get("tune") or {}).get("n_spath")),
            ("prefetch", (dr.get("tune") or {}).get("prefetch")),
            ("idle", bool(g.get("idle"))),
            ("gate", "ok" if g.get("ok") else "refused"),
        ]
        return ("on" if ok else "skipped"), (None if ok else "not_in_ditexact_report.applied"), pairs
    if name in ("atom_keys_gather", "atom_glue_hoist", "atom_fused", "atom_gemm"):
        ar = ev.get("atom_report") or {}
        ok = name in (ar.get("applied") or [])
        unit = {"atom_keys_gather": "keys", "atom_glue_hoist": "glue", "atom_fused": "fused", "atom_gemm": None}[name]
        if unit is None:
            return (
                ("on" if ok else "skipped"),
                (None if ok else "not_in_atom_report.applied"),
                [
                    ("word", ar.get("gemm")),
                    ("numerics", f"{ar.get('gemm')}_atom_operands"),
                    ("gate", "ok" if (ar.get("gate") or {}).get("ok") else "refused"),
                ],
            )
        c = ((ar.get("units") or {}).get(unit) or {}).get("census") or {}
        mod = ar.get("module") or {}
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_atom_report.applied"),
            [
                ("served", c.get("served", 0)),
                ("fallback", sum((c.get("fallback_by") or {}).values())),
                ("fallback_by", dict(sorted((c.get("fallback_by") or {}).items()))),
                ("errors", sum((c.get("errors") or {}).values())),
                ("installed", c.get("installed", 0)),
                ("refreshes", mod.get("refreshes")),
                ("gate", "ok" if (ar.get("gate") or {}).get("ok") else "refused"),
            ]
            + (
                [
                    ("gemm", ar.get("gemm")),
                    ("release", ar.get("release") or "graph"),
                    ("releases", mod.get("releases", 0)),
                    ("resident_mb", (mod.get("last") or {}).get("resident_mb")),
                ]
                if unit == "fused"
                else []
            ),
        )
    if name == "graph_trunk":  # Trunk CUDA graphs.
        ar = ev.get("graph_report") or {}
        c = ar.get("census") or {}
        g = ar.get("gate") or {}
        ok = "graph_trunk" in (ar.get("applied") or [])
        tot = lambda w: sum(v for u in c.values() for k_, v in u.items() if k_ == w)  # noqa: E731
        eager = {k_: v for u in c.values() for k_, v in u.items() if k_.startswith("eager:")}
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_graph_report.applied"),
            [
                ("units", ",".join(ar.get("units") or []) or "-"),
                ("replayed", tot("replayed")),
                ("captured", tot("captured")),
                ("eager", sum(eager.values())),
                ("eager_by", dict(sorted((k_[6:], v) for k_, v in eager.items()))),
                ("capture_s", ar.get("capture_s_total")),
                ("pool_gib_max", ar.get("pool_gib_max")),
                ("evicted", ar.get("generations_evicted")),
                ("min_tokens", ar.get("min_tokens")),
                ("max_tokens", ar.get("max_tokens")),
                ("errors", sum((ar.get("errors") or {}).values())),
                (
                    "templ_served",
                    (c.get("templ") or {}).get("served", 0) if "templ" in (ar.get("units") or []) else "-",
                ),
                # Whether each CUDA graph captured the upstream or `pairfuse` forward.
                ("bodies", ",".join(f"{u}:{b}" for u, b in sorted((ar.get("bodies") or {}).items())) or "stock"),
                (
                    "mask_predicate",
                    ar.get("mask_predicate")
                    if any(str(b) != "stock" for b in (ar.get("bodies") or {}).values())
                    else "-",
                ),
                (
                    "primed_missing",
                    ar.get("primed_missing")
                    if any(str(b) != "stock" for b in (ar.get("bodies") or {}).values())
                    else "-",
                ),
                ("idle", bool(g.get("idle"))),
                ("gate", "ok" if g.get("ok") else "refused"),
            ],
        )
    if name == "pairfuse":
        pr = ev.get("pairfuse_report") or {}
        c = pr.get("census") or {}
        g = pr.get("gate") or {}
        ok = "pairfuse" in (pr.get("applied") or [])
        served = c.get("served") or {}
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_pairfuse_report.applied"),
            (
                [
                    ("residency", pr.get("residency") or pr.get("variant")),
                    ("numerics", f"{pr.get('residency') or pr.get('variant')}_pair_residency"),
                    ("providers", pr.get("providers")),
                    ("served", sum(served.values()) if isinstance(served, dict) else served),
                    ("served_by", dict(sorted(served.items())) if isinstance(served, dict) else served),
                    ("layers", c.get("layers")),
                    ("noseq_layers", c.get("noseq_layers")),
                    ("fallback", sum((c.get("fallback") or {}).values())),
                    ("fallback_by", dict(sorted((c.get("fallback") or {}).items()))),
                    ("sites", dict(sorted((c.get("sites") or {}).items()))),
                    ("mask_real", c.get("mask_real")),
                    ("errors", sum((c.get("errors") or {}).values())),
                ]
                + (
                    [("core_cells", _tok(";".join(f"{k}={v}" for k, v in sorted((c.get("core_cells") or {}).items()))))]
                    if c.get("core_cells")
                    else []
                )
                + (
                    [("handed", _tok(";".join(f"{k}={v}" for k, v in sorted((c.get("handed") or {}).items()))))]
                    if c.get("handed")
                    else []
                )
                + (
                    [
                        (
                            "core_routes",
                            _tok(";".join(f"{k}={v}" for k, v in sorted((c.get("core_routes") or {}).items()))),
                        )
                    ]
                    if c.get("core_routes")
                    else []
                )
                + [("idle", bool(g.get("idle"))), ("gate", "ok" if g.get("ok") else "refused")]
            ),
        )
    if name in ("waste_chunkcast", "waste_opmmask", "waste_opmdiv", "waste_ctorskip"):
        wr = ev.get("waste_report") or {}
        m = wr.get("module") or {}
        unit = name[len("waste_") :]
        st_ = (m.get("state") or {}).get(unit) or {}
        stats = m.get("stats") or {}
        g = wr.get("gate") or {}
        if name not in (wr.get("applied") or []):
            return "skipped", "not_in_waste_report.applied", []
        if st_.get("state") == "skipped":
            return (
                "skipped",
                _tok(st_.get("reason") or "|".join(st_.get("skipped") or []) or "stepped_aside_by_name"),
                [("over", dict(m.get("over") or {}))],
            )
        if st_.get("state") != "on":
            return "skipped", _tok(f"waste_state:{st_.get('state')}"), []
        if unit == "chunkcast":
            pairs = [
                ("patched", ",".join(x.split("(")[0] for x in (st_.get("patched") or [])) or "-"),
                ("skipped", "|".join(st_.get("skipped") or []) or "-"),
                ("transition_chunked", stats.get("transition_chunked_calls", 0)),
                ("pwa_chunked", stats.get("pwa_chunked_calls", 0)),
                ("opm_chunked", stats.get("opm_chunked_calls", 0)),
                (
                    "delegated",
                    stats.get("transition_delegated_calls", 0)
                    + stats.get("pwa_delegated_calls", 0)
                    + stats.get("opm_delegated_calls", 0),
                ),
                (
                    "casts_hoisted",
                    stats.get("transition_cast_hoisted", 0)
                    + stats.get("pwa_cast_hoisted", 0)
                    + stats.get("opm_cast_hoisted", 0),
                ),
                ("over", dict(m.get("over") or {})),
            ]
        elif unit == "opmmask":
            pairs = [
                ("opm_chunked", stats.get("opm_chunked_calls", 0)),
                ("nummask_computed", stats.get("opm_nummask_computed", 0)),
                ("nummask_reused", stats.get("opm_nummask_reused", 0)),
                ("cache_entries", m.get("nummask_entries")),
            ]
        elif unit == "opmdiv":
            pairs = [("opm_chunked", stats.get("opm_chunked_calls", 0)), ("div_out", stats.get("opm_div_out", 0))]
        else:  # ctorskip
            pairs = [
                ("scope", "process_start"),
                ("calls", stats.get("ctorskip_calls", 0)),
                ("elements", stats.get("ctorskip_elements", 0)),
            ]
        return (
            "on",
            None,
            pairs
            + [("idle", bool(g.get("idle"))), ("gate", "ok" if g.get("ok") else _tok(g.get("reason") or "refused"))],
        )
    if name == "exactln_resid":  # Fused residual add and LayerNorm.
        ar = ev.get("exactln_report") or {}
        c = ar.get("census") or {}
        g = ar.get("gate") or {}
        served = c.get("served") or {}
        ok = "exactln_resid" in (ar.get("applied") or [])
        fused = sum(n for k_, n in served.items() if str(k_).startswith("resid:")) if isinstance(served, dict) else 0
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_exactln_report.applied"),
            [
                ("fused", fused),
                ("ln_taken", (served or {}).get("resid_ln_taken", 0) if isinstance(served, dict) else 0),
                ("ln_unused", (c.get("fallback") or {}).get("resid_ln_unused", 0)),
                ("below_min_numel", (c.get("fallback") or {}).get("resid_below_min_numel", 0)),
                ("gate", "ok" if g.get("ok") else "refused"),
            ],
        )
    if name == "msa_pwa_exact":  # Exact fused pair-weighted averaging.
        mr2 = ev.get("msa2_report") or {}
        st_ = (mr2.get("units") or {}).get("pwa2x") or {}
        if "pwa2x" not in (mr2.get("applied") or []) or st_.get("state", "on") != "on":
            return "skipped", _tok(st_.get("reason") or "not_in_msa2_report.applied"), []
        c = mr2.get("pwa2_census") or {}
        cl = c.get("classes") or {}
        return (
            "on",
            None,
            [
                ("mode", "exact"),
                ("served", c.get("served", 0)),
                ("compared", c.get("compared", 0)),
                ("undetermined", c.get("undetermined", 0)),
                ("calls", c.get("calls", 0)),
                ("fallback", c.get("fallback", 0)),
                ("fallback_by", dict(sorted((c.get("fallback_by") or {}).items()))),
                ("floor", _kv(c.get("floor"))),
                ("lock", _kv(c.get("lock"))),
            ]
            + _bitcmp_pairs(cl),
        )
    if name in ("msa_trans2", "msa_trans2_exact"):
        mr2 = ev.get("msa2_report") or {}
        unit = "trans2" if name == "msa_trans2" else "trans2x"
        st_ = (mr2.get("units") or {}).get(unit) or {}
        c = mr2.get("trans2_census") or {}
        sc = c.get(MSA2_BITCMP_KEY) or {}
        if unit not in (mr2.get("applied") or []):
            return "skipped", _tok(st_.get("reason") or "not_in_msa2_report.applied"), []
        if st_.get("state", "on") != "on":
            return "skipped", _tok(st_.get("reason") or f"msa2_state:{st_.get('state')}"), []
        pairs = [
            ("mode", st_.get("mode")),
            ("served", c.get("served", 0)),
            ("calls", c.get("calls", 0)),
            ("fallback", c.get("fallback", 0)),
            ("fallback_by", dict(sorted((c.get("fallback_by") or {}).items()))),
        ]
        if unit == "trans2x":
            pairs += [
                ("compared", c.get("compared", 0)),
                ("floor", _kv(c.get("floor"))),
                ("lock", _kv(c.get("lock"))),
            ] + _bitcmp_pairs(sc)
        else:
            pairs.append(("numerics", "fused_rounding"))
        return "on", None, pairs
    if name in ("dit_tf32", "dit_bf16", "dit_attn_bf16", "seq_bf16"):
        pr_ = ev.get("precision_report") or {}
        u = (pr_.get("units") or {}).get(name) or {}
        c = u.get("census") or {}
        g = pr_.get("gate") or {}
        if u.get("state") == "off":  # Disabled by BOLTZ_PRECISION=off:<unit>, so upstream code runs.
            return "off", "ablation", [("switch", f"BOLTZ_PRECISION=off:{name}")]
        ok = name in (pr_.get("applied") or [])
        served_key = "attn_calls" if name == "seq_bf16" else "calls"
        pairs = (
            [("served", c.get(served_key, 0))]
            + [(k_, c[k_]) for k_ in sorted(c) if k_ not in (served_key, "facts")]
            + [(k_, _tok(v_)) for k_, v_ in sorted((c.get("facts") or {}).items())]
            + [
                ("idle", name in (g.get("idle_units") or [])),
                ("gate", "ok" if g.get("ok") else _tok(g.get("reason") or "refused")),
            ]
        )
        return ("on" if ok else "skipped"), (None if ok else "not_in_precision_report.applied"), pairs
    if name in ("condproj", "tfeat", "tdummy"):
        cr_ = ev.get("conf_report") or {}
        c = (cr_.get("census") or {}).get(name) or cr_.get("census") or {}
        g = cr_.get("gate") or {}
        ok = name in (cr_.get("applied") or [])
        pairs = [
            (k_, c.get(k_))
            for k_ in (
                "calls", "token_lists_fused", "atom_lists_fused", "layers_folded", "featurize_computed",
                "featurize_reused", "forwards", "elided", "live", "rng_draws_replayed",
            )
            if isinstance(c, dict) and k_ in c
        ]
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_conf_report.applied"),
            pairs + [("gate", "ok" if g.get("ok") else _tok(g.get("reason") or "refused"))],
        )
    if name == "triattn_exact":
        xr = ev.get("triattn_exact_report") or {}
        c = xr.get("census") or {}
        g = xr.get("gate") or {}
        f_ = xr.get("facts") or {}
        kc = c.get("kernel") or {}
        ok = name in (xr.get("applied") or [])
        by = lambda d: {_tok(k): v for k, v in sorted((d or {}).items())} if d else "-"  # noqa: E731
        pairs = [
            ("word", f_.get("word") or "exact"),
            ("row", f_.get("row")),
            ("cc", f_.get("cc")),
            ("stack", f_.get("stack")),
            ("at", f_.get("at")),
        ]
        if f_.get("refused"):
            pairs += [("select_refused", f_.get("refused")), ("select_fallback", f_.get("fallback"))]
        pairs += [
            ("calls", c.get("calls", 0)),
            ("served", c.get("served", 0)),
            ("refused", by(c.get("fallback"))),
            ("errors", sum((c.get("errors") or {}).values())),
            ("rows", by(c.get("rows"))),
            ("kernel", f"{kc.get('served', 0)}/{kc.get('calls', 0)}"),
            ("kernel_refused", by(kc.get("refused"))),
            ("idle", bool(g.get("idle"))),
            ("gate", "ok" if g.get("ok") else "refused"),
        ]
        return ("on" if ok else "skipped"), (None if ok else "not_in_triattn_exact_report.applied"), pairs
    if name in ("pairblock", "fused_transition", "exactln"):
        key = {"pairblock": "pairblock_report", "fused_transition": "transition_report", "exactln": "exactln_report"}[
            name
        ]
        ar = ev.get(key) or {}
        c = ar.get("census") or {}
        g = ar.get("gate") or {}
        ok = name in (ar.get("applied") or [])
        served = c.get("served") or {}
        if name == "exactln":
            f_ = ar.get("facts") or {}
            stt = ar.get("selftest") or c.get("selftest") or {}
            extra_ = [
                ("cc", f_.get("cc")),
                ("cc_proven", f_.get("cc_proven")),
                ("bitcmp_classes", len(stt) if isinstance(stt, dict) else stt),
                (
                    "bitcmp_mismatch",
                    sum(n for w, n in (c.get("fallback") or {}).items() if str(w).startswith("bitcmp_")),
                ),
                ("provider", f_.get("provider")),
            ]
        else:
            extra_ = []
        return (
            ("on" if ok else "skipped"),
            (None if ok else f"not_in_{key}.applied"),
            [
                ("variant", ar.get("variant")),
                ("served", sum(served.values()) if isinstance(served, dict) else served),
                ("fallback", sum((c.get("fallback") or {}).values())),
                ("fallback_by", dict(sorted((c.get("fallback") or {}).items()))),
            ]
            + [
                (k_, ar[k_])
                for k_ in ("min_rows", "max_rows", "piece_rows", "pieces", "trailing")
                if ar.get(k_) is not None
            ]
            + [
                ("errors", sum((c.get("errors") or {}).values())),
                ("idle", bool(g.get("idle"))),
                ("gate", "ok" if g.get("ok") else "refused"),
            ]
            + _superseded(name, ev)
            + extra_
            + (
                [("core_cells", _tok(";".join(f"{k}={v}" for k, v in sorted((ar.get("core_cells") or {}).items()))))]
                if ar.get("core_cells")
                else []
            ),
        )
    if name in ("fpf_trimul", "fpf_trimul_exact"):
        tr = ev.get("trimul_report") or {}
        c = tr.get("census") or {}
        t_ = tr.get("tier") or {}
        ok = name in (tr.get("applied") or [])
        if not ok and (tr.get("disabled") or {}).get(name):  # The requested kernel was rejected as unsupported.
            return "skipped", _tok(tr["disabled"][name]), [("provider_word", tr.get("provider_word"))]
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_trimul_report.applied"),
            [
                ("served", c.get("served", 0)),
                ("fallback", sum((c.get("fallback") or {}).values())),
                ("fallback_by", dict(sorted((c.get("fallback") or {}).items()))),
                ("min_tokens", tr.get("min_tokens")),
            ]
            + [(k_, tr[k_]) for k_ in ("max_tokens", "provider_word") if tr.get(k_) is not None]
            + (
                [("provider", _tok(c.get("provider"))), ("kernel", _tok(c.get("kernel")))]
                if tr.get("provider_word")
                else []
            )
            + (
                [
                    ("word", t_["word"]),
                    ("row", _tok(t_.get("row") or "-")),
                    ("cell", _tok(t_.get("cell") or "-")),
                    (
                        "routes",
                        _tok(
                            "face:"
                            + (",".join(f"{k}={n}" for k, n in sorted(t_["face"].items())) or "0")
                            + ";aside:"
                            + (",".join(f"{k}={n}" for k, n in sorted((t_.get("aside") or {}).items())) or "0")
                        ),
                    ),
                ]
                if t_
                else []
            )
            + [
                ("idle", bool((tr.get("gate") or {}).get("idle"))),
                ("gate", "ok" if (tr.get("gate") or {}).get("ok") else "refused"),
            ]
            + _superseded(name, ev),
        )
    if name in ("fpf_opm", "fpf_pwa"):
        mr_ = ev.get("msa_report") or {}
        unit = "opm" if name == "fpf_opm" else "pwa"
        u = (mr_.get("units") or {}).get(unit) or {}
        c = u.get("census") or {}
        ex_ = (mr_.get("execution") or {}).get(unit)
        if ex_ == "replaced_by_rowpair":  # With n_gpu > 1 the row-sharded code computes this instead.
            return (
                "skipped",
                "replaced_by_rowpair",
                [
                    ("n_gpu", mr_.get("n_gpu")),
                    ("execution", "replaced_by_rowpair"),
                    ("statement", _tok(u.get("statement") or "rowpair.REPLACED_LEVERS")),
                ],
            )
        ok = name in (mr_.get("applied") or [])
        return (
            ("on" if ok else "skipped"),
            (None if ok else "not_in_msa_report.applied"),
            [
                ("execution", ex_ or f"executed:{c.get('calls', 0)}"),
                ("served", c.get("served", 0)),
                ("fallback", c.get("fallback", 0)),
                (
                    "errors",
                    sum((c.get("errors") or {}).values()) if isinstance(c.get("errors"), dict) else c.get("errors", 0),
                ),
                ("cfg", u.get("cfg")),
                ("tma", u.get("tma")),
            ],
        )
    if name == "writer_overlap":
        w = (ev or {}).get("writer_report") or {}
        if not w:
            return "skipped", "no_writer_report", []
        if not w.get("installed"):
            return (
                "skipped",
                _tok(str(w.get("disposition") or "not_installed").replace("skipped_by_name:", "")),
                [("execution", _tok(str(w.get("disposition") or "not_installed")))],
            )
        f = [
            ("backend", w.get("backend")),
            ("items", w.get("items", 0)),
            ("served", w.get("served", 0)),
            ("inline", w.get("inline", 0)),
        ]
        if w.get("inline_by"):
            f.append(("inline_by", ",".join(f"{k}:{v}" for k, v in sorted(w["inline_by"].items()))))
        f.append(("fallback", w.get("fallback", 0)))
        if w.get("fallback_by"):
            f.append(("fallback_by", ",".join(f"{_tok(str(k))}:{v}" for k, v in sorted(w["fallback_by"].items()))))
        f += [
            ("failed", w.get("failed", 0)),
            ("moves", w.get("moves", 0)),
            ("queued_max", w.get("queued_max", 0)),
            ("join_s", w.get("join_s")),
            ("bytes_written", w.get("bytes_written", 0)),
            ("helper_pid", w.get("helper_pid")),
            ("forked_before_cuda", w.get("forked_before_cuda")),
            ("gate", "ok" if (w.get("gate") or {}).get("ok") else "refused"),
            ("execution", _tok(f"dead:{w['dead']}") if w.get("dead") else f"executed:{w.get('served', 0)}"),
        ]
        return "on", None, f
    if name == "prefetch":
        pr = (ev or {}).get("prefetch_report") or {}
        if not pr:
            return "skipped", "no_prefetch_report", []
        if not pr.get("installed"):
            return (
                "skipped",
                _tok(str(pr.get("disposition") or "not_installed").replace("skipped_by_name:", "")),
                [("execution", _tok(str(pr.get("disposition") or "not_installed")))],
            )
        fields = [
            ("served", pr.get("served", 0)),
            ("fallback", pr.get("fallback", 0)),
            ("fallback_by", dict(sorted((pr.get("fallback_by") or {}).items()))),
            ("forks_avoided", pr.get("forks_avoided", 0)),
            ("ref_forks", pr.get("ref_forks", 0)),
            ("helper_lineage", pr.get("helper_lineage", "zygote")),
            ("forked_before_cuda", pr.get("forked_before_cuda")),
            ("bit_compare", pr.get("bit_compare")),
            ("pin", pr.get("pin")),
            ("featurize_s_total", pr.get("featurize_s_total")),
            ("gate", "ok" if (pr.get("gate") or {}).get("ok") else "refused"),
        ]
        if pr.get("refused"):
            return "refused", _tok(str(pr["refused"])), fields
        return "on", None, fields
    from .registry import MEMORY_LEVERS

    if name in MEMORY_LEVERS:
        from .stack import XL_ACTIVITY

        xr = ev.get("xl_report") or {}
        st = xr.get("stats") or {}
        xs = (xr.get("settings") or {}).get(name) or {}
        ok = name in (xr.get("applied") or [])
        partial = name in ((xr.get("exit") or {}).get("partial") or [])
        if name in XL_ACTIVITY:
            pairs = [("calls", st.get(XL_ACTIVITY[name], 0))] + [(k, xs[k]) for k in sorted(xs)]
            if name == "xl_free":
                pairs.append(("freed_gib", round((st.get("free_bytes") or 0) / 2**30, 2)))
            if name == "relpos_lazy":
                pairs += [
                    ("released_gib", round((st.get("relpos_lazy_bytes") or 0) / 2**30, 2)),
                    ("recomputed", st.get("relpos_lazy_recomputed", 0)),
                ]
        else:
            pairs = [
                ("conf", (xr.get("env") or {}).get("PYTORCH_CUDA_ALLOC_CONF")),
                ("effective", (xr.get("env") or {}).get("alloc_effective")),
            ]
        if partial:
            pairs.append(("census", "partial"))
        pairs += _superseded(name, ev)
        return ("on" if ok else "skipped"), (None if ok else "not_in_xl_report.applied"), pairs
    return "skipped", "no_evidence_rule", []


def lever_lines(mode: str, ev: dict, report: dict) -> List[str]:
    """Return one status line per optimization in the mode, plus one per disabled optimization."""
    from opt_core.report import lever_line
    from . import modes, registry

    out = []
    row = modes.resolve(mode)
    names = list(row["levers"]) + (["rowpair_tp"] if int(report.get("n_gpu") or 1) > 1 else [])
    for name in names:
        L = registry.LEVERS[name]
        state, reason, pairs = lever_state(name, ev, report)
        fields = {k: (_tok(v) if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()}) for k, v in pairs}
        out.append(
            lever_line(
                TAG,
                name,
                state,
                *fields.items(),
                reason=reason,
                impl=L["impl"],
                origin=L["origin"],
                strategy=L["strategy"],
            )
        )
    for name, why in modes.off_levers(row).items():
        L = registry.LEVERS[name]
        out.append(lever_line(TAG, name, "off", reason=why, impl=L["impl"], origin=L["origin"], strategy=L["strategy"]))
    return out


def xfer_lines(ev: dict) -> List[str]:
    """Return the prefetch featurizer's XFER line, or [] if there is none."""
    pr = (ev or {}).get("prefetch_report") or {}
    xf = pr.get("xfer") if isinstance(pr.get("xfer"), dict) else None
    if not pr.get("installed") or not xf:
        return []
    words = [f"word={_tok(str(xf.get('word') or 'not_installed'))}"] + (
        [f"min_mib={xf.get('min_mib')}"] if xf.get("word") == "auto" else []
    )
    words += [
        f"feats_gib_max={pr.get('feats_gib_max', 0)}",
        f"files_read={xf.get('files_read', 0)}",
        f"gib_read={xf.get('gib_read', 0)}",
        f"read_s={xf.get('read_s', 0)}",
        f"helper={_tok(str(xf.get('helper_word') or 'unknown'))}",
        f"helper_timeout_s={xf.get('helper_timeout_s')}",
        f"loader_timeout_s={xf.get('loader_timeout_s')}",
    ]
    if xf.get("errors"):
        words.append(f"errors={len(xf['errors'])}")
    return [f"{PREFIX} XFER lever=prefetch " + " ".join(words)]


def partial_lines(report: dict) -> list:
    """Return the PARTIAL and GATE lines printed after the APPLIED line."""
    fb = list(report.get("levers_fallback") or [])
    out = [partial_line(fb, True)] if fb else []
    out += [f"{PREFIX} GATE {k}: {v}" for k, v in (report.get("gates") or {}).items()]
    return out


def dry_run_line(report: dict) -> str:
    return (
        f"{PREFIX} DRY-RUN mode={report.get('mode')} route={report.get('route')} gpu={report.get('gpu') or '-'} "
        f"{ngpu_tokens(report.get('n_gpu', 1))} levers={_fmt(report.get('levers'))} compile={compile_token(report)} "
        f"env={' '.join(f'{k}={v}' for k, v in (report.get('env') or {}).items()) or '-'}" + card_off_token(report)
    )


def route_line(name: str, r: dict) -> str:
    """Format the line showing which files `name` and its runtime imports resolve to."""
    ri = (
        ",".join(
            f"{k}={'core' if v and v.startswith(os.path.dirname(r['core_copy'])) else (v or 'none')}"
            for k, v in sorted((r.get("runtime_imports") or {}).items())
        )
        or "-"
    )
    return f"{PREFIX.replace(']', ' route]')} {name} resolved to {r['resolved']} runtime_imports={ri}"


def not_active_line(reason: str) -> str:
    return f"{PREFIX} NOT ACTIVE: {reason}"


def say(line: str, file=None) -> None:
    print(line, file=file or sys.stdout, flush=True)


def arm_tally(mode: Optional[str], route: Optional[str], n_gpu: int = 1) -> None:
    """Arrange for a run summary to print once at process exit.

    Later calls update its fields.
    """
    _TALLY.update(mode=mode, route=route, n_gpu=int(n_gpu or 1))
    if not _TALLY["armed"]:
        _TALLY["armed"] = True
        atexit.register(_print_tally)


def count(ok: int = 0, failed: int = 0) -> None:
    _TALLY["predictions"] += ok + failed
    _TALLY["ok"] += ok
    _TALLY["failed"] += failed


def set_rc(rc: int) -> None:
    _TALLY["rc"] = rc


def tally_headroom(gated: int) -> None:
    """Count predictions that the memory-headroom check sent to the upstream sampler."""
    _TALLY["headroom_gated"] += int(gated or 0)


def headroom_word() -> str:
    """Return the `levers_headroom_gated` field for the exit summary."""
    n = int(_TALLY.get("headroom_gated") or 0)
    return f"levers_headroom_gated={','.join(HEADROOM_LEVERS)}:{n}" if n else "levers_headroom_gated=-"


def tally_line() -> str:
    return (
        f"{PREFIX} EXIT mode={_TALLY['mode']} route={_TALLY['route']} {ngpu_tokens(_TALLY['n_gpu'])} "
        f"predictions={_TALLY['predictions']} ok={_TALLY['ok']} failed={_TALLY['failed']} "
        f"rc={_TALLY['rc'] if _TALLY['rc'] is not None else '-'} {headroom_word()}"
    )


def _print_tally() -> None:
    if _TALLY["armed"] and not _TALLY["printed"]:
        _TALLY["printed"] = True
        if _TALLY["rc"] != 0 or _TALLY["ok"] != _TALLY["predictions"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            say(tally_line())
        elif _TALLY["ok"]:
            say(f"{PREFIX} Finished with {_TALLY['ok']} prediction(s).")


def tally_snapshot() -> dict:
    return {k: _TALLY[k] for k in ("mode", "route", "predictions", "ok", "failed", "rc", "headroom_gated")}


def reset_tally() -> None:
    _TALLY.update(
        armed=False,
        mode=None,
        route=None,
        n_gpu=1,
        predictions=0,
        ok=0,
        failed=0,
        rc=None,
        printed=False,
        headroom_gated=0,
    )
