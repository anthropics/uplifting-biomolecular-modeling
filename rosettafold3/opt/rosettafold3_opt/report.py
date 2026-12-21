"""Status lines and exit statistics for rosettafold3_opt, printed to stderr.

The statistics can also be written to a JSON file.
"""

from __future__ import annotations

import atexit
import re
import json
import os
import sys

from . import _core
from . import scripts as _scripts

_core_report = _core.load("report")

TAG = "rosettafold3-opt"
PREFIX = "[rosettafold3-opt]"
PREFIX_STOCK = "[rosettafold3-opt stock]"
# Fallbacks from the trunk's CUDA graph that trigger a warning.
TG_FALLBACKS_GATED = ("capture_failed", "shape_gave_up", "grad_or_off")

# Trimul fallback reason for a token count below the threshold.
TRIMUL_TOKEN_FLOOR = re.compile(r"N<\d+")
TRIMUL_TRACK_CLASS = re.compile(r"c=\d+/d=\d+")  # Trimul fallback reason for unsupported channel sizes.
TTR_ROW_FLOOR = re.compile(r"fallback:(?:M<\d+|[NI]<=?\d+\S*)")
# Transition fallback reason for channel sizes left to upstream.
TTR_CHANNEL_CLASS = re.compile(r"fallback:C=\d+,HID=\d+")


def ttr_size_decline(reason: str) -> bool:
    """Return True if a transition fallback is due to input size or model shape."""
    return bool(TTR_ROW_FLOOR.fullmatch(str(reason)) or TTR_CHANNEL_CLASS.fullmatch(str(reason)))


def trimul_size_decline(reason: str) -> bool:
    """Return True if a trimul fallback is due to input size or model shape."""
    return bool(TRIMUL_TOKEN_FLOOR.fullmatch(str(reason)) or TRIMUL_TRACK_CLASS.fullmatch(str(reason)))


def size_gated_levers(silent: list, desc: dict, desc2: dict, trunk_sizes=None) -> dict:
    """Return FlashPairformer (FPF) optimizations skipped because the input was too small."""
    out: dict = {}
    fb = {str(k): int(v) for k, v in (desc.get("fallback") or {}).items()}
    if (
        "fpf_trimul" in silent
        and not int(desc.get("served") or 0)
        and not int(desc.get("errors") or 0)
        and fb
        and any(TRIMUL_TOKEN_FLOOR.fullmatch(k) for k in fb)
        and all(trimul_size_decline(k) for k in fb)
    ):
        out["fpf_trimul"] = dict(fb)
    tr = {str(k): int(v) for k, v in ((desc2.get("counts") or {}).get("transition") or {}).items()}
    tr_fb = {k: v for k, v in tr.items() if k.startswith("fallback:")}
    tr_by_size = (
        bool(tr_fb) and any(TTR_ROW_FLOOR.fullmatch(k) for k in tr_fb) and all(ttr_size_decline(k) for k in tr_fb)
    )
    if "fpf_ttr" in silent and not any(k.startswith("served:") for k in tr) and tr_by_size:
        out["fpf_ttr"] = {k[len("fallback:") :]: v for k, v in tr_fb.items()}
    res = desc2.get("res") or {}
    if (
        "fpf_res" in silent
        and not int(res.get("fused") or 0)
        and int(res.get("unfused") or 0) > 0
        and "fpf_trimul" in out
        and tr_by_size
    ):
        out["fpf_res"] = {"unfused": int(res.get("unfused") or 0)}
    sizes = sorted(int(n) for n in (trunk_sizes or ()))
    # On small inputs, these kernels either fall back or are never called.
    for lever, sec in (("fpf_xatt", "xatt"), ("fpf_xmul", "xmul")):
        words = census_size_words(desc2.get(sec) or {})
        if lever in silent and words:
            out[lever] = words
        elif lever in silent and not census_calls(desc2.get(sec) or {}) and sizes and sizes[-1] <= LIBRARY_SMALL_N:
            out[lever] = {"unreached:I<=%d" % LIBRARY_SMALL_N: sizes[-1]}
    ex = desc2.get("smsa") or (desc2.get("msa") or {}).get("exact") or {}
    ex_fb = {str(k): int(v) for k, v in (ex.get("fallback") or {}).items()}
    if (
        "fpf_smsa" in silent
        and not int(ex.get("served") or 0)
        and ex_fb
        and all(SIZE_ROUTE_WORD.fullmatch(k) for k in ex_fb)
    ):
        out["fpf_smsa"] = ex_fb
    msa = desc2.get("msa") or {}
    units = (msa.get("counts") or {}) if isinstance(msa.get("counts"), dict) else {}
    unit_fb = {u: {str(k): int(v) for k, v in ((c or {}).get("fallback") or {}).items()} for u, c in units.items()}
    if (
        "fpf_msa" in silent
        and not int(msa.get("served") or 0)
        and unit_fb
        and all(unit_fb.values())
        and all(SIZE_ROUTE_WORD.fullmatch(k) for fb_u in unit_fb.values() for k in fb_u)
    ):
        out["fpf_msa"] = unit_fb
    return out


# Fallback reasons that depend on input size or GPU.
SIZE_ROUTE_WORD = re.compile(r"passthrough:[SNI]<=?\d+|floor:\S+|[SNI]<=?\d+\S*|rows<\d+\S*|cc\d+\.\d+:\S+")


def trunk_sizes(budget_census: dict, desc2: dict) -> list:
    """Return the sorted token counts recorded by the trunk CUDA graph optimization."""
    sizes = set()
    for k in (budget_census or {}).get("by_key") or {}:
        kind, _, n = str(k).partition(":")
        if kind in ("graphed", "skipped") and n.isdigit():
            sizes.add(int(n))
    for cap in (desc2.get("trunk_graph") or {}).get("captures") or []:
        try:
            sizes.add(int(cap.get("I")))
        except Exception:
            pass
    return sorted(sizes)


# Equals cuEquivariance's own fallback threshold (CUEQ_TRIATTN_FALLBACK_THRESHOLD /
# CUEQ_TRIMUL_FALLBACK_THRESHOLD default). At or below it, the upstream op runs its PyTorch
# reference path and the `xatt` and `xmul` kernels are not used.
LIBRARY_SMALL_N = 100


def census_calls(sec: dict) -> dict:
    """Return a describe_v2 section's nonzero integer counters, except `served`."""
    return {
        str(k): int(v)
        for k, v in sec.items()
        if k not in ("on", "served", "word", "cfg") and isinstance(v, int) and not isinstance(v, bool) and v
    }


def census_size_words(sec: dict) -> dict:
    """Return a section's counters if all are input-size fallbacks, else `{}`."""
    calls = census_calls(sec)
    if not calls or int(sec.get("served") or 0):
        return {}
    return dict(calls) if all(SIZE_ROUTE_WORD.fullmatch(k) for k in calls) else {}


def _join(items) -> str:
    return ",".join(str(x) for x in items) if items else "none"


gpu_label = _core_report.gpu_label


def _versions(rep: dict) -> str:
    up = rep.get("upstream") or {}
    c = (up.get("commit") or "")[:8] or "?"
    return f"foundry={up.get('foundry')}@{c} torch={up.get('torch')}"


def active_line(rep: dict) -> str:
    head = "DRY-RUN" if rep.get("dry_run") else ("ACTIVE" if rep.get("active") else "NOT ACTIVE")
    if not rep.get("active") and not rep.get("dry_run"):
        return f"{PREFIX} NOT ACTIVE: {rep.get('reason')}"
    extras = ""
    if rep.get("withheld"):
        from . import leversoff as _leversoff

        extras += _leversoff.token(rep["withheld"])
    if rep.get("absent"):
        from . import leversoff as _leversoff

        extras += _leversoff.absent_token(rep["absent"])
    tree = rep.get("tree_line") or "tree=?"
    tree = tree.split(" ")[0]
    fpf = rep.get("fpf") or {}
    fpf_s = f" fpf={fpf.get('arm')}" if fpf else ""
    return (
        f"{PREFIX} {head} mode={rep.get('mode')} row={rep.get('switch_line')}{fpf_s} {tree} {_versions(rep)} "
        f"gpu={gpu_label(rep.get('gpu'))} levers={_join(rep.get('levers'))} applied={rep.get('applied')}{extras}"
        + (f" reason={rep.get('reason')}" if rep.get("dry_run") and rep.get("reason") else "")
        + f" {ngpu_fields(rep)}"
    )


def ngpu_fields(rep_or_tally) -> str:
    """Return the `n_gpu=P sharding=<scheme|none>` fields for status lines."""
    ngpu = _core.load("mem.ngpu")
    p = int((rep_or_tally or {}).get("n_gpu") or 1)
    return (
        ngpu.active_fields(p, (rep_or_tally or {}).get("sharding") if p > 1 else "rowpair")
        if p > 1
        else ngpu.active_fields(1)
    )


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def print_status(line: str, problem: bool = False) -> None:
    if problem or verbose():
        print(line, file=sys.stderr, flush=True)


def print_active(rep: dict) -> None:
    print(
        active_line(rep) if verbose() or rep.get("withheld") else f"{PREFIX} Running with mode {rep.get('mode')}.",
        file=sys.stderr,
        flush=True,
    )


def print_not_active(rep: dict) -> None:
    print(f"{PREFIX} NOT ACTIVE: {rep.get('reason')}", file=sys.stderr, flush=True)


def applied_line(rep: dict) -> str:
    d = rep.get("describe") or {}
    return (
        f"{PREFIX} APPLIED rf3.graph_flags "
        + " ".join(f"{k}={v}" for k, v in d.items())
        + f" levers={_join(rep.get('levers_applied'))}"
    )


def print_applied(rep: dict) -> None:
    print_status(applied_line(rep))


def fpf_applied_line(rep: dict) -> str:
    f = rep.get("fpf") or {}
    cfg = f.get("cfg") or {}
    return (
        f"{PREFIX} FPF APPLIED arm={f.get('arm')} "
        + " ".join(f"{k}={v}" for k, v in cfg.items())
        + f" fpf_levers={_join([lv for lv in (rep.get('levers_applied') or []) if str(lv).startswith('fpf_')])}"
    )


def print_fpf_applied(rep: dict) -> None:
    print_status(fpf_applied_line(rep))


def xtr_line(rep: dict) -> str:
    x = rep.get("xtr") or {}
    routes = ",".join(f"{k}:{v}" for k, v in sorted((x.get("routes") or {}).items()))
    floor = f" floor=rows<{x['floor']}:route:prev" if x.get("floor") is not None else ""
    return (
        f"{PREFIX} XTR on={x.get('on')} construction={x.get('construction')} serve={_join(x.get('serve'))}{floor} "
        f"routes={routes} cells_sha256={(x.get('cells_sha256') or '')[:12]} prev={x.get('prev')} "
        f"executes_from={x.get('impl')}" + ("" if x.get("on") else f" reason={str(x.get('reason')).replace(' ', '_')}")
    )


def print_xtr(rep: dict) -> None:
    print_status(xtr_line(rep))


def mkdit_line(rep: dict) -> str:
    m = rep.get("mkdit") or {}
    files = ",".join(f"{k.rsplit('/', 1)[-1]}:{v[:12]}" for k, v in sorted((m.get("files_sha256") or {}).items()))
    cfg = ",".join(f"{k}={v}" for k, v in (m.get("config") or {}).items())
    g = m.get("gpu") or {}
    return (
        f"{PREFIX} MKDIT on={m.get('on')}"
        f" executes_from={m.get('impl')} files={files} min_tokens={m.get('min_tokens')} config={cfg} "
        f"gpu={str(g.get('name')).replace(' ', '_')}/cc{g.get('cc')}"
        + ("" if m.get("on") else f" reason={str(m.get('reason')).replace(' ', '_')}")
    )


def print_mkdit(rep: dict) -> None:
    print_status(mkdit_line(rep))


def kernels_line(rep: dict) -> str:
    ks = (rep.get("fpf") or {}).get("kernels") or {}
    parts = [f"{k}={v.get('resolved')}" for k, v in ks.items()]
    ri = {n: w for k, v in ks.items() for n, w in (v.get("runtime_imports") or {}).items()}
    return (
        f"{PREFIX} KERNELS routed="
        + ",".join(ks)
        + " "
        + " ".join(parts)
        + (" runtime_imports=" + ",".join(f"{n}:{w}" for n, w in ri.items()) if ri else "")
    )


def print_kernels(rep: dict) -> None:
    print_status(kernels_line(rep))


def big_line(rep: dict) -> str:
    b = rep.get("big") or {}
    return (
        f"{PREFIX} BIG base={b.get('base')} fpf_arm={b.get('fpf_arm')} "
        f"disengaged={_join(sorted(b.get('disengaged') or []))} expected={_join(b.get('expected'))} "
        f"off={_join(b.get('off_by_flag'))} on={_join(b.get('on_by_flag'))} allocator={b.get('allocator_writer')} "
        f"trigger={b.get('trigger')} applied={b.get('applied')}"
    )


def print_big(rep: dict) -> None:
    print_status(big_line(rep))


def print_mem(rep: dict) -> None:
    from . import mem as _mem

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print_status(_mem.line((rep.get("mem") or {}).get("policy"), (rep.get("mem") or {}).get("fpf_tg_max")))


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)


def fpf_probe(name: str, probe: tuple, desc: dict, desc2: dict) -> int:
    """Return the adapter counter that shows whether an FPF optimization ran."""
    kind = probe[0]
    if kind == "fpf_served":
        return int(desc.get("served") or 0)
    if kind == "fpf_count":
        counts = (desc2.get("counts") or {}).get(probe[1]) or {}
        return int(sum(int(v) for k, v in counts.items() if str(k).startswith(probe[2])))
    if kind == "fpf_v2":
        return int(((desc2.get(probe[1]) or {}).get(probe[2])) or 0)
    if kind == "fpf_v2_sum":
        sec = desc2.get(probe[1]) or {}
        return int(sum(int(sec.get(k) or 0) for k in probe[2]))
    raise ValueError(f"optimization {name}: probe {probe!r} is not an FPF probe")


KERNELS = {
    "xatt": ("triangle attention", "fpf_rf3_triattn"),
    "xmul": ("triangle multiplication", "fpf_rf3_trimul_rows"),
    "xln": ("layer norm", "fpf_rf3_ln_rows"),
    "apb_rows": ("attention with pair bias", "fpf_rf3_apb_rows"),
}
# Rejection reasons that mean a kernel failed. fast_layernorm_ext is excluded because it is normally unavailable.
FAILURE = re.compile(
    r"(?!fast_layernorm_ext)(import:(\w+\(|apb_attn)|launch:|needs_triton_gluon:|.*(Error\b|not importable))"
)


def _failed_kernels(parts: dict) -> dict:
    failed = {}
    for key, (name, module) in KERNELS.items():
        part = parts.get(key) or {}
        kinds = [
            str(getattr(x.get("call_refusal"), "kind", ""))
            for x in getattr(sys.modules.get(module), "_SEL", {}).values()
        ]
        causes = list(filter(FAILURE.match, kinds))
        if part.get("errors") or causes:
            first = part.get("errors") and getattr(sys.modules.get(module), "ERRORS", {}).get("first")
            failed[name] = first or next(iter(causes), "see ROW ERROR in the log")
    for key in (parts.get("counts") or {}).get("transition") or ():
        if cause := re.search(":((?:build_failed|import):.*)", key):
            failed["transition layers"] = cause[1]
    # opt_core's exit warning omits kernels that failed to import.
    for line in getattr(sys.modules.get("opt_core.cell_census"), "alerts", list)():
        if cause := re.match(r"NAMED_FALLBACK:trimul\|.* refused=(\S*:import:\S*)", line):
            failed.setdefault("triangle multiplication", cause[1])
    return failed


def fpf_tally(rep: dict | None) -> dict:
    """Summarize the FPF adapter's counters and which optimizations ran."""
    f = (rep or {}).get("fpf") or {}
    adp = sys.modules.get("fpf_rf3_adapter")
    out = {
        "arm": f.get("arm"),
        "applied": f.get("applied"),
        "adapter_imported": adp is not None,
        "reason": f.get("reason"),
    }
    if adp is None:
        out["ok"] = False
        out["reason"] = (
            out["reason"]
            or "fpf_rf3_adapter never imported in this process (the FPF optimization was not "
            "applied, no prediction ran here)"
        )
        return out
    try:
        desc, desc2 = dict(adp.describe()), dict(adp.describe_v2())
    except Exception as e:  # pragma: no cover
        out.update({"ok": False, "reason": f"adapter describe failed: {e!r}"})
        return out
    out["describe"] = _plain(desc)
    out["describe_v2"] = _plain(desc2)
    out["failed_kernels"] = _failed_kernels(desc2)
    from . import tgbudget as _tgb

    if _tgb.STATE["on"]:
        out["tg_budget"] = _plain(_tgb.describe())
    from .registry import LEVERS

    acted, silent, budget_skipped = [], [], []
    withheld = set((rep or {}).get("withheld") or [])
    for lv in (rep or {}).get("levers") or []:
        if not str(lv).startswith("fpf_") or lv in withheld:  # Skip optimizations disabled by MODEL_OPT_LEVERS_OFF.
            continue
        n = fpf_probe(lv, LEVERS[lv].probe, desc, desc2)
        (acted if n > 0 else silent).append(lv)
    bc = (out.get("tg_budget") or {}).get("census") or {}
    # Skipping the CUDA graph is expected if every input exceeded the token budget.
    if "fpf_tg" in silent and int(bc.get("skipped") or 0) > 0 and int(bc.get("graphed") or 0) == 0:
        silent.remove("fpf_tg")
        budget_skipped.append("fpf_tg")
        out["tg_budget_skipped"] = {
            "max_i": (out.get("tg_budget") or {}).get("max_i"),
            "by_key": _plain(bc.get("by_key") or {}),
        }
    gates = size_gated_levers(silent, desc, desc2, trunk_sizes=trunk_sizes(bc, desc2))
    size_gated = [n for n in silent if n in gates]
    silent = [n for n in silent if n not in gates]
    if gates:
        out["size_gated"] = {n: gates[n] for n in size_gated}
    from . import upstream as _upstream

    # Unused optimizations are not failures if no input reached diffusion.
    why = _upstream.no_rollout_reason() if silent else None
    unreached = list(silent) if why else []
    silent = [] if why else silent
    if unreached:
        out["unreached"] = {n: f"no_call_reached:{why}" for n in unreached}
    xln = desc2.get("xln") or {}
    if (
        "fpf_xln" in silent
        and rep.get("mode") != "big"
        and xln.get("stock_by_name")
        and not any(key.startswith("error:") for key in xln["calls"])
    ):
        silent.remove("fpf_xln")
        out["no_kernel"] = [] if "layer norm" in out["failed_kernels"] else ["fpf_xln"]
    smsa = desc2.get("smsa") or (desc2.get("msa") or {}).get("exact") or {}
    if "fpf_smsa" in silent and any(str(key).startswith("bitcmp_failed") for key in smsa.get("fallback") or ()):
        # The `fpf_smsa` kernel didn't match upstream's result bit for bit, so upstream's code ran.
        silent.remove("fpf_smsa")
    # These kernels may fall back on GPUs other than sm_80 and sm_90.
    if ((rep or {}).get("gpu") or {}).get("cc") not in (None, "8.0", "9.0"):
        silent = [n for n in silent if n not in ("fpf_xatt", "fpf_xmul", "fpf_xln")]
    tg = desc2.get("trunk_graph") or {}
    counts = desc2.get("counts") or {}
    kernel_errors = {
        f"{kind}:{k}": int(v)
        for kind, d in counts.items()
        if isinstance(d, dict)
        for k, v in d.items()
        if str(k).startswith("kernel-error")
    }
    out.update(
        {
            "served": int(desc.get("served") or 0),
            "fallback": _plain(desc.get("fallback") or {}),
            "errors": int(desc.get("errors") or 0),
            "tg_replays": int(tg.get("replays") or 0),
            "tg_fallbacks": _plain(tg.get("fallbacks") or {}),
            "kernel_errors": kernel_errors,
            "levers_acted": acted,
            "levers_silent": silent,
            "levers_budget_skipped": budget_skipped,
            "levers_size_gated": size_gated,
            "levers_unreached": unreached,
        }
    )
    reasons = []
    if f.get("applied") != "configured":
        reasons.append(f"FPF optimization not applied ({f.get('applied')})")
    if out["errors"]:
        reasons.append(f"{out['errors']} adapter error(s)")
    degraded = {k: v for k, v in out["tg_fallbacks"].items() if k in TG_FALLBACKS_GATED and v}
    if degraded:
        reasons.append("trunk-graph fallback(s): " + ",".join(f"{k}={v}" for k, v in degraded.items()))
    if kernel_errors:
        reasons.append("kernel error(s): " + ",".join(f"{k}={v}" for k, v in kernel_errors.items()))
    if silent and (rep or {}).get("mode") == "big":
        # In `big` mode, kernels that fell back on every call are expected, not failures.
        out["disengaged_by_property"] = list(silent)
    elif silent:
        reasons.append("optimization(s) that never ran: " + ",".join(silent))
    out["ok"] = not reasons
    out["reason"] = "; ".join(reasons) if reasons else None
    return out


def tally(rep: dict | None) -> dict:
    """Collect this process's counters for the exit statistics."""
    gf = sys.modules.get("rf3.graph_flags")
    _fy = sys.modules.get("foundry")
    out = {
        "mode": (rep or {}).get("mode"),
        "row": (rep or {}).get("row"),
        "graph_flags_imported": gf is not None,
        "withheld": list((rep or {}).get("withheld") or []),
        "absent": list((rep or {}).get("absent") or []),
        "cueq": (bool(getattr(_fy, "SHOULD_USE_CUEQUIVARIANCE", False)) if _fy is not None else "na"),
        "n_gpu": int((rep or {}).get("n_gpu") or 1),
        "sharding": (rep or {}).get("sharding") or "none",
    }
    if (rep or {}).get("rowpair") is not None:
        out["rowpair"] = dict(rep["rowpair"])
        rp = sys.modules.get(__name__.rsplit(".", 1)[0] + ".rowpair")
        if rp is not None and hasattr(rp, "state"):
            out["rowpair"]["state"] = rp.state()
    if (rep or {}).get("template") is not None:
        out["template"] = dict(rep["template"])
    if (rep or {}).get("fpf"):
        out["fpf"] = fpf_tally(rep)
        out["kernels"] = {
            "routed": {k: v.get("resolved") for k, v in (rep["fpf"].get("kernels") or {}).items()},
            "executed_from": rep["fpf"].get("kernels_imported"),
        }
    from . import mem as _mem

    if _mem.report() is not None:
        out["mem"] = _mem.report()
    from . import big as _big

    if _big.state() is not None:
        out["big"] = _big.state()
    if "dtk" in ((rep or {}).get("levers") or []):
        from . import dtk as _dtk

        out["dtk"] = _dtk.describe()
    if "xtr" in ((rep or {}).get("levers") or []):
        from . import pf as _pf

        out["xtr"] = _pf.describe()
    if "mkdit" in ((rep or {}).get("levers") or []):
        from . import mkdit as _mkdit

        out["mkdit"] = _mkdit.describe()
    if "hostlean" in ((rep or {}).get("levers") or []):
        from . import hostlean as _hostlean

        out["hostlean"] = _hostlean.describe()
    if "prefetch" in ((rep or {}).get("levers") or []):
        from . import prefetch as _prefetch

        out["prefetch"] = _prefetch.describe()
    if "awrite" in ((rep or {}).get("levers") or []):
        from . import awrite as _awrite

        out["awrite"] = _awrite.describe()
    if gf is not None and hasattr(gf, "levers_state"):
        out["graph_levers"] = dict(gf.levers_state())
    if "confhoist" in ((rep or {}).get("levers") or []):
        from . import confhoist as _confhoist

        out["confhoist"] = _confhoist.describe()
    if "confln" in ((rep or {}).get("levers") or []):
        from . import confhoist as _confhoist

        out["confln"] = _confhoist.describe_ln()
    if gf is not None:
        try:
            out["describe"] = dict(gf.describe())
        except Exception as e:  # pragma: no cover
            out["describe_error"] = repr(e)
        for name in ("HOIST_STATS", "LAST_CAPTURE"):
            v = getattr(gf, name, None)
            if isinstance(v, dict):
                out[name] = {
                    k: (val if isinstance(val, (int, float, str, bool, type(None))) else str(val))
                    for k, val in v.items()
                }
    from . import upstream as _upstream

    out["upstream"] = _upstream.describe()
    unreached_blocks(out)
    out["levers"] = lever_states(rep, out)
    return out


ROLLOUT_SEAM_LEVERS = ("xtr", "dtk", "mkdit")  # Optimizations hooked into the trunk or the diffusion rollout.


def unreached_blocks(out: dict) -> dict:
    """Mark rollout optimizations ok if upstream ran no rollout and they saw no calls."""
    from . import upstream as _upstream

    why = _upstream.no_rollout_reason(out.get("upstream"))
    if not why:
        return out
    for name in ROLLOUT_SEAM_LEVERS:
        b = out.get(name)
        if not isinstance(b, dict) or b.get("ok") or not b.get("on", True):
            continue
        calls = (b.get("census") or {}).get("calls")
        if calls is not None and int(calls) == 0:
            b.update(ok=True, reason=f"no_call_reached:{why}", unreached=why)
    return out


def _probe_count(lv, t: dict) -> int:
    """Return a count that is nonzero if optimization `lv` took effect."""
    kind = lv.probe[0]
    if kind == "describe":
        return int((t.get("describe") or {}).get(lv.probe[1]) == lv.probe[2])
    if kind == "stats":
        return int((t.get("HOIST_STATS") or {}).get(lv.probe[1]) or 0)
    if kind == "capture":
        cap = t.get("LAST_CAPTURE") or {}
        return int(bool(cap.get("capture_ms") or cap.get("n_replay")))
    if kind == "mem":
        return int((t.get("mem") or {}).get(lv.probe[1]) or 0)
    if kind == "dtk":
        return int((((t.get("dtk") or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind == "mkdit":
        return int((((t.get("mkdit") or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind == "xtr":
        return int((((t.get("xtr") or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind == "confhoist":
        return int((((t.get("confhoist") or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind == "hostlean":
        return int((((t.get("hostlean") or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind in ("prefetch", "awrite"):
        return int((((t.get(kind) or {}).get("census") or {}).get(lv.probe[1])) or 0)
    if kind == "graph_levers":  # The 3 below must match `graph_flags.GRAPH_WARMUP`.
        gl = t.get("graph_levers") or {}
        caps, steps = int(gl.get("captures") or 0), int(gl.get("warmup_steps") or 0)
        return int(bool(gl.get(lv.probe[1])) and caps > 1 and steps < 3 * caps)
    if kind == "confln":
        return int(((t.get("confln") or {}).get(lv.probe[1])) or 0)
    if kind == "big":
        return int((_big_per_lever(t).get(lv.probe[1]) or {}).get("ran") or 0)
    if kind == "rowpair":
        return int(bool((t.get("rowpair") or {}).get("installed")) and int(t.get("n_gpu") or 1) > 1)
    ft = t.get("fpf") or {}
    return fpf_probe(lv.name, lv.probe, ft.get("describe") or {}, ft.get("describe_v2") or {})


def _big_per_lever(t: dict) -> dict:
    """Return `big` mode's counters for each memory optimization."""
    return (((t.get("big") or {}).get("census") or {}).get("per_lever")) or {}


def _census(d):
    """Drop `=` from counter keys so each `key=value` field has a single `=`."""
    return {str(k).replace("=", ""): v for k, v in d.items()} if isinstance(d, dict) and d else None


def _evidence(name: str, t: dict) -> dict:
    """Return an optimization's counters for its status line."""
    if name == "rowpair":
        rp = t.get("rowpair") or {}
        stt = rp.get("state") or {}
        ev = {"n_gpu": t.get("n_gpu"), "sharding": t.get("sharding"), "sites": len(rp.get("sites") or []) or None}
        ev.update({k: stt.get(k) for k in ("layout", "rank", "peak_gib", "rows", "trunk_s") if stt.get(k) is not None})
        sched = stt.get("schedule") or {}
        ev.update(
            {
                k: sched[k]
                for k in ("templ_form", "templ_items", "templ_real", "templ_fill_max")
                if sched.get(k) is not None
            }
        )
        ev.update(
            {
                k: sched[k]
                for k in ("data_form", "feats_ranks_equal", "feats_digest", "feats_items", "feats_digest_excludes")
                if sched.get(k) is not None
            }
        )
        ev.update(
            {
                k: sched[k]
                for k in (
                    "apb_core", "apb_core_src", "apb_served", "apb_fallback", "apb_fallback_by", "opm_rows",
                    "opm_rows_source", "opm_row_bytes",
                )
                if sched.get(k) is not None
            }
        )
        ev.update(
            {
                k: sched[k]
                for k in (
                    "diff_cond_rows", "diff_bias_rows", "diff_q_rows", "diff_bias_cache", "diff_rows_source",
                    "dit_cache_policy", "dit_cache_gib", "dit_free_gib", "dit_cache_fit", "rank_threads", "host_slab",
                    "host_slab_gib", "conf_ztrunk_retire", "pwa_s_chunk", "pwa_qblock", "dit_rows", "dit_bias",
                    "dit_rows_core", "diff_attn_core",
                )
                if sched.get(k) is not None
            }
        )
        for _k in ("dit_rows_core", "dit_rows", "dit_bias"):  # Status line values must not contain spaces.
            if _k in ev and isinstance(ev[_k], str):
                ev[_k] = "_".join(ev[_k].split())
        if stt.get("peak_stage") is not None:  # Stage in which this rank's peak memory last rose.
            ev["peak_stage"] = stt["peak_stage"]
            ev["mem_trace"] = ";".join(f"{a}:{b}/{c}" for a, b, c in (stt.get("mem_trace") or [])) or None
        return ev
    if name.startswith("big_"):
        c = _big_per_lever(t).get(name[len("big_") :]) or {}
        return {
            "units_ran": c.get("ran", 0),
            "units_fallback": c.get("fallback", 0),
            "units_skipped": c.get("skipped", 0),
            "units_absent": c.get("absent", 0),
        }
    ft = t.get("fpf") or {}
    d2 = ft.get("describe_v2") or {}
    if name == "graph":
        cap = t.get("LAST_CAPTURE") or {}
        return {
            "capture_ms": cap.get("capture_ms"),
            "steps": cap.get("T"),
            "samples": cap.get("D"),
            "warmup": cap.get("warmup"),
        }
    if name == "hoist":
        hs = t.get("HOIST_STATS") or {}
        return {"rollouts": hs.get("rollouts", 0), "entries_last": hs.get("entries_last", 0)}
    if name == "graph_safe_ops":
        return {"describe": (t.get("describe") or {}).get("RF3_GRAPH_SAFE_OPS")}
    if name == "mem":
        m = t.get("mem") or {}
        return {"policy": m.get("policy"), "releases": m.get("releases", 0)}
    if name == "fpf_trimul":
        return {
            "executes_from": ((t.get("kernels") or {}).get("routed") or {}).get("fpf_trimul_v4"),
            "served": ft.get("served", 0),
            "fallback": _census(ft.get("fallback")),
            "errors": ft.get("errors", 0),
        }
    if name == "fpf_gflash":
        return {
            "executes_from": ((t.get("kernels") or {}).get("routed") or {}).get("flash_triattn"),
            "calls": (d2.get("counts") or {}).get("triattn") or None,
        }
    if name in ("fpf_ttr",):
        return {"calls": (d2.get("counts") or {}).get("transition") or None}
    if name in ("fpf_apb", "fpf_sapb"):
        return {"calls": (d2.get("counts") or {}).get("apb") or None}
    if name == "fpf_tg":
        tg = d2.get("trunk_graph") or {}
        ev = {
            "replays": tg.get("replays", 0),
            "n_graphs": tg.get("n_graphs", 0),
            "fallbacks": _census(tg.get("fallbacks")),
        }
        b = ft.get("tg_budget") or {}
        if b.get("on"):
            c = b.get("census") or {}
            ev.update({"budget_max_i": b.get("max_i"), "graphed": c.get("graphed", 0), "skipped": c.get("skipped", 0)})
        return ev
    if name == "fpf_res":
        r = d2.get("res") or {}
        return {"fused": r.get("fused", 0), "unfused": r.get("unfused", 0)}
    if name == "fpf_dattn":
        da = d2.get("dattn") or {}
        return {"calls": da.get("calls", 0), "fallback": da.get("fallback", 0)}
    if name == "dtk":
        dk = t.get("dtk") or {}
        c = dk.get("census") or {}
        ev = {
            "executes_from": dk.get("impl"),
            "bias": dk.get("bias"),
            "served": c.get("served", 0),
            "fallback": c.get("fallback", 0),
        }
        if c.get("fallback_by"):
            ev["fallback_by"] = _census(dict(sorted(c["fallback_by"].items())))
        ev.update({"min_tokens": dk.get("min_tokens"), "gated": c.get("gated", 0), "calls": c.get("calls", 0)})
        return ev
    if name == "mkdit":
        mk = t.get("mkdit") or {}
        c = mk.get("census") or {}
        files = (
            ",".join(f"{k.rsplit('/', 1)[-1]}:{str(v)[:12]}" for k, v in sorted((mk.get("files_sha256") or {}).items()))
            or None
        )
        return {
            "executes_from": mk.get("impl"),
            "files": files,
            "served": c.get("served", 0),
            "samples": c.get("samples", 0),
            "hoists": c.get("hoists", 0),
            "min_tokens": mk.get("min_tokens"),
            "gated": c.get("gated", 0),
            "calls": c.get("calls", 0),
        }
    if name == "xtr":
        xk = t.get("xtr") or {}
        c = xk.get("census") or {}
        ev = {
            "executes_from": xk.get("impl"),
            "construction": xk.get("construction"),
            "serve": ",".join(xk.get("serve") or []),
            "served": c.get("served", 0),
            "routed": c.get("routed", 0),
            "fallback": c.get("fallback", 0),
            "calls": c.get("calls", 0),
        }
        if xk.get("floor") is not None:
            ev["floor"] = xk["floor"]
            ev["routed_floor"] = c.get("routed_floor", 0)
        ev["by_key"] = _census(dict(sorted((c.get("by_key") or {}).items())))
        return ev
    if name == "confln":
        c = t.get("confln") or {}
        return {"calls": c.get("calls"), "eps": c.get("eps")} if c else {}
    if name == "confhoist":
        from . import confhoist as _confhoist

        return dict(_confhoist.lever_tokens(t.get("confhoist") or None)) if t.get("confhoist") else {}
    if name == "hostlean":
        from . import hostlean as _hostlean

        return dict(_hostlean.lever_tokens(t.get("hostlean") or None)) if t.get("hostlean") else {}
    if name == "prefetch":
        from . import prefetch as _prefetch

        return dict(_prefetch.lever_tokens(t.get("prefetch") or None)) if t.get("prefetch") else {}
    if name == "awrite":
        from . import awrite as _awrite

        return dict(_awrite.lever_tokens(t.get("awrite") or None)) if t.get("awrite") else {}
    if name == "warm":
        gl = t.get("graph_levers") or {}
        return {"captures": gl.get("captures"), "warmup_steps": gl.get("warmup_steps")} if gl else {}
    return {}


def lever_states(rep, t: dict) -> dict:
    """Return the state, reason and counters of each registered optimization."""
    from .registry import IMPL_OF, LEVERS

    selected = set((rep or {}).get("levers") or [])
    mem_policy = (t.get("mem") or {}).get("policy")
    if mem_policy not in (None, "off"):
        selected.add("mem")  # The memory policy is applied separately from the mode's optimizations.
    owned = ((rep or {}).get("big") or {}).get("site_owned") or ((t.get("big") or {}).get("site_owned") or {})
    for x in (t.get("big") or {}).get("levers") or []:
        if x not in owned:  # Optimizations overridden by another one are reported as off.
            selected.add("big_" + x)
    ran = bool(t.get("graph_flags_imported"))
    withheld = set((rep or {}).get("withheld") or t.get("withheld") or [])
    out = {}
    for name, lv in LEVERS.items():
        impl, origin = IMPL_OF[name]
        st = {"strategy": lv.strategy, "kit": lv.kit, "impl": impl, "origin": origin}
        if name in withheld:  # Disabled for this run by MODEL_OPT_LEVERS_OFF.
            st.update({"state": "off", "reason": "withheld"})
        elif name not in selected:
            short = name[len("big_") :] if name.startswith("big_") else name
            st.update(
                {
                    "state": "off",
                    "reason": (
                        "not_wired"
                        if not lv.wired
                        else str(owned[short]).split(" — ")[0]
                        if short in owned
                        else (
                            "n_gpu:1"
                            if name == "rowpair" and t.get("mode") == "big"
                            else f"not_in_mode:{t.get('mode')}"
                        )
                    ),
                }
            )
        elif not ran:
            st.update({"state": "skipped", "reason": "no_fold"})
        elif isinstance(t.get(name), dict) and t[name].get("conflict"):
            st.update({"state": "off", "reason": f"conflict:{t[name]['conflict']}"})
        elif _probe_count(lv, t) > 0:
            st.update({"state": "on"}, **_evidence(name, t))
        elif name in ("dtk", "mkdit") and ((t.get(name) or {}).get("census") or {}).get("calls"):
            st.update({"state": "skipped", "reason": "below_gate"}, **_evidence(name, t))
        elif name in ((t.get("fpf") or {}).get("levers_size_gated") or []):
            st.update({"state": "skipped", "reason": "below_gate"}, **_evidence(name, t))
        elif name == "xtr" and (t.get("xtr") or {}).get("below_floor"):
            st.update({"state": "skipped", "reason": "below_floor"}, **_evidence(name, t))
        elif name in ((t.get("fpf") or {}).get("levers_unreached") or []) or (
            isinstance(t.get(name), dict) and t[name].get("unreached")
        ):
            from . import upstream as _upstream

            st.update(
                {
                    "state": "skipped",
                    "reason": (
                        "no_call_reached:"
                        f"{(t.get(name) or {}).get('unreached') or _upstream.no_rollout_reason(t.get('upstream'))}"
                    ),
                },
                **_evidence(name, t),
            )
        else:
            from . import upstream as _upstream

            why = _upstream.no_rollout_reason(t.get("upstream"))
            st.update(
                {"state": "skipped", "reason": (f"no_call_reached:{why}" if why else f"probe_zero:{lv.probe[0]}")},
                **_evidence(name, t),
            )
        out[name] = st
    return out


LEVER_META = ("strategy", "kit", "impl", "origin", "state", "reason")


def lever_lines(t: dict) -> list:
    """Format one status line per registered optimization, in opt_core's format."""
    lines = []
    for name, st in (t.get("levers") or {}).items():
        # `lever_line` rejects values containing spaces.
        st = {k: v and "_".join(_core_report.kv((k, v)).partition("=")[2].split()) for k, v in st.items()}
        evidence = [(k, v) for k, v in st.items() if k not in LEVER_META]
        lines.append(
            _core_report.lever_line(
                TAG,
                name,
                st.get("state"),
                ("strategy", st.get("strategy")),
                *evidence,
                reason=st.get("reason"),
                impl=st.get("impl"),
                origin=st.get("origin"),
            )
        )
    return lines


PARTS = {
    "fpf": "some of the trunk's optimizations",
    "xtr": "the transition kernel",
    "dtk": "the diffusion attention kernel",
    "mkdit": "the diffusion kernel",
    "confhoist": "the confidence head's cache",
    "confln": "the confidence head's faster layer norm",
    "big": "some of big mode's memory savings",
}
# These reasons can mean a wrong result.
UNSAFE = re.compile("stale_operands|cache_unbounded|mkdit error|ran while disabled")


def only_memory_lost(verdict: dict, n_gpu: int) -> bool:
    # On several GPUs, fallbacks other than `feature_park` could run upstream's code on one GPU's share of the rows.
    return (n_gpu == 1 or set(verdict["partial"]) == {"feature_park"}) and not UNSAFE.search(
        str(verdict.get("reasons"))
    )


def lost(t: dict) -> dict:
    fpf = t.get("fpf") or {}
    if t.get("as_stock") or not _predicted(t):
        return {}
    if fpf and not (fpf.get("applied") == "configured" and "describe_v2" in fpf):
        return {}
    names = () if t.get("raised") else [name for name in PARTS if name != "big"]
    found = {name: str(t[name].get("reason")) for name in names if (t.get(name) or {}).get("ok") is False}
    big = t.get("big") or {}
    # A model with no confidence head records its optimizations without counting any units.
    ran = big.get("units") or big.get("census") and t.get("raised") is False
    if ran and (big.get("exit") or {}).get("partial") and only_memory_lost(big["exit"], t.get("n_gpu")):
        found["big"] = "; ".join(f"{name}: {why}" for name, why in big["exit"]["reasons"].items())
    return {name: why for name, why in found.items() if not UNSAFE.search(why)}


def _predicted(t: dict) -> bool:
    return bool((t.get("HOIST_STATS") or {}).get("rollouts") or (t.get("upstream") or {}).get("items"))


def loss_warnings(t: dict) -> list:
    # A model with no confidence head doesn't need that head's optimizations.
    causes = {PARTS[name]: why for name, why in lost(t).items() if "auxiliary_heads was never imported" not in why}
    for name, why in (t.get("fpf") or {}).get("failed_kernels", {}).items():
        if "OutOfMemoryError" not in why:  # Don't report out-of-memory errors as kernel failures.
            causes[f"the kernel for {name}"] = why
    # In multi-GPU runs, these fields show that a kernel fell back.
    schedule = ((t.get("rowpair") or {}).get("state") or {}).get("schedule") or {}
    fields = " ".join(
        f"{key}={schedule[key]}" for key in ("dit_rows", "dit_bias", "apb_fallback_by") if schedule.get(key)
    )
    if re.search(r"dit_rows=\S*stock:|dit_bias=\S*engine:\D|apb_fallback_by=", fields):
        causes["an attention kernel"] = fields
    hide = _core.load("lost").hide_secrets
    return [
        f"{PREFIX} WARNING this run went on without {what} ({' '.join(hide(why).split())[:300]}). "
        + ("That uses more GPU memory." if what == PARTS["big"] else "Slower code did that work.")
        for what, why in causes.items()
    ]


def _shows_counters(t: dict) -> bool:
    """Return whether to print optimization statistics."""
    failed = any((t.get(name) or {}).get("ok") is False for name in PARTS.keys() - lost(t).keys())
    return verbose() or failed and _predicted(t) and not t.get("as_stock")


def print_lever_lines(t: dict) -> None:
    for line in loss_warnings(t):
        _core_report.emit(line)
    parts = (t.get("fpf") or {}).get("describe_v2") or {}
    if any(str(key).startswith("bitcmp_failed") for key in (parts.get("smsa") or {}).get("fallback") or ()):
        _core_report.emit(
            f"{PREFIX} NOTE the MSA kernel did not match the original code bit for bit on at least one input, so the "
            "slower original code was used there. Results are unaffected."
        )
    for name in ("hostlean", "prefetch", "awrite"):
        part = t.get(name) or {}
        if part.get("reason") and not (part.get("installed") or part.get("conflict")):
            _core_report.emit(
                f"{PREFIX} WARNING optimization {name} was not used ({part['reason']}). This only affects speed."
            )
    for name in (t.get("fpf") or {}).get("no_kernel", ()):
        _core_report.emit(
            f"{PREFIX} NOTE optimization {name} has no kernel for this GPU and PyTorch version, so PyTorch's own "
            "layer norm was used instead"
        )
    for ln in lever_lines(t) if _shows_counters(t) else ():
        _core_report.emit(ln)


def fpf_tally_line(ft: dict) -> str:
    return (
        f" fpf={ft.get('arm')} served={ft.get('served', 0)} "
        f"fallback={json.dumps(ft.get('fallback') or {}, sort_keys=True)} "
        f"errors={ft.get('errors', 0)} tg_replays={ft.get('tg_replays', 0)} "
        f"tg_fallbacks={json.dumps(ft.get('tg_fallbacks') or {}, sort_keys=True)} "
        f"kernel_errors={json.dumps(ft.get('kernel_errors') or {}, sort_keys=True)} "
        f"levers_acted={_join(ft.get('levers_acted'))} "
        f"levers_silent={_join(ft.get('levers_silent'))} ok={ft.get('ok')}"
        + (
            f" disengaged_by_property={_join(ft.get('disengaged_by_property'))}"
            if ft.get("disengaged_by_property")
            else ""
        )
        + (
            (
                f" levers_budget_skipped={_join(ft.get('levers_budget_skipped'))}(max_i="
                f"{(ft.get('tg_budget_skipped') or {}).get('max_i')},"
                f"{','.join(f'{k}={v}' for k, v in sorted(((ft.get('tg_budget_skipped') or {}).get('by_key') or {}).items()))})"
            )
            if ft.get("levers_budget_skipped")
            else ""
        )
        + (
            " levers_unreached="
            + ";".join(f"{n}({(ft.get('unreached') or {}).get(n)})" for n in ft["levers_unreached"])
            if ft.get("levers_unreached")
            else ""
        )
        + (
            " levers_size_gated="
            + ";".join(
                f"{n}({','.join(f'{k}={v}' for k, v in sorted(((ft.get('size_gated') or {}).get(n) or {}).items()))})"
                for n in ft["levers_size_gated"]
            )
            if ft.get("levers_size_gated")
            else ""
        )
        + (f" reason={ft.get('reason')}" if ft.get("reason") else "")
    )


def tally_line(t: dict) -> str:
    fpf_s = fpf_tally_line(t["fpf"]) if t.get("fpf") else ""
    if t.get("withheld"):
        from . import leversoff as _leversoff

        fpf_s += _leversoff.token(t["withheld"])
    if t.get("absent"):
        from . import leversoff as _leversoff

        fpf_s += _leversoff.absent_token(t["absent"])
    if not t.get("graph_flags_imported"):
        return (
            f"{PREFIX} EXIT mode={t.get('mode')}: rf3.graph_flags never imported in this process "
            "(no prediction ran here)" + fpf_s + f" {ngpu_fields(t)}"
        )
    hs = t.get("HOIST_STATS") or {}
    cap = t.get("LAST_CAPTURE") or {}
    d = t.get("describe") or {}
    up = t.get("upstream") or {}
    from . import upstream as _upstream

    why = _upstream.no_rollout_reason(up) if up else None
    # Add upstream counts only if an input stopped early or none reached diffusion.
    up_s = (
        (
            f" upstream=items:{up.get('items', 0)},early_stopped:{up.get('early_stopped', 0)},rolled_out:"
            f"{up.get('rolled_out', 0)}" + (f",no_rollout:{why}" if why else "")
        )
        if why or int(up.get("early_stopped") or 0)
        else ""
    )
    return (
        f"{PREFIX} EXIT mode={t.get('mode')} rollouts={hs.get('rollouts', 0)} entries_last={hs.get('entries_last', 0)} "
        f"capture={json.dumps(cap, sort_keys=True) if cap else 'none'} describe={json.dumps(d, sort_keys=True)}"
        + fpf_s
        + up_s
        + f" {ngpu_fields(t)}"
    )


def register_exit_tally(rep: dict, tally_file: "str | None" = None) -> bool:
    """Register exit hooks that print the statistics and optionally save them as JSON.

    Return False if the hooks were already registered.
    """
    cache: dict = {}

    def tally_of() -> dict:
        if "t" not in cache:
            cache["t"] = tally(rep) | _scripts.STATE
        return cache["t"]

    def levers_and_json():
        print_lever_lines(tally_of())  # Runs before opt_core's exit hook.
        if tally_file:
            rank = os.environ.get("ROWPAIR_RANK", "").strip()  # Must match the rowpair launcher's rank variable.
            path = tally_file if rank in ("", "0") else f"{tally_file}.rank{rank}"
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(tally_of(), fh, indent=1, default=str)
            except OSError as e:
                print(f"{PREFIX} EXIT failed to write the statistics file: {e}", file=sys.stderr, flush=True)

    if not _core_report.register_exit_tally(TAG, lambda: tally_line(tally_of()) if _shows_counters(tally_of()) else ""):
        return False
    atexit.register(levers_and_json)
    return True
