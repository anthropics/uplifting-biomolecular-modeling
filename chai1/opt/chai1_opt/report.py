"""Status lines that chai1_opt writes to stderr."""

from __future__ import annotations

import atexit
import functools
import os
import re
import sys
import time
from typing import Optional

from . import _core, hoist


def _weights_digest_token(w: dict) -> str:
    from . import stack  # Lazy import because stack imports this module.

    return stack.weights_digest_token(w)


TAG = "chai1-opt"
PREFIX = f"[{_core.TAG}]"  # Equals opt_core.report.prefix(TAG).
STOCK_PREFIX = "[chai1-opt stock]"
SETTINGS_GRAMMAR = r"^\[chai1-opt(?: stock)?\] SETTINGS(?: [A-Za-z_][A-Za-z0-9_]*=\S+)+$"
MSA_DEPTH_GRAMMAR = r"^\[chai1-opt(?: stock)?\] MSA item=\S+ chains=\d+ depth=(?:\d+(?:,\d+)*|-) dir=\S+$"


# Exit code from the driver to `pred`: the optimizations didn't start, and nothing was predicted or sent.
EXIT_USE_OFF = 75
EXIT_SHORT = 76  # Tells pred that the seeds with no files ran out of GPU memory, and that the driver saved the rest.


@functools.cache
def note(text: str) -> None:
    """Print a note to stderr, skipping repeats of the same text."""
    sys.stderr.write(f"{PREFIX} NOTE {text}.\n")


@functools.cache
def warn(text: str) -> None:
    """Print each distinct warning once."""
    from opt_core.lost import hide_secrets

    sys.stderr.write(f"{PREFIX} WARNING: {hide_secrets(text)}.\n")


def _tok(v) -> str:
    return "".join(str(v).split()) or "''"


def without_login(v) -> str:
    """Return v as text with any URL credentials masked."""
    return re.sub(r"(?s)(?<=://).*@|(?<![^\s=])(?!--)[^\s/]*@", "***@", str(v))


def settings_line(prefix: str, kw: dict) -> str:
    """Format fold keyword arguments as a SETTINGS line."""
    return f"{prefix} SETTINGS " + " ".join(f"{k}={_tok(without_login(kw[k]))}" for k in sorted(kw))


def msa_depth_line(prefix: str, item: str, chains: int, depths, msa_dir) -> str:
    """Format the MSA line for an item, with the MSA depth of each chain."""
    return (
        f"{prefix} MSA item={_tok(item)} chains={int(chains)} depth={','.join(str(int(d)) for d in depths) or '-'} "
        f"dir={_tok(msa_dir) if msa_dir else 'none'}"
    )


T0 = time.time()
_TALLY = {"registered": False, "namespace": None, "route": None}


def _gpu_str(g: Optional[dict]) -> str:
    if not g or not g.get("visible"):
        return "none"
    cc = (g.get("cc") or "?").replace(".", "")
    return f"{g.get('name')}(sm{cc})"


def activation_line(rep: dict, dry_run: bool = False) -> str:
    if not rep.get("active") and not dry_run:
        if rep.get("mode") == "off" and rep.get("reason", "").startswith("off: "):
            return f"{PREFIX} NOT ACTIVE mode=off (stock: nothing applied)"
        return f"{PREFIX} NOT ACTIVE: {rep.get('reason')}"
    head = f"{PREFIX} DRY-RUN" if dry_run else f"{PREFIX} ACTIVE"
    fields = [
        f"mode={rep.get('mode')}",
        f"levels={rep.get('levels') or 'none'}",
        f"eager={rep.get('eager') or 'none'}",
        f"dstep={rep.get('dstep') or 'none'}",
    ]
    if rep.get("optin"):
        fields.append(f"optin={','.join(rep['optin'])}")
    fields.append(f"levers_applied={','.join(rep.get('levers_applied') or []) or 'none'}")
    if rep.get("levers_not_applicable"):
        fields.append(f"not_applicable={','.join(rep['levers_not_applicable'])}")
    from . import modes as _modes

    cw = _modes.compile_word(rep)
    if cw:
        fields.append(f"compile={cw}")
    fields += [
        f"det={rep.get('det', 0)}",
        f"route={rep.get('route')}",
        f"chai_lab={rep.get('chai_lab_version')}",
        f"torch={rep.get('torch_version')}",
        f"gpu={_gpu_str(rep.get('gpu'))}",
    ]
    if rep.get("hoist"):
        fields.append(f"hoist={rep['hoist']['keyed']}/{rep['hoist']['release']}")
    if rep.get("big"):
        b = rep["big"]
        fields.append(f"big={b.get('line')}:{','.join(b.get('levers') or []) or 'none'}")
        if b.get("exact"):
            fields.append(f"big_exact={b['exact']}")
    if rep.get("n_gpu") is not None:
        fields.append(ngpu_fields(rep["n_gpu"]))
    if rep.get("weights"):
        w = rep["weights"]
        fields.append(
            f"weights={w['status']}"
            + (f"({len(w.get('unknown') or [])}/{w.get('files')})" if w["status"] == "unknown" else "")
        )
    if rep.get("partial"):
        fields.append(
            f"PARTIAL off={','.join(rep.get('levers_off') or [])}"
            + (" (MODEL_OPT_LEVERS_OFF)" if rep.get("levers_off_env") else "")
        )
    if dry_run and rep.get("reason"):
        fields.append(f"would_refuse={rep['reason']!r}")
    if rep.get("notes"):
        fields.append("notes=" + "; ".join(rep["notes"]))
    if rep.get("weights"):
        fields.append(f"weights_digest={_weights_digest_token(rep['weights'])}")
    return head + " " + " ".join(fields)


def ngpu_fields(p) -> str:
    """Return the `n_gpu` and `sharding` fields."""
    from . import ngpu

    return ngpu.active_fields(int(p))


def lever_state(name: str, rep: dict):
    """Return (state, reason) for one optimization's status line.

    Reasons must not contain whitespace.
    """
    from . import modes

    mode = rep.get("mode")
    selected = set(modes.KIT_MODES[mode].lever_names) if mode in modes.KIT_MODES else set()
    selected |= set(rep.get("optin") or [])
    if name in (rep.get("levers_applied") or []) and rep.get("active"):
        return "on", None
    b = rep.get("big") or {}
    if rep.get("active") and name in (b.get("levers") or []):
        return "on", None
    if name in selected:
        if name in (rep.get("levers_not_applicable") or []):
            return "skipped", f"not_applicable_on_route:{rep.get('route')}"
        if not rep.get("active"):
            return "skipped", "activation_refused"
        return "skipped", "not_shown_applied"
    if name in modes.OPTIN_LEVERS:
        return "off", "optin_not_requested"
    return "off", f"not_in_mode:{mode}"


def lever_lines(rep: dict) -> list:
    """Return a status line for each optimization."""
    from . import pairtrack, registry
    from ._core import ensure_importable

    ensure_importable()
    from opt_core.report import lever_line

    out = []
    for name, lv in registry.LEVERS.items():
        state, reason = lever_state(name, rep)
        evidence = dict(family=registry.FAMILY[name], mode=rep.get("mode"), route=rep.get("route"))
        if name in registry.PAIRTRACK_PROBES:
            evidence.update(pairtrack.evidence(name))
        if name in registry.POSTPROC_LEVERS:
            for modname in ("chai1_opt.postproc", "chai1_opt.featfast"):
                mod = sys.modules.get(modname)
                if mod is not None:
                    evidence.update(mod.evidence(name))
        strategy = registry.STRATEGY[name]
        # Report when compilation uses AOTInductor or is skipped for the target GPU.
        if name == "compiled" and state == "on":
            from . import modes as _modes

            try:
                cw = _modes.compile_word(rep) or ""
                if cw == "on:aoti":
                    strategy = "F3.aoti_step"
                elif cw.startswith("off:card:"):
                    state, reason = "skipped", "card:" + cw.split(":", 2)[2]
            except Exception:  # noqa: BLE001
                pass
        out.append(
            lever_line(
                TAG,
                name,
                state,
                reason=reason,
                impl=lv.kit_file,
                origin=registry.ORIGIN[name],
                strategy=strategy,
                **evidence,
            )
        )
    return out


def numerics_line(rep: dict) -> Optional[str]:
    """Format the NUMERICS line from the recorded precision settings, or return None."""
    sig = rep.get("numerics")
    if not sig:
        return None
    from ._core import ensure_importable

    ensure_importable()
    from opt_core.report import line, prefix

    return line(prefix(TAG), "NUMERICS", *list(sig.items()))


# Skip the `NUMERICS` and `LEVER` lines after these failures, since both need opt_core.
CORE_REFUSALS = (
    "reason=core_missing:",
    "reason=core_mismatch:",
    "reason=core_pin_unreadable:",
    "reason=producer_missing:",
)


def print_activation(rep: dict, dry_run: bool = False) -> None:
    if (
        any(not note.startswith("WEIGHTS unknown") for note in rep.get("notes") or ())
        or rep.get("partial")
        or not (rep.get("reason") or "off: ").startswith("off: ")
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        sys.stderr.write(activation_line(rep, dry_run) + "\n")
    elif not (dry_run or rep.get("dry_run")):
        sys.stderr.write(f"{PREFIX} Running with --mode {rep.get('mode')}.\n")
    if rep.get("stack_line"):
        sys.stderr.write(f"{PREFIX} NOTE {rep['stack_line']}\n")
    if rep.get("partial_note"):
        sys.stderr.write(f"{PREFIX} NOTE {rep['partial_note']}\n")
    if not dry_run and not str(rep.get("reason") or "").startswith(CORE_REFUSALS):
        try:
            nl = numerics_line(rep)
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                if nl:
                    sys.stderr.write(nl + "\n")
            from opt_core.report import print_status

            print_status(*lever_lines(rep))
        except Exception as e:  # noqa: BLE001  # Report the failure instead of silently omitting the status lines.
            sys.stderr.write(f"{PREFIX} LEVER lines failed: {e!r}\n")
    sys.stderr.flush()


def ready_line(route: str, t0: float = T0, prefix: str = PREFIX) -> str:
    return f"{prefix} ready route={route} t={time.time() - t0:.1f}"


def print_ready(route: str, t0: float = T0, prefix: str = PREFIX) -> None:
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(ready_line(route, t0, prefix) + "\n")
    sys.stderr.flush()


def tally_fields(ns: dict) -> list:
    out = []
    lv = ns.get("levels")
    if lv is not None:
        out.append(f"levels={','.join(sorted(lv))}")
    cache = ns.get("_MODULE_CACHE")
    if isinstance(cache, dict):
        out.append(f"modules_resident={len(cache)}")
    ll = ns.get("LOAD_LOG")
    if isinstance(ll, list):
        out.append(f"loads={len(ll)}")
        secs = sum(t for _, t in ll if isinstance(t, (int, float)))
        out.append(f"load_s={secs:.1f}")
    st = ns.get("ESM_STATS")
    if isinstance(st, dict):
        out.append(f"esm_hits={st.get('hits', 0)} esm_misses={st.get('misses', 0)}")
    ec = ns.get("ESM_CACHE")
    if isinstance(ec, dict):
        out.append(f"esm_memo={len(ec)}")
    summ = ns.get("summary")
    if isinstance(summ, list):
        n_ok = sum(p.get("n_ok", 0) for p in summ if isinstance(p, dict))
        n = sum(p.get("n", 0) for p in summ if isinstance(p, dict))
        out.append(f"seed_folds_ok={n_ok}/{n} inputs={len(summ)}")
    return out


def items_folded(ns: Optional[dict]) -> Optional[int]:
    """Return the number of fold calls made, or None if there is no summary."""
    summ = (ns or {}).get("summary")
    if not isinstance(summ, list):
        return None
    return sum(p.get("n", 0) * int(p.get("trunk_samples", 1) or 1) for p in summ if isinstance(p, dict))


def items_ok(ns: Optional[dict]) -> Optional[int]:
    summ = (ns or {}).get("summary")
    if not isinstance(summ, list):
        return None
    return sum(p.get("n_ok", 0) * int(p.get("trunk_samples", 1) or 1) for p in summ if isinstance(p, dict))


def eager_tally_fields(
    stats: Optional[dict], levers: Optional[str], items: Optional[int] = None, ok: Optional[int] = None
) -> list:
    """Format the denoiser's counters for the EXIT line."""
    if stats is None:
        return []
    ev = stats.get("diffusion_events") or []
    fb = sum(
        1 for e in ev if isinstance(e, (tuple, list)) and len(e) > 1 and str(e[1]).startswith("graph_capture_failed")
    )
    out = [f"eager={levers or 'installed'}", f"eager_graph_fallbacks={fb}", f"eager_events={len(ev)}"]
    dc = stats.get("dstep_compile")
    if dc and dc.get("failed"):
        _w = str(dc["failed"])
        _h = _w.split(":")[0].strip()
        out.append(
            "compiled=stepped_aside:" + (":".join(x.strip() for x in _w.split(":")[:2]) if _h == "launch_error" else _h)
        )
    ao = stats.get("dstep_aoti")
    if ao is not None:
        out.append(
            f"aoti={ao.get('n_loaded', 0)}/{ao.get('n_asked', 0)}"
            + (
                f"(unusable:{len(ao.get('errors') or []) + len(ao.get('mismatch') or [])})"
                if (ao.get("errors") or ao.get("mismatch"))
                else ""
            )
            + (f"(realigned:{ao.get('n_realigned')})" if ao.get("n_realigned") else "")
            + (
                (
                    f"(refused:{','.join(sorted({r.split(':', 1)[1].split(':')[0] for r in ao['refused']}))}:"
                    f"{len(ao['refused'])})"
                )
                if ao.get("refused")
                else ""
            )
        )
        if ao.get("n_aside") and ao.get("aside_reason") and not (dc and dc.get("failed")):
            out.append("compiled=stepped_aside:" + str(ao["aside_reason"]))
    da = stats.get("dstep_dit_attn")
    if da:
        if da.get("stepped_aside"):
            out.append("dit_attn=stepped_aside:" + str(da["stepped_aside"]).split(":")[0].split(" ")[0])
        elif da.get("served_by"):
            out.append(
                f"dit_attn={da['served_by']}:{da.get('served', 0)}/{da.get('calls', 0)}"
                + (f"(refused:{da['refusal']})" if da.get("refusal") else "")
            )
        elif da.get("refusal") or da.get("errors"):
            out.append(f"dit_attn=not_served:{da.get('refusal') or da.get('errors')}")
    hs = stats.get("hoist")
    if hs is not None:
        out.append(
            f"hoist_precomputes={hs['n_precompute']}/{'?' if items is None else items} hoist_releases={hs['n_release']}"
        )
        k = hoist.unreached(hs, items, ok)
        if k:
            out.append(f"hoist_unreached={k}")  # Folds that failed before reaching the denoiser.
        why = hoist.verdict(hs, items, ok)
        if why:
            out.append(f"HOIST MISMATCH {why}")
    if "error" in stats:
        out.append(f"eager_stats_error={stats['error']!r}")
    return out


def optin_tally_fields() -> list:
    """Collect counters from the optimization modules for the EXIT line."""
    from . import alloc, pairtrack

    out = []
    out += pairtrack.tally_fields()
    for modname in ("chai1_opt.postproc", "chai1_opt.featfast"):
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        out += mod.tally_fields()
        why = mod.verdict()
        if why:
            out.append("POSTPROC_GATE_REFUSED=" + why.replace(" ", ";"))
    why = pairtrack.verdict()
    if why:
        out.append("PAIRTRACK_GATE_REFUSED=" + why.replace(" ", ";"))
    from . import forward_timer, stack as _stack

    try:
        from . import big as _big

        out = out + _big.chunk_census_fields()
    except Exception as e:  # noqa: BLE001
        out.append(f"chunk_census_error={type(e).__name__}")
    return out + alloc.tally_fields() + _stack.esm_scope_tally_fields() + forward_timer.tally_fields()


def exit_tally_line(pid: Optional[int] = None) -> str:
    pid = os.getpid() if pid is None else pid
    ns = _TALLY["namespace"]
    stats = levers = None
    tally_error = None
    try:
        from . import stack

        if ns is None:
            ns = stack.kit_namespace()
        stats = stack.eager_stats()
        levers = (stack._STATE["report"] or {}).get("eager") if stats is not None else None
    except Exception as e:  # noqa: BLE001
        tally_error = repr(e)
    route = _TALLY["route"] or "in-process"
    axis = []
    try:
        p = (stack._STATE["report"] or {}).get("n_gpu")
        if p is not None:
            axis = [ngpu_fields(p)]
    except Exception as e:  # noqa: BLE001
        tally_error = (tally_error + "; " if tally_error else "") + f"n_gpu:{e!r}"
    if not ns:
        return (
            f"{PREFIX} EXIT pid={pid} route={route} "
            + " ".join(axis + ["no optimization counters: no optimizations ran in this process"])
            + (f" tally_error={tally_error}" if tally_error else "")
        )
    msa = []
    try:
        f_ = stack.msa_form_fields()
        if f_:
            msa = [f_]
    except Exception as e:  # noqa: BLE001
        tally_error = (tally_error + "; " if tally_error else "") + f"msa_form:{e!r}"
    return (
        f"{PREFIX} EXIT pid={pid} route={route} source=memory "
        + " ".join(
            axis
            + tally_fields(ns)
            + eager_tally_fields(stats, levers, items_folded(ns) if ns.get("WHOLE", True) else None, items_ok(ns))
            + optin_tally_fields()
            + msa
        )
        + (f" tally_error={tally_error}" if tally_error else "")
    )


def _print_exit_tally() -> None:
    try:
        line = exit_tally_line()
    except Exception as e:  # noqa: BLE001
        line = f"{PREFIX} EXIT tally failed: {e!r}"
    try:
        from opt_core.report import print_status

        print_status(line)
        sys.stderr.flush()
    except Exception:  # noqa: BLE001  # stderr may already be closed at interpreter exit.
        pass


def register_exit_tally(namespace: Optional[dict] = None, route: Optional[str] = None) -> None:
    """Register an atexit hook for the EXIT line, once per process.

    `namespace` is the globals dict of chai_worker.py.
    """
    if namespace is not None:
        _TALLY["namespace"] = namespace
    if route is not None:
        _TALLY["route"] = route
    if _TALLY["registered"]:
        return
    _TALLY["registered"] = True
    atexit.register(_print_exit_tally)
