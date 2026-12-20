"""Format the status lines printed to stderr."""

from __future__ import annotations

import os
import sys
from typing import Optional, List

from opt_core import report as _core_report

from . import registry

from . import TAG

PREFIX = _core_report.prefix(TAG)
LEVER_STATES = ("on", "off", "skipped")
IMPL = {
    registry.L8: ("opt_core.pallas.serve.attention", "core"),
    registry.L9: ("subbatch_policy", "core"),
    registry.L18: ("template_subbatch", "kit"),
    registry.L19: ("triattn_core_bf16", "core"),
    registry.L10: ("opt_core.pallas.serve.triangle_attention_block", "core"),
    registry.L11: ("opt_core.pallas.serve.triangle_multiplication", "core"),
    registry.L12: ("opm_reassoc_jax", "kit"),
    registry.TRIMUL: ("rowpair_jax.rowchunk", "core"),
    registry.MEMF: ("xla_client_mem_fraction", "kit"),
    registry.CCACHE: ("capture.xla_cache", "core"),
    "L13": ("serialize_executable", "kit"),
    registry.L15: ("thread_lookahead", "kit"),
    registry.L16: ("thread_writer", "kit"),
}


def _stack(rep: dict) -> str:
    up = rep.get("upstream") or {}
    gpu = rep.get("gpu") or {}
    return (
        f"jax={up.get('jax') or 'absent'} jaxlib={up.get('jaxlib') or 'absent'} "
        f"dm-haiku={up.get('dm-haiku') or 'absent'} gpu={gpu.get('name') or 'none'}"
    )


def _gates(rep: dict) -> str:
    """Format each check's status, hiding passed checks marked `quiet_ok`."""
    g = rep.get("gates") or {}

    def word(v):
        if v.get("ok"):
            return "drift" if v.get("drift") else "ok"
        return "forced" if v.get("forced") else ("aside" if v.get("aside") else "unmet")

    return " ".join(f"{k}={word(v)}" for k, v in g.items() if not (v.get("quiet_ok") and v.get("ok")))


def _ablation(rep: dict) -> str:
    """Return ` levers_off=<ids>` for optimizations disabled by settings, if any."""
    off = rep.get("levers_off") or []
    return f" levers_off={_core_report.join(off)}" if off else ""


def _compile(rep: dict) -> str:
    """Return the compile field for modes other than `off`."""
    if rep.get("mode") == "off" or not rep.get("compile"):
        return ""
    return f" compile={rep['compile']}" + (
        "(no-compile:inherent;no_kit_compile_lever)" if rep.get("no_compile") else ""
    )


def _aside(rep: dict) -> str:
    sk = rep.get("skipped") or {}
    return f" skipped={_core_report.join(list(sk))}" if sk else ""


def _deployment(rep: dict) -> str:
    cc = rep.get("ccache")
    if not cc:
        return ""
    from . import ccache as _ccache

    return f" jit={_ccache.word(cc)}"


def _mode_word(rep: dict) -> str:
    f = rep.get("folded_into")
    return f"{rep.get('mode')}→{f}" if f else f"{rep.get('mode')}"


def verbose() -> bool:
    """Return whether verbose status lines are enabled."""
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def activation_line(rep: dict) -> str:
    if rep.get("dry_run"):
        if rep.get("gates") is None:
            return f"{PREFIX} DRY-RUN mode={rep.get('mode')} would_refuse={rep.get('would_refuse')!r}"
        s = (
            f"{PREFIX} DRY-RUN mode={_mode_word(rep)} line={rep.get('line_run') or 'none'} "
            f"levers={_core_report.join(rep.get('levers_planned'))}{_ablation(rep)}{_aside(rep)} "
            f"precompile={rep.get('precompile')}{_deployment(rep)} {_gates(rep)} {_stack(rep)}{_compile(rep)}"
        )
        if rep.get("would_refuse"):
            s += f" would_refuse={rep['would_refuse']!r}"
        for n in rep.get("notes") or []:
            s += f" note={n!r}"
        return s
    if not rep.get("active"):
        return f"{PREFIX} NOT ACTIVE: {rep.get('reason')}"
    # `levers=` lists the planned optimizations, and lever_lines() reports which ones ran.
    s = (
        f"{PREFIX} ACTIVE mode={_mode_word(rep)} route={rep.get('route')} line={rep.get('line_run') or 'none'} "
        f"levers={_core_report.join(rep.get('levers_planned'))}{_ablation(rep)}{_aside(rep)} "
        f"precompile={rep.get('precompile')}{_deployment(rep)} {_stack(rep)}{_compile(rep)} "
        f"applied={rep.get('applied')}"
    )
    if not verbose():
        s = (
            f"{PREFIX} ACTIVE mode={_mode_word(rep)} "
            f"gpu={(rep.get('gpu') or {}).get('name') or 'none'}{_ablation(rep)}{_aside(rep)}"
        )
    for n in rep.get("notes") or []:
        s += f" note={n!r}"
    return s


def weights_line(rep: dict) -> Optional[str]:
    """Return the weights checksum line, or None if no file was hashed."""
    from . import stack as _stack

    w = (rep.get("gates") or {}).get("weights") or {}
    from . import digest_memo

    words = _stack.pins_module().weights_words(
        {
            "present": bool(w.get("sha256")),
            "name": w.get("name"),
            "sha256": w.get("sha256"),
            "pinned": w.get("pinned"),
            "pin": w.get("pin"),
        }
    )
    return f"{PREFIX} {digest_memo.word(words, w.get('cached_utc'))}" if words else None


def log_activation(rep: dict, stream=None) -> str:
    line = activation_line(rep)
    print(line, file=stream or sys.stderr, flush=True)
    wl = weights_line(rep)
    if wl:
        print(wl, file=stream or sys.stderr, flush=True)
    return line


def _partial_reason(rep: dict, lv: str) -> str:
    return str((rep.get("partial_reasons") or {}).get(lv) or "no reason recorded")


def token(text) -> str:
    """Replace whitespace with `_` so the value is one token."""
    return "_".join(str(text).split()) or "none"


def lever_lines(rep: dict) -> List[str]:
    """Return a status line for every registered optimization, enabled or not."""
    mode = rep.get("mode")
    planned = list(rep.get("levers_planned") or [])
    partial = set(rep.get("partial") or [])
    evidence = rep.get("evidence") or {}
    superseded = rep.get("superseded") or {}
    levers_off = set(rep.get("levers_off") or [])
    skipped = rep.get("skipped") or {}
    out = []
    for lv, lever in registry.LEVERS.items():
        impl, origin = IMPL.get(lv, ("predict_pdb", "kit"))
        ids = (("flag", lever.switch), ("arm", mode))
        if mode == "off" or lv not in planned:
            if mode != "off" and lv in levers_off:
                why = (
                    f"word:{registry.L19_ENV}=fp32"
                    if (lv == registry.L19 and rep.get("l19_word_off"))
                    else f"levers_off:{registry.LEVERS_OFF_ENV}"
                )
                out.append(
                    _core_report.lever_line(
                        TAG, lv, "off", *ids, reason=token(why), impl=impl, origin=origin, strategy=lever.strategy
                    )
                )
            elif mode != "off" and lv in skipped:
                out.append(
                    _core_report.lever_line(
                        TAG,
                        lv,
                        "skipped",
                        *ids,
                        reason=token(str(skipped[lv] or "cannot_run")),
                        impl=impl,
                        origin=origin,
                        strategy=lever.strategy,
                    )
                )
            else:
                out.append(
                    _core_report.lever_line(
                        TAG,
                        lv,
                        "off",
                        *ids,
                        reason=token(
                            "the stock arm applies no lever"
                            if mode == "off"
                            else f"not in the lever set of {mode} as run"
                        ),
                        impl=impl,
                        origin=origin,
                        strategy=lever.strategy,
                    )
                )
        elif lv in superseded and lv not in partial:
            # Report `off`, not `on`, when another optimization handles every call.
            out.append(
                _core_report.lever_line(
                    TAG,
                    lv,
                    "off",
                    *ids,
                    reason=token(superseded[lv]),
                    impl=impl,
                    origin=origin,
                    strategy=lever.strategy,
                )
            )
        elif lv in partial or lv not in evidence:
            out.append(
                _core_report.lever_line(
                    TAG,
                    lv,
                    "skipped",
                    *ids,
                    reason=token(_partial_reason(rep, lv)),
                    impl=impl,
                    origin=origin,
                    strategy=lever.strategy,
                )
            )
        else:
            out.append(
                _core_report.lever_line(
                    TAG, lv, "on", *ids, impl=impl, origin=origin, strategy=lever.strategy, evidence=token(evidence[lv])
                )
            )
    return out


def print_lever_lines(rep: dict, stream=None) -> List[str]:
    lines = lever_lines(rep)
    for line in lines:
        print(line, file=stream or sys.stderr, flush=True)
    return lines


PEAK_FIELD = "peak_bytes_in_use"  # Peak device memory in bytes.


def peak_lines(records) -> List[str]:
    """Return a peak-memory line per design, then a summary line.

    JAX cannot reset the peak, so it accumulates over the process.
    """
    designs = [r for r in records if isinstance(r, dict) and r.get("kind") == "design"]
    read = [
        (str(r.get("tag")), int(r[PEAK_FIELD]))
        for r in designs
        if isinstance(r.get(PEAK_FIELD), (int, float)) and not isinstance(r.get(PEAK_FIELD), bool)
    ]
    lines = [f"{PREFIX} PEAK item={tag} inuse_gib={v / 2**30:.2f}" for tag, v in read]
    note = (
        f"{PREFIX} PEAK-NOTE scope=pass items={len(read)} "
        f"inuse_gib={max((v for _, v in read), default=0) / 2**30:.2f} source={PEAK_FIELD} reset=none"
    )
    if not designs:
        note += " reason=no_design_record"
    elif len(read) < len(designs):
        note += f" unread={len(designs) - len(read)} reason=memory_stats_unavailable"
    return lines + [note]


def print_peak_lines(records, stream=None) -> List[str]:
    lines = peak_lines(records)
    for line in lines:
        print(line, file=stream or sys.stderr, flush=True)
    return lines


def exit_line(mode: str, **fields) -> str:
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    return f"{PREFIX} EXIT pid={os.getpid()} mode={mode} {body}".rstrip()


def print_exit(mode: str, stream=None, **fields) -> str:
    line = exit_line(mode, **fields)
    print(line, file=stream or sys.stderr, flush=True)
    return line
