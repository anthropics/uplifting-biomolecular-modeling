"""Format the report lines that af3-jax-opt prints."""

from __future__ import annotations

import json
import os
import re
import sys

from opt_core import modes as _core_modes
from opt_core import report as _core

TAG = "af3-jax-opt"
PREFIX = _core.prefix(TAG)
ACTIVE, NOT_ACTIVE = "ACTIVE", "NOT ACTIVE"


def activation_line(rep: dict) -> str:
    """Return the ACTIVE or NOT ACTIVE status line for a run."""
    if rep.get("active"):
        parts = [
            PREFIX,
            ACTIVE,
            f"mode={rep['mode']}",
            f"variant={rep['variant']}",
            f"script={rep.get('script')}",
            f"launcher={(rep.get('launcher') or ['none'])[0]}",
            f"alphafold3={rep.get('alphafold3_version')}",
            f"key={rep.get('key')}",
            f"cache={rep.get('cache_dir')}",
            f"autotune={rep.get('autotune') or 'class_cache'}",
        ]
        if rep["mode"] != "off":
            parts.append("levers=" + _core_modes.levers_label(rep.get("levers_applied") or []))
            if rep.get("levers_ablated"):
                from .ablation import TOKEN as _ABLATED

                parts.append(f"{_ABLATED}=" + ",".join(rep["levers_ablated"]))
            from .ablation import row_words as _row_words, ROWS_OFF_TOKEN as _ROWS_OFF

            if _row_words():
                parts.append(f"{_ROWS_OFF}=" + ",".join(_row_words()))
            if rep.get("superseded"):
                parts.append("superseded=" + _core_modes.levers_label(rep["superseded"]))
            if rep.get("partial_conditions"):
                parts.append("partial=" + "+".join(rep["partial_conditions"]))
        parts.append(ngpu_fields(rep.get("n_gpu") or 1))
        inst = rep.get("install") or {}
        if inst:
            parts.append(f"install={inst.get('install')}")
        reg = rep.get("region") or {}
        if reg:
            parts += [
                f"region={reg['region']}",
                f"n_est={'unknown' if reg.get('n_est') is None else reg['n_est']}",
                f"n_star={reg['n_star']}",
            ]
        if os.environ.get("MODEL_OPT_VERBOSE") != "1":
            parts = parts[:2] + [
                part for part in parts[2:] if part.startswith(("mode=", "ablated=", "rows_off=", "partial="))
            ]
        return " ".join(parts)
    return f"{PREFIX} {NOT_ACTIVE} mode={rep.get('mode')} variant={rep.get('variant')} reason={rep.get('reason')}"


def lever_lines(mode: str, per_lever: dict) -> list:
    """Return one status line per optimization."""
    from . import registry

    out = []
    for lever, d in per_lever.items():
        reg = registry.LEVERS.get(lever) or {}
        fields = {"lever": lever, "mode": mode, "site": (reg.get("touches") or [reg.get("site")])[0]}
        fields.update(d.get("fields") or {})
        if d.get("evidence"):
            fields["evidence"] = str(d["evidence"]).replace(" ", "_")
        reason = (d.get("reason") or "unknown").replace(" ", "_") if d["state"] != "on" else None
        out.append(
            _core.lever_line(TAG, d["name"], d["state"], reason=reason, impl=reg.get("impl"), origin="kit", **fields)
        )
    return out


def xla_pool_note(rec: dict) -> str:
    """Return a note on the XLA memory pool fraction and its source."""
    return (
        f"{PREFIX} NOTE xla_mem_fraction={rec.get('value')} source={rec.get('source')} name={rec.get('name')} "
        f"n_gpu={rec.get('n_gpu')} (with this many GPUs, XLA's memory fraction is limited to "
        f"{rec.get('ceiling')} to leave room for NCCL)"
    )


PHASE_FIELDS = ("lm_s", "trunk_s", "sampler_s", "conf_s")
NO_LM = "-"
NOT_SEPARABLE = ("trunk", "sampler", "conf")
ONE_PROGRAM = "only the total time is measured, because the model runs as one compiled program"


PHASE_ITEM_UNNAMED = "unnamed"


def peak_item_lines(rec: dict, jobs) -> list:
    """Return the PEAK memory line for a run.

    JAX's peak counter covers the whole process, so several inputs share one PEAK-NOTE line.
    """
    if rec.get("status") != "ok" or rec.get("peak_alloc_gb") is None:
        return []
    from .peakmem import gib as _gib

    gib = _gib(rec["peak_alloc_gb"])
    names = [str(j).replace(" ", "_") for j in jobs if j] or [PHASE_ITEM_UNNAMED]
    if len(names) == 1:
        return [line("PEAK", item=names[0], inuse_gib=f"{gib:.2f}")]
    return [
        line(
            "PEAK-NOTE",
            scope="pass",
            items=len(names),
            inuse_gib=f"{gib:.2f}",
            per_item="unavailable(jax_peak_bytes_in_use_is_process_cumulative)",
        )
    ]


def phase_line(seed: int, total_s: float, job=None) -> str:
    """Return the PHASE line for one seed of one fold input."""
    return line(
        "PHASE",
        item=str(job).replace(" ", "_") if job else PHASE_ITEM_UNNAMED,
        seed=str(int(seed)),
        lm_s=NO_LM,
        trunk_s="NA",
        sampler_s="NA",
        conf_s="NA",
        total_s=f"{float(total_s):.2f}",
    )


def lost_line(cause: str) -> str:
    return (
        f"{PREFIX} WARNING: all outputs were written, but some optimizations didn't run or couldn't be checked, so "
        f"this run may have been slower, used more GPU memory or rounded differently: {cause}"
    )


def partial_line(condition: str) -> str:
    return (
        f"{PREFIX} PARTIAL {condition}; the original code ran for those calls instead. This "
        "doesn't affect the exit code."
    )


def phase_notes() -> list:
    return [f"{PREFIX} PHASE-NOTE {p} not separable: {ONE_PROGRAM}" for p in NOT_SEPARABLE]


def line(tag: str, **kv) -> str:
    """Format one report line, omitting keys whose value is None."""
    return " ".join([PREFIX, tag] + [f"{k}={v}" for k, v in kv.items() if v is not None])


_STATUS_RX = re.compile(
    re.escape(PREFIX) + " (PHASE-NOTE |SERVED trimul |STOCK .*proof=ok|CACHEKEY accelerator=device_kind |TEMPLATES "
    "(guard=installed |census .*verdict=untemplated)|(SCRIPT path|BUCKETS buckets|COMMAND argv|CACHE "
    "when|TOKAMAX table|LEVER name|LEVERS active|LNP served|DATTN word|KERNELS route|KERNELS-PROBE "
    "flag|KERNELS-CENSUS pid|PHASE item|PEAK-NOTE scope)=)"
)


def shown(text: str) -> bool:
    """Return whether to print a line.

    Lines matching `_STATUS_RX` are printed only with MODEL_OPT_VERBOSE=1.
    """
    return os.environ.get("MODEL_OPT_VERBOSE") == "1" or not _STATUS_RX.match(text)


def emit(text: str, stream=None) -> None:
    if shown(text):
        print(text, file=stream or sys.stderr, flush=True)


def dump(rep: dict) -> str:
    return json.dumps(rep, indent=1, sort_keys=True, default=str)


def ngpu_fields(P: int) -> str:
    from opt_core.mem import ngpu

    return ngpu.active_fields(int(P))
