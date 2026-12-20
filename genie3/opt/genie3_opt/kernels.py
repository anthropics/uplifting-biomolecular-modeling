"""Summarize which kernels the pair stack ran.

Genie 3 has no triangle attention and imports no cuEquivariance or DeepSpeed, so those fields
are constant.
"""

from __future__ import annotations

from typing import Optional

from .codes import TAG

ROUTE = "g3batch"
CONSTANT_WORDS = {
    "triatt": "n/a-upstream:no-triangle-attention-in-architecture",
    "cueq": "n/a-upstream:not-imported",
    "deepspeed": "n/a-upstream:not-imported",
}


def census(trimul_evidence: Optional[dict], tf32: Optional[bool]) -> dict:
    from . import trimul as KT

    ev = trimul_evidence or {"mode": "stock"}
    word = ev.get("word") or KT.word(ev)
    c = ev.get("census") or {}
    return {
        "route": ROUTE,
        "trimul": word,
        **CONSTANT_WORDS,
        "tf32_matmul": None if tf32 is None else int(bool(tf32)),
        "served": int(c.get("served") or 0),
        "fallback": dict(c.get("fallback") or {}),
        "errors": dict(c.get("errors") or {}),
        "gate_ok": bool((ev.get("gate") or {"ok": True}).get("ok", True)),
    }


def line(c: dict) -> str:
    return (
        f"[{TAG}] KERNELS route={c.get('route', ROUTE)} trimul={c.get('trimul')} triatt={c.get('triatt')} "
        f"cueq={c.get('cueq')} deepspeed={c.get('deepspeed')} tf32_matmul={c.get('tf32_matmul')}"
    )
