"""Compare the installed GPU with the expected one.

A mismatch only adds a note about memory limits and never stops a run.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

from . import report as R

WORDS = ("pinned", "untested", "unread")
CONSEQUENCE = "memory limits may differ"


def card(probe=None) -> Tuple[Optional[str], Optional[int], str]:
    """Return (name, memory in MiB, description) for GPU 0 from nvidia-smi."""
    if probe is None:
        try:
            from opt_core import gates as G
        except Exception as e:  # noqa: BLE001
            return None, None, f"opt_core not importable ({type(e).__name__})"
        probe = G.nvidia_smi_probe(keys=("name", "memory_mib", "probe"))
    d = probe
    name, mib = d.get("name"), d.get("memory_mib")
    if name is None:
        return None, None, str(d.get("probe") or 'no GPU detected')
    return name, (int(mib) if mib is not None else None), f"{name}, {mib}"


def expected(pins: dict) -> Tuple[str, Tuple[int, ...]]:
    g = (pins.get("pinned_stack") or {}).get("gpu") or {}
    name = (
        os.environ.get("EF2INV_GPU")
        or os.environ.get("MODEL_OPT_TARGET_GPU")
        or g.get("name")
        or "NVIDIA H100 80GB HBM3"
    )
    raw = os.environ.get("EF2INV_GPU_MIB") or str(g.get("nvidia_smi_memory_total_mib") or 81559)
    mibs = tuple(int(x) for x in raw.split("|") if x.strip())
    return name, mibs


def gate(pins: dict, probe=None) -> dict:
    """Check GPU 0's name and total memory from nvidia-smi against the expected values."""
    name, mib, raw = card(probe)
    want_name, want_mibs = expected(pins)
    ok = (
        name is not None
        and mib in want_mibs
        and (want_name.lower() in name.lower() or name.lower() in want_name.lower())
    )
    want = "|".join(str(m) for m in want_mibs)
    reason = "" if ok else f"hardware '{raw}' differs from the expected '{want_name}, {want}' (GPU name, memory in MiB)"
    return {
        "ok": ok,
        "name": name,
        "nvidia_smi_memory_total_mib": mib,
        "expected_name": want_name,
        "expected_mib": want_mibs[0] if len(want_mibs) == 1 else list(want_mibs),
        "reason": reason,
    }


def word(g: dict) -> str:
    """Classify a `gate` result as `pinned`, `untested` or `unread`."""
    return "pinned" if g.get("ok") else ("unread" if g.get("name") is None else "untested")


def note(g: dict) -> str:
    w = word(g)
    return "" if w == "pinned" else R.note_line(g["reason"], f"{w} card: {CONSEQUENCE}")
