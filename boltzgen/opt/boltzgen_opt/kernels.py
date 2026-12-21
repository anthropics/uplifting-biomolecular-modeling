"""Check which cuEquivariance kernels each mode expects, requires and actually uses."""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

from . import census
from .census import ACCELERATORS, KERNEL_FREE_STEPS, LINE_VERB

# Line that upstream's CLI prints at configure time.
UPSTREAM_RESOLUTION = re.compile(r"^Using kernels: (True|False|None) \[device capability: \((\d+), (\d+)\)\]\s*$")
REFUSED_KINDS: Tuple[str, ...] = ("absent", "fallback")


def upstream_resolution(configure_log: str) -> dict:
    """Parse upstream's `Using kernels` line from the configure log."""
    res = {"use_kernels": None, "cc": None, "line": None}
    try:
        with open(configure_log, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                m = UPSTREAM_RESOLUTION.match(ln.strip())
                if m:
                    res = {
                        "use_kernels": {"True": True, "False": False, "None": None}[m.group(1)],
                        "cc": (int(m.group(2)), int(m.group(3))),
                        "line": ln.strip(),
                    }
    except OSError:
        pass
    return res


def expectation(mode: str, resolution: dict, kernels_of=None) -> dict:
    """Return the expected state of each cuEquivariance kernel for a mode."""
    from . import modes as _modes

    routed, replaced = _modes.kernels_of(mode) if kernels_of is None else kernels_of(mode)
    words: Dict[str, str] = {}
    if resolution.get("line") is None:
        return {"expect": "unknown", "words": {a: "engaged" for a in routed}}
    cc = resolution.get("cc") or (0, 0)
    if bool(resolution.get("use_kernels")):
        expect = "on"
    elif cc[0] >= 8:
        expect = "off:use_kernels=false"
    else:
        expect = f"off:upstream(cc={cc[0]}.{cc[1]}<8)"
    for a in ACCELERATORS:
        if a in replaced:
            words[a] = f"off-by-route:{replaced[a]}"
        elif a in routed:
            words[a] = "engaged" if expect == "on" else f"off-by-route:use_kernels=False({expect[4:]})"
        else:
            raise ValueError(
                f"mode {mode!r} does not list accelerator {a!r} under kernels or kernels_replaced in modes.KIT_MODES"
            )
    return {"expect": expect, "words": words}


def refuse_if_absent(p: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Return an error message if a mode other than `off` needs missing cuEquivariance kernels.

    Call after `census` is enabled.
    """
    p = p or census.armed() or {}
    miss = census.absent()
    if p.get("mode", "off") == "off" or p.get("expect", "on") != "on" or not miss:
        return None
    step = p.get("step") or os.environ.get("BOLTZGEN_PIPELINE_STEP") or "?"
    cause = "; ".join(dict.fromkeys(miss.values()))
    from .report import not_active_line

    return not_active_line(
        f"mode {p.get('mode')} requires the cuEquivariance kernels, which are unavailable "
        f"(step={step}). Cause: {cause}. Use `--use_kernels false` to run without these kernels, or "
        "`--mode off` to run the original BoltzGen"
    )


def census_of(lines: List[str], exp: dict, expected_lines: int, where: str = "") -> dict:
    out = verdict(census.parse_lines(lines), exp, expected_lines, where=where)
    out["peak"] = census.parse_peak_lines(lines)
    return out


def verdict(parsed: List[dict], exp: dict, expected_lines: int, where: str = "") -> dict:
    """Compare parsed `KERNELS` lines with the expected states and list mismatches."""
    findings: List[str] = []
    if len(parsed) < expected_lines:
        findings.append(
            f"{len(parsed)} {LINE_VERB} line(s) found for {expected_lines} model process(es){where}: a process did "
            "not report its kernel usage"
        )
    for rec in parsed:
        for a in ACCELERATORS:
            want = exp["words"][a]
            want_kind = want.split(":", 1)[0]
            got, got_kind = rec["words"][a], rec["kinds"][a]
            if got_kind == "n/a-upstream" and want_kind == "engaged" and rec["step"] in KERNEL_FREE_STEPS:
                continue  # This step's network has no kernel call sites.
            if got_kind != want_kind:
                findings.append(f"route={rec['route']} step={rec['step']} {a}={got} (expected {want})")
    words = {a: parsed[-1]["words"][a] for a in ACCELERATORS} if parsed else {}
    return {
        "ok": not findings,
        "findings": findings,
        "lines": [r["raw"] for r in parsed],
        "words": words,
        "expected": dict(exp["words"]),
    }
