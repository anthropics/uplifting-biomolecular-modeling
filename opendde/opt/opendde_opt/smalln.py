"""Skip trunk optimizations when every input has fewer residue tokens than a threshold.

This applies only to the modes listed in `modes.SMALL_LINES`. On smaller inputs, most of these
optimizations fall back to upstream kernels and add host overhead.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from . import modes, phase
from .big import BELOW_GATE, count_tokens

GATE = "MODEL_OPT_SMALL_INPUT_FLOOR_TOKENS"
FLOOR_DEFAULT = "300"  # Matches the minimum token count of the `arm_*` optimizations.
FLOOR_LEVERS = (
    "arm_z", "arm_u", "arm_u23", "fpf_trimul_exact", "triattn_core", "triattn_exact", "triattn_conf", "trimul_core",
    "trimul_exact", "ln_core", "transition_core", "transition_exact",
)
_ST = {"plan": None, "warn": False}


class SmallFloorRefusal(modes.OpenModeError):
    """Raised when `MODEL_OPT_SMALL_INPUT_FLOOR_TOKENS` is not a non-negative integer."""


def _reset() -> None:
    _ST["plan"] = None


def gate_value(environ: Optional[dict] = None) -> int:
    env = os.environ if environ is None else environ
    raw = str(env.get(GATE) or FLOOR_DEFAULT).strip()
    if not raw.isdigit():
        raise SmallFloorRefusal(
            f"{GATE} must be a non-negative integer (residue tokens, or 0 to enable optimizations at "
            f"every size), got: {raw!r}"
        )
    return int(raw)


def policy(tokens: Optional[dict], environ: Optional[dict] = None) -> dict:
    """Decide whether every input is below the token threshold."""
    gate = gate_value(environ)
    if tokens is None:
        return {
            "gate": gate,
            "max_tokens": None,
            "n_items": 0,
            "below": False,
            "case": "unknown",
            "reason": "input size unknown: small-input threshold not applied",
        }
    counts = [int(t["residue_tokens"]) for t in tokens.values()]
    mx, n = max(counts, default=0), len(counts)
    lig = sum(int(t.get("ligands_uncounted") or 0) for t in tokens.values())
    lig_note = f", {lig} ligand/ion entit{'y' if lig == 1 else 'ies'} not counted" if lig else ""
    if gate == 0:
        return {
            "gate": 0,
            "max_tokens": mx,
            "n_items": n,
            "below": False,
            "case": "off",
            "reason": f"{GATE}=0: small-input threshold disabled",
        }
    if n and mx < gate:
        return {
            "gate": gate,
            "max_tokens": mx,
            "n_items": n,
            "below": True,
            "case": "below",
            "reason": (
                f"all inputs below the size threshold (largest has {mx} residue tokens, threshold {gate}{lig_note}): "
                f"{','.join(FLOOR_LEVERS)} disabled"
            ),
        }
    n_below = sum(1 for c in counts if c < gate)
    case = "mixed" if n_below else "above"
    return {
        "gate": gate,
        "max_tokens": mx,
        "n_items": n,
        "below": False,
        "case": case,
        "reason": (
            (
                f"{n_below} of {n} inputs below the size threshold (largest has {mx} residue tokens, threshold "
                f"{gate}{lig_note}): optimizations enabled, with some skipped for the small inputs"
            )
            if n_below
            else (
                f"all inputs at or above the size threshold (largest has {mx} residue tokens, threshold "
                f"{gate}{lig_note}): optimizations enabled"
            )
        ),
    }


def plan(res: modes.Resolution, query_path: Optional[str], environ: Optional[dict] = None) -> dict:
    """Compute and store the small-input decision before optimizations are enabled."""
    if res.line is None or res.line.name not in modes.SMALL_LINES:
        _ST["plan"] = None
        return {}
    tokens = None
    if query_path:
        from . import inputs as _inputs

        tokens = count_tokens(_inputs.load_query(query_path))
    pol = policy(tokens, environ)
    pol["tokens"] = tokens
    _ST["plan"] = pol
    _ST["warn"] = pol["case"] == "mixed" and res.line.tier != "exact"
    return pol


def planned() -> Optional[dict]:
    return dict(_ST["plan"]) if _ST["plan"] is not None else None


def below_now() -> bool:
    """Return whether the current input is below the token threshold and offload is inactive."""
    pol = _ST["plan"]
    item = pol and (pol["tokens"] or {}).get(phase.CURRENT["item"])
    if not item or item["residue_tokens"] >= pol["gate"] or "odde_offload" in sys.modules:
        return False
    if phase.CURRENT["tokens"] < pol["gate"]:
        return True
    if _ST["warn"]:
        _ST["warn"] = False
        print(
            f"[opendde-opt] WARNING: {phase.CURRENT['item']!r} has fewer than {pol['gate']} residues but "
            f"{phase.CURRENT['tokens']} tokens due to ligands or modified residues. Results for such inputs may "
            f"change when the file also contains an input with {pol['gate']} or more residues. To avoid this, put "
            f"inputs under {pol['gate']} residues in a separate file.",
            file=sys.stderr,
            flush=True,
        )
    return False


def word() -> Optional[str]:
    pol = _ST["plan"]
    if pol is None or not pol.get("below"):
        return None
    return f"{BELOW_GATE}:{pol['max_tokens']}/{pol['gate']}"


def compose(line: modes.Line, environ: Optional[dict] = None) -> modes.Line:
    """Drop `FLOOR_LEVERS` from `line` when every input is below the token threshold.

    Validates the threshold setting on every call so that a bad value is rejected early.
    """
    gate_value(environ)
    pol = _ST["plan"]
    if pol is None or not pol.get("below") or line.name not in modes.SMALL_LINES:
        return line
    return modes.line_without(line, FLOOR_LEVERS)


def gated_off(line: Optional[modes.Line]) -> dict:
    w = word()
    if line is None or w is None or line.name not in modes.SMALL_LINES:
        return {}
    static = modes.LINES[line.name].levers
    return {x: w for x in static if x in FLOOR_LEVERS and x not in line.levers}
