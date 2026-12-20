"""Replace Genie 3's triangle multiplicative update with opt_core's fused TriMul kernel.

Genie 3's module follows Jumper et al. 2021, suppl. Alg. 11/12.

The kernel computes the same math as triangular_multiplicative_update.py:135-146, but uses bf16
matmul operands with fp32 accumulation, so results are close to upstream's but not identical.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from . import registry
from .codes import TAG

KERNEL = "fpf_trimul_v4"
STRATEGY = "F2.fpf_trimul_fast"
STOCK_MODULE, STOCK_CLASS = (
    "genie3.generation.model.module.triangular_multiplicative_update",
    "TriangleMultiplicativeUpdate",
)
CELLS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fpf_cells.json")
SWITCH, _ON = registry.LEVERS["L7"].switch[1], registry.LEVERS["L7"].switch[2]
CHOICES, DEFAULT = ("stock", _ON), "stock"
MIN_TOKENS = 101  # The kernel's minimum N, `fpf_trimul_v4.generic.N_MIN`.
EXPECTED_FALLBACKS = ("below_min_tokens",)
STATE = {"mode": DEFAULT, "route": None, "lever": None}
_ORIG = {}


def cell_row(cc: Optional[str]) -> Optional[str]:
    """Return the fpf_cells.json key for compute capability `cc`, or None."""
    if not cc:
        return None
    rows = json.load(open(CELLS_JSON, encoding="utf-8"))
    for key in rows:
        if not str(key).startswith("_") and str(key).partition("|")[0] == str(cc):
            return key
    return None


def route() -> dict:
    """Redirect `import fpf_trimul_v4` to opt_core's bundled copy, or raise if that fails."""
    from . import _core

    _core.ensure_importable()
    import opt_core.kernels as kernels

    # Set before `fpf_trimul_v4` is first imported, since the import reads these variables.
    os.environ.update(kernels.exports(KERNEL, cells=CELLS_JSON))
    kernels.route(KERNEL)
    gate = kernels.route_check(KERNEL)
    if not gate.ok:
        raise RuntimeError(f"{KERNEL}: {gate.reason}")
    STATE["route"] = dict(gate.details)
    return STATE["route"]


def weights_of(m) -> dict:
    """Return the module's parameters under opt_core's TriMul weight names."""
    return dict(
        ln_in_w=m.layer_norm_in.weight,
        ln_in_b=m.layer_norm_in.bias,
        w_ag=m.linear_a_g.weight,
        b_ag=m.linear_a_g.bias,
        w_ap=m.linear_a_p.weight,
        b_ap=m.linear_a_p.bias,
        w_bg=m.linear_b_g.weight,
        b_bg=m.linear_b_g.bias,
        w_bp=m.linear_b_p.weight,
        b_bp=m.linear_b_p.bias,
        ln_out_w=m.layer_norm_out.weight,
        ln_out_b=m.layer_norm_out.bias,
        w_o=m.linear_z.weight,
        b_o=m.linear_z.bias,
        w_og=m.linear_g.weight,
        b_og=m.linear_g.bias,
    )


def lever():
    if STATE["lever"] is None:
        from . import _core

        _core.ensure_importable()
        from opt_core import trimul as T

        STATE["lever"] = T.Lever(TAG, "fast", provider=T.fpf_v4(weights_of, cache_key="genie3"), min_tokens=MIN_TOKENS, expected=EXPECTED_FALLBACKS)
    return STATE["lever"]


def _forward(self, z, mask=None):
    from opt_core.trimul import Call

    return STATE["lever"].serve(
        Call(
            self,
            z,
            mask,
            "outgoing" if self._outgoing else "incoming",
            residual=False,
            orig=lambda: _ORIG["forward"](self, z, mask),
        )
    )


def enable() -> dict:
    import importlib

    rec = route()
    lever()
    cls = getattr(importlib.import_module(STOCK_MODULE), STOCK_CLASS)
    if "forward" not in _ORIG:
        _ORIG["forward"] = cls.forward
        cls.forward = _forward
    STATE["mode"] = "fpf"
    return rec


def census() -> dict:
    if STATE["mode"] != "fpf" or STATE["lever"] is None:
        return {"mode": "stock", "served": 0, "fallback": {}, "errors": {}}
    return dict(STATE["lever"].census(), mode="fpf")


def gate() -> dict:
    if STATE["mode"] != "fpf" or STATE["lever"] is None:
        return {"ok": True, "reason": None}
    g = STATE["lever"].gate()
    return {"ok": bool(g.ok), "reason": g.reason}


def declined(ev: Optional[dict] = None) -> Optional[str]:
    """Return the reason if every call fell back for an expected reason, else None."""
    if ev is None:
        ev = {"mode": STATE["mode"], "census": census(), "gate": gate()}
    if ev.get("mode") != "fpf":
        return None
    c = ev.get("census") or {}
    fb = dict(c.get("fallback") or {})
    if int(c.get("served") or 0) != 0 or not fb or c.get("errors"):
        return None
    if all(r in EXPECTED_FALLBACKS for r in fb):
        return "+".join(sorted(fb))
    return None


def evidence() -> dict:
    out = {
        "mode": STATE["mode"],
        "census": census(),
        "gate": gate(),
        "route": STATE["route"],
        "strategy": STRATEGY,
        "word": word(),
        "declined": declined(),
    }
    if STATE["mode"] == "fpf":
        import sys

        c = sys.modules.get("fpf_trimul_v4.cells")
        out["cells"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "cfg"} for k, v in (getattr(c, "INFO", {}) or {}).items()
        }
    return out


def _reasons(d: dict) -> str:
    return "+".join(f"{k}:{v}".replace(" ", "") for k, v in sorted((d or {}).items()))


def word(ev: Optional[dict] = None) -> str:
    if ev is None:
        ev = {"mode": STATE["mode"], "census": census(), "gate": gate()}
    if ev.get("mode") != "fpf":
        return "off-by-route:stock"
    c, g = ev.get("census") or {}, ev.get("gate") or {}
    kernel = f"{c.get('kernel') or KERNEL + '@?'}-{c.get('origin') or '?'}"
    served, stock = int(c.get("served") or 0), sum((c.get("fallback") or {}).values())
    tail = f"served={served},fallback={stock}"
    if stock:
        tail += f"({_reasons(c['fallback'])})"
    if c.get("errors"):
        tail += f",errors={sum(c['errors'].values())}({_reasons(c['errors'])})"
    why = declined(ev)
    if why is not None:
        return f"declined:{why}[{tail}]"
    if g.get("ok") and served >= 1 and not stock:
        return f"engaged:{kernel}[{tail}]"
    if g.get("ok") and served >= 1:
        return f"partial:{kernel}(stock={stock},stock_by={_reasons(c['fallback'])})[served={served}]"
    reason = g.get("reason") or ("served_none" if not served else "unknown")
    return f"fallback:{str(reason).replace(' ', '_')[:60]}[{tail}]"


def lever_line() -> str:
    if STATE["lever"] is None:
        return f"[{TAG}] LEVER name=F2.trimul state=off mode=stock"
    why = declined()
    if why is not None:
        return STATE["lever"].line(state="skipped", reason=why)
    return STATE["lever"].line()
