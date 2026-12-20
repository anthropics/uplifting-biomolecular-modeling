"""Patch Boltz-2's Transition.forward to use opt_core's fused SwiGLU transition kernel.

`exact` mode applies autocast's bf16 cast once and follows upstream's rounding points. It uses
the kernel only where opt_core lists it as bit-identical for the GPU, library versions and input size.

Chunked calls in `exact` mode, and calls without bf16 autocast, use the original forward.

Boltz accumulates chunked outputs in bf16, so fusing those calls would change `exact` results.
"""

import os
import sys
from typing import Any, Dict, List, Optional

from opt_core.oom import is_oom

from . import exactln as XLN

TAG = "boltz2-opt"
NAME = "F5.transition"
SWITCH = "BOLTZ_TRANSITION"
VARIANTS = ("exact", "fast", "big")
CORE_PREFIX = "core."
CORE_EXACT_ROWS = ("v1", "exact")
LEVERS_OF = {"exact": ("fused_transition",), "fast": ("fused_transition",)}
LN_OF = {"exact": "stock", "fast": "kernel"}
LEVERS = ("fused_transition",)
IMPL = "opt_core.kernels.transition"
# Fallback reasons that a normal run may report.
EXPECTED = ("autocast_off", "chunked", "core_stock", "exact_unvouched", "no_cell")
_STATE: Dict[str, Any] = {
    "ledger": None,
    "applied": [],
    "patched": [],
    "variant": None,
    "errors": {},
    "served_by": {},
    "core_rows": {},
}


def variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    if v.startswith(CORE_PREFIX) and len(v) > len(CORE_PREFIX):
        return v
    return v if v in VARIANTS else None


def core_word(v: Optional[str]) -> Optional[str]:
    if (v or "").startswith(CORE_PREFIX):
        return v[len(CORE_PREFIX) :]
    return v if v in VARIANTS else None


def class_of(v: Optional[str]) -> Optional[str]:
    w = core_word(v)
    if w is None:
        return None
    return "exact" if w.split("@")[0] in CORE_EXACT_ROWS else "fast"


def requested(environ=None) -> bool:
    return variant(environ) is not None


def weights_of(m):
    """Return a Boltz Transition's LayerNorm and projection weights."""
    for lin in (m.fc1, m.fc2, m.fc3):  # The fused kernel takes no projection biases.
        assert lin.bias is None, (
            f"{type(m).__name__}: projection has a bias, which the fused transition does not support ({lin})"
        )
    return dict(
        ln_w=m.norm.weight,
        ln_b=m.norm.bias,
        w_a=m.fc1.weight,
        w_b=m.fc2.weight,
        w_out=m.fc3.weight,
        eps=getattr(m.norm, "eps", 1e-5),
    )


def census_word(kind: str) -> str:
    """Map opt_core's `Refusal.kind` to a fallback reason."""
    k = str(kind)
    if k.startswith(("exact_vouch_", "exact_rows_")):
        return "exact_unvouched"
    if k.startswith("no_cell") or k.endswith(":below_64_rows"):
        return "no_cell"
    return "core_refused:" + k[:60]


def row_word(sel) -> str:
    from opt_core.kernels import transition as KT

    cfg = getattr(sel, "cfg", None)
    cw = cfg if isinstance(cfg, str) else (KT.cfg_word(cfg) if cfg else None)
    return str(sel.row) + ((":" + sel.variant) if getattr(sel, "variant", None) else "") + (("@" + cw) if cw else "")


def apply(spec: Optional[str] = None) -> List[str]:
    if _STATE["ledger"] is not None:
        return list(_STATE["applied"])
    v = variant() if spec is None else variant({SWITCH: str(spec)})
    if v is None:
        return []
    import torch
    from opt_core.attn import pair_fused as PF
    import boltz.model.layers.transition as TRm

    cls = class_of(v)
    cword = core_word(v)
    from opt_core.kernels import transition as KT

    ln = LN_OF[cls]
    L = PF.ledger(NAME, expected=EXPECTED)
    cc = "%d.%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    stack = KT.stack_word() if torch.cuda.is_available() else None
    orig = TRm.Transition.forward

    def _core_weights(m, device):
        W = getattr(m, "_opt_transition_W", None)
        if W is None:
            w = weights_of(m)
            W = KT.pack(
                w_a=w["w_a"], w_b=w["w_b"], w_o=w["w_out"], ln_w=w["ln_w"], ln_b=w["ln_b"], eps=w["eps"], device=device
            )
            m._opt_transition_W = W
        return W

    def forward(self, x, chunk_size: int = None):
        if not (
            x.is_cuda
            and torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
        ):
            L.fallback("autocast_off")
            return orig(self, x, chunk_size)
        if chunk_size is not None and cls == "exact":
            L.fallback("chunked")
            return orig(self, x, chunk_size)
        refused = None  # Fall back outside the except block so the exception does not keep tensors alive.
        try:
            W = _core_weights(self, x.device)
            c, hidden, n = int(x.shape[-1]), int(W.hidden), int(x.shape[-2])
            family = "rows" if c == 64 else "pair"  # MSA and template transitions have width 64.
            rows = int(x.numel() // c)
            sel0 = KT.select(
                cword,
                c=c,
                hidden=hidden,
                n_tokens=n,
                dtype="bf16",
                family=family,
                residual=False,
                mask=False,
                cc=cc,
                stack=stack,
                rows_count=rows,
                ln_given=(ln == "stock"),
            )
            if sel0.row in getattr(KT, "STOCK_ROWS", ("torch_swiglu", "engine_module", "compile")):
                refused = "core_stock"
            else:
                x_ln = None
                if ln == "stock":
                    x_ln = XLN.ln_to_bf16(self.norm, x)  # Same as self.norm(x).to(torch.bfloat16).
                    if not x_ln.is_contiguous():
                        x_ln = x_ln.contiguous()
                y, sel = KT.transition(
                    x, W, word=cword, residual=False, x_ln=x_ln, n_tokens=n, family=family, stack=stack
                )
                rw = row_word(sel)
                _STATE["core_rows"][rw] = _STATE["core_rows"].get(rw, 0) + 1
        except KT.Refusal as e:
            refused = census_word(getattr(e, "kind", e))
        except Exception as e:  # noqa: BLE001
            if is_oom(e): raise
            k = type(e).__name__
            _STATE["errors"][k] = _STATE["errors"].get(k, 0) + 1
            L.error(e)
            if _STATE["errors"][k] <= 2:
                print(
                    f"[{TAG}] {NAME} kernel error {k}: {str(e)[:300]}. Falling back to the "
                    "original forward for this call.",
                    file=sys.stderr,
                    flush=True,
                )
            refused = "error:" + k
        if refused is not None:
            if not refused.startswith("error:"):
                L.fallback(refused)
            return orig(self, x, chunk_size)
        kind = "unchunked" if chunk_size is None else "chunked_as_one"
        L.serve(f"{int(x.shape[-2])}x{int(x.shape[-1])}", impl=kind)
        _STATE["served_by"][kind] = _STATE["served_by"].get(kind, 0) + 1
        return y

    TRm.Transition.forward = forward
    _STATE.update(ledger=L, applied=list(LEVERS_OF[cls]), patched=["Transition.forward"], variant=v)
    try:
        from opt_core import report as _report

        _report.register_exit_tally(TAG + "/" + NAME, line)
    except Exception:  # noqa: BLE001
        pass
    sys.stderr.write(line() + "\n")
    return list(LEVERS_OF[cls])


def line() -> Optional[str]:
    L = _STATE["ledger"]
    if L is None:
        return None
    from opt_core.attn import pair_fused as PF

    return PF.emit_line(
        L,
        TAG,
        variant=_STATE["variant"],
        impl=IMPL,
        ln=LN_OF.get(class_of(_STATE["variant"]) or "", "-"),
        core_rows=",".join(f"{k}:{n}" for k, n in sorted(_STATE["core_rows"].items())) or "-",
    )


IDLE = (
    "idle: the optimization was installed, but every transition call used the original code, so the "
    "fused kernel handled no calls"
)


def verdict() -> Dict[str, Any]:
    """Check this run for kernel errors and unexpected fallbacks."""
    L = _STATE["ledger"]
    if L is None:
        return {"ok": False, "idle": False, "reason": "not applied"}
    if L.calls > 0 and L.served == 0 and not L.errors and not L.unexpected():
        return {"ok": True, "idle": True, "reason": IDLE}
    g = L.gate(NAME)
    return {"ok": bool(g.ok), "idle": False, "reason": getattr(g, "reason", None)}


def census() -> Dict[str, Any]:
    L = _STATE["ledger"]
    return (
        None
        if L is None
        else {
            "served": dict(_STATE["served_by"]),
            "served_total": L.served,
            "fallback": L.fallbacks,
            "errors": L.errors,
            "shapes": L.shapes,
            "calls": L.calls,
        }
    )


def report() -> Dict[str, Any]:
    L = _STATE["ledger"]
    if L is None:
        return {"applied": [], "disabled": {}, "line": None, "census": None, "gate": None, "patched": []}
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "line": line(),
        "census": census(),
        "gate": verdict(),
        "patched": list(_STATE["patched"]),
        "variant": _STATE["variant"],
        "cls": class_of(_STATE["variant"]),
        "core_word": core_word(_STATE["variant"]),
        "core_rows": dict(_STATE["core_rows"]),
        "impl": IMPL,
        "expected": list(EXPECTED),
    }
