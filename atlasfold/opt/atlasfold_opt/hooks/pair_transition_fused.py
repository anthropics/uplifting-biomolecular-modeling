"""Fused SwiGLU pair transition for AtlasFold, following primitives/transition.py.

The SwiGLU chunk order follows activation.py L15, and forward returns the update that the caller
adds, as in block.py L281.

Install after other patches of Transition.forward so that declined calls fall back through them.
"""

import os
from typing import Optional

from . import Installed, kernel_error, rebind, trying
from . import transition_chunk as TC
from . import pair_cells as PC

LEVER = "pair_transition"
NAME = "LOCAL.atlasfold.pair_transition"
TARGET = "atlasfold.model.network.primitives.transition"
WORD_ENV = "AFO_PAIR_TRANSITION_WORD"
TIER_OF_MODE = {"fast": "fast", "big": "big"}


def word(mode: str = "fast") -> str:
    return (os.environ.get(WORD_ENV) or "").strip() or TIER_OF_MODE.get(mode, "fast")


def kt_weights(module):
    """Pack the weights once and cache them on the module."""
    W = getattr(module, "_afo_kt_transition_w", None)
    if W is None:
        from opt_core.kernels import transition as KT

        for name, lin in (("swiglu", module[1].linear), ("out", module[2])):
            if getattr(lin, "bias", None) is not None:
                raise KT.Refusal("bias:" + name, None, "torch_swiglu")
        ln = module[0]
        W = KT.pack(
            w_o=module[2].weight,
            w_ab=module[1].linear.weight,
            ln_w=ln.weight,
            ln_b=ln.bias,
            eps=float(ln.eps),
            device=module[2].weight.device,
        )
        module._afo_kt_transition_w = W
    return W


STATE = {"ledger": None, "word": None, "rows": {}, "plan": {}}


def _note_plan(C, N, text):
    plan = STATE.setdefault("plan", {})
    key = f"{C}/{N}"
    if plan.get(key) != text:
        plan[key] = text
        L = STATE.get("ledger")
        if L is not None:
            L.set("plan", ",".join(f"{k}:{v}" for k, v in sorted(plan.items())))


def fused(module, x, residual: bool):
    """Run the fused transition, or raise Unsupported to fall back."""
    from opt_core.attn import pair_fused as PF
    from opt_core.kernels import transition as KT

    w = STATE.get("word") or "fast"
    N, C = int(x.shape[-2]), int(x.shape[-1])
    trying(LEVER, x.shape)
    try:
        y, sel = KT.transition(
            x, kt_weights(module), word=w, residual=residual, n_tokens=N, family="pair", timing="eager"
        )
    except KT.Refusal as e:
        if "build_failed" in str(e.kind) or "import:" in str(e.kind):
            kernel_error(LEVER, e)
        reason = "refused:" + str(e.kind).split(":")[0]
        _note_plan(C, N, reason)
        raise PF.Unsupported(reason)
    arm = sel.row + (f":{sel.variant}" if sel.variant else "")
    # If the dispatcher picks a PyTorch implementation, fall back to the previously installed forward.
    if sel.row in KT.STOCK_ROWS:
        cellw = (sel.cell_key or "").split("|")
        reason = "stock_row:" + (
            ("n" + cellw[3].split("=")[-1]) if len(cellw) > 3 and cellw[3].startswith("N") else f"n{N}"
        )
        _note_plan(C, N, "stock")
        raise PF.Unsupported(reason)
    _note_plan(C, N, f"{arm}/{sel.cls}")
    rows = STATE.setdefault("rows", {})
    rows[arm] = rows.get(arm, 0) + 1
    L = STATE.get("ledger")
    if L is not None:
        L.set("rows", ",".join(f"{k}:{v}" for k, v in sorted(rows.items())))
    return y


def geometry(module):
    """Return (C, factor), a Transition's channel count and expansion factor."""
    C = int(module[2].weight.shape[0])
    return C, int(module[1].linear.weight.shape[0]) // (2 * C)


def refusal(module, x) -> Optional[str]:
    """Return why this call can't use the fused kernel, or None.

    `registry.LEVERS` lists the expected reasons by prefix.
    """
    import torch

    if module.training:
        return "training"
    if not torch.is_tensor(x):
        return "rank"
    if x.dtype != torch.bfloat16:
        return "dtype:" + str(x.dtype).replace("torch.", "")
    if x.dim() < 3:
        return "rank"
    C, factor = geometry(module)
    if C != PC.TRUNK_C or int(x.shape[-1]) != PC.TRUNK_C:
        return f"c:{int(x.shape[-1])}"
    if factor != PC.TRUNK_N:
        return f"factor:{factor}"
    if not x.is_cuda:
        return "cpu"
    return None


def note_served(x) -> None:
    L = STATE["ledger"]
    if L is not None:
        L.serve(f"{'x'.join(str(int(d)) for d in x.shape[:-2])}x{int(x.shape[-2])}")
        TC.note_upstream(x, "upstream_pair_transition")


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        TR = importlib.import_module(TARGET)
        import torch  # noqa: F401
        import opt_core
        from opt_core.attn import pair_fused as PF
        from opt_core.kernels import transition as KT
        from opt_core.counters import Ledger
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}")
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    w = word(mode)
    row = KT.split_word(w)[0]
    if w not in KT.TIER_WORDS and row not in KT.ROW_NAMES:
        return Installed(LEVER, False, reason=f"unknown_word:{w}")
    if row in KT.STOCK_ROWS or row in KT.SCHEDULE_ROWS:
        return Installed(LEVER, False, reason=f"word_names_no_kernel:{w}")
    pinned = w not in KT.TIER_WORDS
    ledger = Ledger(NAME, impl=f"opt_core.kernels.transition@{opt_core.__version__}:{w}", origin="core", expected=words)
    STATE["ledger"] = ledger
    STATE["word"] = w
    STATE["rows"] = {}
    STATE["plan"] = {}
    ledger.set("copies", 0)
    ledger.set("word", w)
    ledger.set("pinned", int(pinned))
    ledger.set("rows", "none")
    ledger.set("plan", "none")
    stock = TR.Transition.forward  # Upstream's forward, possibly wrapped by an earlier optimization.

    def forward(self, x):
        why = refusal(self, x)
        if why is not None:
            ledger.fallback(why)
            return stock(self, x)
        xin = x
        if not xin.is_contiguous():  # Copy strided inputs here so the copy is counted.
            xin = xin.contiguous()
            ledger.count("copies")
        word_ = err = None
        try:
            u = fused(self, xin, residual=False)
        except PF.Unsupported as e:
            word_ = e.reason
        except Exception as e:  # noqa: BLE001
            err = kernel_error(LEVER, e)
        if word_ is not None or err is not None:
            if word_ is not None:
                ledger.fallback(word_)
            else:
                ledger.error(err)
            return stock(self, x)
        ledger.serve(f"{'x'.join(str(int(d)) for d in x.shape[:-2])}x{int(x.shape[-2])}")
        TC.note_upstream(x, "upstream_pair_transition")
        return u

    forward.__qualname__ = f"Transition.forward[atlasfold_opt:{LEVER}]"
    rebind(TR.Transition, "forward", forward, stock)
    return Installed(
        LEVER,
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[PC.gate_for(ledger, words)],
        facts={"impl": ledger.impl, "ledger": ledger, "word": w, "pinned": pinned},
    )
