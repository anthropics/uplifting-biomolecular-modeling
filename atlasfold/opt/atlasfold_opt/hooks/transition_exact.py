"""Exact-mode fused kernel for atlasfold's SwiGLU transition.

Follows primitives/transition.py: `Transition(channel, n)`. By default, calls that the kernel cannot
handle bit-identically fall back to upstream's forward.
"""

import os
from typing import Optional

from . import Installed, kernel_error, rebind, trying
from . import transition_chunk as TC
from . import pair_cells as PC

LEVER = "transition_exact"
NAME = "LOCAL.fused_transition"
TARGET = "atlasfold.model.network.primitives.transition"
WORD_ENV = "AFO_TRANSITION_EXACT_WORD"
WORD_DEFAULT = "exact"
EXACT_TIER_WORDS = ("exact", "faithful")
FAMILY_OF_C = {128: "pair", 384: "single", 768: "single"}


def word() -> str:
    return (os.environ.get(WORD_ENV) or "").strip() or WORD_DEFAULT


def word_ok(w: str, KT) -> Optional[str]:
    """Return None if `w` is allowed in exact mode, else the skip reason."""
    if w in EXACT_TIER_WORDS:
        return None
    if w in KT.TIER_WORDS:
        return f"word_not_exact_class:{w}"
    row = KT.split_word(w)[0]
    if row not in KT.ROW_NAMES:
        return f"unknown_word:{w}"
    if row in KT.STOCK_ROWS or row in KT.SCHEDULE_ROWS:
        return f"word_names_no_kernel:{w}"
    return None


def geometry(module):
    """Return (C, factor), a Transition's channel count and expansion factor."""
    C = int(module[2].weight.shape[0])
    return C, int(module[1].linear.weight.shape[0]) // (2 * C)


def refusal(module, x) -> Optional[str]:
    """Return why this call must run upstream's forward, or None."""
    import torch

    if module.training:
        return "training"
    if not torch.is_tensor(x):
        return "rank"
    if x.dtype != torch.bfloat16:
        return "dtype:" + str(x.dtype).replace("torch.", "")
    if x.dim() < 3:
        return "rank"
    if not x.is_cuda:
        return "cpu"
    return None


def weights(module, KT):
    """Pack and cache the module's weights for the kernel, rejecting linear-layer biases."""
    W = getattr(module, "_afo_kt_transition_w", None)
    if W is None:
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


def stock_word(sel, C, N) -> str:
    if C != 128:
        return f"stock_row:c{C}"
    cellw = (sel.cell_key or "").split("|")
    size = ("n" + cellw[3].split("=")[-1]) if len(cellw) > 3 and cellw[3].startswith("N") else f"n{N}"
    return "stock_row:" + size


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        TR = importlib.import_module(TARGET)
        import torch  # noqa: F401
        import opt_core
        from opt_core.kernels import transition as KT
        from opt_core.counters import Ledger
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}")
    w = word()
    bad = word_ok(w, KT)
    if bad is not None:
        return Installed(LEVER, False, reason=bad)
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    pinned = w not in KT.TIER_WORDS
    ledger = Ledger(NAME, impl=f"opt_core.kernels.transition@{opt_core.__version__}:{w}", origin="core", expected=words)
    ledger.set("copies", 0)
    ledger.set("word", w)
    ledger.set("pinned", int(pinned))
    ledger.set("rows", "none")
    ledger.set("plan", "none")
    plan, rows = {}, {}
    cache = {}
    stock = TR.Transition.forward  # Upstream forward, or the transition_chunk wrapper if installed earlier.

    def resolve(C, hidden, N):
        key = (C, hidden, N)
        got = cache.get(key)
        if got is None:
            fam = FAMILY_OF_C.get(C, "pair")
            try:
                sel = KT.select(
                    w,
                    c=C,
                    hidden=hidden,
                    n_tokens=N,
                    dtype="bf16",
                    direction="fwd",
                    timing="eager",
                    family=fam,
                    ln_given=True,
                )
                if sel.row in KT.STOCK_ROWS:
                    got = ("stock", stock_word(sel, C, N))
                else:
                    got = ("serve", sel.row + (f":{sel.variant}" if sel.variant else ""), str(sel.cls))
            except KT.Refusal as e:
                got = ("refused", "refused:" + str(e.kind).split(":")[0])
            cache[key] = got
            plan[f"{C}/{N}"] = (got[1] + (f"/{got[2]}" if got[0] == "serve" else "")) if got[0] != "stock" else "stock"
            ledger.set("plan", ",".join(f"{k}:{v}" for k, v in sorted(plan.items())))
        return got

    def forward(self, x):
        why = refusal(self, x)
        if why is not None:
            ledger.fallback(why)
            return stock(self, x)
        C, factor = geometry(self)
        N = int(x.shape[-2])
        got = resolve(C, factor * C, N)
        if got[0] != "serve":
            ledger.fallback(got[1])
            return stock(self, x)
        row_word = got[1]
        xin = x
        if not xin.is_contiguous():
            xin = xin.contiguous()
            ledger.count("copies")
        err = ref = None
        try:
            trying(LEVER, x.shape)
            W = weights(self, KT)
            x_ln = self[0](xin)  # Use the module's own LayerNorm, bf16 in and out.
            if not x_ln.is_contiguous():
                x_ln = x_ln.contiguous()
                ledger.count("copies")
            u, _sel = KT.transition(
                xin,
                W,
                word=row_word,
                residual=False,
                x_ln=x_ln,
                n_tokens=N,
                family=FAMILY_OF_C.get(C, "pair"),
                timing="eager",
            )
        except KT.Refusal as e:
            if "build_failed" in str(e.kind) or "import:" in str(e.kind):
                kernel_error(LEVER, e)
            ref = "refused:" + str(e.kind).split(":")[0]
        except Exception as e:  # noqa: BLE001
            err = kernel_error(LEVER, e)
        if ref is not None or err is not None:
            if ref is not None:
                ledger.fallback(ref)
            else:
                ledger.error(err)
            return stock(self, x)
        rows[row_word] = rows.get(row_word, 0) + 1
        ledger.set("rows", ",".join(f"{k}:{v}" for k, v in sorted(rows.items())))
        ledger.serve(f"{'x'.join(str(int(d)) for d in x.shape[:-2])}x{N}")
        TC.note_upstream(x, "upstream_transition_exact")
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
