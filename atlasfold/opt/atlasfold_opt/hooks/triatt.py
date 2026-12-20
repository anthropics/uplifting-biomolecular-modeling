"""Dispatch AtlasFold's cuEquivariance triangle attention to opt_core's triattn kernels.

Shapes: q/k/v [B, L, H, L, D], bias [B, 1, H, L, L], mask [B, L, 1, 1, L]. Unsupported calls fall
back to the upstream op. Under autocast, kernels are selected by the autocast dtype.
"""

from typing import Dict

from . import Installed, kernel_error, rebind, trying

LEVER = "flash_triattn"
NAME = "F1.flash_triattn"
TARGET = "atlasfold.model.network.primitives.triangle_update"
TIER_OF_MODE = {"fast": "fast", "big": "big"}
FORM = "mask_bias"  # Key mask plus pair bias.
QUALNAME = "cueq_tri_attn[atlasfold_opt:flash_triattn]"


def word(mode: str = "fast") -> str:
    return TIER_OF_MODE.get(mode, "fast")


def unwrap(fn):
    """Return the upstream function beneath any kit wrappers."""
    seen = 0
    while getattr(fn, "__wrapped_stock__", None) is not None and seen < 8:
        fn = fn.__wrapped_stock__
        seen += 1
    return fn


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        tu = importlib.import_module(TARGET)
        import torch
        import opt_core
        from opt_core.counters import Ledger
        from opt_core.kernels import triattn as T
        from opt_core.attn import pair_fused as PF
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}".replace(" ", "_"))
    w = word(mode)
    inner = tu.cueq_tri_attn
    stock_raw = unwrap(inner)
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    ledger = Ledger(
        NAME, impl=f"opt_core.kernels.triattn@{opt_core.__version__}:{w}", origin="core", expected=words, max_shapes=16
    )
    rows: Dict[str, int] = {}
    plan: Dict[int, str] = {}
    sels: Dict[tuple, object] = {}

    def stock_kw(q, k, v, bias, mask=None, scale=None):
        return stock_raw(q, k, v, bias, mask, scale)

    def select(q5):
        """Return the cached kernel selection for this call's dtype and shape."""
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else q5.dtype
        key = (T.norm_dtype(dt), int(q5.shape[-1]), int(q5.shape[-3]), int(q5.shape[-2]))
        if key not in sels:
            sels[key] = PF.resolve_tier_core(w, cc, key[0], key[1], key[2], key[3], form=FORM)
            plan[key[3]] = sels[key].row
        return sels[key]

    def cueq_tri_attn(q, k, v, bias, mask, scale):
        if q.dim() < 5 or mask is None:
            ledger.fallback("rank")
            return inner(q, k, v, bias, mask, scale)
        shp = q.shape
        q5, k5, v5 = q.reshape(-1, *q.shape[-4:]), k.reshape(-1, *k.shape[-4:]), v.reshape(-1, *v.shape[-4:])
        b5, m5 = bias.reshape(-1, *bias.shape[-4:]).float(), mask.reshape(-1, *mask.shape[-4:])
        try:
            trying(LEVER, q5.shape)
            sel = select(q5)
            if sel.cls == "stock":
                ledger.fallback(f"stock_row:{sel.row}")
                return inner(q, k, v, bias, mask, scale)
            o = T.triangle_attention(q5, k5, v5, b5, m5, scale, word=w, stock=stock_kw, selection=sel, form=FORM)
        except T.Refusal as e:
            ledger.fallback(str(e.kind).replace(" ", "_")[:60])
            return inner(q, k, v, bias, mask, scale)
        except Exception as e:  # noqa: BLE001  # The error is reported at exit.
            ledger.error(kernel_error(LEVER, e))
            return inner(q, k, v, bias, mask, scale)
        rows[sel.row] = rows.get(sel.row, 0) + 1
        ledger.serve(f"{int(q5.shape[0])}x{int(q5.shape[-2])}")
        return o.view(*shp)

    cueq_tri_attn.__qualname__ = QUALNAME
    cueq_tri_attn.__afo_tier_word__ = w
    rebind(tu, "cueq_tri_attn", cueq_tri_attn, inner)
    ledger.set("word", w)

    def line():
        ledger.set("rows", ",".join(f"{r}:{n}" for r, n in sorted(rows.items())) or "none")
        ledger.set("plan", ",".join(f"{n}:{r}" for n, r in sorted(plan.items())) or "none")
        return ledger.line(tag)

    from . import pair_cells as PC

    return Installed(
        LEVER,
        True,
        lines=[line],
        gates=[PC.gate_for(ledger, words)],
        facts={"impl": ledger.impl, "ledger": ledger, "word": w, "rows": rows, "plan": plan, "cc": cc},
    )
