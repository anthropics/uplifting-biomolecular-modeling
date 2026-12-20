"""Compute atom attention keys and values once per atom row, not once per key window.

The key windows a_k, built in AtomTransformerStack.forward (diffusion_transformer.py) and misc.py
LocalAttentionIndex.to_k L121-138, are overlapping views of a single matrix. The key AdaLN
(normalization.py L71-76) and the key and value projections of Attention.forward (L69) are row-wise.
This module replaces CrossAttention.forward (attention.py L266-294) to apply them once to each
matrix row, then passes k and v as window views to the unchanged attention call (L285, verbatim).
The key side restates upstream's code, and the query side is upstream's call sequence. The
arithmetic matches upstream, but the smaller matmuls may select different BLAS kernels.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from . import Installed, rebind, size_gated

NAME = "LOCAL.atlasfold.atom_kdedup"
ENV = "AFO_ATOM_KDEDUP"
TARGET = "atlasfold.model.network.attention"
T_NORM = "atlasfold.model.network.primitives.normalization"
IMPL = "rows(adaln_k,linear_k,linear_v)+unfold_view"
EXPECTED = ("disabled", "below_exact_min_rows")
# Attention.forward wrappers that compute k and v by calling linear_k and linear_v.
KNOWN_ATTENTION_WRAPPERS = ("Attention.forward[atlasfold_opt:atom_sdpa]",)
SOURCE_SHA256 = {  # Hashes of the upstream source that is restated (CrossAttention, AdaLN) or relied on (Attention).
    "CrossAttention.forward": ("e090db6b55a3b9b53556bbf3da2089f7589195d6b61b89751984abfcffeb58c5",),
    "AdaLN.forward": ("2365a0ab8c97565094c686043c4e7d46c14b3b9effc10c554c695efbd4b8f680",),
    "Attention.forward": ("ce542cab4d11c7d851d4743597a8c0ae27a11ea1b2b27ad7ee88c59b3e1880bd",),
}
STASH = "_atlasfold_opt_atom_kdedup_kv"  # Set on the Attention instance for the duration of one call.
KV_TAG = "atlasfold_opt:atom_kdedup.kv"
# `kv_contiguous` copies k and v windows instead of returning views.
_STATE = {"override": None, "kv_contiguous": False, "exact_min_rows": 0}
# Minimum key rows (`Rn`) for this path in `exact` mode, by compute capability.
# Fewer rows can select a different BLAS kernel and change results.
EXACT_MIN_ROWS = {(9, 0): 0, (8, 0): 9072}
EXACT_MIN_ROWS_DEFAULT = 9072


def exact_min_rows(mode: str, cc) -> int:
    if mode != "exact" or cc is None:
        return 0
    return int(EXACT_MIN_ROWS.get(tuple(cc), EXACT_MIN_ROWS_DEFAULT))


def _cc():
    try:
        return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def enabled() -> bool:
    if _STATE["override"] is not None:
        return bool(_STATE["override"])
    return os.environ.get(ENV, "1") != "0"


def unfold_rows(t) -> Optional[SimpleNamespace]:
    """Return t's window layout and underlying rows, or None if t is not a sliding-window view."""
    if not isinstance(t, torch.Tensor) or t.dim() != 5:
        return None
    B, N, W, Lk, c = (int(x) for x in t.shape)
    sB, sN, sW, sL, sc = (int(x) for x in t.stride())
    if c < 1 or Lk < 1 or W < 1 or sc != 1 or sL != c or sW <= 0 or sW % c != 0:
        return None
    step = sW // c
    if step > Lk:
        return None
    if (B > 1 and sB < 0) or (N > 1 and sN < 0):
        return None
    Rn = (W - 1) * step + Lk
    off = int(t.storage_offset())
    need = off + (B - 1) * (sB if B > 1 else 0) + (N - 1) * (sN if N > 1 else 0) + Rn * c
    try:
        have = t.untyped_storage().nbytes() // t.element_size()
    except Exception:  # noqa: BLE001
        return None
    if need > have:
        return None
    rows = t.as_strided((B, N, Rn, c), (sB if B > 1 else Rn * c, sN if N > 1 else Rn * c, c, 1), off)
    return SimpleNamespace(B=B, N=N, W=W, Lk=Lk, c=c, step=step, Rn=Rn, rows=rows)


def fold_windows(rows: torch.Tensor, g: SimpleNamespace) -> torch.Tensor:
    """Return rows [B, N, Rn, c] as windows [B, N, W, Lk, c] with the geometry in `g`."""
    B, N, Rn, c = (int(x) for x in rows.shape)
    assert (B, N, Rn) == (g.B, g.N, g.Rn), ((B, N, Rn), (g.B, g.N, g.Rn))
    rows = rows.contiguous()
    win = rows.as_strided((B, N, g.W, g.Lk, c), (N * Rn * c, Rn * c, g.step * c, c, 1), int(rows.storage_offset()))
    return win.contiguous() if _STATE.get("kv_contiguous") else win


def _kv_forward(mod, owner, which: str):
    """Build a forward for linear_k or linear_v that returns the precomputed result for a_k."""

    def forward(x, *args, **kwargs):
        st = getattr(owner, STASH, None)
        if st is not None and not args and not kwargs and x is st.key:
            st.hits[which] += 1
            return st.k if which == "k" else st.v
        return type(mod).forward(mod, x, *args, **kwargs)

    forward.__qualname__ = f"{type(mod).__name__}.forward[{KV_TAG}.{which}]"
    return forward


def _arm_instances(attn) -> Optional[str]:
    for which, name in (("k", "linear_k"), ("v", "linear_v")):
        m = getattr(attn, name, None)
        if not isinstance(m, torch.nn.Module):
            return f"no_{name}"
        f = m.__dict__.get("forward")
        if f is None:
            m.forward = _kv_forward(m, attn, which)
        elif KV_TAG not in getattr(f, "__qualname__", ""):
            return f"{name}_instance_forward"
    return None


def remove_instances(module) -> int:
    n = 0
    for m in module.modules():
        f = m.__dict__.get("forward")
        if f is not None and KV_TAG in getattr(f, "__qualname__", ""):
            del m.__dict__["forward"]
            n += 1
        if STASH in m.__dict__:
            try:
                delattr(m, STASH)
            except Exception:  # noqa: BLE001
                pass
    return n


def _rollout():
    """Return sampler_hoist's cache for the current sample() call in this thread, or None."""
    try:
        from . import sampler_hoist as SH

        return SH._cur()
    except Exception:  # noqa: BLE001
        return None


def _cond_leaves(ada, Rc: torch.Tensor, cond_key, ledger) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the AdaLN gate and bias computed from the conditioning rows `Rc`.

    Follows normalization.py L74 + the cond-only factors of L76. Cached across diffusion steps when
    sampler_hoist marks `cond_key` as invariant.
    """
    ro = _rollout()
    if ro is not None and "atom_cond" in getattr(ro, "hoists", ()) and id(cond_key) in getattr(ro, "inv_ids", ()):
        key = ("atom_kdedup.rows", id(ada), id(cond_key))
        sb = ro.memo.get(key)
        if sb is None:
            c = ada.layernorm_cond(Rc)
            sb = (ada.sigmoid(ada.linear_g(c)), ada.linear_bias(c))
            ro.memo[key] = sb
            ro.hold(*sb)
            ledger.count("cond_memo_miss")
        else:
            ledger.count("cond_memo_hit")
        return sb
    c = ada.layernorm_cond(Rc)
    ledger.count("cond_per_call")
    return ada.sigmoid(ada.linear_g(c)), ada.linear_bias(c)


def _attention_chain(att_cls) -> Tuple[Optional[str], object]:
    f = att_cls.forward
    depth = 0
    while hasattr(f, "__wrapped_stock__") and depth < 8:
        q = getattr(f, "__qualname__", "")
        if q not in KNOWN_ATTENTION_WRAPPERS:
            return f"attention_wrapper:{q or type(f).__name__}", f
        f = f.__wrapped_stock__
        depth += 1
    return None, f


def source_check() -> Tuple[Optional[str], dict]:
    import importlib
    from opt_core.diffusion_loop.source_guard import source_sha256

    att = importlib.import_module(TARGET)
    norm = importlib.import_module(T_NORM)
    seen = {}
    cur = att.CrossAttention.forward
    if hasattr(cur, "__wrapped_stock__"):
        return f"wrapped:{getattr(cur, '__qualname__', '?')}", seen
    why, inner_att = _attention_chain(att.Attention)
    if why is not None:
        return why, seen
    ada_f = norm.AdaLN.forward
    while hasattr(ada_f, "__wrapped_stock__"):
        ada_f = ada_f.__wrapped_stock__
    for fn, f in (("CrossAttention.forward", cur), ("Attention.forward", inner_att), ("AdaLN.forward", ada_f)):
        try:
            d = source_sha256(f)
        except Exception as e:  # noqa: BLE001
            d = f"unreadable:{type(e).__name__}"
        seen[fn] = d
        if d not in SOURCE_SHA256[fn]:
            return f"source:{fn}", seen
    return None, seen


def make_forward(stock, ledger):
    def forward(self, a_q, a_k, mask, pair_bias=None, single_cond_q=None, single_cond_k=None):
        if not enabled():
            ledger.fallback("disabled")
            return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        if not isinstance(a_q, torch.Tensor) or a_q.dim() != 5:
            ledger.fallback("rank")
            return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        g = unfold_rows(a_k)
        if g is None or int(a_q.shape[-1]) != g.c or tuple(int(x) for x in a_q.shape[:3]) != (g.B, g.N, g.W):
            ledger.fallback("kv_layout")
            return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        if g.Rn < _STATE["exact_min_rows"]:
            ledger.fallback("below_exact_min_rows")
            return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        gc = None
        if self.use_conditioning:
            gc = unfold_rows(single_cond_k)
            if (
                gc is None
                or (gc.W, gc.Lk, gc.step, gc.Rn) != (g.W, g.Lk, g.step, g.Rn)
                or gc.B not in (1, g.B)
                or gc.N not in (1, g.N)
            ):
                ledger.fallback("cond_layout")
                return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        attn = self.attn
        why = _arm_instances(attn)
        if why is not None:
            ledger.fallback(why)
            return stock(self, a_q, a_k, mask, pair_bias, single_cond_q, single_cond_k)
        # This block follows attention.py L266-273 — the query side verbatim. With conditioning, the
        # key side applies AdaLN (normalization.py L71-76) to the rows of a_k.
        if self.use_conditioning:
            assert single_cond_q is not None and single_cond_k is not None
            a_q = self.adaln_a_q(a_q, single_cond_q)
            ada = self.adaln_a_k
            a_rows = ada.layernorm(g.rows)
            sig, bias = _cond_leaves(ada, gc.rows, single_cond_k, ledger)
            a_rows = sig * a_rows + bias
        else:
            assert single_cond_q is None and single_cond_k is None
            a_q = self.layernorm_a_q(a_q)
            a_rows = self.layernorm_a_k(g.rows)

        if self.use_pair_bias:
            assert pair_bias is not None
        else:
            assert pair_bias is None

        if mask.ndim == a_q.ndim - 1:
            mask = mask.unsqueeze(-2)  # [*, Lk] -> [*, 1, Lk]

        # Project the rows to k and v as in attention.py L69, then view them as windows.
        k_w = fold_windows(attn.linear_k(a_rows), g)
        v_w = fold_windows(attn.linear_v(a_rows), g)
        del a_rows
        st = SimpleNamespace(key=a_k, k=k_w, v=v_w, hits={"k": 0, "v": 0})
        setattr(attn, STASH, st)
        try:
            # Prepare attention pair bias input
            # [*, W, Lq/k, c] -> [*, W, H, Lq/k, c_h]
            out = self.attn(a_q, a_k, mask, pair_bias)  # [*, Lq, c]
        finally:
            try:
                delattr(attn, STASH)
            except AttributeError:
                pass
        if st.hits["k"] != 1 or st.hits["v"] != 1:
            ledger.count("kv_unread")
        del st, k_w, v_w

        # Gate output
        g_ = torch.sigmoid(self.linear_g(a_q))  # [*, Lq, c]
        a_q = self.linear_o(g_ * out)  # [*, Lq, c]

        if self.use_conditioning:
            assert single_cond_q is not None
            a_q = torch.sigmoid(self.linear_ada_out(single_cond_q)) * a_q
        ledger.serve(f"W{g.W}xN{g.N}x{int(a_q.shape[-2])}x{g.Lk}r{g.Rn}")
        return a_q

    forward.__qualname__ = "CrossAttention.forward[atlasfold_opt:atom_kdedup]"
    return forward


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    from opt_core.counters import Ledger

    try:
        att = importlib.import_module(TARGET)
        importlib.import_module(T_NORM)
    except Exception as e:  # noqa: BLE001
        return Installed("atom_kdedup", False, reason=f"import:{type(e).__name__}")
    why, seen = source_check()
    if why is not None:
        return Installed("atom_kdedup", False, reason=why, facts={"digests": seen})
    ledger = Ledger(NAME, impl=IMPL, origin="kit", expected=EXPECTED)
    for k in ("cond_memo_hit", "cond_memo_miss", "cond_per_call", "kv_unread"):
        ledger.set(k, 0)
    _STATE["exact_min_rows"] = exact_min_rows(mode, _cc())
    cls = att.CrossAttention
    stock = cls.forward
    rebind(cls, "forward", make_forward(stock, ledger), stock)

    def restore() -> None:
        if getattr(cls.forward, "__wrapped_stock__", None) is stock:
            setattr(cls, "forward", stock)

    def line():
        ev = {"exact_min_rows": _STATE["exact_min_rows"]}
        if not enabled():
            ev["switch"] = f"{ENV}=0"
        return ledger.line(tag, **ev)

    return Installed(
        "atom_kdedup",
        True,
        lines=[line],
        gates=[size_gated(ledger)],
        facts={
            "impl": IMPL,
            "env": os.environ.get(ENV, "1"),
            "digests": seen,
            "ledger": ledger,
            "restore": restore,
            "exact_min_rows": _STATE["exact_min_rows"],
        },
    )
