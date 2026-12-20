"""Flex attention for E1's global layers that handles any sequence length.

The kit's fixed BLOCK_M can crash flex decoding on short queries, so the default `hybrid` form runs
those through upstream's compiled flex_attention. Longer queries use the main flex kernel, where
matching upstream's BLOCK_N keeps the same per-row reduction order.
"""

from __future__ import annotations

import collections

FLEX_ROUTE_FORMS = ("hybrid", "force_flex", "stock_object")
FLEX_SHORT_TOKENS = 128  # Matches torch's flex-decoding threshold.
RECOMPILE_LIMIT = 64  # Each kind of mask compiles separately, so raise torch's default recompile limit.
CTR = collections.Counter()
_R = {"flex": None}


class AnylenRefused(RuntimeError):
    """Raised when a precondition fails, instead of falling back silently."""


def _stock_flex_object():
    from E1.model import flex_attention as FX

    fn = FX.flex_attention
    if fn is None or not hasattr(fn, "_torchdynamo_orig_callable"):
        raise AnylenRefused(
            "E1.model.flex_attention.flex_attention is not E1's compiled function "
            "(E1 compiles it only when CUDA is available)"
        )
    return fn


def flex_route_fns(form: str, kernel_options: dict | None):
    import torch
    from ..attn import adapter

    if form not in FLEX_ROUTE_FORMS:
        raise AnylenRefused(f"Unknown flex attention setting {form!r} (expected one of {FLEX_ROUTE_FORMS})")
    fns = {}
    if form in ("stock_object", "hybrid"):
        stock = _stock_flex_object()

        def flex_stock_object(q, k, v, block_mask=None, _f=stock):
            CTR["flex:stock_object"] += 1
            if adapter._S.get("gradients"):  # Enabling gradients can change rounding, so do it here to match upstream.
                with torch.enable_grad():
                    return _f(
                        *(t.detach().requires_grad_() for t in (q, k, v)),
                        block_mask=block_mask,
                        score_mod=None,
                        enable_gqa=False,
                    ).detach()
            return _f(q, k, v, block_mask=block_mask, score_mod=None, enable_gqa=q.shape[1] != k.shape[1])

        fns["stock_object"] = flex_stock_object
    if form in ("force_flex", "hybrid"):
        from torch.nn.attention.flex_attention import flex_attention as _eager

        KO = dict(kernel_options or {})
        KO["FORCE_USE_FLEX_ATTENTION"] = True

        def flex_force(q, k, v, block_mask=None, _KO=KO):
            return _eager(q, k, v, block_mask=block_mask, kernel_options=_KO)

        compiled = torch.compile(flex_force, dynamic=True) if torch.cuda.is_available() else flex_force

        def flex_force_counted(q, k, v, block_mask=None, _c=compiled):
            CTR["flex:force_flex"] += 1
            limit = torch._dynamo.config.recompile_limit
            try:
                torch._dynamo.config.recompile_limit = max(limit, RECOMPILE_LIMIT)
                return _c(q, k, v, block_mask=block_mask)
            finally:
                torch._dynamo.config.recompile_limit = limit

        fns["force_flex"] = flex_force_counted
        fns["_kernel_options"] = KO
    if form == "hybrid":
        short, long_ = fns["stock_object"], fns["force_flex"]

        def flex_hybrid(q, k, v, block_mask=None, _s=short, _l=long_):
            return (
                _s(q, k, v, block_mask=block_mask)
                if q.shape[-2] < FLEX_SHORT_TOKENS
                else _l(q, k, v, block_mask=block_mask)
            )

        fns["hybrid"] = flex_hybrid
    return fns


def install(form: str = "hybrid") -> dict:
    from ..attn import adapter as A

    cfg = A._S.get("cfg")
    if cfg is None:
        raise AnylenRefused("Apply the attention optimizations first")
    key = (cfg.flex_kernel_options, cfg.flex_dynamic)
    fns = flex_route_fns(form, cfg.kernel_options())
    prev = A._S["flex_fns"].get(key)
    A._S["flex_fns"][key] = fns[form]
    CTR.clear()
    rec = {
        "form": form,
        "key": [dict(key[0]), key[1]],
        "kernel_options_force": fns.get("_kernel_options"),
        "short_tokens": FLEX_SHORT_TOKENS,
        "replaced": prev is not None,
    }
    _R["flex"] = {"key": key, "prev": prev, "rec": rec}
    return rec


def uninstall() -> None:
    f = _R.get("flex")
    if not f:
        return
    try:
        from ..attn import adapter as A

        if f["prev"] is not None:
            A._S["flex_fns"][f["key"]] = f["prev"]
        else:
            A._S["flex_fns"].pop(f["key"], None)
    except Exception:
        pass
    _R["flex"] = None


def in_force() -> bool:
    return _R.get("flex") is not None


def counters() -> dict:
    return dict(CTR)
