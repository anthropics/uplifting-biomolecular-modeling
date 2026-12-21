"""Apply further optimizations after `hoist.install(model)`.

Two are defined here. `featdiet` drops the `[N_atom, N_atom]` bond mask, which inference never
reads. `padmask` builds local attention padding masks from indices instead of dense
`[N_atom, N_atom]` tensors. Neither changes model outputs.
"""

import functools
import math
import sys
from typing import Dict, Iterable

from . import precision, rowpipe, sdedup

TAG = "sizeceil"
N_QUERIES, N_KEYS = 32, 128  # Atom attention window sizes.
DIET_KEYS = ("bond_mask",)  # Featurizer outputs unused at inference.
MASK_CACHE_CAP = 64  # Matches the cap on `_MASK_CACHE` entries in the hoist module.
_STATE: Dict[str, object] = {"featdiet_dropped_bytes": 0, "calls": {"qk_mask": 0, "dense_bias": 0, "h5_seed": 0}}


def window_valid(n: int, n_queries: int, n_keys: int, device):
    """Return the local attention validity mask, [n_trunks, n_queries, n_keys].

    Matches upstream's padded dense mask (primitives.py:292-407).
    """
    import torch

    n_trunks = int(math.ceil(n / n_queries))
    pad_left = (n_keys - n_queries) // 2
    t = torch.arange(n_trunks, device=device)[:, None, None] * n_queries
    i = torch.arange(n_queries, device=device)[None, :, None]
    j = torch.arange(n_keys, device=device)[None, None, :]
    g = t + j - pad_left
    return ((t + i) < n) & (g >= 0) & (g < n)


def analytic_bias(n: int, n_queries: int, n_keys: int, inf: float, dtype, device, n_lead: int):
    """Return the padding bias, equal to `rearrange_to_dense_trunk(attn_bias=None)`'s `attn_bias_trunked`."""
    import torch

    valid = window_valid(n, n_queries, n_keys, device)
    bias = torch.zeros(valid.shape, dtype=dtype, device=device).masked_fill_(~valid, -inf)
    return bias.reshape(*(1,) * n_lead, *valid.shape)


def _wrap_qk(stock_fn):
    @functools.wraps(stock_fn)
    def rearrange_qk_to_dense_trunk(
        q, k, dim_q, dim_k, n_queries: int = 32, n_keys: int = 128, compute_mask: bool = True
    ):
        q_tr, k_tr, info = stock_fn(q, k, dim_q, dim_k, n_queries=n_queries, n_keys=n_keys, compute_mask=False)
        if compute_mask:
            q0 = q[0] if isinstance(q, list) else q
            dq = dim_q[0] if isinstance(dim_q, list) else dim_q
            m = window_valid(q0.size(dq), n_queries, n_keys, q0.device)
            info["mask_trunked"] = m.reshape(*(1,) * len(q0.shape[:-2]), *m.shape)
            _STATE["calls"]["qk_mask"] += 1
        return q_tr, k_tr, info

    rearrange_qk_to_dense_trunk._pxdesign_opt_lever = "padmask"
    return rearrange_qk_to_dense_trunk


def _wrap_dense(stock_fn, stock_qk_fn):
    @functools.wraps(stock_fn)
    def rearrange_to_dense_trunk(q, k, v, n_queries: int, n_keys: int, attn_bias=None, inf: float = 1e10):
        if attn_bias is not None:
            return stock_fn(q, k, v, n_queries=n_queries, n_keys=n_keys, attn_bias=attn_bias, inf=inf)
        q_tr, kv_tr, info = stock_qk_fn(
            q=q, k=[k, v], dim_q=-2, dim_k=[-2, -2], n_queries=n_queries, n_keys=n_keys, compute_mask=False
        )
        bias = analytic_bias(q.shape[-2], n_queries, n_keys, inf, q.dtype, q.device, len(q.shape[:-2]))
        _STATE["calls"]["dense_bias"] += 1
        return q_tr, kv_tr[0], kv_tr[1], bias, info["q_pad"]

    rearrange_to_dense_trunk._pxdesign_opt_lever = "padmask"
    return rearrange_to_dense_trunk


def _wrap_h5(hoist_mod):
    """Wrap the hoisted local attention to prefill its padding-mask cache.

    The cache key must match the one the hoist module uses for `_MASK_CACHE`.
    """
    hoisted = hoist_mod._local_attention_hoisted

    @functools.wraps(hoisted)
    def _local_attention(
        q,
        k,
        v,
        n_queries,
        n_keys,
        attn_bias=None,
        trunked_attn_bias=None,
        inf=1e10,
        use_efficient_implementation=False,
        inplace_safe=False,
        chunk_size=None,
    ):
        if attn_bias is None and hoist_mod._STATE.get("cache") is not None:
            n = int(q.shape[-2])
            key = (n, int(n_queries), int(n_keys), float(inf), q.dtype, q.device, len(q.shape[:-2]))
            cache = hoist_mod._MASK_CACHE
            if key not in cache:
                cache[key] = analytic_bias(n, n_queries, n_keys, inf, q.dtype, q.device, len(q.shape[:-2]))
                _STATE["calls"]["h5_seed"] += 1
                while len(cache) > MASK_CACHE_CAP:
                    cache.pop(next(iter(cache)))
        return hoisted(
            q,
            k,
            v,
            n_queries,
            n_keys,
            attn_bias=attn_bias,
            trunked_attn_bias=trunked_attn_bias,
            inf=inf,
            use_efficient_implementation=use_efficient_implementation,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )

    _local_attention._pxdesign_opt_lever = "padmask"
    return _local_attention


def apply_padmask(hoist_mod=None) -> dict:
    import protenix.model.modules.primitives as PR
    import protenix.model.modules.transformer as TR

    fields = {}
    if getattr(PR.rearrange_qk_to_dense_trunk, "_pxdesign_opt_lever", None) != "padmask":
        stock_qk = PR.rearrange_qk_to_dense_trunk
        PR._pxdesign_opt_stock_rearrange_qk_to_dense_trunk = stock_qk
        PR.rearrange_qk_to_dense_trunk = _wrap_qk(stock_qk)
        # transformer.py imports this name directly, so rebind it there too.
        if getattr(TR, "rearrange_qk_to_dense_trunk", None) is stock_qk:
            TR.rearrange_qk_to_dense_trunk = PR.rearrange_qk_to_dense_trunk
        PR._pxdesign_opt_stock_rearrange_to_dense_trunk = PR.rearrange_to_dense_trunk
        PR.rearrange_to_dense_trunk = _wrap_dense(PR.rearrange_to_dense_trunk, stock_qk)
    hoist_mod = hoist_mod or sys.modules.get("pxd_hoisting.hoist")
    if hoist_mod is not None and PR._local_attention is getattr(hoist_mod, "_local_attention_hoisted", None):
        PR._local_attention = _wrap_h5(hoist_mod)
    fields["rearrange_qk_to_dense_trunk"] = (
        getattr(PR.rearrange_qk_to_dense_trunk, "_pxdesign_opt_lever", None) == "padmask"
    )
    fields["rearrange_to_dense_trunk"] = getattr(PR.rearrange_to_dense_trunk, "_pxdesign_opt_lever", None) == "padmask"
    fields["transformer_alias"] = (
        getattr(getattr(TR, "rearrange_qk_to_dense_trunk", None), "_pxdesign_opt_lever", None) == "padmask"
    )
    fields["h5_seeded"] = (
        getattr(PR._local_attention, "_pxdesign_opt_lever", None) == "padmask" if hoist_mod is not None else None
    )
    return fields


def featdiet(data) -> int:
    """Drop DIET_KEYS from a featurized item in place and return bytes saved."""
    import torch

    f = data.get("input_feature_dict") if isinstance(data, dict) else None
    if f is None:
        return 0
    freed = 0
    for k in DIET_KEYS:
        t = f.pop(k, None)
        if torch.is_tensor(t):
            freed += t.numel() * t.element_size()
    _STATE["featdiet_dropped_bytes"] = int(_STATE["featdiet_dropped_bytes"]) + freed
    return freed


def apply_featdiet() -> dict:
    from pxdesign.runner import inference as I

    cls = I.InferenceRunner
    if getattr(cls.predict, "_pxdesign_opt_lever", None) != "featdiet":
        inner = cls.predict

        @functools.wraps(inner)
        def predict(self, data, *a, **kw):
            featdiet(data)
            return inner(self, data, *a, **kw)

        predict._pxdesign_opt_lever = "featdiet"
        cls.predict = predict
    return {"predict_wrapped": getattr(cls.predict, "_pxdesign_opt_lever", None) == "featdiet"}


APPLIERS = {
    "featdiet": lambda hoist_mod=None: apply_featdiet(),
    "padmask": lambda hoist_mod=None: apply_padmask(hoist_mod),
    "rowpipe": lambda hoist_mod=None: rowpipe.apply_rowpipe(hoist_mod),
    "tf32": lambda hoist_mod=None: precision.apply_tf32(hoist_mod),
    "sdedup": lambda hoist_mod=None: sdedup.apply(hoist_mod),
}
REQUIRED_FIELDS = {
    "featdiet": ("predict_wrapped",),
    "padmask": ("rearrange_qk_to_dense_trunk", "rearrange_to_dense_trunk", "h5_seeded"),
    "rowpipe": ("prepare_cache_rebound", "resolved_by_global"),
    "tf32": ("applied",),
    "sdedup": ("hook",),
}
RUNTIME_GATES = {"sdedup": sdedup.gate}
RUNTIME_CENSUS = {"sdedup": sdedup.stats}


def apply(names: Iterable[str], hoist_mod=None) -> dict:
    """Apply the named optimizations and report which were applied or fell back."""
    names = list(names)
    rec = {"planned": names, "applied": [], "fallback": [], "skipped": [], "fields": {}, "reasons": {}}
    for name in names:
        if name not in APPLIERS:
            rec["fallback"].append(name)
            rec["reasons"][name] = f"unknown package optimization {name!r}, expected one of {sorted(APPLIERS)}"
            continue
        try:
            fields = APPLIERS[name](hoist_mod)
        except (ImportError, AttributeError) as e:
            rec["fallback"].append(name)
            rec["reasons"][name] = f"{type(e).__name__}: {e}"
            continue
        rec["fields"].update({f"{name}_{k}": v for k, v in fields.items()})
        missing = [f for f in REQUIRED_FIELDS[name] if fields.get(f) is False]
        if missing:
            rec["fallback"].append(name)
            rec["reasons"][name] = "patch points not in place after apply(): " + ",".join(missing)
        else:
            rec["applied"].append(name)
    return rec


def stats() -> dict:
    return {"featdiet_dropped_bytes": _STATE["featdiet_dropped_bytes"], "calls": dict(_STATE["calls"])}
