"""Optimizations for the Protenix template embedder (AF3 Algorithm 16).

`template_dedupe` evaluates each distinct template once. It repeats upstream's accumulation
verbatim, in the same slot order, so the sum stays bit-identical. The other optimizations run the
template Pairformer's triangle attention, triangle multiplication and pair transition with
opt_core kernels, and fall back to upstream where no kernel applies.

On a card with a served-row rule for the exact transition (opt_core.attn.pair_fused exact_rows: a
cuBLAS piece-remainder effect makes the fused transition's bits differ from the stock's outside that
range) the template transition rides the SAME rule (`stock:tmpl_xtr:above_max_rows` /
`...:below_min_rows`), exactly where `xtr` steps aside; a card without an entry has no range (every
call served).
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import math
import torch
from torch.utils.weak import WeakIdRef

from opt_core.lost import raise_if_from_a_signal
from ptx1_failed import unless_failed

LEVER_NAMES = ("template_dedupe", "tmpl_triatt", "tmpl_trimul", "tmpl_xtr", "tmpl_pairfused", "tmpl_trimul_exact")
CFG = {
    "template_dedupe": False,
    "tmpl_triatt": False,
    "tmpl_trimul": False,
    "tmpl_xtr": False,
    "tmpl_pairfused": False,
    "tmpl_trimul_exact": False,
}
CLASS = {
    "template_dedupe": "exact",
    "tmpl_triatt": "tolerance",
    "tmpl_trimul": "tolerance",
    "tmpl_xtr": "exact",
    "tmpl_pairfused": "tolerance",
    "tmpl_trimul_exact": "exact",
}
# Template-indexed features read by single_template_forward (pairformer.py:1056-1084).
TEMPLATE_KEYS = (
    "template_aatype",
    "template_distogram",
    "template_pseudo_beta_mask",
    "template_unit_vector",
    "template_backbone_frame_mask",
)
TE_MODULE, TE_CLASS = "protenix.model.modules.pairformer", "TemplateEmbedder"
COUNTS: Dict[str, Dict[str, int]] = {"dedupe": {}, "triatt": {}, "trimul": {}, "xtr": {}, "pairfused": {}}
TRIMUL_WORDS = {"exact": "exact", "fast": "fast", "big": "big"}
TRIMUL_WORD = None
STOCK_ROWS = ("cueq", "torch_math")  # Baseline triangle multiplication backends.
_TM: Dict[str, object] = {"provider": None, "error": None, "first": None}
_ORIG: Dict[str, object] = {}
_STATE: Dict[str, object] = {
    "installed": False,
    "error": None,
    "group_key": None,
    "groups": None,
    "items": 0,
    "last_groups": "-",
    "slots_max": 0,
}
_DECISIONS: Dict[Tuple, Tuple[bool, str, str]] = {}  # Cached results of triatt_decision().


def _c(kind: str, word: str, n: int = 1) -> None:
    d = COUNTS.setdefault(kind, {})
    d[word] = d.get(word, 0) + n


def template_groups(feats) -> Optional[List[int]]:
    """Map each template slot to the first slot with identical features, or return None."""
    if not isinstance(feats, dict):
        return None
    vals = [feats.get(k) for k in TEMPLATE_KEYS]
    if any(v is None or not torch.is_tensor(v) or v.dim() < 1 for v in vals):
        return None
    T = int(vals[0].shape[0])
    if any(int(v.shape[0]) != T for v in vals):
        return None
    reps: List[int] = []
    for t in range(T):
        rep = t
        for r in sorted(set(reps)):
            if all(torch.equal(v[t], v[r]) for v in vals):
                rep = r
                break
        reps.append(rep)
    return reps


def _group_key(feats) -> Tuple:
    """Key on tensor identity and version, not data_ptr(), which a new input can reuse."""
    return tuple((WeakIdRef(feats[k]), feats[k].is_inference() or feats[k]._version) for k in TEMPLATE_KEYS)


def _groups_for(feats) -> Optional[List[int]]:
    """Return template_groups(feats), cached across recycles of the same input."""
    try:
        key = _group_key(feats)
    except Exception:
        return template_groups(feats)
    if _STATE["group_key"] != key:
        g = template_groups(feats)
        _STATE["group_key"], _STATE["groups"] = key, g
        _STATE["items"] = int(_STATE["items"]) + 1
        if g is not None:
            _STATE["last_groups"] = groups_word(g)
            _STATE["slots_max"] = max(int(_STATE["slots_max"]), len(g))
    return _STATE["groups"]


def groups_word(groups: Sequence[int]) -> str:
    by: Dict[int, List[int]] = {}
    for t, r in enumerate(groups):
        by.setdefault(r, []).append(t)
    return "|".join(",".join(str(t) for t in ts) for _, ts in sorted(by.items())) or "-"


def _dedupe_forward(
    self,
    input_feature_dict,
    z,
    pair_mask=None,
    triangle_attention="torch",
    triangle_multiplicative="torch",
    inplace_safe=False,
    chunk_size=None,
):
    """Run TemplateEmbedder.forward (pairformer.py:982-1039), evaluating each distinct template once."""
    stock = _ORIG["forward"]
    _c("dedupe", "calls")
    if "template_aatype" not in input_feature_dict or self.n_blocks < 1:  # Upstream's own early return.
        _c("dedupe", "stock:untemplated")
        return stock(
            self,
            input_feature_dict,
            z,
            pair_mask=pair_mask,
            triangle_attention=triangle_attention,
            triangle_multiplicative=triangle_multiplicative,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
    try:
        groups = _groups_for(input_feature_dict)
    except Exception as e:
        raise_if_from_a_signal(e)
        groups, _STATE["error"] = None, "groups:%s" % type(e).__name__
    if groups is None:
        _c("dedupe", "stock:unkeyed")
        return stock(
            self,
            input_feature_dict,
            z,
            pair_mask=pair_mask,
            triangle_attention=triangle_attention,
            triangle_multiplicative=triangle_multiplicative,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
    # This is upstream's preamble, verbatim (pairformer.py:1012-1023).
    asym_id = input_feature_dict["asym_id"]
    multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(z.dtype)
    num_residues = z.shape[0]
    num_templates = input_feature_dict["template_aatype"].shape[0]
    query_num_channels = z.shape[-1]
    if pair_mask is None:
        pair_mask = z.new_ones(z.shape[:-1])
    z = self.layernorm_z(z)
    # Sum with upstream's accumulation code, in upstream's slot order (pairformer.py:1024-1035).
    last = {}
    for t, r in enumerate(groups):
        last[r] = t
    kept = {}
    u = 0
    for template_id in range(num_templates):
        r = groups[template_id]
        if r == template_id:
            v = self.single_template_forward(
                template_id=template_id,
                input_feature_dict=input_feature_dict,
                z=z,
                pair_mask=pair_mask,
                multichain_mask=multichain_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
            _c("dedupe", "evaluated")
        else:
            v = kept[r]
            _c("dedupe", "reused")
        u = u + v
        if last[r] > template_id:
            kept[r] = v
        else:
            kept.pop(r, None)
        del v
    _c("dedupe", "slots", int(num_templates))
    # This is upstream's tail, verbatim (pairformer.py:1036-1039).
    u = u / (1e-7 + num_templates)
    u = self.linear_no_bias_u(self.relu(u))
    assert u.shape == (num_residues, num_residues, query_num_channels)
    return u


def _te_class():
    import importlib

    return getattr(importlib.import_module(TE_MODULE), TE_CLASS)


def set_dedupe(on: bool) -> bool:
    """Install or remove the deduplicating forward and return whether it is installed."""
    on = bool(on)
    CFG["template_dedupe"] = on
    TE = _te_class()
    if "forward" not in _ORIG:
        _ORIG["forward"] = TE.forward
    if on and TE.forward is not _dedupe_forward:
        TE.forward = _dedupe_forward
    elif not on and TE.forward is _dedupe_forward:
        TE.forward = _ORIG["forward"]
    _STATE["installed"] = TE.forward is _dedupe_forward
    return bool(_STATE["installed"])


def describe_dedupe() -> dict:
    c = COUNTS.get("dedupe") or {}
    return {
        "installed": bool(_STATE["installed"]),
        "class": CLASS["template_dedupe"],
        "calls": int(c.get("calls", 0)),
        "evaluated": int(c.get("evaluated", 0)),
        "reused": int(c.get("reused", 0)),
        "slots": int(c.get("slots", 0)),
        "items": int(_STATE["items"]),
        "groups": str(_STATE["last_groups"]),
        "slots_per_call": int(_STATE["slots_max"]),
        "stock": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("stock:")},
        "error": _STATE["error"],
    }


def triatt_cells(lever: str, c: int, heads: int, dim: int) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """Return the pair_fused kernels the fused attention block needs for `lever`."""
    if lever == "gflash" and CFG.get("tmpl_pairfused"):
        return [
            ("fpf", "prologue", (int(c), int(heads), int(dim))),
            ("fpf", "epilogue", (int(c), int(heads), int(dim))),
        ]
    if lever == "gflash":
        return [("lnl", "ln_linear", (int(c),)), ("lnl", "gate_transpose", (int(heads) * int(dim),))]
    return [("fpf", "prologue", (int(c), int(heads), int(dim))), ("fpf", "epilogue", (int(c), int(heads), int(dim)))]


def _preflight(wanted, device):
    from opt_core.attn import pair_fused as PF

    return PF.preflight(wanted, device)


def triatt_decision(lever: str, c: int, heads: int, dim: int, device=None) -> Tuple[bool, str, str]:
    """Check kernel support for template attention and return (supported, status, kernels)."""
    key = (lever, int(c), int(heads), int(dim), str(device))
    if key not in _DECISIONS:
        wanted = triatt_cells(lever, c, heads, dim)
        cells = "+".join("%s:%s(%s)" % (i, p, "x".join(str(x) for x in k)) for i, p, k in wanted)
        try:
            ds = _preflight(wanted, device)
            bad = [d for d in ds if not d.served]
            _DECISIONS[key] = (
                not bad,
                "served" if not bad else str(bad[0].word() or bad[0].reason or "no-cell"),
                cells,
            )
        except Exception as e:
            _DECISIONS[key] = (False, "preflight:%s" % type(e).__name__, cells)
    return _DECISIONS[key]


def triatt_gate(lever: str, module, x) -> Optional[str]:
    """Return None if a template triangle attention call can use the fused block.

    Otherwise return the reason string for running upstream.
    """
    c = int(x.shape[-1])
    if not CFG["tmpl_triatt"]:
        return "stock:c=%d" % c
    mha = getattr(module, "mha", None)
    heads, dim = getattr(mha, "no_heads", None), getattr(mha, "c_hidden", None)
    if heads is None or dim is None:
        _c("triatt", "stock:tmpl_triatt:shape")
        return "stock:tmpl_triatt:shape"
    served, word, _cells = triatt_decision(lever, c, int(heads), int(dim), x.device)
    if served:
        _c("triatt", "routed:%s:c=%d" % (lever, c))
        return None
    w = "stock:tmpl_triatt:%s" % word
    _c("triatt", w)
    return w


def set_triatt(on: bool) -> None:
    CFG["tmpl_triatt"] = bool(on)


def describe_triatt() -> dict:
    c = COUNTS.get("triatt") or {}
    return {
        "on": bool(CFG["tmpl_triatt"]),
        "class": CLASS["tmpl_triatt"],
        "routed": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("routed:")},
        "routed_total": sum(v for k, v in c.items() if k.startswith("routed:")),
        "stock": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("stock:")},
        "decisions": {
            "%s:c%dh%dd%d" % k[:4]: {"served": v[0], "word": v[1], "cells": v[2]} for k, v in _DECISIONS.items()
        },
    }


def stock_forward(orig, module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    return orig(module, x, mask, chunk_size, triangle_attention, inplace_safe)


def triatt_impl(lever: str, impl: str, ln: str, x_ln, c: int):
    """Select the kernels for a template triangle attention call.

    Call only after triatt_gate has checked that they are supported.
    """
    if int(c) == 128 or not CFG.get("tmpl_pairfused") or lever != "gflash":
        return impl, ln, x_ln
    _c("pairfused", "fpf")
    return "fpf", "fused", None


def set_pairfused(on: bool) -> bool:
    CFG["tmpl_pairfused"] = bool(on)
    return CFG["tmpl_pairfused"]


def describe_pairfused() -> dict:
    c = COUNTS.get("pairfused") or {}
    return {
        "on": bool(CFG["tmpl_pairfused"]),
        "class": CLASS["tmpl_pairfused"],
        "calls": int(c.get("fpf", 0)),
        "counts": dict(c),
    }


XTR_CELL = ("fpf", "transition", (64, 128))
_XTR: Dict[str, object] = {"decision": None}


XTR_WORDS = {"exact": "exact", "fast": "fast", "big": "big"}
XTR_WORD = None
XTR_PROVIDER_TIERS = ("fast", "big")  # Modes that try opt_core.kernels.transition before pair_fused.


def xtr_word() -> Optional[str]:
    if XTR_WORD:
        return str(XTR_WORD)
    mode = _kit_mode() or "fast"
    return XTR_WORDS.get(mode) if mode in XTR_PROVIDER_TIERS else None


def _transition_provider():
    from opt_core.kernels import transition as T

    return T


def _xtr_provider_weights(m, T):
    c = m.__dict__.setdefault("_ptx1_templ", {})
    if "xtr_provider_w" not in c:
        ln = m.layernorm1
        c["xtr_provider_w"] = T.pack(
            w_o=m.linear_no_bias.weight,
            w_a=m.linear_no_bias_a.weight,
            w_b=m.linear_no_bias_b.weight,
            ln_w=ln.weight,
            ln_b=getattr(ln, "bias", None),
            eps=float(getattr(ln, "eps", 1e-5)),
            device=m.linear_no_bias.weight.device,
        )
    return c["xtr_provider_w"]


def _xtr_provider_route(module, x):
    """Run the template pair transition with opt_core.kernels.transition, or return None."""
    word = xtr_word()
    if word is None:
        _c("xtr", "provider:not_in_mode")
        return None
    try:
        T = _transition_provider()
    except Exception as e:
        _c("xtr", "provider:none:%s" % type(e).__name__)
        return None
    xs = x if x.stride(-1) == 1 else x.contiguous()
    n_eq = (
        int(xs.shape[-2])
        if (xs.dim() >= 3 and xs.shape[-2] == xs.shape[-3])
        else int(round(math.sqrt(max(1, xs.numel() // int(xs.shape[-1])))))
    )
    try:
        y, sel = unless_failed("tmpl_xtr", T.transition, xs, _xtr_provider_weights(module, T), word=word, residual=False, n_tokens=n_eq, family="rows", timing="eager")
    except Exception as e:
        R = getattr(T, "Refusal", None)
        if R is not None and isinstance(e, R):
            _c("xtr", "provider:refused:%s" % str(getattr(e, "kind", None) or "refusal").replace(" ", "_")[:64])
            return None
        if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
            raise
        raise_if_from_a_signal(e)
        w = "provider:error:%s" % type(e).__name__
        _c("xtr", w)
        if COUNTS["xtr"].get(w, 0) <= 2:
            print(
                "[ptx1_templ] tmpl_xtr: transition kernel failed (%r), falling back to the pair_fused "
                "implementation for this call" % (e,),
                flush=True,
            )
        return None
    row = str(getattr(sel, "row", "") or word) + ((":" + str(sel.variant)) if getattr(sel, "variant", None) else "")
    if _XTR.get("provider_first") is None:
        _XTR["provider_first"] = {"word": word, "row": row, "cell": str(getattr(sel, "cell_key", "") or ""), "N": n_eq}
    _c("xtr", "routed:provider:%s" % row)
    return y


def _xtr_weights(m, PF):
    c = m.__dict__.setdefault("_ptx1_templ", {})
    if "xtr_w" not in c:
        ln = m.layernorm1
        c["xtr_w"] = PF.pack_transition_weights(
            ln_w=ln.weight,
            ln_b=ln.bias,
            w_a=m.linear_no_bias_a.weight,
            w_b=m.linear_no_bias_b.weight,
            w_out=m.linear_no_bias.weight,
            eps=float(getattr(ln, "eps", 1e-5)),
        )
    return c["xtr_w"]


def xtr_decision(device=None) -> Tuple[bool, str]:
    """Check kernel support for the template transition and return (supported, status)."""
    if _XTR["decision"] is None:
        try:
            ds = _preflight([XTR_CELL], device)
            bad = [d for d in ds if not d.served]
            _XTR["decision"] = (not bad, "served" if not bad else str(bad[0].word() or bad[0].reason or "no-cell"))
        except Exception as e:
            _XTR["decision"] = (False, "preflight:%s" % type(e).__name__)
    return _XTR["decision"]


def _device_cc(dev) -> str:
    try:
        import levers_ptx1 as L  # Lazy import: levers_ptx1 imports this module.

        return str(L.device_cc(dev))
    except Exception:
        return (
            ("%d.%d" % torch.cuda.get_device_capability(dev))
            if getattr(dev, "type", "") == "cuda"
            else str(getattr(dev, "type", dev))
        )


def xtr_card_word(rows: int, cc: str) -> Optional[str]:
    """Return a fallback counter key if the exact transition doesn't support this row count.

    The limits come from "exact_rows" in opt_core.attn.pair_fused, the cuBLAS minimum-row and
    piece-remainder rule per compute capability. PF.transition would reject the same calls. The key
    is `stock:above_max_rows` or `stock:below_min_rows`. Return None if the row count is supported
    or compute capability `cc` has no entry.
    """
    try:
        from opt_core.attn import pair_fused as PF

        w = PF.exact_rows_word("transition", cc, int(rows))
    except Exception:
        return None
    return None if w is None else ("stock:below_min_rows" if "below" in str(w) else "stock:above_max_rows")


def transition_route(module, x):
    """Run the template pair transition with opt_core, or return None to run upstream.

    The caller checks for CUDA, bf16 autocast and a minimum row count.
    """
    if not CFG["tmpl_xtr"]:
        return None
    served, word = xtr_decision(x.device)
    if not served:
        _c("xtr", "stock:tmpl_xtr:%s" % word)
        return None
    y = _xtr_provider_route(module, x)
    if y is not None:
        return y
    # Look up the GPU's row limits for the exact transition (compute capability 8.0). Outside them,
    # fall back to upstream.
    card = xtr_card_word(x.numel() // int(x.shape[-1]), _device_cc(x.device))
    if card is not None:  # Fall back to upstream, as `xtr` does at these row counts, so results stay bit-identical.
        _c("xtr", "stock:tmpl_xtr:%s" % card.split(":", 1)[-1])
        return None
    from opt_core.attn import pair_fused as PF

    T = _xtr_weights(module, PF)
    xs = x if x.stride(-1) == 1 else x.contiguous()
    try:
        y = PF.transition(xs, T, residual=False, ln="stock", x_ln=module.layernorm1(xs), impl="fpf")
    except PF.Unsupported as e:
        w = "fallback:tmpl_xtr:%s" % str(getattr(e, "reason", e))[:80]
        _c("xtr", w)
        if COUNTS["xtr"].get(w, 0) <= 2:
            print(
                "[ptx1_templ] tmpl_xtr is not supported for this call (%s), falling back to the original Protenix code"
                % (getattr(e, "reason", e),),
                flush=True,
            )
        return None
    _c("xtr", "routed:fpf")
    return y


def set_xtr(on: bool) -> bool:
    CFG["tmpl_xtr"] = bool(on)
    _XTR["decision"] = None
    return CFG["tmpl_xtr"]


def describe_xtr() -> dict:
    c = COUNTS.get("xtr") or {}
    d = _XTR["decision"]
    return {
        "on": bool(CFG["tmpl_xtr"]),
        "class": CLASS["tmpl_xtr"],
        "cell": "%s:%s(%s)" % (XTR_CELL[0], XTR_CELL[1], "x".join(str(v) for v in XTR_CELL[2])),
        "decision": None if d is None else {"served": d[0], "word": d[1]},
        "routed_total": sum(v for k, v in c.items() if k.startswith("routed:")),
        "word": xtr_word() if True else None,
        "provider_first": _XTR.get("provider_first"),
        "provider": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("provider:")},
        "stock": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("stock:")},
        "fallback": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("fallback:")},
    }


def trimul_weights(m) -> dict:
    c = m.__dict__.setdefault("_ptx1_templ", {})
    if "trimul_w" not in c:
        d = lambda t: t.detach()
        weights = {
            "ln_in_w": d(m.layer_norm_in.weight),
            "ln_in_b": d(m.layer_norm_in.bias),
            "w_ag": d(m.linear_a_g.weight),
            "w_ap": d(m.linear_a_p.weight),
            "w_bg": d(m.linear_b_g.weight),
            "w_bp": d(m.linear_b_p.weight),
            "ln_out_w": d(m.layer_norm_out.weight),
            "ln_out_b": d(m.layer_norm_out.bias),
            "w_o": d(m.linear_z.weight),
            "w_og": d(m.linear_g.weight),
        }
        # Round LayerNorm weights to the autocast dtype to match upstream's LayerNorm.
        if torch.is_autocast_enabled():
            weights.update(
                {k: w.to(torch.get_autocast_dtype("cuda")).float() for k, w in weights.items() if k.startswith("ln_")}
            )
        c["trimul_w"] = weights
    return c["trimul_w"]


def _kit_mode() -> Optional[str]:
    """Return the active mode (exact, fast or big), or None."""
    try:
        import levers_ptx1 as L  # Lazy import: levers_ptx1 imports this module.

        return L.kit_mode()
    except Exception:
        return None


def trimul_word() -> str:
    if TRIMUL_WORD:
        return str(TRIMUL_WORD)
    mode = _kit_mode()
    if mode == "exact" or (CFG.get("tmpl_trimul_exact") and not CFG.get("tmpl_trimul")):
        return TRIMUL_WORDS["exact"]
    return TRIMUL_WORDS.get(mode or "fast", "fast")


def _trimul_provider(word=None):
    word = word or trimul_word()
    prov = _TM.setdefault("providers", {})
    if prov.get(word) is None:
        from opt_core import trimul as OT

        prov[word] = OT.by_word(trimul_weights, word, name="tmpl_trimul")
    _TM["provider"] = prov[word]
    return prov[word]


def _run_trimul(z, prov, call):
    return prov.fn(call)


def trimul_route(module, z, mask=None, inplace_safe=False, add_with_inplace=False):
    """Run template triangle multiplication with opt_core.trimul, or return None to run upstream."""
    if not (CFG["tmpl_trimul"] or CFG.get("tmpl_trimul_exact")):
        return None
    N = int(z.shape[-2])
    word = trimul_word()
    try:
        prov = _trimul_provider(word)
        from opt_core.trimul import Call, Refused
    except Exception as e:
        _TM["error"] = "import:%s" % type(e).__name__
        _c("trimul", "stock:tmpl_trimul:import")
        return None
    direction = "outgoing" if getattr(module, "_outgoing", True) else "incoming"
    residual = bool(inplace_safe is True and add_with_inplace)
    m2 = mask
    call = Call(module, z, m2, direction, residual, orig=lambda: None)
    try:
        prov.eligible(call)
        sel = call.extra.get("trimul_selection")
        row = str(getattr(sel, "row", "") or "")
        # No custom kernel was selected, so fall back to upstream.
        if sel is not None and (
            row in STOCK_ROWS or str(getattr(sel, "cls", "") or "").split("(")[0].strip() == "stock"
        ):
            why = "no_cell" if "no_cell" in str(getattr(sel, "reason", "") or "") else "stock_row"
            _c("trimul", "stock:tmpl_trimul:%s:%s" % (row or "stock", why))
            return None
        out = unless_failed("tmpl_trimul", _run_trimul, z, prov, call)
    except Refused as e:
        _c("trimul", "stock:tmpl_trimul:%s" % str(e).replace(" ", "_")[:96])
        return None
    except Exception as e:
        if type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower():
            raise
        raise_if_from_a_signal(e)
        w = "error:%s" % type(e).__name__
        _c("trimul", "stock:tmpl_trimul:%s" % w)
        if COUNTS["trimul"].get("stock:tmpl_trimul:%s" % w, 0) <= 2:
            print(
                "[ptx1_templ] tmpl_trimul kernel failed (%r), falling back to the original Protenix code for this call"
                % (e,),
                flush=True,
            )
        return None
    row = str(getattr(prov, "kernel", "") or word).split(":")[-1]
    if _TM["first"] is None:
        _TM["first"] = {
            "row": row,
            "word": word,
            "version": getattr(prov, "version", None),
            "N": N,
            "C": int(z.shape[-1]),
            "dtype": str(z.dtype).replace("torch.", ""),
            "direction": direction,
            "residual": residual,
        }
    _c("trimul", "routed:%s" % row)
    return out


def set_trimul(on: bool) -> bool:
    CFG["tmpl_trimul"] = bool(on)
    return CFG["tmpl_trimul"]


def set_trimul_exact(on: bool) -> bool:
    CFG["tmpl_trimul_exact"] = bool(on)
    return CFG["tmpl_trimul_exact"]


def describe_trimul(name: str = "tmpl_trimul") -> dict:
    """Describe `tmpl_trimul` or `tmpl_trimul_exact`, which share a code path and counters."""
    c = COUNTS.get("trimul") or {}
    w = None
    try:
        w = trimul_word()
    except Exception:
        pass
    return {
        "on": bool(CFG.get(name)),
        "class": CLASS[name],
        "word": w,
        "error": _TM["error"],
        "first": _TM["first"],
        "routed": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("routed:")},
        "routed_total": sum(v for k, v in c.items() if k.startswith("routed:")),
        "stock": {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("stock:")},
    }


def apply(cfg: dict) -> dict:
    """Apply the template optimizations in `cfg`, treating missing keys as off."""
    out = {
        "template_dedupe": set_dedupe(bool(cfg.get("template_dedupe"))),
        "tmpl_triatt": bool(cfg.get("tmpl_triatt")),
        "tmpl_trimul": set_trimul(bool(cfg.get("tmpl_trimul"))),
        "tmpl_trimul_exact": set_trimul_exact(bool(cfg.get("tmpl_trimul_exact"))),
        "tmpl_xtr": set_xtr(bool(cfg.get("tmpl_xtr"))),
        "tmpl_pairfused": set_pairfused(bool(cfg.get("tmpl_pairfused"))),
    }
    set_triatt(out["tmpl_triatt"])
    return out


def describe() -> dict:
    return {
        "cfg": dict(CFG),
        "template_dedupe": describe_dedupe(),
        "tmpl_triatt": describe_triatt(),
        "tmpl_trimul": describe_trimul(),
        "tmpl_trimul_exact": describe_trimul("tmpl_trimul_exact"),
        "tmpl_xtr": describe_xtr(),
        "tmpl_pairfused": describe_pairfused(),
    }


def lever_facts(name: str) -> dict:
    if name == "template_dedupe":
        d = describe_dedupe()
        return {
            "served": d["evaluated"],
            "reused": d["reused"],
            "slots": d["slots"],
            "groups": d["groups"],
            "cls": d["class"],
            **({"stock_" + k: v for k, v in d["stock"].items()}),
        }
    if name == "tmpl_xtr":
        d = describe_xtr()
        return {
            "served": d["routed_total"],
            "cls": d["class"],
            "cell": d["cell"],
            **{"stock_" + k.replace(":", "_"): v for k, v in d["stock"].items()},
        }
    if name == "tmpl_pairfused":
        d = describe_pairfused()
        return {"served": d["calls"], "cls": d["class"]}
    if name in ("tmpl_trimul", "tmpl_trimul_exact"):
        d = describe_trimul(name)
        return {
            "served": d["routed_total"],
            "cls": d["class"],
            "word": d["word"],
            **{"stock_" + k.replace(":", "_"): v for k, v in d["stock"].items()},
        }
    d = describe_triatt()
    facts = {"served": d["routed_total"], "cls": d["class"]}
    for k, v in d["decisions"].items():
        facts["cells"] = v["cells"] + ("" if v["served"] else "!" + v["word"])
    facts.update({"stock_" + k.replace(":", "_"): v for k, v in d["stock"].items()})
    return facts
