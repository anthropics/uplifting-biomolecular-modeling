"""Run OpenDDE's sampler attention through the kernels of opt_core.kernels.apb.

In mode `exact`, a kernel replaces the module-global `primitives._attention` function (upstream's
own decomposition kept: q pre-scaled by upstream, fp32 upcast, SDPA scale 1), if it is checked at
load to match torch SDPA bit for bit. For the sampler's DiffusionTransformer token attention, modes
`fast` and `big` replace the 24 modules' `Attention.forward` per instance. `ODDE_ATOM_ATTN`
similarly replaces the forwards of the 6 atom-transformer attention modules. These forwards repeat
the projections of OpenDDE's primitives.Attention. Unsupported calls run upstream's forward.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, Optional

import torch

from opt_core.kernels import apb as KA

NAME = "odde_apb_bind"
__version__ = "1"
SWITCH = {"dit": "ODDE_DIT_ATTN", "atom": "ODDE_ATOM_ATTN"}
LEGACY_EXACT_FLAG = "ODDE_DIT_ATTN_EXACT"  # Legacy alias for ODDE_DIT_ATTN=exact.
LEGACY_WORDS = {"apb": "fast"}
FOREIGN_WORDS = {"dit": ("bf16",), "atom": ()}
CELL = {"dit": "dit_h16d48", "atom": "atom_h4d32w32x128", "exact": "dit_h16d48"}
GEOM = {"dit": (16, 48), "atom": (4, 32), "exact": (16, 48)}  # (heads, head_dim) the kernels were tuned for.
REP_SHAPE = (5, 800)
ASIDE_WORDS = {
    "dit": ("local_attention", "qkv_sample_dims", "no_bias", "per_sample_bias", "bias_shape", "grad"),
    "atom": ("call_form", "qkv_sample_dims", "per_sample_bias", "grad"),
}


def _fresh(site):
    return {
        "site": site, "word": None, "raw_word": None, "calls": 0, "kernel_calls": 0, "stock_calls": 0,
        "table_named_stock": 0, "plan_calls": 0, "rows": {}, "cells": {}, "asides": 0, "refusals": {},
        "installed_on": 0, "installed": False, "selection": None, "row": None, "notes": [],
        "error": None, "aside": None,
    }


COUNTS: Dict[str, Dict[str, Any]] = {s: _fresh(s) for s in ("dit", "atom", "exact")}
LAUNCHES = {"n_apb": 0, "n_atom": 0}
_SEL: Dict[tuple, Any] = {}
_REJECTED: Dict[tuple, str] = {}  # Kinds of call that their kernel rejected -> the fallback to use instead.
_ABI = [None, False]
_ORIG_ATTENTION = None


class Aside(Exception):
    def __init__(self, word):
        Exception.__init__(self, word)
        self.word = word


def _env(k, default=""):
    return os.environ.get(k, default).strip()


def word(site: str) -> Optional[str]:
    """Return the mode or kernel name set for `site`, or None."""
    raw = _env(SWITCH[site])
    lw = raw.lower()
    if site == "dit" and lw in ("", "0", "off") and _env(LEGACY_EXACT_FLAG, "0") not in ("", "0", "off"):
        COUNTS["exact"]["raw_word"] = f"{LEGACY_EXACT_FLAG}={_env(LEGACY_EXACT_FLAG)}"
        return "exact"
    if lw in ("", "0", "off") or lw in FOREIGN_WORDS.get(site, ()):
        return None
    if lw in LEGACY_WORDS:
        COUNTS[site]["raw_word"] = raw
        return LEGACY_WORDS[lw]
    return raw


def check_word(site: str, w: str) -> str:
    r, _v = KA.split_word(w)
    if r in KA.TIER_WORDS or r in KA.ROW_NAMES or r in KA.STOCK_ROWS:
        return w
    raise RuntimeError(
        f"invalid {SWITCH.get(site, SWITCH['dit'])} value {w}, expected a mode ({', '.join(KA.TIER_WORDS)}) or a "
        f"kernel name ({', '.join(KA.ROW_NAMES)})"
    )


def _is_exactish(w: str) -> bool:
    return KA.split_word(w)[0] in ("exact", "faithful", "dit_exact")


def _abi():
    if not _ABI[1]:
        _ABI[0], _ABI[1] = KA.dit_exact_abi(), True
    return _ABI[0]


def _cc():
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)


def selection(site: str, S: int, N: int, dtype, capture: bool, w: Optional[str] = None):
    """Return the cached kernel selection for `site` at this shape and dtype."""
    w = w or COUNTS[site]["word"]
    dtw = KA.dtype_word(dtype)
    timing = column(w, capture)
    key = (site, w, int(S), int(N), dtw, bool(capture), timing)
    hit = _SEL.get(key)
    if hit is not None:
        return hit
    cc = _cc()
    cell = CELL[site]
    H, D = GEOM[site]
    cdt = dtw
    if dtw != "fp32" and not KA.cell_family(cc, dtw, cell, timing) and not KA.cell_family(cc, dtw, cell, "eager"):
        cdt = "fp32"
        note = f"cell_dtype=fp32(for {dtw} operands: no tuned configurations for {KA.cc_word(cc)}|{dtw}|{cell})"
        if note not in COUNTS[site]["notes"]:
            COUNTS[site]["notes"].append(note)
    n = int(N) if site != "atom" else max(1, int(N) // 8)
    ex = _is_exactish(w)
    # The selection table covers only 1 and 5 samples. Other counts could select a fallback that
    # can't be graph-captured.
    sel = KA.select(
        cc,
        cdt,
        cell,
        n,
        word=w,
        samples=int(S) if ex or S == 1 else 5,
        timing=timing,
        capture=bool(capture),
        head_dim=D,
        heads=H,
        stack=KA.stack_word() if ex else None,
        abi=_abi() if ex else None,
    )
    _SEL[key] = sel
    st = COUNTS[site]
    st["cells"][str(sel.cell)] = st["cells"].get(str(sel.cell), 0)
    return sel


def table_named(sel) -> bool:
    """Return True if this kernel was chosen as fastest for this size, not as a fallback."""
    return bool(sel.cell is not None and sel.size_measured and sel.reason == f"{sel.word} winner on {sel.stack}")


def _count_served(site: str, sel):
    st = COUNTS[site]
    arm = KA.arm_word(sel.row, sel.variant)
    st["calls"] += 1
    st["rows"][arm] = st["rows"].get(arm, 0) + 1
    st["cells"][str(sel.cell)] = st["cells"].get(str(sel.cell), 0) + 1
    if sel.row in KA.STOCK_ROWS:
        st["stock_calls"] += 1
        st["table_named_stock"] += table_named(sel)
    else:
        st["kernel_calls"] += 1
        if site in ("dit", "atom"):
            LAUNCHES["n_apb" if site == "dit" else "n_atom"] += 1


def _attend(site: str, attention, sel, q, cap: bool, fallback: str):
    """Return the output and the selection used, which is a fallback once the kernel has rejected such a call."""
    key = lambda: (site, sel.row, cap, q.shape, q.stride(), q.dtype)
    if not (_REJECTED and key() in _REJECTED):
        try:
            return attention(selection=sel)[0], sel
        except KA.Refusal as e:
            _count_refusal(site, e)
            _REJECTED[key()] = e.fallback or fallback
    return attention(word=_REJECTED[key()])


def _count_refusal(site: str, e):
    st = COUNTS[site]
    k = f"{getattr(e, 'row', None)}:{getattr(e, 'kind', e)}"[:96]
    st["refusals"][k] = st["refusals"].get(k, 0) + 1


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # pragma: no cover
        return False


# In these modes, the eager steps of a CUDA-graphed sampler call use the same kernels as the captured step.
PLAN_WORDS = ("big",)
STEPGRAPH_MODULE = "opendde_opt.stepgraph"


def planned() -> bool:
    """Return True while a CUDA-graphed sampler call is running its denoiser steps."""
    sg = sys.modules.get(STEPGRAPH_MODULE)
    try:
        return bool(sg is not None and sg.planning())
    except Exception:  # pragma: no cover
        return False


def column(w: Optional[str], capture: bool) -> str:
    """Return which timings, "eager" or "graph", to use for kernel selection."""
    if capture:
        return "graph"
    floor = sys.modules.get("opendde_opt.smalln")
    # In `big` mode without offload, small inputs use the same kernels whether CUDA graphs are on or off.
    if w in PLAN_WORDS and (planned() or floor and floor.below_now()):
        return "graph"
    return "eager"


def dit_views(q, k, v, bias3, g=None, *, out_dtype=None, scale=None):
    """Run pair-bias attention on q, k, v, g of shape [S, N, 16, 48].

    bias3 is [16, >=N, >=N] and shared by all S samples.
    """
    S, N, H, D = q.shape
    b4 = bias3[:, :N, :N][None]
    cap = _capturing()
    # In `fast` mode, capture the kernel that the eager steps use. A different kernel would make the
    # replay differ from them, and the graph would be dropped.
    sel = selection("dit", S, N, q.dtype, cap and COUNTS["dit"]["word"] != "fast")
    if cap and COUNTS["dit"]["refusals"]:  # After a kernel has rejected a call, reselect for graph capture.
        sel = selection("dit", S, N, q.dtype, True)
    if not cap and column(COUNTS["dit"]["word"], False) == "graph":
        COUNTS["dit"]["plan_calls"] += 1
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    attention = lambda **kernel: KA.pair_bias_attention(
        q, k, v, b4, gate=g, layout="snhd", scale=sc, out_dtype=out_dtype or q.dtype, **kernel
    )
    o, sel = _attend("dit", attention, sel, q, cap, "sdpa")
    _count_served("dit", sel)
    return o


def dit_packed(qkvg, bias3, S: int, N: int, *, out_dtype=None):
    """Run gated attention on fused q|k|v|g rows [S*N, 4*768], returning [S*N, 768]."""
    H, D = GEOM["dit"]
    x = qkvg.view(S, N, 4, H, D)
    o = dit_views(x[:, :, 0], x[:, :, 1], x[:, :, 2], bias3, x[:, :, 3], out_dtype=out_dtype or qkvg.dtype)
    return o.reshape(S * N, H * D)


def _aside(site, aword, stock, att, q_x, kv_x, kw):
    st = COUNTS[site]
    st["asides"] += 1
    st["aside_" + aword] = st.get("aside_" + aword, 0) + 1
    return stock(att, q_x, kv_x, **kw)


def asides(site: str) -> dict:
    st = COUNTS[site]
    return {w: int(st.get("aside_" + w) or 0) for w in ASIDE_WORDS.get(site, ()) if st.get("aside_" + w)}


def _make_dit_forward(att):
    H = att.num_heads
    st = COUNTS["dit"]
    stock = type(att).forward

    def forward(
        q_x,
        kv_x,
        attn_bias=None,
        trunked_attn_bias=None,
        n_queries=None,
        n_keys=None,
        inf=1e10,
        inplace_safe=False,
        chunk_size=None,
    ):
        kw = dict(
            attn_bias=attn_bias,
            trunked_attn_bias=trunked_attn_bias,
            n_queries=n_queries,
            n_keys=n_keys,
            inf=inf,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        if n_queries or trunked_attn_bias is not None:
            return _aside("dit", "local_attention", stock, att, q_x, kv_x, kw)
        if attn_bias is None:
            return _aside("dit", "no_bias", stock, att, q_x, kv_x, kw)
        C = att.linear_q.weight.shape[0]
        D = C // H
        lead = q_x.shape[:-2]
        N = q_x.shape[-2]
        S = 1
        for d_ in q_x.shape[:-2]:
            S *= int(d_)
        Skv = 1
        for d_ in kv_x.shape[:-2]:
            Skv *= int(d_)
        if Skv != S or kv_x.shape[-2] != N:
            return _aside("dit", "qkv_sample_dims", stock, att, q_x, kv_x, kw)
        b = attn_bias
        while b.dim() > 3 and b.shape[0] == 1:
            b = b[0]
        if b.dim() == 4 and b.shape[0] == S and b.shape[1] == 1 and S != H:
            return _aside("dit", "per_sample_bias", stock, att, q_x, kv_x, kw)
        if b.dim() != 3 or b.shape[0] != H or b.shape[-1] < N or b.shape[-2] < N:
            return _aside("dit", "bias_shape", stock, att, q_x, kv_x, kw)
        if torch.is_grad_enabled():  # The kernels have no backward pass.
            return _aside("dit", "grad", stock, att, q_x, kv_x, kw)
        q = att.linear_q(q_x)
        k = att.linear_k(kv_x)
        v = att.linear_v(kv_x)
        g = att.linear_g(q_x) if att.gating else None
        q4, k4, v4 = (t.reshape(-1, N, H, D) for t in (q, k, v))
        g4 = g.reshape(-1, N, H, D) if g is not None else None
        if b.stride(-1) != 1:
            b = b.contiguous()
        o = dit_views(q4, k4, v4, b, g4, out_dtype=q.dtype, scale=1.0 / math.sqrt(D))
        return att.linear_o(o.reshape(*lead, N, C))

    forward.__wrapped__ = type(att).forward
    forward._odde_apb_site = "dit"
    st["installed"] = True
    return forward


def _diffusion_module(model):
    from opendde.model.modules import diffusion as Dm

    dms = [m for m in model.modules() if isinstance(m, Dm.DiffusionModule)]
    if len(dms) != 1:
        raise RuntimeError(f"expected one DiffusionModule in the model, found {len(dms)}")
    return dms[0]


def _install_selection(site: str, w: str):
    """Select a kernel for a representative shape, raising if the selection is rejected."""
    st = COUNTS[site]
    st["word"] = check_word(site, w)
    try:
        sel = selection(
            site, REP_SHAPE[0], REP_SHAPE[1] if site != "atom" else REP_SHAPE[1] * 8, torch.float32, False, w
        )
    except KA.Refusal as e:
        raise RuntimeError(
            f"{SWITCH['dit' if site == 'exact' else site]}={w}: this kernel is not supported in "
            f"this configuration ({e})"
        ) from e
    st["selection"] = KA.describe(sel)
    st["row"] = KA.arm_word(sel.row, sel.variant)
    return sel


def install_dit(model) -> dict:
    """Replace the forward of the 24 token-attention modules."""
    st = COUNTS["dit"]
    try:
        w = word("dit")
        if w is None or (_is_exactish(w) and KA.split_word(w)[0] != "dit_exact"):
            raise RuntimeError(
                f"install_dit called with {SWITCH['dit']}={_env(SWITCH['dit'])!r}, expected fast, big or a kernel name"
            )
        _install_selection("dit", w)
        from opendde.model.modules import primitives as P

        dm = _diffusion_module(model)
        mods = [blk.attention_pair_bias.attention for blk in dm.diffusion_transformer.blocks]
        if len(mods) != 24 or any(not isinstance(m, P.Attention) for m in mods):
            raise RuntimeError(
                f"expected 24 primitives.Attention token modules under diffusion_transformer.blocks, found {len(mods)}"
            )
        H, D = GEOM["dit"]
        for att in mods:
            if att.num_heads != H or att.c_hidden != D:  # c_hidden is the per-head width.
                raise RuntimeError(
                    f"unsupported token attention geometry heads={att.num_heads} "
                    f"c_hidden={att.c_hidden}, expected {H} x {D}"
                )
            att.forward = _make_dit_forward(att)
        st["installed_on"] = len(mods)
        return dict(st)
    except Exception as e:
        st["error"] = repr(e)
        raise RuntimeError(f"dit_attn_apb: {e}") from e


def atom_views(q, k, v, bias, g=None, *, n_queries=32, n_keys=128, out_dtype=None, scale=None):
    """Run windowed atom attention on q, k, v, g of shape [S, NA, 4, 32]."""
    S, NA, H, D = q.shape
    b = bias
    while b.dim() > 4 and b.shape[0] == 1:
        b = b[0]
    cap = _capturing()
    sel = selection("atom", S, NA, q.dtype, cap)
    if not cap and column(COUNTS["atom"]["word"], False) == "graph":
        COUNTS["atom"]["plan_calls"] += 1
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    attention = lambda **kernel: KA.atom_attention(
        q, k, v, b, g, n_queries=n_queries, n_keys=n_keys, scale=sc, out_dtype=out_dtype or q.dtype, **kernel
    )
    o, sel = _attend("atom", attention, sel, q, cap, "sdpa_gather")
    _count_served("atom", sel)
    return o


def _local_only(P) -> bool:
    """Return True if OpenDDE's primitives.Attention.forward sends every windowed call to `_local_attention`."""
    import inspect

    try:
        src = inspect.getsource(P.Attention.forward)
    except Exception:  # pragma: no cover
        return False
    return "_local_attention(" in src and "local_attention_method" not in src and hasattr(P, "_local_attention")


def _make_atom_forward(att):
    H = att.num_heads
    stock = type(att).forward

    def forward(
        q_x,
        kv_x,
        attn_bias=None,
        trunked_attn_bias=None,
        n_queries=None,
        n_keys=None,
        inf=1e10,
        inplace_safe=False,
        chunk_size=None,
    ):
        kw = dict(
            attn_bias=attn_bias,
            trunked_attn_bias=trunked_attn_bias,
            n_queries=n_queries,
            n_keys=n_keys,
            inf=inf,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        if not (n_queries and n_keys) or trunked_attn_bias is None or attn_bias is not None:
            return _aside("atom", "call_form", stock, att, q_x, kv_x, kw)
        C = att.linear_q.weight.shape[0]
        D = C // H
        lead = q_x.shape[:-2]
        N = q_x.shape[-2]
        S = 1
        for d_ in q_x.shape[:-2]:
            S *= int(d_)
        Skv = 1
        for d_ in kv_x.shape[:-2]:
            Skv *= int(d_)
        if Skv != S or kv_x.shape[-2] != N:
            return _aside("atom", "qkv_sample_dims", stock, att, q_x, kv_x, kw)
        b = trunked_attn_bias
        while b.dim() > 4:
            if b.shape[0] != 1:
                return _aside("atom", "per_sample_bias", stock, att, q_x, kv_x, kw)
            b = b[0]
        if torch.is_grad_enabled():  # The kernels have no backward pass.
            return _aside("atom", "grad", stock, att, q_x, kv_x, kw)
        q = att.linear_q(q_x)
        k = att.linear_k(kv_x)
        v = att.linear_v(kv_x)
        g = att.linear_g(q_x) if att.gating else None
        q4, k4, v4 = (t.reshape(-1, N, H, D) for t in (q, k, v))
        g4 = g.reshape(-1, N, H, D) if g is not None else None
        if b.stride(-1) != 1:
            b = b.contiguous()
        o = atom_views(
            q4, k4, v4, b, g4, n_queries=n_queries, n_keys=n_keys, out_dtype=q.dtype, scale=1.0 / math.sqrt(D)
        )
        return att.linear_o(o.reshape(*lead, N, C))

    forward.__wrapped__ = type(att).forward
    forward._odde_apb_site = "atom"
    COUNTS["atom"]["installed"] = True
    return forward


def install_atom(model) -> dict:
    """Replace the forward of the 6 atom-transformer attention modules."""
    st = COUNTS["atom"]
    try:
        w = word("atom")
        if w is None:
            raise RuntimeError(f"install_atom called with {SWITCH['atom']} unset")
        _install_selection("atom", w)
        from opendde.model.modules import primitives as P, transformer as T

        dm = _diffusion_module(model)
        mods = []
        for part in (dm.atom_attention_encoder, dm.atom_attention_decoder):
            for m in part.modules():
                if isinstance(m, T.AtomTransformer):
                    mods += [blk.attention_pair_bias.attention for blk in m.diffusion_transformer.blocks]
        if len(mods) != 6 or any(not isinstance(m, P.Attention) for m in mods):
            raise RuntimeError(
                "expected 6 primitives.Attention modules under the diffusion module's atom encoder/decoder "
                f"AtomTransformers, found {len(mods)}"
            )
        H, D = GEOM["atom"]
        for att in mods:
            meth = getattr(att, "local_attention_method", "local_cross_attention" if _local_only(P) else None)
            if meth != "local_cross_attention":
                raise RuntimeError(
                    f"local_attention_method={meth!r} is not supported, expected 'local_cross_attention'"
                )
            if att.num_heads != H or att.c_hidden != D:
                raise RuntimeError(
                    f"unsupported atom attention geometry heads={att.num_heads} "
                    f"c_hidden={att.c_hidden}, expected {H} x {D}"
                )
            att.forward = _make_atom_forward(att)
        st["installed_on"] = len(mods)
        return dict(st)
    except Exception as e:
        st["error"] = repr(e)
        raise RuntimeError(f"atom_attn_apb: {e}") from e


def _route_reason(q, k, v, b) -> Optional[str]:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or b.dim() != 4:
        return "rank"
    if q.shape[-1] != GEOM["exact"][1] or q.shape[1] != GEOM["exact"][0]:
        return "geometry"
    if not (
        q.is_cuda
        and q.dtype == torch.float32
        and k.dtype == torch.float32
        and v.dtype == torch.float32
        and b.dtype == torch.float32
    ):
        return "dtype"
    B, H, N, D = q.shape
    if tuple(k.shape) != (B, H, N, D) or tuple(v.shape) != (B, H, N, D):
        return "kv_shape"
    if b.shape[0] not in (1, B) or tuple(b.shape[1:]) != (H, N, N):
        return "bias_shape"
    return None


def _lead_view(q, k, v, b):
    if q.dim() <= 4:
        return q, k, v, b, ()
    extra = q.dim() - 4
    if (
        any(int(x) != 1 for x in q.shape[:extra])
        or k.dim() != q.dim()
        or v.dim() != q.dim()
        or any(int(x) != 1 for x in k.shape[:extra])
        or any(int(x) != 1 for x in v.shape[:extra])
    ):
        return q, k, v, b, None
    lead = tuple(q.shape[:extra])
    q4, k4, v4 = q.reshape(q.shape[extra:]), k.reshape(k.shape[extra:]), v.reshape(v.shape[extra:])
    b4 = b
    while b4.dim() > 4 and int(b4.shape[0]) == 1:
        b4 = b4[0]
    if b4.dim() != 4:
        return q, k, v, b, None
    return q4, k4, v4, b4, lead


def _count_route(r: str):
    st = COUNTS["exact"]
    st["routes"] = st.get("routes") or {}
    st["routes"][r] = st["routes"].get(r, 0) + 1


def _exact_probe(sel) -> Optional[str]:
    """Return None if the kernel matches torch SDPA bitwise on two test cases, else a reason."""
    import torch.nn.functional as F

    dev = torch.device("cuda")
    for i, (B, N) in enumerate(((5, 200), (2, 100))):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(4800 + i)
        H, D = GEOM["exact"]

        def lin():
            return torch.randn(B, N, H * D, generator=gen, dtype=torch.float32).to(dev).view(B, N, H, D).transpose(1, 2)

        q = lin() / math.sqrt(D)
        k = lin()
        v = lin()
        b = torch.randn(1, H, N, N, generator=gen, dtype=torch.float32).to(dev)
        try:
            o, _ = KA.pair_bias_attention(q, k, v, b, selection=sel, layout="shnd", scale=1.0, out_dtype=torch.float32)
        except KA.Refusal as e:
            return f"provider_refusal:{e.kind}"[:120]
        ref = F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=b, scale=1.0)
        if o.shape != ref.shape or not torch.equal(o, ref):
            return "probe_not_bit_equal_vs_sdpa"
    return None


def install_exact() -> str:
    """Replace primitives._attention with a bit-exact kernel if available, and return a status."""
    global _ORIG_ATTENTION
    st = COUNTS["exact"]
    w = word("dit")
    if w is None or not _is_exactish(w):
        return f"DITATTN:inactive({SWITCH['dit']}={_env(SWITCH['dit'])!r})"
    if st["installed"] or st.get("aside"):
        return st.get("marker")
    if not torch.cuda.is_available():
        st["aside"] = "no_cuda_device"
    else:
        sel = _install_selection("exact", w)
        if sel.row in KA.STOCK_ROWS:
            st["aside"] = f"provider_exact_names_stock:{KA.arm_word(sel.row, sel.variant)}@sm{'%d%d' % _cc()}"
        else:
            why = _exact_probe(sel)
            if why is not None:
                st["aside"] = why
    if st.get("aside"):
        st["marker"] = (
            f"DITATTN:aside({st['aside']}; falling back to the original fp32 SDPA attention. "
            f"Selection: {st.get('selection')})"
        )
        return st["marker"]
    import opendde.model.modules.primitives as PR

    _ORIG_ATTENTION = PR._attention
    _orig = _ORIG_ATTENTION

    def _attention(q, k, v, attn_bias=None, use_efficient_implementation=True, inplace_safe=False):
        if (
            use_efficient_implementation
            and attn_bias is not None
            and q.device.type != "mps"
            and not torch.is_grad_enabled()
        ):
            input_dtype = q.dtype  # Follows OpenDDE's primitives.py:283-309.
            q32 = q.to(dtype=torch.float32)
            k32 = k.to(dtype=torch.float32)
            v32 = v.to(dtype=torch.float32)
            b32 = attn_bias.to(dtype=torch.float32)
            q4, k4, v4, b4, lead = _lead_view(q32, k32, v32, b32)
            why = "lead_dims" if lead is None else _route_reason(q4, k4, v4, b4)
            if why is None:
                S, N = int(q4.shape[0]), int(q4.shape[2])
                sel = selection("exact", S, N, torch.float32, _capturing())
                if sel.row in KA.STOCK_ROWS:
                    _count_route(f"cell_stock:{KA.arm_word(sel.row, sel.variant)}")
                    st["stock_calls"] += 1
                    st["calls"] += 1
                else:
                    try:
                        o, _s = KA.pair_bias_attention(
                            q4, k4, v4, b4, selection=sel, layout="shnd", scale=1.0, out_dtype=torch.float32
                        )
                        _count_served("exact", sel)
                        _count_route("kernel")
                        if lead:
                            o = o.reshape(tuple(lead) + tuple(o.shape))
                        return o.to(dtype=input_dtype)
                    except KA.Refusal as e:
                        _count_refusal("exact", e)
                        _count_route(f"refusal:{e.kind}"[:64])
                        st["calls"] += 1
                        st["stock_calls"] += 1
            else:
                _count_route(why)
                st["calls"] += 1
                st["stock_calls"] += 1
        else:
            _count_route(
                "not_sdpa" if not use_efficient_implementation else ("mps" if q.device.type == "mps" else "no_bias")
            )
            st["calls"] += 1
            st["stock_calls"] += 1
        return _orig(
            q,
            k,
            v,
            attn_bias=attn_bias,
            use_efficient_implementation=use_efficient_implementation,
            inplace_safe=inplace_safe,
        )

    _attention._dit_attn_exact = True
    PR._attention = _attention
    st["installed"] = True
    st["installed_on"] = 1
    st["marker"] = (
        f"DITATTN:on({NAME} {__version__}; kernel {st['selection']}; verified identical to torch SDPA on 2 test cases)"
    )
    return st["marker"]


def report() -> dict:
    return {k: dict(v) for k, v in COUNTS.items()}


def reset():
    global _ORIG_ATTENTION
    for s in COUNTS:
        COUNTS[s].clear()
        COUNTS[s].update(_fresh(s))
    _SEL.clear()
    LAUNCHES.update(n_apb=0, n_atom=0)
    if _ORIG_ATTENTION is not None:
        try:
            import opendde.model.modules.primitives as PR

            PR._attention = _ORIG_ATTENTION
        except Exception:  # pragma: no cover
            pass
        _ORIG_ATTENTION = None
