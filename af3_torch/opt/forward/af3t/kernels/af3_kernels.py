# Fused-kernel optimizations for xfold (github.com/Shenggan/xfold @ 22bdeed, PyTorch AlphaFold3),
# for inference only.
#
# Patches xfold classes in place. Call enable() with optimization names, and disable() to restore.
import os, sys, json
import torch
import torch.nn.functional as F
from opt_core.oom import is_oom

LEVERS = ("trimul", "triattn", "transition", "apb", "resid_fold", "attn_epi", "tmpl_trimul", "pwa_lnl", "pwa_msa", "trimul_exact", "glu_proj")   # Optimizations that this module provides.
_ON = set()
_TRIATTN_PROV = {"mod": None, "stack": None, "sel": {}, "refused": None}
_MASK5 = {"src": None, "N": 0, "val": None}  # Bool key mask [1, N, 1, 1, N], cached per pair-mask tensor.
_TRIMUL_PROV = {"mod": None, "stack": None, "sel": {}, "refused": None, "cache": {}, "has_cueq": None, "why": None}
_TIER = {"word": "fast"}  # Kernel dispatch mode: `exact`, `fast` or `big`.
_EXACT_FORM = "af3t_module"
_APB_PROV = {"mod": None, "tried": False, "sel": {}, "refused": None, "graph_cells": True}
_TRANS_PROV = {"mod": None, "cc": None, "stack": None, "refused": None, "sel": {}}
_TRIATTN_EPI = {}  # Launch configs of the fused triangle-attention epilogue, keyed by (C, H, D).
_ORIG = {}
_DEAD = {}
COUNTS = {k: {} for k in LEVERS}
_PRINTED = set()
_GLU_MIN_ROWS = 16384  # Minimum rows for the fused GLU and projection kernel.
# Maps (rows, C, HID, dtype, residual) to whether the `glu_proj` reimplementation matched upstream
# bitwise at that shape in this process. Shapes where the cuBLAS result differs fall back
# to upstream.
_GLU_CHECKED = {}
# Channel widths at which `glu_proj` falls back to upstream, per compute capability (cc).
#
# cc 8.0, c=64: the restatement's bytes differ from the cuBLAS bf16 GEMM torch selects there at rows
# >= 16384 (byte-equal at c=128, differs at c=64 on this stack); the first-call check would hand
# every such class to stock anyway.
_GLU_CARD_OFF = {"8.0": (64,)}
_GLU_CARD_OFF_C = set()


def _log(msg):
    sys.stderr.write("[af3_kernels] %s\n" % msg)
    sys.stderr.flush()


def _count(lever, key):
    d = COUNTS[lever]
    d[key] = d.get(key, 0) + 1


def _fallback(lever, reason):
    _count(lever, "fallback:" + reason)
    if (lever, reason) not in _PRINTED:
        _PRINTED.add((lever, reason))
        _log("%s: falling back to the original code (%s)" % (lever, reason))


def _capturing() -> bool:
    """Return whether the current CUDA stream is capturing a graph."""
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _kernel_error(lever, e):
    _DEAD[lever] = repr(e)[:300]
    _count(lever, "kernel_error")
    _log("%s: KERNEL ERROR: %s. Using the original code for the rest of this run." % (lever, repr(e)[:300]))


def _cache(m):
    c = getattr(m, "_af3k", None)
    if c is None:
        c = {}
        object.__setattr__(m, "_af3k", c)  # plain attribute, not a Parameter/buffer/submodule
    return c


def _autocast_bf16():
    return torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16


def _of3():
    """Return whether xfold uses the OpenFold3 weight layout."""
    try:
        from xfold import of3

        return bool(of3.OF3)
    except Exception:
        return False


def census():
    out = {k: dict(v) for k, v in COUNTS.items()}
    out["on"] = sorted(_ON)
    out["dead"] = dict(_DEAD)
    out["mask_terms"] = len(_MTERM)
    out["arch"] = dict(_ARCH)
    if "apb" in _ON or _APB_PROV["tried"]:
        out["arch"]["apb_provider"] = provider_binding()
    return out


# ====
# Optimizations `trimul`, `tmpl_trimul` and `trimul_exact` run TriangleMultiplication through
# opt_core kernels.
#
# Even rows of the projection and gate weights give operand `a`, and odd rows give `b`. The kernel
# takes (a, b) for the outgoing equation cik,cjk->cij and (b, a) for the incoming one, ckj,cki->cij.
#
# xfold mirrors AlphaFold 3's JAX reference.
def _plus(pair, update, residual):
    """Add the update to pair in place, as xfold/nn/pairformer.py does, or return the update alone."""
    if residual:
        pair += update
        return pair
    return update


def _trimul_wdict(m):
    c = _cache(m)
    if "trimul_w10" not in c:
        P = m.projection.weight.detach()
        Gw = m.gate.weight.detach()
        a_p, b_p, a_g, b_g = P[0::2].contiguous(), P[1::2].contiguous(), Gw[0::2].contiguous(), Gw[1::2].contiguous()
        if m.equation == 'cik,cjk->cij':
            w_ap, w_bp, w_ag, w_bg = a_p, b_p, a_g, b_g
        else:
            w_ap, w_bp, w_ag, w_bg = b_p, a_p, b_g, a_g
        c["trimul_w10"] = {
            "ln_in_w": m.left_norm_input.weight.detach(),
            "ln_in_b": m.left_norm_input.bias.detach(),
            "w_ag": w_ag,
            "w_ap": w_ap,
            "w_bg": w_bg,
            "w_bp": w_bp,
            "ln_out_w": m.center_norm.weight.detach(),
            "ln_out_b": m.center_norm.bias.detach(),
            "w_o": m.output_projection.weight.detach(),
            "w_og": m.gating_linear.weight.detach(),
        }
        c["trimul_face"] = {}
    return c["trimul_w10"], c["trimul_face"]


def set_tier(word):
    """Set the kernel dispatch mode and clear cached TriMul selections."""
    if word not in ("exact", "fast", "big"):
        raise ValueError("the kernel mode must be exact, fast or big, got %r" % (word,))
    _TIER["word"] = word
    _TRIMUL_PROV["sel"].clear()
    return word


def provider_tier():
    return _TIER["word"]


def _trimul_select(lever, word, N, C, direction, prec="bf16"):
    TPm = _TRIMUL_PROV["mod"]
    if TPm is None:
        return None
    key = (word, N, C, direction, prec)
    if key in _TRIMUL_PROV["sel"]:
        return _TRIMUL_PROV["sel"][key]
    cc = "%d.%d" % torch.cuda.get_device_capability()
    sel = None
    try:
        sel = TPm.select(
            cc,
            "bf16",
            C,
            C,
            N,
            direction,
            word=word,
            residency=("fp32" if prec == "f32z_bf16" else None),
            stack=_TRIMUL_PROV["stack"],
            has_cueq=_TRIMUL_PROV["has_cueq"],
            form=(_EXACT_FORM if word == "exact" else None),
        )
    except TPm.Refusal as r:
        _TRIMUL_PROV["refused"] = "%s:%s" % (r.row or word, str(r.kind).split("(")[0])
        _count(lever, "refused:%s:%s" % (r.row or word, str(r.kind).split("(")[0]))
    _TRIMUL_PROV["sel"][key] = sel
    return sel


def _trimul_serve(lever, word, self, pair, mask, residual=False):
    """Run TriangleMultiplication in mode `word`.

    With residual=True, return pair + update, which may be a new tensor.
    """
    if lever in _DEAD:
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    TPm = _TRIMUL_PROV["mod"]
    if TPm is None:
        _fallback(lever, "no-provider")
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    if not pair.is_cuda or pair.dim() != 3:
        _fallback(lever, "cpu-or-batched")
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    N, C = int(pair.shape[-2]), int(pair.shape[-1])
    widths = (64, 128, 256) if (lever == "trimul_exact" or "tmpl_trimul" in _ON) else (128, 256)
    if C != self.c_pair or C not in widths:
        _fallback(lever, "c=%d" % C)
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    if not (_autocast_bf16() or pair.dtype == torch.bfloat16):
        _fallback(lever, "no-bf16-autocast")
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    if abs(self.left_norm_input.eps - self.center_norm.eps) > 0:
        _fallback(lever, "eps-mismatch")
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    if mask is not None and (mask.dim() != 2 or tuple(mask.shape) != (N, N)):
        _fallback(lever, "mask-shape")
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
    lever_c = "tmpl_trimul" if (C == 64 and lever == "trimul") else lever
    try:
        z = pair if pair.is_contiguous() else pair.contiguous()
        if residual and z.dtype != torch.bfloat16:  # The fused add matches upstream only on a bf16 pair.
            _count(lever_c, "residual_unfused:%s" % z.dtype)
            return _plus(pair, _trimul_serve(lever, word, self, pair, mask, False), True)
        direction = "outgoing" if self.equation == 'cik,cjk->cij' else "incoming"
        prec = "bf16" if z.dtype == torch.bfloat16 else "f32z_bf16"
        sel = _trimul_select(lever_c, word, N, C, direction, prec)
        if sel is None:
            _fallback(lever_c, "unvouched" if word == "exact" else "refused")
            return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
        if sel.row in TPm.STOCK_ROWS:
            _fallback(lever_c, "stock_row:%s" % sel.row)
            return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
        w10, fcache = _trimul_wdict(self)
        try:
            out = TPm.triangle_multiplication(z, mask, direction=direction, weights=w10, selection=sel, residual=bool(residual), cache=fcache, eps=self.left_norm_input.eps)
        except TPm.Refusal as r:
            fcache.pop("_z_cast", None)
            _TRIMUL_PROV["refused"] = "%s:%s" % (r.row or sel.row, str(r.kind).split("(")[0])
            _TRIMUL_PROV["sel"][(word, N, C, direction, prec)] = None
            _count(lever_c, "refused:%s:%s" % (r.row or sel.row, str(r.kind).split("(")[0]))
            _fallback(lever_c, "unvouched" if word == "exact" else "refused")
            return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)
        if fcache.pop("_z_cast", None) is not None:
            _count(lever_c, "z_cast_released")
        last = fcache.get("_last")
        served = getattr(last, "row", None) or sel.row
        if served != sel.row:
            _count(lever_c, "stepaside:%s->%s" % (sel.row, served))
            if last is not None:
                _TRIMUL_PROV["sel"][(word, N, C, direction, prec)] = last
        _count(lever_c, "served:%s:%s" % (served, direction))
        if residual:
            _count("resid_fold", "served:trimul_%s" % direction)
        if torch.is_autocast_enabled() and out.dtype != torch.get_autocast_dtype("cuda"):
            out = out.to(torch.get_autocast_dtype("cuda"))
        _count(lever_c, "served:%s" % direction)
        return out
    except Exception as e:
        # Re-raise OOMs and errors during CUDA graph capture instead of disabling the optimization.
        if is_oom(e) or _capturing(): raise
        _kernel_error(lever, e)
        return _plus(pair, _ORIG["trimul"](self, pair, mask), residual)


def _trimul_forward(self, pair, mask, residual=False):
    return _trimul_serve("trimul", _TIER["word"], self, pair, mask, residual)


def _trimul_exact_forward(self, pair, mask, residual=False):
    return _trimul_serve("trimul_exact", "exact", self, pair, mask, residual)


def _trimul_forward_exact_aside(self, pair, mask, residual=False):
    _count("trimul_exact", "fallback:superseded:trimul")
    return _trimul_serve("trimul", _TIER["word"], self, pair, mask, residual)


# Triangle attention through the opt_core kernels.
#
# As in upstream, the mask is not transposed for column attention.
def _triattn_weights(m):
    c = _cache(m)
    if "triattn" not in c:
        dt = torch.bfloat16
        Wcat = (
            torch.cat([m.q_projection.weight, m.k_projection.weight, m.v_projection.weight, m.gating_query.weight], 0)
            .detach()
            .to(dt)
            .contiguous()
        )
        H = m.num_head
        C = m.c_pair
        NOUT = 16 if H <= 16 else 1 << (H - 1).bit_length()
        Wb = torch.zeros((NOUT, C), device=Wcat.device, dtype=dt)
        Wb[:H] = m.pair_bias_projection.weight.detach().to(dt)
        for lin in (
            m.q_projection,
            m.k_projection,
            m.v_projection,
            m.gating_query,
            m.pair_bias_projection,
            m.output_projection,
        ):
            assert lin.bias is None
        c["triattn"] = dict(
            Wcat=Wcat,
            Wb=Wb,
            lnw=m.act_norm.weight.detach().float().contiguous(),
            lnb=m.act_norm.bias.detach().float().contiguous(),
            eps=m.act_norm.eps,
        )
        wo16 = m.output_projection.weight.detach().to(torch.bfloat16).contiguous()
        # Precompute the transpose, since the epilogue's own cache can't handle inference-mode tensors.
        c["triattn"]["Wo16"] = wo16
        c["triattn"]["WoT16"] = wo16.t().contiguous()
    return c["triattn"]


def _triattn_word():
    return _TIER["word"]


def _triattn_select(N, H, D):
    """Return the kernel selection for (N, H, D), cached per mode, or None to run upstream."""
    TP = _TRIATTN_PROV["mod"]
    if TP is None:
        return None
    word = _triattn_word()
    key = (N, H, D, word)
    memo = _TRIATTN_PROV["sel"]
    if key in memo:
        return memo[key]
    return _triattn_bind(key, word)


def _triattn_bind(key, word):
    TP = _TRIATTN_PROV["mod"]
    N, H, D, _tier = key
    cc = "%d.%d" % torch.cuda.get_device_capability()
    sel = None
    for _ in range(3):
        try:
            sel = TP.select(cc, "bf16", D, H, N, "fwd", word=word, stack=_TRIATTN_PROV["stack"], form="keypad")
            break
        except TP.Refusal as r:
            _TRIATTN_PROV["refused"] = "%s:%s" % (r.row or word, r.kind)
            _count("triattn", "refused:%s:%s" % (r.row or word, r.kind))
            if not r.fallback or r.fallback == word or r.fallback in _TRIATTN_STOCK_ROWS(TP):
                sel = None
                break
            word = r.fallback
    if sel is not None and sel.row in _TRIATTN_STOCK_ROWS(TP):
        _TRIATTN_PROV["refused"] = "%s:stock_row" % sel.row
        _count("triattn", "refused:%s:stock_row" % sel.row)
        sel = None
    _TRIATTN_PROV["sel"][key] = sel
    return sel


def _TRIATTN_STOCK_ROWS(TP):
    return set(getattr(TP, "STOCK_ROWS", ())) | set(getattr(TP, "NEEDS_STOCK", ()))


def _triattn_forward(self, pair, mask, residual=False):
    """residual=True (the kit's PairformerBlock statement, _residual_call): returns pair + update —
    with a tuned epilogue cell on this device the gate, output projection and the add run as
    ONE kernel writing the bf16 pair stream in place (fpf_triatt_epi block mode: sigmoid(g)*o rounded to
    bf16, @ Wo^T accumulated in fp32 in ascending k, + pair, one bf16 store — bitwise the
    gate_transpose + F.linear + `pair +=` statements it replaces, ending node scattered into the
    untransposed frame); without a cell, or on an fp32 pair stream, the update is formed and then
    added by torch (_plus). residual=False: the stock contract, the update alone.
    """
    lever = "triattn"
    if lever in _DEAD:
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    if not pair.is_cuda or pair.dim() != 3:
        _fallback(lever, "cpu-or-batched")
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    N, C = pair.shape[-2], pair.shape[-1]
    H = self.num_head
    D = C // H
    if C not in (64, 128) or D not in (16, 32, 64, 128):
        _fallback(lever, "c=%d,d=%d" % (C, D))
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    if not _autocast_bf16():
        _fallback(lever, "no-bf16-autocast")
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    if (
        mask is not None
        and not (mask.dim() == 2 and tuple(mask.shape) == (N, N))
        and not (mask.dim() == 1 and mask.shape[0] == N)
    ):
        _fallback(lever, "mask-shape")
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    if N < 16:
        _fallback(lever, "N<16")
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    sel = _triattn_select(N, H, D)
    if sel is None and N > 2048:  # Eager attention doesn't fit in memory at this size, so use xfold's Triton kernel.
        from unittest.mock import patch

        with patch("xfold.fastnn.config.dot_product_attention_implementation", "triton"):
            _fallback(lever, "refused:%s" % _TRIATTN_PROV["refused"])
            return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    if sel is None:
        _fallback(lever, "refused:%s" % _TRIATTN_PROV["refused"])
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
    TP = _TRIATTN_PROV["mod"]
    try:
        import lnl_fused as RFU

        W = _triattn_weights(self)
        x = pair if pair.is_contiguous() else pair.contiguous()
        y16, b16 = RFU.ln_linear(
            x, W["lnw"], W["lnb"], W["Wb"], eps=W["eps"], write_y=True, transpose=bool(self.transpose), planes=True
        )
        bias5 = b16[:H][None, None]  # As in upstream, the [1, 1, H, N, N] bias comes from the untransposed pair tensor.
        if self.transpose and _of3():
            bias5 = bias5.transpose(-1, -2)  # OF3 weights: column attention uses the transposed bias.
        qkvg = F.linear(y16, W["Wcat"])

        def heads(t):  # Strided view equivalent to b n (h d) -> 1 b h n d.
            return t.unflatten(-1, (H, D)).permute(0, 2, 1, 3)[None]

        q5, k5, v5 = heads(qkvg[..., 0:C]), heads(qkvg[..., C : 2 * C]), heads(qkvg[..., 2 * C : 3 * C])
        mask5 = None
        if mask is not None:
            # Within a pass every block gets the same pair mask, so build the key mask once per pass.
            if _MASK5["src"] is mask and _MASK5["N"] == N:
                mask5 = _MASK5["val"]
            else:
                mb = mask if mask.dtype == torch.bool else (mask != 0)
                mask5 = (
                    mb[None, :, None, None, :] if mb.dim() == 2 else mb[None, None, None, None, :].expand(1, N, 1, 1, N)
                )
                _MASK5.update(src=mask, N=N, val=mask5)
        try:
            # [1, N, H, N, D] bf16
            o = TP.triangle_attention(q5, k5, v5, bias5, mask5, D**-0.5, word=sel.word, selection=sel)
        except TP.Refusal as r:
            if _capturing():
                raise
            nxt, key = r.fallback, (N, H, D, _triattn_word())
            _TRIATTN_PROV["refused"] = "%s:%s" % (r.row or sel.row, r.kind)
            _count(lever, "refused:%s:%s" % (r.row or sel.row, r.kind))
            if nxt and nxt != sel.row and nxt not in _TRIATTN_STOCK_ROWS(TP):
                sel = _triattn_bind(key, nxt)
            else:
                sel = _TRIATTN_PROV["sel"][key] = None
            if sel is None:
                _fallback(lever, "refused:%s" % _TRIATTN_PROV["refused"])
                return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)
            o = TP.triangle_attention(q5, k5, v5, bias5, mask5, D**-0.5, word=sel.word, selection=sel)
        _count(lever, "row:%s:d%d" % (sel.row, D))
        epi = _TRIATTN_EPI.get((C, H, D)) if residual and x.dtype == torch.bfloat16 else None
        if residual and epi is None:
            _count("attn_epi", "unfused:%s" % ("no_cell" if x.dtype == torch.bfloat16 else "fp32_pair"))
        if epi is not None:
            from fpf_triatt_epi.epilogue import triatt_epilogue

            triatt_epilogue(
                o,
                qkvg[None][..., 3 * C :],
                W["Wo16"],
                z=x[None],
                ending=bool(self.transpose),
                residual=True,
                cfg=epi,
                woT16=W["WoT16"],
            )
            _count("attn_epi", "served:%s" % ("end" if self.transpose else "start"))
            _count(lever, "served:%s+epi" % ("end" if self.transpose else "start"))
            return x  # Updated in place if `pair` was contiguous, otherwise a copy.
        # [N, N, C] in the untransposed layout
        y = RFU.gate_transpose(o, qkvg[None], 3 * C, transpose=bool(self.transpose))[0]
        _count(lever, "served:%s" % ("end" if self.transpose else "start"))
        return _plus(pair, F.linear(y, self.output_projection.weight), residual)
    except Exception as e:
        if is_oom(e) or _capturing(): raise
        _kernel_error(lever, e)
        return _plus(pair, _ORIG["triattn"](self, pair, mask), residual)


# lever 'transition': run xfold's Transition through the opt_core transition kernels.
#
# GLU convention (xfold/fastnn/gated_linear_unit.py::gated_linear_unit_torch):
#     y = x @ transition1.weight.T; a, b = chunk(y, 2, -1); out = silu(a) * b
#
# The `fast` and `big` kernels use bf16 operands and fp32 accumulation, and most keep upstream's
# rounding points. Their accumulation order differs from cuBLAS's, so results match within
# tolerance, not bitwise. The `exact` mode never enables this optimization, because opt_core's
# `exact` kernels are verified against the cuBLAS-based PyTorch SwiGLU, not xfold's Triton
# GLU kernel. That mode uses xfold's own kernels and `glu_proj`, and matches bitwise.
def _transition_pack(m, TP):
    """Return packed weights for the transition kernels, cached on module m."""
    c = _cache(m)
    if "transition_prov" not in c:
        c["transition_prov"] = TP.pack(
            w_o=m.transition2.weight.detach(),
            w_ab=m.transition1.weight.detach(),
            ln_w=m.input_layer_norm.weight.detach(),
            ln_b=m.input_layer_norm.bias.detach(),
            eps=m.input_layer_norm.eps,
        )
    return c["transition_prov"]


_PROV_DTYPE = {torch.bfloat16: "bf16", torch.float32: "fp32"}
_TRANS_FAMILY = {384: "single", 64: "rows"}


def _transition_decide(TP, C, HID, dt, N, rows, residual, capture):
    """Return the memoized kernel selection for this call, or the rejection reason as a string."""
    word = _TIER["word"]
    key = (word, C, HID, dt, int(N), bool(residual), bool(capture))
    state = _TRANS_PROV["sel"].get(key)
    if state is None:
        try:
            state = TP.select(
                word,
                c=C,
                hidden=HID,
                n_tokens=int(N),
                dtype=dt,
                family=_TRANS_FAMILY.get(C, "pair"),
                residual=bool(residual),
                cc=_TRANS_PROV["cc"],
                stack=_TRANS_PROV["stack"],
                capture=bool(capture),
                rows_count=rows,
            )
            _count("transition", "word:%s=%s@%s" % (word, state.row, getattr(state, "cell_key", None) or "opt_in"))
        except TP.Refusal as r:
            state = str(r.kind)
            _TRANS_PROV["refused"] = "%s:%s" % (word, state)
            _count("transition", "refused:%s:%s" % (word, state))
            _log(
                "transition: REFUSED: mode %s has no kernel for this shape (c=%d, hidden=%d, %s, tokens=%d, "
                "residual=%d): %s. Using the original code instead."
                % (word, C, HID, dt, int(N), int(bool(residual)), state)
            )
        _TRANS_PROV["sel"][key] = state
    return state


def _transition_refused(TP, C, HID, dt, N, residual, capture, r):
    state = str(getattr(r, "kind", r))
    _TRANS_PROV["sel"][(_TIER["word"], C, HID, dt, int(N), bool(residual), bool(capture))] = state
    _TRANS_PROV["refused"] = "%s:%s" % (_TIER["word"], state)
    _count("transition", "refused:%s:%s" % (_TIER["word"], state))
    _log(
        "transition: REFUSED: the kernel for mode %s could not run on this shape (c=%d, hidden=%d, %s, tokens=%d): "
        "%s. Using the original code instead." % (_TIER["word"], C, HID, dt, int(N), state)
    )
    return state


def _transition_forward(self, x, residual=False):
    """Run Transition through the opt_core kernels, returning x + update if residual."""
    lever = "transition"
    if lever in _DEAD:
        return _plus(x, _ORIG["transition"](self, x), residual)
    C = int(x.shape[-1])
    if not x.is_cuda:
        _fallback(lever, "cpu")
        return _plus(x, _ORIG["transition"](self, x), residual)
    if not _autocast_bf16():
        _fallback(lever, "no-bf16-autocast")
        return _plus(x, _ORIG["transition"](self, x), residual)
    TP = _TRANS_PROV["mod"]
    if TP is None:
        _fallback(lever, "no-provider")
        return _plus(x, _ORIG["transition"](self, x), residual)
    dt = _PROV_DTYPE.get(x.dtype)
    if dt is None:
        _fallback(lever, "dtype=%s" % x.dtype)
        return _plus(x, _ORIG["transition"](self, x), residual)
    if x.dim() < 2:
        _fallback(lever, "rank<2")
        return _plus(x, _ORIG["transition"](self, x), residual)
    HID = int(self.transition2.weight.shape[1])
    N = int(x.shape[-2])
    rows = x.numel() // C
    capture = _capturing()
    try:
        if residual and x.dtype != torch.bfloat16:  # The fused residual add matches upstream only for bf16 x.
            _count(lever, "residual_unfused:%s" % x.dtype)
            return _plus(x, _transition_forward(self, x), True)
        sel = _transition_decide(TP, C, HID, dt, N, rows, residual, capture)
        if isinstance(sel, str):
            _fallback(lever, "c=%d,%s" % (C, sel.split(":")[0]))
            return _plus(x, _ORIG["transition"](self, x), residual)
        if sel.row in TP.STOCK_ROWS:
            _fallback(lever, "c=%d,stock-row" % C)
            return _plus(x, _ORIG["transition"](self, x), residual)
        try:
            out = TP.transition(x, _transition_pack(self, TP), word=_TIER["word"], residual=bool(residual), n_tokens=N, family=_TRANS_FAMILY.get(C, "pair"),
                                capture=capture, stack=_TRANS_PROV["stack"])[0]
        except TP.Refusal as r:
            if capture:
                raise
            kind = _transition_refused(TP, C, HID, dt, N, residual, capture, r)
            _fallback(lever, "c=%d,%s" % (C, kind.split(":")[0]))
            return _plus(x, _ORIG["transition"](self, x), residual)
        if residual:
            _count("resid_fold", "served:transition_c=%d" % C)
        _count(lever, "served:c=%d" % C)
        return out
    except Exception as e:
        if is_oom(e) or _capturing(): raise
        _kernel_error(lever, e)
        return _plus(x, _ORIG["transition"](self, x), residual)


# Optimization `glu_proj` fuses the GLU, the output projection and the optional residual add of
# xfold.nn.primitives.Transition into one kernel. When optimization `transition` is enabled, that
# optimization handles these modules instead.
#
# The restatement keeps the stock kernels' rounding points AND accumulation order, so its bytes are
# the stock statement's — a fact this adapter CHECKS once per (rows, C, HID, dtype, residual) in the
# process (torch.equal against the stock statement's own output on the first call of a shape; a
# shape whose cuBLAS statement differs is served by stock from then on, BY NAME: fallback:differs).
#
# The kernel needs CUDA, bf16 autocast (making transition2 a bf16 GEMM), at least _GLU_MIN_ROWS
# rows, and 64 or 128 channels (pair, MSA and template transitions). The 384-channel single
# transition stays on cuBLAS. The kernel repeats the arithmetic of xfold's fastnn GLU kernel, which
# must be selected. The torch GLU rounds a and b first, forcing a fallback.
def _transition_forward_glu_aside(self, x, residual=False):
    _count("glu_proj", "fallback:superseded:transition")
    return _transition_forward(self, x, residual)


def _glu_proj_weights(m, dtype):
    c = _cache(m)
    key = "glu_proj_%s" % dtype
    if key not in c:
        HID = m.transition2.weight.shape[1]
        W = m.transition1.weight.detach()
        assert W.shape[0] == 2 * HID
        c[key] = dict(
            W1=W[:HID].to(dtype).contiguous(),
            W2=W[HID:].to(dtype).contiguous(),
            W3=m.transition2.weight.detach().to(torch.bfloat16).contiguous(),
            HID=HID,
        )
    return c[key]


def _glu_proj_stock(self, y, x):
    from xfold.fastnn.gated_linear_unit import gated_linear_unit_triton

    upd = self.transition2(gated_linear_unit_triton(y, self.transition1.weight.T))
    return _plus(x, upd, x is not None)


def _glu_proj_forward(self, x, residual=False):
    """Run Transition with the GLU and output projection fused into one kernel.

    With residual=True, return x + update, which may be a new tensor.
    """
    lever = "glu_proj"
    if lever in _DEAD:
        return _plus(x, _ORIG["transition"](self, x), residual)
    C = x.shape[-1]
    if not x.is_cuda:
        _fallback(lever, "cpu")
        return _plus(x, _ORIG["transition"](self, x), residual)
    if not _autocast_bf16():
        _fallback(lever, "no-bf16-autocast")
        return _plus(x, _ORIG["transition"](self, x), residual)
    from xfold.fastnn import config as _fastnn_config

    # The fused kernel requires the Triton GLU because it restates the fastnn kernel's arithmetic.
    if _fastnn_config.gated_linear_unit_implementation != "triton":
        _fallback(lever, "glu=%s" % _fastnn_config.gated_linear_unit_implementation)
        return _plus(x, _ORIG["transition"](self, x), residual)
    import af3t_glu_proj as GP

    if C not in GP.SUPPORTED_C:
        _fallback(lever, "c=%d" % C)
        return _plus(x, _ORIG["transition"](self, x), residual)
    if x.dtype not in GP.SUPPORTED_DTYPES:
        _fallback(lever, "dtype=%s" % x.dtype)
        return _plus(x, _ORIG["transition"](self, x), residual)
    # Fall back: at this width on this GPU, the kernel does not match upstream's GEMM bitwise (see _GLU_CARD_OFF).
    if C in _GLU_CARD_OFF_C:
        _fallback(lever, "c=%d,card-off" % C)
        return _plus(x, _ORIG["transition"](self, x), residual)
    rows = x.numel() // C
    if rows < _GLU_MIN_ROWS:
        _fallback(lever, "c=%d,rows<%d" % (C, _GLU_MIN_ROWS))
        return _plus(x, _ORIG["transition"](self, x), residual)
    try:
        W = _glu_proj_weights(self, x.dtype)
        if W["HID"] % 64 != 0:
            _fallback(lever, "hid=%d" % W["HID"])
            return _plus(x, _ORIG["transition"](self, x), residual)
        y = self.input_layer_norm(x)
        key = (rows, C, W["HID"], x.dtype, bool(residual))
        ok = _GLU_CHECKED.get(key)
        if ok is None:  # On the first call per shape, check bit-identity with upstream's output.
            ref = _glu_proj_stock(self, y, x.clone() if residual else None)
            out = GP.glu_proj(y, W["W1"], W["W2"], W["W3"], residual=x if residual else None)
            ok = bool(torch.equal(out, ref)); _GLU_CHECKED[key] = ok
            tag = "rows=%d,c=%d,hid=%d%s%s" % (
                rows,
                C,
                W["HID"],
                "" if x.dtype == torch.bfloat16 else ",%s" % str(x.dtype).split(".")[-1],
                ",res" if residual else "",
            )
            _count(lever, ("equal:" if ok else "differs:") + tag)
            if not ok:
                _log(
                    "glu_proj: the stock statement's bytes differ at %s (the cuBLAS GEMM torch selects there is not "
                    "a one-pass kernel) -> stock serves this shape, by name" % tag
                )
                del out
                if residual:
                    x.copy_(ref)
                    return x
                return ref
            del ref
        elif not ok:
            _fallback(lever, "differs:c=%d" % C)
            return _glu_proj_stock(self, y, x if residual else None)
        else:
            out = GP.glu_proj(y, W["W1"], W["W2"], W["W3"], residual=x if residual else None)
        _count(lever, "served:c=%d%s" % (C, "" if x.dtype == torch.bfloat16 else ",%s" % str(x.dtype).split(".")[-1]))
        if residual:
            _count(lever, "served:residual_c=%d" % C)
        return out
    except Exception as e:
        if is_oom(e) or _capturing(): raise
        _kernel_error(lever, e)
        return _plus(x, _ORIG["transition"](self, x), residual)


# ====
# Optimization `apb` runs pair-bias attention on the single representation through opt_core kernels.
#
# A fused LayerNorm and projection kernel computes pair_logits =
# single_pair_logits_projection(single_pair_logits_norm(pair)). Results are close to upstream's but
# not bit-identical.
def set_graph_cells(flag):
    """Record whether diffusion steps run in a CUDA graph.

    If so, eager warm-up steps launch the same attention kernel that the graph replays.
    """
    _APB_PROV["graph_cells"] = bool(flag)
    _APB_PROV["sel"].clear()
    return _APB_PROV["graph_cells"]


def _apb_face():
    """Return the opt_core pair-bias attention module, or None if unavailable."""
    P = _APB_PROV
    if not P["tried"]:
        P["tried"] = True
        try:
            from opt_core.kernels import apb as KA  # noqa: N811

            P["mod"] = KA
        except Exception as e:  # noqa: BLE001
            P["mod"] = None
            P["refused"] = "import:%s" % type(e).__name__
            _log(
                "apb: could not import the pair-bias attention kernels from opt_core (%r). Using "
                "PyTorch's attention instead." % (e,)
            )
    return P["mod"]


def provider_binding():
    KA = _APB_PROV["mod"]
    rows = {}
    for key, sel in _APB_PROV["sel"].items():
        rows["%s:%s:S%d:N%d:%s:%s" % (key[0], key[1], key[2], key[3], key[-2], key[-1])] = (
            sel if isinstance(sel, str) else (KA.arm_word(sel.row, sel.variant) if KA is not None else "?")
        )
    return {
        "word": _TIER["word"],
        "face": (KA is not None) if _APB_PROV["tried"] else None,
        "graph_cells": _APB_PROV["graph_cells"],
        "rows": rows,
        "refused": _APB_PROV["refused"],
    }


def _apb_refused(op, key, word, r):
    why = "%s:%s" % (getattr(r, "row", None) or word, str(getattr(r, "kind", r)).split(" ")[0][:60])
    _APB_PROV["sel"][key] = why
    _APB_PROV["refused"] = "%s:%s" % (op, why)
    _count("apb", "refused:%s:%s" % (op, why))
    _log(
        "apb: the %s kernel does not support the call %s (%s). Using the fallback code instead."
        % (word, ":".join(str(k) for k in key), r)
    )


def _apb_attention(q, k, v, g, am, N, H, Dh):
    """Return gated pair-bias attention [N, H*Dh] from opt_core, or None to use SDPA."""
    KA = _apb_face()
    if KA is None or am is None:
        return None
    cell = KA.cell_word("pf", H, Dh) or KA.cell_word("dit", H, Dh)
    cap = _capturing() or (cell == "dit_h16d48" and _APB_PROV["graph_cells"])
    word = _TIER["word"]
    key = ("selfattn", cell, 1, N, H, Dh, word, "graph" if cap else "eager")
    sel = _APB_PROV["sel"].get(key)
    if isinstance(sel, str):
        return None
    q4, k4, v4, g4 = (t.unflatten(-1, (H, Dh))[None] for t in (q, k, v, g))
    try:
        o, sel2 = KA.pair_bias_attention(
            q4,
            k4,
            v4,
            am,
            None,
            gate=g4,
            word=word,
            selection=sel,
            scale=Dh**-0.5,
            layout="snhd",
            cell=cell,
            capture=cap,
        )
    except KA.Refusal as r:
        _apb_refused("selfattn", key, word, r)
        return None
    if sel is None:
        _APB_PROV["sel"][key] = sel2
    _count("apb", "served:selfattn:c=%d:%s" % (H * Dh, KA.arm_word(sel2.row, sel2.variant)))
    return o.reshape(N, H * Dh)


def _selfattn_forward(self, x, mask, pair_logits=None, single_cond=None):
    lever = "apb"
    if lever in _DEAD or not x.is_cuda or not _autocast_bf16() or x.dim() != 2:
        if lever not in _DEAD:
            _fallback(lever, "selfattn:cpu/no-autocast/batched")
        return _ORIG["selfattn"](self, x, mask, pair_logits, single_cond)
    try:
        assert (single_cond is None) == (self.use_single_cond is False)
        H = self.num_head
        Dh = self.qkv_dim
        N = x.shape[0]
        y = self.adaptive_layernorm(x, single_cond)
        q = self.q_projection(y)
        k = self.k_projection(y)
        v = self.v_projection(y)
        g = self.gating_query(y)
        am = None
        if pair_logits is not None:
            am = pair_logits[None] if pair_logits.dim() == 3 else pair_logits
            if am.dtype != torch.bfloat16:
                am = am.to(torch.bfloat16)
        if mask is not None:
            mterm = _mask_term(mask, H, N)
            am = mterm.expand(1, H, N, N) if am is None else am + mterm
        if am is not None and not am.is_contiguous():
            am = am.contiguous()
        o = _apb_attention(q, k, v, g, am, N, H, Dh)
        if o is None:
            q, k, v = (t.unflatten(-1, (H, Dh)).transpose(0, 1)[None] for t in (q, k, v))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=am, scale=Dh ** -0.5)
            o = o[0].transpose(0, 1).reshape(N, H * Dh)
            o = o * torch.sigmoid(g)
            _count(lever, "served:selfattn:c=%d" % (H * Dh))
        return self.adaptive_zero_init(o, single_cond)
    except Exception as e:
        if is_oom(e) or _capturing(): raise
        _kernel_error(lever, e)
        return _ORIG["selfattn"](self, x, mask, pair_logits, single_cond)


def _apb_planes(block, c, pair, C, H):
    KA = _apb_face()
    if KA is None:
        return None
    N = pair.shape[0]
    word = _TIER["word"]
    key = ("pairlogits", KA.cell_word("bias", heads=H, c_z=C), 1, N, H, C, word, "eager")
    sel = _APB_PROV["sel"].get(key)
    if isinstance(sel, str):
        return None
    if "apb_face" not in c:
        assert block.single_pair_logits_projection.bias is None
        c["apb_face"] = {
            "lnw": block.single_pair_logits_norm.weight.detach().float().contiguous(),
            "lnb": block.single_pair_logits_norm.bias.detach().float().contiguous(),
            "W": block.single_pair_logits_projection.weight.detach().float().contiguous(),
            "eps": block.single_pair_logits_norm.eps,
            "pack": {},
        }
    Wf = c["apb_face"]
    try:
        planes, sel2 = KA.pair_bias_planes(
            pair if pair.is_contiguous() else pair.contiguous(),
            Wf["lnw"],
            Wf["lnb"],
            Wf["W"],
            word=word,
            selection=sel,
            eps=Wf["eps"],
            out_layout="hij",
            out_dtype=torch.bfloat16,
            cache=Wf["pack"],
        )
    except KA.Refusal as r:
        _apb_refused("pairlogits", key, word, r)
        return None
    if sel is None:
        _APB_PROV["sel"][key] = sel2
    if planes.dim() == 4:
        planes = planes[0]
    if planes.shape[-1] != N:
        planes = planes[..., :N]
    if planes.dtype != torch.bfloat16:
        planes = planes.to(torch.bfloat16)
    _count("apb", "served:pairlogits:%s" % KA.arm_word(sel2.row, sel2.variant))
    return planes[:H]


def _pair_logits_fused(block, pair):
    """Compute pair logits [H, N, N] for single attention with fused kernels, or return None."""
    if "apb" in _DEAD or not pair.is_cuda or pair.dim() != 3 or not _autocast_bf16():
        return None
    C = pair.shape[-1]
    H = block.single_pair_logits_projection.weight.shape[0]
    if C not in (64, 128) or H > 32:
        _fallback("apb", "pairlogits:c=%d,h=%d" % (C, H))
        return None
    try:
        c = _cache(block)
        b16 = _apb_planes(block, c, pair, C, H)
        if b16 is not None:
            return b16
        import lnl_fused as RFU

        if "apb" not in c:
            NOUT = 16 if H <= 16 else 32
            Wb = torch.zeros((NOUT, C), device=pair.device, dtype=torch.bfloat16)
            Wb[:H] = block.single_pair_logits_projection.weight.detach().to(torch.bfloat16)
            assert block.single_pair_logits_projection.bias is None
            c["apb"] = dict(
                Wb=Wb,
                lnw=block.single_pair_logits_norm.weight.detach().float().contiguous(),
                lnb=block.single_pair_logits_norm.bias.detach().float().contiguous(),
                eps=block.single_pair_logits_norm.eps,
                H=H,
            )
        W = c["apb"]
        _, b16 = RFU.ln_linear(
            pair if pair.is_contiguous() else pair.contiguous(),
            W["lnw"],
            W["lnb"],
            W["Wb"],
            eps=W["eps"],
            write_y=False,
            planes=True,
        )
        _count("apb", "served:pairlogits")
        return b16[:H]
    except Exception as e:
        if is_oom(e) or _capturing(): raise
        _kernel_error("apb", e)
        return None


def _pwa_msa_weights(m):
    c = _cache(m)
    if "pwa_msa" not in c:
        Wvg = (
            torch.cat([m.v_projection.weight.detach(), m.gating_query.weight.detach()], 0)
            .to(torch.bfloat16)
            .contiguous()
        )
        c["pwa_msa"] = {
            "lnw": m.act_norm.weight.detach().float().contiguous(),
            "lnb": m.act_norm.bias.detach().float().contiguous(),
            "Wvg": Wvg,
            "eps": m.act_norm.eps,
            "NV": m.v_projection.weight.shape[0],
        }
    return c["pwa_msa"]


def _pwa_weights(m):
    c = _cache(m)
    if "pwa" not in c:
        H, C = m.num_head, m.c_pair
        Wb = torch.zeros(16, C, device=m.pair_logits.weight.device, dtype=torch.bfloat16)
        Wb[:H] = m.pair_logits.weight.detach().to(torch.bfloat16)
        c["pwa"] = {
            "lnw": m.pair_norm.weight.detach().float().contiguous(),
            "lnb": m.pair_norm.bias.detach().float().contiguous(),
            "Wb": Wb,
            "eps": m.pair_norm.eps,
            "H": H,
        }
    return c["pwa"]


# Optimizations `pwa_lnl` and `pwa_msa` fuse the LayerNorms and input projections of
# xfold.nn.attention.MSAAttention.
# Every other statement of the module is kept verbatim.
def _msaattn_forward(self, msa, msa_mask, pair):
    """Run xfold.nn.attention.MSAAttention.forward with fused LayerNorm and projection kernels.

    It keeps every other statement verbatim. The fused kernels are close to upstream but not
    bit-identical.
    """
    logits = None
    if "pwa_lnl" in _ON and "pwa_lnl" not in _DEAD:
        lever = "pwa_lnl"
        C = pair.shape[-1]
        if not pair.is_cuda:
            _fallback(lever, "cpu")
        elif not _autocast_bf16():
            _fallback(lever, "no-bf16-autocast")
        elif C != 128 or self.num_head > 16 or pair.dim() != 3:
            _fallback(lever, "c=%d,h=%d,dim=%d" % (C, self.num_head, pair.dim()))
        else:
            try:
                import lnl_fused as RFU

                W = _pwa_weights(self)
                x = pair if pair.is_contiguous() else pair.contiguous()
                _, b16 = RFU.ln_linear(x, W["lnw"], W["lnb"], W["Wb"], eps=W["eps"], write_y=False, planes=True)
                logits = b16[: W["H"]]
                _count(lever, "served:h=%d" % W["H"])
            except Exception as e:
                if is_oom(e) or _capturing(): raise
                _kernel_error(lever, e)
                logits = None
    v = gate_values = None
    if "pwa_msa" in _ON and "pwa_msa" not in _DEAD:
        lever = "pwa_msa"
        Cm = msa.shape[-1]
        if not msa.is_cuda:
            _fallback(lever, "cpu")
        elif not _autocast_bf16():
            _fallback(lever, "no-bf16-autocast")
        elif Cm != 64 or msa.dim() != 3 or msa.dtype not in (torch.bfloat16, torch.float32):
            _fallback(lever, "c=%d,dim=%d,%s" % (Cm, msa.dim(), msa.dtype))
        else:
            try:
                import lnl_fused as RFU

                Wm = _pwa_msa_weights(self)
                xm = msa if msa.is_contiguous() else msa.contiguous()
                _, vg = RFU.ln_linear(xm, Wm["lnw"], Wm["lnb"], Wm["Wvg"], eps=Wm["eps"], write_y=False)
                v, gate_values = vg[..., : Wm["NV"]], vg[..., Wm["NV"] :]
                _count(lever, "served:rows=%d" % (xm.shape[0] * xm.shape[1]))
            except Exception as e:
                if is_oom(e) or _capturing(): raise
                _kernel_error(lever, e)
                v = gate_values = None
    if logits is None:  # Upstream's code, verbatim (xfold/nn/attention.py MSAAttention.forward).
        pair = self.pair_norm(pair)
        logits = self.pair_logits(pair)
        logits = logits.permute(2, 0, 1)
    if v is None:
        msa = self.act_norm(msa)
    logits += 1e9 * (torch.max(msa_mask, dim=0).values - 1.0)
    weights = torch.softmax(logits, dim=-1)
    if v is None:
        v = self.v_projection(msa)
    v = v.unflatten(-1, (self.num_head, self.value_dim))
    v_avg = torch.einsum('hqk, bkhc -> bqhc', weights, v)
    v_avg = torch.reshape(v_avg, v_avg.shape[:-2] + (-1,))
    if gate_values is None:
        gate_values = self.gating_query(msa)
    v_avg *= torch.sigmoid(gate_values)
    return self.output_projection(v_avg)


def _residual_call(lever, module, pair, *args):
    """Return `pair + module(pair, ...)`, fusing the add into the kernel when enabled.

    When disabled, this runs upstream's statement verbatim. Callers must rebind `pair` to the result.
    """
    fold = "attn_epi" if lever == "triattn" else "resid_fold"
    if lever in _ON and fold in _ON:
        return module(pair, *args, residual=True)
    if lever == "transition" and "glu_proj" in _ON and "transition" not in _ON:
        return module(pair, *args, residual=True)
    pair += module(pair, *args)
    return pair


def _pairformer_forward(self, pair, pair_mask, single=None, seq_mask=None):
    pair = _residual_call("trimul", self.triangle_multiplication_outgoing, pair, pair_mask)
    pair = _residual_call("trimul", self.triangle_multiplication_incoming, pair, pair_mask)
    pair = _residual_call("triattn", self.pair_attention1, pair, pair_mask)
    pair = _residual_call("triattn", self.pair_attention2, pair, pair_mask)
    pair = _residual_call("transition", self.pair_transition, pair)
    if self.with_single is True:
        pair_logits = _pair_logits_fused(self, pair) if "apb" in _ON else None
        if pair_logits is None:
            pair_logits = self.single_pair_logits_projection(self.single_pair_logits_norm(pair))
            pair_logits = pair_logits.permute(2, 0, 1)
        single += self.single_attention_(single, seq_mask, pair_logits=pair_logits)
        single += self.single_transition(single)
        return pair, single
    return pair


def _tkey(t):
    """Return a cache key for a sequence mask.

    Inference tensors have no version counter, so call clear_caches() after mutating the mask. Cache
    entries keep the mask alive so its address cannot be reused while cached.
    """
    try:
        ver = t._version
    except Exception:
        ver = -1
    return (t.data_ptr(), ver, tuple(t.shape), t.dtype, str(t.device))


def clear_caches():
    """Drop the cached key-mask terms."""
    _MTERM.clear()


def _device_bytes(obj, seen):
    if torch.is_tensor(obj):
        if not obj.is_cuda:
            return 0
        st = obj.untyped_storage()
        p = st.data_ptr()
        if p in seen:
            return 0
        seen.add(p)
        return int(st.nbytes())
    if isinstance(obj, dict):
        return sum(_device_bytes(v, seen) for v in list(obj.values()))
    if isinstance(obj, (list, tuple)):
        return sum(_device_bytes(v, seen) for v in obj)
    return 0


def release_face_workspaces(model):
    """Free cached TriMul workspaces, shared and per module.

    Returns (MiB freed, shared caches emptied, modules emptied).
    """
    seen = set()
    freed = 0
    n_geo = 0
    n_mod = 0
    try:
        from opt_core.kernels.trimul import native as _TN

        dev = torch.cuda.current_device() if torch.cuda.is_available() else None
        for key in list(_TN.shared_geometries()):
            if dev is not None and key and key[0] != dev:
                continue
            d = _TN.payload_cache(key[0], key[1], key[2], key[3])
            if d:
                freed += _device_bytes(d, seen)
                d.clear()
                n_geo += 1
    except (ImportError, AttributeError, TypeError, RuntimeError):
        pass
    for m in model.modules():
        c = getattr(m, "__dict__", {}).get("_af3k")
        f = c.get("trimul_face") if isinstance(c, dict) else None
        if f:
            freed += _device_bytes(f, seen)
            f.clear()
            n_mod += 1
    return freed / float(1 << 20), n_geo, n_mod


_MTERM = {}


def _mask_term(mask, H, N):
    """Return the additive key-mask term, -1e9 on masked keys, cached per mask."""
    key = _tkey(mask)
    ent = _MTERM.get(key)
    if ent is not None and ent[0] is mask:
        return ent[1]
    mterm = torch.zeros(mask.shape, device=mask.device, dtype=torch.bfloat16).masked_fill_(~(mask.to(torch.bool)), -1e9)
    mterm = mterm[None, None, None, :] if mask.dim() == 1 else mterm[:, None, None, :]
    if len(_MTERM) >= 8:
        _MTERM.pop(next(iter(_MTERM)))
    _MTERM[key] = (mask, mterm)
    return mterm


def _install():
    from xfold.nn.triangle_multiplication import TriangleMultiplication
    from xfold.nn.attention import GridSelfAttention, MSAAttention
    from xfold.nn.primitives import Transition
    from xfold.nn.diffusion_transformer import SelfAttention
    from xfold.nn.pairformer import PairformerBlock

    if not _ORIG:
        _ORIG["trimul"] = TriangleMultiplication.forward
        _ORIG["triattn"] = GridSelfAttention.forward
        _ORIG["msaattn"] = MSAAttention.forward
        _ORIG["transition"] = Transition.forward
        _ORIG["selfattn"] = SelfAttention.forward
        _ORIG["pairformer"] = PairformerBlock.forward
    TriangleMultiplication.forward = ((_trimul_forward_exact_aside if "trimul_exact" in _ON else _trimul_forward) if "trimul" in _ON
                                      else (_trimul_exact_forward if "trimul_exact" in _ON else _ORIG["trimul"]))
    GridSelfAttention.forward = _triattn_forward if "triattn" in _ON else _ORIG["triattn"]
    MSAAttention.forward = _msaattn_forward if _ON & {"pwa_lnl", "pwa_msa"} else _ORIG["msaattn"]
    Transition.forward = ((_transition_forward_glu_aside if "glu_proj" in _ON else _transition_forward) if "transition" in _ON
                          else (_glu_proj_forward if "glu_proj" in _ON else _ORIG["transition"]))
    SelfAttention.forward = _selfattn_forward if "apb" in _ON else _ORIG["selfattn"]
    PairformerBlock.forward = (
        _pairformer_forward if _ON & {"apb", "resid_fold", "attn_epi", "glu_proj"} else _ORIG["pairformer"]
    )


_ARCH = {"cc": None, "notices": []}


def _apply_arch_cells():
    """Set up the opt_core kernels for the current GPU and log the selections."""
    if not torch.cuda.is_available():
        return
    cc = "%d.%d" % torch.cuda.get_device_capability()
    sel = (cc, "triattn" in _ON, "attn_epi" in _ON, "transition" in _ON)
    if _ARCH["cc"] == cc and _ARCH.get("sel") == sel:
        return
    _ARCH["cc"] = cc
    _ARCH["sel"] = sel
    notes = []
    _TRIATTN_PROV.update(mod=None, stack=None, refused=None)
    _TRIATTN_PROV["sel"] = {}
    if "triattn" in _ON:
        try:
            from opt_core.kernels import triattn as TP

            _TRIATTN_PROV["mod"] = TP
            dev_cc = tuple(torch.cuda.get_device_capability())
            if dev_cc == (9, 0):
                from opt_core.kernels.triattn import cuda_sm90a as _TPC

                _TRIATTN_PROV["stack"] = _TPC.stack_key()
            elif dev_cc == (8, 0):
                from opt_core.kernels.triattn import triattn_native as _TPK

                _TRIATTN_PROV["stack"] = _TPK.stack_key()
            w = _triattn_word()
            parts = []
            for D, N in ((32, 448), (32, 832), (16, 448)):
                s = _triattn_select(N, 4, D)
                parts.append("d%d@%d=%s" % (D, N, s.row if s is not None else "stock(%s)" % _TRIATTN_PROV["refused"]))
            notes.append(
                "triattn: kernels for mode %s on compute capability %s: %s [%s]"
                % (w, cc, " ".join(parts), _TRIATTN_PROV["stack"])
            )
        except Exception as e:
            if is_oom(e):
                raise
            _TRIATTN_PROV.update(mod=None, refused="provider:%s" % type(e).__name__)
            notes.append(
                "triattn: opt_core.kernels.triattn is unavailable (%s: %s). Using the original code instead."
                % (type(e).__name__, e)
            )
    _ARCH["triattn_word"] = _triattn_word() if _TRIATTN_PROV["mod"] is not None else None
    _ARCH["triattn_refused"] = _TRIATTN_PROV["refused"]
    _ARCH["triattn_stack"] = _TRIATTN_PROV["stack"]
    _ARCH["notices"] = notes
    _TRIMUL_PROV.update(mod=None, stack=None, refused=None, has_cueq=None, why=None)
    _TRIMUL_PROV["sel"].clear()
    _TRIMUL_PROV["cache"].clear()
    if _ON & {"trimul", "tmpl_trimul", "trimul_exact"}:
        try:
            from opt_core.kernels import trimul as TPm

            _TRIMUL_PROV["mod"] = TPm
            _TRIMUL_PROV["stack"] = TPm.stack_word()
            _TRIMUL_PROV["has_cueq"] = not str(_TRIMUL_PROV["stack"]).endswith("nocueq")
            for lever_, word_, C_ in (
                ("trimul", _TIER["word"], 128),
                ("tmpl_trimul", _TIER["word"], 64),
                ("trimul_exact", "exact", 128),
                ("trimul_exact", "exact", 64),
            ):
                if lever_ not in _ON or (lever_ == "tmpl_trimul" and "trimul" not in _ON):
                    continue
                rows = []
                for n in (448, 832, 1216):
                    try:
                        s = TPm.select(
                            cc,
                            "bf16",
                            C_,
                            C_,
                            n,
                            "outgoing",
                            word=word_,
                            stack=_TRIMUL_PROV["stack"],
                            has_cueq=_TRIMUL_PROV["has_cueq"],
                            form=(_EXACT_FORM if word_ == "exact" else None),
                        )
                        rows.append("%d:%s" % (n, s.row))
                    except TPm.Refusal as r:
                        _TRIMUL_PROV["refused"] = "%s:%s" % (r.row or word_, str(r.kind).split("(")[0])
                        rows.append("%d:refused(%s)" % (n, _TRIMUL_PROV["refused"]))
                notes.append(
                    "%s: kernels for %d channels in mode %s on compute capability %s, by input size: %s [%s]"
                    % (
                        lever_,
                        C_,
                        word_ + ("+" + _EXACT_FORM if word_ == "exact" else ""),
                        cc,
                        ", ".join(rows),
                        _TRIMUL_PROV["stack"],
                    )
                )
        except Exception as e:
            _TRIMUL_PROV["mod"] = None
            _TRIMUL_PROV["why"] = repr(e)[:160]
            notes.append("trimul: opt_core.kernels.trimul is unavailable (%r). Using the original code instead." % (e,))
    _ARCH["trimul_word"] = _TIER["word"]
    _ARCH["trimul_refused"] = _TRIMUL_PROV["refused"]
    _ARCH["trimul_stack"] = _TRIMUL_PROV["stack"]
    _GLU_CARD_OFF_C.clear()
    _GLU_CARD_OFF_C.update(_GLU_CARD_OFF.get(cc, ()))
    if _GLU_CARD_OFF_C and "glu_proj" in _ON:
        notes.append(
            "glu_proj: using the original code for channel counts %s on compute capability %s, where the custom "
            "kernel does not match it exactly" % (sorted(_GLU_CARD_OFF_C), cc)
        )
    _TRANS_PROV.update(mod=None, cc=cc, stack=None, refused=None)
    _TRANS_PROV["sel"].clear()
    if "transition" in _ON:
        try:
            from opt_core.kernels import transition as TPt

            assert callable(TPt.transition) and callable(TPt.pack) and callable(TPt.select) and TPt.STOCK_ROWS
            _TRANS_PROV["mod"] = TPt
            try:
                _TRANS_PROV["stack"] = TPt.stack_word()
            except Exception:  # noqa: BLE001
                _TRANS_PROV["stack"] = None
            word_t = _TIER["word"]
            cells_t = []
            for c_, h_, fam_ in ((128, 512, "pair"), (64, 256, "rows"), (64, 128, "rows"), (384, 1536, "single")):
                per = []
                for n_ in (448, 832, 1216):
                    try:
                        ts = TPt.select(
                            word_t,
                            c=c_,
                            hidden=h_,
                            n_tokens=n_,
                            dtype="bf16",
                            family=fam_,
                            residual=("resid_fold" in _ON and c_ != 384),
                            cc=cc,
                            stack=_TRANS_PROV["stack"],
                        )
                        per.append("%d:%s" % (n_, ("stock(%s)" % ts.row) if ts.row in TPt.STOCK_ROWS else ts.row))
                    except TPt.Refusal as r:
                        per.append("%d:REFUSED(%s)" % (n_, str(r.kind).split(":")[0]))
                        _TRANS_PROV["refused"] = "%s:%s" % (word_t, r.kind)
                cells_t.append("c%dx%d %s" % (c_, h_ // c_, " ".join(per)))
            notes.append(
                "transition: kernels for mode %s on compute capability %s, by shape and input size: %s [%s]. "
                "The original code runs where it is faster (stock) or no kernel is available (REFUSED)."
                % (word_t, cc, "; ".join(cells_t), _TRANS_PROV["stack"])
            )
        except Exception as e:  # noqa: BLE001
            _TRANS_PROV["mod"] = None
            notes.append(
                "transition: opt_core.kernels.transition is unavailable (%r). Using the original code instead." % (e,)
            )
    _ARCH["transition_word"] = _TIER["word"] if "transition" in _ON else None
    _ARCH["transition_row"] = (
        ("provider" if _TRANS_PROV["mod"] is not None else "stock") if "transition" in _ON else None
    )
    _ARCH["transition_refused"] = _TRANS_PROV["refused"]
    _ARCH["transition_stack"] = _TRANS_PROV["stack"]
    _TRIATTN_EPI.clear()
    if "attn_epi" not in _ON:
        pass
    else:
        try:
            from fpf_triatt_epi.epilogue import triatt_epilogue
            from opt_core.attn import pair_fused as PF

            assert callable(triatt_epilogue)
            d = PF.lookup_cell("fpf", "epilogue", (128, 4, 32), torch.device("cuda"), variant="v2")
            if d.row is not None and d.served_by not in ("safe", "default"):
                _TRIATTN_EPI[(128, 4, 32)] = dict(d.row["cfg"])
                notes.append(
                    "triattn: fused output kernel on compute capability %s: fpf_triatt_epi %s %s"
                    % (cc, d.row.get("variant"), d.row["cfg"])
                )
            else:
                notes.append(
                    "triattn: fpf_triatt_epi has no tuned settings for shape (128, 4, 32) on compute capability %s "
                    "(%s). Using unfused operations instead." % (cc, d.reason if d.row is None else d.word())
                )
        except Exception as e:
            notes.append("triattn: fpf_triatt_epi is unavailable (%r). Using unfused operations instead." % (e,))
    for n in notes:
        _log("arch %s: %s" % (cc, n))


def arch_info():
    return dict(_ARCH)


def enable(levers=LEVERS):
    """Enable the given optimizations, replacing the current set, and return the active set."""
    if isinstance(levers, str):
        levers = LEVERS if levers == "all" else [p for p in levers.replace(",", "+").split("+") if p]
    bad = [l for l in levers if l not in LEVERS]
    if bad:
        raise ValueError("unknown optimizations %s; available: %s" % (bad, LEVERS))
    _ON.clear()
    _ON.update(levers)
    _install()
    try:
        _apply_arch_cells()
    except Exception as e:
        _log("could not choose kernel settings for this GPU (%r). Using the defaults." % (e,))
    return sorted(_ON)


def disable():
    _ON.clear()
    if _ORIG:
        _install()
    clear_caches()
    return []


def active():
    return sorted(_ON)
