"""Install FlashPairformer kernels into RoseTTAFold3 without editing its files or weights.

The default TriMul kernel needs d_pair == d_hidden == 128 on CUDA. Unsupported calls fall back
to upstream.

In mode `fast`, the default TriMul kernel is fpf_trimul_v4.generic, which has the same numerics
class as the cuEq fused TriMul: bf16 tensor-core GEMMs / fp32 accumulate / fp32 LN stats+gating. Its
output is not bitwise identical to upstream's. Mode `stock` runs the original forward.
"""

import os, time, torch
import numpy as np
from opt_core.lost import from_a_signal
from opt_core.oom import is_oom
from opt_core.report import print_status

MODE = "stock"
COUNTS = {"served": 0, "fallback": {}, "errors": 0, "first": None}
_FAILED = set()  # Each kind of call that has raised, since trying it every time can be very slow.
_ORIG = {}
TRIMUL_PAD = 16  # Token rows are padded to a multiple of this.


def _count_fb(reason):
    COUNTS["fallback"][reason] = COUNTS["fallback"].get(reason, 0) + 1


def _weights_fast(m):
    from fpf_trimul_v4 import generic as G

    D = m.d_hidden
    return G.pack_weights(
        ln_in_w=m.norm_in.weight.detach(),
        ln_in_b=m.norm_in.bias.detach(),
        w_ag=m.g_in.weight.detach()[:D],
        w_ap=m.p_in.weight.detach()[:D],
        w_bg=m.g_in.weight.detach()[D:],
        w_bp=m.p_in.weight.detach()[D:],
        ln_out_w=m.norm_out.weight.detach(),
        ln_out_b=m.norm_out.bias.detach(),
        w_o=m.p_out.weight.detach(),
        w_og=m.g_out.weight.detach(),
        cache_owner=m,
        cache_key="rf3_fast",
    )


def _fast_forward(self, pair):
    from foundry import SHOULD_USE_CUEQUIVARIANCE
    from fpf_trimul_v4 import generic as G
    import fpf_rf3_trimul_rows as TR

    if not (self.use_cuequivariance and SHOULD_USE_CUEQUIVARIANCE):
        _count_fb("vanilla-path-not-served")
        return _ORIG["forward"](self, pair)
    word = TR.STATE["fast"]["word"]
    today = word == TR.DEFAULT_WORD["fast"]
    if today and (self.d_pair != 128 or self.d_hidden != 128):
        _count_fb("c=%d/d=%d" % (self.d_pair, self.d_hidden))
        return _ORIG["forward"](self, pair)
    key = "trimul", pair.shape, pair.dtype, self.direction, getattr(self, "_fpf_res", False)
    if key in _FAILED:
        COUNTS["errors"] += 1
        return _ORIG["forward"](self, pair)
    x = pair
    if torch.is_autocast_enabled():
        x = x.to(dtype=torch.get_autocast_dtype(x.device.type))
    if today:
        w = _weights_fast(self)
        ok, why = G.supported(x, None, weights=w)
        if not ok:
            _count_fb(str(why))
            return _ORIG["forward"](self, pair)
    try:
        _res = bool(getattr(self, "_fpf_res", False)) and x.dtype == torch.bfloat16
        if today:
            out = G.trimul(x, None, direction=self.direction, weights=w, residual=_res, pad=TRIMUL_PAD)
            TR.note_default(self, x)
        else:
            out = TR.serve_fast(self, x, residual=_res, pad=TRIMUL_PAD)
        self._fpf_res_done = _res
    except TR.Declined as d:
        _count_fb(d.word)
        return _ORIG["forward"](self, pair)
    except Exception as e:  # Fall back to upstream on kernel errors, but let out-of-memory errors propagate.
        if is_oom(e) or from_a_signal(e):
            raise
        _FAILED.add(key)
        COUNTS["errors"] += 1
        if COUNTS["errors"] == 1:
            print(
                "[fpf_rf3] KERNEL ERROR (fast): falling back to the original TriangleMultiplication at this size:",
                repr(e)[:300],
                flush=True,
            )
        return _ORIG["forward"](self, pair)
    COUNTS["served"] += 1
    if COUNTS["first"] is None:
        COUNTS["first"] = {
            "mode": "fast",
            "N": int(x.shape[-2]),
            "dtype_in": str(x.dtype),
            "w_dtype": str(self.p_in.weight.dtype),
            "dir": self.direction,
            "autocast": torch.is_autocast_enabled(),
            "out_dtype": str(out.dtype),
            "word": word,
        }
        print_status(f"[fpf_rf3] FIRST CALL {COUNTS['first']}")
    return out


def enable(mode="fast"):
    """Patch TriangleMultiplication.forward to use the fast kernels, or restore upstream's."""
    global MODE
    import rf3.model.layers.attention as A

    if "forward" not in _ORIG:
        _ORIG["forward"] = A.TriangleMultiplication.forward
    if mode == "stock":
        A.TriangleMultiplication.forward = _ORIG["forward"]
    elif mode == "fast":
        A.TriangleMultiplication.forward = _fast_forward
    else:
        raise ValueError(mode)
    MODE = mode
    COUNTS["served"] = 0
    COUNTS["fallback"] = {}
    COUNTS["errors"] = 0
    COUNTS["first"] = None
    return MODE


def disable():
    return enable("stock")


def describe():
    import fpf_rf3_trimul_rows as TR

    return {"mode": MODE, **COUNTS, "word": TR.STATE["fast"]["word"], "rows": TR.census("fast")}


CFG2 = {"triattn": "stock", "transition": "stock", "apb": "stock", "levers": None, "warm": False}
LEVER_SUBS = ("warm",)
COUNTS2 = {"triattn": {}, "transition": {}, "apb": {}}


def _c2(kind, key):
    COUNTS2[kind][key] = COUNTS2[kind].get(key, 0) + 1


def _cache(mod):
    c = getattr(mod, "_fpf_cache", None)
    if c is None:
        c = mod._fpf_cache = {}
    return c


def set_kit_levers(warm=False):
    try:
        import rf3.graph_flags as GF
    except Exception:
        CFG2["levers"] = "unavailable"
        CFG2["warm"] = False
        return False
    GF.CUDAGRAPH_MODE = "1"
    GF.HOIST = True
    GF.GRAPH_SAFE_OPS = True
    CFG2["levers"] = True
    if hasattr(GF, "set_levers"):
        GF.set_levers(warm=bool(warm))
        CFG2["warm"] = bool(warm)
    else:
        CFG2["warm"] = "unavailable" if warm else False
    return True


def _lever_step(lv):
    """Parse an 'L1[.option...]' string and return its options, rejecting unknown ones."""
    step, *subs = lv.split(".")
    if step != "L1":
        raise ValueError("unknown optimization step %r" % step)
    bad = [x for x in subs if x not in LEVER_SUBS]
    if bad:
        raise ValueError("unknown optimization sub-step(s) %r in %r (known: %r)" % (bad, lv, LEVER_SUBS))
    return subs


def _tri_kernel():
    import flash_triattn as FT  # noqa: F401
    import fpf_rf3_triattn as R

    return R.gflash_kernel


def _tri_weights(m):
    c = _cache(m)
    if "tri_glue" not in c:
        dt = torch.bfloat16
        Wcat = torch.cat([m.to_q.weight, m.to_k.weight, m.to_v.weight, m.to_g.weight], 0).detach().to(dt).contiguous()
        nq = m.to_q.weight.shape[0]
        bcat = torch.zeros(Wcat.shape[0], device=Wcat.device, dtype=dt)
        if m.to_g.bias is not None:
            bcat[3 * nq :] = m.to_g.bias.detach().to(dt)
        for lin in (m.to_q, m.to_k, m.to_v):
            assert lin.bias is None
        h = m.to_b.weight.shape[0]
        NOUT = 16 if h <= 16 else 1 << (h - 1).bit_length()
        Wb = torch.zeros((NOUT, m.to_b.weight.shape[1]), device=Wcat.device, dtype=dt)
        Wb[:h] = m.to_b.weight.detach().to(dt)
        assert m.to_b.bias is None
        c["tri_glue"] = dict(
            Wcat=Wcat,
            bcat=bcat,
            nq=nq,
            Wb=Wb,
            h=h,
            lnw=m.norm.weight.detach().float().contiguous(),
            lnb=m.norm.bias.detach().float().contiguous(),
            eps=m.norm.eps,
        )
    return c["tri_glue"]


def _tri_forward_v2(self, pair):
    from foundry import SHOULD_USE_CUEQUIVARIANCE
    from einops import rearrange

    mode = CFG2["triattn"]
    if (
        not (self.use_cuequivariance and SHOULD_USE_CUEQUIVARIANCE)
        or not pair.is_cuda
        or not torch.is_autocast_enabled()
    ):
        _c2("triattn", "fallback:vanilla/no-autocast")
        return _ORIG["tri_forward"](self, pair)
    C = pair.shape[-1]
    if C not in (64, 128) or pair.dim() not in (3, 4):
        _c2("triattn", "fallback:C=%d" % C)
        return _ORIG["tri_forward"](self, pair)
    import lnl_fused as RFU, torch.nn.functional as Fn

    W = _tri_weights(self)
    y16, b16 = RFU.ln_linear(
        pair, W["lnw"], W["lnb"], W["Wb"], eps=W["eps"], write_y=True, transpose=not self.start_node
    )
    bias = b16[..., : W["h"]]  # [b, i, j, h], left untransposed to match upstream.
    qkvg = Fn.linear(y16, W["Wcat"], W["bcat"])  # [b, i, j, 4*nq], transposed for ending node
    nq = W["nq"]
    query = rearrange(qkvg[..., 0:nq], "b i j (h d) -> b i h j d", h=self.h)
    key = rearrange(qkvg[..., nq : 2 * nq], "b i k (h d) -> b i h k d", h=self.h)
    value = rearrange(qkvg[..., 2 * nq : 3 * nq], "b i k (h d) -> b i h k d", h=self.h)
    if y16.dim() == 3:  # unbatched call: add batch dim for the kernel like cuEq does implicitly
        query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
        bias_cueq = rearrange(bias, "i j h -> 1 1 h i j")
    else:
        bias_cueq = rearrange(bias, "b i j h -> b 1 h i j")
    kern = _tri_kernel()
    if ("triattn", pair.shape) in _FAILED:
        query, key, value, bias_cueq = (t.contiguous() for t in (query, key, value, bias_cueq))
    try:
        out = kern(query, key, value, bias=bias_cueq, scale=self.scaling)
    except Exception as e:  # Retry with contiguous inputs, except on out-of-memory, since copying needs more memory.
        if is_oom(e) or from_a_signal(e):
            raise
        _FAILED.add(("triattn", pair.shape))
        _c2("triattn", "kernel-error->contiguous:" + repr(e)[:60])
        out = kern(
            query.contiguous(), key.contiguous(), value.contiguous(), bias=bias_cueq.contiguous(), scale=self.scaling
        )
    if out.is_contiguous() and out.dtype == torch.bfloat16:
        # Fused epilogue: sigmoid(gate) * out, transposed back for the ending node.
        q4 = qkvg if qkvg.dim() == 4 else qkvg.unsqueeze(0)
        y = RFU.gate_transpose(out, q4.contiguous(), 3 * nq, transpose=not self.start_node)
        if y16.dim() == 3:
            y = y[0]
        _c2("triattn", "served:" + mode + "+gatek")
        return self.to_out(y)
    if y16.dim() == 3:
        out = out[0]
        out = rearrange(out, "i h j d -> i j (h d)")
    else:
        out = rearrange(out, "b i h j d -> b i j (h d)")
    gate = torch.sigmoid(qkvg[..., 3 * nq : 4 * nq])
    out = gate * out
    if not self.start_node:
        out = rearrange(out, "b i j d -> b j i d") if out.dim() == 4 else rearrange(out, "i j d -> j i d")
    _c2("triattn", "served:" + mode)
    return self.to_out(out)


TTR_PROVIDER = "opt_core.kernels.transition"
# Supported transition kernels, all CUDA-graph capturable. Others fall back to upstream.
TTR_SERVE_ROWS = ("v2", "v1", "pf", "lnl")
_TTR_MEMO = {}  # (C, HID, I, rows, residual, capturing, family, dtype) -> (kernel or None, counter key)


def _ttr_word():
    """Return the transition mode to request: 'fast' or 'big'."""
    w = str(CFG2.get("fast_word") or "fast")
    return w if w in ("fast", "big") else "fast"


def _ttr_stack(TR, dev):
    try:
        return TR.stack_word(dev)
    except Exception:
        return None


def _transition_forward_v2(self, X):
    mode = CFG2["transition"]
    C = X.shape[-1]
    HID = self.linear_1.weight.shape[0]
    if not X.is_cuda or not torch.is_autocast_enabled():
        _c2("transition", "fallback:cpu/no-autocast")
        return _ORIG["tr_forward"](self, X)
    if mode == "triton":
        import sys as _sys

        TR = _sys.modules.get(TTR_PROVIDER) or __import__(TTR_PROVIDER, fromlist=["transition"])
        c = _cache(self)
        W = c.get("tr_W")
        if W is None:
            # Fall back if any linear layer has a bias, which pack() does not take.
            for lin in (self.linear_1, self.linear_2, self.linear_3):
                if getattr(lin, "bias", None) is not None:
                    _c2("transition", "fallback:C=%d,HID=%d" % (C, HID))
                    return _ORIG["tr_forward"](self, X)
            W = TR.pack(
                w_o=self.linear_3.weight,
                w_a=self.linear_1.weight,
                w_b=self.linear_2.weight,
                ln_w=self.layer_norm_1.weight,
                ln_b=self.layer_norm_1.bias,
                eps=self.layer_norm_1.eps,
            )
            if _ttr_word() != "big":  # Caching costs memory, which `big` mode is meant to save.
                c["tr_W"] = W
            if "tr_stack" not in c:
                c["tr_stack"] = _ttr_stack(TR, X.device)
        stack = c["tr_stack"]
        _res = bool(getattr(self, "_fpf_res", False)) and X.dtype == torch.bfloat16
        # Dim -2 is the token count in the pair, MSA and single representations.
        I = int(X.shape[-2]) if X.dim() >= 2 else 1
        rows = X.numel() // C
        capturing = bool(torch.cuda.is_current_stream_capturing())
        # Detect the single representation from the input shape and layer sizes.
        _sq = X.dim() >= 3 and X.shape[-3] == X.shape[-2]
        fam = "single" if (not _sq and TR.cell_word(int(C), int(HID), "single") is not None) else "pair"
        memo = (int(C), int(HID), I, int(rows), _res, capturing, fam, X.dtype)
        hit = _TTR_MEMO.get(memo)
        if hit is None:
            try:
                sel = TR.select(_ttr_word(), c=int(C), hidden=int(HID), n_tokens=I, dtype="bf16", direction="fwd", timing="eager", family=fam,
                                residual=_res, cc=None, device=X.device, stack=stack, capture=capturing, rows_count=int(rows), ln_given=False)
                if sel.row in TR.STOCK_ROWS:
                    hit = (None, "fallback:C=%d,HID=%d" % (C, HID))
                elif sel.row not in TTR_SERVE_ROWS or (capturing and "warm_before_capture" in (sel.words or ())):
                    hit = (None, "fallback:C=%d,HID=%d:row=%s" % (C, HID, sel.row))
                else:
                    hit = (sel.row, "served:%s:C=%d" % (sel.row, C))
            except TR.Refusal as e:
                kind = str(e).split(" ")[0].replace(",", ";").replace("=", "~")[:72]
                hit = (
                    None,
                    ("fallback:N<=%d:%s" % (I, kind))
                    if ("below" in kind or "no_cell" in kind and I <= 256)
                    else ("fallback:C=%d,HID=%d:%s" % (C, HID, kind)),
                )
            _TTR_MEMO[memo] = hit
        row, word = hit
        if row is None:
            _c2("transition", word)
            return _ORIG["tr_forward"](self, X)
        try:
            out, sel = TR.transition(X, W, word=_ttr_word(), residual=_res, n_tokens=I, family=fam, stack=stack, capture=capturing)
        except TR.Refusal as e:
            word = "fallback:C=%d,HID=%d:%s" % (C, HID, str(e).split(" ")[0][:72])
            if ":build_failed:" in word or ":import:" in word:
                _TTR_MEMO[memo] = None, word
            _c2("transition", word)
            return _ORIG["tr_forward"](self, X)
        _c2("transition", word + ("+res" if _res else ""))
        self._fpf_res_done = _res
        return out
    return _ORIG["tr_forward"](self, X)


def _sqrt_c(m, Q):
    c = _cache(m)
    k = ("sqrt_c", Q.device, Q.dtype)
    if k not in c:
        # Compute with upstream's ops so the cached value is the same.
        c[k] = torch.sqrt(torch.tensor(m.c).to(Q.device, Q.dtype))
    return c[k]


def _apb_forward_v2(self, A_I, S_I, Z_II, Beta_II=None):
    mode = CFG2["apb"]
    if self.use_deepspeed_evo or not Z_II.is_cuda or not torch.is_autocast_enabled() or S_I is not None:
        _c2("apb", "fallback")
        return _ORIG["apb_forward"](self, A_I, S_I, Z_II, Beta_II)
    C = Z_II.shape[-1]
    if mode == "triton":
        if C not in (64, 128) or self.n_head not in (4, 8, 16, 32) or Z_II.dim() not in (3, 4):
            _c2("apb", "fallback:C=%d,h=%d" % (C, self.n_head))
            return _ORIG["apb_forward"](self, A_I, S_I, Z_II, Beta_II)
        import lnl_fused as RFU

        c = _cache(self)
        if "apb_w" not in c:
            h = self.n_head
            NOUT = 16 if h <= 16 else 32
            Wb = torch.zeros((NOUT, C), device=Z_II.device, dtype=torch.bfloat16)
            Wb[:h] = self.to_b.weight.detach().to(torch.bfloat16)
            c["apb_w"] = (
                self.ln_0.weight.detach().float().contiguous(),
                self.ln_0.bias.detach().float().contiguous(),
                Wb,
                self.ln_0.eps,
            )
        ln0w, ln0b, Wb, eps0 = c["apb_w"]
        # The rest is upstream's code with the B_IIH line replaced, and in some modes the attention too.
        A_I = self.ln_1(A_I)
        if self.force_bfloat16 and A_I.device.type != "mps":
            A_I = A_I.to(torch.bfloat16)
        Q_IH = self.to_q(A_I)
        K_IH = self.to_k(A_I)
        V_IH = self.to_v(A_I)
        _, b16 = RFU.ln_linear(Z_II, ln0w, ln0b, Wb, eps=eps0, write_y=False)
        import fpf_rf3_apb_rows as APBR

        core = APBR.core_word()
        if core is None:
            B_IIH = b16[..., : self.n_head] + Beta_II[..., None]
        G_IH = self.to_g(A_I)
        if core is not None:
            A_f = APBR.serve_core(self, Q_IH, K_IH, V_IH, b16, Beta_II, G_IH)
            if A_f is not None:
                _c2("apb", "served:triton+" + core)
                return self.to_a(A_f)
            B_IIH = b16[..., : self.n_head] + Beta_II[..., None]
        Q_IH = Q_IH / _sqrt_c(self, Q_IH)
        A_IIH = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q_IH, K_IH) + B_IIH, dim=-2)
        A_I = torch.einsum("...ijh,...jhc->...ihc", A_IIH, V_IH)
        A_I = G_IH * A_I
        A_I = A_I.flatten(start_dim=-2)
        _c2("apb", "served:triton")
        return self.to_a(A_I)
    if mode == "safe":  # Upstream ops with sqrt(c) cached, so the call is CUDA-graph capturable.
        A_I = self.ln_1(A_I)
        if self.force_bfloat16 and A_I.device.type != "mps":
            A_I = A_I.to(torch.bfloat16)
        Q_IH = self.to_q(A_I)
        K_IH = self.to_k(A_I)
        V_IH = self.to_v(A_I)
        B_IIH = self.to_b(self.ln_0(Z_II)) + Beta_II[..., None]
        G_IH = self.to_g(A_I)
        Q_IH = Q_IH / _sqrt_c(self, Q_IH)
        A_IIH = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q_IH, K_IH) + B_IIH, dim=-2)
        A_I = torch.einsum("...ijh,...jhc->...ihc", A_IIH, V_IH)
        A_I = G_IH * A_I
        A_I = A_I.flatten(start_dim=-2)
        _c2("apb", "served:safe")
        return self.to_a(A_I)
    return _ORIG["apb_forward"](self, A_I, S_I, Z_II, Beta_II)


def enable_v2(triattn=None, transition=None, apb=None):
    """Set modes for the components that are not None, then install or remove the patches."""
    import rf3.model.layers.attention as A, rf3.model.layers.layer_utils as LU, rf3.model.layers.pairformer_layers as PL

    if "tri_forward" not in _ORIG:
        _ORIG["tri_forward"] = A.TriangleAttention.forward
        _ORIG["tr_forward"] = LU.Transition.forward
        _ORIG["apb_forward"] = PL.AttentionPairBiasPairformerDeepspeed.forward
    if triattn is not None:
        CFG2["triattn"] = triattn
    if transition is not None:
        CFG2["transition"] = transition
    if apb is not None:
        CFG2["apb"] = apb
    A.TriangleAttention.forward = _ORIG["tri_forward"] if CFG2["triattn"] == "stock" else _tri_forward_v2
    LU.Transition.forward = _ORIG["tr_forward"] if CFG2["transition"] == "stock" else _transition_forward_v2
    PL.AttentionPairBiasPairformerDeepspeed.forward = (
        _ORIG["apb_forward"] if CFG2["apb"] == "stock" else _apb_forward_v2
    )
    for k in COUNTS2:
        COUNTS2[k] = {}
    return dict(CFG2)


def describe_v2():
    return {"cfg": dict(CFG2), "counts": {k: dict(v) for k, v in COUNTS2.items()}}


def apply_arm(arm):
    """Parse and apply a configuration string such as 'fast+gflash+ttr+apb@L1'."""
    lever = None
    subs = []
    if "@" in arm:
        arm, lv = arm.split("@", 1)
        subs = _lever_step(lv)
        lever = True
    parts = [p for p in arm.split("+") if p]
    trimul = "stock"
    tri = "stock"
    tr = "stock"
    apb = "stock"
    for p in parts:
        if p in ("stock", "fast"):
            trimul = p
        elif p == "gflash":
            tri = p
        elif p == "ttr":
            tr = "triton"
        elif p == "apb":
            apb = "triton"
        elif p == "sapb":
            apb = "safe"
        else:
            raise ValueError("unknown configuration component %r" % p)
    enable(trimul)
    enable_v2(triattn=tri, transition=tr, apb=apb)
    if lever is not None:
        set_kit_levers(warm="warm" in subs)
    else:
        CFG2["warm"] = False
    return {
        "trimul": trimul,
        "triattn": tri,
        "transition": tr,
        "apb": apb,
        "levers": CFG2["levers"],
        "warm": CFG2["warm"],
    }


# CUDA-graph capture of the pairformer stack, keyed by shape and configuration.
# The template embedder and MSA module stay eager.
TG = {"on": False, "graphs": {}, "captures": [], "replays": 0, "fallbacks": {}}
TG_RETRIES = 2  # Failed captures per shape before that shape stays eager.
# Eager warm-up passes before capture.
# Keep at 2 or more, since some kernels do lazy setup on their second call.
TG_WARMUP = 3
SKIPS = None  # Set by rosettafold3_opt.changes. It tells whether a layer must now run upstream's code.


def _block_forward_graphsafe(block, S_I, Z_II, beta):
    Z_II = Z_II + block.drop_row(block.maybe_make_batched(block.tri_mul_outgoing)(Z_II))
    Z_II = Z_II + block.drop_row(block.maybe_make_batched(block.tri_mul_incoming)(Z_II))
    Z_II = Z_II + block.drop_row(block.maybe_make_batched(block.tri_attn_start)(Z_II))
    Z_II = Z_II + block.drop_col(block.maybe_make_batched(block.tri_attn_end)(Z_II))
    Z_II = Z_II + block.z_transition(Z_II)
    if S_I is not None:
        S_I = S_I + block.attention_pair_bias(S_I, None, Z_II, Beta_II=beta)
        S_I = S_I + block.s_transition(S_I)
    return S_I, Z_II


def _stack_eager(rec, S_I, Z_II, beta):
    # Disable the autocast cache, since captured graphs outlive the cached weight casts.
    with torch.autocast("cuda", enabled=torch.is_autocast_enabled(), cache_enabled=False):
        for block in rec.pairformer_stack:
            S_I, Z_II = _block_forward_graphsafe(block, S_I, Z_II, beta)
    return S_I, Z_II


def _recycler_forward_tg(self, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II):
    Z_II = Z_init_II + self.process_zh(Z_II)
    Z_II = Z_II + self.template_embedder(f, Z_II)
    Z_II = self.msa_module(f, Z_II, S_inputs_I)
    S_I = S_init_I + self.process_sh(S_I)
    if not TG["on"] or torch.is_grad_enabled() or not Z_II.is_cuda or SKIPS and SKIPS(self):
        TG["fallbacks"]["grad_or_off"] = TG["fallbacks"].get("grad_or_off", 0) + 1
        for block in self.pairformer_stack:
            S_I, Z_II = block(S_I, Z_II)
        return S_I, Z_II
    key = (
        tuple(S_I.shape), tuple(Z_II.shape), S_I.dtype, Z_II.dtype, MODE, CFG2["triattn"], CFG2["transition"],
        CFG2["apb"], torch.is_autocast_enabled(), bool(globals().get("RES", {}).get("on")),
        bool(globals().get("DATTN", {}).get("on")), id(self.pairformer_stack),
    )
    ent = TG["graphs"].get(key)
    if ent is None and TG.setdefault("failed", {}).get(key, 0) >= TG_RETRIES:
        TG["fallbacks"]["shape_gave_up"] = TG["fallbacks"].get("shape_gave_up", 0) + 1
        for block in self.pairformer_stack:
            S_I, Z_II = block(S_I, Z_II)
        return S_I, Z_II
    if ent is None:
        # Bound graph-pool memory by evicting the least recently used graph.
        if len(TG["graphs"]) >= int(os.environ.get("FPF_RF3_TG_MAX", "6")):
            lru = min(TG["graphs"].items(), key=lambda kv: kv[1].get("last", 0.0))[0]
            del TG["graphs"][lru]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            TG["fallbacks"]["evictions"] = TG["fallbacks"].get("evictions", 0) + 1
        t0 = time.perf_counter()
        beta = torch.zeros(1, device=Z_II.device)
        sS = S_I.clone()
        sZ = Z_II.clone()
        for _ in range(TG_WARMUP):  # Warm up on the current stream to avoid keeping an extra cuBLAS workspace.
            _stack_eager(self, sS, sZ, beta)
        torch.cuda.synchronize()
        # Capture and discard a dummy graph so that `g` allocates its own cuBLAS workspace, which lives as long as `g`.
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            beta.zero_()
        g, stream = torch.cuda.CUDAGraph(), torch.cuda.current_stream()
        try:
            with torch.cuda.graph(g):
                oS, oZ = _stack_eager(self, sS, sZ, beta)
            torch.cuda.synchronize()
        except Exception as e:
            torch.cuda.set_stream(stream)  # A failed capture can leave its own stream current.
            _FAILED.clear()  # It can also make a sound kernel raise.
            if is_oom(e) or from_a_signal(e):
                raise
            TG["failed"][key] = TG["failed"].get(key, 0) + 1
            print(
                "[fpf_rf3 tg] CAPTURE FAILED for I=%d (attempt %d), running this call without CUDA graphs: %s"
                % (Z_II.shape[-2], TG["failed"][key], repr(e)[:300]),
                flush=True,
            )
            TG["fallbacks"]["capture_failed"] = TG["fallbacks"].get("capture_failed", 0) + 1
            try:
                del g
            except Exception:
                pass
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            for block in self.pairformer_stack:
                S_I, Z_II = block(S_I, Z_II)
            return S_I, Z_II
        # Hold a reference to the pairformer stack, since the key uses its id.
        ent = dict(g=g, sS=sS, sZ=sZ, oS=oS, oZ=oZ, beta=beta, rec=self.pairformer_stack)
        TG["graphs"][key] = ent
        TG["captures"].append({"I": int(Z_II.shape[-2]), "capture_s": time.perf_counter() - t0, "key": str(key[4:8])})
        print_status(
            "[fpf_rf3 tg] captured pairformer stack for I=%d in %.2f s (configuration %s)"
            % (Z_II.shape[-2], time.perf_counter() - t0, str(key[4:8]))
        )
    ent["sS"].copy_(S_I)
    ent["sZ"].copy_(Z_II)
    ent["last"] = time.perf_counter()
    ent["g"].replay()
    TG["replays"] += 1
    return ent["oS"].clone(), ent["oZ"].clone()


def enable_trunk_graph(on):
    import rf3.model.RF3_structure as RS

    if "rec_forward" not in _ORIG:
        _ORIG["rec_forward"] = RS.Recycler.forward
    TG["on"] = bool(on)
    RS.Recycler.forward = _recycler_forward_tg if on else _ORIG["rec_forward"]
    if not on:
        TG["graphs"].clear()
    return TG["on"]


def describe_tg():
    return {
        "on": TG["on"],
        "n_graphs": len(TG["graphs"]),
        "captures": TG["captures"][-6:],
        "replays": TG["replays"],
        "fallbacks": dict(TG["fallbacks"]),
    }


_apply_arm_base = apply_arm


def apply_arm(arm):  # noqa: F811
    parts = arm.split("@")[0].split("+")
    tg = "tg" in parts
    arm2 = "+".join(p for p in parts if p != "tg") + (("@" + arm.split("@")[1]) if "@" in arm else "")
    if not arm2.split("@")[0]:
        arm2 = "stock" + arm2
    cfg = _apply_arm_base(arm2)
    enable_trunk_graph(tg)
    cfg["trunk_graph"] = tg
    return cfg


_describe_base = describe_v2


def describe_v2():  # noqa: F811
    d = _describe_base()
    d["trunk_graph"] = describe_tg()
    d["cfg"]["trunk_graph"] = TG["on"]
    return d


# Upstream's diffusion-transformer attention code, replaced by one fused SDPA call. SDPA results are
# not bit-identical to upstream's.
_DATTN_BLOCK = '''            Q_IH = Q_IH / np.sqrt(self.c)
            A_IIH = torch.softmax(
                torch.einsum("...ihd,...jhd->...ijh", Q_IH, K_IH) + B_IIH, dim=-2
            )  # softmax over j
            ## G_IH: [B, I, H, C]
            ## A_IIH: [B, I, I, H]
            ## V_IH: [B, I, H, C]
            A_I = torch.einsum("...ijh,...jhc->...ihc", A_IIH, V_IH)
            A_I = G_IH * A_I  # [B, I, H, C]
            A_I = A_I.flatten(start_dim=-2)  # [B, I, Ca]
'''
_DATTN_NEW = '''            A_I = _fpf_dattn(Q_IH, K_IH, V_IH, B_IIH, G_IH, self.c)  # [fpf_rf3 dattn] fused SDPA with pair bias
'''
DATTN = {"on": False, "calls": 0, "fallback": 0}
DATTN_MIN_I = 400  # Below this token count, the fused kernel is not faster.


def _fpf_dattn(Q, K, V, B, G, c):
    import math

    Fn = torch.nn.functional
    if Q.shape[-3] < DATTN_MIN_I:  # Use upstream's math, which gives bit-identical results.
        Qs = Q / np.sqrt(c)
        A_IIH = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Qs, K) + B, dim=-2)
        A_I = torch.einsum("...ijh,...jhc->...ihc", A_IIH, V)
        DATTN["fallback"] += 1
        return (G * A_I).flatten(start_dim=-2)
    # [..., H, I, D] views of [..., I, H, D]
    q = Q.transpose(-3, -2)
    k = K.transpose(-3, -2)
    v = V.transpose(-3, -2)
    m = B.transpose(-1, -3).transpose(-1, -2)  # [..., H, I, J] view of [..., I, J, H]
    squeeze = False
    if q.dim() == 3:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        squeeze = True
    while m.dim() < q.dim():
        m = m.unsqueeze(0)
    if m.dtype != q.dtype:
        m = m.to(q.dtype)
    o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=1.0 / math.sqrt(c))
    if squeeze:
        o = o[0]
    o = o.transpose(-3, -2)
    DATTN["calls"] += 1
    return (G * o).flatten(start_dim=-2)


def enable_dattn(on):
    import inspect, textwrap
    import rf3.model.layers.af3_diffusion_transformer as DT
    from foundry.training.checkpoint import activation_checkpointing

    cls = DT.AttentionPairBiasDiffusion
    if "dattn_forward" not in _ORIG:
        _ORIG["dattn_forward"] = cls.forward
    if not on:
        cls.forward = _ORIG["dattn_forward"]
        DATTN["on"] = False
        return False
    if "dattn_new" not in _ORIG:
        f = _ORIG["dattn_forward"]
        inner = getattr(f, "__wrapped__", None)
        if inner is None and getattr(f, "__closure__", None):
            for cell in f.__closure__:
                try:
                    if inspect.isfunction(cell.cell_contents) and cell.cell_contents.__name__ == "forward":
                        inner = cell.cell_contents
                        break
                except ValueError:
                    pass
        inner = inner or f
        src = textwrap.dedent(inspect.getsource(inner))
        src = "\n".join(l for l in src.splitlines() if not l.strip().startswith("@"))
        blk = textwrap.dedent(_DATTN_BLOCK)
        new = textwrap.dedent(_DATTN_NEW)
        # In the dedented function source, the attention block is indented by 8 spaces.
        blk8 = "\n".join(("        " + l if l else l) for l in blk.splitlines()) + "\n"
        new8 = "\n".join(("        " + l if l else l) for l in new.splitlines()) + "\n"
        if blk8 not in src:
            raise RuntimeError(
                "dattn: attention block text not found in %s.forward source (file %s)"
                % (cls.__name__, inspect.getsourcefile(inner))
            )
        src = src.replace(blk8, new8)
        ns = dict(DT.__dict__)
        ns["_fpf_dattn"] = _fpf_dattn
        exec(compile(src, "<fpf_rf3_dattn:%s>" % inspect.getsourcefile(inner), "exec"), ns)
        _ORIG["dattn_new"] = activation_checkpointing(ns["forward"])
    cls.forward = _ORIG["dattn_new"]
    DATTN["on"] = True
    return True


_apply_arm_with_tg = apply_arm


def apply_arm(arm):  # noqa: F811
    parts = arm.split("@")[0].split("+")
    da = "dattn" in parts
    arm2 = "+".join(p for p in parts if p != "dattn") + (("@" + arm.split("@")[1]) if "@" in arm else "")
    if not arm2.split("@")[0]:
        arm2 = "stock" + arm2
    cfg = _apply_arm_with_tg(arm2)
    enable_dattn(da)
    cfg["dattn"] = da
    return cfg


_describe_with_tg = describe_v2


def describe_v2():  # noqa: F811
    d = _describe_with_tg()
    d["dattn"] = dict(DATTN)
    d["cfg"]["dattn"] = DATTN["on"]
    return d


# Fused residual adds: the trimul and transition kernels write Z + update directly. Inference only,
# since dropout must be a no-op.
# The kernels use the same add semantics as torch (fp32 add of bf16 operands -> bf16).
RES = {"on": False, "fused": 0, "unfused": 0}


def _residual_call(m, Z, batched):
    m._fpf_res = True
    m._fpf_res_done = False
    try:
        out = batched(m)(Z) if batched is not None else m(Z)
    finally:
        m._fpf_res = False
    if getattr(m, "_fpf_res_done", False):
        RES["fused"] += 1
        return out
    RES["unfused"] += 1
    return Z + out


def _pf_block_forward_res(self, S_I, Z_II, beta=None):
    assert not self.training, "fused residual path is inference-only (dropout must be a no-op)"
    mb = self.maybe_make_batched
    Z_II = _residual_call(self.tri_mul_outgoing, Z_II, mb)
    Z_II = _residual_call(self.tri_mul_incoming, Z_II, mb)
    Z_II = Z_II + mb(self.tri_attn_start)(Z_II)
    Z_II = Z_II + mb(self.tri_attn_end)(Z_II)
    Z_II = _residual_call(self.z_transition, Z_II, None)
    if S_I is not None:
        if beta is None:
            c = _cache(self)
            k = ("beta", Z_II.device)
            if k not in c:
                c[k] = torch.tensor([0.0], device=Z_II.device)
            beta = c[k]
        S_I = S_I + self.attention_pair_bias(S_I, None, Z_II, Beta_II=beta)
        S_I = S_I + self.s_transition(S_I)
    return S_I, Z_II


def enable_res(on):
    import rf3.model.layers.pairformer_layers as PL

    if "pf_forward" not in _ORIG:
        _ORIG["pf_forward"] = PL.PairformerBlock.forward
    RES["on"] = bool(on)
    RES["fused"] = 0
    RES["unfused"] = 0
    PL.PairformerBlock.forward = _pf_block_forward_res if on else _ORIG["pf_forward"]
    return RES["on"]


_block_forward_graphsafe_base = _block_forward_graphsafe


def _block_forward_graphsafe(block, S_I, Z_II, beta):  # noqa: F811
    if RES["on"]:
        return _pf_block_forward_res(block, S_I, Z_II, beta)
    return _block_forward_graphsafe_base(block, S_I, Z_II, beta)


_apply_arm_with_dattn = apply_arm


def apply_arm(arm):  # noqa: F811
    parts = arm.split("@")[0].split("+")
    rs = "res" in parts
    arm2 = "+".join(p for p in parts if p != "res") + (("@" + arm.split("@")[1]) if "@" in arm else "")
    if not arm2.split("@")[0]:
        arm2 = "stock" + arm2
    enable_res(False)
    cfg = _apply_arm_with_dattn(arm2)
    enable_res(rs)
    cfg["res"] = rs
    return cfg


_describe_with_dattn = describe_v2


def describe_v2():  # noqa: F811
    d = _describe_with_dattn()
    d["res"] = dict(RES)
    d["cfg"]["res"] = RES["on"]
    return d


XATT = {"on": False, "word": None}


def enable_xatt(word=None, on=True):
    import fpf_rf3_triattn as R

    if not on:
        XATT["on"] = R.disable_xatt()
        XATT["word"] = None
        return False
    XATT["word"] = R.enable_xatt(word)
    XATT["on"] = True
    R.register_exit_census()
    return True


_apply_arm_with_res = apply_arm


def apply_arm(arm):  # noqa: F811
    import fpf_rf3_triattn as R

    arm2, words = R.strip_components(arm)
    enable_xatt(on=False)
    cfg = _apply_arm_with_res(arm2)
    gw = R.set_gflash_word(words["gflash"])
    R.STATE["gflash"]["on"] = CFG2["triattn"] == "gflash"
    if CFG2["triattn"] == "gflash":
        R.register_exit_census()
    if words["gflash"] is not None and words["gflash"] != R.DEFAULT_WORD["gflash"]:
        cfg["gflash_word"] = gw
    if words["xatt"] is not None:
        enable_xatt(words["xatt"])
        cfg["xatt"] = XATT["word"]
    return cfg


_describe_with_res = describe_v2


def describe_v2():  # noqa: F811
    import fpf_rf3_triattn as R

    d = _describe_with_res()
    c = R.census()
    d["gflash_rows"] = c["gflash"]
    d["xatt"] = dict(c["xatt"], on=XATT["on"])
    if XATT["on"]:
        d["cfg"]["xatt"] = XATT["word"]
    if R.STATE["gflash"]["word"] != R.DEFAULT_WORD["gflash"]:
        d["cfg"]["gflash_word"] = c["gflash"]["word"]
    return d


# With `exact`, `xmul` replaces upstream's cuEquivariance call with native_exact where opt_core's
# table lists it for this GPU (bitwise to the library op). If the table lists no exact kernel,
# upstream's op runs.
XMUL = {"on": False, "word": None}


def enable_xmul(word=None, on=True):
    import fpf_rf3_trimul_rows as TR

    if not on:
        XMUL["on"] = TR.disable_xmul()
        XMUL["word"] = None
        return False
    XMUL["word"] = TR.enable_xmul(word)
    XMUL["on"] = True
    TR.register_exit_census()
    return True


_apply_arm_with_triattn = apply_arm


def apply_arm(arm):  # noqa: F811
    import fpf_rf3_trimul_rows as TR

    arm2, words = TR.strip_components(arm)
    enable_xmul(on=False)
    TR.set_fast_word(words["fast"])
    cfg = _apply_arm_with_triattn(arm2)
    TR.STATE["fast"]["on"] = MODE == "fast"
    if MODE == "fast":
        TR.register_exit_census()
    if words["fast"] is not None and words["fast"] != TR.DEFAULT_WORD["fast"]:
        cfg["fast_word"] = TR.STATE["fast"]["word"]
    if words["xmul"] is not None:
        enable_xmul(words["xmul"])
        cfg["xmul"] = XMUL["word"]
    return cfg


_describe_with_triattn = describe_v2


def describe_v2():  # noqa: F811
    import fpf_rf3_trimul_rows as TR

    d = _describe_with_triattn()
    c = TR.census()
    d["trimul_rows"] = c["fast"]
    d["xmul"] = dict(c["xmul"], on=XMUL["on"])
    if XMUL["on"]:
        d["cfg"]["xmul"] = XMUL["word"]
    if c["fast"]["word"] != TR.DEFAULT_WORD["fast"]:
        d["cfg"]["fast_word"] = c["fast"]["word"]
    return d


# Fused kernels for the MSA outer product mean and pair-weighted averaging.
MSA = {"on": False, "units": (), "word": None, "card": {}, "exact": False}


def enable_msa(word=None, on=True):
    import fpf_rf3_msa_rows as MR

    if on:
        MSA["on"] = MR.enable(on=True, word=word or MR.DEFAULT_WORD["msa"])
    else:
        MSA["on"] = MR.enable(MR.UNITS, False)
    MSA["units"] = tuple(MR.STATE["units"])
    MSA["word"] = MR.STATE["word"]
    MSA["card"] = dict(MR.STATE["card"])
    return MSA["on"]


def enable_smsa(on=True):
    import fpf_rf3_msa_rows as MR

    MSA["exact"] = MR.enable_exact(on)
    return MSA["exact"]


_apply_arm_with_xmul = apply_arm


def apply_arm(arm):  # noqa: F811
    import fpf_rf3_msa_rows as MR

    body, sep, lv = arm.partition("@")
    parts = [p for p in body.split("+") if p]
    word = None
    want = False
    exact = False
    keep = []
    for p in parts:
        head, _, sub = p.partition(".")
        if head == "msa":
            want = True
            word = sub or MR.DEFAULT_WORD["msa"]
            if word not in MR.COMPONENT_WORDS["msa"]:
                raise ValueError("configuration %r: unknown msa option %r, expected one of %s" % (arm, word, MR.COMPONENT_WORDS["msa"]))
        elif head == "smsa" and not sub:
            exact = True
        else:
            keep.append(p)
    if exact and want and "pwa" in MR.units_for(word)[0]:
        raise ValueError(
            "configuration %r: 'smsa' cannot be combined with the fast pair-weighted averaging of 'msa'. "
            "Use 'msa.opm+smsa' instead." % arm
        )
    arm2 = "+".join(keep) + (sep + lv if sep else "")
    if not arm2.split("@")[0]:
        arm2 = "stock" + arm2
    if MSA["exact"]:
        enable_smsa(False)
    if MSA["on"]:
        enable_msa(on=False)
    cfg = _apply_arm_with_xmul(arm2)
    if want:
        enable_msa(word, True)
    if exact:
        enable_smsa(True)
    cfg.update(_msa_cfg())
    return cfg


def _msa_cfg():
    return {
        "msa": (MSA["word"] or "units") if MSA["on"] else False,
        "msa_units": list(MSA["units"]) if MSA["on"] else [],
        "msa_aside": dict(MSA["card"].get("aside") or {}) if MSA["on"] else {},
        "smsa": bool(MSA["exact"]),
    }


_describe_with_xmul = describe_v2


def describe_v2():  # noqa: F811
    d = _describe_with_xmul()
    if MSA["on"] or MSA["exact"]:
        import fpf_rf3_msa_rows as MR

        d["msa"] = MR.describe()
    else:
        d["msa"] = {"on": False, "served": 0, "exact": {"on": False, "served": 0}}
    d["smsa"] = dict(d["msa"]["exact"])
    d["cfg"].update(_msa_cfg())
    return d


XLN = {"on": False, "word": None}


def enable_xln(word=None, on=True):
    import fpf_rf3_ln_rows as LR

    if not on:
        XLN["on"] = LR.disable_xln()
        XLN["word"] = None
        return False
    XLN["word"] = LR.enable_xln(word)
    XLN["on"] = True
    LR.register_exit_census()
    return True


_apply_arm_with_msa_rows = apply_arm


def apply_arm(arm):  # noqa: F811
    import fpf_rf3_ln_rows as LR, fpf_rf3_apb_rows as APBR

    arm2, lw = LR.strip_components(arm)
    arm3, aw = APBR.strip_components(arm2)
    enable_xln(on=False)
    APBR.set_apb_word(aw["apb"])
    cfg = _apply_arm_with_msa_rows(arm3)
    APBR.STATE["apb"]["on"] = CFG2["apb"] == "triton"
    if CFG2["apb"] == "triton" and APBR.core_word() is not None:
        APBR.register_exit_census()
        cfg["apb_word"] = APBR.STATE["apb"]["word"]
    if lw["xln"] is not None:
        enable_xln(lw["xln"])
        cfg["xln"] = XLN["word"]
    return cfg


_describe_with_msa_rows = describe_v2


def describe_v2():  # noqa: F811
    import fpf_rf3_ln_rows as LR, fpf_rf3_apb_rows as APBR

    d = _describe_with_msa_rows()
    d["xln"] = dict(LR.census("xln"), on=XLN["on"])
    if XLN["on"]:
        d["cfg"]["xln"] = XLN["word"]
    a = APBR.census("apb")
    d["apb_rows"] = a
    if APBR.core_word() is not None:
        d["cfg"]["apb_word"] = a["word"]
    return d
