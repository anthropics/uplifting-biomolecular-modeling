"""Runtime patches that apply the kit's optimizations to Protenix 1.1.0.

Call bind_model(model), then apply() once per process with an optional TriMul setting followed by
names from `LEVER_NAMES`, e.g. "fast+gflash+ttr".
"""

import os, sys, math, time, json
import torch
import torch.nn.functional as Fn
from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom
from ptx1_failed import unless_failed
import ptx1_templ as _TEMPL

CFG = {
    "trimul": "stock",
    "gblock": False,
    "gflash": False,
    "tricuda": False,
    "triexact": False,
    "xtr": False,
    "ttr": False,
    "sg": False,
    "hoist": False,
    "keep_pool": False,
    "summary_hostidx": False,
    "ditattn": False,
    "ditattnfp16": False,
    "atomattn": False,
    "dit_attn_exact": False,
    "lazy_init": False,
    "template_dedupe": False,
    "tmpl_triatt": False,
    "tmpl_trimul": False,
    "sampler_prep": False,
    "pfattn": False,
    "opm_fused": False,
    "pwa_fused": False,
    "cond_dedupe": False,
    "dit_fused": False,
    "dit_lowp": False,
    "atom_fused": False,
    "atom_attn_exact": False,
    "tmpl_xtr": False,
    "tmpl_pairfused": False,
    "tmpl_trimul_exact": False,
}
LEVER_NAMES = (
    "gblock", "gflash", "tricuda", "triexact", "xtr", "ttr", "sg", "hoist", "keep_pool", "summary_hostidx", "ditattn",
    "ditattnfp16", "atomattn", "dit_attn_exact", "lazy_init", "template_dedupe", "tmpl_triatt", "tmpl_trimul",
    "sampler_prep", "pfattn", "opm_fused", "pwa_fused", "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused",
    "atom_attn_exact", "tmpl_xtr", "tmpl_pairfused", "tmpl_trimul_exact",
)
DIT_ATTN_EXACT_ENV = "PTX_DIT_ATTN_EXACT"
TRIMUL_TIER = {"exact": "exact", "fast": "fast"}  # Maps a TriMul setting to an opt_core TriMul mode.


def kit_mode():
    """Return the kit's active mode (exact, fast or big), or None."""
    st = sys.modules.get("protenix_v1_opt.stack")
    try:
        m = st.status().get("mode") if st is not None else None
    except Exception:
        m = None
    return m if m in ("exact", "fast", "big") else None


TRANSITION_GATE_ROWS = 4096  # Minimum rows for the template transition kernel (`tmpl_xtr`).
# Chunked calls above this many tokens use upstream's forward.
# The fused block does not chunk, so it would need far more memory here.
TRIATTN_CEILING_TOKENS = 2048
GBLOCK_PROLOGUE = "fpf"
GFLASH_PROLOGUE = "lnl"
TRIATTN_GATE_TOKENS = 16  # Upstream skips the cuEquivariance kernel at or below this many tokens.
# Row-count limits for the exact fused pair kernels, outside which calls fall back to upstream.
#
# The exact-class pair levers (gblock: the fused triangle-attention block; xtr: the fused pair
# transition) compute their projections in ONE summation order: the order the stock Linear layers'
# cuBLAS bf16 GEMMs use at every row count on compute capability 9.0, so their outputs equal stock's
# bit for bit there. On a card whose cuBLAS switches one of those GEMM shapes to another summation
# order at some row counts, the lever cannot equal stock at those counts whatever its cells: the
# shared core refuses such a call BY NAME before any launch — opt_core.attn.pair_fused "exact_rows",
# the exact construction's served-row rule per compute capability (on 8.0 a floor per piece and,
# from 2**20 - 32 rows on, the cuBLAS piece-remainder rule — served when 161,424 <= rows mod 2**20
# <= 2**20 - 8,192, the core's table; opt_core.kernels.transition's `exact` tier honours the same
# statement) — and the stock forward answers it, counted `stock:below_min_rows` /
# `stock:above_max_rows`; the LEVER line carries the rule's numbers (`min_rows=<n> max_rows=<n>`,
# row_range_facts()).
#
# Rows are the flattened leading dimensions, so a pair call [B, N, N, C] has B * N * N rows.
#
# A card without an entry in the core's rule has one order at every row count: every supported call
# is served and nothing is printed (9.0).
RANGED_LEVERS = ("gblock", "xtr")
RANGED_PIECES = {"gblock": "prologue", "xtr": "transition"}
BELOW_MIN_ROWS = "stock:below_min_rows"
ABOVE_MAX_ROWS = "stock:above_max_rows"
COUNTS = {}
_ORIG = {}
_CC = {}


def device_cc(dev):
    if dev.type != "cuda":
        return None
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _CC:
        _CC[i] = "%d.%d" % torch.cuda.get_device_capability(i)
    return _CC[i]


def exact_rows_word(lever, x):
    """Return a fallback counter name if the exact kernel can't match upstream at this row count."""
    w = _PF().exact_rows_word(RANGED_PIECES[lever], device_cc(x.device), x.numel() // int(x.shape[-1]))
    return None if w is None else _rows_census_word(w)


def _rows_census_word(w):
    w = str(w)
    return BELOW_MIN_ROWS if "below_min_rows" in w else (ABOVE_MAX_ROWS if "above_max_rows" in w else None)


def row_range_facts():
    """Return row-count limits of the enabled exact-mode optimizations on this GPU."""
    if not torch.cuda.is_available():
        return {}
    cc = device_cc(torch.device("cuda", torch.cuda.current_device()))
    out = {}
    try:
        facts = _PF().exact_rows_facts
    except Exception:
        return {}
    for lever in RANGED_LEVERS:
        f = facts(cc, RANGED_PIECES[lever]) if CFG.get(lever) else None
        if f:
            out[lever] = {
                "cc": f["cc"],
                "min_rows": f["min_rows"],
                "max_rows": f["max_rows"],
                "below": BELOW_MIN_ROWS,
                "above": ABOVE_MAX_ROWS,
                "piece": f["piece"],
                "piece_min": f["piece_min"],
                "piece_top_margin": f["piece_top_margin"],
            }
    return out


def _c(kind, key, n=1):
    d = COUNTS.setdefault(kind, {})
    d[key] = d.get(key, 0) + n


def _cache(mod):
    c = getattr(mod, "_fpf_cache", None)
    if c is None:
        c = mod._fpf_cache = {}
    return c


TRIMUL_CACHE = {}  # Shared cache for opt_core's TriMul kernels.
TRIMUL_SEL = {}
_TRIMUL_STACK = []


def _TM():
    from opt_core.kernels import trimul as T

    return T


def trimul_tier():
    w = TRIMUL_TIER.get(CFG["trimul"])
    return "big" if (w == "fast" and kit_mode() == "big") else w


def _trimul_w10(m):
    """Return the TriMul weights, built once because opt_core caches by tensor identity."""
    c = _cache(m)
    w = c.get("ptx1_w10")
    if w is None:
        w = c["ptx1_w10"] = dict(
            ln_in_w=m.layer_norm_in.weight.detach(),
            ln_in_b=m.layer_norm_in.bias.detach(),
            w_ag=m.linear_a_g.weight.detach(),
            w_ap=m.linear_a_p.weight.detach(),
            w_bg=m.linear_b_g.weight.detach(),
            w_bp=m.linear_b_p.weight.detach(),
            ln_out_w=m.layer_norm_out.weight.detach(),
            ln_out_b=m.layer_norm_out.bias.detach(),
            w_o=m.linear_z.weight.detach(),
            w_og=m.linear_g.weight.detach(),
        )
    return w


def trimul_select(tier, z, N, direction):
    """Return the cached TriMul kernel selection, or a CoreAside if the call is unsupported."""
    T = _TM()
    zs4 = z if z.dim() == 4 else z[None]
    prec, _ = T.call_precision(zs4)
    dt = prec.replace("f32z_", "") if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
    cc = torch.cuda.get_device_capability(z.device)
    key = (tier, cc, prec, int(z.shape[-1]), int(N), direction)
    hit = TRIMUL_SEL.get(key)
    if hit is not None:
        return hit
    if not _TRIMUL_STACK:
        _TRIMUL_STACK.append(T.stack_word(zs4))
    note_key = "%s:%s:C%d:N%d:%s" % (tier, prec, int(z.shape[-1]), int(N), direction[:3])
    try:
        sel = T.select(
            cc,
            dt,
            int(z.shape[-1]),
            int(z.shape[-1]),
            int(N),
            direction,
            word=tier,
            residency=("fp32" if prec.startswith("f32z_") else None),
            tf32=(prec == "tf32"),
            has_cueq=True,
            stack=_TRIMUL_STACK[0],
        )
        note = "%s@%s,x%s%s" % (sel.row, sel.cell, sel.x_stock, "" if sel.size_measured else ",unmeasured")
    except T.Refusal as r:
        sel = CoreAside(str(r.kind), r.fallback or "stock")
        note = "refused:%s" % sel.kind
    TRIMUL_SEL[key] = sel
    COUNTS.setdefault("coresel:trimul_" + CFG["trimul"], {})["%s=>%s" % (note_key, note)] = 1
    return sel


def _provider_trimul(self, z, mask, direction, add, N, cdt):
    """Run one TriMul call through opt_core, or return None to fall back to upstream."""
    T = _TM()
    tier = trimul_tier()
    sel = trimul_select(tier, z, N, direction)
    if isinstance(sel, CoreAside):
        _c("trimul", "stock:trimul:%s" % sel.kind)
        return None
    try:
        out = unless_failed(
            "trimul",
            T.triangle_multiplication,
            z,
            mask,
            direction=direction,
            weights=_trimul_w10(self),
            selection=sel,
            residual=add,
            cache=TRIMUL_CACHE,
            pad=16,
        )
    except T.Refusal as r:
        _c("trimul", "stock:trimul:%s" % r.kind)
        return None
    _c("core:trimul_" + CFG["trimul"], sel.row)
    return out if out.dtype == cdt else out.to(cdt)


def _trimul_forward(
    self,
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
):
    mode = CFG["trimul"]
    orig = _ORIG["trimul"]
    # The fast TriMul kernels may round operands to bfloat16.
    if mode == "fast" and _MODEL is not None and _MODEL.configs.dtype == "fp32":
        _c("trimul", "stock:dtype=fp32")
        return orig(self, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    if (
        mode == "stock"
        or not (triangle_multiplicative == "cuequivariance" and self.c_z == self.c_hidden)
        or z.dim() not in (3, 4)
        or not z.is_cuda
    ):
        # Template embedder TriMul (c_z != c_hidden), handled by `tmpl_trimul`.
        if self.c_z != self.c_hidden and z.dim() in (3, 4) and z.is_cuda:
            out = _TEMPL.trimul_route(self, z, mask, inplace_safe, _add_with_inplace)
            if out is not None:
                _c("trimul", "tmpl_trimul")
                return out
        _c("trimul", "stock:%s" % ("mode" if mode == "stock" else "path"))
        return orig(self, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    N = z.shape[-2]
    add = bool(inplace_safe is True and _add_with_inplace)
    direction = "outgoing" if self._outgoing else "incoming"
    cdt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else self.linear_a_p.weight.dtype
    if add and z.dtype != cdt:  # Upstream's residual sum keeps z's dtype.
        _c("trimul", "stock:path")
        return orig(self, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)
    try:
        out = _provider_trimul(self, z, mask, direction, add, int(N), cdt)
        if out is not None:
            _c("trimul", mode)
            return out
    except Exception as e:
        if is_oom(e):
            raise  # Never fall back on out-of-memory errors.
        raise_if_from_a_signal(e)
        _c("trimul", "error:" + type(e).__name__)
        if COUNTS["trimul"].get("error:" + type(e).__name__, 0) <= 2:
            print(
                "[levers_ptx1] trimul %s kernel error, falling back to the original "
                "TriangleMultiplicativeUpdate for this call: %r" % (mode, e),
                flush=True,
            )
    return orig(self, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative)


# Fused triangle-attention block from opt_core.attn.pair_fused.
#
# Without `tmpl_triatt`, the template embedder's c=64 pairformer falls back to upstream (counted as
# `stock:c=64`).
#
# gblock : impl 'fpf', ln='stock' (the module's own LayerNorm output is projected), core = the STOCK
# cuEquivariance kernel by name -> the exact-class construction (every GEMM one ascending fp32 chain
# over K<=256 == cuBLAS bf16 bits on cc 9.0); bit-equal to stock on the pinned stack.
def _PF():
    from opt_core.attn import pair_fused as PF

    return PF


def _rounded(ln):
    """Return the LayerNorm weight and bias as fp32 values rounded to bf16.

    This matches upstream's LayerNorm, which rounds them for bf16 input.
    """
    return {
        name: w if w is None else w.detach().bfloat16().float()
        for name, w in (("ln_w", ln.weight), ("ln_b", getattr(ln, "bias", None)))
    }


def _tri_pf_weights(m, PF):
    c = _cache(m)
    if "pf_triattn" not in c:
        mha = m.mha
        for lin in (mha.linear_q, mha.linear_k, mha.linear_v, mha.linear_o, m.linear):
            assert lin.bias is None
        assert mha.linear_g is not None and mha.linear_g.bias is None
        ln = m.layer_norm
        c["pf_triattn"] = PF.pack_triattn_weights(
            **_rounded(ln),
            w_q=mha.linear_q.weight,
            w_k=mha.linear_k.weight,
            w_v=mha.linear_v.weight,
            w_g=mha.linear_g.weight,
            w_b=m.linear.weight,
            w_o=mha.linear_o.weight,
            n_heads=mha.no_heads,
            head_dim=mha.c_hidden,
            eps=float(getattr(ln, "eps", 1e-5)),
        )
    return c["pf_triattn"]


def _cueq_core(q, k, v, bias, mask5, scale):
    """Call the cuEquivariance kernel as in layers.Attention.forward's cuequivariance statement.

    q, k, v: [B, I, H, J, D], unscaled. bias: fp32 [B, 1, H, I, J]. mask5: bool [B, I, 1, 1, J], all
    True if None.
    """
    import protenix.model.triangular.layers as TL

    if mask5 is None:
        mask5 = torch.ones(q.shape[0], q.shape[1], 1, 1, q.shape[3], dtype=torch.bool, device=q.device)
    return TL.cuequivariance_triangular_attn(q, k, v, bias, mask5, scale)[0]


CORE_WORDS = {"tricuda": {"host": "gflash", "tier": "fast"}, "triexact": {"host": "gblock", "tier": "exact"}}
LIBRARY_OP = "cueq"
TRIATTN_FORM = "mask_bias"  # Pair bias plus a boolean key mask.
CORE_SEL = {}
CORE_NOTES = {}


class CoreAside(object):
    """A rejected kernel selection, with the reason and the fallback that runs instead."""

    __slots__ = ("kind", "fallback")

    def __init__(self, kind, fallback):
        self.kind, self.fallback = str(kind), str(fallback)

    def __repr__(self):
        return "CoreAside(%r -> %r)" % (self.kind, self.fallback)


def _T():
    from opt_core.kernels import triattn as T

    return T


def core_tier(word):
    if word == "tricuda" and kit_mode() == "big":
        return "big"
    return CORE_WORDS[word]["tier"]


def _core_key(x, n_heads, head_dim, n_tokens):
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
    dtype = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(dt, str(dt))
    direction = "fwdbwd" if torch.is_grad_enabled() and x.requires_grad else "fwd"
    return device_cc(x.device), dtype, int(head_dim), int(n_heads), int(n_tokens), direction


def _stock_triattn(q, k, v, bias, mask=None, scale=None):
    return _cueq_core(q, k, v, bias, mask, scale)


def _tier_select(T, tier, cc, dtype, head_dim, heads, n_tokens, direction):
    cc_t = tuple(T.norm_cc(cc))
    res = getattr(_PF(), "resolve_tier_core", None)
    if res is not None:
        return res(tier, cc_t, dtype, int(head_dim), int(heads), int(n_tokens), form=TRIATTN_FORM, direction=direction)
    stack = None
    try:
        if cc_t == (9, 0):
            from opt_core.kernels.triattn import cuda_sm90a as _C

            stack = _C.stack_key()
        elif cc_t[0] == 8:
            from opt_core.kernels.triattn import triattn_native as _CC

            stack = _CC.stack_key()
    except ImportError:
        stack = None
    kw = {}
    if tier == "exact" and hasattr(T, "exact_stack_key"):
        kw["exact_stack"] = T.exact_stack_key(cc_t)
    return T.select(
        cc_t,
        dtype,
        int(head_dim),
        int(heads),
        int(n_tokens),
        direction,
        word=tier,
        stack=stack,
        form=TRIATTN_FORM,
        **kw,
    )


def core_select(word, cc, dtype, head_dim, heads, n_tokens, direction="fwd"):
    tier = core_tier(word)
    key = (word, tier, cc, dtype, int(head_dim), int(heads), int(n_tokens), direction)
    hit = CORE_SEL.get(key)
    if hit is not None:
        return hit
    T = _T()
    note_key = "%s:D%d:H%d:N%d%s" % (
        dtype,
        int(head_dim),
        int(heads),
        int(n_tokens),
        "" if direction == "fwd" else ":" + direction,
    )
    try:
        sel = _tier_select(T, tier, cc, dtype, head_dim, heads, n_tokens, direction)
        note = T.describe(sel)
    except T.Refusal as r:
        sel = CoreAside(r.kind, LIBRARY_OP)
        note = "refused:%s->%s" % (sel.kind, sel.fallback)
        print(
            "[levers_ptx1] tri-attention core %s (%s) not supported at compute capability %s, %s D%d H%d N%d (%s). "
            "Falling back to the original cuEquivariance kernel for this shape."
            % (word, tier, cc, dtype, int(head_dim), int(heads), int(n_tokens), r.kind),
            flush=True,
        )
    CORE_SEL[key] = sel
    CORE_NOTES.setdefault(word, {})[note_key] = note
    COUNTS.setdefault("coresel:" + word, {})[
        "%s|%s=>%s" % (cc, note_key.replace(":", "|"), CORE_NOTES[word][note_key])
    ] = 1
    facts = COUNTS.setdefault("corefact:" + word, {})
    facts["tier=%s" % tier] = 1
    if word == "tricuda":
        facts["form=%s" % TRIATTN_FORM] = 1
        try:
            if tuple(T.norm_cc(cc)) == (9, 0):
                from opt_core.kernels.triattn import cuda_sm90a as _C

                sk = _C.stack_key()
                facts["prebuilt=%s:%s" % (sk, "built" if sk in T.stacks_built() else "missing")] = 1
        except Exception:
            pass
    elif word == "triexact":
        try:
            facts["exact_stack=%s" % T.exact_stack_key(tuple(T.norm_cc(cc)))] = 1
        except Exception:
            facts["exact_stack=unknown"] = 1
    return sel


def _count_core(word, token):
    d = COUNTS.setdefault("core:" + word, {})
    d[token] = d.get(token, 0) + 1


def _provider_core(word, sel):
    tier = sel.word if getattr(sel, "word", None) else core_tier(word)

    def core(q, k, v, bias, mask5, scale):
        T = _T()
        try:
            o = unless_failed(
                word, T.triangle_attention, q, k, v, bias, mask5, scale,
                word=tier,
                selection=sel,
                form=TRIATTN_FORM,
                stock=_stock_triattn,
            )
        except T.Refusal as r:
            tok = "%s:%s" % (LIBRARY_OP, r.kind)
            _count_core(word, tok)
            if COUNTS["core:" + word].get(tok, 0) <= 1:
                print(
                    "[levers_ptx1] tri-attention core %s: kernel %s does not support this call (%s). Falling back to "
                    "the original cuEquivariance kernel." % (word, sel.row, r.kind),
                    flush=True,
                )
            return _cueq_core(q, k, v, bias, mask5, scale)
        except Exception as e:
            if is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _count_core(word, "error:" + type(e).__name__)
            if COUNTS["core:" + word].get("error:" + type(e).__name__, 0) <= 2:
                print(
                    "[levers_ptx1] tri-attention core %s: kernel %s failed, falling back to the original "
                    "cuEquivariance kernel for this call: %r" % (word, sel.row, e),
                    flush=True,
                )
            return _cueq_core(q, k, v, bias, mask5, scale)
        _count_core(word, sel.row)
        return o

    return core


def gblock_core(x, n_heads, head_dim, n_tokens):
    if not CFG["triexact"]:
        return _cueq_core
    cc, dtype, D, H, S, direction = _core_key(x, n_heads, head_dim, n_tokens)
    sel = core_select("triexact", cc, dtype, D, H, S, direction)
    if isinstance(sel, CoreAside):
        _count_core("triexact", "%s:%s" % (sel.fallback, sel.kind))
        return _cueq_core
    return _provider_core("triexact", sel)


def core_member_census(word):
    if not CFG.get(word) or CORE_WORDS.get(word, {}).get("tier") != "exact":
        return {}
    try:
        from opt_core.kernels.triattn import exact_member as EM

        c = EM.counts()
    except Exception:
        return {}
    d = {"served": int(c.get("served") or 0), "calls": int(c.get("calls") or 0)}
    d.update({"refused:%s" % w: int(n) for w, n in (c.get("refused") or {}).items() if n})
    COUNTS["coremember:" + word] = d
    return dict(d)


def gflash_core(x, n_heads, head_dim, n_tokens):
    d = COUNTS.setdefault("gflash_core", {})
    if not CFG["tricuda"]:
        default = getattr(_PF(), "DEFAULT_CORE", "default")
        d[default] = d.get(default, 0) + 1
        return default
    cc, dtype, D, H, S, direction = _core_key(x, n_heads, head_dim, n_tokens)
    sel = core_select("tricuda", cc, dtype, D, H, S, direction)
    if isinstance(sel, CoreAside):
        tok = "%s:%s" % (sel.fallback, sel.kind)
        d[tok] = d.get(tok, 0) + 1
        _count_core("tricuda", tok)
        return _cueq_core
    d["tricuda:" + sel.row] = d.get("tricuda:" + sel.row, 0) + 1
    return _provider_core("tricuda", sel)


def describe_cores():
    out = {}
    for word, spec in CORE_WORDS.items():
        try:
            tier = core_tier(word)
        except Exception:
            tier = spec["tier"]
        d = {
            "requested": bool(CFG.get(word)),
            "host": spec["host"],
            "host_on": bool(CFG.get(spec["host"])),
            "tier": tier,
            "fallback": LIBRARY_OP,
            "counts": dict(COUNTS.get("core:" + word) or {}),
            "selections": dict(CORE_NOTES.get(word) or {}),
        }
        if word == "tricuda" and CFG.get(word):
            try:
                d["stacks_built"] = list(_T().stacks_built())
            except Exception as e:
                d["stacks_built"] = "error:%s" % type(e).__name__
        elif spec["tier"] == "exact" and CFG.get(word):
            d["member"] = core_member_census(word)
        out[word] = d
    return out


def _tri_forward(self, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    orig = _ORIG["triattn"]
    lever = "gflash" if CFG["gflash"] else ("gblock" if CFG["gblock"] else None)
    if lever is None:
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    N = x.shape[-2]
    if triangle_attention != "cuequivariance":
        _c("triattn", "stock:path")
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    if chunk_size is not None and N > TRIATTN_CEILING_TOKENS:
        _c("triattn", "stock:chunk")
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    if (
        not x.is_cuda
        or not torch.is_autocast_enabled()
        or x.dim() not in (3, 4)
        or x.shape[-3] != N
        or N <= TRIATTN_GATE_TOKENS
    ):
        _c("triattn", "stock:gate")
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    adt = torch.get_autocast_dtype("cuda")
    if adt != torch.bfloat16:  # The fused block supports only bf16.
        _c("triattn", "stock:dtype:%s" % str(adt).rsplit(".", 1)[-1])
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    if x.shape[-1] != 128:
        word = _TEMPL.triatt_gate(lever, self, x)
        if word is not None:
            _c("triattn", word)
            return _TEMPL.stock_forward(orig, self, x, mask, chunk_size, triangle_attention, inplace_safe)
    if lever == "gblock":  # Use upstream at row counts where the exact block can't match it bitwise.
        word = exact_rows_word("gblock", x)
        if word is not None:
            _c("triattn", word)
            return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    PF = _PF()
    W = _tri_pf_weights(self, PF)
    ending = not self.starting
    if lever == "gflash":
        impl, core, ln, tag = (
            GFLASH_PROLOGUE,
            gflash_core(x, self.mha.no_heads, self.mha.c_hidden, N),
            "fused",
            "gflash",
        )
    else:
        impl, core, ln, tag = (
            GBLOCK_PROLOGUE,
            gblock_core(x, self.mha.no_heads, self.mha.c_hidden, N),
            "stock",
            "gblock",
        )
    x_ln = None
    if ln == "stock":
        x_ln = self.layer_norm(x.transpose(-2, -3) if ending else x)
        if not x_ln.is_contiguous():
            x_ln = x_ln.contiguous()
    key_mask = mask
    if key_mask is not None and key_mask.dtype != torch.bool:
        # Build the key mask as upstream does, in x's layout. `opt_core` transposes it for the ending node.
        key_mask = (self.inf * (key_mask - 1)) == 0
    refused = None
    try:
        if x.shape[-1] != 128:
            impl, ln, x_ln = _TEMPL.triatt_impl(lever, impl, ln, x_ln, int(x.shape[-1]))
        u = PF.tri_attn_block(
            x,
            W,
            key_mask,
            ending=ending,
            residual=False,
            impl=impl,
            core=core,
            ln=ln,
            x_ln=x_ln,
            scale=1.0 / math.sqrt(self.mha.c_hidden),
        )
    except PF.Unsupported as e:  # Keep only the reason, since the exception would keep tensors alive.
        refused = e.reason
    if refused is not None:
        _c("triattn", "fallback:%s:%s" % (lever, refused))
        if COUNTS["triattn"].get("fallback:%s:%s" % (lever, refused), 0) <= 2:
            print(
                "[levers_ptx1] tri-attention %s does not support this call (%s). Falling back to the original code."
                % (lever, refused),
                flush=True,
            )
        return orig(self, x, mask, chunk_size, triangle_attention, inplace_safe)
    _c("triattn", tag)
    return u


# Pair and MSA transitions through opt_core: `xtr` runs in exact mode, `ttr` in fast or `big` mode.
TRANSITION = {"selections": {}, "refusals": {}}
TRANSITION_FAMILY = {128: "pair", 64: "rows"}


def _TR():
    from opt_core.kernels import transition as T

    return T


def transition_tier(lever=None):
    lever = lever or ("xtr" if CFG["xtr"] else "ttr")
    if lever == "xtr":
        return "exact"
    return "big" if kit_mode() == "big" else "fast"


def _provider_weights(m, T):
    c = _cache(m)
    if "tr_provider" not in c:
        ln = m.layernorm1
        for lin in (m.linear_no_bias_a, m.linear_no_bias_b, m.linear_no_bias):
            assert getattr(lin, "bias", None) is None
        c["tr_provider"] = T.pack(
            w_o=m.linear_no_bias.weight,
            w_a=m.linear_no_bias_a.weight,
            w_b=m.linear_no_bias_b.weight,
            **_rounded(ln),
            eps=float(getattr(ln, "eps", 1e-5)),
            device=m.linear_no_bias.weight.device,
        )
    return c["tr_provider"]


def _transition_refused(lever, kind, detail=""):
    word = _rows_census_word(kind) if str(kind).startswith("exact_rows_") else None
    word = word or "stock:%s:%s" % (lever, str(kind)[:96])
    _c("transition", word)
    TRANSITION["refusals"][str(kind)] = TRANSITION["refusals"].get(str(kind), 0) + 1
    if COUNTS["transition"].get(word, 0) <= 1 and not str(kind).startswith("exact_rows_"):
        if not str(kind).startswith("tier_winner_outside_envelope") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                "[levers_ptx1] transition %s (%s) does not support this call (%s%s). Falling back to the "
                "original module for such calls."
                % (lever, transition_tier(lever), kind, (": " + detail[:160]) if detail else ""),
                flush=True,
            )
    return word


def _transition_forward(self, x):
    orig = _ORIG["transition"]
    lever = "xtr" if CFG["xtr"] else ("ttr" if CFG["ttr"] else None)
    if lever is None:
        return orig(self, x)
    C = int(x.shape[-1])
    HID = int(self.linear_no_bias_a.weight.shape[0])
    if not x.is_cuda or not torch.is_autocast_enabled() or x.dtype != torch.bfloat16 or C not in TRANSITION_FAMILY:
        _c("transition", "stock:C=%d" % C)
        return orig(self, x)
    rows = x.numel() // C
    if C == 64 and HID == 128:
        if rows < TRANSITION_GATE_ROWS:
            _c("transition", "stock:C=%d" % C)
            return orig(self, x)
        y = _TEMPL.transition_route(self, x)
        if y is not None:
            _c("transition", "tmpl_xtr")
            return y
        return orig(self, x)
    try:
        T = _TR()
    except Exception as e:
        _c("transition", "stock:%s:no_provider" % lever)
        if COUNTS["transition"].get("stock:%s:no_provider" % lever, 0) <= 1:
            print(
                "[levers_ptx1] transition %s: opt_core has no kernels.transition module (%s: %s). Falling "
                "back to the original module." % (lever, type(e).__name__, e),
                flush=True,
            )
        return orig(self, x)
    word = transition_tier(lever)
    family = TRANSITION_FAMILY[C]
    n_eq = int(x.shape[-2]) if (x.dim() >= 3 and x.shape[-2] == x.shape[-3]) else int(round(math.sqrt(rows)))
    xs = x if x.stride(-1) == 1 else x.contiguous()
    try:
        sel = T.select(word, c=C, hidden=HID, n_tokens=n_eq, family=family, timing="eager", device=xs.device, rows_count=rows, ln_given=(lever == "xtr"))
    except T.Refusal as r:
        _transition_refused(lever, r.kind, getattr(r, "detail", "") or "")
        return orig(self, x)
    if sel.row in T.STOCK_ROWS:
        _c("transition", "stock:%s:row=%s" % (lever, sel.row))
        return orig(self, x)
    refused = None
    try:
        y, sel = unless_failed(lever, T.transition, xs, _provider_weights(self, T), word=word, residual=False, x_ln=(self.layernorm1(xs) if lever == "xtr" else None),
                              n_tokens=n_eq, family=family, timing="eager")
    except T.Refusal as r:  # Keep only the reason, since the exception would keep tensors alive during the fallback.
        refused = (r.kind, getattr(r, "detail", "") or "")
    except Exception as e:
        if is_oom(e):
            raise
        raise_if_from_a_signal(e)
        w = "fallback:%s:error:%s" % (lever, type(e).__name__)
        _c("transition", w)
        if COUNTS["transition"].get(w, 0) <= 2:
            print(
                "[levers_ptx1] transition %s: kernel error %r, falling back to the original module for this call"
                % (lever, e),
                flush=True,
            )
        return orig(self, x)
    if refused is not None:
        _transition_refused(lever, refused[0], refused[1])
        return orig(self, x)
    _c("transition", "%s:C=%d" % (lever, C))
    key = "%s:%s:c%dx%d" % (lever, family, C, HID)
    if key not in TRANSITION["selections"]:
        TRANSITION["selections"][key] = sel.line()
    return y


# ===== Diffusion sampler optimizations: CUDA graphs and `hoist` =====
#
# Protenix's fast LayerNorm uses the legacy default stream, which can't be captured, so sampler
# graphs first install a build that uses the current stream.
_MODEL = None
SG = {"graphs": False, "hoist": None, "fastln": None, "handles": None, "errors": [], "prep": False, "prep_aside": None}


def bind_model(model):
    global _MODEL
    _MODEL = model


def _ensure_tfg_shim():
    try:
        import protenix.tfg  # noqa: F401  # Protenix 1.1.0 lacks protenix.tfg, which the CUDA graph sampler imports.
    except Exception:
        import types, protenix

        mod = types.ModuleType("protenix.tfg")

        class _Cfg:
            enable = False

        mod.parse_tfg_config = lambda cfg=None: _Cfg()
        mod.TFGEngine = None
        sys.modules["protenix.tfg"] = mod
        protenix.tfg = mod


def ensure_stream_ln():
    if SG["fastln"] is not None:
        return SG["fastln"]
    if os.environ.get("LAYERNORM_TYPE", "fast_layernorm") != "fast_layernorm":
        SG["fastln"] = {"installed": True, "how": "not-needed(LAYERNORM_TYPE=%s)" % os.environ.get("LAYERNORM_TYPE")}
        return SG["fastln"]
    import protenix.model.layer_norm.layer_norm as LN

    rep = {"installed": False}
    t0 = time.time()
    try:
        import fastln_prebuilt as FPB

        pre_dir = os.path.join(os.path.dirname(os.path.abspath(FPB.__file__)), "fastln_prebuilt")
        r = FPB.install_prebuilt_fastln(pre_dir, require_bitwise=True)
        rep = {
            "installed": bool(r.get("installed")),
            "how": "prebuilt",
            "reason": r.get("reason"),
            "bitwise": r.get("bitwise", {}).get("all_bitwise_equal")
            if isinstance(r.get("bitwise"), dict)
            else r.get("bitwise"),
        }
    except Exception as e:
        if is_oom(e):
            raise
        rep = {"installed": False, "how": "prebuilt", "reason": repr(e)[:300]}
    if not rep["installed"] or not getattr(LN, "_infopt_stream_patched", False):
        try:
            from infopt_graphs.protenix.fastln_stream import install_stream_correct_fastln

            r = install_stream_correct_fastln()
            rep = {
                "installed": bool(getattr(LN, "_infopt_stream_patched", False)),
                "how": "source-rebuild",
                "prebuilt_reason": rep.get("reason"),
                "bitwise": (r.get("bitwise", {}) or {}).get("all_bitwise_equal") if isinstance(r, dict) else None,
                "prepare_s": (r or {}).get("prepare_s") if isinstance(r, dict) else None,
            }
        except Exception as e:
            if is_oom(e):
                raise
            rep = {
                "installed": False,
                "how": "source-rebuild",
                "reason": repr(e)[:300],
                "prebuilt_reason": rep.get("reason"),
            }
    rep["s"] = round(time.time() - t0, 1)
    SG["fastln"] = rep
    if not rep["installed"] or rep.get("bitwise") is False or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print("[levers_ptx1] stream-correct fast-LN:", rep, flush=True)
    return rep


def set_sampler(graphs, hoist, prep=False):
    """Configure the diffusion sampler optimizations.

    `prep` is ignored without `graphs`.
    """
    import infopt_graphs.protenix as IG

    SG["prep"] = bool(prep and graphs)
    SG["prep_aside"] = "no_sampler_graph" if (prep and not graphs) else None
    if graphs and not SG["graphs"]:
        assert _MODEL is not None, "bind_model(model) first"
        from opt_core.mem.torch_alloc import custom_allocator

        # Skip this check under a custom allocator, where the sampler captures no graph.
        if not custom_allocator() and not (ln := ensure_stream_ln()).get("installed"):
            SG["errors"].append("fastln:" + str(ln.get("reason")))
            raise RuntimeError(
                "stream-correct fast LayerNorm unavailable, cannot enable sampler CUDA graphs: %s" % (ln,)
            )
        _ensure_tfg_shim()
        h = IG.install(
            _MODEL, sampler=True, trunk=False, pool="private", fastln_stream_fix=False, sampler_prep=bool(prep)
        )
        SG["handles"] = h
        SG["graphs"] = True
    elif not graphs and SG["graphs"]:
        IG.uninstall(_MODEL)
        SG["graphs"] = False
        SG["handles"] = None
    if hoist and SG["hoist"] is None:
        import dit_hoist

        loop = (SG["handles"] or {}).get("sampler") if graphs else None
        SG["hoist"] = dit_hoist.install(_MODEL, sampler=loop)
    elif hoist and SG["hoist"] is not None and graphs:
        loop = (SG["handles"] or {}).get("sampler")
        if loop is not None and getattr(loop, "biascache", None) is None:
            loop.biascache = SG["hoist"]
    if not hoist and SG["hoist"] is not None:
        try:
            SG["hoist"].set_mode("off")
        except Exception as e:
            SG["errors"].append("hoist-off:" + repr(e)[:100])


def set_keep_pool(on):
    """Install or remove the `keep_pool` wrapper around torch.cuda.empty_cache.

    Call after set_sampler, which may also wrap that function.
    """
    import ptx1_keep_pool as KP

    if on:
        KP.install()
    else:
        KP.uninstall()
    return KP.report()


def set_lazy_init(on):
    """Turn `lazy_init` off in CFG unless it was installed before the model was built."""
    if not on:
        return
    try:
        import ptx1_lazy_init as LZ

        ok = bool(LZ.report().get("installed")) and int(LZ.report().get("constructs") or 0) > 0
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        CFG["lazy_init"] = False


def describe_lazy_init():
    try:
        import ptx1_lazy_init as LZ

        return LZ.report()
    except Exception as e:  # noqa: BLE001
        return {"installed": False, "error": repr(e)[:200]}


def set_summary_host(on):
    import ptx1_summary_host as SH

    if on:
        SUMHOST["mark"] = SH.install()
    else:
        SH.uninstall()
        SUMHOST["mark"] = None
    return SH.report()


SUMHOST = {"mark": None}
DITX = {"mark": None, "card_off": None, "error": None}


def _dit_card_off(reason):
    """Return True if the error says this machine has no GPU or no matching prebuilt kernel."""
    r = str(reason)
    return any(t in r for t in ("no prebuilt for stack", "not in the prebuilt arch list", "no CUDA device"))


def set_dit_attn_exact(on):
    """Enable the prebuilt exact DiT pair-bias attention kernel."""
    if not on:
        return describe_dit_attn_exact()
    os.environ[DIT_ATTN_EXACT_ENV] = "1"
    from opt_core.kernels import apb as _APB

    DX = _APB.carried_module("dit_exact")
    try:
        DITX["mark"] = DX.apply()
    except RuntimeError as e:
        if _dit_card_off(e):
            DITX["card_off"] = str(e)
        else:
            DITX["error"] = str(e)[:300]
    return describe_dit_attn_exact()


def describe_dit_attn_exact():
    out = {"installed": False, "mark": DITX["mark"], "card_off": DITX["card_off"], "error": DITX["error"]}
    try:
        from opt_core.kernels import apb as _APB

        DX = _APB.carried_module("dit_exact")
        rep = DX.report()
        out.update(
            installed=bool(rep.get("installed")),
            calls=int(rep.get("calls") or 0),
            routes=dict(rep.get("routes") or {}),
            loadcheck=rep.get("loadcheck"),
        )
    except Exception as e:
        out["error"] = out["error"] or repr(e)[:200]
    return out


def describe_summary_host():
    try:
        import ptx1_summary_host as SH

        return dict(SH.report(), mark=SUMHOST["mark"])
    except Exception as e:
        return {"installed": False, "error": repr(e)[:200]}


def describe_keep_pool():
    try:
        import ptx1_keep_pool as KP

        return KP.report()
    except Exception as e:
        return {"installed": False, "error": repr(e)[:200]}


def describe_sampler():
    out = {
        "graphs": SG["graphs"],
        "hoist_installed": SG["hoist"] is not None,
        "fastln": SG["fastln"],
        "errors": SG["errors"][-3:],
        "prep": {"on": False, "aside": SG.get("prep_aside")},
    }
    try:
        h = (SG["handles"] or {}).get("sampler")
        if h is not None and hasattr(h, "summary"):
            s = h.summary()
            out["sampler"] = {
                k: v
                for k, v in (s.items() if isinstance(s, dict) else [])
                if k not in ("events",) and isinstance(v, (int, float, str, bool))
            }
        if h is not None and hasattr(h, "prep_report"):
            out["prep"] = dict(h.prep_report(), aside=SG.get("prep_aside"))
    except Exception as e:
        out["sampler_err"] = repr(e)[:120]
    try:
        if SG["hoist"] is not None:
            import dit_hoist

            out["hoist"] = {
                k: v for k, v in getattr(dit_hoist, "STATS", {}).items() if isinstance(v, (int, float, str, bool))
            }
    except Exception as e:
        out["hoist_err"] = repr(e)[:120]
    return out


def _install():
    import protenix.model.triangular.triangular as TT
    import protenix.model.modules.primitives as PR
    import protenix.model.modules.transformer as TF

    if _ORIG:
        return
    _ORIG["trimul"] = TT.TriangleMultiplicativeUpdate.forward
    _ORIG["triattn"] = TT.TriangleAttention.forward
    _ORIG["transition"] = PR.Transition.forward
    TT.TriangleMultiplicativeUpdate.forward = _trimul_forward
    TT.TriangleAttention.forward = _tri_forward
    PR.Transition.forward = _transition_forward


def apply(arm):
    """Enable the optimizations named in `arm` and return a copy of CFG.

    Call once per process.
    """
    _install()
    parts = [p for p in arm.replace(",", "+").split("+") if p]
    tri = parts[0] if parts and parts[0] in ("stock", "fast", "exact") else "stock"
    lev = set(parts[1:] if parts and parts[0] in ("stock", "fast", "exact") else parts)
    unknown = lev - set(LEVER_NAMES)
    if unknown:
        raise ValueError("unknown optimizations %s in configuration %r" % (sorted(unknown), arm))
    CFG.update(trimul=tri, **{name: (name in lev) for name in LEVER_NAMES})
    if CFG["gblock"] or CFG["gflash"] or CFG["xtr"] or CFG["ttr"] or CFG["tmpl_triatt"]:
        try:
            _PF()
        except ImportError as e:
            raise RuntimeError(
                "optimizations %s unavailable: opt_core.attn.pair_fused could not be imported (%r)"
                % (sorted(l for l in ("gblock", "gflash", "xtr", "ttr") if CFG[l]), e)
            )
    if CFG["dit_attn_exact"]:
        # Must run before the sampler's CUDA graph is first captured, so the graph uses this kernel.
        set_dit_attn_exact(True)
    set_lazy_init(CFG["lazy_init"])
    set_sampler(CFG["sg"], CFG["hoist"], CFG["sampler_prep"])
    set_keep_pool(CFG["keep_pool"])
    _TEMPL.apply(CFG)
    set_summary_host(CFG["summary_hostidx"])
    set_apb(CFG["ditattn"], CFG["ditattnfp16"], CFG["atomattn"])
    set_trunk2(CFG["pfattn"], CFG["opm_fused"], CFG["pwa_fused"])
    # After set_apb: `dit_fused` and `atom_fused` use its kernels.
    set_ditfast(CFG["cond_dedupe"], CFG["dit_fused"], CFG["dit_lowp"], CFG["atom_fused"], CFG["atom_attn_exact"])
    return dict(CFG)


def set_apb(ditattn, ditattnfp16, atomattn):
    """Install the attention-with-pair-bias optimizations for the diffusion sampler.

    Call after set_sampler.
    """
    if not (ditattn or ditattnfp16 or atomattn) and "apb_ptx1" not in sys.modules:
        return
    import apb_ptx1

    if (ditattn or ditattnfp16 or atomattn) and _MODEL is None:
        raise RuntimeError(
            "cannot enable optimizations %s: call bind_model(model) first"
            % sorted(w for w in apb_ptx1.LEVERS if CFG.get(w))
        )
    apb_ptx1.apply(_MODEL, ditattn=bool(ditattn), ditattnfp16=bool(ditattnfp16), atomattn=bool(atomattn))
    COUNTS["dit"] = apb_ptx1.COUNTS["dit"]
    COUNTS["atom"] = apb_ptx1.COUNTS["atom"]


def set_trunk2(pfattn, opm_fused, pwa_fused):
    """Install the fused trunk kernels (`pfattn`, `opm_fused`, `pwa_fused`)."""
    if not (pfattn or opm_fused or pwa_fused) and "trunk2_ptx1" not in sys.modules:
        return
    import trunk2_ptx1

    if (pfattn or opm_fused or pwa_fused) and _MODEL is None:
        raise RuntimeError(
            "cannot enable optimizations %s: call bind_model(model) first"
            % sorted(w for w in trunk2_ptx1.LEVERS if CFG.get(w))
        )
    trunk2_ptx1.apply(_MODEL, pfattn=bool(pfattn), opm_fused=bool(opm_fused), pwa_fused=bool(pwa_fused))
    for k in ("pf", "opm", "pwa"):
        COUNTS[k] = trunk2_ptx1.COUNTS[k]


def set_ditfast(cond_dedupe, dit_fused, dit_lowp, atom_fused, atom_attn_exact):
    """Install the ditfast_ptx1 sampler optimizations on the bound model."""
    words = dict(
        cond_dedupe=bool(cond_dedupe),
        dit_fused=bool(dit_fused),
        dit_lowp=bool(dit_lowp),
        atom_fused=bool(atom_fused),
        atom_attn_exact=bool(atom_attn_exact),
    )
    if not any(words.values()) and "ditfast_ptx1" not in sys.modules:
        return
    import ditfast_ptx1

    if any(words.values()) and _MODEL is None:
        raise RuntimeError(
            "cannot enable optimizations %s: call bind_model(model) first" % sorted(w for w, on in words.items() if on)
        )
    ditfast_ptx1.apply(_MODEL, **words)


def describe():
    for word in CORE_WORDS:
        core_member_census(word)
    out = {"cfg": dict(CFG), "counts": json.loads(json.dumps(COUNTS)), "card_rows": row_range_facts(), "gates": {"transition_rows": TRANSITION_GATE_ROWS, "triattn_ceiling_tokens": TRIATTN_CEILING_TOKENS, "triattn_gate_tokens": TRIATTN_GATE_TOKENS}, "sampler": describe_sampler(),
           "keep_pool": describe_keep_pool() if CFG.get("keep_pool") else {"installed": False},
           "templ": _TEMPL.describe(),
           "summary_hostidx": describe_summary_host() if CFG.get("summary_hostidx") else {"installed": False},
           "dit_attn_exact": describe_dit_attn_exact() if CFG.get("dit_attn_exact") else {"installed": False},
           "lazy_init": describe_lazy_init() if CFG.get("lazy_init") else {"installed": False}}
    if "apb_ptx1" in sys.modules:
        out["apb"] = sys.modules["apb_ptx1"].describe()
    out["cores"] = describe_cores()
    if CFG.get("trimul") in TRIMUL_TIER:
        out["trimul_" + CFG["trimul"]] = {
            "bind": "tier:%s" % trimul_tier(),
            "mode": kit_mode(),
            "stack": (_TRIMUL_STACK[0] if _TRIMUL_STACK else None),
        }
    if any(CFG.get(l) for l in ("gblock", "gflash", "xtr", "ttr")):
        try:
            out["pair_fused"] = _PF().describe()
        except Exception as e:
            out["pair_fused"] = {"error": repr(e)[:200]}
    if CFG.get("xtr") or CFG.get("ttr"):
        out["transition"] = {
            "lever": "xtr" if CFG.get("xtr") else "ttr",
            "word": transition_tier(),
            "selections": dict(TRANSITION["selections"]),
            "refusals": dict(TRANSITION["refusals"]),
        }
    if "trunk2_ptx1" in sys.modules:
        out["trunk2"] = sys.modules["trunk2_ptx1"].describe()
    out["cores"] = describe_cores()
    if any(CFG.get(l) for l in ("gblock", "gflash", "xtr", "ttr")):
        try:
            out["pair_fused"] = _PF().describe()
        except Exception as e:
            out["pair_fused"] = {"error": repr(e)[:200]}
    if "ditfast_ptx1" in sys.modules:
        out["ditfast"] = sys.modules["ditfast_ptx1"].describe()
    return out
