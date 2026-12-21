"""Fused pair Transition kernels and patches for ESMFold2.

The Transition computes x + w3(silu(x1) * x2), where [x1, x2] = w12(LayerNorm(x)). The t15 (trunk)
and t15msa (MSA encoder) optimizations run it as one kernel. The other optimizations are exact
(bitwise equal to upstream in deterministic runs):

t6i runs the residual addmm in place on the contiguous pair tensor. torch.addmm first copies that
tensor to a new output and then runs a beta=1 GEMM on it. addmm_ skips the copy and makes the
identical cuBLAS call, with the same m, n, k, dtypes, strides and beta (cuBLAS GEMM permits C == D).
No caller reads the input after Transition.forward (PairUpdateBlock and FoldingTrunk reassign it).

xtr runs the MSA module's PairTransition layers (shapes C=256 / H=1024 and C=128 / H=512) with one
of two opt_core kernels, also called rows, with the module's own LayerNorm output given. Both rows
reproduce the reference statements AND cuBLAS's bf16 results bit for bit at these shapes on the 9.0
class (measured: C=256 every N in 20..1536, C=128 rows 20k..1.47M) -> exact class; a call outside
the row window [XTR_ROWS] runs the stock statements, counted (xtr_outside_window), never
silently substituted.

License Apache-2.0.
"""

import os
import types, collections
import torch
import triton
import triton.language as tl

import transformers.models.esmfold2.modeling_esmfold2_common as C
import transformers.models.esmfold2.modeling_esmfold2 as MOD

VERSION = "pair_v2.1.7"
STATS = collections.Counter()
_BF16 = torch.bfloat16
_STATE = dict(
    installed=False,
    orig_transition_forward=None,
    msa_blocks=[],
    cfg=None,
    row=None,
    t15=False,
    t15msa=False,
    t6i=False,
    xtr=False,
    orig_pair_transition_forward=None,
    xtr_words={},
    xtr_modules=0,
    t15_bind=None,
    t15_bind_reason=None,
    t15_bind_core=None,
    t15_face=None,
    t15_face_refused=collections.Counter(),
)
T15_BIND_WORD = "esm_t15"
T15_BIND_ENV = "EF2_T15_BIND"  # Set to `module` to launch t15 directly, bypassing opt_core's dispatcher.
# xtr kernel names by compute capability and width, in preference order. Add a GPU only after
# its kernels are verified bit-identical to upstream.
XTR_WORDS = {"9.0": {256: ("flash_sm90a", "v1"), 128: ("v1",)}}
# lever xtr: the row windows [lo, hi] on the 9.0 class (C=256: N 1..1536 squared; C=128: 1440 tokens x 1024 rows); outside -> the stock statements, counted
XTR_ROWS = {256: (1, 2_359_296), 128: (1, 1_474_560)}


# Fused Transition kernel (t15) and its helpers.
@triton.jit
def _ld_chunk(X, offs_m, mrow, kk: tl.constexpr, C_: tl.constexpr, BK: tl.constexpr):
    offs_k = kk + tl.arange(0, BK)
    return tl.load(X + offs_m[:, None] * C_ + offs_k[None, :], mask=mrow[:, None], other=0.0)


@triton.jit
def _xhat_c(xc_bf, mean, rstd, LNW, LNB, kk: tl.constexpr, BK: tl.constexpr):
    offs_k = kk + tl.arange(0, BK)
    lnw = tl.load(LNW + offs_k)
    lnb = tl.load(LNB + offs_k)
    return ((xc_bf.to(tl.float32) - mean[:, None]) * rstd[:, None] * lnw[None, :] + lnb[None, :]).to(tl.bfloat16)


@triton.jit
def _t15_kernel(
    X, W12I, W3T, LNW, LNB, Out, M, eps,
    BM: tl.constexpr,
    BH: tl.constexpr,
    C_: tl.constexpr,
    H: tl.constexpr,
    NSTAGE: tl.constexpr,
):
    BK: tl.constexpr = 64
    pid = tl.program_id(0)
    offs_m = pid.to(tl.int64) * BM + tl.arange(0, BM)
    mrow = offs_m < M
    x0 = _ld_chunk(X, offs_m, mrow, 0, C_, BK)
    x1 = _ld_chunk(X, offs_m, mrow, 64, C_, BK)
    x2 = _ld_chunk(X, offs_m, mrow, 128, C_, BK)
    x3 = _ld_chunk(X, offs_m, mrow, 192, C_, BK)
    s = (
        tl.sum(x0.to(tl.float32), axis=1)
        + tl.sum(x1.to(tl.float32), axis=1)
        + tl.sum(x2.to(tl.float32), axis=1)
        + tl.sum(x3.to(tl.float32), axis=1)
    )
    mean = s / C_
    d0 = x0.to(tl.float32) - mean[:, None]
    d1 = x1.to(tl.float32) - mean[:, None]
    d2 = x2.to(tl.float32) - mean[:, None]
    d3 = x3.to(tl.float32) - mean[:, None]
    var = (tl.sum(d0 * d0, axis=1) + tl.sum(d1 * d1, axis=1) + tl.sum(d2 * d2, axis=1) + tl.sum(d3 * d3, axis=1)) / C_
    rstd = tl.rsqrt(var + eps)
    xh0 = _xhat_c(x0, mean, rstd, LNW, LNB, 0, BK)
    xh1 = _xhat_c(x1, mean, rstd, LNW, LNB, 64, BK)
    xh2 = _xhat_c(x2, mean, rstd, LNW, LNB, 128, BK)
    xh3 = _xhat_c(x3, mean, rstd, LNW, LNB, 192, BK)
    offs_k = tl.arange(0, BK)
    offs_c = tl.arange(0, C_)
    offs_h = tl.arange(0, BH)
    acc = tl.zeros((BM, C_), dtype=tl.float32)
    offs_2h = tl.arange(0, 2 * BH)
    for j in tl.range(0, H // BH, num_stages=NSTAGE):
        col0 = j * BH
        col = 2 * col0 + offs_2h
        wp = W12I + offs_k[:, None] * (2 * H) + col[None, :]
        ab = tl.dot(xh0, tl.load(wp))
        ab = tl.dot(xh1, tl.load(wp + 64 * (2 * H)), ab)
        ab = tl.dot(xh2, tl.load(wp + 128 * (2 * H)), ab)
        ab = tl.dot(xh3, tl.load(wp + 192 * (2 * H)), ab)
        a, b = tl.split(tl.reshape(ab, [BM, BH, 2]))
        h = (a * tl.sigmoid(a) * b).to(tl.bfloat16)
        w3 = tl.load(W3T + (col0 + offs_h)[:, None] * C_ + offs_c[None, :])
        acc = tl.dot(h, w3, acc)
    xres = tl.load(X + offs_m[:, None] * C_ + offs_c[None, :], mask=mrow[:, None], other=0.0).to(tl.float32)
    out = xres + acc
    tl.store(Out + offs_m[:, None] * C_ + offs_c[None, :], out.to(tl.bfloat16), mask=mrow[:, None])


T15_CFG = dict(BM=128, BH=32, num_warps=8, NSTAGE=3)

# Tile configs chosen by compute capability and opt-in shared memory, not by GPU name.
T15_ROWS = (
    dict(
        name="sm90",
        min_cc=(9, 0),
        min_smem_optin=217088,
        cfg=dict(BM=128, BH=32, num_warps=8, NSTAGE=3),
        tested_cc=((9, 0),),
    ),
    dict(
        name="sm80",
        min_cc=(8, 0),
        min_smem_optin=139264,
        cfg=dict(BM=64, BH=32, num_warps=4, NSTAGE=3),
        tested_cc=((8, 0), (9, 0)),
    ),
)


def select_t15_cfg(device=None):
    """Return (cfg, info) for the first T15_ROWS entry this device supports.

    Raises RuntimeError if none fits.
    """
    props = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)
    cc = (int(props.major), int(props.minor))
    smem = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    for row in T15_ROWS:
        if cc >= row["min_cc"] and smem >= row["min_smem_optin"]:
            arch = ("tested:" if cc in row["tested_cc"] else "untested:") + f"{cc[0]}.{cc[1]}"
            return dict(row["cfg"]), dict(
                t15_row=row["name"],
                arch=arch,
                cc=f"{cc[0]}.{cc[1]}",
                smem_optin=smem,
                row_min_smem=row["min_smem_optin"],
                device=props.name,
            )
    raise RuntimeError(
        f"ef2_pair_v2 t15: cannot run on {props.name} (sm{cc[0]}{cc[1]}, {smem} B opt-in shared memory per "
        f"block, requires at least {min(r['min_smem_optin'] for r in T15_ROWS)} B). The Transition "
        "optimization for this type of GPU is t10/t1."
    )


def transition_v2(x2d, pack, cfg=None, out=None):
    """Apply the Transition, including its residual, to a bf16 [M, 256] tensor using t15."""
    cfg = dict(T15_CFG, **(cfg or {}))
    M, K = x2d.shape
    assert K == 256 and x2d.is_contiguous() and x2d.dtype == _BF16
    H = pack["H"]
    assert H % cfg["BH"] == 0
    if out is None:
        out = torch.empty_like(x2d)
    _t15_kernel[(triton.cdiv(M, cfg["BM"]),)](
        x2d, pack["W12I"], pack["W3T"], pack["ln_w"], pack["ln_b"], out, M, 1e-5,
        BM=cfg["BM"],
        BH=cfg["BH"],
        C_=256,
        H=H,
        NSTAGE=cfg["NSTAGE"],
        num_warps=cfg["num_warps"],
    )
    STATS["t15_calls"] += 1
    return out


def _transition_forward_t6i(self, x):
    """Run C.Transition.forward with the exact optimization t6i.

    This repeats ef2_w4's code for T5 (cached bf16 weights) and T6 (row-block kernel). t6i runs the
    residual addmm in place, making the identical cuBLAS call without copying the pair tensor.
    """
    import ef2_w4

    if not (
        _STATE.get("t6i")
        and x.is_cuda
        and x.dtype == _BF16
        and x.shape[-1] == 256
        and not torch.is_grad_enabled()
        and self._can_use_fused_path(x)
    ):
        return _STATE["orig_transition_forward"](self, x)
    ac = torch.is_autocast_enabled("cuda")
    if not (ac and torch.get_autocast_dtype("cuda") == _BF16):
        return _STATE["orig_transition_forward"](self, x)
    fused = self._fused_swiglu
    cache = self.__dict__.setdefault("_pair_v2_t6i_wcache", {})
    key = ef2_w4._pkey(fused.W12, fused.LN_W, fused.LN_B, self.ffn.w3.weight)
    if cache.get("key") != key:
        cache.update(
            key=key,
            W12=ef2_w4._bf16c(fused.W12.detach()),
            LN_W=ef2_w4._bf16c(fused.LN_W.detach()),
            LN_B=(ef2_w4._bf16c(fused.LN_B.detach()) if fused.LN_B is not None else None),
            w3t=self.ffn.w3.weight.detach().t().to(_BF16),
        )
        STATS["t6i_cache_fill"] += 1
    x_shape = x.shape
    with torch.amp.autocast("cuda", enabled=False):
        x_2d = x.contiguous().view(-1, x_shape[-1])
        if self._chunk_size is None or x.shape[1] <= self._chunk_size:
            hidden = ef2_w4._lnlin_swiglu_fwd_rowblock(x_2d, cache["W12"], cache["LN_W"], cache["LN_B"])
        else:
            return _STATE["orig_transition_forward"](self, x)
    if _STATE.get("t6i") and x_2d.data_ptr() == x.data_ptr():
        # x is contiguous, so x_2d aliases the pair tensor and t6i accumulates directly into it.
        # This is the same cuBLAS bf16 GEMM (beta=1, C == D) that torch.addmm runs after copying x
        # to a new output. No caller reads the input after Transition (PairUpdateBlock and
        # FoldingTrunk reassign it), so the only observable difference is the skipped copy.
        out = x_2d.addmm_(hidden, cache["w3t"])
        STATS["t6i_inplace"] += 1
    else:
        out = torch.addmm(x_2d, hidden, cache["w3t"])
    return out.view(x_shape)


def _pkey(*params):
    return tuple((p.data_ptr(), p._version, p.dtype, tuple(p.shape)) for p in params if p is not None)


def pack_transition(norm, ffn):
    H = ffn.hidden_features
    W12T = ffn.w12.weight.detach().to(_BF16).t().contiguous()  # [256, 2H]: columns [0, H) are x1, the silu branch.
    # Interleave the x1 and x2 columns: even columns are x1, odd are x2.
    W12I = torch.stack([W12T[:, :H], W12T[:, H:]], dim=2).reshape(W12T.shape[0], 2 * H).contiguous()
    W3T = ffn.w3.weight.detach().to(_BF16).t().contiguous()
    ln_w = norm.weight.detach().float().contiguous()
    ln_b = norm.bias.detach().float().contiguous() if norm.bias is not None else torch.zeros_like(ln_w)
    return dict(W12I=W12I, W3T=W3T, ln_w=ln_w, ln_b=ln_b, H=H)


def _t15_face_pack(mod):
    cache = mod.__dict__.setdefault("_pair_v2_t15_face_pack", {})
    key = _pkey(mod.norm.weight, mod.norm.bias, mod.ffn.w12.weight, mod.ffn.w3.weight)
    if cache.get("key") != key:
        TR = _STATE["t15_face"]
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            W = TR.pack(
                w_ab=mod.ffn.w12.weight.detach(),
                w_o=mod.ffn.w3.weight.detach(),
                ln_w=mod.norm.weight.detach(),
                ln_b=(mod.norm.bias.detach() if mod.norm.bias is not None else torch.zeros_like(mod.norm.weight)),
                eps=mod.norm.eps,
                device=mod.ffn.w12.weight.device,
            )
        cache.clear()
        cache["key"] = key
        cache["pack"] = W
        STATS["t15_face_pack"] += 1
    return cache["pack"]


def _t15_bind_resolve(mod=None):
    """Decide once whether to launch t15 directly or through opt_core's dispatcher."""
    if _STATE["t15_bind"] is not None:
        return _STATE["t15_bind"]
    want = os.environ.get(T15_BIND_ENV, "face").strip().lower()
    if want not in ("face", "module"):
        raise ValueError(f"ef2_pair_v2: invalid {T15_BIND_ENV}={want!r}, expected face or module")
    try:
        import opt_core

        _STATE["t15_bind_core"] = getattr(opt_core, "__version__", "?")
    except ImportError:
        _STATE["t15_bind_core"] = None
    if want == "module":
        _STATE["t15_bind"], _STATE["t15_bind_reason"] = "kit_module", f"env:{T15_BIND_ENV}=module"
        return _STATE["t15_bind"]
    try:
        from opt_core.kernels import transition as TR

        if T15_BIND_WORD not in getattr(TR, "ROW_NAMES", ()):
            raise ImportError(
                f"kernel {T15_BIND_WORD} not found in opt_core {_STATE['t15_bind_core']} kernels.transition"
            )
    except ImportError as e:
        _STATE["t15_bind"], _STATE["t15_bind_reason"] = "kit_module", "core:" + str(e)[:80]
        return _STATE["t15_bind"]
    if mod is None:
        return None
    _STATE["t15_face"] = TR
    try:
        W = _t15_face_pack(mod)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            TR.transition(
                torch.zeros((8, 256), dtype=_BF16, device=mod.ffn.w12.weight.device),
                W,
                word=T15_BIND_WORD,
                residual=True,
            )
    except TR.Refusal as r:
        _STATE["t15_face"] = None
        _STATE["t15_bind"], _STATE["t15_bind_reason"] = "kit_module", "refused:" + str(getattr(r, "kind", r))[:80]
        return _STATE["t15_bind"]
    except Exception as e:
        _STATE["t15_face"] = None
        _STATE["t15_bind"], _STATE["t15_bind_reason"] = "kit_module", f"probe:{type(e).__name__}:{str(e)[:60]}"
        return _STATE["t15_bind"]
    _STATE["t15_bind"], _STATE["t15_bind_reason"] = "core_face", None
    return _STATE["t15_bind"]


def _t15_serve(mod, x2d):
    """Run t15 through opt_core's dispatcher when selected, falling back to a direct launch."""
    if _STATE["t15_bind"] is None:
        _t15_bind_resolve(mod)
    if _STATE["t15_bind"] == "core_face":
        TR = _STATE["t15_face"]
        try:
            with torch.amp.autocast("cuda", enabled=False):
                y, _sel = TR.transition(x2d, _t15_face_pack(mod), word=T15_BIND_WORD, residual=True)
            STATS["t15_face_calls"] += 1
            return y
        except TR.Refusal as r:
            STATS["t15_face_refused"] += 1
            _STATE["t15_face_refused"][str(getattr(r, "kind", "refusal"))[:60]] += 1
    pack = _pack_for(mod)
    with torch.amp.autocast("cuda", enabled=False):
        return transition_v2(x2d, pack, _STATE["cfg"])


def t15_bind_words():
    b = _STATE.get("t15_bind")
    if not b:
        return {}
    d = dict(
        bind=(
            f"core_face:{T15_BIND_WORD}"
            if b == "core_face"
            else f"kit_module:{_STATE.get('t15_bind_reason') or 'unresolved'}"
        ),
        core=str(_STATE.get("t15_bind_core") or "none"),
    )
    if _STATE["t15_face_refused"]:
        d["face_refused"] = ",".join(f"{k}={v}" for k, v in sorted(_STATE["t15_face_refused"].items()))
    return d


def _pack_for(mod):
    cache = mod.__dict__.setdefault("_pair_v2_pack", {})
    key = _pkey(mod.norm.weight, mod.norm.bias, mod.ffn.w12.weight, mod.ffn.w3.weight)
    if cache.get("key") != key:
        cache.clear()
        cache["key"] = key
        cache["pack"] = pack_transition(mod.norm, mod.ffn)
        STATS["t15_pack"] += 1
    return cache["pack"]


def _eligible(x):
    return _STATE["installed"] and x.is_cuda and x.dtype == _BF16 and x.shape[-1] == 256 and not torch.is_grad_enabled()


def _transition_forward_v2(self, x):
    if not (_eligible(x) and self._can_use_fused_path(x)):
        return _STATE["orig_transition_forward"](self, x)
    x2d = x.contiguous().view(-1, 256)
    out = _t15_serve(self, x2d)
    return out.view(x.shape)


def _pair_transition_residual_v2(pt, pair):
    if not (_eligible(pair) and isinstance(pt, MOD.PairTransition) and pt.norm.normalized_shape[0] == 256):
        return pair + pt(pair)
    x2d = pair.contiguous().view(-1, 256)
    out = _t15_serve(pt, x2d)
    STATS["t15_msa_pair_transition_calls"] += 1
    return out.view(pair.shape)


def _msa_block_forward_v2(self, m, pair, msa_attention_mask, pair_attention_mask):
    """Patched MSA block forward that applies the PairTransition residual with t15."""
    prev = self._pair_v2_prev_forward
    pt = self.pair_transition
    self.pair_transition = _ZERO_SHIM
    try:
        m, pair = prev(m, pair, msa_attention_mask, pair_attention_mask)
    finally:
        self.pair_transition = pt
    pair = _pair_transition_residual_v2(pt, pair)
    return m, pair


def _xtr_pack(pt):
    from opt_core.kernels import transition as TR

    cache = pt.__dict__.setdefault("_pair_v2_xtr_pack", {})
    key = _pkey(pt.norm.weight, pt.norm.bias, pt.ffn.w12.weight, pt.ffn.w3.weight)
    if cache.get("key") != key:
        H = pt.ffn.hidden_features
        w12 = pt.ffn.w12.weight.detach()
        cache.clear()
        cache["key"] = key
        cache["pack"] = TR.pack(
            w_a=w12[:H],
            w_b=w12[H:],
            w_o=pt.ffn.w3.weight.detach(),
            ln_w=pt.norm.weight.detach(),
            ln_b=(pt.norm.bias.detach() if pt.norm.bias is not None else torch.zeros_like(pt.norm.weight)),
            eps=pt.norm.eps,
            device=w12.device,
        )
        STATS["xtr_pack"] += 1
    return cache["pack"]


def _cc_word():
    return ("%d.%d" % tuple(torch.cuda.get_device_capability())) if torch.cuda.is_available() else ""


def _xtr_resolve(pt):
    """Pick and cache the first xtr kernel for this width that accepts an 8-row probe."""
    from opt_core.kernels import transition as TR

    c = int(pt.norm.normalized_shape[0])
    ent = _STATE["xtr_words"].get(c)
    if ent is not None:
        return ent
    ent = dict(word=None, row=None, refused={}, bias=False)
    words = XTR_WORDS.get(_cc_word(), {}).get(c, ())
    if not words:
        ent["refused"]["class"] = "no_measured_word_cc%s_c%d" % (_cc_word().replace(".", ""), c)
        _STATE["xtr_words"][c] = ent
        return ent
    if getattr(pt.ffn.w12, "bias", None) is not None or getattr(pt.ffn.w3, "bias", None) is not None:
        ent["bias"] = True
        _STATE["xtr_words"][c] = ent
        return ent
    W = _xtr_pack(pt)
    dev = pt.ffn.w12.weight.device
    x = torch.zeros((1, 8, c), dtype=_BF16, device=dev)
    n = torch.zeros((1, 8, c), dtype=_BF16, device=dev)
    for word in words:
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                _, sel = TR.transition(x, W, word=word, residual=False, x_ln=n)
        except TR.Refusal as r:
            ent["refused"][word] = r.kind
            continue
        ent["word"] = word
        ent["row"] = sel.row + ((":" + sel.variant) if sel.variant else "")
        break
    _STATE["xtr_words"][c] = ent
    return ent


def _pair_transition_forward_xtr(self, x):
    """Patched PairTransition.forward that runs opt_core's kernel on the module's own LayerNorm output.

    Falls back to the original forward if ineligible, outside XTR_ROWS, or rejected by opt_core.
    """
    prev = _STATE["orig_pair_transition_forward"]
    c = int(x.shape[-1])
    ent = _STATE["xtr_words"].get(c)
    if (
        ent is None
        or ent.get("word") is None
        or not (_STATE["xtr"] and x.is_cuda and x.dtype == _BF16 and not torch.is_grad_enabled())
        or (self._chunk_size is not None and x.shape[1] > self._chunk_size)
    ):
        STATS["xtr_fallthrough"] += 1
        return prev(self, x)
    rows = x.numel() // c
    lo, hi = XTR_ROWS.get(c, (1, 0))
    if not (lo <= rows <= hi):
        STATS["xtr_outside_window"] += 1
        return prev(self, x)
    from opt_core.kernels import transition as TR

    n = self.norm(x)  # Run upstream's LayerNorm unchanged, under the caller's autocast.
    if n.dtype != _BF16:
        n = n.to(_BF16)
    try:
        with torch.amp.autocast("cuda", enabled=False):
            y, sel = TR.transition(x, _xtr_pack(self), word=ent["word"], residual=False, x_ln=n)
    except TR.Refusal as r:
        STATS["xtr_refused"] += 1
        ent["refused"][ent["word"] + "@call"] = r.kind
        return prev(self, x)
    STATS["xtr_calls"] += 1
    STATS["xtr_c%d_calls" % c] += 1
    return y


class _ZeroShim(torch.nn.Module):
    """Stub module that returns zero, so `pair + pair_transition(pair)` leaves pair unchanged."""

    def forward(self, x):
        STATS["t15_msa_shim_calls"] += 1
        return torch.zeros((), dtype=x.dtype, device=x.device)


_ZERO_SHIM = _ZeroShim()


def install(model=None, trunk=True, msa=True, t6i=False, xtr=False):
    """Patch the Transition forwards with the selected optimizations.

    Call after ef2_opt.install, which may rebind the MSA block forwards, and before CUDA graphs
    are captured.
    """
    import ef2_srcguard  # Raise if the upstream source differs from the one these patches mirror.

    ef2_srcguard.check_many({"t15": trunk, "t15msa": msa, "t6i": t6i, "xtr": xtr})
    if xtr and msa:
        raise ValueError(
            "ef2_pair_v2.install: xtr and t15msa cannot both be enabled (xtr is for exact mode, "
            "t15msa and t16 for fast mode)."
        )
    if trunk or msa:
        base, row = select_t15_cfg()
        _STATE["cfg"] = dict(base)
        _STATE["row"] = row
    else:
        _STATE["cfg"] = dict(T15_CFG)
        _STATE["row"] = None
    _STATE["t6i"] = bool(t6i)
    if trunk or t6i:
        if _STATE["orig_transition_forward"] is None:
            _STATE["orig_transition_forward"] = C.Transition.forward
        C.Transition.forward = _transition_forward_v2 if trunk else _transition_forward_t6i
    _STATE["installed"] = True
    n_msa = 0
    enc = getattr(model, "msa_encoder", None) if model is not None else None
    if msa and enc is not None:
        for blk in enc.blocks:
            if getattr(blk, "_pair_v2_prev_forward", None) is None:
                blk._pair_v2_prev_forward = blk.forward
                blk.forward = types.MethodType(_msa_block_forward_v2, blk)
                _STATE["msa_blocks"].append(blk)
                n_msa += 1
    _STATE["t15"] = bool(trunk)
    _STATE["t15msa"] = bool(msa) and n_msa > 0
    # Decide how to launch t15 now, before any CUDA graph capture.
    if (trunk or _STATE["t15msa"]) and model is not None and _STATE["t15_bind"] is None:
        for mod in model.modules():
            ffn, norm = getattr(mod, "ffn", None), getattr(mod, "norm", None)
            if (
                isinstance(mod, (C.Transition, MOD.PairTransition))
                and isinstance(norm, torch.nn.LayerNorm)
                and tuple(norm.normalized_shape) == (256,)
                and getattr(ffn, "hidden_features", None) == 1024
                and getattr(ffn.w12, "bias", None) is None
                and ffn.w12.weight.is_cuda
            ):
                _t15_bind_resolve(mod)
                break
    n_xtr = 0
    if xtr and enc is not None:  # Select xtr kernels now, outside any CUDA graph capture.
        for mod in enc.modules():
            if isinstance(mod, MOD.PairTransition) and int(mod.norm.normalized_shape[0]) in (256, 128):
                if _xtr_resolve(mod).get("word") is not None:
                    _xtr_pack(mod)
                    n_xtr += 1
        if n_xtr and _STATE["orig_pair_transition_forward"] is None:
            _STATE["orig_pair_transition_forward"] = MOD.PairTransition.forward
            MOD.PairTransition.forward = _pair_transition_forward_xtr
    _STATE["xtr"] = bool(xtr) and n_xtr > 0
    _STATE["xtr_modules"] = n_xtr
    row = _STATE.get("row") or {}
    return dict(
        version=VERSION,
        t15_row=row.get("t15_row"),
        arch=row.get("arch"),
        smem_optin=row.get("smem_optin"),
        device=row.get("device"),
        cfg=_STATE["cfg"],
        transition="C.Transition.forward",
        msa_blocks=n_msa,
        t6i=_STATE["t6i"],
        xtr=_STATE["xtr"],
        xtr_modules=n_xtr,
        xtr_words=xtr_words(),
        t15_bind=t15_bind_words(),
    )


def uninstall(model=None):
    if _STATE["orig_transition_forward"] is not None:
        C.Transition.forward = _STATE["orig_transition_forward"]
        _STATE["orig_transition_forward"] = None
    if _STATE["orig_pair_transition_forward"] is not None:
        MOD.PairTransition.forward = _STATE["orig_pair_transition_forward"]
        _STATE["orig_pair_transition_forward"] = None
    _STATE["t6i"] = _STATE["t15"] = _STATE["t15msa"] = _STATE["xtr"] = False
    _STATE["xtr_words"].clear()
    _STATE["xtr_modules"] = 0
    _STATE["t15_bind"] = _STATE["t15_bind_reason"] = _STATE["t15_face"] = None
    _STATE["t15_face_refused"].clear()
    for blk in _STATE["msa_blocks"]:
        prev = blk.__dict__.pop("_pair_v2_prev_forward", None)
        if prev is not None:
            blk.forward = prev
    _STATE["msa_blocks"].clear()
    _STATE["installed"] = False
    return dict(version=VERSION, installed=False)


def stats():
    d = dict(STATS)
    if _STATE.get("xtr_words"):
        d["xtr_words"] = xtr_words()
    return d


def xtr_words():
    return {
        c: dict(word=e.get("word"), row=e.get("row"), refused=dict(e.get("refused", {})), bias=bool(e.get("bias")))
        for c, e in _STATE.get("xtr_words", {}).items()
    }


def levers_on():
    return {k: bool(_STATE.get(k)) and bool(_STATE["installed"]) for k in ("t15", "t15msa", "t6i", "xtr")}


def describe():
    return dict(
        version=VERSION,
        levers=dict(
            t15="fast: fused Transition kernel (C.Transition)",
            t15msa="fast: MSA-block PairTransition using the t15 kernel",
            t6i="exact: in-place residual addmm",
            xtr="exact: MSA-module PairTransition using the shared opt_core transition kernels",
        ),
        installed=_STATE["installed"],
        on=levers_on(),
        xtr=_STATE.get("xtr"),
        xtr_modules=_STATE.get("xtr_modules"),
        xtr_words=xtr_words(),
        t15_row=_STATE.get("row"),
        t6i=_STATE.get("t6i"),
        msa_blocks=len(_STATE["msa_blocks"]),
        cfg=_STATE.get("cfg"),
        rows=[(r["name"], f"cc>={r['min_cc'][0]}.{r['min_cc'][1]}", r["min_smem_optin"], r["cfg"]) for r in T15_ROWS],
    )
