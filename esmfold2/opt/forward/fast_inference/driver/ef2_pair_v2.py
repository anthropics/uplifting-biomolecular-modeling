"""Run ESMFold2's pair transition layers through opt_core's transition kernels.

Call install() after ef2_opt.install, which rebinds the MSA block forwards.

The `xtr` path runs upstream's LayerNorm unfused so that `exact` mode can match upstream bitwise.
"""

import collections
import math
import os
import sys
import types

import torch

import transformers.models.esmfold2.modeling_esmfold2_common as C
import transformers.models.esmfold2.modeling_esmfold2 as MOD

VERSION = "pair_v2.2.0"
STATS = collections.Counter()
_BF16 = torch.bfloat16
WORD_ENV = "EF2_PAIR_WORD"
MODE_ENV = "ESMFOLD2_OPT"
TIER_OF_MODE = {"fast": "fast", "big": "big", "exact": "exact"}
DEFAULT_WORD = "fast"
_STATE = dict(
    installed=False,
    orig_transition_forward=None,
    orig_pair_transition_forward=None,
    msa_blocks=[],
    t15=False,
    t15msa=False,
    xtr=False,
    xtr_modules=0,
    word=None,
    core=None,
    face=None,
    rows=collections.Counter(),
    refused=collections.Counter(),
    printed=set(),
)


def bound_word():
    """Return the kernel or mode name from EF2_PAIR_WORD, else ESMFOLD2_OPT, else `fast`."""
    if _STATE["word"] is None:
        _STATE["word"] = (os.environ.get(WORD_ENV) or "").strip() or TIER_OF_MODE.get(
            (os.environ.get(MODE_ENV) or "").strip().lower(), DEFAULT_WORD
        )
    return _STATE["word"]


def _face():
    if _STATE["face"] is None:
        import opt_core
        from opt_core.kernels import transition as TR

        _STATE["core"] = getattr(opt_core, "__version__", "?")
        _STATE["face"] = TR
    return _STATE["face"]


def _pkey(*params):
    return tuple((p.data_ptr(), p._version, p.dtype, tuple(p.shape)) for p in params if p is not None)


def _pack(mod, cache_name="_pair_v2_face_pack"):
    """Return the module's packed opt_core weights, cached on the module."""
    TR = _face()
    cache = mod.__dict__.setdefault(cache_name, {})
    key = _pkey(mod.norm.weight, mod.norm.bias, mod.ffn.w12.weight, mod.ffn.w3.weight)
    if cache.get("key") != key:
        H = mod.ffn.hidden_features
        w12 = mod.ffn.w12.weight.detach()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            W = TR.pack(
                w_a=w12[:H],
                w_b=w12[H:],
                w_o=mod.ffn.w3.weight.detach(),
                ln_w=mod.norm.weight.detach(),
                ln_b=(mod.norm.bias.detach() if mod.norm.bias is not None else torch.zeros_like(mod.norm.weight)),
                eps=mod.norm.eps,
                device=w12.device,
            )
        cache.clear()
        cache["key"] = key
        cache["pack"] = W
        STATS["packs"] += 1
    return cache["pack"]


def _n_tokens(x, rows):
    if x.dim() >= 3 and x.shape[-2] == x.shape[-3]:
        return int(x.shape[-2])
    return max(1, int(math.isqrt(max(1, rows))))


def _name_once(key, text):
    if key not in _STATE["printed"]:
        _STATE["printed"].add(key)
        print(f"[esmfold2-opt] NOTE pair: {text}", file=sys.stderr, flush=True)


def serve(mod, x, *, residual, kind, x_ln=None):
    """Run `mod` on x [..., c] via opt_core, or return None to fall back."""
    c = int(x.shape[-1])
    x2d = x.contiguous().view(-1, c)
    rows = x2d.shape[0]
    TR = _face()
    capturing = bool(torch.cuda.is_current_stream_capturing())
    fam, form = ("esmpair", "esmfused") if residual else ("pair", "swiglu")
    kw = dict(
        c=c,
        hidden=int(mod.ffn.hidden_features),
        n_tokens=_n_tokens(x, rows),
        dtype="bf16",
        direction="fwd",
        timing=("graph" if capturing else "eager"),
        family=fam,
        residual=residual,
        device=x.device,
        capture=capturing,
        rows_count=rows,
        ln_given=(x_ln is not None),
        form=form,
    )
    try:
        sel = TR.select(bound_word(), **kw)
        if sel.row in TR.STOCK_ROWS:
            STATS[f"{kind}_stock_by_name"] += 1
            _STATE["refused"][f"{kind}:cell_names_{sel.row}"] += 1
            _name_once(
                ("stock", kind, sel.row),
                f"mode {bound_word()} uses the original module for {kind} at this size ({sel.row})",
            )
            return None
        arm = sel.row + ((":" + sel.variant) if sel.variant else "")
        with torch.amp.autocast("cuda", enabled=False):
            y, _ = TR.transition(
                x2d if x_ln is None else x2d,
                _pack(mod),
                word=arm,
                residual=residual,
                x_ln=(None if x_ln is None else x_ln.contiguous().view(-1, c)),
                n_tokens=kw["n_tokens"],
                family=fam,
                timing=kw["timing"],
                capture=capturing,
                form=form,
            )
    except TR.Refusal as r:
        kindw = str(getattr(r, "kind", "refusal"))[:72]
        STATS[f"{kind}_refused"] += 1
        _STATE["refused"][f"{kind}:{kindw}"] += 1
        if (
            not kindw.startswith(("exact_vouch_below", "flash_sm90a:init_during_capture"))
            or os.environ.get("MODEL_OPT_VERBOSE") == "1"
        ):
            _name_once(
                ("refused", kind, kindw),
                f"the fused transition kernel was not used here, so a fallback runs instead ({kind}, "
                f"rows={rows}, c={c}: {kindw}).",
            )
        return None
    _STATE["rows"][f"{kind}:{arm}"] += 1
    return y.view(x.shape)


def _eligible(x):
    return (
        _STATE["installed"]
        and x.is_cuda
        and x.dtype == _BF16
        and x.shape[-1] == 256
        and x.numel() > 0
        and not torch.is_grad_enabled()
    )


def _servable(mod):
    ffn, norm = getattr(mod, "ffn", None), getattr(mod, "norm", None)
    return (
        ffn is not None
        and isinstance(norm, torch.nn.LayerNorm)
        and tuple(norm.normalized_shape) == (256,)
        and norm.weight is not None
        and getattr(ffn, "hidden_features", None) == 1024
        and getattr(ffn.w12, "bias", None) is None
        and getattr(ffn.w3, "bias", None) is None
    )


def _transition_forward_v2(self, x):
    """Compute x + ffn(norm(x)) via opt_core, or fall back to the previous forward."""
    if not (_eligible(x) and _servable(self) and self._can_use_fused_path(x)):
        STATS["t15_fallthrough"] += 1
        return _STATE["orig_transition_forward"](self, x)
    y = serve(self, x, residual=True, kind="t15")
    if y is None:
        return _STATE["orig_transition_forward"](self, x)
    STATS["t15_calls"] += 1
    return y


def _pair_transition_residual_v2(pt, pair):
    """Compute pair + pt(pair), using opt_core when eligible."""
    if not (_eligible(pair) and isinstance(pt, MOD.PairTransition) and _servable(pt)):
        return pair + pt(pair)
    y = serve(pt, pair, residual=True, kind="t15msa")
    if y is None:
        return pair + pt(pair)
    STATS["t15_msa_pair_transition_calls"] += 1
    return y


def _msa_block_forward_v2(self, m, pair, msa_attention_mask, pair_attention_mask):
    """Run the block without its pair transition, then apply that transition fused with the residual add."""
    prev = self._pair_v2_prev_forward
    pt = self.pair_transition
    self.pair_transition = _ZERO_SHIM
    try:
        m, pair = prev(m, pair, msa_attention_mask, pair_attention_mask)
    finally:
        self.pair_transition = pt
    pair = _pair_transition_residual_v2(pt, pair)
    return m, pair


def _pair_transition_forward_xtr(self, x):
    """Run upstream's LayerNorm, then the SwiGLU projection through opt_core when eligible."""
    prev = _STATE["orig_pair_transition_forward"]
    c = int(x.shape[-1])
    if not (
        _STATE["xtr"]
        and x.is_cuda
        and x.dtype == _BF16
        and x.numel() > 0
        and not torch.is_grad_enabled()
        and c in (256, 128)
        and getattr(self.ffn.w12, "bias", None) is None
        and getattr(self.ffn.w3, "bias", None) is None
    ) or (self._chunk_size is not None and x.shape[1] > self._chunk_size):
        STATS["xtr_fallthrough"] += 1
        return prev(self, x)
    n = self.norm(x)
    if n.dtype != _BF16:
        n = n.to(_BF16)  # Match autocast's bf16 cast at the input of ffn.w12.
    y = serve(self, x, residual=False, kind="xtr", x_ln=n)
    if y is None:
        STATS["xtr_fallthrough"] += 1
        return prev(self, x)
    STATS["xtr_calls"] += 1
    STATS["xtr_c%d_calls" % c] += 1
    return y


class _ZeroShim(torch.nn.Module):
    def forward(self, x):
        STATS["t15_msa_shim_calls"] += 1
        return torch.zeros((), dtype=x.dtype, device=x.device)


_ZERO_SHIM = _ZeroShim()


def install(model=None, trunk=True, msa=True, xtr=False, **legacy):
    """Patch the transition layers chosen by `trunk`, `msa` and `xtr`, and return a summary."""
    import ef2_srcguard  # Fail if upstream's source differs from what these patches expect.

    ef2_srcguard.check_many({"t15": trunk, "t15msa": msa, "xtr": xtr})
    if xtr and msa:
        raise ValueError(
            "ef2_pair_v2.install: xtr and t15msa cannot both be enabled (xtr is for exact mode, "
            "t15msa and t16 for fast mode)."
        )
    TR = _face()
    word = bound_word()
    if word not in tuple(TR.TIER_WORDS) and word.split(":")[0].split("@")[0] not in TR.ROW_NAMES:
        raise ValueError(
            f"ef2_pair_v2: invalid {WORD_ENV}={word!r}, expected one of {TR.TIER_WORDS} or a kernel name "
            "from opt_core.kernels.transition"
        )
    if trunk:
        if _STATE["orig_transition_forward"] is None:
            _STATE["orig_transition_forward"] = C.Transition.forward
        C.Transition.forward = _transition_forward_v2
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
    n_pack = 0
    if (trunk or _STATE["t15msa"]) and model is not None:  # Build weight packs eagerly, before any graph capture.
        with torch.no_grad():
            for mod in model.modules():
                if (
                    isinstance(mod, (C.Transition, MOD.PairTransition))
                    and _servable(mod)
                    and mod.ffn.w12.weight.is_cuda
                ):
                    _pack(mod)
                    n_pack += 1
    n_xtr = 0
    if xtr and enc is not None:
        with torch.no_grad():
            for mod in enc.modules():
                if (
                    isinstance(mod, MOD.PairTransition)
                    and int(mod.norm.normalized_shape[0]) in (256, 128)
                    and getattr(mod.ffn.w12, "bias", None) is None
                    and mod.ffn.w12.weight.is_cuda
                ):
                    _pack(mod)
                    n_xtr += 1
        if n_xtr and _STATE["orig_pair_transition_forward"] is None:
            _STATE["orig_pair_transition_forward"] = MOD.PairTransition.forward
            MOD.PairTransition.forward = _pair_transition_forward_xtr
    _STATE["xtr"] = bool(xtr) and n_xtr > 0
    _STATE["xtr_modules"] = n_xtr
    return dict(
        version=VERSION,
        word=word,
        core=_STATE["core"],
        provider="opt_core.kernels.transition",
        transition=("C.Transition.forward" if trunk else None),
        msa_blocks=n_msa,
        packed=n_pack,
        xtr=_STATE["xtr"],
        xtr_modules=n_xtr,
    )


def uninstall(model=None):
    if _STATE["orig_transition_forward"] is not None:
        C.Transition.forward = _STATE["orig_transition_forward"]
        _STATE["orig_transition_forward"] = None
    if _STATE["orig_pair_transition_forward"] is not None:
        MOD.PairTransition.forward = _STATE["orig_pair_transition_forward"]
        _STATE["orig_pair_transition_forward"] = None
    _STATE["t15"] = _STATE["t15msa"] = _STATE["xtr"] = False
    _STATE["xtr_modules"] = 0
    _STATE["word"] = None
    _STATE["rows"].clear()
    _STATE["refused"].clear()
    _STATE["printed"].clear()
    for blk in _STATE["msa_blocks"]:
        prev = blk.__dict__.pop("_pair_v2_prev_forward", None)
        if prev is not None:
            blk.forward = prev
    _STATE["msa_blocks"].clear()
    _STATE["installed"] = False
    return dict(version=VERSION, installed=False)


def stats():
    d = dict(STATS)
    if _STATE["rows"]:
        d["rows"] = dict(_STATE["rows"])
    if _STATE["refused"]:
        d["refused"] = dict(_STATE["refused"])
    return d


def bind_words():
    ev = {
        "word": str(bound_word()),
        "provider": "opt_core.kernels.transition",
        "core": str(_STATE.get("core") or "none"),
    }
    if _STATE["rows"]:
        ev["rows"] = ",".join(f"{k}={v}" for k, v in sorted(_STATE["rows"].items()))
    if _STATE["refused"]:
        ev["refused"] = ",".join(f"{k}={v}" for k, v in sorted(_STATE["refused"].items()))
    return ev


t15_bind_words = bind_words
xtr_words = bind_words


def levers_on():
    return {k: bool(_STATE.get(k)) and bool(_STATE["installed"]) for k in ("t15", "t15msa", "xtr")}


def describe():
    return dict(
        version=VERSION,
        levers=dict(
            t15="fast / big: runs C.Transition through the shared transition kernel, with the residual add fused",
            t15msa="fast / big: runs the MSA-block PairTransition and its residual add through the same fused kernel",
            xtr=(
                "exact: runs the MSA-module PairTransition through the shared transition kernel, "
                "after the original LayerNorm"
            ),
        ),
        installed=_STATE["installed"],
        on=levers_on(),
        word=bound_word(),
        core=_STATE.get("core"),
        xtr=_STATE.get("xtr"),
        xtr_modules=_STATE.get("xtr_modules"),
        msa_blocks=len(_STATE["msa_blocks"]),
        rows=dict(_STATE["rows"]),
        refused=dict(_STATE["refused"]),
    )
