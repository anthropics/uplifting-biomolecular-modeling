"""Run ESMFold2's Transition and PairTransition modules on opt_core's transition kernels.

Calls that the kernels reject fall back to the original forward and are counted in STATS.
"""

import collections
import math
import os
import sys

import torch

VERSION = "transition_cute.2.2"
WORD_ENV = "EF2_T16_WORD"  # Kernel or mode name that overrides the default kernel choice.
MEMO_ENV = "EF2_T16_MEMO"
MEMO_WORDS = ("big",)  # Modes that memoize the kernel choice per shape by default.
MODE_ENV = "ESMFOLD2_OPT"
TIER_OF_MODE = {"fast": "fast", "big": "big", "exact": "exact"}
DEFAULT_WORD = "fast"
FAMILY, FORM = "esmpair", "esmfused"
PAIR_FAMILY = "pair"  # Used for PairTransition, which adds no residual.
STATS = collections.Counter()
_BF16 = torch.bfloat16
_STATE = dict(
    installed=False,
    orig_transition_forward=None,
    orig_pair_transition_forward=None,
    trunk=False,
    msa=False,
    word=None,
    core=None,
    face=None,
    rows=collections.Counter(),
    refused=collections.Counter(),
    printed=set(),
    memo={},
    memo_on=None,
)


def _C():
    import transformers.models.esmfold2.modeling_esmfold2_common as C

    return C


def _MOD():
    import transformers.models.esmfold2.modeling_esmfold2 as MOD

    return MOD


def bound_word():
    """Return EF2_T16_WORD, else the current mode's name, else `fast`."""
    if _STATE["word"] is None:
        w = (os.environ.get(WORD_ENV) or "").strip() or TIER_OF_MODE.get(
            (os.environ.get(MODE_ENV) or "").strip().lower(), DEFAULT_WORD
        )
        _STATE["word"] = w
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


def _face_pack_for(mod):
    """Return packed weights for a module, cached by parameter identity and version."""
    cache = mod.__dict__.setdefault("_transition_cute_face_pack", {})
    key = _pkey(mod.norm.weight, mod.norm.bias, mod.ffn.w12.weight, mod.ffn.w3.weight)
    if cache.get("key") != key:
        TR = _face()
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
        STATS["face_packs"] += 1
    return cache["pack"]


def _servable(mod):
    """Check for LayerNorm(256) and a bias-free SwiGLU MLP with hidden size 1024."""
    ffn, norm = getattr(mod, "ffn", None), getattr(mod, "norm", None)
    return (
        ffn is not None
        and isinstance(norm, torch.nn.LayerNorm)
        and tuple(norm.normalized_shape) == (256,)
        and norm.weight is not None
        and getattr(ffn, "hidden_features", None) == 1024
        and tuple(ffn.w12.weight.shape) == (2048, 256)
        and tuple(ffn.w3.weight.shape) == (256, 1024)
        and ffn.w12.bias is None
        and ffn.w3.bias is None
    )


def _eligible(mod, x):
    return (
        _STATE["installed"]
        and x.is_cuda
        and x.dtype == _BF16
        and x.shape[-1] == 256
        and x.numel() > 0
        and not torch.is_grad_enabled()
        and mod.ffn.w12.weight.is_cuda
        and _servable(mod)
    )


def _n_tokens(x, rows):
    if x.dim() >= 3 and x.shape[-2] == x.shape[-3]:
        return int(x.shape[-2])
    return max(1, int(math.isqrt(max(1, rows))))


def memo_on():
    """Return whether kernel choices are memoized per shape."""
    word = bound_word()
    hit = _STATE["memo_on"]
    if hit is None or hit[0] != word:
        v = (os.environ.get(MEMO_ENV) or "").strip()
        live = False if v == "0" else (True if v == "1" else word in MEMO_WORDS)
        hit = _STATE["memo_on"] = (word, live)
    return hit[1]


def _serve_memoised(TR, x2d, W, ent, residual, form):
    """Run a cached kernel selection, using `transition` if opt_core lacks `_dispatch`."""
    sel, roww = ent
    serve = getattr(TR, "_dispatch", None)
    if serve is not None:
        y, _s = serve(x2d, W, sel, roww, residual, None, None, None, None, form)
        return y
    y, _s = TR.transition(
        x2d,
        W,
        word=roww,
        residual=residual,
        n_tokens=getattr(sel, "n_tokens", None),
        family=(FAMILY if residual else PAIR_FAMILY),
        form=form,
        timing="eager",
        capture=False,
    )
    return y


def _name_once(key, text):
    if key not in _STATE["printed"]:
        _STATE["printed"].add(key)
        print(f"[esmfold2-opt] NOTE t16: {text}", file=sys.stderr, flush=True)


def _run(mod, x, residual, kind):
    """Run one call through opt_core, or return None to use the original forward."""
    x2d = x.contiguous().view(-1, 256)
    rows = x2d.shape[0]
    TR = _face()
    capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
    fam, form = (FAMILY, FORM) if residual else (PAIR_FAMILY, "swiglu")
    timing = "graph" if capturing else "eager"
    n_tok = _n_tokens(x, rows)
    # Skip the memo during CUDA graph capture, when opt_core may substitute another kernel.
    mkey = (
        (bound_word(), fam, form, bool(residual), int(n_tok), int(rows), str(x.device))
        if (memo_on() and not capturing)
        else None
    )
    ent = _STATE["memo"].get(mkey) if mkey is not None else None
    if ent is not None:
        if ent[0] == "stock":
            STATS["face_refused"] += 1
            STATS["memo_hits"] += 1
            _STATE["refused"][f"{kind}:cell_names_{ent[1]}"] += 1
            return None
        try:
            with torch.amp.autocast("cuda", enabled=False):
                y = _serve_memoised(TR, x2d, _face_pack_for(mod), ent[1:], residual, form)
        except TR.Refusal:  # Forget the cached kernel and select again below.
            _STATE["memo"].pop(mkey, None)
            STATS["memo_dropped"] += 1
        else:
            STATS["face_calls"] += 1
            STATS["memo_hits"] += 1
            _STATE["rows"][f"{kind}:{ent[2]}"] += 1
            return y.view(x.shape)
    try:
        sel = TR.select(bound_word(), c=256, hidden=1024, n_tokens=n_tok, dtype="bf16", direction="fwd", timing=timing, family=fam, residual=residual,
                        device=x.device, capture=capturing, rows_count=rows, form=form)
        if sel.row in TR.STOCK_ROWS:
            STATS["face_refused"] += 1
            _STATE["refused"][f"{kind}:cell_names_{sel.row}"] += 1
            _name_once(
                ("stock", kind, sel.row),
                f"mode {bound_word()} uses the original module for {kind} at this size ({sel.row})",
            )
            if mkey is not None:
                _STATE["memo"][mkey] = ("stock", sel.row)
                STATS["memo_classes"] += 1
            return None
        roww = sel.row + ((":" + sel.variant) if getattr(sel, "variant", None) else "")
        with torch.amp.autocast("cuda", enabled=False):
            y, _sel = TR.transition(
                x2d,
                _face_pack_for(mod),
                word=roww,
                residual=residual,
                n_tokens=n_tok,
                family=fam,
                form=form,
                timing=timing,
                capture=capturing,
            )
    except TR.Refusal as r:
        if capturing and "CUDA_out_of_memory" in str(r.kind):
            # Re-raise, since the fallback would build its cached weights inside this capture, which
            # may never fill them.
            raise r.__context__ from None
        kindw = str(getattr(r, "kind", "refusal"))[:72]
        STATS["face_refused"] += 1
        _STATE["refused"][f"{kind}:{kindw}"] += 1
        _name_once(
            ("refused", kind, kindw),
            f"the transition dispatcher does not support word={bound_word()} for {kind} calls (rows={rows}): {kindw}. "
            "Falling back to the original module.",
        )
        return None
    # Memoize only if opt_core ran the selected kernel.
    if mkey is not None and _sel is not None and getattr(_sel, "row", None) == sel.row:
        _STATE["memo"][mkey] = ("serve", _sel, roww)
        STATS["memo_classes"] += 1
    STATS["face_calls"] += 1
    _STATE["rows"][f"{kind}:{roww}"] += 1
    return y.view(x.shape)


def _transition_forward_cute(self, x):
    if not (_eligible(self, x) and self._can_use_fused_path(x)):
        STATS["fallthrough_transition"] += 1
        return _STATE["orig_transition_forward"](self, x)
    y = _run(self, x, residual=True, kind="transition")
    if y is None:
        STATS["fallthrough_transition"] += 1
        return _STATE["orig_transition_forward"](self, x)
    STATS["transition_calls"] += 1
    return y


def _pair_transition_forward_cute(self, x):
    if not _eligible(self, x):
        STATS["fallthrough_pair_transition"] += 1
        return _STATE["orig_pair_transition_forward"](self, x)
    y = _run(self, x, residual=False, kind="pair_transition")
    if y is None:
        STATS["fallthrough_pair_transition"] += 1
        return _STATE["orig_pair_transition_forward"](self, x)
    STATS["pair_transition_calls"] += 1
    return y


def install(model=None, trunk=True, msa=True, prepack=True):
    """Patch the Transition and PairTransition forwards and prepack their weights.

    Idempotent.
    """
    import ef2_srcguard  # These forwards reimplement upstream's, so check the upstream source first.

    ef2_srcguard.check("t16")
    TR = _face()
    word = bound_word()
    if word not in tuple(TR.TIER_WORDS) + tuple(TR.ROW_NAMES) and word.split(":")[0].split("@")[0] not in TR.ROW_NAMES:
        raise ValueError(
            f"ef2_transition_cute: invalid {WORD_ENV}={word!r}, expected one of {TR.TIER_WORDS} or a kernel name "
            "from opt_core.kernels.transition"
        )
    C, MOD = _C(), _MOD()
    if trunk:
        if _STATE["orig_transition_forward"] is None:
            _STATE["orig_transition_forward"] = C.Transition.forward
        # Reapply the patch on every install, because ef2_w4.enable overwrites Transition.forward.
        C.Transition.forward = _transition_forward_cute
    if msa and _STATE["orig_pair_transition_forward"] is None:
        _STATE["orig_pair_transition_forward"] = MOD.PairTransition.forward
        MOD.PairTransition.forward = _pair_transition_forward_cute
    _STATE["installed"] = True
    n_pack = dict(transition=0, pair_transition=0, skipped=0)
    if prepack and model is not None:
        with torch.no_grad():
            for m in model.modules():
                kind = (
                    "transition"
                    if (trunk and isinstance(m, C.Transition))
                    else ("pair_transition" if (msa and isinstance(m, MOD.PairTransition)) else None)
                )
                if kind is None:
                    continue
                if _servable(m) and m.ffn.w12.weight.is_cuda:
                    _face_pack_for(m)
                    n_pack[kind] += 1
                else:
                    n_pack["skipped"] += 1
    _STATE["trunk"], _STATE["msa"] = bool(trunk) or _STATE.get("trunk", False), bool(msa) or _STATE.get("msa", False)
    STATS["packed_transition"], STATS["packed_pair_transition"], STATS["packed_skipped"] = (
        n_pack["transition"],
        n_pack["pair_transition"],
        n_pack["skipped"],
    )
    return dict(
        version=VERSION,
        transition=bool(trunk),
        pair_transition=bool(msa),
        packed=n_pack,
        word=word,
        core=_STATE["core"],
        provider="opt_core.kernels.transition",
    )


def uninstall(model=None):
    C, MOD = _C(), _MOD()
    if _STATE["orig_transition_forward"] is not None:
        C.Transition.forward = _STATE["orig_transition_forward"]
        _STATE["orig_transition_forward"] = None
    if _STATE["orig_pair_transition_forward"] is not None:
        MOD.PairTransition.forward = _STATE["orig_pair_transition_forward"]
        _STATE["orig_pair_transition_forward"] = None
    if model is not None:
        for m in model.modules():
            m.__dict__.pop("_transition_cute_face_pack", None)
    _STATE["installed"] = False
    _STATE["word"] = None
    _STATE["rows"].clear()
    _STATE["refused"].clear()
    _STATE["printed"].clear()
    _STATE["memo"].clear()
    _STATE["memo_on"] = None
    _STATE["trunk"] = _STATE["msa"] = False
    return dict(version=VERSION, installed=False)


def levers_on():
    C, MOD = _C(), _MOD()
    live = (
        _STATE["installed"]
        and (not _STATE.get("trunk") or C.Transition.forward is _transition_forward_cute)
        and (not _STATE.get("msa") or MOD.PairTransition.forward is _pair_transition_forward_cute)
    )
    return {"t16": bool(live)}


def kernel_evidence():
    """Return key=value fields describing the kernel choice and call counts."""
    ev = {
        "word": str(bound_word()),
        "provider": "opt_core.kernels.transition",
        "core": str(_STATE.get("core") or "none"),
        "family": f"{FAMILY}+{FORM}",
    }
    if memo_on():
        ev["memo"] = "per_class"
    if _STATE["rows"]:
        ev["rows"] = ",".join(f"{k}={v}" for k, v in sorted(_STATE["rows"].items()))
    if _STATE["refused"]:
        ev["refused"] = ",".join(f"{k}={v}" for k, v in sorted(_STATE["refused"].items()))
    return ev


def describe():
    d = dict(
        version=VERSION,
        installed=_STATE["installed"],
        levers=levers_on(),
        stats=dict(STATS),
        word=bound_word(),
        core=_STATE.get("core"),
        rows=dict(_STATE["rows"]),
        refused=dict(_STATE["refused"]),
    )
    if memo_on():
        d.update(memo="per_class", memo_classes=len(_STATE["memo"]))
    return d


def stats():
    return dict(STATS)
