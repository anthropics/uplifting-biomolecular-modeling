"""Run RoseTTAFold3's triangle multiplication on kernels from `opt_core.kernels.trimul`.

The `fast` component runs a fused TriMul kernel in place of upstream's module. The `xmul` component
proxies `attention.cuet` so that upstream's cuEquivariance call runs on a bit-identical kernel where
the kernel table names one for the GPU and size. Calls that no kernel handles run upstream code and
are counted.

With `xmul`, calls go to cuEquivariance when N is at most its fallback threshold
(`CUEQ_TRIMUL_FALLBACK_THRESHOLD`, read from the loaded module). Below that, it runs its PyTorch
reference path, which no kernel reproduces bit for bit. The `fast` component has its own
minimum size.
"""

import os
import re
import sys

COMPONENT_WORDS = {
    "fast": ("v4", "tx_sm90a", "esm_v5_fwd", "esm_v61", "fast", "big"),
    "xmul": ("exact", "eager", "esm_v5_fwd", "esm_v61", "cueq"),
}
EXACT_TIER_CLASSES = ("bitwise", "stock")
DEFAULT_WORD = {c: w[0] for c, w in COMPONENT_WORDS.items()}
PREFIX = "[fpf_rf3 trimul]"
STOCK_ROWS = ("cueq", "torch_math")  # Kernel names that mean running the upstream op.

STATE = {
    "fast": {"word": DEFAULT_WORD["fast"], "on": False},
    "xmul": {"word": DEFAULT_WORD["xmul"], "on": False},
}
_SEL = {}  # Memoized kernel selections from `_select`.
PAIR_SITE = (128, 128)  # (d_pair, d_hidden) of the main pair track.
CENSUS = {"fast": {}, "xmul": {}}
ERRORS = {"n": 0, "first": None}
_ORIG = {}
_PROC = {}


class WordError(ValueError):
    """Raised for an option that is not in `COMPONENT_WORDS`."""


class Declined(Exception):
    """Raised when no fused kernel handles a call, so upstream code runs instead."""

    def __init__(self, word):
        Exception.__init__(self, word)
        self.word = word


def parse_component(token: str):
    """Parse "component.option" as (component, option), or (None, None) for an unknown component."""
    base, dot, word = str(token).partition(".")
    if base not in COMPONENT_WORDS:
        return None, None
    if not dot:
        return base, None
    if word not in COMPONENT_WORDS[base]:
        raise WordError(
            f"invalid value {word!r} in FPF optimization {token!r}, expected one of {COMPONENT_WORDS[base]} "
            f"(format: {base}.<value>)"
        )
    return base, word


def strip_components(arm: str):
    """Strip this module's component options from a "+"-joined spec and return (spec, options)."""
    body, at, tail = arm.partition("@")
    words = {"fast": None, "xmul": None}
    keep = []
    for p in [x for x in body.split("+") if x]:
        base, word = parse_component(p)
        if base is None:
            keep.append(p)
            continue
        if base == "fast":
            words["fast"] = word
            keep.append("fast")
        else:
            words["xmul"] = word or DEFAULT_WORD["xmul"]
    out = "+".join(keep)
    if not out:
        out = "stock"
    return out + (at + tail if at else ""), words


def _T():
    from opt_core.kernels import trimul as T

    return T


def _stock():
    """Return upstream's cuEquivariance triangle_multiplicative_update, or None if unavailable."""
    if "stock" in _ORIG:
        return _ORIG["stock"]
    fn = None
    try:
        A = sys.modules.get("rf3.model.layers.attention")
        obj = getattr(A, "cuet", None) if A is not None else None
        while obj is not None and hasattr(obj, "_real"):
            obj = obj._real
        fn = getattr(obj, "triangle_multiplicative_update", None) if obj is not None else None
        if fn is None:
            import cuequivariance_torch as cqt

            fn = cqt.triangle_multiplicative_update
    except Exception:
        fn = None
    _ORIG["stock"] = fn
    return fn


def cueq_fallback_threshold(default=100):
    """Return cuEquivariance's small-N fallback threshold, or `default` if it is unavailable.

    This is cuEquivariance's own small-N rule:
    `cuequivariance_ops_torch.triangle_multiplicative_update.CUEQ_TRIMUL_FALLBACK_THRESHOLD` — at N
    <= it the STOCK op takes the library's torch reference path (`_tri_mul_torch`), not the
    CUDA kernels the provider's exact rows reproduce bit for bit.
    """
    if "thr" in _PROC:
        return _PROC["thr"]
    m = sys.modules.get("cuequivariance_ops_torch.triangle_multiplicative_update")
    if m is None:
        try:
            import importlib

            m = importlib.import_module("cuequivariance_ops_torch.triangle_multiplicative_update")
        except Exception:
            m = None
    t = getattr(m, "CUEQ_TRIMUL_FALLBACK_THRESHOLD", None) if m is not None else None
    _PROC["thr"] = int(t) if isinstance(t, int) else int(default)
    return _PROC["thr"]


def _facts(x, C, D, direction):
    """Return the call properties used to select a kernel."""
    T = _T()
    dev = str(x.device)
    cc = _PROC.get(("cc", dev))
    if cc is None:
        cc = _PROC[("cc", dev)] = tuple(T._device_cc(x))
    if "stack" not in _PROC:
        _PROC["stack"] = T.stack_word(x)
    prec, _cdt = T.call_precision(x)
    return cc, prec, int(C), int(D), int(x.shape[-2]), "out" if str(direction).startswith("out") else "in"


def _admit(T, sel, facts, residual, batch):
    cc, prec, C, D, N, _d = facts
    T.admits(
        sel.row,
        cc,
        prec,
        C,
        D,
        N,
        residual=residual,
        batch=batch,
        has_cueq=(True if _stock() is not None else None),
        abi=(T.tx_abi_tag() if sel.row.startswith("tx_sm90a") else None),
    )


def _select(comp, facts, residual=False, batch=1, capturing=False):
    """Select and memoize a kernel for a call, falling back if a kernel is rejected."""
    T = _T()
    cc, prec, C, D, N, direction = facts
    word = STATE[comp]["word"]
    ctx = "capture" if capturing else "eager"
    key = (comp, word, tuple(cc), prec, C, D, N, direction) + ((ctx,) if word == "eager" else ())
    ent = _SEL.get(key)
    if ent is not None:
        return ent
    has_cueq = True if _stock() is not None else None
    asked = word
    if word == "eager":  # The `eager` option acts like `exact` but uses cuEquivariance during CUDA graph capture.
        asked = "cueq" if capturing else "exact"
        if capturing and has_cueq is False:
            asked = "torch_math"
    kw = dict(word=asked, stack=_PROC.get("stack"), has_cueq=has_cueq)
    refusal = None
    try:
        sel = T.select(cc, prec, C, D, N, direction, **kw)
        _admit(T, sel, facts, residual, batch)
    except T.Refusal as r:
        refusal = r
        fb = r.fallback or "cueq"
        try:
            sel = T.select(cc, prec, C, D, N, direction, **dict(kw, word=fb))
            _admit(T, sel, facts, residual, batch)
        except T.Refusal as r2:
            refusal = r2 if r2.row else refusal
            sel = T.select(
                cc, prec, C, D, N, direction, **dict(kw, word="cueq" if has_cueq is not False else "torch_math")
            )
    # `xmul` accepts only kernels bit-identical to upstream.
    if comp == "xmul" and not str(sel.cls or "").startswith(EXACT_TIER_CLASSES) and sel.row not in STOCK_ROWS:
        refusal = T.Refusal(
            "class:%s(exact mode only uses kernels that match the original op bit for bit; %s is %s class)"
            % (str(sel.cls).split("(")[0], sel.row, str(sel.cls).split("(")[0]),
            sel.row,
            "cueq" if has_cueq is not False else "torch_math",
        )
        sel = T.select(cc, prec, C, D, N, direction, **dict(kw, word=refusal.fallback))
    if refusal:  # Drop the traceback so its frames don't keep tensors alive.
        refusal.__traceback__ = refusal.__context__ = refusal.__cause__ = None
    ent = {"sel": sel, "refusal": refusal, "calls": 0, "key": key, "call_refusal": None, "first_refusal": refusal}
    _SEL[key] = ent
    _say_select(comp, ent)
    return ent


def _say_select(comp, ent):
    T = _T()
    sel, r = ent["sel"], ent.get("call_refusal") or ent["refusal"]
    _c, word, cc, prec, C, D, N, direction = ent["key"][:8]
    ctx = (" ctx=%s" % ent["key"][8]) if len(ent["key"]) > 8 else ""
    line = (
        f"{PREFIX} SELECT component={comp} asked={word}{ctx} cc={cc[0]}.{cc[1]} dtype={prec} c={C} d={D} n={N} "
        f"dir={direction} {T.describe(sel)}"
    )
    if ctx == " ctx=capture":
        line += " (eager: calls captured into a CUDA graph use the cuequivariance op)"
    if r is not None:
        line += f" row={r.row} kind={r.kind} unavailable, falling back to {sel.row}"
    if r is not None or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, flush=True)


def _count(comp, ent):
    ent["calls"] += 1
    _c, _w, _cc, prec, C, D, _n, _d = ent["key"][:8]
    k = f"{ent['sel'].row}|{prec}|C{C}|D{D}"
    CENSUS[comp][k] = CENSUS[comp].get(k, 0) + 1
    r = ent.get("call_refusal") or ent["refusal"]
    if r is not None:
        rk = f"refused:{r.row}:{r.kind}->{ent['sel'].row}"
        CENSUS[comp][rk] = CENSUS[comp].get(rk, 0) + 1


_FLOOR = re.compile(r"^n<(\d+)")


def decline_word(ent):
    """Return the counter key for a `fast` call that falls back to upstream."""
    _c, _w, _cc, _p, C, D, _n, _d = ent["key"][:8]
    r = ent.get("call_refusal") or ent["refusal"]
    kind = r.kind if r is not None else ""
    m = _FLOOR.match(kind)
    if m:
        return "N<%s" % m.group(1)
    if (C, D) != (128, 128) and (r is None or kind.startswith(("c_z", "c:", "c=", "d_hidden", "c_z="))):
        return "c=%d/d=%d" % (C, D)
    if r is None:
        return "refused:%s:no_row" % ent["sel"].word
    return ("refused:%s:%s" % (r.row, kind)).replace(" ", "_")[:120]


def _rebind(comp, ent, refusal):
    T = _T()
    _c, _w, cc, prec, C, D, N, direction = ent["key"][:8]
    fb = refusal.fallback or "cueq"
    if fb == ent["sel"].row:
        fb = "cueq"
    has_cueq = True if _stock() is not None else None
    try:
        ent["sel"] = T.select(cc, prec, C, D, N, direction, word=fb, stack=_PROC.get("stack"), has_cueq=has_cueq)
    except T.Refusal:
        ent["sel"] = T.select(
            cc, prec, C, D, N, direction, word="cueq" if has_cueq is not False else "torch_math", has_cueq=has_cueq
        )
    refusal.__traceback__ = refusal.__context__ = refusal.__cause__ = None
    ent["call_refusal"] = refusal
    _say_select(comp, ent)


def _store(m):
    """Return the weight views cached on module `m`."""
    s = getattr(m, "_fpf_trimul_rows", None)
    if s is None:
        D = int(m.d_hidden)
        s = m._fpf_trimul_rows = {
            "w10": dict(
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
            ),
            "cache": {},
        }
    return s


def fast_floor(m, x, thr=None):
    """Return the minimum token count at which the fused kernel handles this call."""
    T = _T()
    thr = cueq_fallback_threshold() if thr is None else int(thr)
    old = thr + 1
    if STATE["fast"]["word"] not in T.TIER_WORDS:
        return old
    floor_of = getattr(T, "v4_n_min", None)
    if floor_of is None:
        return old
    cc, prec, C, D, _n, _dw = _facts(x, int(x.shape[-1]), m.d_hidden, m.direction)
    return min(old, int(floor_of(cc, prec, C, D)))


def serve_fast(m, x, residual=False, pad=16):
    """Run a fused TriMul kernel for module `m` on the pair tensor `x`.

    Return the update, or `x` plus the update if `residual`. Raise `Declined` when no kernel handles
    the call.
    """
    T = _T()
    thr = cueq_fallback_threshold()
    if int(x.shape[-2]) <= thr:
        # The `fast` and `big` options handle only the (128, 128) pair track.
        if STATE["fast"]["word"] in T.TIER_WORDS and (int(m.d_pair), int(m.d_hidden)) != PAIR_SITE:
            k = "declined:c=%d/d=%d" % (int(m.d_pair), int(m.d_hidden))
            CENSUS["fast"][k] = CENSUS["fast"].get(k, 0) + 1
            raise Declined("c=%d/d=%d" % (int(m.d_pair), int(m.d_hidden)))
        floor = fast_floor(m, x, thr)
        if int(x.shape[-2]) < floor:
            k = "declined:N<%d" % floor
            CENSUS["fast"][k] = CENSUS["fast"].get(k, 0) + 1
            raise Declined("N<%d" % floor)
    if STATE["fast"]["word"] in T.TIER_WORDS and (int(m.d_pair), int(m.d_hidden)) != PAIR_SITE:
        k = "declined:c=%d/d=%d" % (int(m.d_pair), int(m.d_hidden))
        CENSUS["fast"][k] = CENSUS["fast"].get(k, 0) + 1
        raise Declined("c=%d/d=%d" % (int(m.d_pair), int(m.d_hidden)))
    facts = _facts(x, m.d_pair, m.d_hidden, m.direction)
    batch = int(x.shape[0]) if x.dim() == 4 else 1
    ent = _select("fast", facts, residual=residual, batch=batch)
    st = None
    for _attempt in (0, 1, 2):
        sel = ent["sel"]
        if sel.row in STOCK_ROWS:
            word = decline_word(ent)
            ent["calls"] += 1
            CENSUS["fast"]["declined:" + word] = CENSUS["fast"].get("declined:" + word, 0) + 1
            raise Declined(word)
        st = st or _store(m)
        try:
            out = T.triangle_multiplication(
                x,
                None,
                direction=m.direction,
                weights=st["w10"],
                selection=sel,
                residual=residual,
                stock=_stock(),
                cache=st["cache"],
                pad=pad,
            )
        except T.Refusal as r:
            _rebind("fast", ent, r)
            continue
        _count("fast", ent)
        return out
    raise RuntimeError(
        f"{PREFIX} fast: kernel {ent['sel'].row} was rejected repeatedly for the same shape ({ent.get('call_refusal')})"
    )  # pragma: no cover


def note_default(m, x):
    """Log and count the kernel selection for a call launched outside this module.

    Never raises.
    """
    try:
        if not getattr(x, "is_cuda", False):
            return
        ent = _select("fast", _facts(x, m.d_pair, m.d_hidden, m.direction))
        _count("fast", ent)
    except Exception as e:  # pragma: no cover
        k = "note:unavailable:%s" % type(e).__name__
        CENSUS["fast"][k] = CENSUS["fast"].get(k, 0) + 1


def set_fast_word(word):
    word = word or DEFAULT_WORD["fast"]
    if word not in COMPONENT_WORDS["fast"]:
        raise WordError(f"invalid fast value {word!r}, expected one of {COMPONENT_WORDS['fast']}")
    STATE["fast"]["word"] = word
    STATE["fast"]["on"] = True
    return word


class CuetTrimulProxy(object):
    """Proxy for `cuet` that runs triangle_multiplicative_update on an exact kernel."""

    def __init__(self, real):
        self._real = real

    def triangle_multiplicative_update(
        self,
        x,
        direction="outgoing",
        mask=None,
        norm_in_weight=None,
        norm_in_bias=None,
        p_in_weight=None,
        g_in_weight=None,
        norm_out_weight=None,
        norm_out_bias=None,
        p_out_weight=None,
        g_out_weight=None,
        eps=1e-5,
        **kw,
    ):
        key = None
        if kw or any(
            t is None
            for t in (
                norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, norm_out_weight, norm_out_bias,
                p_out_weight, g_out_weight,
            )
        ):
            key = "passthrough:kwargs"
        elif hasattr(x, "shape") and len(x.shape) >= 2 and int(x.shape[-2]) <= cueq_fallback_threshold():
            # For small N, cuEquivariance uses its PyTorch path, which no kernel matches bitwise.
            key = "passthrough:N<=%d" % cueq_fallback_threshold()
        if key is not None:
            CENSUS["xmul"][key] = CENSUS["xmul"].get(key, 0) + 1
            return self._real.triangle_multiplicative_update(
                x,
                direction=direction,
                mask=mask,
                norm_in_weight=norm_in_weight,
                norm_in_bias=norm_in_bias,
                p_in_weight=p_in_weight,
                g_in_weight=g_in_weight,
                norm_out_weight=norm_out_weight,
                norm_out_bias=norm_out_bias,
                p_out_weight=p_out_weight,
                g_out_weight=g_out_weight,
                eps=eps,
                **kw,
            )
        return serve_xmul(
            x, direction, mask, norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, norm_out_weight, norm_out_bias,
            p_out_weight, g_out_weight, eps,
        )

    def __getattr__(self, name):
        return getattr(self._real, name)


_XW = {}


def _xstore(
    norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, norm_out_weight, norm_out_bias, p_out_weight, g_out_weight
):
    s = _XW.get(id(p_in_weight))
    if s is None or s["ref"] is not p_in_weight:
        D = int(p_in_weight.shape[0]) // 2
        s = _XW[id(p_in_weight)] = {
            "ref": p_in_weight,
            "w10": dict(
                ln_in_w=norm_in_weight.detach(),
                ln_in_b=norm_in_bias.detach(),
                w_ap=p_in_weight.detach()[:D],
                w_bp=p_in_weight.detach()[D:],
                w_ag=g_in_weight.detach()[:D],
                w_bg=g_in_weight.detach()[D:],
                ln_out_w=norm_out_weight.detach(),
                ln_out_b=norm_out_bias.detach(),
                w_o=p_out_weight.detach(),
                w_og=g_out_weight.detach(),
            ),
            "cache": {},
        }
    return s


def serve_xmul(
    x, direction, mask, norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, norm_out_weight, norm_out_bias,
    p_out_weight, g_out_weight, eps,
):
    """Run upstream's cuEquivariance call through the selected exact kernel.

    Kernel errors other than OOM fall back to another kernel or to cuEquivariance.
    """
    from opt_core.oom import is_oom

    T = _T()
    C = int(x.shape[-1])
    D = int(p_in_weight.shape[0]) // 2
    facts = _facts(x, C, D, direction)
    batch = int(x.shape[0]) if x.dim() == 4 else 1
    capturing = False
    if STATE["xmul"]["word"] == "eager" and x.is_cuda:
        import torch

        capturing = bool(torch.cuda.is_current_stream_capturing())
    ent = _select("xmul", facts, residual=False, batch=batch, capturing=capturing)
    stock = _stock()

    def _library():
        return stock(
            x,
            direction=direction,
            mask=mask,
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            p_in_weight=p_in_weight,
            g_in_weight=g_in_weight,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            g_out_weight=g_out_weight,
            eps=eps,
        )

    for _attempt in (0, 1, 2):
        sel = ent["sel"]
        if sel.row == "cueq":
            out = _library()
            _count("xmul", ent)
            return out
        st = _xstore(
            norm_in_weight, norm_in_bias, p_in_weight, g_in_weight, norm_out_weight, norm_out_bias,
            p_out_weight, g_out_weight,
        )
        try:
            out = T.triangle_multiplication(
                x,
                mask,
                direction=direction,
                weights=st["w10"],
                selection=sel,
                residual=False,
                stock=stock,
                cache=st["cache"],
                eps=eps,
            )
        except T.Refusal as r:
            _rebind("xmul", ent, r)
            continue
        except Exception as e:
            from opt_core.lost import from_a_signal

            if is_oom(e) or from_a_signal(e):
                raise
            if isinstance(e, (OSError, ImportError)) and ent["calls"] == 0:
                fb = (T.table().get("rows", {}).get(sel.row, {}) or {}).get("fallback") or "cueq"
                _rebind("xmul", ent, T.Refusal(f"runtime_absent:{type(e).__name__}", sel.row, fb))
                continue
            ERRORS["n"] += 1
            CENSUS["xmul"][f"error:{sel.row}"] = CENSUS["xmul"].get(f"error:{sel.row}", 0) + 1
            if ERRORS["first"] is None:
                ERRORS["first"] = f"{sel.row}: {type(e).__name__}: {str(e)[:200]}"
                print(
                    f"{PREFIX} ROW ERROR component=xmul row={sel.row} failed, using the original "
                    f"cuequivariance op at this size: {e!r}"[:400],
                    flush=True,
                )
            out = _library()
            # Only now, since a failed graph capture makes every kernel raise.
            _rebind("xmul", ent, T.Refusal(f"raised:{type(e).__name__}", sel.row, "cueq"))
            ent["calls"] += 1
            return out
        _count("xmul", ent)
        return out
    raise RuntimeError(
        f"{PREFIX} xmul: kernel {ent['sel'].row} was rejected repeatedly for the same shape ({ent.get('call_refusal')})"
    )  # pragma: no cover


def _chain(A):
    out = []
    obj = getattr(A, "cuet", None)
    holder, attr = A, "cuet"
    while obj is not None:
        out.append((holder, attr, obj))
        if not hasattr(obj, "_real") or isinstance(obj, type):
            break
        holder, attr, obj = obj, "_real", obj._real
    return out


def enable_xmul(word=None):
    """Install the `xmul` proxy over `attention.cuet`."""
    word = word or DEFAULT_WORD["xmul"]
    if word not in COMPONENT_WORDS["xmul"]:
        raise WordError(f"invalid xmul value {word!r}, expected one of {COMPONENT_WORDS['xmul']}")
    import rf3.model.layers.attention as A

    cuet = getattr(A, "cuet", None)
    if cuet is None:
        raise RuntimeError(
            "xmul: requires cuequivariance_torch, which RoseTTAFold3 did not import "
            "(rf3.model.layers.attention has no `cuet`)"
        )
    if not any(isinstance(obj, CuetTrimulProxy) for _h, _a, obj in _chain(A)):
        _ORIG["beneath"] = cuet
        _ORIG.pop("stock", None)
        _stock()
        A.cuet = CuetTrimulProxy(cuet)
    STATE["xmul"]["word"] = word
    STATE["xmul"]["on"] = True
    return word


def disable_xmul():
    """Remove this module's proxy from wherever it sits in the `cuet` chain."""
    A = sys.modules.get("rf3.model.layers.attention")
    if A is not None:
        for holder, attr, obj in _chain(A):
            if isinstance(obj, CuetTrimulProxy):
                setattr(holder, attr, obj._real)
                break
    STATE["xmul"]["on"] = False
    return False


def reset_census():
    for c in CENSUS:
        CENSUS[c] = {}
    _SEL.clear()
    ERRORS["n"] = 0
    ERRORS["first"] = None


def census(comp=None):
    """Return call counts and selections for each component."""
    T = None
    out = {}
    for c in COMPONENT_WORDS if comp is None else (comp,):
        sels = []
        for key, ent in _SEL.items():
            if key[0] != c:
                continue
            try:
                T = T or _T()
                d = T.describe(ent["sel"])
            except Exception:  # pragma: no cover
                d = f"row={ent['sel'].row}"
            r = ent.get("call_refusal") or ent["refusal"]
            sels.append(
                f"c{key[4]}d{key[5]}n{key[6]}{key[7]}{(':' + key[8]) if len(key) > 8 else ''}:{d}"
                + (f" falling back from {r.row} ({r.kind})" if r is not None else "")
            )
        served = sum(
            v for k, v in CENSUS[c].items() if not k.startswith(("refused:", "error:", "passthrough:", "declined:"))
        )
        out[c] = {
            "word": STATE[c]["word"],
            "on": bool(STATE[c]["on"]),
            "calls": dict(CENSUS[c]),
            "served": int(served),
            "selections": sels,
            "declined": sum(v for k, v in CENSUS[c].items() if k.startswith("declined:")),
            "errors": sum(v for k, v in CENSUS[c].items() if k.startswith("error:")),
        }
    return out if comp is None else out[comp]


def census_line(comp):
    """Format one component's counters as a log line."""
    c = census(comp)
    rows = ",".join(
        f"{k}:{v}" for k, v in sorted(c["calls"].items()) if not k.startswith(("refused:", "error:", "declined:"))
    )
    dec = ",".join(f"{k[len('declined:') :]}:{v}" for k, v in sorted(c["calls"].items()) if k.startswith("declined:"))
    ref = ",".join(f"{k[len('refused:') :]}:{v}" for k, v in sorted(c["calls"].items()) if k.startswith("refused:"))
    err = ",".join(f"{k[len('error:') :]}:{v}" for k, v in sorted(c["calls"].items()) if k.startswith("error:"))
    line = f"{PREFIX} CENSUS component={comp} word={c['word']} on={c['on']} served={c['served']} rows={rows or '-'}"
    if dec:
        line += f" declined={dec}"
    if ref:
        line += f" refused={ref}"
    if err:
        line += f" errors={c['errors']}({err})"
    line += " selections=" + (" ; ".join(c["selections"]) or "-")
    return line


def print_census():
    for comp in COMPONENT_WORDS:
        if STATE[comp]["on"] or CENSUS[comp]:
            if census(comp)["errors"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(census_line(comp), file=sys.stderr, flush=True)


_ATEXIT = {"registered": False}


def register_exit_census():
    if not _ATEXIT["registered"]:
        import atexit

        atexit.register(print_census)
        _ATEXIT["registered"] = True
    return True
