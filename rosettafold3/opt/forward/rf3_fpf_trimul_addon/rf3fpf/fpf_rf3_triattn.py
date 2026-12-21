"""Dispatch RoseTTAFold3's triangle attention to opt_core's kernels.

`gflash` selects the attention kernel for the fused layer used in `fast` mode. `xatt` keeps
upstream's TriangleAttention and replaces only its `cuet.triangle_attention` call.
"""

import os
import sys

COMPONENT_WORDS = {  # Allowed options for each component.
    "gflash": ("card", "flash", "k2b", "k2", "cuda_sm90a", "triattn_native", "fast"),
    "xatt": ("exact", "exact_headsplit", "cueq"),
}
DEFAULT_WORD = {c: w[0] for c, w in COMPONENT_WORDS.items()}
TIER_DEFAULT = {"gflash": "fast"}
FORM = "bias_only"  # RF3 passes q, k, v and a pair bias, with no mask.


def card_word(comp, cc=None):
    return TIER_DEFAULT.get(comp, COMPONENT_WORDS[comp][-1])


PREFIX = "[fpf_rf3 triattn]"

STATE = {
    "gflash": {"word": DEFAULT_WORD["gflash"], "on": False},
    "xatt": {"word": DEFAULT_WORD["xatt"], "on": False},
}
_SEL = {}
CENSUS = {"gflash": {}, "xatt": {}}
ERRORS = {"n": 0, "first": None}
_ORIG = {}


class WordError(ValueError):
    """Raised for an option that the component does not support."""


def parse_component(token: str):
    """Parse 'component[.option]' into (component, option), or (None, None) for other tokens."""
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
    """Extract the `gflash` and `xatt` options from a config string and return (rest, options)."""
    body, at, tail = arm.partition("@")
    words = {"gflash": None, "xatt": None}
    keep = []
    for p in [x for x in body.split("+") if x]:
        base, word = parse_component(p)
        if base is None:
            keep.append(p)
            continue
        if base == "gflash":
            words["gflash"] = word
            keep.append("gflash")
        else:
            words["xatt"] = word or DEFAULT_WORD["xatt"]
    out = "+".join(keep)
    if not out:
        out = "stock"
    return out + (at + tail if at else ""), words


def _T():
    from opt_core.kernels import triattn as T

    return T


def _stock():
    """Return upstream's cuequivariance triangle_attention, or None if unavailable."""
    if "stock" in _ORIG:
        return _ORIG["stock"]
    try:
        A = sys.modules.get("rf3.model.layers.attention")
        cuet = getattr(A, "cuet", None) if A is not None else None
        real = getattr(cuet, "_real", cuet)
        fn = getattr(real, "triangle_attention", None) if real is not None else None
        if fn is None:
            import cuequivariance_torch as cqt

            fn = cqt.triangle_attention
    except Exception:
        fn = None
    _ORIG["stock"] = fn
    return fn


def _stack_key(cc, word, prefer=None):
    if tuple(cc) != (9, 0):
        return None
    if not (
        word.split("@")[0] == "cuda_sm90a" or (prefer and "cuda_sm90a" in prefer) or (word == "fast" and not prefer)
    ):
        return None
    try:
        from opt_core.kernels.triattn import cuda_sm90a as C

        return C.stack_key()
    except Exception as e:  # pragma: no cover
        return f"unimportable:{type(e).__name__}"


def _bucket(T, sel, S):
    return sel.cell.split("|")[4] if (sel is not None and sel.cell) else f"N={S}"


def _select(comp, facts):
    """Select and cache a component's kernel per input shape, falling back if the requested one is unsupported."""
    T = _T()
    cc, dtype, D, H, S, direction = facts
    word = STATE[comp]["word"]
    if word == "card":
        word = card_word(comp, cc)
    key = (comp, word, tuple(cc), dtype, D, H, S, direction)
    ent = _SEL.get(key)
    if ent is not None:
        return ent
    stack = _stack_key(cc, word)
    refusal = None
    hint = _form_kw(T)
    try:
        sel = T.select(cc, dtype, D, H, S, direction, word=word, stack=stack, **hint)
    except T.Refusal as r:
        refusal = r
        fb = r.fallback or "cueq"
        try:
            sel = T.select(cc, dtype, D, H, S, direction, word=fb, stack=stack, **hint)
        except T.Refusal as r2:
            refusal = r2
            sel = T.select(cc, dtype, D, H, S, direction, word="cueq")
    if refusal:  # Drop the traceback so its frames don't keep tensors alive.
        refusal.__traceback__ = refusal.__context__ = refusal.__cause__ = None
    ent = {"sel": sel, "refusal": refusal, "calls": 0, "key": key, "call_refusal": None}
    _SEL[key] = ent
    _say_select(comp, ent, S)
    return ent


_FORM_KW = {}


def _form_kw(T):
    if "kw" not in _FORM_KW:
        try:
            import inspect

            _FORM_KW["kw"] = {"form": FORM} if "form" in inspect.signature(T.select).parameters else {}
        except Exception:  # pragma: no cover
            _FORM_KW["kw"] = {}
    return _FORM_KW["kw"]


def _say_select(comp, ent, S):
    T = _T()
    sel, r = ent["sel"], ent["refusal"] or ent.get("call_refusal")
    cc, dtype, D, H = ent["key"][2], ent["key"][3], ent["key"][4], ent["key"][5]
    asked = STATE[comp]["word"]
    if asked == "card":
        asked = f"card->{ent['key'][1]}"
    line = (
        f"{PREFIX} SELECT component={comp} asked={asked} form={FORM} cc={cc[0]}.{cc[1]} dtype={dtype} H={H} "
        f"D={D} n={S} {T.describe(sel)}"
    )
    if r is not None:
        line += f" row={r.row} kind={r.kind} unavailable, falling back to {sel.row}"
    if r is not None or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(line, flush=True)


def _count(comp, ent, dtype, D, H):
    ent["calls"] += 1
    k = f"{ent['sel'].row}|{dtype}|D{D}|H{H}"
    CENSUS[comp][k] = CENSUS[comp].get(k, 0) + 1
    r = ent["refusal"] or ent.get("call_refusal")
    if r is not None:
        rk = f"refused:{r.row}:{r.kind}->{ent['sel'].row}"
        CENSUS[comp][rk] = CENSUS[comp].get(rk, 0) + 1


def serve(comp, q, k, v, bias, mask=None, scale=None):
    """Run a component's triangle attention through the selected kernel.

    q, k, v: [B, N, H, S, D], bias: [B, 1, H, S, S].
    """
    from opt_core.oom import is_oom

    T = _T()
    facts = T._tensor_facts(q, k)
    cc, dtype, D, H, S, direction = facts
    ent = _select(comp, facts)
    stock = _stock()
    for _attempt in (0, 1, 2):
        sel = ent["sel"]
        try:
            out = T.triangle_attention(q, k, v, bias, mask, scale, word=sel.word, stock=stock, selection=sel)
        except T.Refusal as r:
            _rebind(comp, ent, r, S)
            continue
        except Exception as e:
            from opt_core.lost import from_a_signal

            if is_oom(e) or from_a_signal(e):
                raise
            # Fall back if Triton or an extension is missing on the first call.
            if isinstance(e, (OSError, ImportError)) and ent["calls"] == 0:
                fb = T.rows().get(sel.row, {}).get("fallback") or "cueq"
                _rebind(comp, ent, T.Refusal(f"runtime_absent:{type(e).__name__}", sel.row, fb, str(e)[:120]), S)
                continue
            if comp != "xatt" or sel.row in ("cueq",):
                raise
            ERRORS["n"] += 1
            CENSUS[comp][f"error:{sel.row}"] = CENSUS[comp].get(f"error:{sel.row}", 0) + 1
            if ERRORS["first"] is None:
                ERRORS["first"] = f"{sel.row}: {type(e).__name__}: {str(e)[:200]}"
                print(
                    f"{PREFIX} ROW ERROR component={comp} row={sel.row} failed, using the original "
                    f"cuequivariance op at this size: {e!r}"[:400],
                    flush=True,
                )
            fsel = T.select(cc, dtype, D, H, S, direction, word="cueq")
            out = T.triangle_attention(q, k, v, bias, mask, scale, word="cueq", stock=stock, selection=fsel)
            ent["sel"] = fsel  # Only now, since a failed graph capture makes every kernel raise.
            ent["calls"] += 1
            return out
        _count(comp, ent, dtype, D, H)
        return out
    raise RuntimeError(
        f"{PREFIX} {comp}: kernel {ent['sel'].row} was rejected repeatedly for the same shape "
        f"({ent.get('call_refusal')})"
    )  # pragma: no cover


def _rebind(comp, ent, refusal, S):
    T = _T()
    cc, dtype, D, H, S_, direction = ent["key"][2:]
    fb = refusal.fallback or "cueq"
    if fb == ent["sel"].row:
        fb = "cueq"
    try:
        ent["sel"] = T.select(cc, dtype, D, H, S_, direction, word=fb)
    except T.Refusal:
        ent["sel"] = T.select(cc, dtype, D, H, S_, direction, word="cueq")
    refusal.__traceback__ = refusal.__context__ = refusal.__cause__ = None
    ent["call_refusal"] = refusal
    _say_select(comp, ent, S)


def gflash_kernel(q, k, v, bias=None, mask=None, scale=None):
    return serve("gflash", q, k, v, bias, mask, scale)


def set_gflash_word(word):
    word = word or DEFAULT_WORD["gflash"]
    if word not in COMPONENT_WORDS["gflash"]:
        raise WordError(f"invalid gflash value {word!r}, expected one of {COMPONENT_WORDS['gflash']}")
    STATE["gflash"]["word"] = word
    STATE["gflash"]["on"] = True
    return word


def cueq_fallback_threshold(default=100):
    """Return cuEquivariance's small-sequence fallback threshold, or `default` if unavailable.

    The threshold is `cuequivariance_ops_torch.triangle_attention.CUEQ_TRIATTN_FALLBACK_THRESHOLD`.
    At or below this sequence length, cuEquivariance runs its PyTorch reference path
    (`_triangle_attention_torch`), not its CUDA kernel.
    """
    m = sys.modules.get("cuequivariance_ops_torch.triangle_attention")
    if m is None:
        try:
            import importlib

            m = importlib.import_module("cuequivariance_ops_torch.triangle_attention")
        except Exception:
            m = None
    t = getattr(m, "CUEQ_TRIATTN_FALLBACK_THRESHOLD", None) if m is not None else None
    return int(t) if isinstance(t, int) else int(default)


class CuetProxy(object):
    """Proxy for `cuet` that routes triangle_attention to the `exact` mode kernel.

    Sequences at or below cuEquivariance's fallback threshold keep its torch reference path.
    """

    def __init__(self, real):
        self._real = real
        self._thr = cueq_fallback_threshold()

    def triangle_attention(self, q, k, v, bias=None, mask=None, scale=None, **kw):
        if kw:
            CENSUS["xatt"]["passthrough:kwargs"] = CENSUS["xatt"].get("passthrough:kwargs", 0) + 1
            return self._real.triangle_attention(q, k, v, bias=bias, mask=mask, scale=scale, **kw)
        S = int(q.shape[-2]) if hasattr(q, "shape") and len(q.shape) >= 2 else None
        if S is not None and S <= self._thr:
            key = "passthrough:S<=%d" % self._thr
            CENSUS["xatt"][key] = CENSUS["xatt"].get(key, 0) + 1
            return self._real.triangle_attention(q, k, v, bias=bias, mask=mask, scale=scale)
        return serve("xatt", q, k, v, bias, mask, scale)

    def __getattr__(self, name):
        return getattr(self._real, name)


def enable_xatt(word=None):
    """Replace `cuet` in RF3's attention module with a CuetProxy."""
    word = word or DEFAULT_WORD["xatt"]
    if word not in COMPONENT_WORDS["xatt"]:
        raise WordError(f"invalid xatt value {word!r}, expected one of {COMPONENT_WORDS['xatt']}")
    import rf3.model.layers.attention as A

    cuet = getattr(A, "cuet", None)
    if cuet is None:
        raise RuntimeError(
            "xatt: requires cuequivariance_torch, which RoseTTAFold3 did not import "
            "(rf3.model.layers.attention has no `cuet`)"
        )
    if not isinstance(cuet, CuetProxy):
        _ORIG["cuet"] = cuet
        _ORIG["stock"] = cuet.triangle_attention
        A.cuet = CuetProxy(cuet)
    STATE["xatt"]["word"] = word
    STATE["xatt"]["on"] = True
    return word


def disable_xatt():
    A = sys.modules.get("rf3.model.layers.attention")
    if A is not None and isinstance(getattr(A, "cuet", None), CuetProxy):
        A.cuet = A.cuet._real
    STATE["xatt"]["on"] = False
    return False


def reset_census():
    for c in CENSUS:
        CENSUS[c] = {}
    _SEL.clear()
    ERRORS["n"] = 0
    ERRORS["first"] = None


def census(comp=None):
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
            r = ent["refusal"] or ent.get("call_refusal")
            sels.append(
                f"H{key[5]}D{key[4]}n{key[6]}:{d}" + (f" falling back from {r.row} ({r.kind})" if r is not None else "")
            )
        served = sum(v for k, v in CENSUS[c].items() if not k.startswith(("refused:", "error:", "passthrough:")))
        word = STATE[c]["word"]
        if word == "card":
            asked = sorted({key[1] for key in _SEL if key[0] == c})
            word = "card->" + ("|".join(asked) if asked else "?")
        out[c] = {
            "word": word,
            "on": bool(STATE[c]["on"]),
            "calls": dict(CENSUS[c]),
            "served": int(served),
            "selections": sels,
            "errors": sum(v for k, v in CENSUS[c].items() if k.startswith("error:")),
        }
    return out if comp is None else out[comp]


def census_line(comp):
    c = census(comp)
    rows = ",".join(f"{k}:{v}" for k, v in sorted(c["calls"].items()) if not k.startswith(("refused:", "error:")))
    ref = ",".join(f"{k[len('refused:') :]}:{v}" for k, v in sorted(c["calls"].items()) if k.startswith("refused:"))
    err = ",".join(f"{k[len('error:') :]}:{v}" for k, v in sorted(c["calls"].items()) if k.startswith("error:"))
    line = f"{PREFIX} CENSUS component={comp} word={c['word']} on={c['on']} served={c['served']} rows={rows or '-'}"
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
