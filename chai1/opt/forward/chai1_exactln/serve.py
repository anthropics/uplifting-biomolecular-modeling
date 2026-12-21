"""Dispatch Chai-1 LayerNorm calls to the opt_core kernel selected for each mode.

The kernel choice is cached per input signature. Exact kernels replicate ATen's LayerNorm. They are
compared bitwise with torch on first use and fall back to torch on a mismatch.
"""

from __future__ import annotations

import functools
import sys
from typing import Any, Dict, Optional, Tuple

SURFACE = (
    "package", "select_by_word", "install", "gate", "line", "ln", "bind_flat", "cast_cached", "conf_fields", "reset",
)
TAG = "chai1-opt"
NAME = "exactln"
PROVIDER = "opt_core.kernels.ln"
TIER_WORDS = {"exact": "exact", "fast": "fast", "big": "big"}
LINE_CLASS = ("bf16", 256, 512)
WCAST_WEIGHTS_NUMEL = 1 << 22  # Largest tensor, in elements, that `cast_cached` will cache.
WCAST_MAX_NUMEL = WCAST_WEIGHTS_NUMEL
EXPECTED = ("statement", "refused")  # Fallback reasons that `gate` does not count as failures.
MAX_CLASSES = 4096
_S: Dict[str, Any] = {
    "LN": None, "E": None, "installed": False, "mode": None, "word": None, "stack": None, "cc": None,
    "has_triton": None, "has_nvrtc": None, "classes": {}, "hot": {}, "served": {}, "rows_served": {}, "statement": {},
    "fallback": {}, "errors": {}, "class_ok": {}, "selftest": {}, "refused": {}, "facts": {}, "first_error": None,
}


def _cnt(d: Dict[str, int], k: str, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def package():
    if _S["LN"] is None:
        import importlib

        _S["LN"] = importlib.import_module(PROVIDER)
    return _S["LN"]


def select_by_word(
    cc: str,
    word: Optional[str] = None,
    stack: Optional[str] = None,
    kind: str = LINE_CLASS[0],
    c: int = LINE_CLASS[1],
    crop: int = LINE_CLASS[2],
) -> dict:
    """Return opt_core's kernel selection for a mode, dtype and input size."""
    LN = package()
    word = word or _S["word"] or "fast"
    widen = kind == "bf16"
    rows = crop * crop if c != 384 else crop
    try:
        sel = LN.select(
            cc,
            "bf16" if widen else "fp32",
            LN.cell_for_rows(rows, crop, c),
            crop,
            word=word,
            widen=widen,
            out=("bf16" if widen else None),
            C=c,
            rows=rows,
            stack=stack,
            has_triton=_S["has_triton"],
            has_nvrtc=_S["has_nvrtc"],
        )
    except Exception as e:
        raise RuntimeError(
            f"{PROVIDER} does not support mode {word!r} on compute capability {cc}: {getattr(e, 'kind', '')} {e}"
        )
    return {
        "row": LN.arm_word(sel.row, sel.variant),
        "variant": sel.variant,
        "cls": sel.cls,
        "cell": sel.cell,
        "word": word,
        "provider": PROVIDER,
        "reason": sel.reason,
        "statement": sel.row in LN.STOCK_ROWS,
    }


def install(mode: str = "fast") -> dict:
    """Enable the LayerNorm kernels for `mode` and return setup details."""
    import torch

    if mode not in TIER_WORDS:
        raise RuntimeError(f"mode:{mode}: the LayerNorm optimization supports only the modes {sorted(TIER_WORDS)}")
    if not torch.cuda.is_available():
        raise RuntimeError("no_cuda: the LayerNorm optimization requires CUDA")
    LN = package()
    import opt_core
    from opt_core import lost

    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    cc = f"{p.major}.{p.minor}"
    try:
        import triton  # noqa: F401

        has_triton = True
    except ImportError as e:
        has_triton = False
        lost.go_on("[chai1-opt]", mode, {"Triton kernels": e})
    E, has_nvrtc, why_e = None, False, None
    try:
        E = LN.carried_module("exactln")
        has_nvrtc = True
    except Exception as e:
        why_e = f"{getattr(e, 'kind', type(e).__name__)}"
        lost.go_on("[chai1-opt]", mode, {"exactln": e})
    word = TIER_WORDS[mode]
    _S.update(
        E=E,
        mode=mode,
        word=word,
        stack=LN.stack_word(),
        cc=cc,
        has_triton=has_triton,
        has_nvrtc=has_nvrtc,
        installed=True,
    )
    sel = select_by_word(cc, word, _S["stack"])
    _S["facts"] = {
        "torch": torch.__version__,
        "cc": f"{p.major}{p.minor}",
        "gpu": p.name,
        "word": word,
        "stack": _S["stack"],
        "core": getattr(opt_core, "__version__", "?"),
        "provider": f"{PROVIDER}:{word}->{sel['row']}@{sel['cell'] or 'no_cell'}",
        "has_triton": has_triton,
        "has_nvrtc": has_nvrtc,
        "exactln_import": why_e,
    }
    return dict(_S["facts"])


def _bits_equal(a, b) -> bool:
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    it = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(a.dtype)
    if it is None:
        return bool(torch.equal(a, b))
    return bool(torch.equal(a.contiguous().view(it), b.contiguous().view(it)))


def stock(kind: str, x, c: int, w, b, eps: float):
    import torch
    import torch.nn.functional as F

    if kind == "bf16":
        return F.layer_norm(x.to(torch.float32), (c,), w, b, eps).to(torch.bfloat16)
    return F.layer_norm(x, (c,), w, b, eps)


def _aligned(LN, x, C) -> bool:
    f = getattr(LN, "_rows_aligned", None)
    try:
        return bool(f(x, C)) if f is not None else True
    except Exception:
        return True


def _decide(kind: str, x, C: int, w, b, rows: int, aligned: bool) -> tuple:
    LN = _S["LN"]
    widen = kind == "bf16"
    n = max(int(round(rows**0.5)), 1)
    cell = LN.cell_for_rows(rows, n, C)
    try:
        sel = LN.select(
            _S["cc"],
            x.dtype,
            cell,
            n,
            word=_S["word"],
            widen=widen,
            out=("bf16" if widen else None),
            C=C,
            rows=rows,
            stack=_S["stack"],
            has_triton=_S["has_triton"],
            has_nvrtc=_S["has_nvrtc"],
            aligned=aligned,
        )
    except Exception as e:
        return None, None, f"refused:{getattr(e, 'row', None) or '-'}:{getattr(e, 'kind', type(e).__name__)}", False
    arm = LN.arm_word(sel.row, sel.variant)
    if sel.row in LN.STOCK_ROWS:
        return None, sel, f"statement:{arm}", False
    return arm, sel, None, sel.row in LN.EXACT_ROWS


def _refuse_class(key, arm: str, why: str) -> None:
    """Fall back to torch for this input signature, warning once per kernel and reason."""
    _S["classes"][key] = (None, None, f"refused:{arm}:{why}", False)
    tag = f"{arm}:{why}"
    if tag not in _S["refused"]:
        sys.stderr.write(
            f"{TAG} LEVER {NAME}: kernel {arm} does not support {key[0]}:C{key[1]}:rows{key[4]} ({why}). Falling back "
            "to the original layer_norm for these calls.\n"
        )
        sys.stderr.flush()
    _cnt(_S["refused"], tag)


def ln(kind: str, x, c: int, w=None, b=None, eps: float = 1e-5):
    """Run one 'bf16' or 'f32' LayerNorm with the selected kernel, or return NotImplemented."""
    import torch

    if not _S["installed"]:
        return NotImplemented
    fb = _S["fallback"]
    if not x.is_cuda:
        _cnt(fb, "cpu")
        return NotImplemented
    if torch.is_grad_enabled() and (x.requires_grad or (w is not None and w.requires_grad)):
        _cnt(fb, "grad")
        return NotImplemented
    widen = kind == "bf16"
    if x.dtype != (torch.bfloat16 if widen else torch.float32):
        _cnt(fb, f"dtype:{str(x.dtype).replace('torch.', '')}")
        return NotImplemented
    C = int(c)
    rows = (x.numel() // C) if C > 0 else 0
    if rows == 0 or int(x.shape[-1]) != C:
        _cnt(fb, "statement:shape")
        return NotImplemented
    LN = _S["LN"]
    aligned = _aligned(LN, x, C)
    key = (kind, C, w is not None, b is not None, rows, ("c" if x.is_contiguous() else "s") + ("" if aligned else "u"))
    d = _S["classes"].get(key)
    if d is None:
        d = _decide(kind, x, C, w, b, rows, aligned)
        if len(_S["classes"]) < MAX_CLASSES:
            _S["classes"][key] = d
    arm, sel, word_fb, exact_class = d
    if arm is None:
        _cnt(fb, word_fb)
        _cnt(_S["statement"], word_fb.split(":", 1)[1] if word_fb.startswith("statement:") else word_fb)
        return NotImplemented
    out_dtype = torch.bfloat16 if widen else None
    label = f"{kind}:C{C}:a{int(w is not None)}{int(b is not None)}:{arm}:{key[5]}:eps{float(eps):g}"
    ok = _S["class_ok"].get(label)
    if ok is False:
        _cnt(fb, f"bitcmp_mismatch:{label}")
        return NotImplemented
    try:
        if sel.row == "exactln":
            E = _S["E"]
            sig = E.call_signature(x, (C,), w, b, widen, out_dtype) + (float(eps), kind)
            pl = _S["hot"].get(sig)
            if pl is None:
                try:
                    pl = E.plan(x, (C,), w, b, widen=widen)
                except E.Unsupported as u:
                    _cnt(fb, f"refused:{arm}:{u.reason}")
                    return NotImplemented
                if len(_S["hot"]) < MAX_CLASSES:
                    _S["hot"][sig] = pl
            y = E.layer_norm(x, (C,), w, b, eps, widen=widen, out_dtype=out_dtype, _plan=pl)
        else:
            try:
                y, _sel = LN.layer_norm(x, (C,), w, b, eps, selection=sel, out_dtype=out_dtype)
            except LN.Refusal as r:
                _refuse_class(key, arm, getattr(r, "kind", str(r))[:80].replace(" ", "_"))
                _cnt(fb, f"refused:{arm}:{getattr(r, 'kind', 'refusal')[:40]}")
                return NotImplemented
    except Exception as ex:  # noqa: BLE001  # Record the error for `gate` and fall back to torch.
        from opt_core.lost import raise_if_from_a_signal

        raise_if_from_a_signal(ex)
        _cnt(_S["errors"], f"{type(ex).__name__}")
        if _S["first_error"] is None:
            _S["first_error"] = f"{label}: {ex!r}"
        return NotImplemented
    if ok is None:
        want = torch.bfloat16 if widen else torch.float32
        if y.dtype != want or tuple(y.shape) != tuple(x.shape):
            _refuse_class(key, arm, f"form:{str(y.dtype).replace('torch.', '')}")
            _cnt(fb, f"refused:{arm}:form")
            return NotImplemented
        if exact_class:  # On first use, check that an exact kernel matches torch bitwise.
            ref = stock(kind, x, C, w, b, eps)
            same = _bits_equal(y, ref)
            # An untested GPU or PyTorch version may round differently, which is harmless except in exact mode.
            close = same or (_S["word"] != "exact" and torch.allclose(y, ref, rtol=1e-2, atol=1e-2, equal_nan=True))
            _S["class_ok"][label] = same
            _S["selftest"][label] = "pass" if same else "rounding" if close else "MISMATCH"
            if not same:
                _cnt(fb, f"bitcmp_mismatch:{label}")
                sys.stderr.write(
                    f"{TAG} LEVER {NAME} BIT-COMPARE MISMATCH class={label}: kernel output differs from torch "
                    "layer_norm. Using torch layer_norm for this shape for the rest of this process.\n"
                )
                sys.stderr.flush()
                return ref
        else:
            _S["class_ok"][label] = True
    _cnt(_S["served"], label)
    _cnt(_S["rows_served"], arm)
    return y


def shim_layer_norm(orig):
    """Wrap torch.layer_norm so that fp32 CUDA calls over the last dimension try `ln` first."""

    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
        _CONF["ln_calls"] += 1
        ns = tuple(
            int(v) for v in (normalized_shape if isinstance(normalized_shape, (list, tuple)) else (normalized_shape,))
        )
        if len(ns) == 1 and input.is_cuda and input.dim() >= 1 and int(input.shape[-1]) == ns[0]:
            import torch

            if input.dtype == torch.float32:
                r = ln("f32", input, ns[0], weight, bias, float(eps))
                if r is not NotImplemented:
                    return r
            else:
                _cnt(_S["fallback"], f"dtype:{str(input.dtype).replace('torch.', '')}")
        return orig(input, normalized_shape, weight, bias, eps, cudnn_enable)

    layer_norm.chai1_opt_lever = NAME
    return layer_norm


def census() -> dict:
    served = sum(_S["served"].values())
    fb = dict(sorted(_S["fallback"].items()))
    return {
        "served": served,
        "served_by": dict(sorted(_S["served"].items())),
        "rows_served": dict(sorted(_S["rows_served"].items())),
        "statement": dict(sorted(_S["statement"].items())),
        "fallback": sum(fb.values()),
        "fallback_by": fb,
        "errors": dict(_S["errors"]),
        "first_error": _S["first_error"],
        "selftest": dict(_S["selftest"]),
        "refused": dict(_S["refused"]),
        "classes": len(_S["classes"]),
        "word": _S["word"],
        "facts": dict(_S["facts"]),
    }


def unexpected() -> list:
    return [k for k in _S["fallback"] if not any(k == e or k.startswith(e + ":") for e in EXPECTED)]


def gate() -> Tuple[bool, str]:
    """Return (ok, reason), failing on errors, mismatches, unexpected fallbacks or no calls."""
    if not _S["installed"]:
        return False, "not_installed"
    bad = []
    if _S["errors"]:
        bad.append(f"kernel_errors={dict(_S['errors'])} first={_S['first_error']}")
    mism = [k for k, v in _S["selftest"].items() if v != "pass"]
    if mism:
        bad.append("bitcmp_mismatch=" + ",".join(mism))
    ux = unexpected()
    if ux:
        bad.append("unexpected_fallback=" + ",".join(f"{k}:{_S['fallback'][k]}" for k in ux))
    if not _S["classes"]:
        bad.append("no_calls")
    return (not bad), "; ".join(bad)


def _class_word() -> str:
    if _S["word"] == "exact":
        return (
            "exact(bitwise: uses exact kernels where supported, checked on first use, and torch layer_norm otherwise)"
        )
    return (
        f"tolerance(word={_S['word']}: uses a tuned kernel per shape, so results may differ slightly from the original)"
    )


def line(tag: str = TAG) -> str:
    c = census()
    f = c["facts"]
    ok, why = gate()
    rows = ",".join(f"{k}:{v}" for k, v in c["rows_served"].items()) or "-"
    stm = ",".join(f"{k}:{v}" for k, v in c["statement"].items()) or "-"
    st = c["selftest"]
    return (
        f"{tag} LEVER {NAME} pairtrack word={c['word']} provider={PROVIDER} class={_class_word()} "
        f"served={c['served']} rows={rows} statement={stm} fallback={c['fallback']} "
        f"fallback_by={','.join(f'{k}:{v}' for k, v in c['fallback_by'].items()) or '-'} classes={c['classes']} "
        "selftest="
        f"{'all_pass' if st and all(v == 'pass' for v in st.values()) else ','.join(f'{k}={v}' for k, v in st.items()) or '-'} "
        f"refused={','.join(f'{k}:{v}' for k, v in c['refused'].items()) or '-'} stack={f.get('stack')} "
        f"cc=sm_{f.get('cc')} core={f.get('core')} line_class={f.get('provider')} conf_bound={_CONF['bound']} "
        f"conf_wcast_hit={_CONF['wcast_hit']} conf_wcast_miss={_CONF['wcast_miss']} "
        f"conf_wcast_entries={_CONF['wcast_entries']} gate={'ok' if ok else 'REFUSED:' + why}"
    )


_CONF: Dict[str, Any] = {"bound": False, "wcast_hit": 0, "wcast_miss": 0, "wcast_entries": 0, "ln_calls": 0}
_WCAST: Dict[int, Any] = {}  # id(src) -> (weakref(src), version, dtype code, cast result).


def bind_flat(flat, name: str = "confidence_head") -> str:
    """Patch the `layer_norm` and `to` calls of a module converted from TorchScript."""
    import torch

    g = None
    rt = getattr(flat, "_rt", None)
    if isinstance(getattr(rt, "globals", None), dict) and "torch" in rt.globals:
        g = rt.globals
    else:
        for n in [n for n in dir(flat) if n.startswith("forward_")]:
            gg = getattr(getattr(getattr(flat, n), "__func__", None), "__globals__", None)
            if isinstance(gg, dict) and "torch" in gg:
                g = gg
                break
    if g is None:
        _cnt(_S["fallback"], f"{name}_shim_absent")
        return f"{name}:shim_absent"
    shim = g["torch"]
    orig_to = shim.to
    shim.layer_norm = shim_layer_norm(torch.layer_norm)
    shim.to = cast_cached(orig_to)
    _CONF["bound"] = True
    return f"{name}:layer_norm+to"


def cast_cached(orig_to):
    """Wrap `to` to cache dtype casts of small CUDA tensors, such as weights.

    A hit requires the same live object with an unchanged version counter.
    """
    import weakref
    import torch

    def to(x, *a, **k):
        if (
            len(a) >= 1
            and isinstance(a[0], int)
            and not k
            and (len(a) < 3 or not a[2])
            and torch.is_tensor(x)
            and x.is_cuda
            and x.is_floating_point()
            and not x.requires_grad
            and x.numel() <= WCAST_MAX_NUMEL
        ):
            key = id(x)
            e = _WCAST.get(key)
            if e is not None:
                src = e[0]()
                if src is x and e[1] == x._version and e[2] == a[0]:
                    _CONF["wcast_hit"] += 1
                    return e[3]
                _WCAST.pop(key, None)
            r = orig_to(x, *a, **k)
            if r is not x:
                try:
                    # Not a lambda, since Python would ignore an error that a signal handler raised inside it.
                    _WCAST[key] = (weakref.ref(x, functools.partial(_WCAST.pop, key)), x._version, a[0], r)
                    _CONF["wcast_entries"] = max(_CONF["wcast_entries"], len(_WCAST))
                except TypeError:
                    pass
            _CONF["wcast_miss"] += 1
            return r
        return orig_to(x, *a, **k)

    to.chai1_opt_lever = NAME
    return to


def conf_fields() -> dict:
    return dict(_CONF)


def reset() -> None:
    _S.update(
        installed=False,
        mode=None,
        word=None,
        stack=None,
        cc=None,
        classes={},
        hot={},
        served={},
        rows_served={},
        statement={},
        fallback={},
        errors={},
        class_ok={},
        selftest={},
        refused={},
        facts={},
        first_error=None,
    )
    _CONF.update(bound=False, wcast_hit=0, wcast_miss=0, wcast_entries=0, ln_calls=0)
    _WCAST.clear()
