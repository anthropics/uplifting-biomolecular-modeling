"""Triangle attention for the Protenix pairformer via opt_core's triattn dispatcher.

Importing this module raises CoreAttnUnavailable if no kernel is usable.
"""

import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import torch

# Mode passed to the dispatcher, `fast` or `big`.
WORD = os.environ.get("PTX_T_ATT", "fast") if os.environ.get("PTX_T_ATT", "fast") in ("fast", "big") else "fast"
PREFER = None
MIN_CORE = (0, 5, 114, 0)  # Oldest supported opt_core version.
HEAD_DIM, HEADS = 32, 8  # Triangle attention head dim and head count in Protenix v2.
PROBE_SIZES = (256, 512, 1536)  # Sequence lengths checked for a usable kernel on import.

PROVIDER = {"name": "core", "label": "TIER2", "kv_pad": 1, "wants_kv_len": False}


class CoreAttnUnavailable(RuntimeError):
    def __init__(self, kind: str, detail: str):
        self.kind, self.detail = kind, detail
        super().__init__(f"{kind}: {detail}")


NativeUnavailable = CoreAttnUnavailable


COUNTS: Dict[str, int] = {"calls": 0, "native": 0, "other_row": 0, "refused": 0}
ROWS: Dict[str, int] = {}
FALLBACK_ROWS: Dict[str, int] = {}
REFUSED_KINDS: Dict[str, int] = {}
SIZES: Dict[str, int] = {"lt512": 0, "512_1023": 0, "1024_2047": 0, "2048_3072": 0, "gt3072": 0}
FORMS: Dict[str, int] = {}
_INSTALL: Dict[str, Any] = {}
_SEL: Dict[Tuple[int, int, str, str], Any] = {}
_SAID = set()
_FACE = None
_STACK: Optional[str] = None
_CC = (0, 0)
_CC_UNAVAILABLE: Tuple[type, ...] = ()
_STOCK = None


def _say_once(key: str, msg: str) -> None:
    if key not in _SAID:
        _SAID.add(key)
        print(msg, file=sys.stderr, flush=True)


def _vt(s: str):
    out = []
    for p in str(s).split("+")[0].split("."):
        try:
            out.append(int(p))
        except ValueError:
            break
    return tuple(out)


def _install() -> Dict[str, Any]:
    global _FACE, _STACK, _CC, _CC_UNAVAILABLE
    t0 = time.time()
    rep: Dict[str, Any] = {
        "installed": False,
        "word": WORD,
        "prefer": None,
        "bind": f"tier:{WORD}",
        "min_tokens": 0,
        "aside": None,
        "native_pkg": "none",
    }
    if not torch.cuda.is_available():
        raise CoreAttnUnavailable("cuda", "CUDA is not available")
    if os.environ.get("LOCAL_RANK"):  # Set this rank's device before the kernels first use CUDA.
        try:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        except Exception:
            pass
    _CC = tuple(torch.cuda.get_device_capability())
    rep["cc"] = f"{_CC[0]}.{_CC[1]}"
    try:
        import opt_core

        rep["opt_core"] = getattr(opt_core, "__version__", "?")
        if _vt(rep["opt_core"]) < MIN_CORE:
            raise ImportError(f"opt_core {rep['opt_core']} < {'.'.join(map(str, MIN_CORE))}")
        from opt_core.kernels import triattn as FACE

        if _CC == (9, 0):  # Get the ABI key that prebuilt kernels are checked against.
            from opt_core.kernels.triattn import cuda_sm90a as _CS

            _STACK = _CS.stack_key()
        elif _CC == (8, 0):
            from opt_core.kernels.triattn import triattn_native as _CK

            _STACK = _CK.stack_key()
    except Exception as e:
        raise CoreAttnUnavailable("core", f"opt_core.kernels.triattn not usable: {str(e)[:200]}") from None
    _FACE = FACE
    rep["key"] = _STACK
    try:
        from opt_core.kernels.triattn import triattn_native as CC

        _CC_UNAVAILABLE = (CC.Unavailable,) if hasattr(CC, "Unavailable") else ()
        rep["pkg_active"] = getattr(CC, "ACTIVE_PKG", None)
        rep["native_pkg"] = (
            f"v{rep['pkg_active']}"
            if rep["pkg_active"] and not str(rep["pkg_active"]).startswith("v")
            else str(rep["pkg_active"] or "none")
        )
    except Exception as e:
        rep["native_pkg"] = f"unavailable({type(e).__name__})"
    rep["select"] = {}
    refused = []
    for S in PROBE_SIZES:
        try:
            sel = _select(HEADS, S, "bf16", "bias_only")
            rep["select"][S] = sel.row
            rep.setdefault("describe", FACE.describe(sel))
        except Exception as e:
            rep["select"][S] = f"refused({getattr(e, 'kind', type(e).__name__)})"
            refused.append(f"S={S}: {getattr(e, 'kind', type(e).__name__)}: {str(e)[:160]}")
    if len(refused) == len(PROBE_SIZES):
        raise CoreAttnUnavailable(
            "select",
            f"no triangle attention kernel for mode {WORD!r} on compute capability {rep['cc']} (ABI key {_STACK}): "
            + " | ".join(refused),
        )
    rep["installed"] = True
    rep["load_s"] = round(time.time() - t0, 2)
    return rep


def _select(H: int, S: int, dt: str, form: str):
    key = (int(H), int(S), dt, form)
    sel = _SEL.get(key)
    if sel is None:
        sel = _SEL[key] = _FACE.select(
            _CC, dt, HEAD_DIM, int(H), int(S), word=WORD, prefer=None, stack=_STACK, form=form
        )
    return sel


def _stock():
    """Return upstream's cuEquivariance triangle attention, with 5-D output."""
    global _STOCK
    if _STOCK is None:
        import protenix.model.triangular.layers as TL

        lib = TL.cuequivariance_triangular_attn

        def stock5(Q, K, V, Bi, mask=None, scale=None, _lib=lib):
            o_ = _lib(Q, K, V, Bi, mask, scale)
            o_ = o_[0] if isinstance(o_, (tuple, list)) else o_
            return o_ if o_.dim() == 5 else o_.unsqueeze(0)

        _STOCK = stock5
    return _STOCK


def _as5(t: torch.Tensor) -> torch.Tensor:
    return t if t.dim() == 5 else t.unsqueeze(0)


_DT = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Run triangle attention in the cuEquivariance layout.

    Inputs q, k, v are [B, N, H, S, D] or [N, H, S, D]. The output matches their rank.
    """
    S, H, D = int(q.shape[-2]), int(q.shape[-3]), int(q.shape[-1])
    q5, k5, v5 = _as5(q), _as5(k), _as5(v)
    b5 = bias if bias.dim() == 5 else (bias.unsqueeze(0) if bias.dim() == 4 else bias.reshape(1, 1, *bias.shape[-3:]))
    m5 = None if mask is None else (mask if mask.dim() == 5 else mask.unsqueeze(0))
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    form = "bias_only" if m5 is None else "mask_bias"
    COUNTS["calls"] += 1
    try:
        sel = _select(H, S, _DT.get(q.dtype, str(q.dtype)), form)
        out = _FACE.triangle_attention(q5, k5, v5, b5, m5, sc, word=WORD, prefer=None, selection=sel, form=form,
                                       stock=(_stock() if sel.row in _FACE.NEEDS_STOCK else None))
        row = sel.row
    except (_FACE.Refusal, NotImplementedError) + _CC_UNAVAILABLE as e:
        # Fall back to the kernel named in the error, `cueq` by default.
        kind = str(getattr(e, "kind", None) or type(e).__name__).split(":")[0][:60]
        fb = getattr(e, "fallback", None) or "cueq"
        REFUSED_KINDS[kind] = REFUSED_KINDS.get(kind, 0) + 1
        COUNTS["refused"] += 1
        _say_once(
            "refused:" + kind,
            f"[ptx_native_core] Triangle attention call not supported ({kind}: {str(e)[:160]}). Inputs: q "
            f"{tuple(q.shape)} {q.dtype} strides {tuple(q.stride())}, bias {tuple(bias.shape)} {bias.dtype}, mask "
            f"{None if mask is None else tuple(mask.shape)}. Falling back to kernel {fb!r}.",
        )
        out = _FACE.triangle_attention(q5, k5, v5, b5, m5, sc, word=fb, stock=_stock(), form=form)
        row = fb
        FALLBACK_ROWS[fb] = FALLBACK_ROWS.get(fb, 0) + 1
    ROWS[row] = ROWS.get(row, 0) + 1
    FORMS[form] = FORMS.get(form, 0) + 1
    COUNTS["native" if row == "triattn_native" else "other_row"] += 1
    SIZES[
        "lt512"
        if S < 512
        else "512_1023"
        if S < 1024
        else "1024_2047"
        if S < 2048
        else "2048_3072"
        if S <= 3072
        else "gt3072"
    ] += 1
    out = out[0] if isinstance(out, (tuple, list)) else out
    if q.dim() == 4 and out.dim() == 5:
        out = out[0]
    elif q.dim() == 5 and out.dim() == 4:
        out = out.unsqueeze(0)
    return out


def report() -> Dict[str, Any]:
    """Return install info and call counts per kernel."""
    r = dict(_INSTALL)
    r["counts"] = dict(COUNTS)
    r["rows"] = dict(ROWS)
    r["fallback_rows"] = dict(FALLBACK_ROWS)
    r["forms"] = dict(FORMS)
    r["refused_kinds"] = dict(REFUSED_KINDS)
    r["sizes"] = {k: n for k, n in SIZES.items() if n}
    r["selections"] = {f"H{h}S{s}:{fm}": getattr(sel, "row", "?") for (h, s, _dt, fm), sel in sorted(_SEL.items())[:24]}
    fb: Dict[str, int] = {}
    for name, mod in list(sys.modules.items()):
        if name.endswith(
            ("cuda_b.triattn_m1", "cuda_c.triattn_mw", "cuda.triattn_sm90", "cuda_sm80.triattn_sm80")
        ) and isinstance(getattr(mod, "FALLBACKS", None), dict):
            for k2, n in mod.FALLBACKS.items():
                fb[k2] = fb.get(k2, 0) + int(n or 0)
    r["pkg_fallbacks"] = fb
    return r


_INSTALL.update(_install())
if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    print(
        f"[FPF] ARM=T attention: core = opt_core {_INSTALL.get('opt_core')} kernels.triattn word={WORD} prefer=none "
        f"bind={_INSTALL.get('bind')} (cc {_INSTALL.get('cc')}, key {_INSTALL.get('key')}, package triattn_native "
        f"{_INSTALL.get('native_pkg')}) handles every size passed to it. Kernels at "
        f"{'/'.join(str(s) for s in PROBE_SIZES)} tokens: "
        f"{'/'.join(str(_INSTALL['select'].get(s)) for s in PROBE_SIZES)}. Unsupported calls use a fallback kernel "
        f"(counted in fallback_rows). Setup took {_INSTALL.get('load_s')} s.",
        flush=True,
    )
if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    print(f"[FPF] ARM=T attention: core SELECT {_INSTALL.get('describe')}", flush=True)
