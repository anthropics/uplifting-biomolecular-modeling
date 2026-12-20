"""Run triangle attention with the `flash_triattn` kernel, counting fallbacks to upstream.

The kernel takes cuEquivariance's `triangle_attention` arguments. Its results are deterministic but
not bit-identical to cuEquivariance. Torch and Triton are imported inside functions so that this
module imports without them.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..counters import Ledger
from ..report import emit, lever_line

NAME = "flash_triattn"
FAMILY = "F1"
LEVER = "F1.flash_triattn"
CLASS_OF_RECORD = "fast"

BELOW_GATE = "below_gate"
UNSUPPORTED = "unsupported"
KERNEL_UNAVAILABLE = "kernel_unavailable"


class Refusal(RuntimeError):
    """Raised when the kernel cannot run. `kind` names the reason."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        self.detail = detail
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


_PROBE: Optional[Dict[str, Any]] = None
_LOCK = threading.Lock()


def probe(refresh: bool = False) -> Dict[str, Any]:
    """Report whether the kernel can run in this process, without raising."""
    global _PROBE
    if _PROBE is not None and not refresh:
        return dict(_PROBE)
    out: Dict[str, Any] = {
        "ok": False,
        "kind": None,
        "detail": "",
        "torch": None,
        "triton": None,
        "device": None,
        "cc": None,
    }
    try:
        import torch  # noqa: WPS433

        out["torch"] = getattr(torch, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out.update(kind="torch_missing", detail=repr(e)[:200])
        _PROBE = out
        return dict(out)
    try:
        import triton  # noqa: F401

        out["triton"] = getattr(triton, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        out.update(kind="triton_missing", detail=repr(e)[:200])
        _PROBE = out
        return dict(out)
    try:
        if not torch.cuda.is_available():
            out.update(kind="no_cuda_device", detail="torch.cuda.is_available() is False")
            _PROBE = out
            return dict(out)
        idx = torch.cuda.current_device()
        cc = torch.cuda.get_device_capability(idx)
        out["device"] = torch.cuda.get_device_name(idx)
        out["cc"] = f"{cc[0]}.{cc[1]}"
        if cc[0] < 8:
            out.update(kind="cc_lt_8", detail=f"compute capability {out['cc']} < 8.0")
            _PROBE = out
            return dict(out)
    except Exception as e:  # noqa: BLE001
        out.update(kind="no_cuda_device", detail=repr(e)[:200])
        _PROBE = out
        return dict(out)
    try:
        kernel_module()
    except Refusal as r:
        out.update(kind=r.kind, detail=r.detail)
        _PROBE = out
        return dict(out)
    out["ok"] = True
    _PROBE = out
    return dict(out)


def require() -> Dict[str, Any]:
    """Return the `probe()` result, or raise if the kernel cannot run."""
    p = probe()
    if not p["ok"]:
        raise Refusal(p["kind"] or "kernel_import_failed", p["detail"])
    return p


_KMOD = None


def _core_copy_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), NAME + ".py")


def kernel_module():
    """Return the kernel module, either a kit's top-level `flash_triattn` or this package's copy."""
    global _KMOD
    if _KMOD is not None:
        return _KMOD
    with _LOCK:
        if _KMOD is not None:
            return _KMOD
        mod = sys.modules.get(NAME)
        if mod is None:
            try:
                if NAME in _routed_names():
                    mod = importlib.import_module(NAME)
                else:
                    mod = importlib.import_module("." + NAME, __package__)
            except Exception as e:  # noqa: BLE001
                raise Refusal("kernel_import_failed", repr(e)[:300])
        for fn in ("flash_triangle_attention", "flash_supported"):
            if not hasattr(mod, fn):
                raise Refusal("kernel_import_failed", f"module {getattr(mod, '__file__', '?')} is missing {fn}")
        _KMOD = mod
        return mod


def _routed_names() -> List[str]:
    from . import routed

    return list(routed())


def kernel_origin() -> str:
    """Return `core`, `kit` or `unavailable:<kind>` for the kernel module in use."""
    try:
        mod = kernel_module()
    except Refusal as r:
        return f"unavailable:{r.kind}"
    path = os.path.abspath(getattr(mod, "__file__", "") or "")
    return "core" if path == os.path.abspath(_core_copy_path()) else "kit"


def kernel_impl() -> str:
    try:
        path = getattr(kernel_module(), "__file__", None)
        with open(path, "rb") as fh:
            return f"{NAME}@{hashlib.sha256(fh.read()).hexdigest()[:8]}"
    except Exception:  # noqa: BLE001
        return f"{NAME}@unavailable"


def ledger(
    min_tokens: int = 0,
    *,
    expected: Tuple[str, ...] = (BELOW_GATE,),
    impl: Optional[str] = None,
    origin: Optional[str] = None,
    **kw,
) -> Ledger:
    """Create the per-process counters for this optimization.

    `expected` lists the allowed fallback reasons.
    """
    return Ledger(
        LEVER,
        impl=impl if impl is not None else NAME,
        origin=origin,
        min_tokens=int(min_tokens),
        expected=expected,
        **kw,
    )


def emit_line(ledger: Ledger, tag: str, **evidence) -> str:
    """Print the status line, filling in unset fields from the kernel in use."""
    if ledger.origin is None:
        ledger.origin = kernel_origin()
    if ledger.impl in (None, NAME):
        ledger.impl = kernel_impl()
    if "cells" not in evidence:
        key, note = cells_key()
        if key is not None:
            evidence["cells"] = key
        if note is not None and "cells_note" not in evidence:
            evidence["cells_note"] = note
    if "settings" not in evidence:
        word = settings_word()
        if word is not None:
            evidence["settings"] = word
    return emit(ledger.line(tag, **evidence))


def settings_word() -> Optional[str]:
    try:
        mod = kernel_module()
    except Refusal:
        return None
    f = getattr(mod, "settings_word", None)
    return f() if callable(f) else None


def cells_key() -> Tuple[Optional[str], Optional[str]]:
    try:
        mod = kernel_module()
    except Refusal:
        return None, None
    f, g = getattr(mod, "cells_key", None), getattr(mod, "cells_note", None)
    return (f() if callable(f) else None), (g() if callable(g) else None)


def shape_key(q) -> str:
    """Return a `N<n>xS<s>xD<d>xH<h>` key for a `[B, N, H, S, D]` q tensor."""
    s = tuple(int(x) for x in q.shape)
    s = (1,) * (5 - len(s)) + s if len(s) < 5 else s[-5:]
    return f"N{s[1]}xS{s[3]}xD{s[4]}xH{s[2]}"


SERVE_DTYPES = ("bfloat16", "float16")


def triangle_attention(
    q,
    k,
    v,
    bias,
    mask=None,
    scale=None,
    *,
    ledger: Ledger,
    stock: Optional[Callable] = None,
    min_tokens: Optional[int] = None,
    serve_dtypes: Tuple[str, ...] = SERVE_DTYPES,
    **kernel_kwargs,
):
    """Run triangle attention with the flash kernel, falling back to `stock`.

    Fallback reasons are recorded in `ledger`. With `stock=None`, a fallback raises an error.
    """
    reason, mod = _gate(q, k, v, bias, mask, ledger=ledger, min_tokens=min_tokens, serve_dtypes=serve_dtypes)
    if reason is not None:
        ledger.fallback(reason)
        if stock is None:
            raise Refusal(
                "no_stock_for_fallback",
                f"cannot run the kernel for this call ({reason}) and the adapter gave no fallback function",
            )
        return stock(q, k, v, bias, mask, scale)
    build_failed = getattr(mod, "BuildFailed", ())
    try:
        out = mod.flash_triangle_attention(q, k, v, bias, mask=mask, scale=scale, **kernel_kwargs)
    except build_failed as e:  # Don't fall back to `stock` when the kernel fails to build.
        raise Refusal("build_failed", str(e)) from e
    ledger.serve(shape_key(q))
    return out


def _gate(q, k, v, bias, mask, *, ledger: Ledger, min_tokens: Optional[int], serve_dtypes: Tuple[str, ...]):
    """Return `(reason, module)`, where `reason` is None if the kernel should run."""
    gate = int(ledger.min_tokens or 0) if min_tokens is None else int(min_tokens)
    sq = int(q.shape[-2])
    reason: Optional[str] = None
    mod = None
    if gate and sq < gate:
        reason = BELOW_GATE
    elif _compute_dtype_name(q) not in serve_dtypes:
        reason = f"{UNSUPPORTED}:dtype_{_compute_dtype_name(q)}"
    else:
        try:
            mod = kernel_module()
        except Refusal as r:
            reason = f"{KERNEL_UNAVAILABLE}:{r.kind}"
        if mod is not None:
            ok, why = (
                mod.flash_supported(q, k, v, bias, mask)
                if _supports_mask_arg(mod)
                else mod.flash_supported(q, k, v, bias)
            )
            if not ok:
                reason = f"{UNSUPPORTED}:{why}"
    return reason, mod


def query_blocks(sq: int, qblock: int) -> List[Tuple[int, int]]:
    sq, qblock = int(sq), int(qblock)
    if qblock <= 0 or qblock >= sq:
        return [(0, sq)]
    return [(j0, min(sq, j0 + qblock)) for j0 in range(0, sq, qblock)]


INPLANE_INT32_LIM = 2**31 - 2**24  # Limit on the kernel's int32 offsets into the bias.


def inplane_int32_safe(b) -> bool:
    """Return True if offsets within the last two dims of `b` stay below `INPLANE_INT32_LIM`."""
    rows, cols = int(b.shape[-2]), int(b.shape[-1])
    colsp = -(-cols // 16) * 16
    return max(rows - 1, 0) * abs(int(b.stride(-2))) + max(colsp - 1, 0) * abs(int(b.stride(-1))) < INPLANE_INT32_LIM


def triangle_attention_qblocks(
    q,
    k,
    v,
    bias,
    mask=None,
    scale=None,
    *,
    qblock: int,
    ledger: Ledger,
    stock: Optional[Callable] = None,
    min_tokens: Optional[int] = None,
    serve_dtypes: Tuple[str, ...] = SERVE_DTYPES,
    **kernel_kwargs,
):
    """Like `triangle_attention`, but launch the kernel once per block of `qblock` queries.

    This keeps the kernel's per-launch bias copy small.
    """
    reason, mod = _gate(q, k, v, bias, mask, ledger=ledger, min_tokens=min_tokens, serve_dtypes=serve_dtypes)
    if reason is not None:
        ledger.fallback(reason)
        if stock is None:
            raise Refusal(
                "no_stock_for_fallback",
                f"cannot run the kernel for this call ({reason}) and the adapter gave no fallback function",
            )
        return stock(q, k, v, bias, mask, scale)
    if int(bias.dim()) < 2 or int(bias.shape[-2]) != int(q.shape[-2]):
        raise ValueError(
            f"triangle_attention_qblocks: bias {tuple(bias.shape)} must have the query dimension "
            f"S_q={int(q.shape[-2])} at position -2"
        )
    build_failed = getattr(mod, "BuildFailed", ())
    import torch  # noqa: WPS433

    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    sq, sk = int(q.shape[-2]), int(k.shape[-2])
    # Cap `qblock` so offsets into the kernel's bias copy fit in int32.
    qblock = max(1, min(int(qblock) if int(qblock) > 0 else sq, (2**31 - 2**24) // (-(-sk // 16) * 16)))
    out = None
    for j0, j1 in query_blocks(sq, qblock):
        bv = bias[..., j0:j1, :]
        if inplane_int32_safe(bv):
            bj = bv
        else:  # This view's offsets could overflow int32, so make a contiguous copy.
            bj = torch.empty(tuple(bv.shape), dtype=torch.float32, device=bv.device)
            bj.copy_(bv)
        try:
            ob = mod.flash_triangle_attention(q[..., j0:j1, :], k, v, bj, mask=mask, scale=scale, **kernel_kwargs)
        except build_failed as e:
            raise Refusal("build_failed", str(e)) from e
        del bj
        if out is None:
            if j0 == 0 and j1 == sq:
                out = ob
                break
            out = ob.new_empty(tuple(ob.shape[:-2]) + (sq,) + tuple(ob.shape[-1:]))
        out[..., j0:j1, :].copy_(ob)
        del ob
    ledger.serve(shape_key(q))
    return out


def _compute_dtype_name(q) -> str:
    """Return the dtype the kernel computes in: q's, or the CUDA autocast dtype."""
    name = str(getattr(q, "dtype", "unknown")).replace("torch.", "")
    try:
        import torch  # noqa: WPS433

        if torch.is_autocast_enabled():
            name = str(torch.get_autocast_dtype("cuda")).replace("torch.", "")
    except Exception:  # noqa: BLE001
        pass
    return name


def _supports_mask_arg(mod) -> bool:
    fn = getattr(mod, "flash_supported", None)
    code = getattr(fn, "__code__", None)
    return bool(code is not None and "mask" in code.co_varnames[: code.co_argcount])


PREPPED_NEEDS = (
    "_launch_prep", "_launch", "pick_config", "_launch_or_safe", "_five_axes", "_axis_sizes", "_kernel_dtypes",
    "_exp_mode", "_device_cc", "_triton_mm", "_ONES", "_SUPPORTED_D", "_SUPPORTED_DTYPES", "_BIAS16_ENABLED",
    "_BIAS16_MIN_SK", "_IP_DEFAULT", "_EXACT_DEFAULT", "_LIBDEVICE_DEFAULT", "_safe", "triton",
)


class Prepped(object):
    """Bias tensors prepared once by `prep_bias` and reused across launches."""

    __slots__ = (
        "bias32", "bias16", "flags", "n_flags", "has16", "B", "H", "SQ", "SK", "SKp", "D", "dtype", "device", "nbytes",
    )

    def __init__(self, **kw):
        for k_ in self.__slots__:
            setattr(self, k_, kw.get(k_))

    def dims(self):
        return (int(self.B), int(self.H), int(self.SQ), int(self.SK))


def _prepped_module():
    mod = kernel_module()
    if callable(getattr(mod, "prep_bias", None)) and callable(getattr(mod, "flash_triangle_attention_prepped", None)):
        return mod
    missing = [n for n in PREPPED_NEEDS if not hasattr(mod, n)]
    if missing:
        raise Refusal(
            "prepped_unavailable",
            "the flash_triattn module in use (%s) is missing %s"
            % (getattr(mod, "__file__", "?"), ",".join(missing[:4])),
        )
    return mod


def prep_bias(bias, *, head_dim: int, dtype, device=None) -> Prepped:
    """Run the kernel's bias-preparation pass once on a `[B, 1, H, S_q, S_k]` bias.

    The bias strides must pass `inplane_int32_safe`, which this function does not check.
    """
    import torch

    mod = _prepped_module()
    own = getattr(mod, "prep_bias", None)
    if callable(own):
        return own(bias, head_dim=int(head_dim), dtype=dtype, device=device)
    triton = mod.triton
    bias = mod._five_axes(bias)
    B, one, H, SQ, SK = (int(x) for x in bias.shape)
    if one != 1:
        raise ValueError(f"prep_bias: bias must be [B, 1, H, S_q, S_k], got {tuple(bias.shape)}")
    D = int(head_dim)
    if dtype not in mod._SUPPORTED_DTYPES or D not in mod._SUPPORTED_D:
        raise ValueError(f"prep_bias: unsupported dtype/head_dim {dtype}/{D}")
    dev = bias.device if device is None else device
    SKp = -(-SK // 16) * 16
    if SQ * SKp >= 2**31:
        raise ValueError("prep_bias: bias plane too large (S_q * ceil16(S_k) >= 2**31), prepare it per query block")
    if bias.dtype != torch.float32:
        bias = bias.float()
    cfg = mod.pick_config(D, SQ, SK, H, dtype, dev)
    want16 = bool(cfg.get("BIAS16", mod._BIAS16_ENABLED and SK >= mod._BIAS16_MIN_SK))
    if dtype == torch.float32:
        want16 = False
    PB, PK = 32, 128
    nqb = triton.cdiv(SQ, PB)
    n_flags = B * H * nqb
    bias32 = torch.empty((B, 1, H, SQ, SKp), dtype=torch.float32, device=dev)
    if want16:
        bias16_t = torch.empty((B, 1, H, SQ, SKp), dtype=dtype, device=dev)
        flags = torch.empty((max(n_flags, 1),), dtype=torch.int32, device=dev)
    else:
        bias16_t = bias32
        flags = torch.ones((1,), dtype=torch.int32, device=dev) if mod._ONES.get(dev) is None else mod._ONES[dev]
        mod._ONES[dev] = flags
        n_flags = 1
    mod._launch_prep(
        (nqb, B * H),
        (bias, bias32, bias16_t, flags),
        (bias.stride(0), bias.stride(2), bias.stride(3), bias.stride(4), H, SQ, SK, SKp, nqb),
        dict(PB=PB, PK=PK, MAKE16=want16),
    )
    nbytes = bias32.numel() * 4 + ((bias16_t.numel() * bias16_t.element_size() + flags.numel() * 4) if want16 else 0)
    return Prepped(
        bias32=bias32,
        bias16=(bias16_t if want16 else None),
        flags=(flags if want16 else None),
        n_flags=int(n_flags),
        has16=bool(want16),
        B=B,
        H=H,
        SQ=SQ,
        SK=SK,
        SKp=SKp,
        D=D,
        dtype=dtype,
        device=dev,
        nbytes=int(nbytes),
    )


def flash_prepped(
    q,
    k,
    v,
    prep: Prepped,
    mask=None,
    scale=None,
    *,
    exact_exp=None,
    use_libdevice=None,
    config=None,
    out_dtype=None,
    input_precision=None,
):
    """Like `flash_triangle_attention`, but take a bias already prepared by `prep_bias`.

    Keep this in sync with `flash_triangle_attention` so outputs stay bit-identical.
    """
    import math
    import torch

    mod = _prepped_module()
    own = getattr(mod, "flash_triangle_attention_prepped", None)
    if callable(own):
        return own(
            q,
            k,
            v,
            prep,
            mask=mask,
            scale=scale,
            exact_exp=exact_exp,
            use_libdevice=use_libdevice,
            config=config,
            out_dtype=out_dtype,
            input_precision=input_precision,
        )
    triton = mod.triton
    if exact_exp is None:
        exact_exp = mod._EXACT_DEFAULT
    if use_libdevice is None:
        use_libdevice = mod._LIBDEVICE_DEFAULT
    q, k, v = mod._five_axes(q), mod._five_axes(k), mod._five_axes(v)
    mask = None if mask is None else mod._five_axes(mask)
    B, N, H, SQ, SK, D = map(int, mod._axis_sizes(q, k, v, None, mask))
    if prep.dims() != (B, H, SQ, SK) or int(prep.D) != D:
        raise ValueError(
            f"flash_prepped: prep was made for (B, H, S_q, S_k, D) = {prep.dims() + (prep.D,)}, got {(B, H, SQ, SK, D)}"
        )
    q, k, v, mask = mod._kernel_dtypes(q, k, v, mask)
    if q.dtype != prep.dtype:
        raise ValueError(f"flash_prepped: prep was made for q dtype {prep.dtype}, but the call computes in {q.dtype}")
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    odt = q.dtype if out_dtype is None else out_dtype
    out = torch.empty((B, N, H, SQ, D), dtype=odt, device=q.device)
    if out.numel() == 0:
        return out
    if SK == 0:
        return out.fill_(float("nan"))
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if mask is not None:
        mask_u8 = mask.view(torch.uint8)
        smb, smi, smk = mask_u8.stride(0), mask_u8.stride(1), mask_u8.stride(4)
        has_mask = True
    else:
        mask_u8 = out
        smb = smi = smk = 0
        has_mask = False
    cfg = dict(config) if config is not None else mod.pick_config(D, SQ, SK, H, q.dtype, q.device)
    want16 = bool(cfg.get("BIAS16", mod._BIAS16_ENABLED and SK >= mod._BIAS16_MIN_SK)) and prep.has16
    if q.dtype == torch.float32:
        want16 = False
    SKp = int(prep.SKp)
    bias32 = prep.bias32
    if want16:
        bias16_t, flags, n_flags = prep.bias16, prep.flags, int(prep.n_flags)
    else:
        bias16_t = bias32
        flags = (
            torch.ones((1,), dtype=torch.int32, device=q.device)
            if mod._ONES.get(q.device) is None
            else mod._ONES[q.device]
        )
        mod._ONES[q.device] = flags
        n_flags = 1
    int_args = (
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias32.stride(0), bias32.stride(2), bias32.stride(3),
        smb, smi, smk,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N, SQ, SK, H, n_flags,
    )

    def _attn(c) -> None:
        bm, bn, rows, order = c["BLOCK_M"], c["BLOCK_N"], c["ROWS"], int(c.get("ORDER", 0))
        assert rows in (1, 2, 4), rows
        n_q, n_r = triton.cdiv(SQ, bm), triton.cdiv(N, rows)
        grid = (n_q, n_r, B * H) if order == 0 else (n_r, n_q, B * H)
        if int(bn) * max(int(k.stride(3)), int(v.stride(3))) + D >= 2**31 or SQ * SKp >= 2**31:
            raise ValueError("flash_triangle_attention: tensor too large for int32 tile offsets")
        const_kwargs = dict(
            HEAD_DIM=D,
            BLOCK_M=bm,
            BLOCK_N=bn,
            ROWS=rows,
            HAS_MASK=has_mask,
            EXP_MODE=mod._exp_mode(bool(exact_exp), bool(use_libdevice)),
            BIAS16=1 if want16 else 0,
            ORDER=order,
            MSCAN=1024,
            NFLAG=max(1024, triton.next_power_of_2(n_flags)),
            IP=(input_precision or mod._IP_DEFAULT),
        )
        mod._launch(
            grid,
            (q, k, v, bias32, bias16_t, flags, mask_u8, out),
            int_args,
            float(scale),
            const_kwargs,
            c["num_warps"],
            c["num_stages"],
        )

    mod._launch_or_safe(
        _attn,
        cfg,
        D,
        q.dtype,
        explicit=config is not None,
        where=mod._safe.where_word(mod._device_cc(q.device) if q.is_cuda else None, mod._triton_mm()),
    )
    return out


def triangle_attention_prepped(
    q,
    k,
    v,
    bias,
    prep: Prepped,
    mask=None,
    scale=None,
    *,
    ledger: Ledger,
    stock: Optional[Callable] = None,
    min_tokens: Optional[int] = None,
    serve_dtypes: Tuple[str, ...] = SERVE_DTYPES,
    **kernel_kwargs,
):
    """Like `triangle_attention`, using a bias from `prep_bias`."""
    reason, mod = _gate(q, k, v, bias, mask, ledger=ledger, min_tokens=min_tokens, serve_dtypes=serve_dtypes)
    if reason is not None:
        ledger.fallback(reason)
        if stock is None:
            raise Refusal(
                "no_stock_for_fallback",
                f"cannot run the kernel for this call ({reason}) and the adapter gave no fallback function",
            )
        return stock(q, k, v, bias, mask, scale)
    build_failed = getattr(mod, "BuildFailed", ())
    try:
        out = flash_prepped(q, k, v, prep, mask=mask, scale=scale, **kernel_kwargs)
    except build_failed as e:
        raise Refusal("build_failed", str(e)) from e
    ledger.serve(shape_key(q))
    return out


def prep_bias_qblocks(bias, *, qblock: int, head_dim: int, dtype) -> List[Tuple[int, int, Prepped]]:
    """Run `prep_bias` on each query block of `bias`."""
    import torch

    sq, sk = int(bias.shape[-2]), int(bias.shape[-1])
    qb = max(1, min(int(qblock) if int(qblock) > 0 else sq, (2**31 - 2**24) // (-(-sk // 16) * 16)))
    preps = []
    for j0, j1 in query_blocks(sq, qb):
        bv = bias[..., j0:j1, :]
        if inplane_int32_safe(bv):
            bj = bv
        else:
            bj = torch.empty(tuple(bv.shape), dtype=torch.float32, device=bv.device)
            bj.copy_(bv)
        preps.append((j0, j1, prep_bias(bj, head_dim=head_dim, dtype=dtype)))
        del bj
    return preps


def triangle_attention_prepped_qblocks(
    q,
    k,
    v,
    bias,
    preps: List[Tuple[int, int, Prepped]],
    mask=None,
    scale=None,
    *,
    ledger: Ledger,
    stock: Optional[Callable] = None,
    min_tokens: Optional[int] = None,
    serve_dtypes: Tuple[str, ...] = SERVE_DTYPES,
    **kernel_kwargs,
):
    reason, mod = _gate(q, k, v, bias, mask, ledger=ledger, min_tokens=min_tokens, serve_dtypes=serve_dtypes)
    if reason is not None:
        ledger.fallback(reason)
        if stock is None:
            raise Refusal(
                "no_stock_for_fallback",
                f"cannot run the kernel for this call ({reason}) and the adapter gave no fallback function",
            )
        return stock(q, k, v, bias, mask, scale)
    build_failed = getattr(mod, "BuildFailed", ())
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    sq = int(q.shape[-2])
    out = None
    for j0, j1, pj in preps:
        try:
            ob = flash_prepped(q[..., j0:j1, :], k, v, pj, mask=mask, scale=scale, **kernel_kwargs)
        except build_failed as e:
            raise Refusal("build_failed", str(e)) from e
        if out is None:
            if j0 == 0 and j1 == sq:
                out = ob
                break
            out = ob.new_empty(tuple(ob.shape[:-2]) + (sq,) + tuple(ob.shape[-1:]))
        out[..., j0:j1, :].copy_(ob)
        del ob
    ledger.serve(shape_key(q))
    return out
