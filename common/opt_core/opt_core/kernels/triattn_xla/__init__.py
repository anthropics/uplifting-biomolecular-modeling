"""Triangle attention for JAX using precompiled GPU kernels behind one XLA-FFI launcher.

q, k, v are [B, N, H, S, D] ("BNHSD") or [B, N, S, H, D] ("BNSHD"). `bias` is [B, H, S, S], shared
across N. `mask` is [B, N, S], with True meaning attend.

The kernels are FORWARD ONLY by default, and differentiating through them raises `Refused`. Passing
vjp="auto" or another name in VJP_WORDS selects a differentiable kernel.
MODEL_OPT_LEVERS_OFF=triattn_xla:vjp disables it.

Numerics class: bf16 tensor-core products, fp32 softmax and bias -- the class of the K2B
Triton kernel and of cuEquivariance; deterministic. This describes the `cuda_sm90a` kernel.

A row with no attended key attends uniformly (mean of v) -- the cuEquivariance / K2B semantics.
"""

import ctypes
import functools
import json
import math
import os
import platform
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ... import cell_census as _CENSUS

__all__ = [
    "triangle_attention", "select", "report", "reference", "cells", "manifest", "Refused", "ROWS", "VJP_WORDS",
    "FALLBACK", "levers_off", "compute_capability", "vector_cases", "vector_inputs", "__version__",
]
__version__ = "1.6.1"

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROWS = ("triattn_native", "cuda_sm90a", "cuda_80", "k2b_aot")
VJP_WORDS = ("auto", "attbwd", "flash", "flash_xla")  # Values of vjp= that select the differentiable kernel.
FALLBACK = "stock: xla"
LEVER = "triattn_xla"
_CELLS: Optional[dict] = None
_MANIFEST: Optional[dict] = None
COUNTS: Dict[str, int] = {"triattn_native": 0, "cuda_sm90a": 0, "cuda_80": 0, "k2b_aot": 0, "vjp": 0, "refused": 0}
LAST_REFUSAL: Dict[str, str] = {}


class Refused(NotImplementedError):
    """Raised when no kernel can handle a call. `.fallback` names what the caller should use."""

    def __init__(self, msg: str, fallback: str = FALLBACK, reasons: Optional[Dict[str, str]] = None):
        NotImplementedError.__init__(self, msg)
        self.fallback = fallback
        self.reasons = dict(reasons or {})


def cells() -> dict:
    global _CELLS
    if _CELLS is None:
        with open(os.path.join(PKG_DIR, "CELLS.json"), encoding="utf-8") as fh:
            _CELLS = json.load(fh)
    return _CELLS


def manifest() -> dict:
    global _MANIFEST
    if _MANIFEST is None:
        with open(os.path.join(PKG_DIR, "manifest.json"), encoding="utf-8") as fh:
            _MANIFEST = json.load(fh)
    return _MANIFEST


def binaries(kind: Optional[str] = None) -> List[dict]:
    return [b for b in manifest().get("binaries", []) if kind is None or b.get("kind") == kind]


def levers_off() -> List[str]:
    """Return the MODEL_OPT_LEVERS_OFF entries that address this package."""
    raw = os.environ.get("MODEL_OPT_LEVERS_OFF", "")
    words = [w.strip() for w in raw.replace(";", ",").replace(" ", ",").split(",") if w.strip()]
    return [w for w in words if w == LEVER or w.startswith(LEVER + ":")]


def row_switched_off(row: str) -> Optional[str]:
    off = levers_off()
    if LEVER in off:
        return "disabled by MODEL_OPT_LEVERS_OFF=" + LEVER
    if (LEVER + ":" + row) in off:
        return "disabled by MODEL_OPT_LEVERS_OFF=" + LEVER + ":" + row
    return None


@functools.lru_cache(maxsize=None)
def old_driver() -> Optional[str]:
    """Return why the driver can't run CUDA 13 kernels, or None."""
    version = ctypes.c_int()
    try:
        if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) or version.value >= 13000:
            return None
    except (OSError, AttributeError):
        return None
    have = "%d.%d" % (version.value // 1000, version.value % 1000 // 10)
    print(
        "[opt_core] WARNING: Some prebuilt kernels require an NVIDIA driver for CUDA 13.0 or newer, but this process "
        "loaded libcuda.so.1 for CUDA %s, so slower kernels are used. Use a host with a newer driver or, on a data "
        "center GPU, put the cuda-compat directory for CUDA 13.0 (often /usr/local/cuda-13.0/compat) first in "
        "LD_LIBRARY_PATH and restart." % have,
        file=sys.stderr,
        flush=True,
    )
    return "driver:cuda_%s_below_13.0" % have


def old_glibc(entry: dict) -> Optional[str]:
    """Return an error message if a manifest entry needs a newer glibc, else None."""
    need, (name, have) = (entry.get("requires") or {}).get("GLIBC_max"), platform.libc_ver()
    numbers = lambda version: [int(n) for n in re.findall(r"\d+", version)]  # noqa: E731
    if need and name == "glibc" and numbers(have) < numbers(need):
        return "cannot load %s: requires glibc %s, found %s" % (entry["file"], need, have)
    return None


def compute_capability(device: Any = None) -> str:
    """Return a jax device's compute capability as '<major>.<minor>'.

    TRIATTN_XLA_CC overrides it, e.g. when tracing on a host without the target GPU.
    """
    env = os.environ.get("TRIATTN_XLA_CC")
    if env:
        return env.strip()
    if device is None:
        import jax

        device = jax.devices()[0]
    cc = getattr(device, "compute_capability", None)
    if cc is None:
        return "none:" + str(getattr(device, "platform", "?"))
    return str(cc)


def arch_for_cc(cc: str) -> Optional[str]:
    """Return the cubin architecture for a compute capability, defaulting to sm_80 for 8.x."""
    ent = cells().get("by_cc", {}).get(cc)
    if ent and ent.get("arch"):
        return ent["arch"]
    if cc.startswith("8."):
        return "sm_80"
    return None


def row_order(cc: str) -> List[str]:
    ent = cells().get("by_cc", {}).get(cc)
    if ent:
        return list(ent.get("order", []))
    if cc.startswith("8."):
        return list(cells().get("by_cc", {}).get("8.0", {}).get("order", ["k2b_aot"]))
    return []


def rule_refusal(
    cc: str, row: str, dtype: str, head_dim: int, S: int, has_mask: Optional[bool] = None
) -> Optional[str]:
    """Return why the CELLS.json rules prefer another kernel for this call, or None."""
    rules = cells().get("by_cc", {}).get(cc, {}).get("rules", {}).get(row, {})
    if has_mask and isinstance(rules.get("masked"), dict):
        rules = dict(rules, **rules["masked"])
    min_s = rules.get("min_S_by_head_dim", {}).get(str(int(head_dim)), rules.get("min_S"))
    if min_s is not None and S < int(min_s):
        return "S %d < %d: %s (CELLS.json by_cc %s rules)" % (
            S,
            int(min_s),
            rules.get("why", "another kernel is faster below this size"),
            cc,
        )
    max_x = rules.get("max_S_excl")
    if max_x is not None and S >= int(max_x):
        return "S %d >= %d: %s (CELLS.json by_cc %s rules)" % (
            S,
            int(max_x),
            rules.get("why_above", rules.get("why", "another kernel is as fast or faster from this size")),
            cc,
        )
    hds = rules.get("auto_head_dims")
    if hds and int(head_dim) not in [int(h) for h in hds]:
        return (
            "head_dim %d not in %s for this kernel with impl=auto on compute capability %s (CELLS.json rules: %s)"
            % (int(head_dim), hds, cc, rules.get("why_head_dims", "no tuned configuration"))
        )
    only = rules.get("dtypes")
    if only and dtype not in only:
        return "dtype %s not in %s for this kernel on compute capability %s (CELLS.json rules)" % (dtype, only, cc)
    return None


def _dtype_name(dt) -> str:
    s = str(getattr(dt, "name", dt)).lower().replace("jnp.", "").replace("numpy.", "")
    return {"bfloat16": "bf16", "float32": "fp32", "float16": "fp16"}.get(s, s)


def select(
    cc: str,
    dtype,
    head_dim: int,
    S: int,
    N: int = 1,
    H: int = 1,
    B: int = 1,
    has_mask: bool = True,
    impl: str = "auto",
    bias_dtype=None,
    SK: Optional[int] = None,
) -> Tuple[str, dict]:
    """Pick the kernel for a call and return (name, call parameters), or raise `Refused`.

    Also records the decision for statistics.
    """
    try:
        row, cell = _select(
            cc, dtype, head_dim, S, N=N, H=H, B=B, has_mask=has_mask, impl=impl, bias_dtype=bias_dtype, SK=SK
        )
    except Refused as r:
        _census(cc, dtype, head_dim, S, H, impl, None, dict(LAST_REFUSAL), r)
        raise
    _census(cc, dtype, head_dim, S, H, impl, row, dict(LAST_PASSED), None)
    return row, cell


LAST_PASSED: Dict[str, str] = {}  # Reasons the last successful select() skipped kernels, keyed by kernel name.


def _census(cc, dtype, head_dim, S, H, impl, row, reasons, refusal) -> None:
    """Record how a kernel selection was decided."""
    try:
        ccs = str(cc)
        ent = cells().get("by_cc", {}).get(ccs)
        ckey = ("by_cc:%s" % ccs) if ent else None
        near = "by_cc:8.0" if (ent is None and ccs.startswith("8.")) else None
        key = dict(
            cc=ccs,
            stack="jax",
            dtype=_dtype_name(dtype),
            shape="D%sH%s" % (int(head_dim), int(H)),
            bucket="S=%d" % int(S),
            form="fwd",
            word=impl,
        )
        # Kernels skipped for reasons other than a CELLS.json preference.
        named = [(r, w) for r, w in (reasons or {}).items() if r != "*" and "CELLS.json" not in str(w)]
        # Report a missing or unloadable kernel file first, so that it triggers a warning.
        named.sort(key=lambda item: not any(w in str(item[1]) for w in ("missing on disk", "cannot ")))
        if refusal is not None:
            first = named[0] if named else next(iter((reasons or {"-": "-"}).items()))
            _CENSUS.record(
                "triattn_xla",
                key,
                "named_fallback",
                "caller:xla",
                cell_id=ckey or near,
                refused="%s:%s" % (first[0], first[1]),
                note="raised",
            )
        elif impl != "auto":
            _CENSUS.record("triattn_xla", key, "opt_in", row, cell_id=ckey or near)
        elif named:
            _CENSUS.record("triattn_xla", key, "named_fallback", row, cell_id=ckey or near, refused="%s:%s" % named[0])
        elif ckey is None:
            _CENSUS.record(
                "triattn_xla",
                key,
                "inherited",
                row,
                cell_id=near,
                note="guard:cc(same_major_rule:sm_80_cubin)" if near else "family:none(no_by_cc_entry)",
            )
        else:
            _CENSUS.record(
                "triattn_xla",
                key,
                "cell_hit",
                row,
                cell_id=ckey,
                note=("rule:" + ",".join(sorted(reasons))) if reasons else "",
            )
    except Exception:  # Recording must never break a selection.
        return


def _select(
    cc: str,
    dtype,
    head_dim: int,
    S: int,
    N: int = 1,
    H: int = 1,
    B: int = 1,
    has_mask: bool = True,
    impl: str = "auto",
    bias_dtype=None,
    SK: Optional[int] = None,
) -> Tuple[str, dict]:
    from . import _k2b, _cuda, _native, _sm80

    dt = _dtype_name(dtype)
    SK = S if SK is None else SK
    order = [impl] if impl != "auto" else row_order(cc)
    if impl != "auto" and impl not in ROWS:
        raise Refused(
            "triattn_xla: unknown impl %r, expected one of: %s; fallback: %s" % (impl, ", ".join(ROWS), FALLBACK)
        )
    reasons: Dict[str, str] = {}
    if not order:
        reasons["*"] = (
            "no kernel for compute capability %s (supported: triattn_native and cuda_sm90a 9.0, cuda_80 "
            "8.0, k2b_aot 9.0 and 8.x)" % cc
        )
    for row in order:
        off = row_switched_off(row)
        if off:
            reasons[row] = off
            continue
        if row == "triattn_native":
            why = _native.cannot_serve(cc, dt, head_dim, S, SK, N, H, B, has_mask, bias_dtype)
        elif row == "cuda_sm90a":
            why = _cuda.cannot_serve(cc, dt, head_dim, S, SK, N, H, B, has_mask, bias_dtype)
        elif row == "cuda_80":
            why = _sm80.cannot_serve(cc, dt, head_dim, S, SK, N, H, B, has_mask, bias_dtype)
        elif row == "k2b_aot":
            why = _k2b.cannot_serve(cc, dt, head_dim, S, SK, N, H, B, has_mask)
        else:
            why = "not a kernel of this package"
        if why is None and impl == "auto":
            why = rule_refusal(cc, row, dt, head_dim, S, has_mask=has_mask)
        if why is None:
            LAST_PASSED.clear()
            LAST_PASSED.update(reasons)
            return row, {
                "cc": cc,
                "dtype": dt,
                "head_dim": head_dim,
                "S": S,
                "SK": SK,
                "N": N,
                "H": H,
                "B": B,
                "has_mask": bool(has_mask),
            }
        reasons[row] = why
    COUNTS["refused"] += 1
    LAST_REFUSAL.clear()
    LAST_REFUSAL.update(reasons)
    raise Refused(
        "triattn_xla: no kernel supports cc=%s dtype=%s D=%d S=%d N=%d H=%d B=%d mask=%s. Reasons: %s; fallback: %s"
        % (cc, dt, head_dim, S, N, H, B, bool(has_mask), "; ".join("%s: %s" % kv for kv in reasons.items()), FALLBACK),
        FALLBACK,
        reasons,
    )


_LAYOUTS = {"BNHSD": 0, "BNSHD": 1}


def _canon(q, k, v, bias, mask, layout: str):
    """Normalize q/k/v to rank 5, bias to [B, H, SQ, SK] and mask to uint8 [B, N, SK]."""
    import jax.numpy as jnp

    if layout not in _LAYOUTS:
        raise Refused(
            "triattn_xla: layout %r not supported, expected BNHSD or BNSHD; fallback: %s" % (layout, FALLBACK)
        )
    squeeze = False
    if q.ndim == 4:
        q, k, v = q[None], k[None], v[None]
        squeeze = True
    if q.ndim != 5 or k.ndim != 5 or v.ndim != 5:
        raise Refused("triattn_xla: q/k/v must be rank 4 or 5 (got %d); fallback: %s" % (q.ndim, FALLBACK))
    B, N = int(q.shape[0]), int(q.shape[1])
    D = int(q.shape[4])
    if layout == "BNHSD":
        H, SQ = int(q.shape[2]), int(q.shape[3])
        SK = int(k.shape[3])
    else:
        SQ, H = int(q.shape[2]), int(q.shape[3])
        SK = int(k.shape[2])
    if bias.ndim == 3:
        bias = bias[None]
    if bias.ndim == 5:
        if int(bias.shape[1]) != 1:
            raise Refused("triattn_xla: rank-5 bias must be [B,1,H,SQ,SK]; fallback: %s" % FALLBACK)
        bias = bias[:, 0]
    if bias.ndim != 4 or tuple(int(x) for x in bias.shape[1:]) != (H, SQ, SK):
        raise Refused(
            "triattn_xla: bias shape %s does not match [B,H,SQ,SK]=[*,%d,%d,%d]; fallback: %s"
            % (tuple(bias.shape), H, SQ, SK, FALLBACK)
        )
    if int(bias.shape[0]) != B:
        if int(bias.shape[0]) == 1:
            bias = jnp.broadcast_to(bias, (B, H, SQ, SK))
        else:
            raise Refused(
                "triattn_xla: bias batch %d does not match B=%d; fallback: %s" % (int(bias.shape[0]), B, FALLBACK)
            )
    if mask is not None:
        if mask.ndim == 5:
            mask = mask[:, :, 0, 0, :]
        elif mask.ndim == 2:
            mask = mask[None]
        if mask.ndim != 3 or tuple(int(x) for x in mask.shape) != (B, N, SK):
            raise Refused(
                "triattn_xla: mask shape %s does not match [B,N,SK]=[%d,%d,%d]; fallback: %s"
                % (tuple(mask.shape), B, N, SK, FALLBACK)
            )
        if mask.dtype != jnp.uint8:
            mask = mask.astype(jnp.uint8)
    return q, k, v, bias, mask, squeeze, (B, N, H, SQ, SK, D)


def triangle_attention(
    q,
    k,
    v,
    bias,
    mask=None,
    scale: Optional[float] = None,
    *,
    impl: str = "auto",
    layout: str = "BNHSD",
    vjp: Optional[str] = None,
    cc: Optional[str] = None,
    return_row: bool = False,
):
    """Compute triangle attention with a precompiled kernel (see module docstring).

    Under jax.jit the kernel is chosen at trace time. With `vjp` set, the differentiable kernel is
    used regardless of `impl`.
    """
    from . import _k2b, _cuda

    q, k, v, bias, mask_u8, squeeze, (B, N, H, SQ, SK, D) = _canon(q, k, v, bias, mask, layout)
    if k.dtype != q.dtype or v.dtype != q.dtype:
        k = k.astype(q.dtype)
        v = v.astype(q.dtype)
    cc = cc or compute_capability()
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(D)
    if vjp is not None:
        from . import _vjp

        if vjp not in VJP_WORDS:
            raise Refused(
                "triattn_xla: unknown vjp value %r, expected one of: %s; fallback: %s"
                % (vjp, ", ".join(VJP_WORDS), _vjp.VJP_FALLBACK)
            )
        off = row_switched_off("vjp")
        if off:
            COUNTS["refused"] += 1
            LAST_REFUSAL["vjp"] = off
            raise Refused("triattn_xla: the differentiable code path is %s; fallback: %s" % (off, _vjp.VJP_FALLBACK))
        try:
            out = _vjp.attention(q, k, v, bias, mask_u8, sc, _LAYOUTS[layout], cc, arch_for_cc(cc), vjp)
        except Refused as e:
            COUNTS["refused"] += 1
            LAST_REFUSAL["vjp"] = str(e)
            raise
        COUNTS["vjp"] += 1
        if squeeze:
            out = out[0]
        return (out, "vjp") if return_row else out
    row, _cell = select(
        cc, q.dtype, D, SQ, N=N, H=H, B=B, has_mask=mask_u8 is not None, impl=impl, bias_dtype=bias.dtype, SK=SK
    )
    out = _rows_call(sc, _LAYOUTS[layout], cc, impl, mask_u8 is not None)(
        *((q, k, v, bias, mask_u8) if mask_u8 is not None else (q, k, v, bias))
    )
    COUNTS[row] += 1
    if squeeze:
        out = out[0]
    return (out, row) if return_row else out


_ROW_CALLS: Dict[tuple, object] = {}


def _rows_forward(q, k, v, bias, mask_u8, sc: float, layout: int, cc: str, impl: str):
    """Select and launch a forward-only kernel for rank-5 operands."""
    from . import _k2b, _cuda, _native, _sm80

    B, N = int(q.shape[0]), int(q.shape[1])
    D = int(q.shape[4])
    H, SQ, SK = (
        (int(q.shape[2]), int(q.shape[3]), int(k.shape[3]))
        if layout == 0
        else (int(q.shape[3]), int(q.shape[2]), int(k.shape[2]))
    )
    row, _cell = select(
        cc, q.dtype, D, SQ, N=N, H=H, B=B, has_mask=mask_u8 is not None, impl=impl, bias_dtype=bias.dtype, SK=SK
    )
    if row == "triattn_native":
        return _native.forward(q, k, v, bias, mask_u8, sc, layout)
    if row == "cuda_sm90a":
        return _cuda.forward(q, k, v, bias, mask_u8, sc, layout)
    if row == "cuda_80":
        return _sm80.forward(q, k, v, bias, mask_u8, sc, layout)
    return _k2b.forward(q, k, v, bias, mask_u8, sc, layout, arch_for_cc(cc))


def _rows_call(sc: float, layout: int, cc: str, impl: str, has_mask: bool):
    """Return a cached wrapper around _rows_forward() that folds a vmapped axis into B."""
    key = (sc, layout, cc, impl, has_mask)
    fn = _ROW_CALLS.get(key)
    if fn is None:
        from . import _batching

        def generic(*arrays):
            q, k, v, bias = arrays[:4]
            return _rows_forward(q, k, v, bias, arrays[4] if has_mask else None, sc, layout, cc, impl)

        fn = _batching.fold_into_batch(generic, generic)
        _ROW_CALLS[key] = fn
    return fn


def reference(
    q, k, v, bias, mask=None, scale: Optional[float] = None, *, layout: str = "BNHSD", precision: str = "highest"
):
    """Compute softmax(scale * q.k + bias) @ v in fp32 XLA ops, excluding masked keys.

    A fully masked row yields the mean of v.
    """
    import jax
    import jax.numpy as jnp

    q, k, v, bias, mask_u8, squeeze, (B, N, H, SQ, SK, D) = _canon(q, k, v, bias, mask, layout)
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(D)
    f32 = jnp.float32
    qs, ks, vs = q.astype(f32), k.astype(f32), v.astype(f32)
    eq_s = "bnhqd,bnhkd->bnhqk" if layout == "BNHSD" else "bnqhd,bnkhd->bnhqk"
    s = jnp.einsum(eq_s, qs, ks, precision=precision) * sc + bias.astype(f32)[:, None]
    if mask_u8 is not None:
        keep = (mask_u8 != 0)[:, :, None, None, :]
        s = jnp.where(keep, s, -1.0e9)
    p = jax.nn.softmax(s, axis=-1)
    eq_o = "bnhqk,bnhkd->bnhqd" if layout == "BNHSD" else "bnhqk,bnkhd->bnqhd"
    out = jnp.einsum(eq_o, p, vs, precision=precision).astype(q.dtype)
    return out[0] if squeeze else out


def report() -> dict:
    """Return loader status, per-kernel call counts and why the last selection failed."""
    from . import _launch, _k2b, _cuda, _native, _vjp, _batching, _sm80

    return {
        "version": __version__,
        "rows": list(ROWS),
        "vjp_words": list(VJP_WORDS),
        "fallback": FALLBACK,
        "vjp_fallback": _vjp.VJP_FALLBACK,
        "levers_off": levers_off(),
        "launcher": _launch.status(),
        "triattn_native": _native.status(),
        "cuda_sm90a": _cuda.status(),
        "cuda_80": _sm80.status(),
        "k2b_aot": _k2b.status(),
        "vjp": _vjp.status(),
        "vmap": _batching.status(),
        "counts": dict(COUNTS),
        "last_refusal": dict(LAST_REFUSAL),
    }


def vector_cases() -> List[str]:
    from . import _vectors

    return list(_vectors.CASES)


def vector_inputs(name: str) -> dict:
    from . import _vectors

    return _vectors.inputs(name)
