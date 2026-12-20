"""Chunked versions of a cofolding trunk's pair and MSA operations, to save GPU memory.

Each function restates an upstream operation over blocks of one axis of a pair tensor [..., I, J, C]
or an MSA tensor [..., S, N, C], so most intermediates exist for one block at a time. Per element,
the arithmetic is upstream's own, with the same modules, dtype casts and reduction axes. Every
chunked call is labeled `bitwise` or `band`. PyTorch is imported inside functions because JAX kits
also import this module.

The label is set per call site and logged with its reason. It is based only on how the work is
split. Whether a GEMM, LayerNorm or attention kernel returns the same bits on row blocks as on the
full tensor depends on the device, framework and BLAS library. So `bitwise` must be checked for each
such setup.

fp32 GEMMs are the known exception. On an H100, most fp32 call sites measured non-bit-exact under
row chunking. So :func:`pair_transition_chunked` and :func:`triangle_multiplication_chunked` never
silently chunk a float32 input or operand when autocast is off. Their `fp32` argument selects the
behavior. `passthrough` runs the unchunked code and records a `fallback` event. `band` chunks the
call and labels it `band`. `refuse` raises an error.

Mechanisms: the row-chunked pair transition with its fp32 guard; row-chunked confidence scoring;
two-pass triangle attention; the LayerNorm-recompute triangle-attention prologue; the
channel-chunked triangle multiplication; and the calibrated quadratic `auto` threshold
(:class:`AutoCalibration` states the policy shape only). Row bits of bf16 K=256 GEMMs and of the
cuEquivariance attention kernel are launch-extent independent on the pinned H100 stack, which is
what makes row chunking `bitwise` there.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .registry import Applied, EXACT_LABELS, LEVERS, Refusal, RefusalError, off_ref, refuse, register

if TYPE_CHECKING:
    import torch

__all__ = [
    "LEVERS_HERE", "DECLARED_LABELS", "FP32_POLICIES", "LOG", "CallLog", "ChunkRefusal", "summary", "active_fragment",
    "autocast_active", "chunk_rows", "pair_transition_chunked", "TriAttnParts", "triangle_attention_chunked",
    "TriMulParts", "triangle_multiplication_chunked", "confidence_head_chunked", "msa_rows_chunked", "AutoCalibration",
    "ChunkDecision", "ChunkPolicy", "parse_setting", "chunk_pair_transition", "chunk_pair_transition_band",
    "chunk_triangle_attention", "chunk_triangle_multiplication", "chunk_triangle_multiplication_band",
    "chunk_confidence_head", "chunk_msa_rows",
]

LEVERS_HERE = (
    "chunk_pair_transition",
    "chunk_pair_transition_band",
    "chunk_triangle_attention",
    "chunk_triangle_multiplication",
    "chunk_triangle_multiplication_band",
    "chunk_confidence_head",
    "chunk_msa_rows",
)
DECLARED_LABELS = ("bitwise", "band")  # Labels that a call site may declare.
FP32_POLICIES = ("passthrough", "band", "refuse")
# An object with `.call(lever, site, exact, reason, **details)`, or a callable with that signature.
Record = Optional[Any]


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ChunkRefusal("chunk", "torch_absent", f"torch is not importable: {e}") from None
    return torch


class ChunkRefusal(RefusalError):
    """Raised when a precondition of a chunked op is not met."""

    def __init__(self, lever: str, name: str, detail: str, **details):
        super().__init__(refuse(lever, name, detail, **details))
        self.lever = lever
        self.name = name
        self.detail = detail


class CallLog:
    """In-memory call log used when no record is given."""

    def __init__(self):
        self.entries: List[dict] = []

    def call(self, lever: str, site: str, exact: str, reason: str, **details) -> dict:
        entry = {"lever": lever, "site": site, "exact": exact, "reason": reason}
        entry.update(details)
        self.entries.append(entry)
        return entry

    def clear(self) -> None:
        self.entries.clear()

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i):
        return self.entries[i]


LOG = CallLog()


def _emit(record: Record, lever: str, site: str, exact: str, reason: str, **details):
    """Log one call entry to `record`, or to `LOG` if `record` is None."""
    sink = LOG if record is None else record
    fn = getattr(sink, "call", None)
    if fn is None and callable(sink):
        fn = sink
    if fn is None and hasattr(sink, "note"):
        sink.note(f"{lever} {site} exact={exact} decision={details.get('decision', 'chunked')}: {reason}")
        return LOG.call(lever, site, exact, reason, **details)
    if not callable(fn):
        raise ChunkRefusal(
            lever,
            "bad_record",
            f"record is {type(record).__name__}: expected an object with .call(lever, site, exact, reason, "
            "**details) or a callable",
        )
    try:
        return fn(lever, site, exact, reason, **details)
    except TypeError:
        return fn(lever, site, exact, reason)


def summary(entries: Optional[Sequence[Mapping]] = None) -> Dict[str, dict]:
    """Summarize call entries (default `LOG`) as counts per optimization."""
    out: Dict[str, dict] = {}
    for e in LOG.entries if entries is None else entries:
        lv = out.setdefault(e.get("lever", "?"), {"calls": 0, "passthrough": 0, "chunked": 0, "sites": {}})
        lv["calls"] += 1
        lv["passthrough" if e.get("decision") == "passthrough" else "chunked"] += 1
        site = lv["sites"].setdefault(e.get("site", "?"), {})
        site[e.get("exact", "?")] = site.get(e.get("exact", "?"), 0) + 1
    return out


def active_fragment(entries: Optional[Sequence[Mapping]] = None) -> str:
    """Return a one-line summary, `chunk: <name>=<calls>/<passthrough> ...`."""
    s = summary(entries)
    return "chunk: " + " ".join(f"{lv}={c['calls']}/{c['passthrough']}" for lv, c in s.items()) if s else "chunk: none"


def _tensor(lever: str, what: str, x: Any):
    if not _torch().is_tensor(x):
        raise ChunkRefusal(lever, "not_a_tensor", f"{what} is {type(x).__name__}, expected a torch.Tensor")
    return x


def _axis(lever: str, x, dim: int, what: str = "dim") -> int:
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ChunkRefusal(lever, "bad_axis", f"{what}={dim!r} is not an int")
    if not -x.dim() <= dim < x.dim():
        raise ChunkRefusal(lever, "bad_axis", f"{what}={dim} is outside a rank-{x.dim()} tensor")
    return dim % x.dim()


def _chunk(lever: str, chunk: Any) -> int:
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
        raise ChunkRefusal(lever, "bad_chunk", f"chunk={chunk!r} is not a positive int")
    return chunk


def _label(lever: str, exact: Any) -> str:
    if exact not in DECLARED_LABELS:
        raise ChunkRefusal(
            lever,
            "bad_exact_label",
            f"exact={exact!r}, expected one of {'|'.join(DECLARED_LABELS)} (declared per call site)",
        )
    return exact


def _callable(lever: str, what: str, fn: Any) -> Callable:
    if not callable(fn):
        raise ChunkRefusal(lever, "not_callable", f"{what} is {type(fn).__name__}, expected a callable")
    return fn


def _fp32_policy(lever: str, fp32: Any) -> str:
    if fp32 not in FP32_POLICIES:
        raise ChunkRefusal(lever, "bad_fp32_policy", f"fp32={fp32!r}, expected {'|'.join(FP32_POLICIES)}")
    return fp32


def _dtype(x) -> str:
    return str(x.dtype).replace("torch.", "")


def autocast_active(device_type: str) -> bool:
    """Return whether autocast is enabled for `device_type` in this thread."""
    torch = _torch()
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:  # Older torch lacks the device argument and has a separate CPU query.
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        return bool(torch.is_autocast_enabled())


def _fp32_site(t) -> bool:
    """Return True if `t` is float32 with no autocast, so its GEMMs run in fp32."""
    return t.dtype == _torch().float32 and not autocast_active(t.device.type)


def chunk_rows(
    fn: Callable,
    x: "torch.Tensor",
    dim: int,
    chunk: int,
    *,
    exact: str,
    reason: str,
    record: Record = None,
    out: Optional["torch.Tensor"] = None,
    accumulate: bool = False,
    with_offsets: bool = False,
    lever: str = "chunk_rows",
    site: str = "chunk_rows",
    extra: Optional[Mapping[str, Any]] = None,
) -> "torch.Tensor":
    """Apply `fn` to blocks of `chunk` rows of `x` along `dim` and assemble the results.

    `fn` must preserve each block's rank and its size along `dim`.
    """
    torch = _torch()
    x = _tensor(lever, "x", x)
    fn = _callable(lever, "fn", fn)
    d = _axis(lever, x, dim)
    chunk = _chunk(lever, chunk)
    exact = _label(lever, exact)
    if not isinstance(reason, str) or not reason.strip():
        raise ChunkRefusal(lever, "no_reason", "the exactness declaration needs a non-empty reason")
    n = x.shape[d]
    t0 = time.perf_counter()
    if out is not None:
        out = _tensor(lever, "out", out)
        if out.dim() != x.dim() or out.shape[d] != n:
            raise ChunkRefusal(
                lever,
                "bad_out",
                f"out has shape {tuple(out.shape)}, expected rank {x.dim()} with extent {n} on axis {d}",
            )
    if accumulate and out is None:
        raise ChunkRefusal(lever, "accumulate_without_out", "accumulate=True needs an out tensor to add into")
    n_chunks = 0
    i0 = 0
    while i0 < n:
        i1 = min(n, i0 + chunk)
        block = x if (i0 == 0 and i1 == n) else x.narrow(d, i0, i1 - i0)
        y = fn(block, i0, i1) if with_offsets else fn(block)
        if not torch.is_tensor(y):
            raise ChunkRefusal(lever, "fn_output_not_tensor", f"fn returned {type(y).__name__} for rows [{i0}, {i1})")
        if y.dim() != x.dim() or y.shape[d] != i1 - i0:
            raise ChunkRefusal(
                lever,
                "fn_output_shape",
                f"fn returned shape {tuple(y.shape)} for rows [{i0}, {i1}) of {tuple(x.shape)} on axis {d}",
            )
        if out is None:
            if i0 == 0 and i1 == n:
                out = y
                n_chunks = 1
                break
            shape = list(y.shape)
            shape[d] = n
            out = torch.empty(shape, dtype=y.dtype, device=y.device)
        elif y.dtype != out.dtype and not accumulate:
            raise ChunkRefusal(
                lever, "fn_output_dtype", f"fn returned {y.dtype} for rows [{i0}, {i1}), the output is {out.dtype}"
            )
        dst = out.narrow(d, i0, i1 - i0)
        if accumulate:
            dst.add_(y)
        else:
            dst.copy_(y)
        del y
        n_chunks += 1
        i0 = i1
    details = {
        "dim": d,
        "chunk": chunk,
        "n_chunks": n_chunks,
        "rows": n,
        "shape": tuple(x.shape),
        "dtype": _dtype(x),
        "accumulate": bool(accumulate),
        "wall_s": round(time.perf_counter() - t0, 6),
    }
    if extra:
        details.update(dict(extra))
    details.setdefault("decision", "chunked")
    _emit(record, lever, site, exact, reason, **details)
    return out


def _passthrough_out(lever: str, y, x, out, accumulate: bool):
    torch = _torch()
    if not torch.is_tensor(y) or y.shape != x.shape:
        raise ChunkRefusal(
            lever,
            "forward_output_shape",
            f"the unchunked computation returned {type(y).__name__ if not torch.is_tensor(y) else tuple(y.shape)} "
            f"for input {tuple(x.shape)}",
        )
    if out is not None:
        _tensor(lever, "out", out)
        if out.shape != x.shape:
            raise ChunkRefusal(lever, "bad_out", f"out has shape {tuple(out.shape)}, expected {tuple(x.shape)}")
        (out.add_ if accumulate else out.copy_)(y)
        return out
    return y


def pair_transition_chunked(
    x: "torch.Tensor",
    forward: Callable,
    *,
    chunk: int,
    record: Record = None,
    fp32: str = "passthrough",
    row_dim: int = -3,
    out: Optional["torch.Tensor"] = None,
    accumulate: bool = False,
    lever: str = "chunk_pair_transition",
) -> "torch.Tensor":
    """Run a pair transition over row blocks of `x` [..., I, J, C].

    Rows are independent, so the result is labeled `bitwise`. In measurements on H100, bf16 and
    autocast calls were bit-exact. fp32 GEMMs were not, because their reduction order depends on the
    launch size.

    If `x` is float32 and autocast is off for its device, `fp32` selects the behavior.
    `"passthrough"` runs `forward(x)` unchunked and records a fallback. `"band"` chunks the call and
    labels it `band`. `"refuse"` raises `ChunkRefusal`.
    """
    x = _tensor(lever, "x", x)
    fn = _callable(lever, "forward", forward)
    if x.dim() < 3:
        raise ChunkRefusal(lever, "not_pair_shaped", f"x has rank {x.dim()}, expected [..., I, J, C]")
    d = _axis(lever, x, row_dim, "row_dim")
    fp32 = _fp32_policy(lever, fp32)
    fp32_site = _fp32_site(x)
    if fp32_site and fp32 == "refuse":
        raise ChunkRefusal(
            lever,
            "fp32_site",
            "x is float32 without autocast, and a chunked fp32 GEMM may not give bitwise "
            "identical results (fp32='refuse')",
        )
    if fp32_site and fp32 == "passthrough":
        t0 = time.perf_counter()
        y = _passthrough_out(lever, fn(x), x, out, accumulate)
        _emit(
            record,
            lever,
            "pair_transition",
            "bitwise",
            "fp32 call run without chunking, as in the original module",
            decision="passthrough",
            dim=d,
            chunk=chunk,
            n_chunks=1,
            rows=x.shape[d],
            shape=tuple(x.shape),
            dtype="float32",
            accumulate=bool(accumulate),
            wall_s=round(time.perf_counter() - t0, 6),
        )
        return y
    exact = "band" if fp32_site else "bitwise"
    reason = (
        "fp32 site chunked with fp32='band': fp32 GEMM results may depend on the launch size"
        if fp32_site
        else "row-local computation (LayerNorm, GEMMs, activation per position), reduction axes unchanged"
    )
    return chunk_rows(
        fn,
        x,
        d,
        chunk,
        exact=exact,
        reason=reason,
        record=record,
        out=out,
        accumulate=accumulate,
        lever=lever,
        site="pair_transition",
        extra={"decision": "chunked", "fp32_site": fp32_site},
    )


@dataclasses.dataclass(frozen=True)
class TriAttnParts:
    """Callables that make up a triangle-attention module."""

    layer_norm: Callable
    bias: Callable
    attention: Callable


def triangle_attention_chunked(
    x: "torch.Tensor",
    mask: Optional["torch.Tensor"],
    parts: TriAttnParts,
    *,
    chunk: int,
    starting: bool = True,
    record: Record = None,
    row_dim: int = -3,
    mask_row_dim: int = -2,
    out: Optional["torch.Tensor"] = None,
    accumulate: bool = False,
    lever: str = "chunk_triangle_attention",
) -> "torch.Tensor":
    """Compute triangle attention in two passes over query-row blocks of `x` [..., I, J, C].

    The bias is built whole first, since every query row needs every bias entry.
    """
    x = _tensor(lever, "x", x)
    if not isinstance(parts, TriAttnParts):
        raise ChunkRefusal(lever, "bad_parts", f"parts is {type(parts).__name__}, expected TriAttnParts")
    for name in ("layer_norm", "bias", "attention"):
        _callable(lever, f"parts.{name}", getattr(parts, name))
    if x.dim() < 3:
        raise ChunkRefusal(lever, "not_pair_shaped", f"x has rank {x.dim()}, expected [..., I, J, C]")
    if x.shape[-2] != x.shape[-3]:
        raise ChunkRefusal(
            lever, "not_square", f"x has pair extents {x.shape[-3]} x {x.shape[-2]}, a triangle attention needs I == J"
        )
    d = _axis(lever, x, row_dim, "row_dim")
    if d != x.dim() - 3:
        raise ChunkRefusal(lever, "bad_axis", f"row_dim={row_dim} is not the I axis (-3) of [..., I, J, C]")
    if mask is not None:
        mask = _tensor(lever, "mask", mask)
        if mask.dim() != x.dim() - 1 or tuple(mask.shape[-2:]) != tuple(x.shape[-3:-1]):
            raise ChunkRefusal(lever, "bad_mask", f"mask has shape {tuple(mask.shape)}, expected {tuple(x.shape[:-1])}")
        _axis(lever, mask, mask_row_dim, "mask_row_dim")
    if out is not None:
        out = _tensor(lever, "out", out)
        if out.shape != x.shape:
            raise ChunkRefusal(lever, "bad_out", f"out has shape {tuple(out.shape)}, expected {tuple(x.shape)}")
    chunk = _chunk(lever, chunk)
    t0 = time.perf_counter()
    if not starting:
        x = x.transpose(-2, -3)
        mask = None if mask is None else mask.transpose(-1, -2)
        out = None if out is None else out.transpose(-2, -3)
    node = "starting" if starting else "ending"
    # Pass 1: build the full bias without keeping the LayerNorm output.
    bias_full = chunk_rows(
        lambda xr: parts.bias(parts.layer_norm(xr)),
        x,
        d,
        chunk,
        exact="bitwise",
        reason=f"{node} node, pass 1: LayerNorm + bias projection per row block (row-local)",
        record=record,
        lever=lever,
        site="triangle_attention_bias",
        extra={"node": node},
    )
    md = None if mask is None else _axis(lever, mask, mask_row_dim, "mask_row_dim")

    def _rows(xr, i0, i1):
        mr = None if mask is None else mask.narrow(md, i0, i1 - i0)
        return parts.attention(parts.layer_norm(xr), bias_full, mr)

    y = chunk_rows(
        _rows,
        x,
        d,
        chunk,
        exact="bitwise",
        reason=(
            f"{node} node, pass 2: LayerNorm recomputed per query-row block, with the full bias and "
            "softmax over the whole key axis"
        ),
        record=record,
        out=out,
        accumulate=accumulate,
        with_offsets=True,
        lever=lever,
        site="triangle_attention",
        extra={"node": node, "wall_s_total": round(time.perf_counter() - t0, 6)},
    )
    del bias_full
    return y.transpose(-2, -3) if not starting else y


@dataclasses.dataclass(frozen=True)
class TriMulParts:
    """Callables that make up a triangle-multiplication module.

    If the module fuses the `a` and `b` projections, slice each operand from the fused output.
    """

    layer_norm_in: Callable
    operand_a: Callable
    operand_b: Callable
    product: Callable
    finish: Callable
    outgoing: bool = True


def _arrange_fixed(b, outgoing: bool):
    """Lay out `b` in the (..., C, K, J) order the batched einsum reads, keeping its shape.

    This stops the einsum from cloning `b` for every output-row block.

    The batched matrices the BLAS receives are the same bytes in the same order either way — the
    bits are the same.
    """
    nd = b.dim()
    # b: [..., J, K, C] or [..., K, J, C] -> (..., C, K, J)
    perm = (*range(nd - 3), nd - 1, nd - 2, nd - 3) if outgoing else (*range(nd - 3), nd - 1, nd - 3, nd - 2)
    inv = [0] * nd
    for i, p in enumerate(perm):
        inv[p] = i
    return b.permute(*perm).contiguous().permute(*inv)


def triangle_multiplication_chunked(
    x: "torch.Tensor",
    mask: Optional["torch.Tensor"],
    parts: TriMulParts,
    *,
    chunk: int,
    mode: str = "rows",
    hidden: Optional[int] = None,
    row_block: Optional[int] = None,
    fp32: str = "band",
    arrange: bool = True,
    record: Record = None,
    out: Optional["torch.Tensor"] = None,
    accumulate: bool = False,
    lever: str = "chunk_triangle_multiplication",
) -> "torch.Tensor":
    """Compute triangle multiplication over row or channel blocks of `x` [..., I, J, C].

    `mode="channels"` chunks the hidden channels but keeps the full product, because the output
    LayerNorm spans all hidden channels. Channels are sliced from the full projection output, since
    projecting with a sliced weight may not be bit-exact.

    Both modes label bf16 and autocast products `bitwise`, because each channel is an independent
    GEMM and the reduction is not split.

    The product runs in fp32 if `a` and `b` are float32 without autocast, whatever the dtype of `x`.
    Chunking changes the GEMM's M or batch size, so an fp32 product may not be bit-exact. For such
    products, `fp32` selects the behavior. `"band"` (the default) chunks the product and labels it
    `band`. `"passthrough"` runs it unchunked and records a fallback. `"refuse"` raises an error.
    """
    torch = _torch()
    x = _tensor(lever, "x", x)
    if not isinstance(parts, TriMulParts):
        raise ChunkRefusal(lever, "bad_parts", f"parts is {type(parts).__name__}, expected TriMulParts")
    for name in ("layer_norm_in", "operand_a", "operand_b", "product", "finish"):
        _callable(lever, f"parts.{name}", getattr(parts, name))
    if x.dim() < 3:
        raise ChunkRefusal(lever, "not_pair_shaped", f"x has rank {x.dim()}, expected [..., I, J, C]")
    if x.shape[-2] != x.shape[-3]:
        raise ChunkRefusal(
            lever,
            "not_square",
            f"x has pair extents {x.shape[-3]} x {x.shape[-2]}, a triangle multiplication needs I == J",
        )
    if mask is not None:
        mask = _tensor(lever, "mask", mask)
        if tuple(mask.shape) != tuple(x.shape[:-1]):
            raise ChunkRefusal(lever, "bad_mask", f"mask has shape {tuple(mask.shape)}, expected {tuple(x.shape[:-1])}")
    if mode not in ("rows", "channels"):
        raise ChunkRefusal(lever, "bad_mode", f"mode={mode!r}, expected rows|channels")
    if out is not None:
        out = _tensor(lever, "out", out)
        if out.shape != x.shape:
            raise ChunkRefusal(lever, "bad_out", f"out has shape {tuple(out.shape)}, expected {tuple(x.shape)}")
    chunk = _chunk(lever, chunk)
    fp32 = _fp32_policy(lever, fp32)
    if mode == "channels" and (not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1):
        raise ChunkRefusal(lever, "bad_hidden", f"hidden={hidden!r} is not a positive int (the hidden channel count)")
    d = x.dim() - 3  # I axis
    dc = x.dim() - 2  # J axis
    t0 = time.perf_counter()
    direction = "outgoing" if parts.outgoing else "incoming"
    # Probe one row to see whether the product runs in fp32.
    probe = parts.operand_a(parts.layer_norm_in(x.narrow(d, 0, 1)), None if mask is None else mask.narrow(d, 0, 1))
    if not torch.is_tensor(probe) or probe.dim() != x.dim():
        raise ChunkRefusal(
            lever,
            "operand_output_shape",
            f"operand_a returned {tuple(probe.shape) if torch.is_tensor(probe) else type(probe).__name__} for "
            f"one row of {tuple(x.shape)}",
        )
    if mode == "channels" and probe.shape[-1] != hidden:
        raise ChunkRefusal(
            lever, "operand_output_shape", f"operand_a returned {probe.shape[-1]} hidden channels, hidden={hidden}"
        )
    fp32_site = _fp32_site(probe)
    del probe
    if fp32_site and fp32 == "refuse":
        raise ChunkRefusal(
            lever,
            "fp32_site",
            "the operands are float32 without autocast, and a chunked fp32 product may not give bitwise "
            "identical results (fp32='refuse')",
        )
    if fp32_site and fp32 == "passthrough":
        x_ln = parts.layer_norm_in(x)
        p = parts.product(parts.operand_a(x_ln, mask), parts.operand_b(x_ln, mask))
        y = _passthrough_out(lever, parts.finish(p, x_ln), x, out, accumulate)
        del p, x_ln
        _emit(
            record,
            lever,
            "triangle_multiplication",
            "bitwise",
            f"{direction}: fp32 product run without chunking (fp32='passthrough'), same as the original module",
            decision="passthrough",
            mode=mode,
            dim=d,
            chunk=chunk,
            n_chunks=1,
            rows=x.shape[d],
            shape=tuple(x.shape),
            dtype=_dtype(x),
            accumulate=bool(accumulate),
            fp32_site=True,
            wall_s=round(time.perf_counter() - t0, 6),
        )
        return y
    exact = "band" if fp32_site else "bitwise"
    why = (
        " [fp32 product chunked with fp32='band': fp32 results may depend on the GEMM size, which chunking changes]"
        if fp32_site
        else ""
    )
    extra = {"mode": mode, "fp32_site": fp32_site}
    if mode == "rows":
        b_full = chunk_rows(
            lambda xr, i0, i1: parts.operand_b(
                parts.layer_norm_in(xr), None if mask is None else mask.narrow(d, i0, i1 - i0)
            ),
            x,
            d,
            chunk,
            exact="bitwise",
            reason=f"{direction}: fixed operand from row blocks (row-local)",
            record=record,
            with_offsets=True,
            lever=lever,
            site="triangle_multiplication_operand",
            extra={**extra, "operand": "b"},
        )
        if arrange:
            b_full = _arrange_fixed(b_full, parts.outgoing)

        def _rows(xr, i0, i1):
            x_ln_rows = parts.layer_norm_in(xr)
            if parts.outgoing:
                a_blk = parts.operand_a(x_ln_rows, None if mask is None else mask.narrow(d, i0, i1 - i0))
            else:
                xc = x.narrow(dc, i0, i1 - i0)
                a_blk = parts.operand_a(parts.layer_norm_in(xc), None if mask is None else mask.narrow(dc, i0, i1 - i0))
            p = parts.product(a_blk, b_full)
            del a_blk
            return parts.finish(p, x_ln_rows)

        y = chunk_rows(
            _rows,
            x,
            d,
            chunk,
            exact=exact,
            reason=(
                f"{direction}: free operand and product per output-row block, reduction over the whole shared axis, "
                f"output LayerNorm per position{why}"
            ),
            record=record,
            out=out,
            accumulate=accumulate,
            with_offsets=True,
            lever=lever,
            site="triangle_multiplication",
            extra={**extra, "arranged": bool(arrange), "wall_s_total": round(time.perf_counter() - t0, 6)},
        )
        del b_full
        return y
    n = x.shape[d]
    row_block = chunk if row_block is None else _chunk(lever, row_block)
    extra["row_block"] = row_block
    product = None
    c0 = 0
    n_c = 0
    while c0 < hidden:
        c1 = min(hidden, c0 + chunk)

        def _operand(which, c0=c0, c1=c1):
            fn = parts.operand_a if which == "a" else parts.operand_b

            def _rows(xr, i0, i1):
                full = fn(parts.layer_norm_in(xr), None if mask is None else mask.narrow(d, i0, i1 - i0))
                if not torch.is_tensor(full) or full.shape[-1] != hidden:
                    raise ChunkRefusal(
                        lever,
                        "operand_output_shape",
                        f"operand_{which} returned "
                        f"{tuple(full.shape) if torch.is_tensor(full) else type(full).__name__}, expected "
                        f"{hidden} hidden channels",
                    )
                return full[..., c0:c1].contiguous()

            return chunk_rows(
                _rows,
                x,
                d,
                row_block,
                exact="bitwise",
                reason=(
                    f"{direction}: operand {which}, channels [{c0}, {c1}) sliced from the full projection per row block"
                ),
                record=record,
                with_offsets=True,
                lever=lever,
                site="triangle_multiplication_operand",
                extra={**extra, "operand": which},
            )

        a_c = _operand("a")
        b_c = _operand("b")
        p_c = parts.product(a_c, b_c)
        del a_c, b_c
        if not torch.is_tensor(p_c) or p_c.shape[-1] != c1 - c0:
            raise ChunkRefusal(
                lever,
                "product_output_shape",
                f"product returned {tuple(p_c.shape) if torch.is_tensor(p_c) else type(p_c).__name__} "
                f"for channels [{c0}, {c1})",
            )
        if product is None:
            shape = list(p_c.shape)
            shape[-1] = hidden
            product = torch.empty(shape, dtype=p_c.dtype, device=p_c.device)
        product[..., c0:c1].copy_(p_c)
        del p_c
        n_c += 1
        c0 = c1
    _emit(
        record,
        lever,
        "triangle_multiplication_product",
        exact,
        f"{direction}: product per channel block into one full product (the output LayerNorm spans "
        f"the hidden channels){why}",
        decision="chunked",
        dim=x.dim() - 1,
        chunk=chunk,
        n_chunks=n_c,
        rows=hidden,
        shape=tuple(x.shape),
        dtype=_dtype(x),
        wall_s=round(time.perf_counter() - t0, 6),
        **extra,
    )
    y = chunk_rows(
        lambda xr, i0, i1: parts.finish(product.narrow(d, i0, i1 - i0), parts.layer_norm_in(xr)),
        x,
        d,
        row_block,
        exact="bitwise",
        reason=(
            f"{direction}: finish per row block (output LayerNorm per position, gate from the block's LayerNorm'd rows)"
        ),
        record=record,
        out=out,
        accumulate=accumulate,
        with_offsets=True,
        lever=lever,
        site="triangle_multiplication",
        extra={**extra, "wall_s_total": round(time.perf_counter() - t0, 6)},
    )
    del product
    return y


def confidence_head_chunked(
    logits: "torch.Tensor",
    statement: Callable,
    *,
    chunk: int,
    record: Record = None,
    row_dim: int = -3,
    lever: str = "chunk_confidence_head",
) -> Dict[str, "torch.Tensor"]:
    """Run a per-row confidence function on row blocks of `logits` [..., I, J, bins].

    `statement(block)` must return a dict of tensors with the same row axis as `block`. Reductions
    across rows are left to the caller.
    """
    torch = _torch()
    logits = _tensor(lever, "logits", logits)
    fn = _callable(lever, "statement", statement)
    if logits.dim() < 3:
        raise ChunkRefusal(lever, "not_pair_shaped", f"logits has rank {logits.dim()}, expected [..., I, J, bins]")
    d = _axis(lever, logits, row_dim, "row_dim")
    chunk = _chunk(lever, chunk)
    n = logits.shape[d]
    t0 = time.perf_counter()
    outs: Dict[str, Any] = {}
    keys: Optional[Tuple[str, ...]] = None
    i0 = 0
    n_chunks = 0
    while i0 < n:
        i1 = min(n, i0 + chunk)
        block = logits if (i0 == 0 and i1 == n) else logits.narrow(d, i0, i1 - i0)
        res = fn(block)
        if not isinstance(res, Mapping) or not res:
            raise ChunkRefusal(
                lever,
                "statement_output",
                f"statement returned {type(res).__name__} for rows [{i0}, {i1}), expected a "
                "non-empty mapping of tensors",
            )
        if keys is None:
            keys = tuple(res.keys())
        elif tuple(res.keys()) != keys:
            raise ChunkRefusal(
                lever,
                "statement_keys",
                f"statement returned keys {tuple(res.keys())} for rows [{i0}, {i1}), expected {keys}",
            )
        for k in keys:
            v = res[k]
            if not torch.is_tensor(v) or v.dim() <= d or v.shape[d] != i1 - i0:
                raise ChunkRefusal(
                    lever,
                    "statement_output_rows",
                    f"output {k!r} is {tuple(v.shape) if torch.is_tensor(v) else type(v).__name__} for rows [{i0}, "
                    f"{i1}): axis {d} must match the number of rows in the block",
                )
            if i0 == 0 and i1 == n:
                outs[k] = v
                continue
            if k not in outs:
                shape = list(v.shape)
                shape[d] = n
                outs[k] = torch.empty(shape, dtype=v.dtype, device=v.device)
            if v.dtype != outs[k].dtype:
                raise ChunkRefusal(
                    lever,
                    "statement_output_dtype",
                    f"output {k!r} is {v.dtype} for rows [{i0}, {i1}), the assembled tensor is {outs[k].dtype}",
                )
            outs[k].narrow(d, i0, i1 - i0).copy_(v)
        del res
        n_chunks += 1
        i0 = i1
    _emit(
        record,
        lever,
        "confidence_head",
        "bitwise",
        "confidence terms computed on row blocks, with no reduction split across blocks",
        decision="chunked",
        dim=d,
        chunk=chunk,
        n_chunks=n_chunks,
        rows=n,
        shape=tuple(logits.shape),
        dtype=_dtype(logits),
        outputs=tuple(keys or ()),
        wall_s=round(time.perf_counter() - t0, 6),
    )
    return outs


def msa_rows_chunked(
    fn: Callable,
    m: "torch.Tensor",
    *,
    chunk: int,
    exact: str,
    reason: str,
    record: Record = None,
    row_dim: int = -3,
    out: Optional["torch.Tensor"] = None,
    accumulate: bool = False,
    with_offsets: bool = False,
    lever: str = "chunk_msa_rows",
) -> "torch.Tensor":
    """Run `fn` on blocks of MSA rows of `m` [..., S, N, C] and assemble them along S."""
    m = _tensor(lever, "m", m)
    if m.dim() < 3:
        raise ChunkRefusal(lever, "not_msa_shaped", f"m has rank {m.dim()}, expected [..., S, N, C]")
    d = _axis(lever, m, row_dim, "row_dim")
    return chunk_rows(
        fn,
        m,
        d,
        chunk,
        exact=exact,
        reason=reason,
        record=record,
        out=out,
        accumulate=accumulate,
        with_offsets=with_offsets,
        lever=lever,
        site="msa_rows",
    )


def parse_setting(value: Any, lever: str = "chunk") -> Any:
    """Parse a chunk setting: off, always, auto or a token threshold."""
    if value is None:
        return "off"
    s = str(value).strip().lower()
    if s in ("", "0", "off", "none", "false"):
        return "off"
    if s in ("auto", "always"):
        return s
    try:
        n = int(s)
    except ValueError:
        raise ChunkRefusal(lever, "bad_setting", f"setting {value!r}: expected off|always|auto|<tokens>") from None
    if n <= 0:
        return "off"
    return n


@dataclasses.dataclass(frozen=True)
class AutoCalibration:
    """Quadratic peak-memory model that sets the `auto` token threshold.

        peak_gb(N) = base_gb + full_gb_at_ref * (N / ref_ntok)**2
    """

    base_gb: float
    full_gb_at_ref: float
    ref_ntok: int
    headroom: float = 0.85
    multiple: int = 128
    clamp: Optional[int] = None
    floor: Optional[int] = None

    def __post_init__(self):
        if self.full_gb_at_ref <= 0 or self.ref_ntok <= 0 or not 0 < self.headroom <= 1 or self.multiple < 1:
            raise ChunkRefusal("chunk", "bad_calibration", f"{self}")
        if self.floor is not None and self.clamp is not None and self.floor > self.clamp:
            raise ChunkRefusal("chunk", "bad_calibration", f"floor {self.floor} > clamp {self.clamp}")

    def peak_gb(self, n_tokens: int) -> float:
        return self.base_gb + self.full_gb_at_ref * (n_tokens / self.ref_ntok) ** 2

    def threshold(self, total_gb: float) -> int:
        if not isinstance(total_gb, (int, float)) or isinstance(total_gb, bool) or total_gb <= 0:
            raise ChunkRefusal("chunk", "no_device_total", f"auto needs the device total in GB, got {total_gb!r}")
        budget = self.headroom * total_gb - self.base_gb
        n = self.ref_ntok * math.sqrt(budget / self.full_gb_at_ref) if budget > 0 else 0.0
        n = int(n // self.multiple) * self.multiple
        if self.floor is not None:
            n = max(n, int(self.floor))
        if self.clamp is not None:
            n = min(n, int(self.clamp))
        return n


@dataclasses.dataclass(frozen=True)
class ChunkDecision:
    engaged: bool
    rows: Optional[int]
    threshold: Optional[int]
    source: str
    n_tokens: int
    detail: str

    def as_record(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ChunkPolicy:
    """Decide whether to chunk, and with what chunk size, based on the token count.

    A `table` of ascending (min_tokens, rows) pairs overrides `rows` for inputs longer than `min_tokens`.
    """

    lever: str
    setting: Any = "off"
    rows: Optional[int] = None
    table: Tuple[Tuple[int, int], ...] = ()
    calibration: Optional[AutoCalibration] = None

    def __post_init__(self):
        object.__setattr__(self, "setting", parse_setting(self.setting, self.lever))
        if self.rows is not None:
            _chunk(self.lever, self.rows)
        last = -1
        table = tuple(tuple(r) for r in self.table)
        for row in table:
            if (
                not (len(row) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in row))
                or row[0] < 0
                or row[1] < 1
                or row[0] <= last
            ):
                raise ChunkRefusal(
                    self.lever,
                    "bad_table",
                    f"table {self.table!r}: expected ascending (min_tokens, rows) pairs with rows >= 1",
                )
            last = row[0]
        object.__setattr__(self, "table", table)
        if self.rows is None and not table:
            raise ChunkRefusal(self.lever, "no_rows", f"policy {self.lever!r}: neither rows nor a table")
        if self.calibration is not None and not isinstance(self.calibration, AutoCalibration):
            raise ChunkRefusal(
                self.lever,
                "bad_calibration",
                f"calibration is {type(self.calibration).__name__}, expected AutoCalibration",
            )

    def threshold(self, total_gb: Optional[float] = None) -> Tuple[Optional[int], str]:
        if self.setting == "off":
            return None, "off"
        if self.setting == "always":
            return 0, "always"
        if self.setting == "auto":
            if self.calibration is None:
                raise ChunkRefusal(
                    self.lever, "no_calibration", f"policy {self.lever!r}: setting auto without a calibration"
                )
            return self.calibration.threshold(total_gb), "auto"
        return int(self.setting), "explicit"

    def rows_for(self, n_tokens: int) -> Optional[int]:
        rows = self.rows
        for min_tokens, r in self.table:
            if n_tokens > min_tokens:
                rows = r
        return rows

    def decide(self, n_tokens: int, total_gb: Optional[float] = None) -> ChunkDecision:
        if not isinstance(n_tokens, int) or isinstance(n_tokens, bool) or n_tokens < 0:
            raise ChunkRefusal(self.lever, "bad_tokens", f"n_tokens={n_tokens!r}")
        thr, source = self.threshold(total_gb)
        if thr is None:
            return ChunkDecision(False, None, None, "off", n_tokens, f"{self.lever}: off")
        rows = self.rows_for(n_tokens)
        if n_tokens <= thr:
            return ChunkDecision(
                False, None, thr, source, n_tokens, f"{self.lever}: {n_tokens} tokens <= threshold {thr} ({source})"
            )
        if rows is None:
            return ChunkDecision(
                False,
                None,
                thr,
                source,
                n_tokens,
                f"{self.lever}: {n_tokens} tokens > threshold {thr} ({source}) but the table has no rows for this size",
            )
        src = "table" if (self.table and rows != self.rows) else source
        return ChunkDecision(
            True, rows, thr, src, n_tokens, f"{self.lever}: {n_tokens} tokens > threshold {thr} ({source}); rows={rows}"
        )

    def describe(self) -> dict:
        return {
            "lever": self.lever,
            "setting": self.setting,
            "rows": self.rows,
            "table": list(self.table),
            "calibration": None if self.calibration is None else dataclasses.asdict(self.calibration),
        }


def _default_call(module, args, kwargs):
    """Return (x, mask, rebind), where `rebind(t)` gives (args, kwargs) with `x` set to `t`."""
    if args:
        x = args[0]

        def rebind(t):
            return (t, *args[1:]), dict(kwargs)
    elif "x" in kwargs:
        x = kwargs["x"]

        def rebind(t):
            k = dict(kwargs)
            k["x"] = t
            return args, k
    else:
        return None, None, None
    mask = args[1] if len(args) > 1 else kwargs.get("mask")
    return x, mask, rebind


def _takes_offsets(rebind) -> bool:
    """Return whether `rebind` accepts (block, start, end)."""
    try:
        params = list(inspect.signature(rebind).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 3


def _default_site(module, x, args, kwargs):
    """Return True if the call can be chunked, or the reason to skip it."""
    torch = _torch()
    if not torch.is_tensor(x) or x.dim() < 3:
        return "input is not a rank>=3 tensor"
    if kwargs.get("chunk_size") is not None:
        return "the original code already sets chunk_size for this call"
    return True


def _hook(ctx, lever: str, key: str, default=None, *, required: bool = False, is_callable: bool = False):
    if required:
        v = ctx.require(lever, key)[key]
    else:
        v = ctx.hook(lever, key, default)
    if is_callable and v is not None:
        _callable(lever, f"hooks.{key}", v)
    return v


def _policy(ctx, lever: str, rows: int) -> ChunkPolicy:
    tok = ctx.setting(lever, "tok", "always")
    if parse_setting(tok, lever) == "off":
        raise ChunkRefusal(
            lever,
            "setting.tok",
            f"tok={tok!r} is not supported: a setting cannot disable this optimization (to "
            f"disable it: {off_ref(lever)})",
        )
    table = _hook(ctx, lever, "table", ())
    calibration = _hook(ctx, lever, "calibration")
    if parse_setting(tok, lever) == "auto" and calibration is None:
        raise ChunkRefusal(
            lever, "no_calibration", f"tok={tok!r} requires hooks.calibration (an AutoCalibration for the model)"
        )
    return ChunkPolicy(
        lever, tok, rows=rows, table=tuple(tuple(r) for r in table) if table else (), calibration=calibration
    )


def _bind(ctx, lever: str, required_hooks: Sequence[str], defaults: Mapping[str, Any]) -> dict:
    """Check and collect an optimization's hooks, settings and chunk policy."""
    cls = _hook(ctx, lever, "cls", required=True)
    attr = _hook(ctx, lever, "attr", "forward")
    if not isinstance(attr, str) or not hasattr(cls, attr) or not callable(getattr(cls, attr)):
        raise ChunkRefusal(lever, "hooks.attr", f"{getattr(cls, '__name__', cls)!r} has no callable attribute {attr!r}")
    stock = getattr(cls, attr)
    if getattr(stock, "big_lever", None) is not None:
        raise ChunkRefusal(
            lever,
            "hooks.attr",
            f"{getattr(cls, '__name__', cls)!r}.{attr} is already patched by optimization {stock.big_lever!r} "
            "(directly or through a parent class)",
        )
    hooks = {"cls": cls, "attr": attr, "stock": stock}
    for k in required_hooks:
        hooks[k] = _hook(ctx, lever, k, required=True, is_callable=True)
    hooks["call"] = _hook(ctx, lever, "call", _default_call, is_callable=True)
    hooks["is_site"] = _hook(ctx, lever, "is_site", _default_site, is_callable=True)
    rows = ctx.setting(lever, "rows", defaults.get("rows", 256), cast=int)
    _chunk(lever, rows)
    settings = {"rows": rows, "tok": ctx.setting(lever, "tok", "always")}
    if "fp32" in defaults:
        settings["fp32"] = _fp32_policy(lever, ctx.setting(lever, "fp32", defaults["fp32"]))
    if "mode" in defaults:
        mode = ctx.setting(lever, "mode", defaults["mode"])
        if mode not in ("rows", "channels"):
            raise ChunkRefusal(lever, "setting.mode", f"mode={mode!r}, expected rows|channels")
        hidden = ctx.setting(lever, "hidden", None, cast=int)
        channels = ctx.setting(lever, "channels", defaults.get("channels", 32), cast=int)
        if mode == "channels" and (not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1):
            raise ChunkRefusal(
                lever, "setting.hidden", f"mode=channels needs hidden (the hidden channel count), got {hidden!r}"
            )
        _chunk(lever, channels)
        settings.update(mode=mode, hidden=hidden, channels=channels)
    hooks["policy"] = _policy(ctx, lever, rows)
    hooks["settings"] = settings
    return hooks


def _event(rec, kind: str, lever: str, detail: str) -> None:
    """Record a `mark`, `skip` or `fallback` event on `rec`, if given."""
    if rec is None:
        return
    fn = getattr(rec, kind, None)
    if fn is None:
        note = getattr(rec, "note", None)
        if note is not None:
            note(f"{lever}: {kind}: {detail}")
        return
    if kind == "mark":
        fn(lever, detail=detail)
    else:
        fn(lever, detail)


def _device_total_gb(x) -> Optional[float]:
    """Return the total memory in GB of the CUDA device holding `x`, or None."""
    if x.device.type != "cuda":
        return None
    from .. import arch

    total = arch.device_memory(x.device.index if x.device.index is not None else 0)["total_bytes"]
    return None if total is None else total / 1e9


def _install(ctx, lever: str, bound: dict, exact: str, exact_reason: str, run: Callable) -> Applied:
    """Patch `cls.attr` with a wrapper that chunks the calls the policy selects."""
    cls, attr, stock, call, is_site, policy = (bound[k] for k in ("cls", "attr", "stock", "call", "is_site", "policy"))
    rec = ctx.record
    applied = Applied(
        lever=lever,
        settings=dict(bound["settings"]),
        sites=(f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', cls)}.{attr}",),
        exact=exact,
        exact_reason=exact_reason,
        notes=[f"policy={policy.describe()}"],
    )

    class _Sink:  # Forwards entries to `rec` and remembers the last decision.
        last_decision = "chunked"

        def call(self, lv, site, ex, reason, **details):
            self.last_decision = details.get("decision", "chunked")
            if ex == "band" and applied.exact == "bitwise":
                raise ChunkRefusal(
                    lv,
                    "label_ceiling",
                    f"call at {site} is labeled band, but optimization {lv} is bitwise (use its _band variant)",
                )
            return _emit(rec, lv, site, ex, reason, **details)

    sink = _Sink()

    def wrapper(self, *args, **kwargs):
        x, mask, rebind = call(self, args, kwargs)
        if x is None:
            _event(rec, "skip", lever, "no input tensor found by the argument adapter")
            return stock(self, *args, **kwargs)
        site = is_site(self, x, args, kwargs)
        if site is not True:
            _event(rec, "skip", lever, str(site))
            return stock(self, *args, **kwargs)
        n_tokens = int(x.shape[-2])
        decision = policy.decide(n_tokens, _device_total_gb(x) if policy.setting == "auto" else None)
        if not decision.engaged:
            _event(rec, "skip", lever, decision.detail)
            return stock(self, *args, **kwargs)
        sink.last_decision = "chunked"
        result = run(self, x, mask, rebind, decision.rows, sink)
        if not hasattr(rec, "call"):  # A record with `call()` logs the mark or fallback itself.
            _event(
                rec,
                "fallback" if sink.last_decision == "passthrough" else "mark",
                lever,
                f"fp32 call run without chunking (fp32=passthrough) at {n_tokens} tokens"
                if sink.last_decision == "passthrough"
                else decision.detail,
            )
        return result

    wrapper.__name__ = getattr(stock, "__name__", attr)
    wrapper.__doc__ = getattr(stock, "__doc__", None)
    wrapper.__wrapped__ = stock
    wrapper.big_lever = lever
    own = attr in vars(cls)  # undo() restores an inherited attribute by deleting the override.
    setattr(cls, attr, wrapper)

    def undo():
        if own:
            setattr(cls, attr, stock)
        else:
            delattr(cls, attr)

    applied.undo = undo
    return applied


def _applies(bind: Callable) -> Callable:
    def applies(ctx) -> Optional[Refusal]:
        try:
            bind(ctx)
        except RefusalError as e:
            return e.refusal
        return None

    return applies


# Optimizations with an fp32 policy have a `bitwise` form and a `_band` form that chunks fp32 calls.


def _fp32_of(lever: str, settings: MutableMapping[str, Any], default: str) -> str:
    v = settings.get("fp32", default)
    if lever.endswith("_band"):
        if v not in (None, "band"):
            raise ChunkRefusal(lever, "setting.fp32", f"{lever} requires fp32=band (for fp32={v!r}, use {lever[:-5]})")
        settings["fp32"] = "band"
        return "band"
    if v == "band":
        raise ChunkRefusal(
            lever, "setting.fp32", f"fp32=band requires {lever}_band ({lever} only supports fp32=passthrough|refuse)"
        )
    return v


def _bind_trans(ctx, lever: str = "chunk_pair_transition"):
    b = _bind(ctx, lever, (), {"rows": 256, "fp32": ("band" if lever.endswith("_band") else "passthrough")})
    _fp32_of(lever, b["settings"], "passthrough")
    return b


def _apply_trans(ctx, lever: str) -> Applied:
    b = _bind_trans(ctx, lever)
    stock, fp32 = b["stock"], b["settings"]["fp32"]

    def run(module, x, mask, rebind, rows, sink):
        def forward(t):
            a, k = rebind(t)
            return stock(module, *a, **k)

        return pair_transition_chunked(x, forward, chunk=rows, fp32=fp32, record=sink, lever=lever)

    lv = LEVERS[lever]
    return _install(ctx, lever, b, lv.exact, lv.exact_reason, run)


@register(
    "chunk_pair_transition",
    family="chunk",
    exact="bitwise",
    exact_reason=(
        "pair transition computed on independent row blocks, with fp32 calls either run without chunking or rejected"
    ),
    applies=_applies(_bind_trans),
    description="row-chunked pair transition",
    preconditions=("hooks.cls", "hooks.attr", "setting.rows", "setting.tok", "setting.fp32"),
    settings=("rows", "tok", "fp32"),
)
def chunk_pair_transition(ctx) -> Applied:
    return _apply_trans(ctx, "chunk_pair_transition")


@register("chunk_pair_transition_band", family="chunk", exact="band",
          exact_reason="chunk_pair_transition with fp32 calls also chunked, so fp32 results may not be bitwise identical",
          applies=_applies(lambda ctx: _bind_trans(ctx, "chunk_pair_transition_band")), description="row-chunked pair transition, including fp32 calls (fp32 results may differ)",
          preconditions=("hooks.cls", "hooks.attr", "setting.rows", "setting.tok"), settings=("rows", "tok", "fp32"))
def chunk_pair_transition_band(ctx) -> Applied:
    return _apply_trans(ctx, "chunk_pair_transition_band")


def _bind_triatt(ctx):
    return _bind(ctx, "chunk_triangle_attention", ("parts", "starting"), {"rows": 256})


@register(
    "chunk_triangle_attention",
    family="chunk",
    exact="bitwise",
    exact_reason=(
        "two-pass triangle attention on blocks of query rows, with the full bias and softmax over the whole key axis"
    ),
    applies=_applies(_bind_triatt),
    description="two-pass query-row-chunked triangle attention",
    preconditions=("hooks.cls", "hooks.attr", "hooks.parts", "hooks.starting", "setting.rows", "setting.tok"),
    settings=("rows", "tok"),
)
def chunk_triangle_attention(ctx) -> Applied:
    b = _bind_triatt(ctx)
    parts, starting = b["parts"], b["starting"]

    def run(module, x, mask, rebind, rows, sink):
        return triangle_attention_chunked(
            x,
            mask,
            parts(module),
            chunk=rows,
            starting=bool(starting(module)),
            record=sink,
            lever="chunk_triangle_attention",
        )

    return _install(
        ctx,
        "chunk_triangle_attention",
        b,
        chunk_triangle_attention.lever.exact,
        chunk_triangle_attention.lever.exact_reason,
        run,
    )


def _bind_trimul(ctx, lever: str = "chunk_triangle_multiplication"):
    b = _bind(
        ctx,
        lever,
        ("parts",),
        {"rows": 256, "fp32": ("band" if lever.endswith("_band") else "refuse"), "mode": "rows", "channels": 32},
    )
    _fp32_of(lever, b["settings"], "refuse")
    return b


def _apply_trimul(ctx, lever: str) -> Applied:
    b = _bind_trimul(ctx, lever)
    parts, s = b["parts"], b["settings"]

    def run(module, x, mask, rebind, rows, sink):
        if s["mode"] == "channels":
            return triangle_multiplication_chunked(
                x,
                mask,
                parts(module),
                chunk=s["channels"],
                mode="channels",
                hidden=s["hidden"],
                row_block=rows,
                fp32=s["fp32"],
                record=sink,
                lever=lever,
            )
        return triangle_multiplication_chunked(
            x, mask, parts(module), chunk=rows, mode="rows", fp32=s["fp32"], record=sink, lever=lever
        )

    lv = LEVERS[lever]
    return _install(ctx, lever, b, lv.exact, lv.exact_reason, run)


@register(
    "chunk_triangle_multiplication",
    family="chunk",
    exact="bitwise",
    exact_reason=(
        "triangle multiplication on independent row or channel blocks, with fp32 products either run "
        "without chunking or rejected"
    ),
    applies=_applies(_bind_trimul),
    description="chunked triangle multiplication (rows | channels)",
    preconditions=(
        "hooks.cls", "hooks.attr", "hooks.parts", "setting.rows", "setting.tok", "setting.mode", "setting.hidden",
        "setting.channels", "setting.fp32",
    ),
    settings=("rows", "tok", "mode", "hidden", "channels", "fp32"),
)
def chunk_triangle_multiplication(ctx) -> Applied:
    return _apply_trimul(ctx, "chunk_triangle_multiplication")


@register("chunk_triangle_multiplication_band", family="chunk", exact="band",
          exact_reason="chunk_triangle_multiplication with fp32 products also chunked, so fp32 results may not be bitwise identical",
          applies=_applies(lambda ctx: _bind_trimul(ctx, "chunk_triangle_multiplication_band")), description="chunked triangle multiplication, including fp32 products (fp32 results may differ)",
          preconditions=("hooks.cls", "hooks.attr", "hooks.parts", "setting.rows", "setting.tok", "setting.mode", "setting.hidden", "setting.channels"), settings=("rows", "tok", "mode", "hidden", "channels", "fp32"))
def chunk_triangle_multiplication_band(ctx) -> Applied:
    return _apply_trimul(ctx, "chunk_triangle_multiplication_band")


def _bind_conf(ctx):
    return _bind(ctx, "chunk_confidence_head", ("logits", "statement", "finish"), {"rows": 256})


@register(
    "chunk_confidence_head",
    family="chunk",
    exact="bitwise",
    exact_reason="confidence terms computed on row blocks of the pair logits, with no reduction split across blocks",
    applies=_applies(_bind_conf),
    description="row-chunked confidence scoring",
    preconditions=(
        "hooks.cls",
        "hooks.attr",
        "hooks.logits",
        "hooks.statement",
        "hooks.finish",
        "setting.rows",
        "setting.tok",
    ),
    settings=("rows", "tok"),
)
def chunk_confidence_head(ctx) -> Applied:
    b = _bind_conf(ctx)
    logits_of, statement, finish = b["logits"], b["statement"], b["finish"]

    def call(module, args, kwargs):
        x = logits_of(module, args, kwargs)
        return x, None, (lambda t: (args, kwargs))

    b["call"] = call

    def run(module, logits, mask, rebind, rows, sink):
        return finish(
            module,
            confidence_head_chunked(logits, statement(module), chunk=rows, record=sink, lever="chunk_confidence_head"),
            *rebind(logits),
        )

    return _install(
        ctx,
        "chunk_confidence_head",
        b,
        chunk_confidence_head.lever.exact,
        chunk_confidence_head.lever.exact_reason,
        run,
    )


def _bind_msa(ctx):
    b = _bind(ctx, "chunk_msa_rows", (), {"rows": 256})
    b["exact"] = _label("chunk_msa_rows", _hook(ctx, "chunk_msa_rows", "exact", "bitwise"))
    b["reason"] = _hook(ctx, "chunk_msa_rows", "reason", "row-wise MSA operation on blocks of MSA rows")
    if not isinstance(b["reason"], str) or not b["reason"].strip():
        raise ChunkRefusal("chunk_msa_rows", "hooks.reason", "the exactness declaration needs a non-empty reason")
    return b


@register(
    "chunk_msa_rows",
    family="chunk",
    exact="bitwise",
    exact_reason=(
        "row-wise MSA operation on blocks of MSA rows, with exactness declared by the adapter for each operation"
    ),
    applies=_applies(_bind_msa),
    description="row-chunked MSA operation",
    preconditions=("hooks.cls", "hooks.attr", "hooks.exact", "setting.rows", "setting.tok"),
    settings=("rows", "tok"),
)
def chunk_msa_rows(ctx) -> Applied:
    """Chunk an MSA module's calls over MSA rows.

    To slice a mask too, the `call` hook can supply a `rebind(block, start, end)` function.
    """
    b = _bind_msa(ctx)
    stock, exact, reason = b["stock"], b["exact"], b["reason"]

    def run(module, m, mask, rebind, rows, sink):
        offsets = _takes_offsets(rebind)

        def fn(t, i0, i1):
            a, k = rebind(t, i0, i1) if offsets else rebind(t)
            return stock(module, *a, **k)

        return msa_rows_chunked(
            fn, m, chunk=rows, exact=exact, reason=reason, record=sink, with_offsets=True, lever="chunk_msa_rows"
        )

    return _install(ctx, "chunk_msa_rows", b, chunk_msa_rows.lever.exact, chunk_msa_rows.lever.exact_reason, run)
