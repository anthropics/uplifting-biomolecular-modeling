"""Per-call dtype checks that keep non-bf16 calls off the bf16-only fused kernels.

Those kernels (`opm_fused`, `pwa_fused`, `pf_attn`) reproduce the arithmetic of upstream's
bf16-autocast Linears (bf16 operands, fp32 statistics and accumulation).

In mode `exact`, `atom_attn_exact` (`apb_atom_exact`) has a similar check for a different reason.
Its kernel handles only the chunk batch counts whose cuBLAS numerics it determined at install. A
call it cannot handle raises `Refused`. `sampler_levers` then falls back to upstream's code for that
call and counts it as `cublas_route_full_chunk` or `cublas_route_remainder`. With `--dtype fp32`,
the input embedder's atom encoder call has a supported dtype but can have an unchunked batch count
that the install never probes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

WORD_FP32 = "dtype_fp32"
WORD_FP16 = "dtype_fp16"
REFUSED = "refused"


def new_tally() -> Dict[str, Any]:
    return {"calls": 0, "served": 0, "aside": {}}


def device_type(args, kwargs, default: str = "cuda") -> str:
    for x in tuple(args) + tuple(kwargs.values()):
        t = getattr(getattr(x, "device", None), "type", None)
        if isinstance(t, str):
            return t
    return default


def autocast_word(torch, device: str = "cuda") -> Optional[str]:
    """Return None under bf16 autocast, else why the fused kernels can't run."""
    try:
        on = torch.is_autocast_enabled(device)
    except TypeError:  # torch < 2.4 takes no device argument.
        on = torch.is_autocast_enabled() if device == "cuda" else torch.is_autocast_cpu_enabled()
    if not on:
        return WORD_FP32
    try:
        dt = torch.get_autocast_dtype(device)
    except (AttributeError, TypeError):
        dt = torch.get_autocast_gpu_dtype() if device == "cuda" else torch.get_autocast_cpu_dtype()
    if dt == torch.bfloat16:
        return None
    return WORD_FP16 if dt == torch.float16 else WORD_FP32


def count_aside(tally: Dict[str, Any], word: str) -> None:
    tally["aside"][word] = int(tally["aside"].get(word, 0)) + 1


def gate_method(module, attr: str, kernel_fn: Callable, tally: Dict[str, Any], torch, lever: str) -> Callable:
    """Wrap a method to use `kernel_fn` under bf16 autocast, else the class's own method."""

    def gated(*a, **kw):
        tally["calls"] += 1
        word = autocast_word(torch, device_type(a, kw))
        if word is None:
            out = kernel_fn(*a, **kw)
            tally["served"] += 1
            return out
        count_aside(tally, word)
        return getattr(type(module), attr)(module, *a, **kw)

    for mark in ("_fpf_msa", "_fpf_apb", "__wrapped__"):
        if hasattr(kernel_fn, mark):
            setattr(gated, mark, getattr(kernel_fn, mark))
    gated.__name__ = getattr(kernel_fn, "__name__", None) or getattr(getattr(kernel_fn, "func", None), "__name__", attr)
    gated._ptx_dtype_gate = lever
    gated._ptx_kernel_fn = kernel_fn
    return gated


def refused_word(exc: BaseException) -> str:
    """The aside word for an atom_attn_exact ``Refused``: which chunk form's cuBLAS numerics the install did not determine (whitespace-free,
    digits-free so one word covers every batch count)."""
    s = str(exc)
    if "remainder chunk" in s:
        return "cublas_route_remainder"
    if "full chunks" in s:
        return "cublas_route_full_chunk"
    return REFUSED


def gate_refusable(
    fused: Callable,
    original: Callable,
    refused: Tuple[type, ...],
    tally: Dict[str, Any],
    on_aside: Optional[Callable[[str], None]] = None,
) -> Callable:
    """Wrap a kernel that may raise `refused`, falling back to `original` for those calls."""

    def gated(*a, **kw):
        tally["calls"] += 1
        try:
            out = fused(*a, **kw)
        except refused as e:
            word = refused_word(e)
            count_aside(tally, word)
            if on_aside is not None:
                on_aside(word)
            return original(*a, **kw)
        tally["served"] += 1
        return out

    for mark in ("_atom_attn_exact",):
        if hasattr(fused, mark):
            setattr(gated, mark, getattr(fused, mark))
    gated.__name__ = getattr(fused, "__name__", "gated")
    gated.__wrapped__ = original
    gated._ptx_dtype_gate = "atom_attn_exact"
    gated._ptx_kernel_fn = fused
    return gated


def aside_token(tally: Optional[Dict[str, Any]]) -> Optional[str]:
    aside = (tally or {}).get("aside") or {}
    if not aside:
        return None
    return ",".join(f"{w}:{int(n)}" for w, n in sorted(aside.items()))


def census(tally: Optional[Dict[str, Any]]) -> Tuple[Optional[bool], str]:
    """Return `(ok, detail)` from the call counters, with `ok` None if there were no calls."""
    t = tally or {}
    calls, served = int(t.get("calls") or 0), int(t.get("served") or 0)
    aside = {str(k): int(v) for k, v in (t.get("aside") or {}).items()}
    n_aside = sum(aside.values())
    detail = f"calls={calls} served={served} aside={aside_token(t) or 'none'}"
    if calls <= 0:
        return None, "never called: " + detail
    if served > 0:
        return True, detail
    if n_aside >= calls:
        return True, "skipped for all calls: " + detail
    return False, f"handled 0 of {calls} calls, {calls - n_aside} with no recorded reason for skipping: " + detail
