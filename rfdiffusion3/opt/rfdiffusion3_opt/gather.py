"""Run RFdiffusion3 atom attention on opt_core's fused gather kernel.

The kernel reads each query's indexed keys and bias values directly. Unsupported calls fall back to
the dense path.

The kernel sums over keys in a different order than upstream, so use it only in `fast` mode.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

SWITCH = "RFD3_GATHER_ATTN"
STRATEGY = "F5.gather_attn"
CORE_MODULE = "opt_core.kernels.gather_attn"
ATTENTION_MODULE = "rfd3.model.layers.attention"
HOIST_MODULE = "rfd3.model.hoist"
DENSE_FUNCTION = "dense_sdpa_pairbias_attention"
# Upstream's check for whether to use dense attention, as named in the patched module.
RULE_FUNCTION = "_use_dense_sdpa_pairbias_stock"
REPORT_FUNCTION = "_report_attention_path"
PATH_WORD = "GATHER"
PATH_REASON = "custom kernel, no dense bias needed"
DENSE_ENV = "RFD3_DENSE_SDPA_ATTENTION"
LOWMEM_ENV = "RFD3_LOW_MEMORY_MODE"
MEMO_PART = "valid"
BYPASSED = False  # Set while the user has modified upstream's attention functions.

STATS: Dict[str, object] = {
    SWITCH: False,
    "installs": 0,
    "unavailable": None,
    "served": 0,
    "stock": 0,
    "stock_by": {},
    "cells_served": {},
    "idx_builds": 0,
    "kernel": None,
    "strategy": STRATEGY,
}
_TRUE = ("1", "true", "on")


def wanted(environ=None) -> bool:
    """Return True if RFD3_GATHER_ATTN is enabled."""
    environ = os.environ if environ is None else environ
    return str(environ.get(SWITCH, "0")).strip().lower() in _TRUE


def active() -> bool:
    return bool(STATS["installs"]) and STATS["unavailable"] is None


def _load_kernel():
    """Import the kernel module, raising ImportError if Triton is missing."""
    import importlib

    GA = importlib.import_module(CORE_MODULE)
    if not getattr(GA, "HAVE_TRITON", False):
        raise ImportError("no-triton")
    return GA


def install(module=None, environ=None) -> bool:
    """Patch the attention module to use the kernel, returning True if active."""
    STATS[SWITCH] = wanted(environ)
    if not STATS[SWITCH]:
        return False
    module = module if module is not None else sys.modules.get(ATTENTION_MODULE)
    if module is None:
        STATS["unavailable"] = f"{ATTENTION_MODULE}-not-imported"
        return False
    dense = getattr(module, DENSE_FUNCTION, None)
    rule = getattr(module, RULE_FUNCTION, None)
    if dense is None or rule is None:
        STATS["unavailable"] = f"patched-attention-module-required({DENSE_FUNCTION}+{RULE_FUNCTION})"
        return False
    if getattr(dense, "_gather_installed", False):
        return active()
    try:
        GA = _load_kernel()
    except ImportError as e:
        STATS["unavailable"] = f"kernel-import({_token(str(e) or type(e).__name__)})"
        return False
    STATS["kernel"] = getattr(GA, "KERNEL_VERSION", "unknown")
    hoist = sys.modules.get(HOIST_MODULE)
    wrapped_dense = _dispatcher(dense, GA, hoist)
    wrapped_rule = _rule(rule, getattr(module, REPORT_FUNCTION, None))
    if hoist is not None and getattr(hoist, "COMPILE", False):
        # Keep the kernel launch and counters outside compiled graphs.
        from opt_core.capture.compile import nodynamo

        wrapped_dense = _carry(nodynamo(wrapped_dense, active=True), wrapped_dense)
        wrapped_rule = _carry(nodynamo(wrapped_rule, active=True), wrapped_rule)
    setattr(module, DENSE_FUNCTION, wrapped_dense)
    setattr(module, RULE_FUNCTION, wrapped_rule)
    STATS["installs"] = 1
    return True


def _carry(marked, src):
    for attr in ("_gather_installed", "__wrapped__"):
        if hasattr(src, attr):
            setattr(marked, attr, getattr(src, attr))
    return marked


def _token(text: str) -> str:
    import re

    return re.sub(r"\s+", "-", str(text).strip())


def _rule(rule, report):
    """Wrap upstream's dense-attention check so that eligible atom attention calls reach the kernel."""
    import functools

    @functools.wraps(rule)
    def _use_dense_sdpa_pairbias_stock(Q, indices, full, H):
        if (
            not full
            and not BYPASSED
            and getattr(Q, "is_cuda", False)
            and not _grad_enabled()
            and os.environ.get(DENSE_ENV, "1") == "1"
            and os.environ.get(LOWMEM_ENV, "0") != "1"
        ):
            if callable(report):
                D, L = int(Q.shape[0]), int(Q.shape[1])
                report(PATH_WORD, PATH_REASON, f"D={D} L={L} k={int(indices.shape[-1])} H={int(H)}")
            return True
        return rule(Q=Q, indices=indices, full=full, H=H)

    _use_dense_sdpa_pairbias_stock._gather_installed = True
    _use_dense_sdpa_pairbias_stock.__wrapped__ = rule
    return _use_dense_sdpa_pairbias_stock


def _grad_enabled() -> bool:
    torch = sys.modules.get("torch")
    return bool(torch is not None and torch.is_grad_enabled())


def _dispatcher(dense, GA, hoist):
    """Wrap `dense` to use the kernel for supported atom attention calls."""
    import functools

    torch = sys.modules.get("torch") or __import__("torch")

    def _idx32(indices):
        def build():
            STATS["idx_builds"] = int(STATS["idx_builds"]) + 1
            return torch.sort(indices.to(torch.int32), dim=-1).values.contiguous()

        if hoist is not None and callable(getattr(hoist, "call_get", None)):
            D_i, L_i, k_i = (
                (int(s) for s in indices.shape[-3:])
                if indices.ndim >= 3
                else (1, int(indices.shape[0]), int(indices.shape[1]))
            )
            return hoist.call_get(("gather_idx32", D_i, L_i, k_i), indices, build, part_name=MEMO_PART)
        return build()

    @functools.wraps(dense)
    def dense_sdpa_pairbias_attention(Q, K, V, B, indices, H, G=None, dedup=True, **kw):
        if BYPASSED:
            return dense(Q=Q, K=K, V=V, B=B, G=G, indices=indices, H=H, **kw)
        if not dedup:
            return dense(Q, K, V, B, indices, H, G=G, dedup=dedup, **kw)
        bias = B.unsqueeze(0) if B.ndim == 3 else B
        idx = indices.unsqueeze(0) if indices.ndim == 2 else indices
        idx32 = _idx32(idx)
        why = (
            "build-failed"
            if "build-failed" in STATS["stock_by"]
            else GA.supported(Q, K, V, bias, idx32, int(H), gate=G)
        )
        if why is None:
            try:
                out = GA.gather_attn(Q, K, V, bias, idx32, int(H), gate=G, ensure_sorted=False)
            except Exception as e:
                from opt_core.kernels.safe_settings import is_build_failure

                from .report import emit, partial_line

                if not is_build_failure(e):
                    raise
                why = "build-failed"
                emit(
                    partial_line(
                        "the attention kernel couldn't be built, so this run needs more GPU "
                        f"memory. {type(e).__name__}: {e}"
                    )
                )
        if why is not None:
            STATS["stock"] = int(STATS["stock"]) + 1
            by = STATS["stock_by"]
            by[why] = by.get(why, 0) + 1
            return dense(Q, K, V, B, indices, H, G=G, dedup=dedup, **kw)
        STATS["served"] = int(STATS["served"]) + 1
        cell = f"dh{int(Q.shape[-1]) // int(H)}/k{int(idx32.shape[-1])}/{str(V.dtype).replace('torch.', '')}"
        cs = STATS["cells_served"]
        cs[cell] = cs.get(cell, 0) + 1
        return out

    dense_sdpa_pairbias_attention._gather_installed = True
    dense_sdpa_pairbias_attention.__wrapped__ = dense
    return dense_sdpa_pairbias_attention


def describe() -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items()}
    out["active"] = active()
    return out


def census_suffix() -> str:
    return f"[served={int(STATS['served'])},stock={int(STATS['stock'])}]"


def final_word(kernel_word: str, calls_seen: bool = True) -> str:
    """Return the final atom attention status from this process's counters."""
    bad = unavailable_word()
    if bad is not None:
        return bad
    served, stock = int(STATS["served"] or 0), int(STATS["stock"] or 0)
    if served == 0 and calls_seen:
        return f"fallback:gather-never-served(stock={stock})"
    if stock > 0:
        by = "+".join(f"{_token(k)}:{v}" for k, v in sorted((STATS.get("stock_by") or {}).items())) or "unnamed"
        return f"partial:gather_attn(stock={stock},stock_by={by})[served={served}]"
    return f"{kernel_word}{census_suffix()}"


def unavailable_word() -> Optional[str]:
    if STATS[SWITCH] and STATS["unavailable"] is not None:
        return f"fallback:gather-unavailable({_token(str(STATS['unavailable']))})"
    return None
