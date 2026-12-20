"""Replace the diffusion transformer's pair-biased attention with opt_core kernels."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

SURFACE = (
    "WORD", "STATS", "STATEMENT_ROWS", "available", "step_aside_word", "admits", "_op", "_row_for", "row_decision",
    "_serve4", "_stock4", "_apb", "Router", "shim_of", "patch_flat", "unpatch_flat", "report",
)

NAME = "dit_attn"
WORD: Optional[str] = None  # Mode name used to select kernels, set by `patch_flat`.
TIER_WORDS = ("fast", "big", "exact")
STATEMENT_ROWS = ("sdpa", "sdpa_upcast", "sdpa_gather", "naive", "naive_module", "torch_module", "torch_dit_rows")
CELL = "dit_h16d48"
STATS: Dict[str, Any] = {
    "installed": False,
    "word": None,
    "stepped_aside": None,
    "served_by": None,
    "refusal": None,
    "calls": 0,
    "served": 0,
    "statement": 0,
    "rows": {},
    "original": {},
    "errors": 0,
}
_STATE: Dict[str, Any] = {"selections": {}, "rows": {}, "apb": None, "cc": None}


def _apb():
    if _STATE["apb"] is None:
        from opt_core.kernels import apb as A

        _STATE["apb"] = A
    return _STATE["apb"]


def _stock4(q4, k4, v4, b4):
    import torch.nn.functional as F

    o = F.scaled_dot_product_attention(
        q4.transpose(0, 1).unsqueeze(0),
        k4.transpose(0, 1).unsqueeze(0),
        v4.transpose(0, 1).unsqueeze(0),
        b4.transpose(0, 1).unsqueeze(0),
    )
    return o[0].transpose(0, 1).contiguous()


def _row_for_impl(n_tokens: int, samples: int, head_dim: int, heads: int) -> str:
    """Select and cache the kernel for a (tokens, samples) shape."""
    key = (int(n_tokens), int(samples))
    row = _STATE["rows"].get(key)
    if row is not None:
        return row
    A = _apb()
    cc = _STATE.get("cc") or (tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else (0, 0))
    _STATE["cc"] = cc
    try:
        sel = A.select(
            tuple(cc),
            torch.float32,
            CELL,
            int(n_tokens),
            word=WORD or "fast",
            samples=int(samples),
            timing="graphed",
            capture=True,
            head_dim=int(head_dim),
            heads=int(heads),
        )
        row = str(getattr(sel, "row", None) or "unknown")
        _STATE["selections"][key] = sel
    except A.Refusal as r:
        row = "refused:" + (
            str(getattr(r, "kind", None) or (r.args[0] if r.args else "refused")).split(":")[0].split(" ")[0]
            or "refused"
        )
        STATS["refusal"] = f"{WORD}:{getattr(r, 'kind', None) or (r.args[0] if r.args else 'refused')}"[:160]
    _STATE["rows"][key] = row
    STATS["rows"].setdefault(row, 0)
    if STATS["served_by"] is None or (
        STATS["served_by"] in STATEMENT_ROWS and row not in STATEMENT_ROWS and not row.startswith("refused:")
    ):
        STATS["served_by"] = row
    return row


try:
    from torch._dynamo import assume_constant_result as _const

    _row_for = _const(_row_for_impl)
except Exception:  # noqa: BLE001
    _row_for = _row_for_impl


def row_decision(row: str) -> str:
    return "statement" if (row in STATEMENT_ROWS or row.startswith("refused:") or row == "unknown") else "provider"


def _serve4(q4, k4, v4, b4):
    """Compute attention for [S, H, N, D] fp32 views and a [1, H, N, N] bias."""
    A = _apb()
    S, H, N, D = int(q4.shape[0]), int(q4.shape[1]), int(q4.shape[2]), int(q4.shape[3])
    sel = _STATE["selections"].get((N, S))
    try:
        if sel is None:
            _row_for_impl(N, S, D, H)
            sel = _STATE["selections"].get((N, S))
        if sel is None or STATS["stepped_aside"] == "failed":
            return _stock4(q4, k4, v4, b4)
        out, _ = A.pair_bias_attention(q4, k4, v4, b4, selection=sel, layout="shnd", cell=CELL, capture=True)
    except A.Refusal as r:
        STATS["route_refused"] = STATS.get("route_refused", 0) + 1
        STATS["refusal"] = f"{getattr(sel, 'row', WORD)}:{r.args[0] if r.args else 'refused'}"[:160]
        return _stock4(q4, k4, v4, b4)
    except Exception as e:  # noqa: BLE001  # Fall back to PyTorch if the kernel fails to build or launch.
        from opt_core.oom import is_oom

        if is_oom(e):
            raise  # noqa: E701
        from chai1_opt.report import warn

        STATS["stepped_aside"] = "failed"
        warn(f"an attention kernel failed to run, falling back to PyTorch ({type(e).__name__}: {str(e)[:200]})")
        return _stock4(q4, k4, v4, b4)
    return out.contiguous()


def step_aside_word(kind: str, cc=None) -> str:
    head = str(kind or "refused").split(":")[0].split(" ")[0].strip() or "refused"
    if head == "cc" and cc is not None:
        head = "cc%d%d" % (int(cc[0]), int(cc[1]))
    return "no_apb_row_" + head


def available(cc=None, apb=None, word=None) -> Optional[str]:
    """Return None if a kernel can be selected for 256 and 2048 tokens, else a reason."""
    A = apb if apb is not None else _apb()
    w = word or WORD or "fast"
    if cc is None:
        cc = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else (0, 0)
    try:
        for n in (256, 2048):
            A.select(
                tuple(cc),
                torch.float32,
                CELL,
                n,
                word=w,
                samples=5,
                timing="graphed",
                capture=True,
                head_dim=48,
                heads=16,
            )
    except A.Refusal as r:
        return step_aside_word(getattr(r, "kind", None) or str(r), cc)
    return None


# Custom op so that torch.compile does not trace into the kernel.
_OP = None


def _op():
    global _OP
    if not hasattr(torch.library, "custom_op"):  # Before torch 2.4.
        return _serve4
    if _OP is None:
        try:

            @torch.library.custom_op("chai1_fastln::dit_attn", mutates_args=())
            def _dit_attn_op(q4: torch.Tensor, k4: torch.Tensor, v4: torch.Tensor, b4: torch.Tensor) -> torch.Tensor:
                return _serve4(q4, k4, v4, b4)

            @_dit_attn_op.register_fake
            def _(q4, k4, v4, b4):
                return torch.empty(q4.shape, dtype=q4.dtype, device=q4.device)
        except RuntimeError:  # The op may already be registered if this file was loaded twice in one process.
            pass
        _OP = torch.ops.chai1_fastln.dit_attn
    return _OP


def admits(q, k, v, attn_mask, dropout_p, is_causal, scale) -> Optional[str]:
    """Return None if the attention arguments are supported, else a reason."""
    if not (torch.is_tensor(attn_mask) and q.dim() == 5 and k.dim() == 5 and v.dim() == 5 and attn_mask.dim() == 5):
        return "not_5d"
    if q.shape[0] != 1 or q.dtype != torch.float32 or attn_mask.dtype != torch.float32:
        return "dtype_or_batch"
    if k.shape != q.shape or v.shape != q.shape or q.shape[-1] not in (24, 48):
        return "shape"
    H, S, N = q.shape[1], q.shape[2], q.shape[3]
    if tuple(attn_mask.shape) != (1, H, 1, N, N):
        return "bias_form"
    if dropout_p or is_causal or scale is not None:
        return "sdpa_args"
    if not q.is_cuda:
        return "device"
    return None


class Router:
    def __init__(self, original, aside=None):
        self.original = original
        self.aside = aside

    def __call__(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        # Skip the counters while compiling, since updating them would cause recompiles.
        counting = not torch.compiler.is_compiling()
        if counting:
            STATS["calls"] += 1
        why = ("stepped_aside" if self.aside else None) or admits(q, k, v, attn_mask, dropout_p, is_causal, scale)
        if why is not None:
            if counting:
                STATS["original"][why] = STATS["original"].get(why, 0) + 1
            return self.original(q, k, v, attn_mask, dropout_p, is_causal, scale=scale)
        row = _row_for(int(q.shape[3]), int(q.shape[2]), int(q.shape[4]), int(q.shape[1]))
        if row_decision(row) == "statement":
            if counting:
                STATS["statement"] += 1
                STATS["rows"][row] = STATS["rows"].get(row, 0) + 1
            return self.original(q, k, v, attn_mask, dropout_p, is_causal, scale=scale)
        q4, k4, v4 = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1)
        b4 = attn_mask[0].transpose(0, 1)
        out = _op()(q4, k4, v4, b4)
        if counting:
            STATS["served"] += 1
            STATS["rows"][row] = STATS["rows"].get(row, 0) + 1
        return out.transpose(0, 1).unsqueeze(0)


def shim_of(flat):
    return object.__getattribute__(flat, "_rt").globals["torch"]


def patch_flat(flat, word: str = "fast"):
    """Replace scaled_dot_product_attention on the torch shim that `flat` uses."""
    global WORD
    if word not in TIER_WORDS:
        raise ValueError(f"dit_attn: invalid mode {word!r}, expected one of {TIER_WORDS}")
    WORD = word
    _STATE["selections"].clear()
    _STATE["rows"].clear()
    shim = shim_of(flat)
    aside = available(word=word)
    r = Router(type(shim).scaled_dot_product_attention, aside=aside)
    shim.__dict__["scaled_dot_product_attention"] = r
    STATS.update(installed=True, word=word, stepped_aside=aside)
    return r


def unpatch_flat(flat):
    shim = shim_of(flat)
    shim.__dict__.pop("scaled_dot_product_attention", None)
    STATS["installed"] = False


def report() -> Dict[str, Any]:
    return dict(unit=NAME, **{k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items()})
