"""Exact-mode fused triangle attention.

Replaces the forward of TriangleAttentionStartingNode / TriangleAttentionEndingNode, following
triangle_update.py L314-399 / L425-515. Supported calls aim to match upstream bit for bit. Other
calls run the upstream forward.

The module's own LayerNorm, which `ln_bf16` may have patched, runs first on z, or on z^T for the
ending node. Its output goes to `opt_core.attn.pair_fused.tri_attn_block`. One prologue kernel
projects it to q, k, v, g and the pair bias with upstream's rounding. The GEMM outputs are bf16, and
the bias is then cast to fp32, exactly as in upstream's `cueq_tri_attn`.

Attention runs through `triangle_update.cueq_tri_attn`, which is looked up on each call. This is
either the cuEquivariance op or the exact kernel installed by `triattn_exact`, which matches that op
bit for bit on the calls it handles. The epilogue then computes `sigmoid(g) * o @ W_o^T` with
upstream's rounding points.
"""

import os
from typing import Optional

from . import Installed, kernel_error, rebind, trying
from . import pair_cells as PC
from . import triatt_block as FAST
from . import card_rows as CR

LEVER = "triatt_block_exact"
NAME = "LOCAL.atlasfold.triatt_block_exact"
TARGET = FAST.TARGET
CLASSES = FAST.CLASSES
LN = "stock"
MIN_TOKENS_ENV = "AFO_TRIATT_BLOCK_EXACT_MIN_TOKENS"
MIN_TOKENS = PC.MIN_TOKENS
PROVEN_CC = ((9, 0), (8, 0))  # GPUs where outputs match upstream bit for bit, within the row limits.
MAX_ROWS_ENV = "AFO_TRIATT_BLOCK_EXACT_MAX_ROWS"
MAX_ROWS = 1280 * 1280  # Default upper limit on B*N*N.
# (min_rows, max_rows, piece_rows) per compute capability. See card_rows.py.
CARD_ROWS = {(8, 0): (5857, 3 * CR.PIECE_ROWS_SM80, CR.PIECE_ROWS_SM80)}


def min_tokens() -> int:
    raw = (os.environ.get(MIN_TOKENS_ENV) or "").strip()
    try:
        v = int(raw) if raw else MIN_TOKENS
    except ValueError:
        v = MIN_TOKENS
    return max(v, 1)


def max_rows() -> int:
    raw = (os.environ.get(MAX_ROWS_ENV) or "").strip()
    try:
        return int(raw) if raw else MAX_ROWS
    except ValueError:
        return MAX_ROWS


def refusal(module, z, mask, kernel_backend: str, floor: int, cc, ceiling: int = MAX_ROWS) -> Optional[str]:
    """Return why this call falls back to the upstream forward, or None."""
    import torch

    if kernel_backend != "cuequiv":
        return "backend_torch"
    if module.training:
        return "training"
    if not torch.is_tensor(z):
        return "rank"
    if z.dtype != torch.bfloat16:
        return "dtype:" + str(z.dtype).replace("torch.", "")
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        return "rank"
    if int(module.channel) != PC.TRUNK_C or int(z.shape[-1]) != int(module.channel):
        return f"c:{int(z.shape[-1])}"
    if int(module.num_heads) != PC.TRUNK_H:
        return f"heads:{int(module.num_heads)}"
    N = int(z.shape[-2])
    if N < floor:
        return "below_min_tokens"
    rows = (int(z.shape[0]) if z.dim() == 4 else 1) * N * N
    if rows > ceiling:
        return "above_proven_rows"
    if not torch.is_tensor(mask) or mask.dim() != z.dim() - 1 or tuple(mask.shape[-2:]) != (N, N):
        return "mask-shape"
    if z.dim() == 4 and int(mask.shape[0]) not in (int(z.shape[0]), 1):
        return "mask-batch"
    if not z.is_cuda:
        return "cpu"
    if tuple(cc) not in PROVEN_CC:
        return f"arch:sm{cc[0]}{cc[1]}"
    return CR.outside(rows, CR.range_for(CARD_ROWS, cc))


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        tu = importlib.import_module(TARGET)
        import torch
        import opt_core
        from opt_core.attn import pair_fused as PF
        from opt_core.counters import Ledger
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"import:{type(e).__name__}:{str(e)[:80]}")
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"])
    PC.route(LEVER)
    cells = PC.verdict(LEVER)
    floor = min_tokens()
    ceiling = max_rows()
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)
    ledger = Ledger(
        NAME,
        impl=f"opt_core.attn.pair_fused.{PC.IMPL}:ln={LN}+core=stock_call@{opt_core.__version__}",
        origin="core",
        min_tokens=floor,
        expected=words,
    )
    PC.record(ledger, cells)
    for k in ("copies", "mask_copies", "feed_strided"):
        ledger.set(k, 0)
    ledger.set("proven_rows", ceiling)
    for k_, v_ in CR.facts(CR.range_for(CARD_ROWS, cc)).items():
        ledger.set(k_, v_)

    def core(q, k, v, bias, mask5, scale):
        """Look up `cueq_tri_attn` on each call, since the `triattn_exact` optimization may rebind it."""
        return tu.cueq_tri_attn(q, k, v, bias, mask5, scale)

    core.__qualname__ = f"cueq_tri_attn_core[atlasfold_opt:{LEVER}]"

    def make(cls_name: str, ending: bool, stock_forward):
        def forward(self, z, mask, kernel_backend: str = "torch"):
            why = refusal(self, z, mask, kernel_backend, floor, cc, ceiling)
            if why is not None:
                ledger.fallback(why)
                return stock_forward(self, z, mask, kernel_backend=kernel_backend)
            z4 = z if z.dim() == 4 else z.unsqueeze(0)
            if z4.stride(-1) != 1:  # The kernels need a unit channel stride.
                z4 = z4.contiguous()
                ledger.count("copies")
            m3 = mask if mask.dim() == 3 else mask.unsqueeze(0)
            if m3.shape[0] != z4.shape[0]:
                m3 = m3.expand(z4.shape[0], -1, -1)
            B, N = int(z4.shape[0]), int(z4.shape[-2])
            shape = f"{B}x{N}:{'end' if ending else 'start'}"
            word = err = None
            u = None
            try:
                trying(LEVER, z4.shape)
                x_ln = self.layernorm(z4.transpose(-2, -3) if ending else z4)
                if x_ln.dtype != torch.bfloat16:
                    raise PF.Unsupported("x_ln:" + str(x_ln.dtype).replace("torch.", ""))
                if not x_ln.is_contiguous():
                    x_ln = x_ln.contiguous()
                    ledger.count("copies")
                km = FAST.key_mask(m3, ending, ledger)
                u = PF.tri_attn_block(
                    z4, FAST.weights(self), km, ending=ending, residual=False, impl=PC.IMPL, core=core, ln=LN, x_ln=x_ln
                )
            except PF.Unsupported as e:
                word = e.reason
            except Exception as e:  # noqa: BLE001
                err = kernel_error(LEVER, e)
            if word is not None or err is not None:
                if word is not None:
                    ledger.fallback(word)
                else:
                    ledger.error(err)
                return stock_forward(self, z, mask, kernel_backend=kernel_backend)
            ledger.serve(shape)
            if ending:
                ledger.count("feed_strided")
            return u if z.dim() == 4 else u[0]

        forward.__qualname__ = f"{cls_name}.forward[atlasfold_opt:{LEVER}]"
        return forward

    for cls_name, ending in CLASSES:
        cls = getattr(tu, cls_name)
        stock = cls.forward
        rebind(cls, "forward", make(cls_name, ending, stock), stock)
    return Installed(
        LEVER,
        True,
        lines=[lambda: (PC.set_piece_words(ledger, PF), ledger.line(tag))[1]],
        gates=[PC.gate_for(ledger, words)],
        facts={
            "impl": ledger.impl,
            "min_tokens": floor,
            "classes": [c for c, _ in CLASSES],
            "ledger": ledger,
            "ln": LN,
            "cc": cc,
            **{k: cells[k] for k in ("served", "cells", "cell_rows", "settings", "reason")},
        },
    )
