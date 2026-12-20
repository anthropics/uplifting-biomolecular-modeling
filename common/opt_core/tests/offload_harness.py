"""Synthetic pair stack and streamed versions of its ops for host offload tests."""

from __future__ import annotations

from typing import Callable, List, Tuple

import torch
from torch import nn

from synthetic_pair import PairTransition, TriangleAttention  # noqa: F401


class ScaleShift(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.gamma = nn.Parameter(torch.ones(c) * 1.5)
        self.beta = nn.Parameter(torch.zeros(c) + 0.25)

    def forward(self, z):
        return self.ln(z) * self.gamma + self.beta


class RowGate(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.lin = nn.Linear(c, c)

    def forward(self, z):
        return z * torch.sigmoid(self.lin(z.mean(dim=-2, keepdim=True)))


class ColGate(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.lin = nn.Linear(c, c)

    def forward(self, z):
        return z * torch.sigmoid(self.lin(z.mean(dim=-3, keepdim=True)))


class ParamBank(nn.Module):
    def __init__(self, c: int, bank_rows: int):
        super().__init__()
        self.lin = nn.Linear(c, c)
        self.bank = nn.Parameter(torch.randn(bank_rows, c) * 0.01)

    def forward(self, z):
        return z + self.lin(z) * self.bank[0]


class SynthStack(nn.Module):
    def __init__(
        self, c: int = 8, n: int = 1, c_hidden: int = 4, no_heads: int = 2, n_blocks: int = 2, bank_rows: int = 64
    ):
        super().__init__()
        self.c, self.no_heads = c, no_heads
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "trans": PairTransition(c, n),
                        "attn": TriangleAttention(c, c_hidden, no_heads, starting=True),
                        "row": RowGate(c),
                        "col": ColGate(c),
                        "ss": ScaleShift(c),
                    }
                )
            )
        self.head = ParamBank(c, bank_rows)


def attn_block_for(n: int, no_heads: int, transient_bytes: int = 1 << 30) -> int:
    """Return rows per attention block so fp32 logits [block, H, N, N] fit `transient_bytes`."""
    return max(1, min(32, transient_bytes // max(1, no_heads * n * n * 4)))


REASONS = {
    "transition": "GEMM-bearing (M = block*N vs N*N): declared measured",
    "tri_attn_start": (
        "LN + bias GEMM per row block (M = block*N) and the row attention against the resident bias: declared measured"
    ),
    "row_gate": (
        "mean over the whole non-streamed axis: an fp32 reduction whose order depends on the "
        "shape — band by construction"
    ),
    "col_gate": (
        "mean over the whole non-streamed axis: an fp32 reduction whose order depends on the "
        "shape — band by construction"
    ),
    "scale_shift": "LayerNorm over C + affine, GEMM-free: bitwise",
    "recycle_add": "elementwise add of a parked row block: bitwise",
    "head": "GEMM-bearing head (M = block*N): declared measured",
}


def stream_attn(m: TriangleAttention, park, src: str, dst: str, attn_block: int) -> None:
    zt = park.get(src)
    lead, n = zt.shape[:-3], zt.shape[-3]
    bias = torch.empty(*lead, n, n, m.no_heads, dtype=torch.float32, device=park.device)
    step = park.s.block
    for a in range(0, n, step):
        e = min(n, a + step)
        rows = zt.rows(a, e)
        bias[..., a:e, :, :] = m.bias_from_ln(m.ln(rows))
        del rows
    park.stream_blocks(
        lambda b, a, e: b + m.attend(m.ln(b), bias, None),
        src,
        "rows",
        block=attn_block,
        out=dst,
        exact="measured",
        reason=REASONS["tri_attn_start"],
    )
    del bias


def ops(stack: SynthStack, park, attn_block: int, block_index: int = 0) -> List[Tuple[str, str, Callable, Callable]]:
    blk = stack.blocks[block_index]
    zi = park.get("z_init")
    S = park.stream_blocks
    return [
        (
            "transition",
            "rows",
            lambda z: z + blk["trans"](z),
            lambda src, dst: S(
                lambda b, a, e: b + blk["trans"](b),
                src,
                "rows",
                out=dst,
                exact="measured",
                reason=REASONS["transition"],
            ),
        ),
        (
            "transition",
            "cols",
            lambda z: z + blk["trans"](z),
            lambda src, dst: S(
                lambda b, a, e: b + blk["trans"](b),
                src,
                "cols",
                out=dst,
                exact="measured",
                reason=REASONS["transition"],
            ),
        ),
        (
            "tri_attn_start",
            "rows",
            lambda z: z + blk["attn"](z, None, attn_block),
            lambda src, dst: stream_attn(blk["attn"], park, src, dst, attn_block),
        ),
        (
            "row_gate",
            "rows",
            lambda z: blk["row"](z),
            lambda src, dst: S(
                lambda b, a, e: blk["row"](b), src, "rows", out=dst, exact="band", reason=REASONS["row_gate"]
            ),
        ),
        (
            "col_gate",
            "cols",
            lambda z: blk["col"](z),
            lambda src, dst: S(
                lambda b, a, e: blk["col"](b), src, "cols", out=dst, exact="band", reason=REASONS["col_gate"]
            ),
        ),
        (
            "scale_shift",
            "rows",
            lambda z: blk["ss"](z),
            lambda src, dst: S(
                lambda b, a, e: blk["ss"](b), src, "rows", out=dst, exact="bitwise", reason=REASONS["scale_shift"]
            ),
        ),
        (
            "scale_shift",
            "cols",
            lambda z: blk["ss"](z),
            lambda src, dst: S(
                lambda b, a, e: blk["ss"](b), src, "cols", out=dst, exact="bitwise", reason=REASONS["scale_shift"]
            ),
        ),
        (
            "recycle_add",
            "rows",
            lambda z: z + zi.to_device(),
            lambda src, dst: S(
                lambda b, a, e: b + zi.rows(a, e), src, "rows", out=dst, exact="bitwise", reason=REASONS["recycle_add"]
            ),
        ),
        (
            "head",
            "rows",
            lambda z: stack.head(z),
            lambda src, dst: S(
                lambda b, a, e: stack.head(b), src, "rows", out=dst, exact="measured", reason=REASONS["head"]
            ),
        ),
    ]


TRUNK_ORDER = ("transition", "tri_attn_start", "row_gate", "col_gate", "scale_shift", "recycle_add")


@torch.no_grad()
def run_reference(stack: SynthStack, z, z_init, attn_block: int):
    for blk in stack.blocks:
        z = z + blk["trans"](z)
        z = z + blk["attn"](z, None, attn_block)
        z = blk["row"](z)
        z = blk["col"](z)
        z = blk["ss"](z)
        z = z + z_init
    return stack.head(z)


@torch.no_grad()
def run_offloaded(stack: SynthStack, park, attn_block: int) -> str:
    """Run the stack on host-offloaded `z` and `z_init` and return the offloaded output's name."""
    zt = park.get("z")
    head = park.park_module(stack.head, "head", hooks=False)
    park.park_like("tmp", zt.shape, zt.dtype)
    cur, other = "z", "tmp"
    for bi in range(len(stack.blocks)):
        forms = {(name, dim): streamed for name, dim, _, streamed in ops(stack, park, attn_block, bi)}
        for name in TRUNK_ORDER:
            dim = "cols" if name == "col_gate" else "rows"
            forms[(name, dim)](cur, other)
            cur, other = other, cur
    with head.resident():
        forms[("head", "rows")](cur, other)
    cur, other = other, cur
    return cur
