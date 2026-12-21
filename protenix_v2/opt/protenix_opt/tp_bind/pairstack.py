"""Tensor-parallel Protenix pair blocks on opt_core's row-sharded pair-block driver.

Used by the Pairformer, MSA module, template embedder and confidence head. Each rank holds a slice
of pair rows.

The operations follow Protenix `protenix/model/triangular/triangular.py` inference branch,
`modules/transformer.py` AttentionPairBias.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

from opt_core.mem.rowpair import RowpairRefused
from opt_core.mem.rowpair import pairstack as core_pairstack
from opt_core.mem.rowpair import transition as core_transition
from opt_core.mem.rowpair.dist import Layout
from opt_core.mem.rowpair.triatt import TriAttFns
from opt_core.mem.rowpair.trimul import TriMulFns

__all__ = [
    "trimul_fns", "trimul_weights", "triatt_fns", "triatt_core", "stock_attention_core", "transition_fn", "apb_fn",
    "block_fns", "tp_pairformer_block", "tp_pairformer_stack", "tp_pair_stack_block", "ROUTE_ROWS", "ENV_TRIATT_ROWS",
    "DEFAULT_TRIATT_ROWS", "TP_TRIATT_CORE", "SMALL_Q", "ENV_OP_TIMERS",
]

ENV_TRIATT_ROWS = "ROWPAIR_TRIATT_ROWS"  # Rows per triangle-attention batch when no chunk_size is given.
DEFAULT_TRIATT_ROWS = 128
TP_TRIATT_CORE = "tier:big"
ENV_TRIATT_STAGE = "ROWPAIR_TRIATT_STAGE"
TRIATT_STAGE_DEFAULT = "once"  # Prepare the triangle bias once and reuse it across row batches.
# Inputs with at most 16 queries use plain PyTorch attention, as in protenix triangular layers.Attention.forward.
SMALL_Q = 16
ENV_OP_TIMERS = "PTX_TP_OP_TIMERS"  # Set to 1 to record per-op timings.
TAG = "protenix-opt"
_EXIT = {"armed": False}
SCHEDULE_CENSUS_PREFIXES = ("triatt_", "trimul_", "host_slab", "rank_threads", "transpose_")
ROUTE_ROWS = {
    "ptx_tp.pairformer": ("protenix_opt.tp_bind.pairstack", ("tp_pairformer_block", "tp_pairformer_stack")),
    "ptx_tp.msa": ("protenix_opt.tp_bind.pairstack", ("tp_pair_stack_block",)),
}


def trimul_fns(mod) -> TriMulFns:
    """Build TriMulFns for an outgoing or incoming TriangleMultiplicativeUpdate."""

    def proj(z_block, mask_block, is_a: bool):
        linear_g, linear_p = (mod.linear_a_g, mod.linear_a_p) if is_a else (mod.linear_b_g, mod.linear_b_p)
        pair = mod.layer_norm_in(z_block)
        p = linear_g(pair)
        p.sigmoid_()
        p *= linear_p(pair)
        p *= mask_block
        return p

    def out(x):
        return mod.linear_z(mod.layer_norm_out(x))

    def gate(z_block):
        g = mod.linear_g(mod.layer_norm_in(z_block))
        g.sigmoid_()
        return g

    fns = TriMulFns(proj, out, gate, C_h=int(mod.c_hidden))
    RF = _trimul_rows_provider()
    if RF is None:
        return fns
    return RF.fused_trimul_fns(
        trimul_weights(mod), fns, eps=float(getattr(mod.layer_norm_in, "eps", 1e-5)), cells=None, ledger=None
    )


def trimul_weights(mod) -> dict:
    return dict(
        ln_in_w=mod.layer_norm_in.weight,
        ln_in_b=mod.layer_norm_in.bias,
        w_ag=mod.linear_a_g.weight,
        w_ap=mod.linear_a_p.weight,
        w_bg=mod.linear_b_g.weight,
        w_bp=mod.linear_b_p.weight,
        ln_out_w=mod.layer_norm_out.weight,
        ln_out_b=mod.layer_norm_out.bias,
        w_o=mod.linear_z.weight,
        w_og=mod.linear_g.weight,
    )


def _trimul_rows_provider():
    """Return the fused TriMul kernel module, or None if ROWPAIR_TRIMUL_KERNELS=torch."""
    from opt_core.mem.rowpair import trimul_fused as RF

    word = (os.environ.get(RF.ENV_KERNELS) or "fpf_v4").strip().lower()
    if word not in RF.KERNEL_WORDS:
        raise RowpairRefused(
            f"tp_bind.pairstack: invalid value {RF.ENV_KERNELS}={word!r}, expected one of {' | '.join(RF.KERNEL_WORDS)}"
        )
    _arm_exit_lines()
    return None if word == "torch" else RF


def stock_attention_core(mha, kernel: str):
    """Return upstream's attention as a fallback for the row-sharded attention kernel.

    The cuequivariance and torch paths follow `layers.Attention.forward`'s dispatch. Expects unscaled q.
    """
    import math
    from protenix.model.triangular import layers as LY

    root = math.sqrt(mha.c_hidden)
    if kernel == "cuequivariance":

        def stock(q, k, v, biases):
            return LY.cuequivariance_triangular_attn(
                q[0], k[0], v[0], biases[1][0].float(), (biases[0][0] == 0).bool(), 1.0 / root
            ).reshape(q.shape)
    else:

        def stock(q, k, v, biases):
            return LY._attention(q[0] / root, k[0], v[0], [b[0] for b in biases]).reshape(q.shape)

    return stock


def triatt_core(mod, triangle_attention: str):
    from opt_core.mem.rowpair import triatt as RA

    _arm_exit_lines()
    return RA.attention_core(
        stock_attention_core(mod.mha, triangle_attention),
        kernel=TP_TRIATT_CORE,
        min_tokens=0,
        ledger=None,
        scale=None,
        layout="bnhsd",
        mask_from="bias0",
        tri_bias="bias1",
    )


def triatt_fns(mod, triangle_attention: str = "torch") -> TriAttFns:
    """Build TriAttFns for a Protenix TriangleAttention.

    The opt_core driver already passes rows of z^T for ending-node attention, so do not transpose here.
    """
    core = triatt_core(mod, triangle_attention)
    mha = mod.mha

    def attend(x_rows, mask_rows, tb_full, _rows):
        m = mask_rows if mask_rows is not None else x_rows.new_ones(x_rows.shape[:-1])
        mask_bias = (mod.inf * (m - 1))[..., :, None, None, :]  # [rows, 1, 1, N]
        triangle_bias = tb_full.permute(2, 0, 1).unsqueeze(-4)
        if int(x_rows.shape[-2]) <= SMALL_Q:
            return mha(
                q_x=x_rows, kv_x=x_rows, biases=[mask_bias, triangle_bias], triangle_attention=triangle_attention
            )
        # [rows, H, N, D] each. q is left unscaled because `core` scales it.
        q, k, v = mha._prep_qkv(x_rows, x_rows, apply_scale=False)
        o = core(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), [mask_bias.unsqueeze(0), triangle_bias.unsqueeze(0)])
        return mha._wrap_up(o.squeeze(0).transpose(-2, -3), x_rows)

    return TriAttFns(ln=mod.layer_norm, bias=mod.linear, attend=attend)


def _arm_exit_lines() -> None:
    """Register an exit hook that prints opt_core's kernel counters."""
    if _EXIT["armed"]:
        return
    _EXIT["armed"] = True
    import atexit

    def _emit():
        try:
            from opt_core.mem.rowpair import triatt as RA, trimul_fused as RF, evidence as EV

            sched = EV.schedule()
            words = " ".join(f"{k}={sched[k]}" for k in sorted(sched) if k.startswith(SCHEDULE_CENSUS_PREFIXES))
            os.write(
                2,
                (
                    RF.emit_line(TAG)
                    + "\n"
                    + RA.emit_core_line(TAG)
                    + "\n"
                    + f"[{TAG}] TP-PAIRSTACK schedule {words or 'none'}\n"
                ).encode(),
            )
        except Exception as e:
            os.write(
                2, f"[{TAG}] tp_bind.pairstack: kernel statistics unavailable ({type(e).__name__}: {e})\n".encode()
            )

    atexit.register(_emit)


def _timed(fns: "core_pairstack.PairBlockFns", timers: dict, mem: Optional[dict]) -> "core_pairstack.PairBlockFns":
    import time
    import torch

    def wrap(name, fn):
        if fn is None:
            return None

        def timed(*a, **k):
            torch.cuda.synchronize()
            t0 = time.time()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            timers[name] = timers.get(name, 0.0) + (time.time() - t0)
            if mem is not None:
                mem[name] = max(mem.get(name, 0), torch.cuda.max_memory_allocated())
            return out

        return timed

    return core_pairstack.PairBlockFns(
        trimul_out=wrap("tri_mul_out", fns.trimul_out),
        trimul_in=wrap("tri_mul_in", fns.trimul_in),
        triatt_start=wrap("tri_att_start", fns.triatt_start),
        triatt_end=wrap("tri_att_end", fns.triatt_end),
        transition=wrap("pair_transition", fns.transition),
        apb=wrap("attention_pair_bias", fns.apb),
        single_transition=wrap("single_transition", fns.single_transition),
    )


def transition_fn(mod) -> Callable:
    return lambda x_rows, _mask_u: mod(x_rows)


def apb_fn(apb) -> Callable:
    if getattr(apb, "has_s", False) or getattr(apb, "cross_attention_mode", False):
        raise RowpairRefused("tp_bind.apb: Pairformer single attention must have has_s=False and no cross attention")

    def attn(s_rows, s_full, z_rows):
        import math
        from protenix.model.modules.primitives import _attention

        att = apb.attention
        q_rows = apb.layernorm_a(s_rows)
        a = apb.layernorm_a(s_full)
        bias = apb.linear_nobias_z(apb.layernorm_z(z_rows)).permute(2, 0, 1)
        q = att.linear_q(q_rows)
        k = att.linear_k(a)
        v = att.linear_v(a)
        q = q.view(q.shape[:-1] + (att.num_heads, -1)).transpose(-2, -3) / math.sqrt(att.c_hidden)
        k = k.view(k.shape[:-1] + (att.num_heads, -1)).transpose(-2, -3)
        v = v.view(v.shape[:-1] + (att.num_heads, -1)).transpose(-2, -3)
        o = _attention(
            q=q,
            k=k,
            v=v,
            attn_bias=bias,
            use_efficient_implementation=att.use_efficient_implementation,
            inplace_safe=False,
        )
        return att._wrap_up(o.transpose(-2, -3), q_rows)

    def fn(s, z_shard, layout: Layout):
        return s + core_transition.apb_local_queries(attn, s, z_shard, layout, gather=True)

    return fn


def block_fns(
    block,
    *,
    triangle_attention: str = "torch",
    chunk: Optional[int] = None,
    stats: Optional[dict] = None,
    timers: Optional[dict] = None,
    mem: Optional[dict] = None,
) -> core_pairstack.PairBlockFns:
    """Bind one Protenix pair block's ops to opt_core's pair-block schedule."""
    from protenix_opt.tp import INPLACE_CHUNK

    if not (os.environ.get(ENV_TRIATT_STAGE) or "").strip():
        os.environ[ENV_TRIATT_STAGE] = TRIATT_STAGE_DEFAULT
    rows = int(chunk or os.environ.get(ENV_TRIATT_ROWS, "") or DEFAULT_TRIATT_ROWS)
    single = int(getattr(block, "c_s", 0) or 0) > 0
    fns = core_pairstack.bind(
        trimul_out=trimul_fns(block.tri_mul_out),
        trimul_in=trimul_fns(block.tri_mul_in),
        triatt_start=triatt_fns(block.tri_att_start, triangle_attention),
        triatt_end=triatt_fns(block.tri_att_end, triangle_attention),
        transition=transition_fn(block.pair_transition),
        chunk=rows,
        trimul_kw={"inplace_chunk": int(INPLACE_CHUNK)},
        apb=apb_fn(block.attention_pair_bias) if single else None,
        single_transition=(lambda s: s + block.single_transition(s)) if single else None,
        stats=stats,
    )
    if timers is not None and os.environ.get(ENV_OP_TIMERS, "") == "1":
        fns = _timed(fns, timers, mem)
    return fns


def _refusals(pair_mask, triangle_multiplicative: str, what: str) -> None:
    if pair_mask is not None:
        raise RowpairRefused(
            f"{what}: pair_mask must be None (Protenix pair stacks do not use a pair mask at inference)"
        )
    if triangle_multiplicative != "torch":
        raise RowpairRefused(
            f"{what}: triangle_multiplicative={triangle_multiplicative} is not supported with row-sharded triangle "
            "multiplication. Run with --trimul_kernel torch."
        )


def tp_pairformer_block(
    block,
    s,
    z_shard,
    layout: Layout,
    *,
    pair_mask=None,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = True,
    chunk_size: Optional[int] = None,
    shard_single_queries: bool = True,
    trimul_kwargs: Optional[dict] = None,
    triatt_kwargs: Optional[dict] = None,
    timers: Optional[dict] = None,
    mem: Optional[dict] = None,
    stats: Optional[dict] = None,
):
    """Run one PairformerBlock on this rank's pair rows.

    Unused arguments such as shard_single_queries are kept for signature compatibility.
    """
    _refusals(pair_mask, triangle_multiplicative, "tp_pairformer_block")
    z = z_shard if inplace_safe else z_shard.clone()
    fns = block_fns(block, triangle_attention=triangle_attention, chunk=chunk_size, stats=stats, timers=timers, mem=mem)
    z, s = core_pairstack.pair_block_(fns, z, None, layout, s=s, transition_mask=False)
    return s, z


def tp_pairformer_stack(
    stack,
    s,
    z_shard,
    layout: Layout,
    *,
    block_callback: Optional[Callable] = None,
    pair_mask=None,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = True,
    chunk_size: Optional[int] = None,
    stats: Optional[dict] = None,
    timers: Optional[dict] = None,
    mem: Optional[dict] = None,
    **_kw,
):
    """Run every block of a stack on this rank's rows."""
    _refusals(pair_mask, triangle_multiplicative, "tp_pairformer_stack")
    z = z_shard if inplace_safe else z_shard.clone()
    blocks = [
        block_fns(b, triangle_attention=triangle_attention, chunk=chunk_size, stats=stats, timers=timers, mem=mem)
        for b in stack.blocks
    ]
    z, s = core_pairstack.pair_stack_(
        blocks, z, None, layout, s=s, block_callback=block_callback, transition_mask=False
    )
    return s, z


def tp_pair_stack_block(
    block,
    z_shard,
    layout: Layout,
    *,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
    stats: Optional[dict] = None,
):
    """Run one pair block that has no single track."""
    _refusals(None, triangle_multiplicative, "tp_pair_stack_block")
    if int(getattr(block, "c_s", 0) or 0) != 0:
        raise RowpairRefused(
            "tp_pair_stack_block: the block has a single representation (c_s > 0). Use tp_pairformer_block instead."
        )
    z = z_shard if inplace_safe else z_shard.clone()
    fns = block_fns(block, triangle_attention=triangle_attention, chunk=chunk_size, stats=stats)
    z, _ = core_pairstack.pair_block_(fns, z, None, layout, s=None, transition_mask=False)
    return z
