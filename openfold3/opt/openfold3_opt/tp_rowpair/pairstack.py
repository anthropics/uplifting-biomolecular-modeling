"""Row-sharded OpenFold3 pair stack for the opt_core pair-block driver.

Adapts OpenFold3's PairBlock from latent/base_blocks.py:221-490, PairFormerBlock and PairFormerStack
from latent/pairformer.py:39-480, and AttentionPairBias from layers/attention_pair_bias.py:34-238.

The callables passed to the driver repeat OpenFold3's code. Triangle multiplication uses
`TriMulFns(proj, out, gate, C_h)` from `TriangleMultiplicativeUpdate._inference_forward`
(`triangular_multiplicative_update.py:724-1088`). Triangle attention uses
`TriAttFns(ln, bias, attend)` from `TriangleAttention.forward` (`triangular_attention.py:105-180`).

The triangle kernels' outputs are not bit-identical to upstream's.
"""

from __future__ import annotations

import atexit
import inspect
import os
import sys

import torch
from openfold3.core.utils.tensor_utils import add

from . import core as C
from . import env as _env


class PairstackRefused(RuntimeError):
    pass


KERNEL_FLAGS = ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma")


PAIR_STREAM = True
REUSE_Z_STORAGE = True
TRIATT_KERNEL = _env.KERNEL_WORDS["triatt"]
_TRIATT_WORD_RESOLVED = [None]
TRIMUL_KERNELS = _env.KERNEL_WORDS["trimul"]


def pair_stream() -> bool:
    return PAIR_STREAM


def reuse_z_storage() -> bool:
    return REUSE_Z_STORAGE


def triatt_kernel() -> str:
    """Return the triangle-attention kernel name for this GPU, resolved once."""
    global TRIATT_KERNEL
    if _TRIATT_WORD_RESOLVED[0] is None:
        cc = None
        try:
            if torch.cuda.is_available():
                cc = tuple(torch.cuda.get_device_capability())
        except Exception:  # noqa: BLE001
            cc = None
        _TRIATT_WORD_RESOLVED[0] = _env.triatt_word(cc)
        TRIATT_KERNEL = _TRIATT_WORD_RESOLVED[0]
    return TRIATT_KERNEL


def trimul_kernels() -> str:
    return TRIMUL_KERNELS


TRIATT = {"kernel": None, "bound": 0, "calls": 0}
TRIMUL = {"kernels": None, "bound": 0}


def triatt_census() -> dict:
    c = dict(TRIATT, served=0, fallback=0, fallback_by={}, impl=None)
    if TRIATT["kernel"] not in (None, "torch"):
        d = C.fn("triatt", "describe_core")()
        c.update(
            served=int(d.get("core_served") or 0),
            fallback=int(d.get("core_fallback") or 0),
            fallback_by=dict(d.get("fallback_by") or {}),
            impl=d.get("impl"),
        )
    return c


def trimul_census() -> dict:
    c = dict(TRIMUL, served=0, fallback=0, fallback_by={}, cells=None, k1_impl=None, impl=None)
    if TRIMUL["kernels"] == "fpf_v4":
        d = C.fn("trimul_fused", "describe")()
        facts = d.get("facts") or {}
        c.update(
            served=int(d.get("served") or 0),
            fallback=int(d.get("fallback") or 0),
            fallback_by=dict(d.get("fallback_by") or {}),
            cells=facts.get("cells"),
            k1_impl=facts.get("k1_impl"),
            impl=d.get("impl"),
            k1_launches=d.get("k1_launches"),
            k3_launches=d.get("k3_launches"),
        )
    c["ablock_words"] = C.fn("trimul", "describe_ablock")()["words"]
    return c


def _fb(d: dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted((d or {}).items())) or "none"


def triatt_census_line() -> str:
    c = triatt_census()
    return (
        f"TRIATT kernel={c['kernel']} bound={c['bound']} calls={c['calls']} served={c['served']} "
        f"fallback={c['fallback']} fallback_by={_fb(c['fallback_by'])}"
    )


def trimul_census_line() -> str:
    c = trimul_census()
    return (
        f"TRIMUL kernels={c['kernels']} bound={c['bound']} served={c['served']} fallback={c['fallback']} "
        f"fallback_by={_fb(c['fallback_by'])} cells={c['cells']} k1_impl={c['k1_impl']} {c['ablock_words']}"
    )


_EXIT_LINE = {"registered": False}


def _emit_exit_lines() -> None:
    """Write kernel statistics to stderr at exit.

    tp.py parses these lines, so keep their format unchanged.
    """
    try:
        if TRIATT["kernel"] not in (None, "torch"):
            sys.stderr.write(f"[tp_rowpair] {triatt_census_line()}\n")
            C.fn("triatt", "emit_core_line")("tp_rowpair")
        if TRIMUL["kernels"] == "fpf_v4":
            sys.stderr.write(f"[tp_rowpair] {trimul_census_line()}\n")
            C.fn("trimul_fused", "emit_line")("tp_rowpair")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _register_exit_lines() -> None:
    if not _EXIT_LINE["registered"]:
        _EXIT_LINE["registered"] = True
        atexit.register(_emit_exit_lines)


def refuse_kernel_flags(where: str, **flags) -> None:
    on = [k for k in KERNEL_FLAGS if flags.get(k)]
    if on:
        raise PairstackRefused(
            f"{where}: row sharding does not support {', '.join(on)} (the multi-GPU launcher's yaml disables these "
            "kernels)"
        )


def _attention_core():
    from openfold3.core.model.primitives import attention as _attn_mod

    return _attn_mod._attention


def _stock_inplace_chunk_size(module) -> int:
    try:
        return int(inspect.signature(type(module).forward).parameters["_inplace_chunk_size"].default)
    except Exception:  # noqa: BLE001
        return 256


def _squeeze_shard(z_loc):
    """Return an [R, N, C] view of the shard and a function to restore its shape."""
    z = z_loc[0] if isinstance(z_loc, list) else z_loc
    if isinstance(z_loc, list):
        z_loc.clear()  # The caller hands over ownership of the shard.
    lead = z.dim() - 3
    if lead < 0 or any(int(d) != 1 for d in z.shape[:lead]):
        raise PairstackRefused(
            f"pair shard {tuple(z.shape)}: tp mode supports only batch size 1 ([1, R, N, C] or [R, N, C])"
        )
    view = z.reshape(z.shape[lead:]) if lead else z
    return view, (lambda out: out.reshape((1,) * lead + tuple(out.shape)) if lead else out)


def _squeeze_mask(mask_loc):
    if mask_loc is None:
        return None
    m = mask_loc
    while m.dim() > 2:
        if int(m.shape[0]) != 1:
            raise PairstackRefused(f"pair mask shard {tuple(mask_loc.shape)}: expected batch size 1")
        m = m[0]
    return m


def trimul_fns(tmu):
    """Build TriMulFns from an unfused triangle multiplication module."""
    from openfold3.core.model.layers.triangular_multiplicative_update import FusedTriangleMultiplicativeUpdate

    if isinstance(tmu, FusedTriangleMultiplicativeUpdate):
        raise PairstackRefused(
            "FusedTriangleMultiplicativeUpdate (fuse_projection_weights=true) is not supported with row sharding. "
            "The predict config uses the unfused module."
        )
    TriMulFns = C.fn("trimul", "TriMulFns")

    def proj(z_block, mask_block, is_a):  # The driver requires the result to have z's dtype.
        linear_g, linear_p = (tmu.linear_a_g, tmu.linear_a_p) if is_a else (tmu.linear_b_g, tmu.linear_b_p)
        x = tmu.layer_norm_in(z_block)
        p = linear_g(x)
        p.sigmoid_()
        p *= linear_p(x)
        p *= mask_block
        return p.to(z_block.dtype)

    def out(x):
        return tmu.linear_z(tmu.layer_norm_out(x)).to(x.dtype)

    def gate(z_block):
        g = tmu.linear_g(tmu.layer_norm_in(z_block))
        g.sigmoid_()
        return g.to(z_block.dtype)

    stock = TriMulFns(proj, out, gate, int(tmu.linear_a_p.out_features))
    TRIMUL["kernels"] = trimul_kernels()
    TRIMUL["bound"] += 1
    from ..cells.pairfused import trimul_weights

    eps = float(getattr(tmu.layer_norm_in, "eps", 1e-5))
    if float(getattr(tmu.layer_norm_out, "eps", eps)) != eps:
        raise PairstackRefused(
            f"tp_trimul ({TRIMUL_KERNELS}): layer_norm_in.eps {eps} != layer_norm_out.eps {tmu.layer_norm_out.eps}. "
            "The fused kernel requires one eps value."
        )
    _register_exit_lines()
    return C.fn("trimul_fused", "fused_trimul_fns")(trimul_weights(tmu), stock, eps=eps)


def triatt_fns(ta, use_high_precision: bool = False):
    """Build TriAttFns from a starting-node TriangleAttention module."""
    if not bool(getattr(ta, "starting", True)):
        raise PairstackRefused("TriangleAttention(starting=False) is not supported with row sharding.")
    TriAttFns = C.fn("triatt", "TriAttFns")
    lever_rows = C.fn("triatt", "lever_rows")
    kernel = triatt_kernel()
    TRIATT["kernel"] = kernel
    TRIATT["bound"] += 1
    core = _attention_core()
    from opt_core.mem.rowpair import RowpairRefused

    try:
        dispatch = C.fn("triatt", "attention_core")(
            lambda q_, k_, v_, b: core(q_, k_, v_, b, use_high_precision=use_high_precision),
            kernel=kernel,
            scale=1.0,
            layout="bnhsd",
            mask_from="bias0",
            tri_bias="bias1",
            stock_qblock=lever_rows("TRIATT_QBLOCK"),
        )
    except RowpairRefused as e:
        raise PairstackRefused(f"tp_triatt ({kernel}): {e}") from None
    _register_exit_lines()

    def ln(z_rows):
        return ta.layer_norm(z_rows)

    def bias(x_rows):
        return ta.linear_z(x_rows)

    def attend(x_rows, mask_rows, tb_full, blk):
        mask_bias = (ta.inf * (mask_rows - 1))[..., :, None, None, :]  # [rows, 1, 1, N]
        tb = tb_full.movedim(-1, 0).unsqueeze(0)  # [1, H, N, N]
        mha = ta.mha
        q, k, v = mha._prep_qkv(x_rows, x_rows)  # [rows, H, N, d]. q is already scaled, so `dispatch` uses scale=1.0.
        TRIATT["calls"] += 1
        o = dispatch(q, k, v, [mask_bias, tb])
        del q, k, v
        return mha._wrap_up(o.transpose(-2, -3), x_rows)

    # Steps of `attend`, used when `triatt_bias_policy` returns `jit`. Keep them equivalent to `attend`.
    def proj(x_rows):
        return ta.mha._prep_qkv(x_rows, x_rows)

    def mask_bias_fn(m_rows):
        return (ta.inf * (m_rows - 1))[..., :, None, None, :]

    def wrap(o, x_rows):
        TRIATT["calls"] += 1
        return ta.mha._wrap_up(o.transpose(-2, -3), x_rows)

    try:
        # `bias_transposed` is False because OpenFold3 0.4.1 does not transpose the ending node's bias.
        return TriAttFns(
            ln, bias, attend, proj=proj, mask_bias=mask_bias_fn, wrap=wrap, core=dispatch, bias_transposed=False
        )
    except TypeError:
        return TriAttFns(ln, bias, attend)


def transition_fn(pt):
    def fn(x_rows, mask_u_rows):
        return pt(x_rows, mask=mask_u_rows[..., 0], chunk_size=None)

    return fn


TRIATT_BIAS_AUTO_N = 23170  # Largest token count for which the triangle bias fits int32 indexing.
ENV_TRIATT_BIAS_KIT = "OF3TP_TRIATT_BIAS"
TRIATT_BIAS_LAST = [None]


def triatt_bias_policy(N: int) -> str:
    """Return `gather` to replicate the triangle bias, or `jit` to keep it sharded."""
    w = os.environ.get(ENV_TRIATT_BIAS_KIT, "auto").strip().lower() or "auto"
    if w not in ("auto", "gather", "jit"):
        raise PairstackRefused(f"invalid {ENV_TRIATT_BIAS_KIT}={w!r}, expected one of auto | gather | jit")
    word = ("jit" if int(N) > TRIATT_BIAS_AUTO_N else "gather") if w == "auto" else w
    if TRIATT_BIAS_LAST[0] != (word, int(N)):
        TRIATT_BIAS_LAST[0] = (word, int(N))
        try:
            C.fn("evidence", "record_schedule")(triatt_bias_policy=f"{w}:{word}@N{int(N)}")
        except Exception:  # noqa: BLE001
            pass
    return word


def apb_rows(apb, a, z_shard, lay, s=None, mask=None, use_high_precision: bool = False):
    """Run AttentionPairBias with this rank's rows as queries.

    Returns the output [1, N, C], replicated on every rank.
    """
    apb_local_queries = C.fn("transition", "apb_local_queries")
    lever_rows = C.fn("triatt", "lever_rows")
    blocks4 = C.fn("triatt", "blocks4")
    attend_query_blocks = C.fn("triatt", "attend_query_blocks")
    core = _attention_core()
    a_ln = apb.layer_norm_a(a, s) if apb.use_ada_layer_norm else apb.layer_norm_a(a)
    R, N = int(lay.R), int(lay.N)
    rb = lever_rows("APB_ROWBLOCK") or R
    zb = None  # Pair bias [1, H, R, N].
    for i0, i1 in blocks4(R, rb):
        piece = apb.linear_z(apb.layer_norm_z(z_shard[i0:i1])).movedim(-1, 0)
        if zb is None:
            zb = piece.new_empty((1, int(piece.shape[0]), R, N))
        zb[0, :, i0:i1, :] = piece
        del piece
    mask_bias = None if mask is None else (apb.inf * (mask - 1))[..., None, None, :]
    qblock = lever_rows("APB_QBLOCK")

    def attn_fn(q_rows_unused, s_full, z_unused):
        q, k, v = apb.mha._prep_qkv(a_ln, a_ln)  # Project all N tokens as upstream does, then slice q to local rows.
        q_loc = q[..., lay.r0 : lay.r1, :]
        biases = [b for b in (mask_bias, zb) if b is not None]
        o_loc = attend_query_blocks(
            lambda q_, k_, v_, b: core(q_, k_, v_, b, use_high_precision=use_high_precision),
            q_loc,
            k,
            v,
            biases,
            qblock,
        )
        del q, k, v, q_loc
        o_loc = o_loc.transpose(-2, -3)
        return o_loc.reshape(tuple(o_loc.shape[:-2]) + (-1,)).contiguous()

    o = apb_local_queries(attn_fn, a_ln, z_shard, lay, gather=True)
    H = int(zb.shape[1])
    o = o.reshape(tuple(o.shape[:-1]) + (H, -1))
    o = apb.mha._wrap_up(o, a_ln)
    if apb.use_ada_layer_norm:
        o = apb.sigmoid(apb.linear_ada_out(s)) * o
    return o


def pair_block_fns(blk, chunk_size, *, s_track=None, stats=None, triatt_bias=None):
    """Bind a PairBlock or TemplatePairBlock into the driver's PairBlockFns."""
    bind = C.fn("pairstack", "bind")
    kw = dict(
        trimul_out=trimul_fns(blk.tri_mul_out),
        trimul_in=trimul_fns(blk.tri_mul_in),
        triatt_start=triatt_fns(blk.tri_att_start),
        triatt_end=triatt_fns(blk.tri_att_end),
        transition=transition_fn(blk.pair_transition),
        chunk=int(chunk_size),
        stream=pair_stream(),
        trimul_kw=dict(inplace_chunk=_stock_inplace_chunk_size(blk.tri_mul_out)),
        stats=stats,
    )
    if triatt_bias is not None:
        kw["triatt_bias"] = triatt_bias
    if not bool(getattr(blk, "tri_mul_first", True)):
        raise PairstackRefused("PairBlock(tri_mul_first=False) is not supported with row sharding.")
    return bind(**kw)


def pairformer_block_fns(pf, chunk_size, single_mask, inplace_safe=True, stats=None, triatt_bias=None):
    bind = C.fn("pairstack", "bind")
    blk = pf.pair_stack
    single_trans_mask = single_mask

    def apb(s, z_shard, lay):
        return add(s, apb_rows(pf.attn_pair_bias, s, z_shard, lay, s=None, mask=single_mask), inplace=inplace_safe)

    def single_transition(s):
        return add(s, pf.single_transition(s, mask=single_trans_mask, chunk_size=chunk_size), inplace=inplace_safe)

    return bind(
        trimul_out=trimul_fns(blk.tri_mul_out),
        trimul_in=trimul_fns(blk.tri_mul_in),
        triatt_start=triatt_fns(blk.tri_att_start),
        triatt_end=triatt_fns(blk.tri_att_end),
        transition=transition_fn(blk.pair_transition),
        chunk=int(chunk_size),
        apb=apb,
        single_transition=single_transition,
        trimul_kw=dict(inplace_chunk=_stock_inplace_chunk_size(blk.tri_mul_out)),
        stats=stats,
        **({} if triatt_bias is None else dict(triatt_bias=triatt_bias)),
    )


def pair_block_rows(
    blk, z_loc, pair_mask_loc, lay, chunk_size=None, inplace_safe=True, _mask_trans=True, _attn_chunk_size=None, **flags
):
    """Run PairBlock.forward on this rank's row shard."""
    refuse_kernel_flags("PairBlock", **flags)
    if not inplace_safe:
        raise PairstackRefused("PairBlock on row shards supports only inference (inplace_safe=True)")
    z, rewrap = _squeeze_shard(z_loc)
    chunk = int(_attn_chunk_size or chunk_size or lay.R)
    z, _ = C.fn("pairstack", "pair_block_")(
        pair_block_fns(blk, chunk, triatt_bias=triatt_bias_policy(lay.N)),
        z,
        _squeeze_mask(pair_mask_loc),
        lay,
        transition_mask=bool(_mask_trans),
        reuse_storage=reuse_z_storage(),
    )
    return rewrap(z)


def pair_stack_rows(
    blocks,
    z_loc,
    pair_mask_loc,
    lay,
    chunk_size=None,
    inplace_safe=True,
    _mask_trans=True,
    _attn_chunk_size=None,
    **flags,
):
    refuse_kernel_flags("PairStack", **flags)
    z, rewrap = _squeeze_shard(z_loc)
    chunk = int(_attn_chunk_size or chunk_size or lay.R)
    z, _ = C.fn("pairstack", "pair_stack_")(
        [pair_block_fns(b, chunk, triatt_bias=triatt_bias_policy(lay.N)) for b in blocks],
        z,
        _squeeze_mask(pair_mask_loc),
        lay,
        transition_mask=bool(_mask_trans),
        reuse_storage=reuse_z_storage(),
    )
    return rewrap(z)


def pairformer_stack_rows(
    stack,
    s,
    z_loc,
    single_mask,
    pair_mask_loc,
    lay,
    chunk_size=None,
    inplace_safe=True,
    _mask_trans=True,
    _attn_chunk_size=None,
    block_callback=None,
    **flags,
):
    """Run PairFormerStack.forward on this rank's row shard and return (s, z)."""
    refuse_kernel_flags("PairFormerStack", **flags)
    if getattr(stack, "chunk_size_tuner", None) is not None and chunk_size is not None:
        raise PairstackRefused(
            "PairFormerStack.tune_chunk_size=true is not supported in tp mode. Set tune_chunk_size=false for all "
            "five stacks in the runner yaml."
        )
    if torch.is_grad_enabled() and getattr(stack, "blocks_per_ckpt", None) is not None:
        raise PairstackRefused("PairFormerStack activation checkpointing is not supported in tp mode (inference only)")
    z, rewrap = _squeeze_shard(z_loc)
    chunk = int(_attn_chunk_size or chunk_size or lay.R)
    fns = [
        pairformer_block_fns(b, chunk, single_mask, inplace_safe=inplace_safe, triatt_bias=triatt_bias_policy(lay.N))
        for b in stack.blocks
    ]
    between = (
        (lambda i: torch.cuda.empty_cache())
        if getattr(stack, "clear_cache_between_blocks", False) and torch.cuda.is_available()
        else None
    )
    z, s = C.fn("pairstack", "pair_stack_")(
        fns,
        z,
        _squeeze_mask(pair_mask_loc),
        lay,
        s=s,
        block_callback=block_callback,
        between_blocks=between,
        transition_mask=bool(_mask_trans),
        reuse_storage=reuse_z_storage(),
    )
    return s, rewrap(z)
