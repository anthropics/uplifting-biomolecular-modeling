"""Row-sharded OpenFold3 pair stack built on the shared pair-block driver.

Wraps OpenFold3's PairBlock (latent/base_blocks.py:221-490), PairFormerBlock and PairFormerStack
(latent/pairformer.py:39-480), and AttentionPairBias (layers/attention_pair_bias.py:34-238) for the
driver, as callables that repeat OpenFold3's code. Triangle multiplication follows
TriangleMultiplicativeUpdate._inference_forward in triangular_multiplicative_update.py:724-1000.
Triangle attention follows `TriangleAttention.forward` (`triangular_attention.py:105-199`).

The driver works on row shards [R, N, C] with masks [R, N]. Outputs may differ slightly from upstream's.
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
"""Triangle-attention statistics for this process."""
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
    """Print the kernel counter lines to stderr once at exit.

    tp.py parses these lines, so keep their format.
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
    """Return the shard as [R, N, C] and a function that restores its leading dims."""
    z = z_loc[0] if isinstance(z_loc, list) else z_loc
    if isinstance(z_loc, list):
        z_loc.clear()  # Take ownership of a shard passed in a list.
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
    """Build the driver's triangle-multiplication callables for one OpenFold3 module."""
    from openfold3.core.model.layers.triangular_multiplicative_update import FusedTriangleMultiplicativeUpdate

    if isinstance(tmu, FusedTriangleMultiplicativeUpdate):
        raise PairstackRefused(
            "FusedTriangleMultiplicativeUpdate (fuse_projection_weights=true) is not supported with row sharding. "
            "The predict config uses the unfused module."
        )
    TriMulFns = C.fn("trimul", "TriMulFns")

    def proj(z_block, mask_block, is_a):
        # Return the result in z's dtype, which the ring exchange between ranks expects.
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


def triatt_fns(ta, use_high_precision: bool = False, transpose_bias: bool = False):
    """Build the driver's callables for one TriangleAttention module with starting=True.

    Set transpose_bias=True for PairBlock's tri_att_end, which runs on rows of z^T.
    """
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

    def bias(x_rows):  # Returns [rows, N, H].
        return ta.linear_z(x_rows)

    def attend(x_rows, mask_rows, tb_full, blk):
        mask_bias = (ta.inf * (mask_rows - 1))[..., :, None, None, :]  # [rows, 1, 1, N]
        tb = tb_full.movedim(-1, 0)  # [H, N, N]
        if transpose_bias:
            tb = tb.transpose(-1, -2)  # Swap the two token dims, as upstream does.
        tb = tb.unsqueeze(0)
        mha = ta.mha
        q, k, v = mha._prep_qkv(x_rows, x_rows)  # _prep_qkv scales q, so `dispatch` uses scale=1.0.
        TRIATT["calls"] += 1
        o = dispatch(q, k, v, [mask_bias, tb])
        del q, k, v
        return mha._wrap_up(o.transpose(-2, -3), x_rows)

    # Steps of `attend`, split out for the just-in-time triangle-bias path.
    # Keep them equivalent to `attend`, since `triatt_bias_policy` may choose either path.
    def proj(x_rows):
        return ta.mha._prep_qkv(x_rows, x_rows)

    def mask_bias_fn(m_rows):
        return (ta.inf * (m_rows - 1))[..., :, None, None, :]

    def wrap(o, x_rows):
        TRIATT["calls"] += 1
        return ta.mha._wrap_up(o.transpose(-2, -3), x_rows)

    try:
        return TriAttFns(
            ln,
            bias,
            attend,
            proj=proj,
            mask_bias=mask_bias_fn,
            wrap=wrap,
            core=dispatch,
            bias_transposed=bool(transpose_bias),
        )
    except TypeError:
        return TriAttFns(ln, bias, attend)


def transition_fn(pt):
    def fn(x_rows, mask_u_rows):
        return pt(x_rows, mask=mask_u_rows[..., 0], chunk_size=None)

    return fn


TRIATT_BIAS_AUTO_N = 23170
ENV_TRIATT_BIAS_KIT = "OF3TP_TRIATT_BIAS"
TRIATT_BIAS_LAST = [None]


def triatt_bias_policy(N: int) -> str:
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


def apb_rows(apb, a, z_shard, lay, mask=None, use_high_precision: bool = True):
    """Run the Pairformer's attention with pair bias for this rank's query rows.

    Follows AttentionPairBias.forward(a, z, mask, ...) in attention_pair_bias.py:34-209, as called
    from pairformer.py:192-201. Returns the replicated output [1, N, C].
    """
    apb_local_queries = C.fn("transition", "apb_local_queries")
    lever_rows = C.fn("triatt", "lever_rows")
    blocks4 = C.fn("triatt", "blocks4")
    attend_query_blocks = C.fn("triatt", "attend_query_blocks")
    core = _attention_core()
    a_ln = apb.layer_norm_a(a)
    R, N = int(lay.R), int(lay.N)
    rb = lever_rows("APB_ROWBLOCK") or R
    zb = None
    for i0, i1 in blocks4(R, rb):
        piece = apb.linear_z(apb.layer_norm_z(z_shard[i0:i1])).movedim(-1, 0)
        if zb is None:
            zb = piece.new_empty((1, int(piece.shape[0]), R, N))
        zb[0, :, i0:i1, :] = piece
        del piece
    mask_bias = None if mask is None else (apb.inf * (mask - 1))[..., None, None, :]
    qblock = lever_rows("APB_QBLOCK")

    def attn_fn(q_rows_unused, s_full, z_unused):
        q, k, v = apb.mha._prep_qkv(a_ln, a_ln)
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
    return o


def pair_block_fns(blk, chunk_size, *, s_track=None, stats=None, triatt_bias=None):
    bind = C.fn("pairstack", "bind")
    kw = dict(
        trimul_out=trimul_fns(blk.tri_mul_out),
        trimul_in=trimul_fns(blk.tri_mul_in),
        triatt_start=triatt_fns(blk.tri_att_start),
        triatt_end=triatt_fns(blk.tri_att_end, transpose_bias=True),  # Ending node, as in base_blocks.py:394-397.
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

    def apb(s, z_shard, lay):  # Follows pairformer.py:192-203.
        return add(
            s,
            apb_rows(pf.attn_pair_bias, s, z_shard, lay, mask=single_mask, use_high_precision=True),
            inplace=inplace_safe,
        )

    def single_transition(s):  # Follows pairformer.py:212 and runs on every rank.
        return add(s, pf.single_transition(s, mask=single_trans_mask, chunk_size=chunk_size), inplace=inplace_safe)

    return bind(
        trimul_out=trimul_fns(blk.tri_mul_out),
        trimul_in=trimul_fns(blk.tri_mul_in),
        triatt_start=triatt_fns(blk.tri_att_start),
        triatt_end=triatt_fns(blk.tri_att_end, transpose_bias=True),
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
    """Run PairBlock.forward on a row shard, updating the caller's tensor in place."""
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


def _between_blocks_of(stack, like):
    """Return the stack's cache-clearing hook to run between blocks, or None.

    Matches template_module.py:390-397 and pairformer.py:358-365.
    """
    if not getattr(stack, "clear_cache_between_blocks", False):
        return None
    from openfold3.core.utils.device_utils import empty_device_cache

    device = like.device
    return lambda i: empty_device_cache(device)


def pair_stack_rows(
    blocks,
    z_loc,
    pair_mask_loc,
    lay,
    chunk_size=None,
    inplace_safe=True,
    _mask_trans=True,
    _attn_chunk_size=None,
    stack=None,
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
        between_blocks=_between_blocks_of(stack, z) if stack is not None else None,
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
    """Run `PairFormerStack.forward` (`pairformer.py:407-480`) on a row shard.

    Returns (s, z_loc), with s replicated on every rank.
    """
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
    between = _between_blocks_of(stack, s)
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
