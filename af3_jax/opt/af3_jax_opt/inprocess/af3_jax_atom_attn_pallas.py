"""Fused windowed attention for AlphaFold 3 atom cross-attention, in Pallas on Triton.

Forward only. Computes the attention step as in alphafold3/model/network/diffusion_transformer.py
`cross_attention`, between the projections and the gate. Output is not bitwise identical to
upstream's. With `skip`, fully padded query subsets produce zeros, which are masked out later.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

F32, BF16 = jnp.float32, jnp.bfloat16
_CP = getattr(plgpu, "CompilerParams", None) or getattr(plgpu, "TritonCompilerParams")
DEFAULT_CFG = dict(layout="hgrid", qk_prec="f32", skip=True, num_warps=2, num_stages=2)
# Tile sizes must be powers of two, as Triton dot products require.
SUPPORTED = dict(n_queries=(16, 32, 64), n_keys=(32, 64, 128, 256), head_dim=(16, 32, 64, 128))


def eligible(q_shape, k_shape, v_shape, pair_logits_shape) -> str:
    """Return '' if the kernel supports these shapes, else the reason."""
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return f"rank(q{len(q_shape)},k{len(k_shape)},v{len(v_shape)})!=4"
    S, Q, H, D = q_shape
    _, K, Hk, Dk = k_shape
    _, Kv, Hv, Dv = v_shape
    if (Hk, Dk) != (H, D) or (Kv, Hv) != (K, H) or k_shape[0] != S or v_shape[0] != S:
        return "head/shape_mismatch"
    if (
        Q not in SUPPORTED["n_queries"]
        or K not in SUPPORTED["n_keys"]
        or D not in SUPPORTED["head_dim"]
        or Dv not in SUPPORTED["head_dim"]
    ):
        return f"tile(q{Q},k{K},d{D},dv{Dv})"
    if pair_logits_shape is None or tuple(pair_logits_shape) != (S, H, Q, K):
        return f"pair_logits{tuple(pair_logits_shape) if pair_logits_shape is not None else None}"
    return ""


def _atom_kernel(mq_ref, mk_ref, q_ref, k_ref, v_ref, b_ref, o_ref, *, n_head, scale, qk_prec, skip):
    mq = mq_ref[...]

    def compute():
        mk = mk_ref[...]
        # Upstream's mask term, nonzero only where query and key are both padding.
        mb = 1e9 * (mq - 1.0)[:, None] * (mk - 1.0)[None, :]
        for h in range(n_head):
            qh = q_ref[:, h, :]
            kh = k_ref[:, h, :]
            vh = v_ref[:, h, :]
            if qk_prec == "bf16":
                s = jnp.dot((qh.astype(F32) * scale).astype(BF16), kh.astype(BF16).T, preferred_element_type=F32)
            elif qk_prec == "f32hi":
                s = jnp.dot(
                    qh.astype(F32) * scale,
                    kh.astype(F32).T,
                    preferred_element_type=F32,
                    precision=jax.lax.Precision.HIGHEST,
                )
            else:
                s = jnp.dot(qh.astype(F32) * scale, kh.astype(F32).T, preferred_element_type=F32)
            s = s + mb + b_ref[h].astype(F32)
            m = jnp.max(s, axis=1)
            p = jnp.exp(s - m[:, None])
            l = jnp.sum(p, axis=1)
            w = (p / l[:, None]).astype(vh.dtype)  # Cast weights to the activation dtype, as upstream does.
            oh = jnp.dot(w, vh, preferred_element_type=F32)
            o_ref[:, h, :] = oh.astype(o_ref.dtype)

    if skip:
        live = jnp.max(mq) > 0.0
        pl.when(live)(compute)

        @pl.when(jnp.logical_not(live))
        def _():
            o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
    else:
        compute()


def atom_attn(q, k, v, mask_q, mask_k, pair_logits, *, scale=None, layout=None, **kw):
    """Run atom attention with the configured layout."""
    lay = layout or DEFAULT_CFG["layout"]
    return (atom_attn_pallas_hgrid if lay == "hgrid" else atom_attn_pallas)(
        q, k, v, mask_q, mask_k, pair_logits, scale=scale, **kw
    )


def atom_attn_pallas(
    q, k, v, mask_q, mask_k, pair_logits, *, scale=None, qk_prec=None, skip=None, num_warps=None, num_stages=None
):
    """Compute atom attention with one program per query subset, looping over heads.

    q [S, Q, H, D], k [S, K, H, D], v [S, K, H, Dv], pair_logits [S, H, Q, K].
    Returns [S, Q, H*Dv].
    """
    cfg = dict(DEFAULT_CFG)
    cfg.update(
        {
            k_: v_
            for k_, v_ in dict(qk_prec=qk_prec, skip=skip, num_warps=num_warps, num_stages=num_stages).items()
            if v_ is not None
        }
    )
    S, nq, nh, d = q.shape
    nk = k.shape[-3]
    dv = v.shape[-1]
    scale = float(d) ** -0.5 if scale is None else float(scale)
    kern = functools.partial(_atom_kernel, n_head=nh, scale=scale, qk_prec=cfg["qk_prec"], skip=bool(cfg["skip"]))
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((S, nq, nh, dv), q.dtype),
        grid=(S,),
        in_specs=[
            pl.BlockSpec((None, nq), lambda s: (s, 0)),
            pl.BlockSpec((None, nk), lambda s: (s, 0)),
            pl.BlockSpec((None, nq, nh, d), lambda s: (s, 0, 0, 0)),
            pl.BlockSpec((None, nk, nh, d), lambda s: (s, 0, 0, 0)),
            pl.BlockSpec((None, nk, nh, dv), lambda s: (s, 0, 0, 0)),
            pl.BlockSpec((None, nh, nq, nk), lambda s: (s, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, nq, nh, dv), lambda s: (s, 0, 0, 0)),
        compiler_params=_CP(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"])),
        name=f"af3_jax_atom_attn_q{nq}k{nk}h{nh}d{d}",
    )(mask_q.astype(F32), mask_k.astype(F32), q, k, v.astype(q.dtype), pair_logits)
    return jnp.reshape(out, (S, nq, nh * dv))


def _atom_kernel_h(mq_ref, mk_ref, q_ref, k_ref, v_ref, b_ref, o_ref, *, scale, qk_prec, skip):
    mq = mq_ref[...]

    def compute():
        mk = mk_ref[...]
        mb = 1e9 * (mq - 1.0)[:, None] * (mk - 1.0)[None, :]
        qh = q_ref[...]
        kh = k_ref[...]
        vh = v_ref[...]
        if qk_prec == "bf16":
            sc = jnp.dot((qh.astype(F32) * scale).astype(BF16), kh.astype(BF16).T, preferred_element_type=F32)
        elif qk_prec == "f32hi":
            sc = jnp.dot(
                qh.astype(F32) * scale,
                kh.astype(F32).T,
                preferred_element_type=F32,
                precision=jax.lax.Precision.HIGHEST,
            )
        else:
            sc = jnp.dot(qh.astype(F32) * scale, kh.astype(F32).T, preferred_element_type=F32)
        sc = sc + mb + b_ref[...].astype(F32)
        m = jnp.max(sc, axis=1)
        p = jnp.exp(sc - m[:, None])
        l = jnp.sum(p, axis=1)
        w = (p / l[:, None]).astype(vh.dtype)
        o_ref[...] = jnp.dot(w, vh, preferred_element_type=F32).astype(o_ref.dtype)

    if skip:
        live = jnp.max(mq) > 0.0
        pl.when(live)(compute)

        @pl.when(jnp.logical_not(live))
        def _():
            o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)
    else:
        compute()


def atom_attn_pallas_hgrid(
    q, k, v, mask_q, mask_k, pair_logits, *, scale=None, qk_prec=None, skip=None, num_warps=None, num_stages=None
):
    """Like atom_attn_pallas, with one program per (query subset, head)."""
    cfg = dict(DEFAULT_CFG)
    cfg.update(
        {
            k_: v_
            for k_, v_ in dict(qk_prec=qk_prec, skip=skip, num_warps=num_warps, num_stages=num_stages).items()
            if v_ is not None
        }
    )
    S, nq, nh, d = q.shape
    nk = k.shape[-3]
    dv = v.shape[-1]
    scale = float(d) ** -0.5 if scale is None else float(scale)
    kern = functools.partial(_atom_kernel_h, scale=scale, qk_prec=cfg["qk_prec"], skip=bool(cfg["skip"]))
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((S, nq, nh, dv), q.dtype),
        grid=(S, nh),
        in_specs=[
            pl.BlockSpec((None, nq), lambda s, h: (s, 0)),
            pl.BlockSpec((None, nk), lambda s, h: (s, 0)),
            pl.BlockSpec((None, nq, None, d), lambda s, h: (s, 0, h, 0)),
            pl.BlockSpec((None, nk, None, d), lambda s, h: (s, 0, h, 0)),
            pl.BlockSpec((None, nk, None, dv), lambda s, h: (s, 0, h, 0)),
            pl.BlockSpec((None, None, nq, nk), lambda s, h: (s, h, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, nq, None, dv), lambda s, h: (s, 0, h, 0)),
        compiler_params=_CP(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"])),
        name=f"af3_jax_atom_attn_h_q{nq}k{nk}h{nh}d{d}",
    )(mask_q.astype(F32), mask_k.astype(F32), q, k, v.astype(q.dtype), pair_logits)
    return jnp.reshape(out, (S, nq, nh * dv))


def atom_attn_reference(q, k, v, mask_q, mask_k, pair_logits, *, scale=None, precision=None, weights_dtype=None):
    """Compute reference atom attention in plain JAX, as an op-by-op replica of upstream's core."""
    scale = float(q.shape[-1]) ** -0.5 if scale is None else float(scale)
    bias = 1e9 * (mask_q - 1.0)[..., None, :, None] * (mask_k - 1.0)[..., None, None, :]
    logits = (
        jnp.einsum('...qhc,...khc->...hqk', q.astype(F32) * scale, k.astype(F32), precision=precision)
        + bias.astype(F32)
        + pair_logits
    )
    weights = jax.nn.softmax(logits, axis=-1).astype(weights_dtype or q.dtype)
    wa = jnp.einsum('...hqk,...khc->...qhc', weights, v.astype(weights.dtype), precision=precision)
    return jnp.reshape(wa, wa.shape[:-2] + (-1,))
