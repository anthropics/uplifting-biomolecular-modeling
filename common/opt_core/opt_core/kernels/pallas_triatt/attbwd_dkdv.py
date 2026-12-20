"""Pallas backward kernels for triangle attention.

Kernel K1 computes dK and dV on transposed tiles (FlashAttention-2's dK/dV orientation). Kernel K2
computes dQ and partial sums of the bias gradient.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import triatt_attn as T

_load, _store, _dot, _pids, _grid, _full, _tiles, _scaled, _dyn = T._load, T._store, T._dot, T._pids, T._grid, T._full, T._tiles, T._scaled, T._dyn
LOG2E, NEG, _CP = T.LOG2E, T.NEG, T._CP
DEFAULTS_BWD = dict(k1=dict(bq=64, bk=64, G=2, num_warps=4, num_stages=3),
                    k2=dict(bq=64, bk=32, G=4, num_warps=4, num_stages=3),
                    resident=1)  # K2 keeps q and dO tiles in registers across the key loop.


def _bwd_dkdv_kernel_t(q_ref, k_ref, v_ref, b_ref, m_ref, d_ref, do_ref, lse_ref, dl_ref, dk_ref, dv_ref, *, scale2, scale, bq, bk, G, sq, sk, nb, D,
                       order, f32p, has_mask, bias_mma):
    """Compute dK and dV for one key block using the FlashAttention-2 dK/dV form."""
    pid = _pids(order)
    jb, h, bg = pid["i"], pid["h"], pid["b"]
    if sk >= bk:
        c0 = jnp.minimum(jb * bk, sk - bk); cvec = cmask = None
    else:
        c0 = 0; cvec = jnp.arange(bk) < sk; cmask = cvec[:, None]
    b0 = jnp.minimum(bg * G, nb - G)
    cols = pl.dslice(c0, bk)
    nfull, rem = sq // bq, sq % bq
    ks, vs, madds = [], [], []
    for g in range(G):
        ks.append(_load(k_ref, (b0 + g, h, cols, slice(None)), mask=cmask, other=0.0))
        vs.append(_load(v_ref, (b0 + g, h, cols, slice(None)), mask=cmask, other=0.0))
        if has_mask:
            live = 1.0 - _load(d_ref, (b0 + g,)).astype(jnp.float32)
            mcol = _load(m_ref, (b0 + g, cols))[:, None]  # [bk, 1] additive key mask.
            pad_neg = None if cvec is None else (jnp.where(cvec, 0.0, NEG)[:, None] * (1.0 - live))
            madds.append((live, mcol, pad_neg))
    kneg = None if (cvec is None or has_mask) else jnp.where(cvec, 0.0, NEG)[:, None]
    assert bias_mma, "the key-major K1 is written for bias_mma=1 (the lever's default)"
    eye = (jax.lax.broadcasted_iota(jnp.int32, (bk, bk), 0) == jax.lax.broadcasted_iota(jnp.int32, (bk, bk), 1)).astype(b_ref.dtype)

    def qblock(r0, carry, rin):
        rows = pl.dslice(r0, bq)
        rl = None if rin is None else rin[:, None]
        rt = None if rin is None else rin[None, :]
        btile = _load(b_ref, (h, rows, cols), mask=rl, other=0.0)
        # The identity matmul avoids a layout conversion when adding the transposed bias.
        bias_t = _dot(eye, btile.T, f32p)
        if kneg is not None:
            bias_t = bias_t + kneg
        out = []
        for g in range(G):
            dk, dv = carry[g]
            q = _load(q_ref, (b0 + g, h, rows, slice(None)), mask=rl, other=0.0)
            do = _load(do_ref, (b0 + g, h, rows, slice(None)), mask=rl, other=0.0)
            lse = _load(lse_ref, (b0 + g, h, rows), mask=rin, other=0.0)[None, :]
            dl = _load(dl_ref, (b0 + g, h, rows), mask=rin, other=0.0)[None, :]
            kq = _dot(ks[g], q.T, f32p)
            if scale != 1.0:
                kq = kq * scale
            st = kq + bias_t
            if has_mask:
                st = (st + madds[g][1]) * madds[g][0]
                if madds[g][2] is not None:
                    st = st + madds[g][2]
            pt = jnp.exp2(st * LOG2E - lse)
            if rt is not None:
                pt = jnp.where(rt, pt, 0.0)
            dv = dv + _dot(pt.astype(do.dtype), do, f32p)
            dpt = _dot(vs[g], do.T, f32p)
            dst = pt * (dpt - dl)
            if has_mask:
                dst = dst * madds[g][0]
            dk = dk + _dot(dst.astype(q.dtype), q, f32p)
            out.append((dk, dv))
        return tuple(out)

    carry = tuple((jnp.zeros((bk, D), jnp.float32), jnp.zeros((bk, D), jnp.float32)) for _ in range(G))
    if nfull > 0:
        carry = jax.lax.fori_loop(0, nfull, lambda ib, cr: qblock(ib * bq, cr, None), carry)
    if rem:
        carry = qblock(_dyn(nfull * bq), carry, jnp.arange(bq) < rem)
    for g in range(G):
        dk, dv = carry[g]
        _store(dk_ref, (b0 + g, h, cols, slice(None)), (dk if scale == 1.0 else dk * scale).astype(dk_ref.dtype), mask=cmask)
        _store(dv_ref, (b0 + g, h, cols, slice(None)), dv.astype(dv_ref.dtype), mask=cmask)


def _bwd_dqdb_kernel(q_ref, k_ref, v_ref, b_ref, m_ref, d_ref, do_ref, lse_ref, dl_ref, dq_ref, dbp_ref, *, scale2, scale, bq, bk, G, sq, sk, nb, D,
                     order, f32p, has_mask, bias_mma, resident):
    """Compute dQ and summed d(bias) partials for G batch rows and one query block."""
    pid = _pids(order)
    i, h, bg = pid["i"], pid["h"], pid["b"]
    if sq >= bq:
        r0 = jnp.minimum(i * bq, sq - bq); rvec = rmask = None
    else:
        r0 = 0; rvec = jnp.arange(bq) < sq; rmask = rvec[:, None]
    b0 = jnp.minimum(bg * G, nb - G)
    rows = pl.dslice(r0, bq)
    nfull, rem = sk // bk, sk % bk
    # Avoid double-counting batch rows in d(bias) when the last two groups overlap.
    w = [None if nb % G == 0 else ((b0 + g) >= bg * G).astype(jnp.float32) for g in range(G)]
    lses, dls = [], []
    for g in range(G):
        lses.append(_load(lse_ref, (b0 + g, h, rows), mask=rvec, other=0.0)[:, None])
        dls.append(_load(dl_ref, (b0 + g, h, rows), mask=rvec, other=0.0)[:, None])
    live = [1.0 - _load(d_ref, (b0 + g,)).astype(jnp.float32) for g in range(G)] if has_mask else None
    if bias_mma:
        eye = (jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 0) == jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 1)).astype(b_ref.dtype)
        e2, smul = LOG2E, 1.0
    else:
        e2, smul = 1.0, scale2

    def q_do(g):
        return _load(q_ref, (b0 + g, h, rows, slice(None)), mask=rmask, other=0.0), _load(do_ref, (b0 + g, h, rows, slice(None)), mask=rmask, other=0.0)
    qd = [q_do(g) for g in range(G)] if resident else None

    def kblock(c0, carry, kin):
        cols = pl.dslice(c0, bk)
        if bias_mma:
            bias = _dot(eye, _load(b_ref, (h, rows, cols), mask=rmask, other=0.0), f32p)
        else:
            bias = _load(b_ref, (h, rows, cols), mask=rmask, other=0.0)
        if kin is not None and not has_mask:
            bias = bias + jnp.where(kin, 0.0, NEG)[None, :]
        kl = None if kin is None else kin[:, None]
        out = []; dsum = None
        for g in range(G):
            dq = carry[g]
            q, do = qd[g] if resident else q_do(g)
            k = _load(k_ref, (b0 + g, h, cols, slice(None)), mask=kl, other=0.0)
            v = _load(v_ref, (b0 + g, h, cols, slice(None)), mask=kl, other=0.0)
            qk = _dot(q, k.T, f32p)
            if bias_mma and scale != 1.0:
                qk = qk * scale
            s = (qk + bias) if bias_mma else (qk * smul + bias)
            if has_mask:
                s = (s + _load(m_ref, (b0 + g, cols))[None, :]) * live[g]
                if kin is not None:
                    s = s + jnp.where(kin, 0.0, NEG)[None, :] * (1.0 - live[g])
            p = jnp.exp2(s * e2 - lses[g]) if bias_mma else jnp.exp2(s - lses[g])
            dp = _dot(do, v.T, f32p)
            ds = p * (dp - dls[g])
            if has_mask:
                ds = ds * live[g]  # Fully masked batch rows contribute no dQ or d(bias).
            if rmask is not None:
                ds = jnp.where(rmask, ds, 0.0)  # Query rows beyond Sq contribute no d(bias).
            dq = dq + _dot(ds.astype(k.dtype), k, f32p)
            c = ds if w[g] is None else ds * w[g]
            dsum = c if dsum is None else dsum + c
            out.append(dq)
        _store(dbp_ref, (bg, h, rows, cols), dsum.astype(dbp_ref.dtype), mask=rmask)
        return tuple(out)

    carry = tuple(jnp.zeros((bq, D), jnp.float32) for _ in range(G))
    if nfull > 0:
        carry = jax.lax.fori_loop(0, nfull, lambda j, c: kblock(j * bk, c, None), carry)
    if rem:
        carry = kblock(_dyn(nfull * bk), carry, jnp.arange(bk) < rem)
    for g in range(G):
        _store(dq_ref, (b0 + g, h, rows, slice(None)), (carry[g] * scale).astype(dq_ref.dtype) if scale != 1.0 else carry[g].astype(dq_ref.dtype), mask=rmask)


def k1_call(q, k, v, bias2, madd, dead, do, lse, delta, *, scale, k1, order, f32p, has_mask, bias_mma, kernel=None):
    """Launch K1 and return (dk, dv). `kernel` overrides the kernel body."""
    B, H, Sq, D = q.shape; Sk = k.shape[2]
    ins = [_full(q), _full(k), _full(v), _full(bias2), _full(madd), _full(dead), _full(do), _full(lse), _full(delta)]
    base = dict(scale2=float(scale) * LOG2E, scale=float(scale), sq=Sq, sk=Sk, nb=B, D=D, order=order, f32p=f32p, has_mask=has_mask, bias_mma=bool(bias_mma))
    bq, bk, G = _tiles(Sq, Sk, B, H, k1["bq"], k1["bk"], k1["G"], "k")
    tag = f"{'m' if has_mask else 'u'}_t_G{G}_bq{bq}_bk{bk}_w{k1['num_warps']}_s{k1['num_stages']}"
    return pl.pallas_call(
        functools.partial(kernel or _bwd_dkdv_kernel_t, bq=bq, bk=bk, G=G, **base), grid=_grid(order, pl.cdiv(Sk, bk), H, pl.cdiv(B, G)),
        in_specs=ins,
        out_specs=[pl.BlockSpec((B, H, Sk, D), lambda *_: (0, 0, 0, 0)), pl.BlockSpec((B, H, Sk, D), lambda *_: (0, 0, 0, 0))],
        out_shape=[jax.ShapeDtypeStruct((B, H, Sk, D), k.dtype), jax.ShapeDtypeStruct((B, H, Sk, D), v.dtype)],
        compiler_params=_CP(num_warps=k1["num_warps"], num_stages=k1["num_stages"]),
        name=f"attbwd_dkdv_{tag}",
    )(q, k, v, bias2, madd, dead, do, lse, delta)


def k2_call(q, k, v, bias2, madd, dead, do, lse, delta, *, scale, k2, order, f32p, has_mask, bias_mma, pdt, resident=0, kernel=None):
    """Launch K2 and return (dq, dbias partials [ceil(B/G), H, Sq, Skp])."""
    B, H, Sq, D = q.shape; Sk = k.shape[2]; Skp = bias2.shape[-1]
    ins = [_full(q), _full(k), _full(v), _full(bias2), _full(madd), _full(dead), _full(do), _full(lse), _full(delta)]
    base = dict(scale2=float(scale) * LOG2E, scale=float(scale), sq=Sq, sk=Sk, nb=B, D=D, order=order, f32p=f32p, has_mask=has_mask, bias_mma=bool(bias_mma))
    bq, bk, G = _tiles(Sq, Sk, B, H, k2["bq"], k2["bk"], k2["G"], "q")
    ngrp = pl.cdiv(B, G)
    tag = f"{'m' if has_mask else 'u'}_G{G}_bq{bq}_bk{bk}_w{k2['num_warps']}_s{k2['num_stages']}"
    return pl.pallas_call(
        functools.partial(kernel or _bwd_dqdb_kernel, bq=bq, bk=bk, G=G, resident=int(resident), **base), grid=_grid(order, pl.cdiv(Sq, bq), H, ngrp),
        in_specs=ins,
        out_specs=[pl.BlockSpec((B, H, Sq, D), lambda *_: (0, 0, 0, 0)), pl.BlockSpec((ngrp, H, Sq, Skp), lambda *_: (0, 0, 0, 0))],
        out_shape=[jax.ShapeDtypeStruct((B, H, Sq, D), q.dtype), jax.ShapeDtypeStruct((ngrp, H, Sq, Skp), pdt)],
        compiler_params=_CP(num_warps=k2["num_warps"], num_stages=k2["num_stages"]),
        name=f"attbwd_dqdb_{tag}",
    )(q, k, v, bias2, madd, dead, do, lse, delta)


def _bwd(q, k, v, bias2, madd, dead, o, lse, do, *, scale, k1, k2, order, f32p, has_mask, bias_mma, pdt, skip=(), resident=1):
    """Return (dq, dk, dv, dbias), with dbias fp32 [H, Sq, Sk].

    `skip` zeroes K1 or K2 outputs, for diagnostics.
    """
    B, H, Sq, D = q.shape; Sk = k.shape[2]; Skp = bias2.shape[-1]
    # Round dO to the precision the kernels read, since XLA may elide a plain cast.
    do_as_read = jax.lax.reduce_precision(do.astype(jnp.float32), 8, jnp.finfo(do.dtype).nmant)
    delta = jnp.einsum("bhqd,bhqd->bhq", o.astype(jnp.float32), do_as_read)
    if "k1" in skip:
        dk, dv = jnp.zeros((B, H, Sk, D), k.dtype), jnp.zeros((B, H, Sk, D), v.dtype)
    else:
        dk, dv = k1_call(q, k, v, bias2, madd, dead, do, lse, delta, scale=scale, k1=k1, order=order, f32p=f32p, has_mask=has_mask, bias_mma=bias_mma)
    if "k2" in skip:
        G2 = _tiles(Sq, Sk, B, H, k2["bq"], k2["bk"], k2["G"], "q")[2]
        dq, dbp = jnp.zeros((B, H, Sq, D), q.dtype), jnp.zeros((pl.cdiv(B, G2), H, Sq, Skp), pdt)
    else:
        dq, dbp = k2_call(q, k, v, bias2, madd, dead, do, lse, delta, scale=scale, k2=k2, order=order, f32p=f32p, has_mask=has_mask, bias_mma=bias_mma, pdt=pdt, resident=resident)
    dbias = jnp.sum(dbp[:, :, :, :Sk], axis=0, dtype=jnp.float32)
    return dq, dk, dv, dbias
