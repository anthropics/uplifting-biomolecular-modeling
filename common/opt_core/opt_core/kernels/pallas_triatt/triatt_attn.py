"""Pallas (Triton) flash attention with pair bias and key mask for AlphaFold-Multimer.

Tuned for few heads, small head dims and many batch rows that share one pair bias [H, S_q, S_k].
Queries are pre-scaled and rounded once outside the kernels, as in upstream's modules.py.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_CP = getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams")
LOG2E = 1.4426950408889634
NEG = -1e30  # Finite, so fully masked rows give a uniform average, not NaN.
MIN_HEAD_DIM = 16  # Smaller head dims are zero-padded to Triton's minimum dot size.
MIN_SEQ = 16
KPAD = 128  # Pad the bias and mask to a multiple of this so the last key block stays in bounds.
F32_PRECISIONS = ("tf32", "ieee")
_F32_PREC = {"ieee": jax.lax.Precision.HIGHEST, "tf32": jax.lax.Precision.DEFAULT}
DEFAULTS = dict(bq=64, bk=32, G=1, num_warps=4, num_stages=3,
                f32_precision="tf32", grid_order="ihb", mask_free="auto", dbias_partials="input")

_PL_LOAD, _PL_STORE = getattr(pl, "load", None), getattr(pl, "store", None)


def _load(ref, idx, mask=None, other=None):
    if mask is None:
        other = None
    if _PL_LOAD is not None:
        try:
            return _PL_LOAD(ref, idx, mask=mask, other=other)
        except TypeError:
            pass
    return plgpu.load(ref.at[idx], mask=mask, other=other)


def _store(ref, idx, val, mask=None):
    if _PL_STORE is not None:
        try:
            return _PL_STORE(ref, idx, val, mask=mask)
        except TypeError:
            pass
    return plgpu.store(ref.at[idx], val, mask=mask)


def _dot(a, b, f32p):
    if a.dtype == jnp.float32:
        return jnp.dot(a, b, preferred_element_type=jnp.float32, precision=_F32_PREC[f32p])
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def _scaled(x, scale):
    return x if scale == 1.0 else (x.astype(jnp.float32) * scale).astype(x.dtype)


def _dyn(x: int):
    """Return x as a traced value, since Pallas rejects static slices past the ref bounds."""
    return pl.program_id(0) * 0 + x


def _pids(order):
    return {c: pl.program_id(n) for n, c in enumerate(order)}


def _grid(order, nblk, H, ngrp):
    size = {"i": nblk, "h": H, "b": ngrp}
    return tuple(size[c] for c in order)


def _full(x):
    return pl.BlockSpec(tuple(x.shape), lambda *_: (0,) * x.ndim)


def _fwd_kernel(q_ref, k_ref, v_ref, b_ref, m_ref, d_ref, o_ref, lse_ref, *, bq, bk, G, sq, sk, nb, D, order, f32p, has_mask):
    """Compute attention for G batch rows, one head and bq query rows."""
    pid = _pids(order)
    i, h, bg = pid["i"], pid["h"], pid["b"]
    if sq >= bq:
        r0 = jnp.minimum(i * bq, sq - bq); rvec = rmask = None
    else:
        r0 = 0; rvec = jnp.arange(bq) < sq; rmask = rvec[:, None]
    b0 = jnp.minimum(bg * G, nb - G)
    rows = pl.dslice(r0, bq)
    nfull, rem = sk // bk, sk % bk
    qs = [_load(q_ref, (b0 + g, h, rows, slice(None)), mask=rmask, other=0.0) for g in range(G)]
    live = [1.0 - _load(d_ref, (b0 + g,)).astype(jnp.float32) for g in range(G)] if has_mask else None
    eye = (jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 0) == jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 1)).astype(b_ref.dtype)
    e2 = LOG2E

    def kblock(c0, carry, kin):
        cols = pl.dslice(c0, bk)
        bias = _dot(eye, _load(b_ref, (h, rows, cols), mask=rmask, other=0.0), f32p)
        out = []
        for g in range(G):
            acc, m_i, l_i = carry[g]
            kl = None if kin is None else kin[:, None]
            k = _load(k_ref, (b0 + g, h, cols, slice(None)), mask=kl, other=0.0)
            v = _load(v_ref, (b0 + g, h, cols, slice(None)), mask=kl, other=0.0)
            s = _dot(qs[g], k.T, f32p) + bias
            if has_mask:
                # Fully masked rows get zero logits, giving a uniform softmax as in upstream.
                s = (s + _load(m_ref, (b0 + g, cols))[None, :]) * live[g]
                if kin is not None:
                    s = jnp.where(kin[None, :], s, NEG)  # Exclude padded key columns, even in fully masked rows.
            elif kin is not None:
                s = jnp.where(kin[None, :], s, NEG)
            m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
            alpha = jnp.exp2((m_i - m_new) * e2); p = jnp.exp2(s * e2 - (m_new * e2)[:, None])
            if kin is not None:
                p = jnp.where(kin[None, :], p, 0.0)
            l_new = l_i * alpha + jnp.sum(p, axis=1)
            acc = acc * alpha[:, None] + _dot(p.astype(v.dtype), v, f32p)
            out.append((acc, m_new, l_new))
        return tuple(out)

    carry = tuple((jnp.zeros((bq, D), jnp.float32), jnp.full((bq,), -jnp.inf, jnp.float32), jnp.zeros((bq,), jnp.float32)) for _ in range(G))
    if nfull > 0:
        carry = jax.lax.fori_loop(0, nfull, lambda j, c: kblock(j * bk, c, None), carry)
    if rem:
        carry = kblock(_dyn(nfull * bk), carry, jnp.arange(bk) < rem)
    for g in range(G):
        acc, m_i, l_i = carry[g]
        _store(o_ref, (b0 + g, h, rows, slice(None)), (acc / l_i[:, None]).astype(o_ref.dtype), mask=rmask)
        _store(lse_ref, (b0 + g, h, rows), m_i * e2 + jnp.log(l_i) * LOG2E, mask=rvec)


MIN_PROGRAMS = 528  # Four programs on each of the H100's 132 SMs.


def _tiles(Sq, Sk, B, H, bq, bk, G, grid_axis="q"):
    """Clamp tile sizes to the input and halve G while the grid has too few programs."""
    G = max(1, min(G, B))
    if Sq < bq:
        bq = max(16, pl.next_power_of_2(Sq))
    if Sk < bk:
        bk = max(16, pl.next_power_of_2(Sk))
    n_axis = Sq if grid_axis == "q" else Sk

    def nprog(t, g):
        return pl.cdiv(n_axis, t) * H * pl.cdiv(B, g)
    t = bq if grid_axis == "q" else bk
    while nprog(t, G) < MIN_PROGRAMS and G > 1:
        G //= 2
    return bq, bk, G


def _fwd(q, k, v, bias2, madd, dead, *, bq, bk, G, num_warps, num_stages, order, f32p, has_mask):
    B, H, Sq, D = q.shape; Sk = k.shape[2]
    bq, bk, G = _tiles(Sq, Sk, B, H, bq, bk, G, "q")
    kern = functools.partial(_fwd_kernel, bq=bq, bk=bk, G=G, sq=Sq, sk=Sk, nb=B, D=D, order=order, f32p=f32p, has_mask=has_mask)
    return pl.pallas_call(
        kern, grid=_grid(order, pl.cdiv(Sq, bq), H, pl.cdiv(B, G)),
        in_specs=[_full(q), _full(k), _full(v), _full(bias2), _full(madd), _full(dead)],
        out_specs=[pl.BlockSpec((B, H, Sq, D), lambda *_: (0, 0, 0, 0)), pl.BlockSpec((B, H, Sq), lambda *_: (0, 0, 0))],
        out_shape=[jax.ShapeDtypeStruct((B, H, Sq, D), q.dtype), jax.ShapeDtypeStruct((B, H, Sq), jnp.float32)],
        compiler_params=_CP(num_warps=num_warps, num_stages=num_stages),
        name=f"triatt_fwd_{'m' if has_mask else 'u'}_G{G}_bq{bq}_bk{bk}_w{num_warps}_s{num_stages}",
    )(q, k, v, bias2, madd, dead)


def _bwd(q, k, v, bias2, madd, dead, o, lse, do, *, order, f32p, has_mask, pdt):
    """Compute (dq, dk, dv, dbias) with the backward kernels in attbwd_dkdv.py."""
    from . import attbwd_dkdv as A  # Imported lazily because attbwd_dkdv imports this module.
    # With float32, multiple stages need more shared memory than many GPUs have.
    stages = {"num_stages": 1} if q.dtype == jnp.float32 else {}
    return A._bwd(q, k, v, bias2, madd, dead, o, lse, do, scale=1.0, k1=dict(A.DEFAULTS_BWD["k1"], **stages), k2=dict(A.DEFAULTS_BWD["k2"], **stages), order=order,
                  f32p=f32p, has_mask=has_mask, bias_mma=True, pdt=pdt, resident=int(A.DEFAULTS_BWD.get("resident", 1)))


def _prep(bias, key_mask, Sk, cdt):
    """Pad the bias, build the additive key mask, and flag fully masked rows."""
    Skp = -(-Sk // KPAD) * KPAD
    bias2 = jnp.pad(bias.astype(cdt), ((0, 0), (0, 0), (0, Skp - Sk)))
    madd = jnp.pad(jnp.where(key_mask, 0.0, NEG).astype(jnp.float32), ((0, 0), (0, Skp - Sk)), constant_values=NEG)
    dead = jnp.logical_not(jnp.any(key_mask, axis=-1)).astype(jnp.int32)
    return bias2, madd, dead


def _small_attention(q, k, v, bias, key_mask, scale):
    logits = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32) * scale, k.astype(jnp.float32)) + bias.astype(jnp.float32)[None]
    logits = jnp.where(key_mask[:, None, None, :], logits, NEG)
    w = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", w.astype(v.dtype), v, preferred_element_type=jnp.float32).astype(q.dtype)


def make_attention(**knobs):
    """Build an attention op with DEFAULTS overridden by `knobs`."""
    cfg = dict(DEFAULTS)
    for kname, val in knobs.items():
        if kname not in cfg:
            raise ValueError(f"triatt_attn: unknown knob {kname!r} (known: {sorted(cfg)})")
        cfg[kname] = val
    if cfg["f32_precision"] not in F32_PRECISIONS:
        raise ValueError(f"triatt_attn: f32_precision={cfg['f32_precision']!r} not in {F32_PRECISIONS}")
    if sorted(cfg["grid_order"]) != ["b", "h", "i"]:
        raise ValueError(f"triatt_attn: grid_order={cfg['grid_order']!r} must be a permutation of 'ihb'")
    if cfg["mask_free"] not in ("auto", "never"):
        raise ValueError(f"triatt_attn: mask_free={cfg['mask_free']!r} not in ('auto', 'never')")
    fk = dict(bq=int(cfg["bq"]), bk=int(cfg["bk"]), G=int(cfg["G"]), num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"]),
              order=cfg["grid_order"], f32p=cfg["f32_precision"])
    bk_ = dict(order=cfg["grid_order"], f32p=cfg["f32_precision"])
    if cfg["dbias_partials"] not in ("input", "f32"):
        raise ValueError(f"triatt_attn: dbias_partials={cfg['dbias_partials']!r} not in ('input', 'f32')")
    auto = cfg["mask_free"] == "auto"

    def fwd_both(q, k, v, bias2, madd, dead, unmasked):
        if not auto:
            return _fwd(q, k, v, bias2, madd, dead, has_mask=True, **fk)
        return jax.lax.cond(unmasked, lambda: _fwd(q, k, v, bias2, madd, dead, has_mask=False, **fk),
                            lambda: _fwd(q, k, v, bias2, madd, dead, has_mask=True, **fk))

    def bwd_both(q, k, v, bias2, madd, dead, o, lse, do, unmasked, pdt):
        if not auto:
            return _bwd(q, k, v, bias2, madd, dead, o, lse, do, has_mask=True, pdt=pdt, **bk_)
        return jax.lax.cond(unmasked, lambda: _bwd(q, k, v, bias2, madd, dead, o, lse, do, has_mask=False, pdt=pdt, **bk_),
                            lambda: _bwd(q, k, v, bias2, madd, dead, o, lse, do, has_mask=True, pdt=pdt, **bk_))

    @jax.custom_vjp
    def attn(q, k, v, bias, key_mask):
        biasf, madd, dead = _prep(bias, key_mask, k.shape[2], q.dtype)
        return fwd_both(q, k, v, biasf, madd, dead, jnp.all(key_mask))[0]

    def attn_fwd(q, k, v, bias, key_mask):
        biasf, madd, dead = _prep(bias, key_mask, k.shape[2], q.dtype)
        unmasked = jnp.all(key_mask)
        o, lse = fwd_both(q, k, v, biasf, madd, dead, unmasked)
        return o, (q, k, v, biasf, madd, dead, unmasked, o, lse, jnp.zeros((0,), bias.dtype))

    def attn_bwd(res, do):
        q, k, v, biasf, madd, dead, unmasked, o, lse, bdt = res
        pdt = jnp.float32 if (cfg["dbias_partials"] == "f32" or q.dtype == jnp.float32) else q.dtype
        dq, dk, dv, dbias = bwd_both(q, k, v, biasf, madd, dead, o, lse, do, unmasked, pdt)
        return dq, dk, dv, dbias.astype(bdt.dtype), None

    attn.defvjp(attn_fwd, attn_bwd)

    def op(q, k, v, bias, key_mask, scale):
        Sq, Sk, D, Dv = int(q.shape[2]), int(k.shape[2]), int(q.shape[-1]), int(v.shape[-1])
        if Sq < MIN_SEQ or Sk < MIN_SEQ:
            return _small_attention(q, k, v, bias, key_mask, float(scale))
        if D < MIN_HEAD_DIM or Dv < MIN_HEAD_DIM:
            padq = [(0, 0)] * 3 + [(0, MIN_HEAD_DIM - D)]; padv = [(0, 0)] * 3 + [(0, MIN_HEAD_DIM - Dv)]
            q, k, v = jnp.pad(q, padq), jnp.pad(k, padq), jnp.pad(v, padv)
        if float(scale) != 1.0:
            q = (q.astype(jnp.float32) * float(scale)).astype(q.dtype)
        out = attn(q, k, v, bias, key_mask)
        return out if int(out.shape[-1]) == Dv else out[..., :Dv]

    op.knobs = dict(cfg)
    return op


def describe_op(op) -> dict:
    return dict(getattr(op, "knobs", {}))


attention = make_attention()


def reference_attention(q, k, v, bias, key_mask, scale, precision=jax.lax.Precision.HIGHEST):
    qf, kf, vf = (x.astype(jnp.float32) for x in (q, k, v))
    logits = jnp.einsum("bhqd,bhkd->bhqk", qf * scale, kf, precision=precision) + bias.astype(jnp.float32)[None]
    logits = jnp.where(key_mask[:, None, None, :], logits, -1e9)
    w = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", w, vf, precision=precision).astype(q.dtype)
