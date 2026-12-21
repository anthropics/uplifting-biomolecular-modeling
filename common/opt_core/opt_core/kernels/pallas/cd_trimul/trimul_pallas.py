"""Fused Pallas GPU kernels for AF2-Multimer triangle multiplication, forward and backward.

Follows modules.TriangleMultiplication._fused_triangle_multiplication. A prologue kernel writes the
gated projections P and Q, zero-padding both residue axes to a multiple of 8. One cuBLAS batched
GEMM computes the einsum, and an epilogue kernel applies the center LayerNorm, output projection and
gate. Results are close to upstream but not bitwise identical.
"""
from __future__ import annotations

import functools
from typing import Dict, Optional

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_CP = getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams")
_PL_LOAD, _PL_STORE = getattr(pl, "load", None), getattr(pl, "store", None)
F32 = jnp.float32


def _sigmoid(z):
    """Compute sigmoid using the GPU's approximate tanh."""
    return 0.5 + 0.5 * plgpu.approx_tanh(0.5 * z)
LN_EPS = 1e-5
EQ_OUT, EQ_IN = "ikc,jkc->ijc", "kjc,kic->ijc"
EQUATIONS = (EQ_OUT, EQ_IN)
PRECISION_WORDS = {"bf16": "bf16", "f32": "tf32"}

# Launch config per kernel: `t*` is pair positions per program, `w*` is num_warps.
DEFAULT_CFG = dict(t1=64, w1=4, t3=64, w3=4, tb1=64, wb1=4, tb3=64, wb3=8)
_A = slice(None)
_ZERO = np.zeros((1,), np.int32)


def _load(ref, idx, mask=None, other=None):
    if _PL_LOAD is not None:
        return _PL_LOAD(ref, idx, mask=mask, other=other)
    return plgpu.load(ref.at[idx], mask=mask, other=other)


def _store(ref, idx, val, mask=None):
    if _PL_STORE is not None:
        return _PL_STORE(ref, idx, val, mask=mask)
    return plgpu.store(ref.at[idx], val, mask=mask)


def _mm(a, b, ca, cb):
    """Contract a's axis `ca` with b's axis `cb`, accumulating in f32."""
    return jax.lax.dot_general(a, b, (((ca,), (cb,)), ((), ())), preferred_element_type=F32)


def _ln_rows(x):
    """Return LayerNorm (xhat, rstd) over axis 1 of a [T, C] tile, using two-pass variance."""
    mean = jnp.mean(x, axis=1, keepdims=True)
    xc = x - mean
    var = jnp.mean(xc * xc, axis=1, keepdims=True)
    rstd = jax.lax.rsqrt(var + LN_EPS)
    return xc * rstd, rstd


def _ln_cols(x):
    """Return LayerNorm (xhat, rstd) over axis 0 of a [C, T] tile."""
    mean = jnp.mean(x, axis=0, keepdims=True)
    xc = x - mean
    var = jnp.mean(xc * xc, axis=0, keepdims=True)
    rstd = jax.lax.rsqrt(var + LN_EPS)
    return xc * rstd, rstd


def _pad8(n):
    """Round N up to a multiple of 8 for cuBLAS."""
    return -(-n // 8) * 8


def _tile(n, npad, t, transposed):
    g0 = pl.program_id(0) * t
    g = g0 + jnp.arange(t)
    inside = g < npad * npad
    if npad == n:
        if not transposed:
            return g0, inside, inside, pl.ds(g0, t)
        return g0, inside, inside, (g % n) * n + g // n
    i = g // npad
    k = g - i * npad
    valid = inside & (i < n) & (k < n)
    rows = (k * n + i) if transposed else (i * n + k)
    return g0, inside, valid, jnp.where(valid, rows, 0)


def _rows_load(ref, rows, valid):
    return _load(ref, (rows, _A), mask=valid[:, None], other=0.0)


def _acls(n):
    """Return log2 of the alignment (at most 8 elements) that loads would have without padding.

    The epilogue kernels keep that alignment because it affects LayerNorm's summation order.
    """
    v = 0
    while (n * n) % (2 ** (v + 1)) == 0 and v < 3:
        v += 1
    return v


def _t3_cols(g0, t, acls, z_ref):
    if acls >= 3:
        return pl.ds(g0, t)
    z = jnp.sum(z_ref[...])  # Add a runtime zero so the compiler cannot infer an alignment above 2**acls.
    if acls == 2:
        return pl.ds((pl.program_id(0) * (t // 4) + z) * 4, t)
    return pl.ds(g0 + z, t)


def _k1_kernel(x_ref, m_ref, s_ref, o_ref, wpp_ref, bpp_ref, wgp_ref, bgp_ref, wpq_ref, bpq_ref, wgq_ref, bgq_ref, p_ref, q_ref, *, n, npad, t, transposed):
    g0, inside, valid, rows = _tile(n, npad, t, transposed)
    io = p_ref.dtype
    x = _rows_load(x_ref, rows, valid).astype(F32)
    xhat, _ = _ln_rows(x)
    xn = (xhat * s_ref[...][None, :] + o_ref[...][None, :]).astype(io)
    # The pair mask is zero at padded positions, so P and Q are too.
    m = _load(m_ref, (rows,), mask=valid, other=0.0).astype(F32)[None, :]
    for wp_ref, bp_ref, wg_ref, bg_ref, out_ref in ((wpp_ref, bpp_ref, wgp_ref, bgp_ref, p_ref), (wpq_ref, bpq_ref, wgq_ref, bgq_ref, q_ref)):
        gT = _mm(wg_ref[...], xn, 0, 1) + bg_ref[...].astype(F32)[:, None]
        sg = _sigmoid(gT)
        pT = (_mm(wp_ref[...], xn, 0, 1) + bp_ref[...].astype(F32)[:, None])
        _store(out_ref, (_A, pl.ds(g0, t)), ((m * pT) * sg).astype(io), mask=inside[None, :])


def prologue(xf, mf, n, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q, *, transposed, t, num_warps):
    """Compute the zero-padded gated projections P and Q in channel-major layout."""
    NP, CZ = xf.shape
    C = wp_p.shape[1]
    G = _pad8(n) ** 2
    full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
    plane = jax.ShapeDtypeStruct((C, G), xf.dtype)
    return pl.pallas_call(
        functools.partial(_k1_kernel, n=n, npad=_pad8(n), t=t, transposed=transposed), grid=(pl.cdiv(G, t),),
        in_specs=[full(NP, CZ), full(NP), full(CZ), full(CZ)] + [full(CZ, C), full(C)] * 4,
        out_specs=[full(C, G)] * 2, out_shape=[plane, plane],
        compiler_params=_CP(num_warps=num_warps), name="trimul_k1_prologue",
    )(xf, mf, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q)


def _k3_kernel(t_ref, x_ref, s1_ref, o1_ref, s2_ref, o2_ref, wo_ref, bo_ref, wg_ref, bg_ref, z_ref, y_ref, *, n, npad, t, acls):
    g0, inside, valid, rows = _tile(n, npad, t, False)
    io = y_ref.dtype
    x = _rows_load(x_ref, rows, valid).astype(F32)
    xhat, _ = _ln_rows(x)
    xn = (xhat * s1_ref[...][None, :] + o1_ref[...][None, :]).astype(io)
    sg = _sigmoid((_mm(xn, wg_ref[...], 1, 0) + bg_ref[...].astype(F32)[None, :]))
    # [C, T] einsum result
    tt = _load(t_ref, (_A, _t3_cols(g0, t, acls, z_ref)), mask=inside[None, :], other=0.0).astype(F32)
    that, _ = _ln_cols(tt)
    tnT = (that * s2_ref[...][:, None] + o2_ref[...][:, None]).astype(io)
    o = (_mm(tnT, wo_ref[...], 0, 0) + bo_ref[...].astype(F32)[None, :])
    _store(y_ref, (rows, _A), (o * sg).astype(io), mask=valid[:, None])


def epilogue(t3f, xf, n, s1, o1, s2, o2, wo, bo, wg, bg, *, t, num_warps):
    """Normalize, project and gate the einsum result t3f."""
    NP, CZ = xf.shape
    C, G = t3f.shape
    full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
    return pl.pallas_call(
        functools.partial(_k3_kernel, n=n, npad=_pad8(n), t=t, acls=_acls(n)), grid=(pl.cdiv(G, t),),
        in_specs=[full(C, G), full(NP, CZ), full(CZ), full(CZ), full(C), full(C), full(C, CZ), full(CZ), full(CZ, CZ), full(CZ), full(1)],
        out_specs=full(NP, CZ), out_shape=jax.ShapeDtypeStruct((NP, CZ), xf.dtype),
        compiler_params=_CP(num_warps=num_warps), name="trimul_k3_epilogue",
    )(t3f, xf, s1, o1, s2, o2, wo, bo, wg, bg, _ZERO)


def _b1_kernel(dy_ref, t_ref, x_ref, s1_ref, o1_ref, s2_ref, o2_ref, wo_ref, bo_ref, wg_ref, bg_ref, z_ref, dt_ref, dxh_ref, *, n, npad, t, acls):
    g0, inside, valid, rows = _tile(n, npad, t, False)
    io = dt_ref.dtype
    x = _rows_load(x_ref, rows, valid).astype(F32)
    xhat, _ = _ln_rows(x)
    xn = (xhat * s1_ref[...][None, :] + o1_ref[...][None, :]).astype(io)
    wg = wg_ref[...]
    sgT = _sigmoid((_mm(wg, xn, 0, 1) + bg_ref[...].astype(F32)[:, None]))
    dyT = _rows_load(dy_ref, rows, valid).T.astype(F32)  # Padded positions load zeros, so their gradient is zero.
    d_oT = (dyT * sgT).astype(io)
    dsgT = dyT * sgT * (1.0 - sgT)
    tt = _load(t_ref, (_A, _t3_cols(g0, t, acls, z_ref)), mask=inside[None, :], other=0.0).astype(F32)
    that, rstd2 = _ln_cols(tt)
    s2 = s2_ref[...][:, None]
    tnT = (that * s2 + o2_ref[...][:, None]).astype(io)
    wo = wo_ref[...]
    oT = (_mm(wo, tnT, 0, 0) + bo_ref[...].astype(F32)[:, None])
    d_hT = (dsgT * oT).astype(io)
    dxhT = _mm(wg, d_hT, 1, 0).astype(io)
    _store(dxh_ref, (rows, _A), dxhT.T, mask=valid[:, None])
    d_tnT = _mm(wo, d_oT, 1, 0)
    dxhat = d_tnT * s2
    d_tT = rstd2 * (dxhat - jnp.mean(dxhat, axis=0, keepdims=True) - that * jnp.mean(dxhat * that, axis=0, keepdims=True))
    # Use the same alignment as the load above.
    _store(dt_ref, (_A, _t3_cols(g0, t, acls, z_ref)), d_tT.astype(io), mask=inside[None, :])


def bwd_epilogue(dyf, t3f, xf, n, s1, o1, s2, o2, wo, bo, wg, bg, *, t, num_warps):
    NP, CZ = xf.shape
    C, G = t3f.shape
    full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
    return pl.pallas_call(
        functools.partial(_b1_kernel, n=n, npad=_pad8(n), t=t, acls=_acls(n)), grid=(pl.cdiv(G, t),),
        in_specs=[full(NP, CZ), full(C, G), full(NP, CZ), full(CZ), full(CZ), full(C), full(C), full(C, CZ), full(CZ), full(CZ, CZ), full(CZ), full(1)],
        out_specs=[full(C, G), full(NP, CZ)],
        out_shape=[jax.ShapeDtypeStruct((C, G), xf.dtype), jax.ShapeDtypeStruct((NP, CZ), xf.dtype)],
        compiler_params=_CP(num_warps=num_warps), name="trimul_b1_bwd_epilogue",
    )(dyf, t3f, xf, s1, o1, s2, o2, wo, bo, wg, bg, _ZERO)


def _b3_kernel(x_ref, m_ref, dp_ref, dq_ref, dxh_ref, s_ref, o_ref, wpp_ref, bpp_ref, wgp_ref, bgp_ref, wpq_ref, bpq_ref, wgq_ref, bgq_ref,
               dx_ref, *, n, npad, t, transposed):
    g0, inside, valid, rows = _tile(n, npad, t, transposed)
    io = dx_ref.dtype
    xT = _rows_load(x_ref, rows, valid).T.astype(F32)
    xhat, rstd1 = _ln_cols(xT)
    s1 = s_ref[...][:, None]
    xnT = (xhat * s1 + o_ref[...][:, None]).astype(io)
    m = _load(m_ref, (rows,), mask=valid, other=0.0).astype(F32)[None, :]
    d_xnT = _rows_load(dxh_ref, rows, valid).T.astype(F32)
    for wp_ref, bp_ref, wg_ref, bg_ref, dv_ref in ((wpp_ref, bpp_ref, wgp_ref, bgp_ref, dp_ref), (wpq_ref, bpq_ref, wgq_ref, bgq_ref, dq_ref)):
        wg = wg_ref[...]
        sg = _sigmoid((_mm(wg, xnT, 0, 0) + bg_ref[...].astype(F32)[:, None]))
        dv = _load(dv_ref, (_A, pl.ds(g0, t)), mask=inside[None, :], other=0.0).astype(F32)
        d_mp = dv * sg
        wp = wp_ref[...]
        d_xnT = d_xnT + _mm(wp, (d_mp * m).astype(io), 1, 0)
        pT = (_mm(wp, xnT, 0, 0) + bp_ref[...].astype(F32)[:, None])
        d_gate = (d_mp * (m * pT) * (1.0 - sg)).astype(io)
        d_xnT = d_xnT + _mm(wg, d_gate, 1, 0)
    d_xnT = d_xnT
    dxhat = d_xnT * s1
    d_xT = rstd1 * (dxhat - jnp.mean(dxhat, axis=0, keepdims=True) - xhat * jnp.mean(dxhat * xhat, axis=0, keepdims=True))
    _store(dx_ref, (rows, _A), d_xT.astype(io).T, mask=valid[:, None])


def bwd_prologue(xf, mf, n, dPf, dQf, dxhf, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q, *, transposed, t, num_warps):
    NP, CZ = xf.shape
    C, G = dPf.shape
    full = lambda *shape: pl.BlockSpec(tuple(shape), lambda i: (0,) * len(shape))
    return pl.pallas_call(
        functools.partial(_b3_kernel, n=n, npad=_pad8(n), t=t, transposed=transposed), grid=(pl.cdiv(G, t),),
        in_specs=[full(NP, CZ), full(NP), full(C, G), full(C, G), full(NP, CZ), full(CZ), full(CZ)] + [full(CZ, C), full(C)] * 4,
        out_specs=full(NP, CZ), out_shape=jax.ShapeDtypeStruct((NP, CZ), xf.dtype),
        compiler_params=_CP(num_warps=num_warps), name="trimul_b3_bwd_prologue",
    )(xf, mf, dPf, dQf, dxhf, s1, o1, wp_p, bp_p, wg_p, bg_p, wp_q, bp_q, wg_q, bg_q)


PARAM_KEYS = ("left_norm_input", "projection", "gate", "center_norm", "output_projection", "gating_linear")


def split_params(p: Dict, equation: str, dt):
    """Split upstream parameters into kernel operands, including the P and Q weights."""
    C = p["projection"]["weights"].shape[1] // 2
    W, B, G, Gb = p["projection"]["weights"], p["projection"]["bias"], p["gate"]["weights"], p["gate"]["bias"]
    left = (W[:, :C].astype(dt), B[:C].astype(dt), G[:, :C].astype(dt), Gb[:C].astype(dt))
    right = (W[:, C:].astype(dt), B[C:].astype(dt), G[:, C:].astype(dt), Gb[C:].astype(dt))
    pp, qq = (left, right) if equation == EQ_OUT else (right, left)
    return dict(s1=p["left_norm_input"]["scale"].astype(F32), o1=p["left_norm_input"]["offset"].astype(F32), p=pp, q=qq,
                s2=p["center_norm"]["scale"].astype(F32), o2=p["center_norm"]["offset"].astype(F32),
                wo=p["output_projection"]["weights"].astype(dt), bo=p["output_projection"]["bias"].astype(dt),
                wg=p["gating_linear"]["weights"].astype(dt), bg=p["gating_linear"]["bias"].astype(dt))


def _forward(x, mask, w, *, transposed, cfg):
    N, _, CZ = x.shape
    xf, mf = x.reshape(N * N, CZ), mask.reshape(N * N)
    Pf, Qf = prologue(xf, mf, N, w["s1"], w["o1"], *w["p"], *w["q"], transposed=transposed, t=cfg["t1"], num_warps=cfg["w1"])
    C, M = Pf.shape[0], _pad8(N)
    t3 = jnp.einsum("cik,cjk->cij", Pf.reshape(C, M, M), Qf.reshape(C, M, M))
    yf = epilogue(t3.reshape(C, M * M), xf, N, w["s1"], w["o1"], w["s2"], w["o2"], w["wo"], w["bo"], w["wg"], w["bg"], t=cfg["t3"], num_warps=cfg["w3"])
    return yf.reshape(N, N, CZ), (Pf, Qf, t3)


def _backward(x, mask, w, Pf, Qf, t3, dy, *, transposed, cfg):
    N, _, CZ = x.shape
    C, M = Pf.shape[0], _pad8(N)
    xf, mf = x.reshape(N * N, CZ), mask.reshape(N * N)
    dyf = dy.reshape(N * N, CZ)
    dTf, dxhf = bwd_epilogue(dyf, t3.reshape(C, M * M), xf, N, w["s1"], w["o1"], w["s2"], w["o2"], w["wo"], w["bo"], w["wg"], w["bg"],
                             t=cfg["tb1"], num_warps=cfg["wb1"])
    dT = dTf.reshape(C, M, M)
    dP = jnp.einsum("cij,cjk->cik", dT, Qf.reshape(C, M, M))
    dQ = jnp.einsum("cij,cik->cjk", dT, Pf.reshape(C, M, M))
    dxf = bwd_prologue(xf, mf, N, dP.reshape(C, M * M), dQ.reshape(C, M * M), dxhf, w["s1"], w["o1"], *w["p"], *w["q"],
                       transposed=transposed, t=cfg["tb3"], num_warps=cfg["wb3"])
    return dxf.reshape(N, N, CZ), dP, dQ


def _mask_cotangent(x, mask, w, dP, dQ, *, transposed):
    """Compute the mask cotangent by recomputing the prologue in plain JAX."""
    N = x.shape[0]
    dt = x.dtype
    x32 = x.astype(F32)
    mean = jnp.mean(x32, -1, keepdims=True)
    var = jnp.mean(x32 * x32, -1, keepdims=True) - jnp.square(mean)
    xn = ((x32 - mean) * jax.lax.rsqrt(var + LN_EPS) * w["s1"] + w["o1"]).astype(dt)
    dm = jnp.zeros((N, N), F32)
    for (wp, bp, wg, bg), dV in ((w["p"], dP), (w["q"], dQ)):
        proj = (jnp.einsum("ikz,zc->ikc", xn, wp, preferred_element_type=F32) + bp.astype(F32)).astype(dt).astype(F32)
        sg = jax.nn.sigmoid((jnp.einsum("ikz,zc->ikc", xn, wg, preferred_element_type=F32) + bg.astype(F32)).astype(dt).astype(F32))
        dv = dV[:, :N, :N].astype(F32).transpose(1, 2, 0)
        if transposed:
            dv = dv.transpose(1, 0, 2)
        dm = dm + jnp.sum(dv * sg * proj, axis=-1)
    return dm


def _param_cotangents(x, mask, p, equation, dy):
    _, vjp = jax.vjp(lambda pp: reference(x, mask, pp, equation=equation), p)
    return vjp(dy.astype(x.dtype))[0]


@functools.lru_cache(maxsize=None)
def make_triangle_multiplication(equation: str, cfg_items: Optional[tuple] = None):
    """Build the custom_vjp triangle multiplication op for one equation and config."""
    if equation not in EQUATIONS:
        raise ValueError(f"invalid equation {equation!r}, expected one of {EQUATIONS}")
    cfg = {**DEFAULT_CFG, **dict(cfg_items or ())}
    transposed = equation == EQ_IN

    @jax.custom_vjp
    def op(x, mask, params):
        w = split_params(params, equation, x.dtype)
        return _forward(x, mask.astype(x.dtype), w, transposed=transposed, cfg=cfg)[0]

    def op_fwd(x, mask, params):
        w = split_params(params, equation, x.dtype)
        y, (Pf, Qf, t3) = _forward(x, mask.astype(x.dtype), w, transposed=transposed, cfg=cfg)
        return y, (x, mask, params, Pf, Qf, t3)

    def op_bwd(res, dy):
        x, mask, params, Pf, Qf, t3 = res
        w = split_params(params, equation, x.dtype)
        dy = dy.astype(x.dtype)
        dx, dP, dQ = _backward(x, mask.astype(x.dtype), w, Pf, Qf, t3, dy, transposed=transposed, cfg=cfg)
        if jnp.issubdtype(mask.dtype, jnp.floating):
            dmask = _mask_cotangent(x, mask, w, dP, dQ, transposed=transposed).astype(mask.dtype)
        else:
            dmask = np.zeros(mask.shape, dtype=jax.float0)
        return dx, dmask, _param_cotangents(x, mask, params, equation, dy)

    op.defvjp(op_fwd, op_bwd)
    return op


def triangle_multiplication(x, mask, params, *, equation, cfg: Optional[dict] = None):
    """Apply fused triangle multiplication to pair activations x [N, N, CZ]."""
    op = make_triangle_multiplication(equation, tuple(sorted((cfg or {}).items())))
    return op(x, mask, params)


def reference(x, mask, p, *, equation, compute_dtype=None, precision=None):
    """Op-by-op replica of upstream's `_fused_triangle_multiplication` in plain JAX."""
    dt = x.dtype
    cd = compute_dtype or dt

    def ln(v, s, o):
        v32 = v.astype(F32)
        mean = jnp.mean(v32, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(v32), axis=-1, keepdims=True) - jnp.square(mean)
        return ((v32 - mean) * jax.lax.rsqrt(var + LN_EPS) * s.astype(F32) + o.astype(F32)).astype(cd)

    def linear(v, name):
        wgt = p[name]["weights"].astype(dt).astype(cd); b = p[name]["bias"].astype(dt).astype(cd)
        return jnp.einsum("...c,cd->...d", v, wgt, precision=precision) + b
    C = p["projection"]["weights"].shape[1] // 2
    m = mask.astype(cd)[..., None]
    left_act = ln(x.astype(cd), p["left_norm_input"]["scale"], p["left_norm_input"]["offset"])
    proj_act = m * linear(left_act, "projection")
    proj_act = proj_act * jax.nn.sigmoid(linear(left_act, "gate"))
    left, right = proj_act[:, :, :C], proj_act[:, :, C:]
    act = jnp.einsum(equation, left, right, precision=precision)
    act = ln(act, p["center_norm"]["scale"], p["center_norm"]["offset"])
    act = linear(act, "output_projection")
    gate = linear(left_act, "gating_linear")
    return (act * jax.nn.sigmoid(gate)).astype(cd)
