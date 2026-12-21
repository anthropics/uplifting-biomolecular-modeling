"""Fused Transition (LayerNorm, Linear, activation, Linear) as a Pallas GPU kernel.

The [M, F] hidden activation never reaches HBM. The ReLU form follows
alphafold.model.modules.Transition: Jumper 2021 Alg. 9 / 15. The SwiGLU form follows the AlphaFold
3 family.

The kernel's output is not bit-identical to upstream XLA's.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

_CP = getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams")
F32, BF16 = jnp.float32, jnp.bfloat16
LN_EPS = 1e-5
ACTIVATIONS = ("relu", "swiglu")
F32_PRECISIONS = ("tf32", "tf32r", "ieee")
INT32_LIMIT = 2**31
DEFAULT_CFG = dict(t=64, tf=64, num_warps=4, num_stages=2)
ELEMENTS_GE_2P31 = "elements_ge_2p31"

_PL_LOAD, _PL_STORE = getattr(pl, "load", None), getattr(pl, "store", None)  # Older jax has pl.load and pl.store.


def _load(ref, idx, mask=None, other=None):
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


class NotServed(ValueError):
    """Unsupported input, with the reason in `kind`."""

    def __init__(self, kind, detail=""):
        self.kind, self.detail = kind, detail
        super().__init__(f"mlp_transition: {kind}" + (f" — {detail}" if detail else ""))


def round_to_tf32(x):
    """Round x to the nearest tf32 value, stored as f32."""
    u = jax.lax.bitcast_convert_type(x.astype(F32), jnp.uint32)
    is_special = (u & jnp.uint32(0x7F800000)) == jnp.uint32(0x7F800000)
    r = (u + jnp.uint32(0x00001000)) & jnp.uint32(0xFFFFE000)
    return jax.lax.bitcast_convert_type(jnp.where(is_special, u, r), F32)


def _dot(a, b, f32p):
    if a.dtype == F32:
        if f32p == "ieee":
            return jnp.dot(a, b, preferred_element_type=F32, precision=jax.lax.Precision.HIGHEST)
        if f32p == "tf32r":
            a, b = round_to_tf32(a), round_to_tf32(b)
        return jnp.dot(a, b, preferred_element_type=F32, precision=jax.lax.Precision.DEFAULT)
    return jnp.dot(a, b, preferred_element_type=F32)


def _layer_norm(x, scale, offset, eps, fast_variance):
    """Apply LayerNorm to x [T, C] in f32 using hk.LayerNorm's own expression."""
    mean = jnp.mean(x, axis=1, keepdims=True)
    if fast_variance:
        var = jnp.mean(x * x, axis=1, keepdims=True) - mean * mean
    else:
        xc = x - mean
        var = jnp.mean(xc * xc, axis=1, keepdims=True)
    inv = scale[None, :] * jax.lax.rsqrt(var + eps)
    return inv * (x - mean) + offset[None, :]


def _kernel(*refs, nf, tf, t, m_rows, eps, activation, fast_variance, has_b1, has_b2, sentinel, f32p, cdt):
    it = iter(refs)
    x_ref, s_ref, o_ref, w1_ref = next(it), next(it), next(it), next(it)
    wb_ref = next(it) if activation == "swiglu" else None
    b1_ref = next(it) if has_b1 else None
    w2_ref = next(it)
    b2_ref = next(it) if has_b2 else None
    out_ref = next(it)
    flag_ref = next(it) if sentinel else None

    rows = pl.program_id(0) * t + jnp.arange(t, dtype=jnp.int32)
    valid = rows < m_rows
    x = _load(x_ref, (slice(None), slice(None)), mask=valid[:, None], other=0.0).astype(F32)  # [T, C]
    xn = _layer_norm(x, s_ref[...], o_ref[...], eps, fast_variance).astype(cdt)
    T, C = x.shape

    def body(f, acc):
        fs = pl.ds(f * tf, tf)
        a = _dot(xn, w1_ref[:, fs], f32p)
        if has_b1:
            a = a + b1_ref[fs][None, :]
        if activation == "relu":
            h = jnp.where(a <= 0.0, 0.0, a)  # This form propagates NaN.
        else:  # SwiGLU: swish(a) * (xn @ wb).
            h = a * jax.nn.sigmoid(a) * _dot(xn, wb_ref[:, fs], f32p)
        return acc + _dot(h.astype(cdt), w2_ref[fs, :], f32p)

    acc = jax.lax.fori_loop(0, nf, body, jnp.zeros((T, C), F32))
    if has_b2:
        acc = acc + b2_ref[...][None, :]
    if sentinel:
        bad = jnp.logical_and(jnp.logical_not(jnp.isfinite(acc)), valid[:, None])
        flag_ref[...] = jnp.sum(bad.astype(jnp.int32), dtype=jnp.int32).reshape((1,))
    _store(out_ref, (slice(None), slice(None)), acc.astype(out_ref.dtype), mask=valid[:, None])


def _is_pow2(n):
    return n >= 1 and (n & (n - 1)) == 0


def supported(x_shape, x_dtype, c_hidden, cfg=None, activation="relu"):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    C = int(x_shape[-1])
    if activation not in ACTIVATIONS:
        return False, f"activation:{activation}"
    if jnp.dtype(x_dtype) not in (jnp.dtype(BF16), jnp.dtype(F32)):
        return False, f"dtype:{jnp.dtype(x_dtype).name}"
    if not _is_pow2(C) or not (16 <= C <= 256):  # Triton block shapes must be powers of two.
        return False, f"c:{C}"
    if not (_is_pow2(cfg["t"]) and _is_pow2(cfg["tf"]) and cfg["t"] >= 16 and cfg["tf"] >= 16):
        return False, f"tile:{cfg['t']}|{cfg['tf']}"
    if int(c_hidden) % cfg["tf"]:
        return False, f"f:{c_hidden}%{cfg['tf']}"
    M = 1
    for d in x_shape[:-1]:
        M *= int(d)
    if M * C >= INT32_LIMIT:
        return False, ELEMENTS_GE_2P31
    return True, "ok"


def fused_transition(
    x,
    ln_scale,
    ln_offset,
    w1,
    w2,
    b1=None,
    b2=None,
    *,
    activation="relu",
    eps=LN_EPS,
    fast_variance=False,
    cfg=None,
    f32_precision=None,
    sentinel=False,
    interpret=False,
):
    """Apply the fused transition to x [..., C].

    For swiglu, w1 is [C, 2F] or [C, 2, F] and b1 must be None. f32 inputs require `f32_precision`.
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    C = int(x.shape[-1])
    if activation == "swiglu":
        if w1.ndim == 3:
            wa, wb = w1[:, 0, :], w1[:, 1, :]
        else:
            F2 = w1.shape[1]
            wa, wb = w1[:, : F2 // 2], w1[:, F2 // 2 :]
        if b1 is not None:
            raise NotServed("swiglu_b1", "b1 must be None for the SwiGLU activation")
    else:
        wa, wb = w1, None
    F = int(wa.shape[1])
    ok, why = supported(x.shape, x.dtype, F, cfg, activation)
    if not ok:
        raise NotServed(why.split(":")[0] if why != ELEMENTS_GE_2P31 else why, why)
    dt = x.dtype
    is_f32 = jnp.dtype(dt) == jnp.dtype(F32)
    if is_f32 and f32_precision not in F32_PRECISIONS:
        raise NotServed(
            "precision_required", f"float32 activations require f32_precision, expected one of {F32_PRECISIONS}"
        )
    t, tf = int(cfg["t"]), int(cfg["tf"])
    lead = x.shape[:-1]
    M = 1
    for d in lead:
        M *= int(d)
    x2 = x.reshape(M, C)
    s = jnp.ones((C,), F32) if ln_scale is None else ln_scale.astype(F32)
    o = jnp.zeros((C,), F32) if ln_offset is None else ln_offset.astype(F32)
    full = lambda *shape: pl.BlockSpec(shape, lambda i: (0,) * len(shape))
    args, in_specs = [x2, s, o, wa.astype(dt)], [pl.BlockSpec((t, C), lambda i: (i, 0)), full(C), full(C), full(C, F)]
    if wb is not None:
        args.append(wb.astype(dt))
        in_specs.append(full(C, F))
    if b1 is not None:
        args.append(b1.astype(F32))
        in_specs.append(full(F))
    args.append(w2.astype(dt))
    in_specs.append(full(F, C))
    if b2 is not None:
        args.append(b2.astype(F32))
        in_specs.append(full(C))
    n_tiles = pl.cdiv(M, t)
    out_shape = [jax.ShapeDtypeStruct((M, C), dt)]
    out_specs = [pl.BlockSpec((t, C), lambda i: (i, 0))]
    if sentinel:
        out_shape.append(jax.ShapeDtypeStruct((n_tiles,), jnp.int32))
        out_specs.append(pl.BlockSpec((1,), lambda i: (i,)))
    kern = functools.partial(
        _kernel,
        nf=F // tf,
        tf=tf,
        t=t,
        m_rows=M,
        eps=eps,
        activation=activation,
        fast_variance=bool(fast_variance),
        has_b1=b1 is not None,
        has_b2=b2 is not None,
        sentinel=bool(sentinel),
        f32p=f32_precision,
        cdt=dt,
    )
    res = pl.pallas_call(
        kern,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        compiler_params=_CP(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"])),
        interpret=bool(interpret),
        name=f"mlp_transition_{activation}",
    )(*args)
    out = res[0].reshape(*lead, C)
    return (out, res[1]) if sentinel else out


def transition_reference(
    x,
    ln_scale,
    ln_offset,
    w1,
    w2,
    b1=None,
    b2=None,
    *,
    activation="relu",
    eps=LN_EPS,
    fast_variance=False,
    compute_dtype=F32,
    precision=None,
):
    """Compute the unfused transition in XLA as a reference.

    Weights are first rounded to x.dtype. When compute_dtype is bf16, intermediates are rounded as
    in alphafold common_modules.Linear.
    """
    cd, dt = compute_dtype, x.dtype
    stat = jnp.promote_types(cd, F32)
    x32 = x.astype(stat)
    C = x.shape[-1]
    s = (jnp.ones((C,)) if ln_scale is None else ln_scale).astype(stat)
    o = (jnp.zeros((C,)) if ln_offset is None else ln_offset).astype(stat)
    mean = jnp.mean(x32, -1, keepdims=True)
    var = (
        (jnp.mean(jnp.square(x32), -1, keepdims=True) - jnp.square(mean))
        if fast_variance
        else jnp.mean(jnp.square(x32 - mean), -1, keepdims=True)
    )
    xn = ((s * jax.lax.rsqrt(var + jnp.asarray(eps, stat))) * (x32 - mean) + o).astype(cd)
    up = lambda w: w.astype(dt).astype(cd)
    kw = dict(precision=precision) if jnp.dtype(cd) != jnp.dtype(BF16) else {}
    ein = lambda a, b: jnp.einsum("...c,cf->...f", a, b, **kw).astype(cd)
    if activation == "swiglu":
        if w1.ndim == 3:
            wa, wb = w1[:, 0, :], w1[:, 1, :]
        else:
            F2 = w1.shape[1]
            wa, wb = w1[:, : F2 // 2], w1[:, F2 // 2 :]
        h = (jax.nn.swish(ein(xn, up(wa))) * ein(xn, up(wb))).astype(cd)
    else:
        a = ein(xn, up(w1))
        if b1 is not None:
            a = (a + b1.astype(cd)).astype(cd)
        h = jax.nn.relu(a)
    out = ein(h, up(w2))
    if b2 is not None:
        out = (out + b2.astype(cd)).astype(cd)
    return out


def make_transition_op(
    *, activation="relu", eps=LN_EPS, fast_variance=False, cfg=None, f32_precision=None, interpret=False, bwd=None
):
    """Return the fused transition as a custom_vjp op.

    The backward pass raises if `bwd` is None, and otherwise differentiates `transition_reference`.
    """
    kw = dict(activation=activation, eps=eps, fast_variance=fast_variance)

    @jax.custom_vjp
    def op(x, ln_scale, ln_offset, w1, w2, b1, b2):
        return fused_transition(
            x, ln_scale, ln_offset, w1, w2, b1, b2, cfg=cfg, f32_precision=f32_precision, interpret=interpret, **kw
        )

    def fwd(x, ln_scale, ln_offset, w1, w2, b1, b2):
        return op(x, ln_scale, ln_offset, w1, w2, b1, b2), (x, ln_scale, ln_offset, w1, w2, b1, b2)

    def bwd_fn(res, g):
        if bwd is None:
            raise NotServed(
                "backward_not_built",
                "the fused transition is forward-only. Use make_transition_op(bwd='reference') for gradients",
            )
        x, ln_scale, ln_offset, w1, w2, b1, b2 = res
        ref = lambda *a: transition_reference(*a, compute_dtype=F32, **kw).astype(x.dtype)
        _, vjp = jax.vjp(ref, x, ln_scale, ln_offset, w1, w2, b1, b2)
        return vjp(g)

    op.defvjp(fwd, bwd_fn)
    return op


def traffic_model(m_rows, c, f, itemsize=2):
    """Estimate HBM bytes and FLOPs, fused versus upstream XLA."""
    xc, hf = m_rows * c * itemsize, m_rows * f * itemsize
    stock = dict(ln=2 * xc, slice=2 * xc, gemm1=xc + hf, bias_relu=2 * hf, gemm2=hf + xc, bias_dus=2 * xc)
    fused = 2 * xc + 2 * c * f * itemsize
    return dict(
        stock_bytes=sum(stock.values()), stock_parts=stock, fused_bytes=fused, flops=4 * m_rows * c * f, hidden_bytes=hf
    )
