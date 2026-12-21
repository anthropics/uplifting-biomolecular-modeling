"""Fused Pallas kernels for AlphaFold's Transition: LayerNorm, Linear, ReLU, Linear.

Follows modules.Transition, Suppl. Alg. 9 / 15. The forward pass runs as one kernel over row tiles,
so the hidden activation never reaches HBM. Outputs are close to upstream's but not
bitwise identical.
"""
from __future__ import annotations

import collections
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

NAME = "transition"
IMPL = "transition_pallas@kit"
MARKER = "_colabdesign_opt_layers_transition"
NUMERICS = "precision" 
PRECISION = "bf16"
EXPECTED_FALLBACKS = ()
SERVED_C = (64, 128, 256)
HIDDEN_CHUNK = 128  # The hidden width must be a multiple of this chunk size.

_CP = getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams")
_PL_LOAD, _PL_STORE = getattr(pl, "load", None), getattr(pl, "store", None)

_CENSUS = {"served": collections.Counter(), "fallback": collections.Counter()}
_STATE = {"installed": False, "stock_cls": None}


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


def _tiles(C: int, H: int):
    """Return (rows per program, hidden chunk width, num_warps)."""
    if C <= 64:
        return 128, HIDDEN_CHUNK, 4
    if C <= 128:
        return 64, HIDDEN_CHUNK, 4
    return 64, HIDDEN_CHUNK, 8


def _bf16_round(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _ln_rows(x, sc, of, eps, C):
    """Apply LayerNorm to each row in f32, using haiku's formula.

    Keep the summation order, since it affects the results.
    """
    xp = x.reshape(x.shape[0], C // 2, 2)
    mu = jnp.sum(jnp.sum(xp, axis=2), axis=1, keepdims=True) * (1.0 / C)
    xc = x - mu
    cp = (xc * xc).reshape(x.shape[0], C // 2, 2)
    var = jnp.sum(jnp.sum(cp, axis=2), axis=1, keepdims=True) * (1.0 / C)
    r = jax.lax.rsqrt(var + eps)
    return (sc * r) * xc + of, xc, r


def _fwd_kernel(x_ref, sc_ref, of_ref, w1_ref, b1_ref, w2_ref, b2_ref, o_ref, *, eps, bm, bh, C, H, M):
    i = pl.program_id(0)
    rows = i * bm + jnp.arange(bm)
    rmask = (rows < M)[:, None]
    ridx = (pl.dslice(i * bm, bm), pl.dslice(0, C))
    x = _load(x_ref, ridx, mask=rmask, other=0.0).astype(jnp.float32)
    sc = _load(sc_ref, (pl.dslice(0, C),))[None, :]
    of = _load(of_ref, (pl.dslice(0, C),))[None, :]
    xn, _, _ = _ln_rows(x, sc, of, eps, C)
    xn16 = xn.astype(jnp.bfloat16)
    acc = jnp.zeros((bm, C), jnp.float32)
    for j in range(H // bh):
        w1 = _load(w1_ref, (pl.dslice(0, C), pl.dslice(j * bh, bh)))
        b1 = _load(b1_ref, (pl.dslice(j * bh, bh),)).astype(jnp.float32)[None, :]
        h = pl.dot(xn16, w1).astype(jnp.float32)
        h = _bf16_round(_bf16_round(h) + b1)  # Round as upstream does: after the matmul, then after the bias add.
        h = jnp.where(h <= 0.0, 0.0, h)  # ReLU that propagates NaN.
        w2 = _load(w2_ref, (pl.dslice(j * bh, bh), pl.dslice(0, C)))             # bf16 [bh, C]
        acc += pl.dot(h.astype(jnp.bfloat16), w2).astype(jnp.float32)
    b2 = _load(b2_ref, (pl.dslice(0, C),)).astype(jnp.float32)[None, :]
    out = _bf16_round(acc) + b2
    _store(o_ref, ridx, out.astype(o_ref.dtype), mask=rmask)


def _bwd_kernel(x_ref, dy_ref, sc_ref, of_ref, w1_ref, b1_ref, w2_ref, dx_ref, *, eps, bm, bh, C, H, M):
    i = pl.program_id(0)
    rows = i * bm + jnp.arange(bm)
    rmask = (rows < M)[:, None]
    ridx = (pl.dslice(i * bm, bm), pl.dslice(0, C))
    x = _load(x_ref, ridx, mask=rmask, other=0.0).astype(jnp.float32)
    dy16 = _load(dy_ref, ridx, mask=rmask, other=0.0).astype(jnp.bfloat16)
    sc = _load(sc_ref, (pl.dslice(0, C),))[None, :]
    of = _load(of_ref, (pl.dslice(0, C),))[None, :]
    xn, xc, r = _ln_rows(x, sc, of, eps, C)
    xn16 = xn.astype(jnp.bfloat16)
    dxn = jnp.zeros((bm, C), jnp.float32)
    for j in range(H // bh):
        w1 = _load(w1_ref, (pl.dslice(0, C), pl.dslice(j * bh, bh)))
        b1 = _load(b1_ref, (pl.dslice(j * bh, bh),)).astype(jnp.float32)[None, :]
        h = pl.dot(xn16, w1).astype(jnp.float32)
        h = _bf16_round(_bf16_round(h) + b1)
        w2 = _load(w2_ref, (pl.dslice(j * bh, bh), pl.dslice(0, C)))
        dh = pl.dot(dy16, w2, trans_b=True).astype(jnp.float32)
        dh = jnp.where(h > 0.0, _bf16_round(dh), 0.0)
        dxn += pl.dot(dh.astype(jnp.bfloat16), w1, trans_b=True).astype(jnp.float32)
    g = _bf16_round(dxn) * sc
    xhat = xc * r
    mg = jnp.sum(g, axis=1, keepdims=True) * (1.0 / C)
    mgx = jnp.sum(g * xhat, axis=1, keepdims=True) * (1.0 / C)
    dx = r * (g - mg - xhat * mgx)
    _store(dx_ref, ridx, dx.astype(dx_ref.dtype), mask=rmask)


def _call_fwd(x2, scale, offset, w1, b1, w2, b2, eps):
    M, C = x2.shape
    H = w1.shape[1]
    bm, bh, nw = _tiles(C, H)
    kern = functools.partial(_fwd_kernel, eps=eps, bm=bm, bh=bh, C=C, H=H, M=M)
    return pl.pallas_call(kern, grid=(pl.cdiv(M, bm),), out_shape=jax.ShapeDtypeStruct((M, C), x2.dtype),
                          compiler_params=_CP(num_warps=nw, num_stages=2), name=f"transition_fwd_c{C}")(x2, scale, offset, w1, b1, w2, b2)


def _call_bwd(x2, dy, scale, offset, w1, b1, w2, eps):
    M, C = x2.shape
    H = w1.shape[1]
    bm, bh, nw = _tiles(C, H)
    kern = functools.partial(_bwd_kernel, eps=eps, bm=bm, bh=bh, C=C, H=H, M=M)
    return pl.pallas_call(kern, grid=(pl.cdiv(M, bm),), out_shape=jax.ShapeDtypeStruct((M, C), x2.dtype),
                          compiler_params=_CP(num_warps=nw, num_stages=2), name=f"transition_bwd_c{C}")(x2, dy, scale, offset, w1, b1, w2)


@functools.partial(jax.custom_vjp, nondiff_argnums=(7,))
def transition_2d(x2, scale, offset, w1, b1, w2, b2, eps):
    """Apply the fused Transition to a bf16 [M, C] array, with f32 LayerNorm scale and offset."""
    return _call_fwd(x2, scale, offset, w1, b1, w2, b2, eps)


def _t_fwd(x2, scale, offset, w1, b1, w2, b2, eps):
    return _call_fwd(x2, scale, offset, w1, b1, w2, b2, eps), (x2, scale, offset, w1, b1, w2, b2)


def _t_bwd(eps, res, dy):
    x2, scale, offset, w1, b1, w2, b2 = res
    dx = _call_bwd(x2, dy, scale, offset, w1, b1, w2, eps)
    # Parameter gradients in plain JAX, with upstream's formulas and dtypes.
    xn = reference_layer_norm(x2, scale, offset, eps)
    xf = x2.astype(jnp.float32); mu = jnp.mean(xf, axis=1, keepdims=True); xhat = (xf - mu) * jax.lax.rsqrt(jnp.var(xf, axis=1, keepdims=True) + eps)
    h = jnp.dot(xn, w1, preferred_element_type=jnp.float32).astype(x2.dtype) + b1
    hr = jax.nn.relu(h)
    dyf = dy
    dW2 = jnp.dot(hr.T, dyf, preferred_element_type=jnp.float32).astype(w2.dtype)
    db2 = jnp.sum(dyf.astype(jnp.float32), axis=0).astype(b2.dtype)
    dh = jnp.dot(dyf, w2.T, preferred_element_type=jnp.float32).astype(x2.dtype)
    dh = jnp.where(h > 0, dh, jnp.zeros_like(dh))
    dW1 = jnp.dot(xn.T, dh, preferred_element_type=jnp.float32).astype(w1.dtype)
    db1 = jnp.sum(dh.astype(jnp.float32), axis=0).astype(b1.dtype)
    dxn = jnp.dot(dh, w1.T, preferred_element_type=jnp.float32).astype(x2.dtype).astype(jnp.float32)
    dscale = jnp.sum(dxn * xhat, axis=0)
    doffset = jnp.sum(dxn, axis=0)
    return dx, dscale, doffset, dW1, db1, dW2, db2


transition_2d.defvjp(_t_fwd, _t_bwd)


def transition(x, scale, offset, w1, b1, w2, b2, eps=1e-5):
    """Apply the fused Transition to x of rank >= 2 over its last axis."""
    C = x.shape[-1]
    return transition_2d(x.reshape(-1, C), scale, offset, w1, b1, w2, b2, eps).reshape(x.shape)


def reference_layer_norm(x, scale, offset, eps=1e-5):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    return (scale * jax.lax.rsqrt(var + eps) * (xf - mu) + offset).astype(x.dtype)


def reference_transition(x, scale, offset, w1, b1, w2, b2, eps=1e-5):
    xn = reference_layer_norm(x, scale, offset, eps)
    h = jax.nn.relu(jnp.dot(xn, w1, preferred_element_type=jnp.float32).astype(x.dtype) + b1)
    return jnp.dot(h, w2, preferred_element_type=jnp.float32).astype(x.dtype) + b2


def _eligibility(act, C, H):
    if jax.default_backend() != "gpu":
        return "platform"
    if act.dtype != jnp.bfloat16:
        return "dtype_not_bf16"
    if C not in SERVED_C:
        return "channels"
    if H < HIDDEN_CHUNK or H % HIDDEN_CHUNK:
        return "intermediate_width"
    if act.ndim < 2:
        return "rank"
    return None


def _name_scope(name):
    import haiku as hk
    ns = getattr(hk, "name_scope", None) or hk.experimental.name_scope
    return ns(name)


def _transition_call(self, act, mask, stock_call):
    """Run Transition with upstream's parameters, using the fused kernels when supported."""
    import haiku as hk
    c, gc = self.config, self.global_config
    C = int(act.shape[-1])
    H = int(C * c.num_intermediate_factor)
    why = _eligibility(act, C, H)
    if why is not None:
        _CENSUS["fallback"][why] += 1
        return stock_call(self, act, mask)
    # Create parameters under upstream's names, scopes and dtypes.
    with _name_scope("input_layer_norm"):
        scale = hk.get_parameter("scale", (C,), jnp.float32, init=jnp.ones)
        offset = hk.get_parameter("offset", (C,), jnp.float32, init=jnp.zeros)
    w_init1 = hk.initializers.TruncatedNormal(stddev=float((2.0 / C) ** 0.5))
    w_init2 = hk.initializers.Constant(0.0) if gc.zero_init else hk.initializers.TruncatedNormal(stddev=float((1.0 / H) ** 0.5))
    with _name_scope("transition1"):
        w1 = hk.get_parameter("weights", (C, H), act.dtype, init=w_init1)
        b1 = hk.get_parameter("bias", (H,), act.dtype, init=hk.initializers.Constant(0.0))
    with _name_scope("transition2"):
        w2 = hk.get_parameter("weights", (H, C), act.dtype, init=w_init2)
        b2 = hk.get_parameter("bias", (C,), act.dtype, init=hk.initializers.Constant(0.0))
    _CENSUS["served"][f"C{C}"] += 1
    return transition(act, scale.astype(jnp.float32), offset.astype(jnp.float32), w1.astype(act.dtype), b1.astype(act.dtype),
                      w2.astype(act.dtype), b2.astype(act.dtype), 1e-5)


def install() -> dict:
    _require()
    from colabdesign.af.alphafold.model import modules
    A = modules.Transition
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class Transition(A):                    # noqa: D101
            _stock_cls = A

            def __call__(self, act, mask, *args, **kwargs):
                return _transition_call(self, act, mask, lambda s_, a_, m_: stock_call(s_, a_, m_, *args, **kwargs))
        setattr(Transition, MARKER, True)
        Transition.__qualname__ = "Transition"; Transition.__module__ = A.__module__
        _STATE["stock_cls"] = A
        modules.Transition = Transition
    _STATE["installed"] = True
    _register_exit_line()
    return {"lever": NAME, "impl": IMPL, "numerics": NUMERICS, "precision": PRECISION}


def uninstall() -> None:
    from colabdesign.af.alphafold.model import modules
    A = modules.Transition
    if getattr(A, MARKER, False):
        modules.Transition = A._stock_cls
    _STATE["installed"] = False


def installed() -> bool:
    return bool(_STATE["installed"])


def stock_class():
    from colabdesign.af.alphafold.model import modules
    A = modules.Transition
    return A._stock_cls if getattr(A, MARKER, False) else A


def census() -> dict:
    return {"served": int(sum(_CENSUS["served"].values())), "fallback": int(sum(_CENSUS["fallback"].values())),
            "shapes": dict(_CENSUS["served"]), "fallback_by": dict(_CENSUS["fallback"])}


class Refusal(RuntimeError):
    """Raised by install() when this optimization cannot run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    """Check for a GPU backend and Pallas Triton lowering."""
    problems = []
    try:
        if jax.default_backend() != "gpu":
            problems.append(f"requires a GPU backend, got {jax.default_backend()}")
    except Exception as e:                                            # noqa: BLE001
        problems.append(f"backend: {e!r}")
    if not hasattr(pl, "pallas_call") or _CP is None:
        problems.append("the Pallas Triton lowering (jax.experimental.pallas) is not available")
    if problems:
        raise Refusal(f"lever {NAME}: " + "; ".join(problems))


def evidence() -> dict:
    c = census()
    return {"lever": NAME, "line_name": NAME, "installed": bool(_STATE["installed"]), "impl": IMPL, "numerics": NUMERICS, "precision": PRECISION, **c}


def off_line(reason: str) -> str:
    from opt_core import report as _r
    from ..names import TAG
    return _r.lever_line(TAG, NAME, "off", reason=reason, impl=IMPL, origin="kit")


def lever_line() -> str:
    from opt_core import report as _r
    from ..names import TAG
    if not _STATE["installed"]:
        return off_line("not_installed")
    c = census()
    shapes = ",".join(f"{k}:{v}" for k, v in sorted(c["shapes"].items())) or "none"
    fb = ",".join(f"{k}:{v}" for k, v in sorted(c["fallback_by"].items())) or "none"
    return _r.lever_line(TAG, NAME, "on", ("numerics", NUMERICS), ("precision", PRECISION), ("served", c["served"]), ("fallback", c["fallback"]),
                         ("fallback_by", fb), ("shapes", shapes), impl=IMPL, origin="kit")


def _register_exit_line() -> None:
    """Register lever_line to be printed at exit, if the package supports it."""
    try:
        from . import register_exit_line
        register_exit_line(NAME, lever_line)
    except (ImportError, ValueError):
        pass
