"""Pallas kernels for common_modules.LayerNorm in ColabDesign's AlphaFold.

The backward kernel computes only the input gradient. Scale and offset gradients use plain JAX.
Results are close to haiku's but not bit-identical. Unsupported calls fall back to upstream.

The math follows haiku LayerNorm, and the forward pass uses haiku's operation order.
"""
from __future__ import annotations

import collections
import functools

try:
    import jax
    import jax.numpy as jnp
except Exception:  # pragma: no cover
    jax = jnp = None
try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
except Exception:  # noqa: BLE001
    pl = plgpu = None

NAME = "ln"
IMPL = "ln_pallas@kit"
MARKER = "_colabdesign_opt_layers_ln"
NUMERICS = "precision"
EXPECTED_FALLBACKS = ("channels_not_pow2",)
PRECISION = "none"
MIN_C, MAX_C = 32, 1024

_CP = (getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams", None)) if plgpu is not None else None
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


def _tile(C: int):
    """Return (rows per program, num_warps) for C channels."""
    bm = max(8, min(128, 8192 // C))
    nw = 4 if bm * C <= 8192 else 8
    return bm, nw


def _fwd_kernel(x_ref, s_ref, b_ref, y_ref, *, eps: float, bm: int, C: int, M: int, fast_var: bool):
    i = pl.program_id(0)
    rows = i * bm + jnp.arange(bm)
    rmask = (rows < M)[:, None]
    idx = (pl.dslice(i * bm, bm), pl.dslice(0, C))
    x = _load(x_ref, idx, mask=rmask, other=0.0).astype(jnp.float32)
    mu = jnp.sum(x, axis=1, keepdims=True) * (1.0 / C)
    xc = x - mu
    if fast_var:  # haiku use_fast_variance: E[x^2] - E[x]^2.
        var = jnp.sum(x * x, axis=1, keepdims=True) * (1.0 / C) - mu * mu
    else:
        var = jnp.sum(xc * xc, axis=1, keepdims=True) * (1.0 / C)
    r = jax.lax.rsqrt(var + eps)
    sc = _load(s_ref, (pl.dslice(0, C),))[None, :]
    of = _load(b_ref, (pl.dslice(0, C),))[None, :]
    y = (sc * r) * xc + of
    _store(y_ref, idx, y.astype(y_ref.dtype), mask=rmask)


def _bwd_kernel(x_ref, dy_ref, s_ref, dx_ref, *, eps: float, bm: int, C: int, M: int, fast_var: bool):
    i = pl.program_id(0)
    rows = i * bm + jnp.arange(bm)
    rmask = (rows < M)[:, None]
    idx = (pl.dslice(i * bm, bm), pl.dslice(0, C))
    x = _load(x_ref, idx, mask=rmask, other=0.0).astype(jnp.float32)
    dy = _load(dy_ref, idx, mask=rmask, other=0.0).astype(jnp.float32)
    mu = jnp.sum(x, axis=1, keepdims=True) * (1.0 / C)
    xc = x - mu
    if fast_var:
        var = jnp.sum(x * x, axis=1, keepdims=True) * (1.0 / C) - mu * mu
    else:
        var = jnp.sum(xc * xc, axis=1, keepdims=True) * (1.0 / C)
    r = jax.lax.rsqrt(var + eps)
    xhat = xc * r
    g = dy * _load(s_ref, (pl.dslice(0, C),))[None, :]
    mg = jnp.sum(g, axis=1, keepdims=True) * (1.0 / C)
    mgx = jnp.sum(g * xhat, axis=1, keepdims=True) * (1.0 / C)
    dx = r * (g - mg - xhat * mgx)
    _store(dx_ref, idx, dx.astype(dx_ref.dtype), mask=rmask)


def _fwd_2d(x2, scale, offset, eps, fast_var):
    M, C = x2.shape
    bm, nw = _tile(C)
    kern = functools.partial(_fwd_kernel, eps=eps, bm=bm, C=C, M=M, fast_var=fast_var)
    return pl.pallas_call(kern, grid=(pl.cdiv(M, bm),), out_shape=jax.ShapeDtypeStruct((M, C), x2.dtype),
                          compiler_params=_CP(num_warps=nw, num_stages=2), name=f"ln_fwd_c{C}")(x2, scale, offset)


def _bwd_2d(x2, dy2, scale, eps, fast_var):
    M, C = x2.shape
    bm, nw = _tile(C)
    kern = functools.partial(_bwd_kernel, eps=eps, bm=bm, C=C, M=M, fast_var=fast_var)
    return pl.pallas_call(kern, grid=(pl.cdiv(M, bm),), out_shape=jax.ShapeDtypeStruct((M, C), x2.dtype),
                          compiler_params=_CP(num_warps=nw, num_stages=2), name=f"ln_bwd_c{C}")(x2, dy2, scale)


@(functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4)) if getattr(jax, "custom_vjp", None) else (lambda f: f))
def layer_norm_2d(x2, scale, offset, eps, fast_var):
    """Apply LayerNorm over the last axis of x2 [M, C], with f32 [C] scale and offset."""
    return _fwd_2d(x2, scale, offset, eps, fast_var)


def _ln_fwd(x2, scale, offset, eps, fast_var):
    return _fwd_2d(x2, scale, offset, eps, fast_var), (x2, scale, offset)


def _ln_bwd(eps, fast_var, res, dy):
    x2, scale, offset = res
    dx = _bwd_2d(x2, dy, scale, eps, fast_var)
    # Under jit, XLA drops the scale and offset gradients if they are unused.
    xf = x2.astype(jnp.float32)
    mu = jnp.mean(xf, axis=1, keepdims=True)
    var = (jnp.mean(xf * xf, axis=1, keepdims=True) - mu * mu) if fast_var else jnp.mean(jnp.square(xf - mu), axis=1, keepdims=True)
    xhat = (xf - mu) * jax.lax.rsqrt(var + eps)
    dyf = dy.astype(jnp.float32)
    return dx, jnp.sum(dyf * xhat, axis=0), jnp.sum(dyf, axis=0)


if hasattr(layer_norm_2d, "defvjp"):
    layer_norm_2d.defvjp(_ln_fwd, _ln_bwd)


def layer_norm(x, scale, offset, eps=1e-5, fast_var=False):
    C = x.shape[-1]
    return layer_norm_2d(x.reshape(-1, C), scale, offset, eps, fast_var).reshape(x.shape)


def reference_layer_norm(x, scale, offset, eps=1e-5, fast_var=False):
    """Compute haiku's LayerNorm in f32, in haiku's operation order."""
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    if fast_var:
        var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True) - jnp.square(mu)
    else:
        var = jnp.var(xf, axis=-1, keepdims=True)
    inv = scale * jax.lax.rsqrt(var + eps)
    y = inv * (xf - mu) + offset
    return y.astype(x.dtype)


def _eligibility(self, x):
    """Return None if the kernel handles this call, else the fallback reason."""
    if jax.default_backend() != "gpu":
        return "platform"
    if x.ndim < 2:
        return "rank"
    axis = tuple(a % x.ndim for a in (self.axis if isinstance(self.axis, (tuple, list)) else (self.axis,)))
    if axis != (x.ndim - 1,):
        return "axis"
    pa = self.param_axis[0] % x.ndim if self.param_axis else x.ndim - 1
    if pa != x.ndim - 1:
        return "param_axis"
    C = int(x.shape[-1])
    if C < MIN_C or C > MAX_C or (C & (C - 1)):
        return "channels_not_pow2" if (C & (C - 1)) else "channels_range"
    if x.dtype not in (jnp.bfloat16, jnp.float32):
        return "dtype"
    return None


def _ln_call(self, x, stock_call):
    """Implement common_modules.LayerNorm.__call__ with the Pallas kernels.

    Fall back to upstream for calls the kernels do not support.
    """
    import haiku as hk
    why = _eligibility(self, x)
    if why is not None:
        _CENSUS["fallback"][why] += 1
        return stock_call(self, x)
    C = int(x.shape[-1])
    pdt = jnp.float32  # Upstream creates these parameters in f32 because it casts the input to f32 first.
    scale = hk.get_parameter("scale", (C,), pdt, init=self.scale_init) if self._temp_create_scale else jnp.ones((C,), pdt)
    offset = hk.get_parameter("offset", (C,), pdt, init=self.offset_init) if self._temp_create_offset else jnp.zeros((C,), pdt)
    fast_var = bool(getattr(self, "use_fast_variance", False))
    _CENSUS["served"][f"C{C}x{'bf16' if x.dtype == jnp.bfloat16 else 'f32'}"] += 1
    return layer_norm(x, scale.astype(jnp.float32), offset.astype(jnp.float32), float(self.eps), fast_var)

def install() -> dict:
    """Replace common_modules.LayerNorm with a subclass that uses the kernels.

    Call before the model is traced. Parameters keep their haiku scopes and names.
    """
    _require()
    from colabdesign.af.alphafold.model import common_modules
    A = common_modules.LayerNorm
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class LayerNorm(A):                             # noqa: D101
            _stock_cls = A

            def __call__(self, x):
                return _ln_call(self, x, stock_call)
        setattr(LayerNorm, MARKER, True)
        LayerNorm.__qualname__ = "LayerNorm"
        LayerNorm.__module__ = A.__module__
        _STATE["stock_cls"] = A
        common_modules.LayerNorm = LayerNorm
    _STATE["installed"] = True
    _register_exit_line()
    return {"lever": NAME, "impl": IMPL, "numerics": NUMERICS, "precision": PRECISION}


def uninstall() -> None:
    import sys
    common_modules = sys.modules.get("colabdesign.af.alphafold.model.common_modules")
    A = getattr(common_modules, "LayerNorm", None) if common_modules else None
    if A is not None and getattr(A, MARKER, False):
        common_modules.LayerNorm = A._stock_cls
    _STATE["installed"] = False


def installed() -> bool:
    return bool(_STATE["installed"])


def stock_class():
    from colabdesign.af.alphafold.model import common_modules
    A = common_modules.LayerNorm
    return A._stock_cls if getattr(A, MARKER, False) else A


def census() -> dict:
    return {"served": int(sum(_CENSUS["served"].values())), "fallback": int(sum(_CENSUS["fallback"].values())),
            "shapes": dict(_CENSUS["served"]), "fallback_by": dict(_CENSUS["fallback"])}


class Refusal(RuntimeError):
    """Raised by install() when the kernels cannot run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    """Check that JAX, a GPU backend and the Pallas Triton lowering are available."""
    problems = []
    if jax is None:
        raise Refusal(f"lever {NAME}: failed to import jax")
    try:
        if jax.default_backend() != "gpu":
            problems.append(f"requires a GPU backend, got {jax.default_backend()}")
    except Exception as e:                                            # noqa: BLE001
        problems.append(f"backend: {e!r}")
    if pl is None or not hasattr(pl, "pallas_call") or _CP is None:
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
    try:
        from . import register_exit_line
        register_exit_line(NAME, lever_line)
    except (ImportError, ValueError):
        pass
