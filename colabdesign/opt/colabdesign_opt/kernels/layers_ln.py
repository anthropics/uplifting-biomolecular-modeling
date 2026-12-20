"""Fused Pallas LayerNorm kernels for ColabDesign's `common_modules.LayerNorm`.

The kernels live in opt_core. Math follows haiku LayerNorm with f32 statistics. Results are close to
upstream's but not bitwise identical.
"""

from __future__ import annotations

import collections

try:  # Keep the module importable without JAX.
    import jax
    import jax.numpy as jnp
except Exception:  # pragma: no cover
    jax = jnp = None
try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu
except Exception:  # noqa: BLE001
    pl = plgpu = None

from . import provider  # noqa: E402

NAME = "ln"
IMPL = provider.kernel_word(NAME)
ORIGIN = "core"
MARKER = "_colabdesign_opt_layers_ln"
NUMERICS = "precision"
EXPECTED_FALLBACKS = ("channels_not_pow2", "channels_range", "rank", "axis", "param_axis", "dtype")
PRECISION = "none"
MIN_C, MAX_C = 32, 1024

_CP = (
    (getattr(plgpu, "TritonCompilerParams", None) or getattr(plgpu, "CompilerParams", None))
    if plgpu is not None
    else None
)

_CENSUS = {"served": collections.Counter(), "fallback": collections.Counter()}
_STATE = {"installed": False, "stock_cls": None, "K": None}  # K: kernel module selected at install.


def _resolve(x):
    """Return (kernel module or None, fallback reason) for this input's shape and dtype."""
    C = int(x.shape[-1])
    n = int(x.shape[-2]) if x.ndim >= 3 else int(x.shape[0])
    dt = "bf16" if x.dtype == jnp.bfloat16 else "f32"
    if x.ndim >= 3 and int(x.shape[-3]) == int(x.shape[-2]):
        shape = dict(unit=("tmpl" if C == 64 else "pair"), c=C)
    elif x.ndim >= 3:
        shape = dict(unit="msa", c=C, n_seq=int(x.shape[-3]))
    else:
        shape = dict(unit="single", c=C)
    K, _cfg = provider.resolve(NAME, n, dt, **shape)
    return K, (None if K is not None else provider.fallback_word(NAME, n, dt, **shape))


def _eligibility(self, x):
    """Return None if this call is eligible for the kernel, else the fallback reason."""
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
    """Apply LayerNorm as in common_modules.LayerNorm.__call__, using Pallas kernels if eligible."""
    import haiku as hk

    why = _eligibility(self, x)
    if why is not None:
        _CENSUS["fallback"][why] += 1
        return stock_call(self, x)
    C = int(x.shape[-1])
    K, cell_word = _resolve(x)
    if K is None:
        _CENSUS["fallback"][cell_word] += 1
        return stock_call(self, x)
    pdt = jnp.float32  # Upstream creates f32 parameters.
    scale = (
        hk.get_parameter("scale", (C,), pdt, init=self.scale_init) if self._temp_create_scale else jnp.ones((C,), pdt)
    )
    offset = (
        hk.get_parameter("offset", (C,), pdt, init=self.offset_init)
        if self._temp_create_offset
        else jnp.zeros((C,), pdt)
    )
    fast_var = bool(getattr(self, "use_fast_variance", False))  # Some instances use var = E[x^2] - E[x]^2.
    _CENSUS["served"][f"C{C}x{'bf16' if x.dtype == jnp.bfloat16 else 'f32'}"] += 1
    return K.layer_norm(x, scale.astype(jnp.float32), offset.astype(jnp.float32), float(self.eps), fast_var)


def install() -> dict:
    """Rebind `common_modules.LayerNorm` to a kernel-backed subclass.

    Call before the model is traced.
    """
    _require()
    try:
        _STATE["K"] = provider.admit(NAME)
    except provider.ProviderRefusal as e:
        raise Refusal(f"lever {NAME}: {e}") from None
    from colabdesign.af.alphafold.model import common_modules

    A = common_modules.LayerNorm
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class LayerNorm(A):  # noqa: D101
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
    return {
        "lever": NAME,
        "impl": IMPL,
        "origin": ORIGIN,
        "numerics": NUMERICS,
        "precision": PRECISION,
        "row": provider.bound_row(NAME),
        "word": provider.BINDINGS[NAME].word,
        "provider": provider.provider_word(),
    }


def uninstall() -> None:
    import sys

    common_modules = sys.modules.get("colabdesign.af.alphafold.model.common_modules")
    A = getattr(common_modules, "LayerNorm", None) if common_modules else None
    if A is not None and getattr(A, MARKER, False):
        common_modules.LayerNorm = A._stock_cls
    _STATE["installed"] = False
    _STATE["K"] = None


def installed() -> bool:
    return bool(_STATE["installed"])


def stock_class():
    from colabdesign.af.alphafold.model import common_modules

    A = common_modules.LayerNorm
    return A._stock_cls if getattr(A, MARKER, False) else A


def census() -> dict:
    return {
        "served": int(sum(_CENSUS["served"].values())),
        "fallback": int(sum(_CENSUS["fallback"].values())),
        "shapes": dict(_CENSUS["served"]),
        "fallback_by": dict(_CENSUS["fallback"]),
    }


class Refusal(RuntimeError):
    """Raised by install() when the kernels cannot run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    """Check that JAX, a GPU backend and the Pallas Triton lowering are available."""
    problems = []
    if jax is None:
        raise Refusal(f"{NAME}: could not import jax")
    try:
        if jax.default_backend() != "gpu":
            problems.append(f"backend={jax.default_backend()} (gpu required)")
    except Exception as e:  # noqa: BLE001
        problems.append(f"backend: {e!r}")
    if pl is None or not hasattr(pl, "pallas_call") or _CP is None:
        problems.append("Pallas's Triton backend is not available")
    if problems:
        raise Refusal(f"lever {NAME}: " + "; ".join(problems))


def evidence() -> dict:
    c = census()
    return {
        "lever": NAME,
        "line_name": NAME,
        "installed": bool(_STATE["installed"]),
        "impl": IMPL,
        "origin": ORIGIN,
        "numerics": NUMERICS,
        "precision": PRECISION,
        **c,
        "binding": provider.report(NAME),
    }


def off_line(reason: str) -> str:
    from opt_core import report as _r
    from ..names import TAG

    return _r.lever_line(TAG, NAME, "off", reason=reason, impl=IMPL, origin=ORIGIN)


def lever_line() -> str:
    from opt_core import report as _r
    from ..names import TAG

    if not _STATE["installed"]:
        return off_line("not_installed")
    c = census()
    shapes = ",".join(f"{k}:{v}" for k, v in sorted(c["shapes"].items())) or "none"
    fb = ",".join(f"{k}:{v}" for k, v in sorted(c["fallback_by"].items())) or "none"
    return _r.lever_line(
        TAG, NAME, "on", ("numerics", NUMERICS), ("precision", PRECISION), ("served", c["served"]),
        ("fallback", c["fallback"]), ("fallback_by", fb), ("shapes", shapes), *provider.facts(NAME).items(),
        impl=IMPL,
        origin=ORIGIN,
    )


def _register_exit_line() -> None:
    try:
        from . import register_exit_line

        register_exit_line(NAME, lever_line)
    except (ImportError, ValueError):
        pass
