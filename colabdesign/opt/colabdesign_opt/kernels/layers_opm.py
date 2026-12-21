"""Patch AlphaFold's OuterProductMean to avoid forming the outer-product intermediate.

Follows modules.OuterProductMean, Suppl. Alg. 10, as in
colabdesign/af/alphafold/model/modules.py:1100-1184. The kernel folds output_w into the right
projection, leaving one matmul that contracts over MSA depth times projection channels. Deep MSAs
and unsupported cases run upstream's code. Results are not bit-identical to upstream's.
"""

from __future__ import annotations

import collections

try:
    import jax
    import jax.numpy as jnp
    import haiku as hk
except Exception:  # pragma: no cover
    jax = jnp = hk = None

from . import provider  # noqa: E402

NAME = "opm_fold"
IMPL = provider.kernel_word(NAME)
ORIGIN = "core"
MARKER = "_colabdesign_opt_layers_opm_fold"
NUMERICS = "precision"
PRECISION = "tf32"
MAX_S = 32  # Maximum MSA depth, since this path costs more FLOPs than upstream for deep MSAs.

_CENSUS: "collections.Counter[str]" = collections.Counter()
_GATED: "collections.Counter[str]" = collections.Counter()
EXPECTED_FALLBACKS = ("gated_s_gt_32",)
_STATE = {"installed": False, "stock_cls": None, "K": None}


def _opm_call(self, act, mask, stock_call):
    """Run the patched OuterProductMean, or upstream's code if unsupported."""
    from colabdesign.af.alphafold.model import common_modules

    gc, c = self.global_config, self.config
    S, N = int(act.shape[0]), int(act.shape[1])
    if S > MAX_S:
        _GATED[f"gated_s_gt_{MAX_S}"] += 1
        return stock_call(self, act, mask)
    shape = dict(
        form="af2", c_m=int(act.shape[-1]), c=int(c.num_outer_channel), f=int(self.num_output_channel), n_seq=S
    )
    dt = "bf16" if act.dtype == jnp.bfloat16 else "f32"
    K, _cfg = provider.resolve(NAME, N, dt, **shape)
    if K is None:  # No kernel for this case, so run upstream's code.
        _GATED[provider.fallback_word(NAME, N, dt, **shape)] += 1
        return stock_call(self, act, mask)
    act = common_modules.LayerNorm([-1], True, True, name="layer_norm_input")(act)
    left_lin = common_modules.Linear(c.num_outer_channel, initializer="linear", name="left_projection")
    right_lin = common_modules.Linear(c.num_outer_channel, initializer="linear", name="right_projection")
    init_w = (
        hk.initializers.Constant(0.0) if gc.zero_init else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    )
    output_w = hk.get_parameter(
        "output_w",
        shape=(c.num_outer_channel, c.num_outer_channel, self.num_output_channel),
        dtype=act.dtype,
        init=init_w,
    )
    output_b = hk.get_parameter(
        "output_b", shape=(self.num_output_channel,), dtype=act.dtype, init=hk.initializers.Constant(0.0)
    )
    _CENSUS[f"S{S}xN{N}xc{int(c.num_outer_channel)}xF{int(self.num_output_channel)}"] += 1
    return K.outer_product_mean(act, mask, left_lin, right_lin, output_w, output_b)


def install() -> dict:
    """Replace modules.OuterProductMean with the patched subclass, idempotently.

    Call before the model is traced. Parameter names are unchanged.
    """
    _require()
    try:
        _STATE["K"] = provider.admit(NAME)
    except provider.ProviderRefusal as e:
        raise Refusal(f"lever {NAME}: {e}") from None
    from colabdesign.af.alphafold.model import modules

    A = modules.OuterProductMean
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class OuterProductMean(A):  # noqa: D101
            _stock_cls = A

            def __call__(self, act, mask):
                return _opm_call(self, act, mask, stock_call)

        setattr(OuterProductMean, MARKER, True)
        OuterProductMean.__qualname__ = "OuterProductMean"
        OuterProductMean.__module__ = A.__module__
        _STATE["stock_cls"] = A
        modules.OuterProductMean = OuterProductMean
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

    modules = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(modules, "OuterProductMean", None) if modules else None
    if A is not None and getattr(A, MARKER, False):
        modules.OuterProductMean = A._stock_cls
    _STATE["installed"] = False


def stock_class():
    """Return upstream's OuterProductMean class, whether or not patched."""
    from colabdesign.af.alphafold.model import modules

    A = modules.OuterProductMean
    return A._stock_cls if getattr(A, MARKER, False) else A


def installed() -> bool:
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    return bool(mods and getattr(getattr(mods, "OuterProductMean", None), MARKER, False))


def census() -> dict:
    return {
        "served": int(sum(_CENSUS.values())),
        "shapes": dict(_CENSUS),
        "fallback": int(sum(_GATED.values())),
        "fallback_by": dict(_GATED),
    }


class Refusal(RuntimeError):
    """Raised by install() when the kernels cannot run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    """Raise an error unless JAX and Haiku are importable and JAX uses a GPU.

    On a CPU, this kernel's rounding error can be larger than upstream's.
    """
    problems = []
    if jax is None or hk is None:
        raise Refusal(f"{NAME}: could not import jax or haiku")
    try:
        if jax.default_backend() != "gpu":
            problems.append(f"it needs a GPU, but jax is using the {jax.default_backend()}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"backend: {e!r}")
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
