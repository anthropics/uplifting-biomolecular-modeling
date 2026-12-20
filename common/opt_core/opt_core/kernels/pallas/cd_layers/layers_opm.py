"""Compute OuterProductMean without forming the outer-product intermediate.

This is a re-associated version of AlphaFold's OuterProductMean (modules.OuterProductMean, Suppl.
Alg. 10). It folds output_w into the right operand, then does one f32 GEMM. Results are close to
upstream's but not bitwise identical. Follows colabdesign/af/alphafold/model/modules.py:1100-1184.
"""
from __future__ import annotations

import collections

try:
    import jax
    import jax.numpy as jnp
    import haiku as hk
except Exception:  # pragma: no cover
    jax = jnp = hk = None

NAME = "opm_fold"
IMPL = "opm_fold@kit"
MARKER = "_colabdesign_opt_layers_opm_fold"
NUMERICS = "precision"
PRECISION = "tf32"
MAX_S = 32  # Above this MSA depth, fall back to upstream.

_CENSUS: "collections.Counter[str]" = collections.Counter()
_GATED: "collections.Counter[str]" = collections.Counter()
EXPECTED_FALLBACKS = ("gated_s_gt_32",)
_STATE = {"installed": False, "stock_cls": None}


def outer_product_mean(act, mask, left_lin, right_lin, output_w, output_b):
    """Compute OuterProductMean on already layer-normed act [S, N, C_m], returning [N, N, F]."""
    mask = mask[..., None].astype(act.dtype)
    left_act = mask * left_lin(act)
    right_act = mask * right_lin(act)
    f32 = jnp.float32
    t = jnp.einsum("ade,cef->adcf", right_act.astype(f32), output_w.astype(f32), preferred_element_type=f32)
    out = jnp.einsum("abc,adcf->bdf", left_act.astype(f32), t, preferred_element_type=f32)
    out = (out + output_b.astype(f32)).astype(left_act.dtype)  # Add the bias before normalizing, as upstream does.
    epsilon = 1e-3
    norm = jnp.einsum("abc,adc->bdc", mask, mask)
    return out / (epsilon + norm)


def _opm_call(self, act, mask, stock_call):
    from colabdesign.af.alphafold.model import common_modules
    gc, c = self.global_config, self.config
    S, N = int(act.shape[0]), int(act.shape[1])
    if S > MAX_S:
        _GATED[f"gated_s_gt_{MAX_S}"] += 1
        return stock_call(self, act, mask)
    act = common_modules.LayerNorm([-1], True, True, name="layer_norm_input")(act)
    left_lin = common_modules.Linear(c.num_outer_channel, initializer="linear", name="left_projection")
    right_lin = common_modules.Linear(c.num_outer_channel, initializer="linear", name="right_projection")
    init_w = hk.initializers.Constant(0.0) if gc.zero_init else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    output_w = hk.get_parameter("output_w", shape=(c.num_outer_channel, c.num_outer_channel, self.num_output_channel), dtype=act.dtype, init=init_w)
    output_b = hk.get_parameter("output_b", shape=(self.num_output_channel,), dtype=act.dtype, init=hk.initializers.Constant(0.0))
    _CENSUS[f"S{S}xN{N}xc{int(c.num_outer_channel)}xF{int(self.num_output_channel)}"] += 1
    return outer_product_mean(act, mask, left_lin, right_lin, output_w, output_b)


def install() -> dict:
    """Patch modules.OuterProductMean with the re-associated subclass.

    Call before the model is traced. Haiku parameter names are unchanged.
    """
    _require()
    from colabdesign.af.alphafold.model import modules
    A = modules.OuterProductMean
    if not getattr(A, MARKER, False):
        stock_call = A.__call__

        class OuterProductMean(A):                      # noqa: D101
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
    return {"lever": NAME, "impl": IMPL, "numerics": NUMERICS, "precision": PRECISION}


def uninstall() -> None:
    import sys
    modules = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(modules, "OuterProductMean", None) if modules else None
    if A is not None and getattr(A, MARKER, False):
        modules.OuterProductMean = A._stock_cls
    _STATE["installed"] = False


def stock_class():
    """Return upstream's original OuterProductMean class, even after install()."""
    from colabdesign.af.alphafold.model import modules
    A = modules.OuterProductMean
    return A._stock_cls if getattr(A, MARKER, False) else A


def installed() -> bool:
    import sys
    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    return bool(mods and getattr(getattr(mods, "OuterProductMean", None), MARKER, False))


def census() -> dict:
    return {"served": int(sum(_CENSUS.values())), "shapes": dict(_CENSUS), "fallback": int(sum(_GATED.values())), "fallback_by": dict(_GATED)}


class Refusal(RuntimeError):
    """Raised by install() when this optimization cannot run here."""


REFUSALS = (Refusal,)


def _require() -> None:
    problems = []
    if jax is None or hk is None:
        raise Refusal(f"lever {NAME}: failed to import jax or haiku")
    try:
        jax.default_backend()
    except Exception as e:                                            # noqa: BLE001
        problems.append(f"backend: {e!r}")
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
