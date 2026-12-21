"""Faster AlphaFold OuterProductMean (follows Jumper et al. 2021, Suppl. Alg. 10).

Upstream, `alphafold/model/modules.py` `OuterProductMean.__call__`, forms the outer product before
applying the output weight. Here the output weight is first contracted with the right activations,
which avoids materializing the outer product. Results are not bitwise identical to upstream's.

In :func:`opm_call`, the mask product, the normalisation `norm[i,j] = sum_s mask[s,i] * mask[s,j]`
and `epsilon = 1e-3` are upstream's code, unchanged.
"""

from typing import Optional

from . import _fused

TAG = _fused.TAG
LEVER = "L12"
FLAG = "-opm_reassoc"
NAME = "LOCAL.af2ig.opm_reassoc"
IMPL = "opm_reassoc_jax"
ORIGIN = "kit"
PRECISION = "default"
EXPECTED_FALLBACKS = ()
BAD_INPUT = "unexpected_input_rank"
EPSILON = 1e-3  # Matches upstream's (modules.py OuterProductMean: epsilon = 1e-3).

_STATE = {"orig": None, "patches": None, "ledger": None, "probe": None}


def _ledger():
    if _STATE["ledger"] is None:
        from opt_core.counters import Ledger

        _STATE["ledger"] = Ledger(NAME, impl=IMPL, origin=ORIGIN, expected=tuple(EXPECTED_FALLBACKS))
    return _STATE["ledger"]


def precision_state() -> dict:
    import jax

    try:
        word = jax.config.jax_default_matmul_precision
    except Exception:  # noqa: BLE001
        word = None
    return {
        "jax": getattr(jax, "__version__", None),
        "backend": jax.default_backend(),
        "matmul_precision": str(word) if word else PRECISION,
        "dtype": "float32",
    }


def setup(environ=None) -> dict:
    _fused.exit_if_layers_were_replaced()
    probe = precision_state()
    _ledger()
    install()
    probe.update(impl=IMPL, lever=LEVER)
    _STATE["probe"] = probe
    return probe


def install() -> None:
    from alphafold.model import modules

    _fused.rebind(_STATE, modules.OuterProductMean, opm_call, "opm_reassoc")


def uninstall() -> None:
    _fused.unbind(_STATE)


def reason_for(act, mask) -> Optional[str]:
    """Return why a call falls back to upstream, or None."""
    if (
        len(act.shape) != 3
        or len(mask.shape) != 2
        or tuple(int(d) for d in mask.shape) != tuple(int(d) for d in act.shape[:2])
    ):
        return BAD_INPUT
    return None


def _shape_key(act) -> str:
    s, n, m = (int(d) for d in act.shape)
    return f"S{s}xN{n}xM{m}"


def reassociated(left, right, output_w, output_b, xp):
    """Contract `output_w` with `right` first, then do one matmul."""
    S, N, C = (int(d) for d in left.shape)
    F = int(output_w.shape[-1])
    t = xp.einsum("sje,cef->scjf", right, output_w).reshape(S * C, N * F)
    lf = xp.transpose(left, (1, 0, 2)).reshape(N, S * C)
    return xp.matmul(lf, t).reshape(N, N, F) + output_b


def stock_order(left, right, output_w, output_b, xp):
    """Compute the output in upstream's contraction order."""
    act = xp.einsum("acb,ade->dceb", xp.transpose(left, (0, 2, 1)), right)
    act = xp.einsum("dceb,cef->dbf", act, output_w) + output_b
    return xp.transpose(act, (1, 0, 2))


def opm_call(self, act, mask, is_training=True):
    """Compute OuterProductMean with the output weight contracted first.

    Here, the LayerNorm, the two projections, the mask product, the normalisation and epsilon are
    upstream's code.
    """
    import haiku as hk
    import jax.numpy as jnp
    from alphafold.model import common_modules

    led = _ledger()
    why = reason_for(act, mask)
    if why is not None:
        led.fallback(why)
        return _STATE["orig"](self, act, mask, is_training)
    gc, c = self.global_config, self.config
    key = _shape_key(act)
    mask = mask[..., None]
    act = hk.LayerNorm([-1], True, True, name="layer_norm_input")(act)
    left_act = mask * common_modules.Linear(c.num_outer_channel, initializer="linear", name="left_projection")(act)
    right_act = mask * common_modules.Linear(c.num_outer_channel, initializer="linear", name="right_projection")(act)
    init_w = (
        hk.initializers.Constant(0.0) if gc.zero_init else hk.initializers.VarianceScaling(scale=2.0, mode="fan_in")
    )
    output_w = hk.get_parameter(
        "output_w", shape=(c.num_outer_channel, c.num_outer_channel, self.num_output_channel), init=init_w
    )
    output_b = hk.get_parameter("output_b", shape=(self.num_output_channel,), init=hk.initializers.Constant(0.0))
    act = reassociated(left_act, right_act, output_w, output_b, jnp)
    norm = jnp.einsum("abc,adc->bdc", mask, mask)
    act /= EPSILON + norm
    led.serve(
        key,
        first={"S": int(left_act.shape[0]), "C": int(c.num_outer_channel), "F": int(self.num_output_channel)}
        if led.first is None
        else None,
    )
    return act


def census() -> dict:
    out = dict(_ledger().fields())
    out.pop("facts", None)
    out.pop("min_tokens", None)
    p = _STATE["probe"] or {}
    out.update(precision=p.get("matmul_precision", PRECISION), jax=p.get("jax"), backend=p.get("backend"), lever=LEVER)
    return out


def line() -> str:
    p = _STATE["probe"] or {}
    return _ledger().line(TAG, lever=LEVER, flag=FLAG, dtype="f32", precision=p.get("matmul_precision", PRECISION))


def emit() -> str:
    return _fused.emit(line())
