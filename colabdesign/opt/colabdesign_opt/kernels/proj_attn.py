"""Fuse the QKV and gating projections of attention-kernel calls into one or two GEMMs.

Upstream computes them with four matmuls, as in colabdesign/af/alphafold/model/modules.py:
Attention.__call__. Results may differ slightly from upstream's.
"""

from __future__ import annotations

from typing import Optional

from opt_core.counters import Ledger
from opt_core.kernels import pallas_attn_serve as F1

from ..names import TAG

LEVER = "proj"
IMPL = "fused_qkvg@kit"
NUMERICS = "precision"
PRECISION = "bf16"
MARKER = "_colabdesign_opt_proj_attn"
REQUIRES = "attn_kernel"  # Needs an active attention-kernel optimization that rebinds `modules.Attention`.
PASS_NO_GATING = "no_gating"
EXPECTED_FALLBACKS = (
    F1.HEAD_DIM_LT_16,
    PASS_NO_GATING,
    F1.NO_PAIR_BIAS,
    F1.KEY_DIM_NE_VALUE_DIM,
    F1.BIAS_FORM,
    F1.BELOW_KEYS_RULE,
    F1.BELOW_SIZE_RULE,
)


class LeverError(RuntimeError):
    pass


REFUSALS = (LeverError, F1.Refusal)
LEDGER: Optional[Ledger] = None
_STATE = {"traced": 0, "installed_on": None, "exit_line_registered": False, "active": None}


def _ledger() -> Ledger:
    global LEDGER
    if LEDGER is None:
        LEDGER = Ledger(LEVER, impl=IMPL, origin="kit", expected=EXPECTED_FALLBACKS)
    return LEDGER


def serve_record(modules_pkg=None) -> dict:
    """Return the state saved when the attention kernel was enabled, or raise LeverError."""
    if modules_pkg is None:
        from colabdesign.af.alphafold.model import modules as modules_pkg  # noqa: WPS433
    rec = F1._ENABLED.get(id(modules_pkg))
    if rec is None:
        raise LeverError(f"{LEVER}: it needs triatt or pallas, and neither is on")
    return rec


def active_op(rec: dict):
    """Return the attention op of the active kernel optimization."""
    return rec.get("op") or F1.kernel_module().flash_attention


def _eligibility_kwargs(rec: dict) -> dict:
    mt = getattr(rec.get("ledger"), "min_tokens", None) or 0
    return {"all_calls": True, "min_tokens": int(mt), "min_keys": 0, "pad_head_dim": False}


def fused_projection_weights(*weights):
    import jax.numpy as jnp  # noqa: WPS433

    C = weights[0].shape[0]
    return jnp.concatenate([w.reshape(C, -1) for w in weights], axis=1)


def project(x, weights):
    """Compute all projections of x [B, S, C] in one GEMM."""
    import jax.numpy as jnp  # noqa: WPS433

    W = fused_projection_weights(*weights)
    y = jnp.einsum("bsa,ax->bsx", x, W)
    B, S = y.shape[0], y.shape[1]
    outs, o = [], 0
    for w in weights:
        H, d = int(w.shape[1]), int(w.shape[2])
        outs.append(y[..., o : o + H * d].reshape(B, S, H, d))
        o += H * d
    return outs, int(W.shape[1])


def heads_major(x):
    import jax.numpy as jnp  # noqa: WPS433

    return jnp.transpose(x, (0, 2, 1, 3))


def split_fused(y, num_head: int, key_dim: int, value_dim: int, gating: bool):
    B, S = y.shape[0], y.shape[1]
    o = 0
    q = y[..., o : o + num_head * key_dim].reshape(B, S, num_head, key_dim)
    o += num_head * key_dim
    k = y[..., o : o + num_head * key_dim].reshape(B, S, num_head, key_dim)
    o += num_head * key_dim
    v = y[..., o : o + num_head * value_dim].reshape(B, S, num_head, value_dim)
    o += num_head * value_dim
    g = y[..., o : o + num_head * value_dim].reshape(B, S, num_head, value_dim) if gating else None
    return heads_major(q), heads_major(k), heads_major(v), g


def fused_attention_call(self, q_data, m_data, bias, nonbatched_bias=None) -> Optional[object]:
    """Run one attention call with fused projections.

    Return None if the call is ineligible, so the wrapped class runs instead.
    """
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    import haiku as hk  # noqa: WPS433

    _STATE["traced"] += 1
    rec = serve_record(_STATE["installed_on"])
    num_head = self.config.num_head
    key_dim = self.config.get("key_dim", int(q_data.shape[-1])) // num_head
    value_dim = self.config.get("value_dim", int(m_data.shape[-1])) // num_head
    why = F1.ineligible(
        key_dim,
        value_dim,
        nonbatched_bias is not None,
        getattr(bias, "shape", None),
        n_queries=int(q_data.shape[-2]),
        n_keys=int(m_data.shape[-2]),
        **_eligibility_kwargs(rec),
    )
    if why is None and not self.config.gating:
        why = PASS_NO_GATING
    if why is not None:
        _ledger().fallback(why)
        return None
    glorot_uniform = lambda: hk.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform")  # noqa: E731
    C = int(q_data.shape[-1])
    q_w = hk.get_parameter("query_w", shape=(C, num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform())
    k_w = hk.get_parameter("key_w", shape=(C, num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform())
    v_w = hk.get_parameter("value_w", shape=(C, num_head, value_dim), dtype=q_data.dtype, init=glorot_uniform())
    g_w = hk.get_parameter(
        "gating_w", shape=(C, num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    g_b = hk.get_parameter(
        "gating_b", shape=(num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
    )
    if q_data is m_data:
        (q, k, v, gate_logits), cols = project(q_data, [q_w, k_w, v_w, g_w])
        form = f"X{cols}"
    else:  # The inputs are different arrays, so each gets its own GEMM.
        (q, gate_logits), cq = project(q_data, [q_w, g_w])
        (k, v), ckv = project(m_data, [k_w, v_w])
        form = f"X{cq}+{ckv}"
    q, k, v = heads_major(q), heads_major(k), heads_major(v)
    scale = float(key_dim ** (-0.5))
    kmask = bias[:, 0, 0, :] > F1.MASKED_BIAS_THRESHOLD
    sq, sk = q.shape[2], k.shape[2]
    nb = jnp.zeros((num_head, sq, sk), q.dtype) if nonbatched_bias is None else nonbatched_bias.astype(q.dtype)
    census = F1.shape_key(q)
    op = active_op(rec)
    weighted_avg = op(q, k, v, nb, kmask, scale)  # [B, H, S, dv]. The op applies `scale`, so q is not prescaled.
    weighted_avg = jnp.swapaxes(weighted_avg, 1, 2)
    weighted_avg *= jax.nn.sigmoid(gate_logits + g_b)
    init = hk.initializers.Constant(0.0) if self.global_config.zero_init else glorot_uniform()
    o_w = hk.get_parameter("output_w", shape=(num_head, value_dim, self.output_dim), dtype=q_data.dtype, init=init)
    o_b = hk.get_parameter("output_b", shape=(self.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0))
    if rec.get("ledger") is not None:
        rec["ledger"].serve(census)
    _ledger().serve(f"{q_data.shape[0]}x{q_data.shape[1]}x{C}x{form}")
    return jnp.einsum("bqhc,hco->bqo", weighted_avg, o_w) + o_b


def install() -> dict:
    """Wrap `modules.Attention` to fuse its projections.

    Call after installing the attention kernel and before tracing any model function.
    """
    from colabdesign.af.alphafold.model import modules as CDM  # noqa: WPS433

    A = CDM.Attention
    if getattr(A, MARKER, False):
        return info()
    rec = serve_record(CDM)
    if not getattr(A, "_opt_core_pallas_attn", False):
        raise LeverError(f"{LEVER}: ColabDesign's Attention class has been replaced")
    _STATE["active"] = getattr(rec.get("ledger"), "name", None) or "unknown"
    below_call = A.__call__

    def _call(self, q_data, m_data, bias, nonbatched_bias=None):
        out = fused_attention_call(self, q_data, m_data, bias, nonbatched_bias)
        return below_call(self, q_data, m_data, bias, nonbatched_bias) if out is None else out

    class Attention(A):  # noqa: D101  # Define `__call__` in the class body so Haiku's metaclass wraps it.
        _colabdesign_opt_proj_attn = True
        _below_cls = A

        def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
            return _call(self, q_data, m_data, bias, nonbatched_bias)

    Attention.__qualname__ = "Attention"
    Attention.__module__ = A.__module__
    CDM.Attention = Attention
    _STATE["installed_on"] = CDM
    _ledger()
    from .. import registry  # noqa: WPS433

    if LEVER in registry.LEVERS:
        from . import register_exit_line  # noqa: WPS433

        _STATE["exit_line_registered"] = bool(register_exit_line(LEVER, exit_line)) or _STATE["exit_line_registered"]
    return info()


def uninstall() -> bool:
    """Restore the wrapped `Attention` class, returning True if restored.

    Functions traced earlier keep the fused projections, so re-trace them afterwards.
    """
    import sys

    CDM = sys.modules.get("colabdesign.af.alphafold.model.modules")
    if CDM is None:
        _STATE["installed_on"] = None
        return False
    A = CDM.Attention
    if getattr(A, MARKER, False):
        CDM.Attention = A._below_cls
        _STATE["installed_on"] = None
        return True
    return False


def installed() -> bool:
    import sys

    m = sys.modules.get("colabdesign.af.alphafold.model.modules")
    return bool(m and getattr(getattr(m, "Attention", None), MARKER, False))


def info() -> dict:
    return {
        "lever": LEVER,
        "impl": IMPL,
        "numerics": NUMERICS,
        "requires": REQUIRES,
        "active": _STATE.get("active"),
        "installed": installed(),
        "expected_fallbacks": list(EXPECTED_FALLBACKS),
        "exit_line_registered": bool(_STATE["exit_line_registered"]),
    }


def evidence() -> dict:
    led = _ledger()
    g = led.gate(require_served=False)
    return {**led.fields(), "traced": int(_STATE["traced"]), "gate_ok": bool(g.ok), "gate_reason": g.reason}


def _evidence_pairs() -> dict:
    return {
        "numerics": NUMERICS,
        "precision": PRECISION,
        "requires": REQUIRES,
        "active": _STATE.get("active") or "none",
        "traced": int(_STATE["traced"]),
    }


def exit_line() -> str:
    return _ledger().line(TAG, "on" if installed() else None, **_evidence_pairs())


def lever_line(state: Optional[str] = None, reason: Optional[str] = None) -> str:
    return _ledger().line(
        TAG, state if state is not None else ("on" if installed() else "off"), reason, **_evidence_pairs()
    )


def off_line(reason: Optional[str] = None) -> str:
    return Ledger(LEVER, impl=IMPL, origin="kit", expected=EXPECTED_FALLBACKS).line(
        TAG, "off", reason, numerics=NUMERICS, precision=PRECISION, requires=REQUIRES
    )
