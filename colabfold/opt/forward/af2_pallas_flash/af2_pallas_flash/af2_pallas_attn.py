# Parts are from AlphaFold 2's modules.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): attention runs in a flash kernel.
"""Pallas flash attention for AlphaFold2 and AF-Multimer `Attention` modules.

Replaces the core of `Attention.__call__`. The projections, gating and output projection keep
upstream's parameters and einsums.

Before jitting the model, call enable() or import this module with AF_PALLAS_ATTN=1.
"""
import os, functools
import jax, jax.numpy as jnp
import haiku as hk
import af2_flash_pallas as K


FLASH_OP = [K.make_flash_attention()]

_STATE = {"enabled": False, "calls": 0, "fallbacks": 0}


def flash_attention_call(self, q_data, m_data, bias, nonbatched_bias=None, all_calls=True):
    """Compute attention with the flash kernel, or return None if ineligible."""
    if jax.default_backend() != "gpu" or (nonbatched_bias is None and not all_calls):
        return None
    key_dim = self.config.get('key_dim', int(q_data.shape[-1]))
    value_dim = self.config.get('value_dim', int(m_data.shape[-1]))
    num_head = self.config.num_head
    key_dim = key_dim // num_head; value_dim = value_dim // num_head
    if key_dim != value_dim or key_dim < 16 or bias.ndim != 4 or bias.shape[1] != 1 or bias.shape[2] != 1:  # Triton dot needs head dims >= 16.
        return None
    glorot_uniform = lambda: hk.initializers.VarianceScaling(scale=1.0, mode='fan_avg', distribution='uniform')
    q_weights = hk.get_parameter('query_w', shape=(q_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter('key_w', shape=(m_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform())
    v_weights = hk.get_parameter('value_w', shape=(m_data.shape[-1], num_head, value_dim), dtype=q_data.dtype, init=glorot_uniform())

    q = jnp.einsum('bqa,ahc->bhqc', q_data, q_weights)
    k = jnp.einsum('bka,ahc->bhkc', m_data, k_weights)
    v = jnp.einsum('bka,ahc->bhkc', m_data, v_weights)
    kmask = bias[:, 0, 0, :] > -1e8  # Upstream bias is 1e9 * (mask - 1).
    sq, sk = q.shape[2], k.shape[2]
    nb = jnp.zeros((num_head, sq, sk), q.dtype) if nonbatched_bias is None else nonbatched_bias.astype(q.dtype)
    weighted_avg = FLASH_OP[0](q, k, v, nb, kmask, float(key_dim ** (-0.5)))  # [b, h, q, c]
    weighted_avg = jnp.swapaxes(weighted_avg, 1, 2)
    if self.global_config.zero_init:
        init = hk.initializers.Constant(0.0)
    else:
        init = glorot_uniform()
    if self.config.gating:
        gating_weights = hk.get_parameter('gating_w', shape=(q_data.shape[-1], num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(0.0))
        gating_bias = hk.get_parameter('gating_b', shape=(num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(1.0))
        gate_values = jnp.einsum('bqc, chv->bqhv', q_data, gating_weights) + gating_bias
        weighted_avg *= jax.nn.sigmoid(gate_values)
    o_weights = hk.get_parameter('output_w', shape=(num_head, value_dim, self.output_dim), dtype=q_data.dtype, init=init)
    o_bias = hk.get_parameter('output_b', shape=(self.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0))
    return jnp.einsum('bqhc,hco->bqo', weighted_avg, o_weights) + o_bias


def _make_call(orig_call, all_calls):
    def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
        out = flash_attention_call(self, q_data, m_data, bias, nonbatched_bias, all_calls=all_calls) if _STATE["enabled"] else None
        if out is None:
            if _STATE["enabled"]: _STATE["fallbacks"] += 1
            return orig_call(self, q_data, m_data, bias, nonbatched_bias)
        _STATE["calls"] += 1
        return out
    return __call__


def enable(modules_list=None, all_calls=None):
    """Patch `Attention` modules to use the flash kernel.

    Call before the model is jitted.
    """


    if all_calls is None:
        all_calls = os.environ.get("AF_PALLAS_ATTN_ALL", "0") == "1"
    mods = []
    if modules_list is None:
        for name in ["alphafold.model.modules"]:
            try:
                mods.append(__import__(name, fromlist=["x"]))
            except Exception:
                pass
    else:
        mods = list(modules_list)
    for m in mods:
        A = m.Attention
        if getattr(A, "_pallas_patched", False):
            continue
        _patched_call = _make_call(A.__call__, all_calls)


        # Define __call__ in the class body so haiku scopes its parameters.
        class Attention(A):
            _pallas_patched = True
            _stock_cls = A
            def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
                return _patched_call(self, q_data, m_data, bias, nonbatched_bias)
        Attention.__qualname__ = "Attention"; Attention.__module__ = A.__module__
        m.Attention = Attention
    _STATE["enabled"] = True
    return mods


def disable(modules_list=None):
    """Restore the upstream `Attention` class. Re-jit the model afterwards, since traced functions keep the patched kernel."""
    mods = []
    if modules_list is None:
        for name in ["alphafold.model.modules"]:
            try:
                mods.append(__import__(name, fromlist=["x"]))
            except Exception:
                pass
    else:
        mods = list(modules_list)
    for m in mods:
        A = m.Attention
        if getattr(A, "_pallas_patched", False):
            m.Attention = A._stock_cls
    _STATE["enabled"] = False


if os.environ.get("AF_PALLAS_ATTN", "0") == "1":
    enable()
