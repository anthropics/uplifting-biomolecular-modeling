"""Run AlphaFold's MSA column and extra-MSA row attention on opt_core kernels.

The attention body follows alphafold/model/modules.py:635-718. Other calls fall back to the
previously bound `Attention` class.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional, Sequence, Tuple

MODULES = "alphafold.model.modules"
CLASS = "Attention"
MARKER = "_pallas_msa"
PROVIDER = "opt_core.kernels.pallas"
FACE = "opt_core.kernels.pallas.serve"
SERVE = "opt_core.kernels.pallas_attn_serve"
KIND_COLUMN = "msacol"
KIND_NARROW = "extramsa_slab512"
NARROW_BELOW = 16  # Pair-biased calls with head dim below this are handled here.
COLUMN_ROW_ELSEWHERE = "cudnn"
NO_CELL_FAMILY = "no_cell_family"
MASK_FORM = "mask_form"
FACE_REFUSED = "face_refused"
TIER_WORDS = ("exact", "fast", "big")
_STATE: Dict[str, Any] = {
    "enabled": False,
    "word": "none",
    "served": "none",
    "cells": "none",
    "calls": 0,
    "fallbacks": 0,
    "fallback_by": "none",
    "shapes": "none",
    "cc": None,
}
_COUNTS: Dict[str, Dict[str, int]] = {"served": {}, "cells": {}, "fallback_by": {}, "shapes": {}}
_ORIG: Dict[str, Any] = {"cls": None, "modules": None}


def provider():
    return importlib.import_module(PROVIDER)


def face():
    return importlib.import_module(FACE)


def tier_word(environ=None) -> str:
    """Return the mode from the environment, defaulting to `fast`."""
    from . import modes as _modes

    m = _modes.from_env(environ)
    return m if m in TIER_WORDS else "fast"


def _bump(state: Dict[str, Any], counts: Dict[str, Dict[str, int]], field: str, key: str) -> None:
    d = counts[field]
    d[key] = d.get(key, 0) + 1
    state[field] = ",".join("%s:%d" % kv for kv in sorted(d.items()))


def key_mask_of(bias):
    """Convert the mask bias `1e9 * (mask - 1)` [b, 1, 1, k] to a key mask [b, k]."""
    shape = getattr(bias, "shape", None)
    if shape is None or len(shape) != 4 or int(shape[1]) != 1 or int(shape[2]) != 1:
        return None
    try:
        thr = float(getattr(importlib.import_module(SERVE), "MASKED_BIAS_THRESHOLD"))
    except Exception:  # noqa: BLE001
        thr = -1e4
    return bias[:, 0, 0, :] > thr


def classify(key_dim: int, value_dim: int, has_pair_bias: bool) -> Optional[str]:
    """Return `KIND_COLUMN` or `KIND_NARROW` for a supported call, or None."""
    if has_pair_bias:
        return KIND_NARROW if (key_dim == value_dim and key_dim < NARROW_BELOW) else None
    return KIND_COLUMN if key_dim == value_dim else None


def serve_call(
    self,
    q_data,
    m_data,
    bias,
    nonbatched_bias,
    *,
    kind: str,
    prefer: Optional[Sequence[str]],
    state: Dict[str, Any],
    counts: Dict[str, Dict[str, int]],
    aside_word: Optional[str] = None,
):
    """Run attention through the opt_core dispatcher, or return None to fall back."""
    # Keep these imports inside the function, since this module must import without loading JAX.
    import jax  # noqa: WPS433
    import jax.numpy as jnp  # noqa: WPS433
    import haiku as hk  # noqa: WPS433

    P, F = provider(), face()
    num_head = self.config.num_head
    key_dim = self.config.get("key_dim", int(q_data.shape[-1])) // num_head
    value_dim = self.config.get("value_dim", int(m_data.shape[-1])) // num_head
    kmask = key_mask_of(bias)
    if kmask is None:
        state["fallbacks"] += 1
        _bump(state, counts, "fallback_by", MASK_FORM)
        return None
    n_keys, n_rows = int(m_data.shape[-2]), int(q_data.shape[0])
    depth = n_keys if kind == KIND_COLUMN else n_rows  # Number of MSA sequences in this call.
    fam = P.family("attn", kind=kind, heads=int(num_head), head_dim=int(key_dim), n_seq=depth)
    if fam not in P.families("attn"):
        state["fallbacks"] += 1
        _bump(state, counts, "fallback_by", NO_CELL_FAMILY)
        return None
    glorot_uniform = lambda: hk.initializers.VarianceScaling(scale=1.0, mode="fan_avg", distribution="uniform")  # noqa: E731
    q_weights = hk.get_parameter(
        "query_w", shape=(q_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    k_weights = hk.get_parameter(
        "key_w", shape=(m_data.shape[-1], num_head, key_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    v_weights = hk.get_parameter(
        "value_w", shape=(m_data.shape[-1], num_head, value_dim), dtype=q_data.dtype, init=glorot_uniform()
    )
    q = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights)  # Same contractions and [b, q, h, c] layout as upstream.
    k = jnp.einsum("bka,ahc->bkhc", m_data, k_weights)
    v = jnp.einsum("bka,ahc->bkhc", m_data, v_weights)
    nb = None if nonbatched_bias is None else nonbatched_bias.astype(q.dtype)
    before = dict(F.report().get("counts", {}))
    try:
        weighted_avg = F.attention(
            q,
            k,
            v,
            nb,
            kmask,
            float(key_dim) ** -0.5,
            word=state["word"],
            kind=kind,
            n_seq=depth,
            layout="BSHD",
            prefer=(list(prefer) if prefer else None),
        )
    except P.Refusal as e:
        state["fallbacks"] += 1
        _bump(state, counts, "fallback_by", "%s:%s" % (FACE_REFUSED, getattr(e, "kind", "refused")))
        return None
    after = F.report().get("counts", {})
    arm = next(
        (
            k_[len("served:attention:") :]
            for k_, n in after.items()
            if k_.startswith("served:attention:") and n > before.get(k_, 0)
        ),
        "served",
    )
    state["calls"] += 1
    _bump(state, counts, "served", arm + ("(%s)" % aside_word if aside_word else ""))
    try:
        sel = F.resolve(
            "attn",
            fam,
            q.dtype,
            int(q.shape[1]),
            word=state["word"],
            prefer=(list(prefer) if prefer else None),
            key_masked=True,
        )
        if getattr(sel, "cell_key", None):
            _bump(state, counts, "cells", str(sel.cell_key).replace("|", "/"))
    except Exception:  # noqa: BLE001  # The lookup above is only for statistics.
        pass
    shape = "b%dxs%dxh%dxd%d%s" % (n_rows, n_keys, int(num_head), int(key_dim), "p16" if key_dim < NARROW_BELOW else "")
    _bump(state, counts, "shapes", shape)
    if int(weighted_avg.shape[-1]) != value_dim:
        weighted_avg = weighted_avg[..., :value_dim]
    init = hk.initializers.Constant(0.0) if self.global_config.zero_init else glorot_uniform()
    if self.config.gating:
        gating_weights = hk.get_parameter(
            "gating_w",
            shape=(q_data.shape[-1], num_head, value_dim),
            dtype=q_data.dtype,
            init=hk.initializers.Constant(0.0),
        )
        gating_bias = hk.get_parameter(
            "gating_b", shape=(num_head, value_dim), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
        )
        gate_values = jnp.einsum("bqc, chv->bqhv", q_data, gating_weights) + gating_bias
        weighted_avg *= jax.nn.sigmoid(gate_values)
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, value_dim, self.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(self.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return jnp.einsum("bqhc,hco->bqo", weighted_avg, o_weights) + o_bias


def column_prefer() -> Tuple[str, ...]:
    """Return kernel names for MSA column attention, except cuDNN, which `MSA_COL_CUDNN` handles."""
    try:
        rows = tuple(provider().ROW_NAMES)
    except Exception:  # noqa: BLE001
        rows = ()
    return tuple(r for r in rows if r != COLUMN_ROW_ELSEWHERE)


def _make_class(A):
    class Attention(A):  # noqa: D401  # Keep upstream's class name.
        def __call__(self, q_data, m_data, *args, **kwargs):
            nonbatched_bias = kwargs.get("nonbatched_bias", args[1] if len(args) > 1 else None)
            bias = args[0] if args else kwargs.get("bias", kwargs.get("mask"))
            num_head = self.config.num_head
            key_dim = self.config.get("key_dim", int(q_data.shape[-1])) // num_head
            value_dim = self.config.get("value_dim", int(m_data.shape[-1])) // num_head
            kind = classify(int(key_dim), int(value_dim), nonbatched_bias is not None)
            if kind is not None and _STATE["enabled"]:
                out = serve_call(
                    self,
                    q_data,
                    m_data,
                    bias,
                    nonbatched_bias,
                    kind=kind,
                    prefer=(column_prefer() if kind == KIND_COLUMN else None),
                    state=_STATE,
                    counts=_COUNTS,
                    aside_word=("%s_by=MSA_COL_CUDNN" % COLUMN_ROW_ELSEWHERE if kind == KIND_COLUMN else None),
                )
                if out is not None:
                    return out
            return A.__call__(self, q_data, m_data, *args, **kwargs)

    setattr(Attention, MARKER, True)
    Attention.__qualname__ = Attention.__name__ = CLASS
    return Attention


def compute_capability() -> Optional[str]:
    try:
        import jax  # noqa: WPS433

        for d in jax.devices():
            cc = getattr(d, "compute_capability", None)
            if cc:
                return str(cc)
    except Exception:  # noqa: BLE001
        return None
    return None


def require() -> None:
    """Raise if the Pallas attention layer or the dispatcher cannot be imported."""
    for mod, word in ((SERVE, "pallas_missing"), (PROVIDER, "provider_missing"), (FACE, "provider_missing")):
        try:
            got = importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("%s: could not import %s (%s: %s)" % (word, mod, type(e).__name__, e)) from None
        req = getattr(got, "require", None) if mod == SERVE else None
        if callable(req):
            req(require_gpu=False)


def enable(modules=None) -> None:
    """Replace `alphafold.model.modules.Attention`, wrapping whichever class is bound there now."""
    require()
    m = modules if modules is not None else importlib.import_module(MODULES)
    A = getattr(m, CLASS)
    if getattr(A, MARKER, False):
        _STATE["enabled"] = True
        return
    _ORIG.update(cls=A, modules=m)
    setattr(m, CLASS, _make_class(A))
    _STATE.update(enabled=True, word=tier_word(), cc=compute_capability())


def disable() -> None:
    m, cls = _ORIG["modules"], _ORIG["cls"]
    if m is not None and cls is not None:
        setattr(m, CLASS, cls)
    _STATE["enabled"] = False


def marker_present(modules=None) -> Optional[bool]:
    m = modules if modules is not None else sys.modules.get(MODULES)
    if m is None:
        return None
    return bool(getattr(getattr(m, CLASS, None), MARKER, False))


def reset_for_tests() -> None:
    disable()
    _STATE.update(
        enabled=False,
        word="none",
        served="none",
        cells="none",
        calls=0,
        fallbacks=0,
        fallback_by="none",
        shapes="none",
        cc=None,
    )
    for d in _COUNTS.values():
        d.clear()
    _ORIG.update(cls=None, modules=None)
