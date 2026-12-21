# Restates code from AlphaFold 2's alphafold/model/modules_multimer.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): a template equal
# to the previous one reuses its embedding.
"""Embed identical consecutive templates once in AlphaFold-Multimer.

A template equal to the previous one reuses its embedding through `hk.cond`. ColabFold's default
mock templates are identical. Computed embeddings may differ from upstream's at the rounding level.
Replaces `TemplateEmbedding` from alphafold/model/modules_multimer.py:775-852 with a subclass.

Its `__call__` is upstream's body with one change inside the scan.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional

NAME = "TEMPL_DEDUP"
STRATEGY = "LOCAL.colabfold.template_dedup"
MODULES_MULTIMER = "alphafold.model.modules_multimer"
MODEL_MODULE = "alphafold.model.model"
CLASS = "TemplateEmbedding"
MODEL_CLASS = "RunModel"
MARKER = "_templ_dedup"
CENSUS_MARKER = "_templ_dedup_census"
MONOMER_ROUTE, TEMPLATE_DISABLED, DROPOUT_ENABLED = "monomer_route", "template_disabled", "dropout_enabled"
N_GPU_REASON = "n_gpu>1"
FEATURES = ("template_aatype", "template_all_atom_positions", "template_all_atom_mask")

_STATE: Dict[str, Any] = {
    "enabled": False,
    "calls": 0,
    "predicts": 0,
    "templates": 0,
    "embedded": 0,
    "reused": 0,
    "unique_hist": "none",
    "fallbacks": 0,
    "fallback_by": "none",
    "sites": "multimer",
}
_COUNTS: Dict[str, Any] = {"fallback_by": {}, "unique_hist": {}}
_ORIG: Dict[str, Any] = {"cls": None, "mm": None, "model_cls": None, "model": None}


def _render(d) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) or "none"


def consecutive_unique(template_batch) -> Optional[tuple]:
    """Return (total templates, templates to embed), or None if template features are missing."""
    import numpy as np  # noqa: PLC0415

    try:
        arrs = [np.asarray(template_batch[k]) for k in FEATURES]
    except (KeyError, TypeError):
        return None
    t = int(arrs[0].shape[0]) if arrs[0].ndim >= 1 else 0
    if any(int(a.shape[0]) != t for a in arrs if a.ndim >= 1):
        return None
    u = 0
    for i in range(t):
        if i == 0 or any(not np.array_equal(a[i], a[i - 1]) for a in arrs):
            u += 1
    return t, u


def census(feat, config=None) -> Optional[str]:
    """Update counters for one `predict` call and return the fallback reason, if any."""
    _STATE["predicts"] += 1
    reason = None
    try:
        gc = config.model.global_config if config is not None else None
        if gc is not None and not bool(gc.get("multimer_mode", False)):
            reason = MONOMER_ROUTE
        elif config is not None and not bool(config.model.embeddings_and_evoformer.template.get("enabled", True)):
            reason = TEMPLATE_DISABLED
        elif gc is not None and bool(gc.get("eval_dropout", False)):
            reason = DROPOUT_ENABLED
    except (AttributeError, KeyError, TypeError):
        reason = None
    if reason is None:
        tu = consecutive_unique(feat) if isinstance(feat, dict) else None
        if tu is None:
            # Monomer feature dicts use the plural mask name.
            reason = MONOMER_ROUTE if isinstance(feat, dict) and "template_all_atom_masks" in feat else None
        else:
            t, u = tu
            _STATE["templates"] += t
            _STATE["embedded"] += u
            _STATE["reused"] += t - u
            h = _COUNTS["unique_hist"]
            h[u] = h.get(u, 0) + 1
            _STATE["unique_hist"] = _render(h)
            return None
    if reason is not None:
        _STATE["fallbacks"] += 1
        fb = _COUNTS["fallback_by"]
        fb[reason] = fb.get(reason, 0) + 1
        _STATE["fallback_by"] = _render(fb)
    return reason


def _dropout(global_config) -> bool:
    try:
        return (
            bool(global_config.get("eval_dropout", False))
            if hasattr(global_config, "get")
            else bool(getattr(global_config, "eval_dropout", False))
        )
    except (AttributeError, TypeError):
        return False


def _build(stock_cls):
    """Return a subclass that runs upstream's `__call__` (modules_multimer.py:808-852) with the scan body changed."""
    import haiku as hk  # noqa: PLC0415
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    mm = importlib.import_module(MODULES_MULTIMER)
    prng, common_modules = mm.prng, mm.common_modules

    class TemplateEmbedding(stock_cls):
        def __call__(
            self, query_embedding, template_batch, padding_mask_2d, multichain_mask_2d, is_training, safe_key=None
        ):
            # With dropout, identical templates get different embeddings, so run upstream's code.
            if is_training or _dropout(self.global_config):
                return stock_cls.__call__(
                    self, query_embedding, template_batch, padding_mask_2d, multichain_mask_2d, is_training, safe_key
                )
            # Follows upstream's lines 808-833, verbatim.
            c = self.config
            if safe_key is None:
                safe_key = prng.SafeKey(hk.next_rng_key())
            num_templates = template_batch['template_aatype'].shape[0]
            num_res, _, query_num_channels = query_embedding.shape
            template_embedder = mm.SingleTemplateEmbedding(self.config, self.global_config)

            def partial_template_embedder(
                template_aatype, template_all_atom_positions, template_all_atom_mask, unsafe_key
            ):
                safe_key = prng.SafeKey(unsafe_key)
                return template_embedder(
                    query_embedding, template_aatype, template_all_atom_positions, template_all_atom_mask,
                    padding_mask_2d, multichain_mask_2d, is_training, safe_key,
                )

            safe_key, unsafe_key = safe_key.split()
            unsafe_keys = jax.random.split(unsafe_key._key, num_templates)
            _STATE["calls"] += 1
            # The scan carry holds the previous template and its embedding for reuse.
            aat, pos, msk = (template_batch[k] for k in FEATURES)

            def scan_fn(carry, x):
                summed, prev_emb, prev_aat, prev_pos, prev_msk = carry
                t_aat, t_pos, t_msk, t_key = x
                same = jnp.all(t_aat == prev_aat) & jnp.all(t_pos == prev_pos) & jnp.all(t_msk == prev_msk)
                emb = hk.cond(
                    same,
                    lambda o: o[0],
                    lambda o: partial_template_embedder(o[1], o[2], o[3], o[4]).astype(o[0].dtype),
                    (prev_emb, t_aat, t_pos, t_msk, t_key),
                )
                return (summed + emb, emb, t_aat, t_pos, t_msk), None

            # Zeros as in upstream's scan_init (:838-839 in modules_multimer.py), for both the sum
            # and the previous embedding.
            zeros = jnp.zeros((num_res, num_res, c.num_channels), dtype=query_embedding.dtype)
            # Sentinel aatype -1 matches no template, so the first one is always embedded.
            scan_init = (
                zeros,
                zeros,
                jnp.full(aat.shape[1:], -1, aat.dtype),
                jnp.zeros(pos.shape[1:], pos.dtype),
                jnp.zeros(msk.shape[1:], msk.dtype),
            )
            (summed_template_embeddings, _e, _a, _p, _m), _ = hk.scan(scan_fn, scan_init, (aat, pos, msk, unsafe_keys))
            # Follows upstream's lines 845-852, verbatim.
            embedding = summed_template_embeddings / num_templates
            embedding = jax.nn.relu(embedding)
            embedding = common_modules.Linear(query_num_channels, initializer='relu', name='output_linear')(embedding)
            return embedding

    setattr(TemplateEmbedding, MARKER, True)
    TemplateEmbedding._templ_dedup_wrapped = stock_cls
    TemplateEmbedding.__qualname__ = TemplateEmbedding.__name__ = CLASS
    TemplateEmbedding.__module__ = stock_cls.__module__
    return TemplateEmbedding


def _build_census(base):
    class RunModel(base):  # noqa: D401
        def predict(self, feat, *args, **kwargs):
            census(feat, getattr(self, "config", None))
            return super().predict(feat, *args, **kwargs)

    setattr(RunModel, CENSUS_MARKER, True)
    RunModel.__qualname__ = RunModel.__name__ = MODEL_CLASS
    RunModel.__module__ = base.__module__
    return RunModel


def enable(multimer=None, model=None) -> Dict[str, Any]:
    """Rebind `TemplateEmbedding` and `RunModel` to the dedup and counting subclasses."""
    mm = multimer if multimer is not None else importlib.import_module(MODULES_MULTIMER)
    cur = getattr(mm, CLASS)
    if not getattr(cur, MARKER, False):
        setattr(mm, CLASS, _build(cur))
        _ORIG.update(cls=cur, mm=mm)
    md = model if model is not None else importlib.import_module(MODEL_MODULE)
    base = getattr(md, MODEL_CLASS)
    if not getattr(base, CENSUS_MARKER, False):
        setattr(md, MODEL_CLASS, _build_census(base))
        _ORIG.update(model_cls=base, model=md)
    _STATE["enabled"] = True
    return dict(_STATE)


def disable() -> None:
    if _ORIG["mm"] is not None and _ORIG["cls"] is not None:
        setattr(_ORIG["mm"], CLASS, _ORIG["cls"])
    if _ORIG["model"] is not None and _ORIG["model_cls"] is not None:
        setattr(_ORIG["model"], MODEL_CLASS, _ORIG["model_cls"])
    _STATE["enabled"] = False


def marker_present(multimer=None) -> Optional[bool]:
    m = multimer if multimer is not None else sys.modules.get(MODULES_MULTIMER)
    if m is None:
        return None
    return bool(getattr(getattr(m, CLASS, None), MARKER, False))


def reset_for_tests() -> None:
    disable()
    _STATE.update(
        enabled=False,
        calls=0,
        predicts=0,
        templates=0,
        embedded=0,
        reused=0,
        unique_hist="none",
        fallbacks=0,
        fallback_by="none",
    )
    _COUNTS.update(fallback_by={}, unique_hist={})
    _ORIG.update(cls=None, mm=None, model_cls=None, model=None)
