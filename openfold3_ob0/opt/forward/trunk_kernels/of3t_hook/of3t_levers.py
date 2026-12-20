# Third-party attributions: NOTICE.
"""OpenFold3 template optimization, enabled by OF3T_TEMPL_DISTINCT=1.

Without templates, the featurizer emits identical dummy templates, so the template pair stack can
run once.
"""

import os, sys
import torch

_SEEN = set()
STATS = {
    "templ_distinct_hits": 0,
    "templ_distinct_miss": 0,
    "templ_calls": 0,
    "templ_offload_items": 0,
    "templ_items": 0,
}


def fallbacks():
    """Return fallback counts, always empty for this module."""
    return {}


def _census(d):
    return ",".join(f"{k}={v}" for k, v in sorted(d.items())) if d else "none"


def _log_once(key, msg):
    if key not in _SEEN:
        _SEEN.add(key)
        sys.stderr.write(f"[of3t_levers] {msg}\n")
        sys.stderr.flush()


def _install_templ_distinct(TM):
    """Patch the template pair stack to run once when all templates are identical.

    The result is expanded back to n_templ copies.
    """
    from openfold3.projects.of3_all_atom.model import OpenFold3

    _orig_tps, _orig_te, _orig_model_fwd = (
        TM.TemplatePairStack.forward,
        TM.TemplateEmbedderAllAtom.forward,
        OpenFold3.forward,
    )
    _ITEM = {"calls": 0, "hits": 0, "miss": 0, "offload": False, "n_templ": None}

    def tps_forward(self, t, mask, *a, **k):
        if t.dim() >= 5 and t.shape[-4] > 1:
            n_templ = t.shape[-4]
            STATS["templ_calls"] += 1
            _ITEM["calls"] += 1
            _ITEM["n_templ"] = n_templ
            t0 = t.narrow(-4, 0, 1)
            ident = torch.equal(t, t0.expand_as(t)) and (
                mask is None or mask.shape[-3] == 1 or torch.equal(mask, mask.narrow(-3, 0, 1).expand_as(mask))
            )
            if ident:
                STATS["templ_distinct_hits"] += 1
                _ITEM["hits"] += 1
                m = mask if (mask is None or mask.shape[-3] == 1) else mask.narrow(-3, 0, 1)
                out = _orig_tps(self, t0, m, *a, **k)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log_once(
                        "templ_hit",
                        f"template distinct-eval: {n_templ} identical template embeddings, running the template pair "
                        f"stack once and expanding the result to {n_templ} copies",
                    )
                return out.expand(*out.shape[:-4], n_templ, *out.shape[-3:])
            STATS["templ_distinct_miss"] += 1
            _ITEM["miss"] += 1
            _log_once(
                "templ_miss",
                f"template embeddings differ across the {n_templ} templates, using the original OpenFold3 code path",
            )
        return _orig_tps(self, t, mask, *a, **k)

    def te_forward(self, batch, z, pair_mask, *a, **k):
        if k.get("offload_inference") or (len(a) >= 8 and bool(a[7])):
            # The offload path embeds one template per call, so the optimization is inactive.
            _ITEM["offload"] = True
        return _orig_te(self, batch, z, pair_mask, *a, **k)

    def model_forward(self, batch):
        _ITEM.update(calls=0, hits=0, miss=0, offload=False, n_templ=None)
        try:
            return _orig_model_fwd(self, batch)
        finally:
            STATS["templ_items"] += 1
            try:
                q = batch.get("query_id")
                q = ",".join(q) if isinstance(q, (list, tuple)) else q
                n = int(batch["token_mask"].shape[-1])
            except Exception:
                q, n = None, -1
            if _ITEM["offload"]:
                STATS["templ_offload_items"] += 1
                verdict = (
                    "INACTIVE (offload_inference.template_module processes one template at a time, "
                    "original computation used)"
                )
            elif _ITEM["calls"] == 0:
                verdict = "no template pair-stack call with n_templ > 1 (original computation used)"
            elif _ITEM["hits"] == _ITEM["calls"]:
                verdict = (
                    f"FIRED on {_ITEM['hits']}/{_ITEM['calls']} pair-stack calls (n_templ={_ITEM['n_templ']} "
                    "identical dummy templates: untemplated input)"
                )
            elif _ITEM["hits"] == 0:
                verdict = (
                    f"stock path on {_ITEM['miss']}/{_ITEM['calls']} pair-stack calls (templates "
                    "differ: templated input)"
                )
            else:
                verdict = (
                    f"FIRED on {_ITEM['hits']}/{_ITEM['calls']} pair-stack calls, original code path "
                    f"on {_ITEM['miss']} (mixed)"
                )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"[of3t_levers] templ distinct census: item query={q} tokens={n}: {verdict}\n")
            sys.stderr.flush()

    TM.TemplatePairStack.forward, TM.TemplateEmbedderAllAtom.forward, OpenFold3.forward = (
        tps_forward,
        te_forward,
        model_forward,
    )


def install():
    from openfold3.core.model.latent import template_module as TM

    triatt_mode = os.environ.get("OF3T_TRIATT", "").strip()
    if triatt_mode:
        raise RuntimeError(
            f"[of3t_levers] OF3T_TRIATT={triatt_mode!r} is not supported. The triangle attention kernel is "
            "chosen by the selected mode, and OpenFold3's own kernel options are set in the runner YAML "
            "under settings.memory.eval."
        )
    distinct = os.environ.get("OF3T_TEMPL_DISTINCT") == "1"
    if distinct:
        _install_templ_distinct(TM)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(f"[of3t_levers] installed: TEMPL_DISTINCT={distinct}\n")
    import atexit

    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        atexit.register(
            lambda: sys.stderr.write(f"[of3t_levers] stats {STATS}\n[of3t_levers] fallbacks={_census(fallbacks())}\n")
        )
