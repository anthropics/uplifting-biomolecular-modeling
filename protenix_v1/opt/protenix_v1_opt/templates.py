"""Log dropped template hits and items that received only dummy templates.

Upstream discards per-hit template errors and warnings, and substitutes dummy template features when
no template survives. A run with `--use_template true` can therefore proceed without real templates.
"""

from __future__ import annotations

import json
import zlib
from typing import Dict, Optional

from . import report as R

FEATURIZER_MODULE = "protenix.data.template.template_utils"
FEATURIZER_CLASS = "TemplateHitFeaturizer"
# Template masks of shape [T, N, ...]. The first key present is used.
MASK_KEYS = ("template_pseudo_beta_mask", "template_backbone_frame_mask", "template_all_atom_mask")
PRECURSOR_KEYS = ("template_aatype", "template_atom_positions", "template_atom_mask")
DENSE_KEYS = ("template_distogram", "template_unit_vector")  # Dense pair features of shape [T, N, N, F].
ROW_BORN = "row_born"

_TALLY = {
    "installed": False, "searches": 0, "hits": 0, "kept": 0, "dropped_error": 0, "dropped_warning": 0,
    "items": 0, "items_templated": 0, "none": 0, "slots": 0, "real": 0, "all_dummy": 0,
}
_DECLARED: Dict[str, list] = {}


def tally() -> dict:
    return dict(_TALLY)


def _tag8(s) -> str:
    return format(zlib.crc32(str(s).encode("utf-8")) & 0xFFFFFFFF, "08x")


def _emit(**kv) -> str:
    line = f"{R.PREFIX} TEMPLATE " + " ".join(f"{k}={R._token(v)}" for k, v in kv.items())
    R.log(line)
    return line


def install() -> bool:
    """Wrap `TemplateHitFeaturizer.get_templates` to log dropped hits and search counts."""
    import importlib

    mod = importlib.import_module(FEATURIZER_MODULE)
    cls = getattr(mod, FEATURIZER_CLASS)
    if getattr(cls.get_templates, "__wrapped_by_kit__", False):
        _TALLY["installed"] = True
        return True
    orig = cls.get_templates

    def get_templates(self, *a, _orig=orig, **kw):
        out = _orig(self, *a, **kw)
        result = out[0] if isinstance(out, tuple) else out
        query = kw.get("query_sequence") or kw.get("sequence_uid") or (a[1] if len(a) > 1 else (a[0] if a else ""))
        hits = kw.get("hits") if "hits" in kw else (a[2] if len(a) > 2 else [])
        errors = list(getattr(result, "errors", None) or [])
        warnings = list(getattr(result, "warnings", None) or [])
        kept = len(getattr(result, "features", None) or [])
        q = _tag8(query)
        _TALLY["searches"] += 1
        _TALLY["hits"] += len(hits or [])
        _TALLY["kept"] += kept
        _TALLY["dropped_error"] += len(errors)
        _TALLY["dropped_warning"] += len(warnings)
        for e in errors:
            _emit(event="dropped", query=q, kind="error", reason=e)
        for w in warnings:
            _emit(event="dropped", query=q, kind="warning", reason=w)
        _emit(event="search", query=q, hits=len(hits or []), kept=kept, errors=len(errors), warnings=len(warnings))
        return out

    get_templates.__wrapped__ = orig
    get_templates.__wrapped_by_kit__ = True
    cls.get_templates = get_templates
    _TALLY["installed"] = True
    return True


def _cfg_get(configs, name: str, default=None):
    if configs is None:
        return default
    if isinstance(configs, dict):
        return configs.get(name, default)
    try:
        return configs.get(name, default)
    except Exception:
        return getattr(configs, name, default)


def use_template(configs) -> bool:
    v = _cfg_get(configs, "use_template", False)
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v)


def _as_bool_rows(mask):
    """Reduce a [T, ...] mask to T lists of per-token booleans."""
    try:
        import torch

        if isinstance(mask, torch.Tensor):
            m = mask.detach()
            while m.dim() > 2:
                m = m.any(dim=-1) if m.dtype == torch.bool else (m != 0).any(dim=-1)
            m = (m != 0) if m.dtype != torch.bool else m
            return (
                [[bool(x) for x in row] for row in m.cpu().tolist()]
                if m.dim() == 2
                else [[bool(x) for x in m.cpu().tolist()]]
            )
    except ImportError:
        pass
    rows = mask.tolist() if hasattr(mask, "tolist") else mask

    def flat_any(x):
        if isinstance(x, (list, tuple)):
            return any(flat_any(y) for y in x)
        return bool(x)

    return [[flat_any(tok) for tok in row] for row in rows]


def census(feats: dict) -> Optional[dict]:
    """Count real and dummy template slots, and real slots per chain.

    Return None if `feats` has no template mask.
    """
    key = next((k for k in MASK_KEYS if k in feats), None)
    if key is None:
        return None
    rows = _as_bool_rows(feats[key])
    T = len(rows)
    per_template = [any(r) for r in rows]
    asym = feats.get("asym_id")
    per_chain: Dict[str, int] = {}
    if asym is not None:
        ids = asym.detach().cpu().tolist() if hasattr(asym, "detach") else list(asym)
        ids = [int(round(float(x))) for x in ids]
        for a in sorted(set(ids)):
            idx = [i for i, x in enumerate(ids) if x == a]
            per_chain[str(a)] = sum(1 for r in rows if any(r[i] for i in idx if i < len(r)))
    real = sum(per_template)
    return {
        "key": key,
        "slots": T,
        "real": real,
        "dummy": T - real,
        "per_template": per_template,
        "per_chain": per_chain,
    }


def declared_templates(configs, data, name: Optional[str]) -> Optional[int]:
    """Count the item's protein chains that set `templatesPath`, or None if unknown."""
    path = _cfg_get(configs, "input_json_path")
    if not path:
        return None
    try:
        items = _DECLARED.get(str(path))
        if items is None:
            with open(str(path), "r", encoding="utf-8") as fh:
                items = json.load(fh)
            items = items if isinstance(items, list) else [items]
            _DECLARED[str(path)] = items
        idx = data.get("sample_index") if isinstance(data, dict) else None
        idx = (
            int(idx)
            if idx is not None and not isinstance(idx, bool) and str(idx).strip().lstrip("-").isdigit()
            else None
        )
        entry = (
            items[idx]
            if idx is not None and 0 <= idx < len(items) and (name is None or items[idx].get("name") == name)
            else None
        )
        if entry is None:
            named = [e for e in items if isinstance(e, dict) and e.get("name") == name]
            if len(named) != 1:
                return None
            entry = named[0]
        return sum(
            1
            for s in (entry.get("sequences") or [])
            if isinstance(s, dict)
            and "proteinChain" in s
            and str((s["proteinChain"] or {}).get("templatesPath") or "").strip()
        )
    except Exception:
        return None


def check_item(configs, data, item: Optional[str] = None) -> Optional[dict]:
    """Log and return template slot counts for one item."""
    _TALLY["items"] += 1
    if not use_template(configs):
        return None
    feats = data.get("input_feature_dict", data) if isinstance(data, dict) else data
    c = census(feats if isinstance(feats, dict) else {})
    name = item or (data.get("sample_name") if isinstance(data, dict) else None) or f"item{_TALLY['items']}"
    if declared_templates(configs, data, name) == 0:
        _TALLY["none"] += 1
        _emit(event="none", item=name, declared=0)
        return None
    if c is None:
        c = {"key": None, "slots": 0, "real": 0, "dummy": 0, "per_template": [], "per_chain": {}}
    _TALLY["items_templated"] += 1
    _TALLY["slots"] += c["slots"]
    _TALLY["real"] += c["real"]
    form = (
        {"form": ROW_BORN}
        if isinstance(feats, dict)
        and all(k in feats for k in PRECURSOR_KEYS)
        and not any(k in feats for k in DENSE_KEYS)
        else {}
    )
    _emit(
        event="census",
        item=name,
        slots=c["slots"],
        real=c["real"],
        dummy=c["dummy"],
        **form,
        per_chain=",".join(f"{a}:{k}" for a, k in c["per_chain"].items()) or "-",
        mask=c["key"] or "none",
    )
    if c["real"] == 0:
        _TALLY["all_dummy"] += 1
        _emit(event="all_dummy", item=name, slots=c["slots"])
    return c


def exit_fields() -> dict:
    t = tally()
    if not t["items_templated"] and not t["none"]:
        return {"templates": "off"}
    return {
        "templates": "on",
        "tmpl_items": t["items_templated"],
        "tmpl_slots": t["slots"],
        "tmpl_real": t["real"],
        "tmpl_searches": t["searches"],
        "tmpl_hits": t["hits"],
        "tmpl_kept": t["kept"],
        "tmpl_dropped": t["dropped_error"] + t["dropped_warning"],
        "tmpl_none": t["none"],
        **({"tmpl_all_dummy": t["all_dummy"]} if t["all_dummy"] else {}),
    }
