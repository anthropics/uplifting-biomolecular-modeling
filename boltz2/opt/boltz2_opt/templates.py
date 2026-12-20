"""Log which Boltz-2 templates have resolved coordinates, without changing outputs.

Upstream gives no warning when a template has no resolved aligned residues.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List

TAG = "[boltz2-opt]"
GUARDS = ("templates",)
ALL_DUMMY_MARK = f"{TAG} TEMPLATES ALL DUMMY"
DROPPED_MARK = f"{TAG} TEMPLATE DROPPED"
_STATE: Dict[str, Any] = {"installed": False, "per_item": [], "seen": set(), "all_dummy": []}


def _say(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


ROW_BORN = "row_born"


def item_lines(r: dict) -> List[str]:
    line = (
        f"{TAG} TEMPLATES record={r['record']} declared={r['declared']} names={r['names']} slots={r['slots']} "
        f"live_slots={r['live_slots']} real={r['live_slots']}/{r['slots']}"
    )
    if r.get("form"):
        line += f" form={r['form']} n_gpu={r.get('n_gpu')}"
    out = [line]
    if r["live_slots"] == 0:
        out.append(
            f"{ALL_DUMMY_MARK} record={r['record']}: template slots all dummy (declared={r['declared']} "
            f"live_slots=0/{r['slots']}). No template has coordinates for its aligned residues, so the input runs "
            "without templates, as with `boltz predict`"
        )
    return out


def tp_n_gpu() -> int:
    rp = sys.modules.get("boltz2_opt.rowpair")
    try:
        return int(rp.n_gpu()) if rp is not None else 1
    except Exception:
        return 1


def featurizer_census(
    record_id: str,
    templates: list,
    token_asym: list,
    chain_asym: Dict[str, int],
    names: List[str],
    template_mask,
    coord_mask,
) -> List[dict]:
    """Count aligned and resolved tokens per template and query chain."""
    rows = []
    for t, name in enumerate(names):
        declared: Dict[str, int] = {}
        for ti in templates:
            if getattr(ti, "name", None) == name:
                ch = getattr(ti, "query_chain", None)
                declared[ch] = declared.get(ch, 0) + max(
                    0, int(getattr(ti, "query_en", 0)) - int(getattr(ti, "query_st", 0))
                )
        for ch, n_decl in declared.items():
            asym = chain_asym.get(ch)
            idx = [i for i, a in enumerate(token_asym) if a == asym] if asym is not None else []
            n_aligned = sum(1 for i in idx if float(template_mask[t][i]) > 0)
            n_res = sum(1 for i in idx if float(template_mask[t][i]) > 0 and float(coord_mask[t][i]) > 0)
            rows.append(
                {
                    "record": record_id,
                    "template": str(name),
                    "chain": str(ch),
                    "declared_residues": int(n_decl),
                    "aligned_tokens": int(n_aligned),
                    "resolved_tokens": int(n_res),
                    "dropped": n_res == 0,
                }
            )
    return rows


def census_lines(rows: List[dict]) -> List[str]:
    out = []
    for r in rows:
        out.append(
            f"{TAG} TEMPLATE record={r['record']} template={r['template']} chain={r['chain']} "
            f"aligned_residues_resolved={r['resolved_tokens']}/{r['aligned_tokens']} "
            f"declared_residues={r['declared_residues']}"
        )
        if r["dropped"]:
            out.append(
                f"{DROPPED_MARK} record={r['record']} template={r['template']} chain={r['chain']} "
                f"reason=unresolved_aligned_residues 0/{r['aligned_tokens']}"
            )
    return out


def _wrap_featurizer(FZ) -> None:
    stock = FZ.process_template_features

    def process_template_features(data, max_tokens):
        out = stock(data=data, max_tokens=max_tokens)
        try:
            rec = data.record
            names = []
            for ti in rec.templates or []:
                if ti.name not in names:
                    # Order templates by first occurrence, as upstream does (featurizerv2 lines 1781-1783).
                    names.append(ti.name)
            chain_asym = {str(c["name"]): int(c["asym_id"]) for c in data.structure.chains}
            token_asym = [int(a) for a in data.tokens["asym_id"]]
            rows = featurizer_census(
                str(rec.id),
                list(rec.templates or []),
                token_asym,
                chain_asym,
                names,
                out["template_mask"],
                coord_mask(out),
            )
            for line in census_lines(rows):
                _say(line)
        except Exception as e:  # noqa: BLE001  # If counting fails, still return upstream's features unchanged.
            _say(
                f"{TAG} TEMPLATE failed to count template coverage for record "
                f"{getattr(getattr(data, 'record', None), 'id', '?')}: {type(e).__name__}: {e}"
            )
        return out

    FZ.process_template_features = process_template_features


def item_census(records: list, coord_masks) -> List[dict]:
    """Count each record's templates and how many of them have coordinates."""
    rows = []
    for b, rec in enumerate(records or []):
        tinfos = list(getattr(rec, "templates", None) or [])
        names = sorted({str(getattr(t, "name", "")) for t in tinfos})
        tm = coord_masks[b] if coord_masks is not None else []
        slots = len(tm)
        live = sum(1 for t in range(slots) if _any(tm[t]))
        rows.append(
            {
                "record": str(getattr(rec, "id", b)),
                "declared": len(tinfos),
                "names": len(names),
                "slots": int(slots),
                "live_slots": int(live),
            }
        )
    return rows


def coord_mask(feats):
    """Return a mask of template tokens with a resolved CB atom or backbone frame."""
    missing = [k for k in ("template_mask_cb", "template_mask_frame") if k not in feats]
    if missing:
        raise KeyError(f"template features are missing {', '.join(missing)} (needed to count template coverage)")
    cb, fr = feats["template_mask_cb"], feats["template_mask_frame"]
    try:
        return (cb > 0) | (fr > 0)
    except TypeError:
        return _or_lists(cb, fr)


def _or_lists(a, b):
    if isinstance(a, (list, tuple)):
        return [_or_lists(x, y) for x, y in zip(a, b)]
    return 1.0 if (float(a) > 0 or float(b) > 0) else 0.0


def _any(row) -> bool:
    try:
        return bool(row.any())
    except AttributeError:
        return any(float(x) > 0 for x in row)


def check_batch(feats) -> List[dict]:
    """Log and return template counts once per record that has templates."""
    rows = item_census(feats.get("record") or [], coord_mask(feats))
    fresh = []
    for r in rows:
        if r["declared"] == 0 or r["record"] in _STATE["seen"]:
            continue
        _STATE["seen"].add(r["record"])
        _STATE["per_item"].append(r)
        fresh.append(r)
        P = tp_n_gpu()
        if P > 1:
            r["form"] = ROW_BORN
            r["n_gpu"] = P
        if r["live_slots"] == 0:
            _STATE["all_dummy"].append(r["record"])
        for line in item_lines(r):
            _say(line)
    return fresh


def _wrap_forward(B2) -> None:
    stock = B2.Boltz2.forward

    def forward(self, feats, *args, **kwargs):
        check_batch(feats)
        return stock(self, feats, *args, **kwargs)

    B2.Boltz2.forward = forward


def apply(spec=None) -> List[str]:
    """Install the template wrappers once and return the guard names."""
    if _STATE["installed"]:
        return list(GUARDS)
    import boltz.data.feature.featurizerv2 as FZ
    import boltz.model.models.boltz2 as B2

    _wrap_featurizer(FZ)
    _wrap_forward(B2)
    _STATE["installed"] = True
    _say(
        f"{TAG} GUARD name=templates state=on impl=boltz2_opt/templates.py origin=kit "
        "sites=featurizerv2.process_template_features,Boltz2.forward"
    )
    return list(GUARDS)


def report() -> Dict[str, Any]:
    items = list(_STATE["per_item"])
    return {
        "installed": bool(_STATE["installed"]),
        "items_checked": len(items),
        "declared": sum(r["declared"] for r in items),
        "live": sum(r["live_slots"] for r in items),
        "all_dummy": list(_STATE["all_dummy"]),
        "per_item": items,
    }
