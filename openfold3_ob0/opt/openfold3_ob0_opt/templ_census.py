"""Count declared templates and detect chains that reach the model without them."""

from __future__ import annotations

import os
import sys
from typing import List, Optional, Dict, Mapping

from .inputs import POLYMERS

from .report import TAG

TEMPLATE_FILE_KEYS = ("template_alignment_file_path", "template_cif_paths")  # Chain keys that name template files.
MISSING_NAMED = 5  # Maximum number of missing paths to print.
EXIT_TEMPLATES_DROPPED = 5
# Template masks of shape [..., n_templ, n_token]. Empty template slots are all zero.
TEMPLATE_SLOT_MASKS = ("template_pseudo_beta_mask", "template_backbone_frame_mask")
DROP_LABEL = "templates_dropped"
REASON_DUMMY, REASON_UNOBSERVED = "dummy_only", "unobserved"
REASON_CHAIN = "chain_untemplated"
ALLOW_FLAG = "--allow-template-drop"
ROW_BORN_FLAG = "_lazy_template_real"
_FEATURISED: Dict[str, dict] = {}  # Template slot counts for each item the model has seen.
_DROPS: Optional[List[dict]] = None

_LAST: Optional[dict] = None


def _files(chain: dict) -> List[str]:
    out: List[str] = []
    for key in TEMPLATE_FILE_KEYS:
        v = chain.get(key)
        if isinstance(v, str) and v:
            out.append(v)
        elif isinstance(v, (list, tuple)):
            out += [str(x) for x in v if x]
    return out


def census(query_set: dict) -> dict:
    """Count template declarations and missing template files in a query set."""
    queries = query_set.get("queries") or {}
    templated = untemplated = 0
    files: List[str] = []
    templated_queries: Dict[str, int] = {}
    templated_instances: Dict[str, int] = {}
    for name, q in queries.items():
        for ch in (q or {}).get("chains") or []:
            if str(ch.get("molecule_type", "")).lower() not in POLYMERS:
                continue
            named = _files(ch)
            if named:
                templated += 1
                files += named
                templated_queries[str(name)] = templated_queries.get(str(name), 0) + 1
                templated_instances[str(name)] = templated_instances.get(str(name), 0) + _instances(ch)
            else:
                untemplated += 1
    missing = [f for f in files if not os.path.exists(f)]
    return {
        "queries": len(queries),
        "chains_templated": templated,
        "chains_untemplated": untemplated,
        "template_files": len(files),
        "template_files_resolved": len(files) - len(missing),
        "missing": missing,
        "templated_queries": templated_queries,
        "templated_instances": templated_instances,
    }


def _instances(chain: dict) -> int:
    ids = chain.get("chain_ids")
    return max(1, len(ids)) if isinstance(ids, (list, tuple)) else 1


def line(c: dict) -> str:
    if not c.get("enabled", True):
        return (
            f"[{TAG}] TEMPLATES DISABLED (--use-templates false): "
            f"queries_with_template_paths={len(c['templated_queries'])}"
        )
    s = (
        f"[{TAG}] TEMPLATES DECLARED queries={c['queries']} chains_templated={c['chains_templated']} "
        f"chains_untemplated={c['chains_untemplated']} "
        f"files_resolved={c['template_files_resolved']}/{c['template_files']}"
    )
    if c["missing"]:
        more = len(c["missing"]) - MISSING_NAMED
        s += " missing=" + ",".join(c["missing"][:MISSING_NAMED]) + (f",+{more} more" if more > 0 else "")
    return s


def record(query_set: dict, stream=None, enabled: bool = True) -> dict:
    """Count template declarations and save them for counters().

    If `enabled` is False, declared() reports no templated queries.
    """
    global _LAST
    from .report import process_role

    c = census(query_set)
    c["enabled"] = bool(enabled)
    _LAST = c
    if process_role() == "main":
        if c["missing"] or (not enabled and c["templated_queries"]) or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(line(c), file=stream or sys.stderr, flush=True)
    return c


def record_file(query_json: Optional[str], stream=None, enabled: bool = True) -> Optional[dict]:
    if not query_json:
        return None
    from . import inputs

    try:
        qs = inputs.load(query_json)
    except (OSError, ValueError):
        return None
    return record(qs, stream, enabled)


def counters() -> dict:
    if _LAST is None:
        return {}
    if not _LAST.get("enabled", True):
        return {"templ_declared": 0, "templ_disabled_paths": _LAST["template_files"]}
    return {
        "templ_declared": _LAST["chains_templated"],
        "templ_untemplated": _LAST["chains_untemplated"],
        "templ_files": _LAST["template_files"],
        "templ_files_resolved": _LAST["template_files_resolved"],
    }


def reset() -> None:
    global _LAST, _DROPS
    _LAST = None
    _DROPS = None
    _FEATURISED.clear()


def declared() -> Dict[str, int]:
    if not (_LAST or {}).get("enabled", True):
        return {}
    return dict((_LAST or {}).get("templated_queries") or {})


def leave_out(queries) -> None:
    """Stop checking templates for queries that `skip_existing` skips."""
    for query in queries:
        if declared().get(query):
            del _LAST["templated_queries"][query]
            sys.stderr.write(
                f"[{TAG}] NOTE skip_existing skips {query}, so template usage is not checked for it. To predict it "
                "again, use another --output-dir.\n"
            )


def declared_instances() -> Dict[str, int]:
    if not (_LAST or {}).get("enabled", True):
        return {}
    return dict((_LAST or {}).get("templated_instances") or {})


def slots_featurised(batch) -> Optional[dict]:
    """Count allocated and nonempty template slots in a featurized batch."""
    get = getattr(batch, "get", None)
    if get is None:
        return None
    for key in TEMPLATE_SLOT_MASKS:
        m = get(key)
        if m is None or not hasattr(m, "shape") or len(m.shape) < 2:
            continue
        try:
            t, n = int(m.shape[-2]), int(m.shape[-1])
            flat = m.reshape(-1, t, n)
            per_slot = (flat != 0).any(-1).any(0)  # True for each nonempty slot.
            real = int(per_slot.sum().item() if hasattr(per_slot.sum(), "item") else per_slot.sum())
        except Exception:  # noqa: BLE001
            continue
        rec = {"slots": t, "real_slots": real, "key": key}
        chains = _chains_real(get, flat)
        if chains is not None:
            rec["chains_real"], rec["chains"] = chains
        if _row_born(get):
            rec["form"] = "row_born"
        return rec
    return None


def _chains_real(get, flat) -> Optional[tuple]:
    """Return (n_chains_with_templates, n_chains).

    An `asym_id` of 0 marks padding.
    """
    a = get("asym_id")
    if a is None or not hasattr(a, "shape") or int(a.shape[-1]) != int(flat.shape[-1]):
        return None
    try:
        asym = a.reshape(-1, int(a.shape[-1]))[0]
        real_tok = (flat != 0).any(1).any(0)
        ids = {int(x) for x in asym.tolist() if int(x) != 0}
        real_ids = {int(x) for x, r in zip(asym.tolist(), real_tok.tolist()) if r and int(x) != 0}
    except Exception:  # noqa: BLE001
        return None
    return len(real_ids), len(ids)


def _row_born(get) -> bool:
    f = get(ROW_BORN_FLAG)
    try:
        return f is not None and bool((f.reshape(-1) != 0).any())
    except Exception:  # noqa: BLE001
        return False


def observe(item: str, batch) -> Optional[dict]:
    """Record an item's template slot counts, keeping the highest across repeated calls."""
    rec = slots_featurised(batch)
    if rec is None:
        return None
    _keep(item, rec)
    return rec


def _keep(item: str, rec: dict) -> None:
    prev = _FEATURISED.get(item)
    if prev is None or (rec["real_slots"], rec.get("chains_real") or 0) >= (
        prev["real_slots"],
        prev.get("chains_real") or 0,
    ):
        _FEATURISED[item] = rec


def featurised() -> Dict[str, dict]:
    return {k: dict(v) for k, v in _FEATURISED.items()}


def judge(
    declared_by_query: Mapping[str, int],
    featurised_by_item: Mapping[str, dict],
    instances_by_query: Optional[Mapping[str, int]] = None,
) -> List[dict]:
    """Return a record for each query whose declared templates were dropped or never observed."""
    global _DROPS
    instances = declared_instances() if instances_by_query is None else dict(instances_by_query)
    drops: List[dict] = []
    for query, n_chains in sorted((declared_by_query or {}).items()):
        if int(n_chains) < 1:
            continue
        rec = featurised_by_item.get(query) or featurised_by_item.get(str(query).replace(" ", "_"))
        if rec is None:
            drops.append(
                {
                    "query": query,
                    "chains_templated": int(n_chains),
                    "slots": None,
                    "real_slots": 0,
                    "reason": REASON_UNOBSERVED,
                }
            )
        elif int(rec.get("real_slots") or 0) == 0:
            drops.append(
                {
                    "query": query,
                    "chains_templated": int(n_chains),
                    "slots": rec.get("slots"),
                    "real_slots": 0,
                    "reason": REASON_DUMMY,
                }
            )
        elif (
            rec.get("chains_real") is not None
            and instances.get(query)
            and int(rec["chains_real"]) < int(instances[query])
        ):
            drops.append(
                {
                    "query": query,
                    "chains_templated": int(n_chains),
                    "slots": rec.get("slots"),
                    "real_slots": int(rec["real_slots"]),
                    "reason": REASON_CHAIN,
                    "chain_instances": int(instances[query]),
                    "chains_real": int(rec["chains_real"]),
                }
            )
    _DROPS = drops
    return drops


REASON_WORDS = {
    REASON_DUMMY: (
        "no templates reached the model because OpenFold3 preprocessing found or loaded none for this query (see the "
        "'Preprocessing templates' and template structure lines above for the cause)"
    ),
    REASON_UNOBSERVED: "no template features were recorded for this query",
    REASON_CHAIN: (
        "a chain with declared templates reached the model without any because the OpenFold3 pipeline dropped them, "
        "although the query still has at least one template (see the TEMPLATE INPUT DROPPED, TEMPLATE DROPPED and "
        "TEMPLATES chain= lines above for the chain and the cause)"
    ),
}


def drop_lines(drops: List[dict]) -> List[str]:
    out: List[str] = []
    for d in drops:
        if d["reason"] == REASON_CHAIN:
            out.append(
                f"[{TAG}] TEMPLATES DROPPED: query={d['query']} declared chains_templated={d['chains_templated']} "
                f"chain_instances={d['chain_instances']} chains_real={d['chains_real']} real_slots={d['real_slots']} "
                f"slots={d['slots']} ({REASON_WORDS[REASON_CHAIN]})"
            )
        else:
            out.append(
                f"[{TAG}] TEMPLATES DROPPED: query={d['query']} declared chains_templated={d['chains_templated']} "
                f"real_slots=0 slots={d['slots'] if d['slots'] is not None else 'unknown'} "
                f"({REASON_WORDS.get(d['reason'], d['reason'])})"
            )
    return out


def featurised_lines(declared_by_query: Mapping[str, int], featurised_by_item: Mapping[str, dict]) -> List[str]:
    out: List[str] = []
    for query, n_chains in sorted((declared_by_query or {}).items()):
        rec = featurised_by_item.get(query) or featurised_by_item.get(str(query).replace(" ", "_"))
        if int(n_chains) >= 1 and rec is not None and int(rec.get("real_slots") or 0) >= 1:
            out.append(
                f"[{TAG}] TEMPLATES FEATURISED query={query} real_slots={int(rec['real_slots'])}/{rec.get('slots')}"
                + (f" form={rec['form']}" if rec.get("form") else "")
            )
    return out


def fallbacks() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in _DROPS or []:
        out[d["reason"]] = out.get(d["reason"], 0) + 1
    return out
