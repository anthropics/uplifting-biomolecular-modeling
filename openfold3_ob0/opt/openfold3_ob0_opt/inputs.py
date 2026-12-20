"""Read upstream's query JSON and count polymer tokens per query."""

import json
from typing import Dict, Iterable, Tuple

POLYMERS = ("protein", "rna", "dna")


class InputError(ValueError):
    pass


def is_query_set(obj) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("queries"), dict)


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    if is_query_set(obj):
        return obj
    raise InputError(f'{path}: not an OpenFold3 query JSON, expected {{"queries": {{...}}}}')


def query_polymer_tokens(query: dict) -> Tuple[int, int]:
    """Return (polymer residue tokens, non-polymer chain copies) for one query."""
    n_tok = n_other = 0
    for ch in query.get("chains") or []:
        ids = ch.get("chain_ids")
        copies = len(ids) if isinstance(ids, (list, tuple)) else 1
        if str(ch.get("molecule_type", "")).lower() in POLYMERS and isinstance(ch.get("sequence"), str):
            n_tok += len(ch["sequence"]) * max(copies, 1)
        else:
            n_other += max(copies, 1)
    return n_tok, n_other


def polymer_tokens_each(query_set: dict) -> Dict[str, Tuple[int, int]]:
    return {str(name): query_polymer_tokens(q) for name, q in (query_set.get("queries") or {}).items()}


def polymer_tokens(query_set: dict) -> Tuple[int, int]:
    """Return `query_polymer_tokens` for the query with the most polymer tokens."""
    best = (0, 0)
    for nt in polymer_tokens_each(query_set).values():
        best = max(best, nt)
    return best


def subset(query_set: dict, names: Iterable[str]) -> dict:
    """Return a copy of the query set that keeps only `names`."""
    want = [str(n) for n in names]
    queries = query_set.get("queries") or {}
    missing = [n for n in want if n not in queries]
    if missing:
        raise InputError(
            f"subset: quer{'y' if len(missing) == 1 else 'ies'} not found in the query file: {', '.join(missing)}"
        )
    keep = set(want)
    return {**query_set, "queries": {k: v for k, v in queries.items() if str(k) in keep}}


def dump(query_set: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(query_set, fh, indent=1)
