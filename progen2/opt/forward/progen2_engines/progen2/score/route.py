"""Helpers for ProGen2 log-likelihood scoring, averaged over both sequence directions.

Follows the constants and the unit grammar of the authors' likelihood.py
(stock/src/progen2/likelihood.py, salesforce/progen @ c27a419c — this repo's own vendored copy),
including `ll()` L174-200 and main L285-299.

As in upstream, any '1' and '2' terminal tokens stay in the input and are reversed with the sequence.
"""

from __future__ import annotations

FIRST_TOKEN, LAST_TOKEN = 5, 29
N_AA = LAST_TOKEN - FIRST_TOKEN + 1
BOS_TOKEN, EOS_TOKEN = 3, 4
# Default --context, as in likelihood.py L127.
DEFAULT_CONTEXT = (
    '1MGHGVSRPPVVTLRPAVLDDCPVLWRWRNDPETRQASVDEREIPVDTHTRWFEETLKRFDRKLFIVSADGVDAGMVRLDIQDRDAAVSVNIAPEWRGRGVGPRALGCLSREAFGPLALLRM'
    'SAVVKRENAASRIAFERAGFTVVDTGGPLLHSSKARLHVVAAIQARMGSTRLPGKVLVSIAGRPTIQRIAERLAVCQELDAVAVSTSVENRDDAIADLAAHLGLVCVRGSETDLIERLGRT'
    'AARTGADALVRITADCPLVDPALVDRVVGVWRRSAGRLEYVSNVFPPTFPDGLDVEVLSRTVLERLDREVSDPFFRESLTAYVREHPAAFEIANVEHPEDLSRLRWTMDYPEDLAFVEAV'
    'YRRLGNQGEIFGMDDLLRLLEWSPELRDLNRCREDVTVERGIRGTGYHAALRARGQAP2'
)


def load_tokenizer(path: str = "tokenizer.json"):
    """Load a tokenizer, following likelihood.py L60-62 create_tokenizer_custom."""
    from tokenizers import Tokenizer

    with open(path, "r") as f:
        return Tokenizer.from_str(f.read())


def encode(tokenizer, s: str) -> list:
    return list(tokenizer.encode(s).ids)


def drop_trailing_terminal(target_ids: list) -> bool:
    return len(target_ids) > 0 and target_ids[-1] in (BOS_TOKEN, EOS_TOKEN)


def assert_no_terminal(target_ids: list) -> None:
    if any(t in (BOS_TOKEN, EOS_TOKEN) for t in target_ids):
        raise AssertionError("the terminal tokens 1 and 2 can only be at the ends of the sequence")


def reverse_string(s: str) -> str:
    return s[::-1]


def rows_T(tokenizer, seq: str) -> list:
    return [("lr", encode(tokenizer, seq)), ("rl", encode(tokenizer, reverse_string(seq)))]


def scored_targets_T(ids: list) -> tuple:
    target = ids[1:]
    if not target:  # Upstream likelihood.py also fails on both inputs rejected here.
        raise ValueError(
            "the sequence has fewer than two tokens (the tokenizer drops unknown characters, such as lowercase letters)"
        )
    if min(target) < BOS_TOKEN:
        raise ValueError("<|pad|>, <|bos|> and <|eos|> cannot be scored")
    n = len(target)
    if drop_trailing_terminal(target):
        target = target[:-1]
        n -= 1
    assert_no_terminal(target)
    return n, [t - FIRST_TOKEN for t in target]


def rows_for_unit(tokenizer, unit: dict) -> list:
    key = unit["unit_key"]
    out = []
    for d, ids in rows_T(tokenizer, unit["seq"]):
        n_keep, tg = scored_targets_T(ids)
        out.append({"unit_key": key, "part": d, "input_ids": ids, "targets": tg, "n_keep": n_keep, "L": len(ids)})
    return out


def bucket_rows(rows: list, max_rows: int, max_tokens: int = None) -> list:
    """Group rows into unpadded batches by input length and target count."""
    groups, order = {}, []
    for r in rows:
        k = (r["L"], r["n_keep"])
        if k not in groups:
            groups[k] = []
            order.append(k)
        groups[k].append(r)
    batches = []
    for k in order:
        L, n_keep = k
        cap = max_rows if max_tokens is None else max(1, min(max_rows, max_tokens // max(1, L)))
        g = groups[k]
        for i in range(0, len(g), cap):
            batches.append({"L": L, "n_keep": n_keep, "rows": g[i : i + cap]})
    return batches


def combine_T(lr: dict, rl: dict) -> dict:
    return {"ll_sum": 0.5 * (lr["ll_sum"] + rl["ll_sum"]), "ll_mean": 0.5 * (lr["ll_mean"] + rl["ll_mean"])}
