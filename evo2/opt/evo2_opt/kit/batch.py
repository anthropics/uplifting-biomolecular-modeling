# Restates code from Evo 2's scoring.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): builds each token row in NumPy.
"""Faster `evo2.scoring.prepare_batch` that builds each token row as one NumPy array.

Outputs are unchanged. Falls back to upstream unless given strings and a CharLevelTokenizer.
"""

from __future__ import annotations

import numpy as np
import torch

import evo2.scoring as _scoring
from vortex.model.tokenizer import CharLevelTokenizer

LEVER = "S1_prepare_batch_numpy_rows"
_ORIG = {"prepare_batch": _scoring.prepare_batch}


def _char_level(tokenizer) -> bool:
    if not (isinstance(tokenizer, CharLevelTokenizer) and type(tokenizer).tokenize is CharLevelTokenizer.tokenize):
        return False
    # A patch to the instance or to its class is defined in another module.
    return getattr(tokenizer.tokenize, "__globals__", {}).get("__name__") == CharLevelTokenizer.__module__


def prepare_batch(seqs, tokenizer, prepend_bos: bool = False, device: str = "cuda:0"):
    if not _char_level(tokenizer) or not all(isinstance(s, str) for s in seqs):
        return _ORIG["prepare_batch"](seqs, tokenizer, prepend_bos=prepend_bos, device=device)
    seq_lengths = [len(seq) for seq in seqs]
    max_seq_length = max(seq_lengths)
    bos = np.full(int(prepend_bos), tokenizer.eod_id, dtype=np.int64)
    input_ids = []
    for seq in seqs:
        # Token ids are the UTF-8 bytes, as in CharLevelTokenizer.tokenize(seq).
        ids = np.frombuffer(seq.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        padding = np.full(max_seq_length - len(seq), tokenizer.pad_id, dtype=np.int64)
        row = np.concatenate([bos, ids, padding])
        input_ids.append(torch.from_numpy(row).to(device).unsqueeze(0))
    input_ids = torch.cat(input_ids, dim=0)
    return input_ids, seq_lengths


def install() -> str:
    if _scoring.prepare_batch is not prepare_batch:
        _ORIG["prepare_batch"] = _scoring.prepare_batch
        _scoring.prepare_batch = prepare_batch
    return LEVER


def remove() -> None:
    _scoring.prepare_batch = _ORIG["prepare_batch"]


def is_installed() -> bool:
    return _scoring.prepare_batch is prepare_batch
