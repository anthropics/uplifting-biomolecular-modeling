"""Lookup-table one-hot DNA encoding, bit-identical to baskerville.dna.dna_1hot.

Output follows baskerville dna.py:39-92.
"""

from __future__ import annotations

import numpy as np

from . import forward, pinned

try:
    from baskerville import dna as _stock_dna

    _STOCK_DNA_1HOT = _stock_dna.dna_1hot
except Exception:  # pragma: no cover
    _stock_dna = None
    _STOCK_DNA_1HOT = None

_LUT_F16 = np.full((256, 4), 0.25, dtype="float16")
for _i, _nt in enumerate(b"ACGT"):
    _LUT_F16[_nt] = 0.0
    _LUT_F16[_nt, _i] = 1.0
_LUT_BOOL = np.zeros((256, 4), dtype="bool")
for _i, _nt in enumerate(b"ACGT"):
    _LUT_BOOL[_nt, _i] = True


def dna_1hot(seq: str, seq_len: int = None, n_uniform: bool = False, n_sample: bool = False):
    """One-hot encode `seq` with a lookup table.

    Falls back to upstream if unknown bases are randomly sampled or `seq` is not an ASCII string.
    Padding stays zero even with `n_uniform`, to match upstream's output.
    """
    if (n_sample and not n_uniform) or not (isinstance(seq, str) and seq.isascii()):
        if _STOCK_DNA_1HOT is None:
            raise RuntimeError("this call requires the original baskerville.dna.dna_1hot")
        return _STOCK_DNA_1HOT(seq, seq_len=seq_len, n_uniform=n_uniform, n_sample=n_sample)
    if seq_len is None:
        seq_len = len(seq)
        seq_start = 0
    else:
        if seq_len <= len(seq):
            seq_trim = (len(seq) - seq_len) // 2
            seq = seq[seq_trim : seq_trim + seq_len]
            seq_start = 0
        else:
            seq_start = (seq_len - len(seq)) // 2
    seq = seq.upper()
    codes = np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)
    lut = _LUT_F16 if n_uniform else _LUT_BOOL
    body = lut[codes]
    if seq_start == 0 and len(seq) == seq_len:
        return np.ascontiguousarray(body)
    out = np.zeros((seq_len, 4), dtype=lut.dtype)
    out[seq_start : seq_start + len(seq)] = body
    return out


def install() -> dict:
    """Patch baskerville's `dna_1hot` in this process and return a description of the patch."""
    if _stock_dna is None:
        raise RuntimeError("cannot import baskerville; activate your Borzoi environment")
    if not pinned.has_source(_STOCK_DNA_1HOT):
        forward.lost("dna_1hot has been edited")
        return forward.step_aside(
            {"kit_onehot": "original"}, "onehot=original", ["onehot_lut"], "dna_1hot differs from the pinned version"
        )
    # Pickle looks up functions by module, and worker processes cannot import kitlib.
    dna_1hot.__module__ = _stock_dna.__name__
    _stock_dna.dna_1hot = dna_1hot
    return {"kit_onehot": "LUT", "replaced": "baskerville.dna.dna_1hot", "stock_id": hex(id(_STOCK_DNA_1HOT))}
