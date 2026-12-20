"""Lookup-table encoders for one-hot features and single-character tokens.

Each builds a 256-row table indexed by byte and encodes with one numpy gather.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


class Unavailable(RuntimeError):
    """Raised when numpy cannot be imported."""


class OutOfDomain(ValueError):
    """Raised when sequences have characters without an id and no fallback is given."""

    def __init__(self, message: str, rows: Sequence[int]):
        super().__init__(message)
        self.rows = list(rows)


def _np(who: str):
    try:
        import numpy
    except Exception as e:  # noqa: BLE001
        raise Unavailable("opt_core.seq.lut.{who} needs numpy, which did not import: {err!r}".format(who=who, err=e))
    return numpy


def _codes(np, seq: Union[str, bytes]) -> Tuple[object, bool]:
    """Return uint8 codes and whether every character is a single byte."""
    if isinstance(seq, str):
        try:
            b = seq.encode("ascii")
        except UnicodeEncodeError:
            return np.frombuffer(seq.encode("utf-8"), dtype=np.uint8), False
    else:
        b = bytes(seq)
    return np.frombuffer(b, dtype=np.uint8), True


class OneHotLUT:
    """Encode sequences as one-hot rows by byte lookup.

    Bytes that match no symbol or alias get `unknown` in every column.
    """

    def __init__(
        self,
        alphabet: str,
        *,
        unknown: float,
        dtype: str,
        on: float = 1,
        off: float = 0,
        fold_case: bool = True,
        aliases: Optional[Mapping[str, str]] = None,
    ):
        np = _np("OneHotLUT")
        if len(set(alphabet)) != len(alphabet) or not alphabet:
            raise ValueError("alphabet must be non-empty with distinct symbols: {a!r}".format(a=alphabet))
        self.alphabet, self.width = str(alphabet), len(alphabet)
        self.on, self.off, self.unknown, self.dtype, self.fold_case = (
            on,
            off,
            unknown,
            np.dtype(dtype).name,
            bool(fold_case),
        )
        self.aliases = dict(aliases or {})
        table = np.full((256, self.width), unknown, dtype=self.dtype)
        cols = {}
        for j, sym in enumerate(self.alphabet):
            if len(sym) != 1 or ord(sym) > 255:
                raise ValueError("alphabet symbols must be single bytes: {s!r}".format(s=sym))
            cols[sym] = j
        for ch, sym in self.aliases.items():
            if sym not in cols or len(ch) != 1 or ord(ch) > 255:
                raise ValueError(
                    (
                        "invalid alias {c!r} for {s!r}: the alias must be a single byte and its "
                        "target must be in the alphabet"
                    ).format(c=ch, s=sym)
                )
        for ch, j in list(cols.items()) + [(c, cols[s]) for c, s in self.aliases.items()]:
            keys = {ch, ch.lower(), ch.upper()} if self.fold_case else {ch}
            for k in keys:
                table[ord(k)] = off
                table[ord(k), j] = on
        for v in (on, off, unknown):
            if float(np.asarray(v, dtype=self.dtype)) != float(v):
                raise ValueError("value {v!r} is not exactly representable in {d}".format(v=v, d=self.dtype))
        self.table = table
        self._n_calls = 0
        self._n_symbols = 0

    def encode_codes(self, codes):
        np = _np("OneHotLUT")
        codes = np.asarray(codes)
        if codes.dtype != np.uint8:
            raise TypeError("codes must be uint8, got {d}".format(d=codes.dtype))
        self._n_calls += 1
        self._n_symbols += int(codes.size)
        return np.ascontiguousarray(self.table[codes])

    def encode(self, seq: Union[str, bytes]):
        np = _np("OneHotLUT")
        codes, single = _codes(np, seq)
        if not single:
            raise ValueError(
                "OneHotLUT.encode: sequence of length {n} contains non-ASCII characters".format(n=len(seq))
            )
        return self.encode_codes(codes)

    def encode_into(self, out, seq: Union[str, bytes], start: int = 0):
        """Write `encode(seq)` into `out[start:start + len(seq)]` and return `out`."""
        rows = self.encode(seq)
        n = rows.shape[0]
        if start < 0 or start + n > out.shape[0] or tuple(out.shape[1:]) != (self.width,):
            raise ValueError(
                "encode_into: span [{s}, {e}) does not fit out{sh}".format(s=start, e=start + n, sh=tuple(out.shape))
            )
        out[start : start + n] = rows
        return out

    def stats(self) -> dict:
        return {
            "encoder": "onehot_lut",
            "alphabet": self.alphabet,
            "dtype": self.dtype,
            "unknown": self.unknown,
            "calls": self._n_calls,
            "symbols": self._n_symbols,
        }


class TokenLUT:
    """Map single-character tokens to their ids by byte lookup."""

    def __init__(
        self,
        tok_to_idx: Mapping[str, int],
        pad_idx: int,
        bos_idx: Optional[int] = None,
        eos_idx: Optional[int] = None,
        fallback: Optional[Callable[[str], Sequence[int]]] = None,
    ):
        np = _np("TokenLUT")
        table = np.full(256, -1, dtype=np.int64)
        n_single = 0
        for tok, idx in tok_to_idx.items():
            if isinstance(tok, str) and len(tok) == 1 and ord(tok) < 256 and not tok.isspace():
                if int(idx) < 0:
                    raise ValueError("token {t!r} must have a non-negative id, got {i}".format(t=tok, i=idx))
                table[ord(tok)] = int(idx)
                n_single += 1
        if n_single == 0:
            raise ValueError("tok_to_idx has no single-character tokens")
        self.table, self.n_single = table, n_single
        self.pad_idx, self.bos_idx, self.eos_idx, self.fallback = int(pad_idx), bos_idx, eos_idx, fallback
        self._n_seqs = 0
        self._n_tokens = 0
        self._n_fallback = 0

    def encode(self, seq: str):
        np = _np("TokenLUT")
        codes, single = _codes(np, seq)
        ids = self.table[codes] if single else None
        ok = bool(single and not (ids.size and (ids < 0).any()))
        self._n_seqs += 1
        if ok:
            self._n_tokens += int(ids.size)
            return ids, True
        if self.fallback is None:
            raise OutOfDomain(
                (
                    "TokenLUT.encode: sequence of length {n} contains unsupported characters and no "
                    "fallback encoder was given"
                ).format(n=len(seq)),
                [0],
            )
        out = np.asarray(list(self.fallback(seq)), dtype=np.int64)
        self._n_fallback += 1
        self._n_tokens += int(out.size)
        return out, False

    def encode_batch(self, seqs: Iterable[str], truncation: Optional[int] = None):
        """Return padded int64 tokens [B, T] and whether the table encoded each sequence.

        `truncation` applies before BOS and EOS are added.
        """
        np = _np("TokenLUT")
        enc = []  # type: List[object]
        ok = []  # type: List[bool]
        bad = []  # type: List[int]
        for i, s in enumerate(seqs):
            try:
                ids, good = self.encode(s)
            except OutOfDomain:
                bad.append(i)
                continue
            if truncation:
                ids = ids[: int(truncation)]
            enc.append(ids)
            ok.append(good)
        if bad:
            raise OutOfDomain(
                (
                    "TokenLUT.encode_batch: {n} sequence(s) contain unsupported characters and no fallback "
                    "encoder was given: rows {r}"
                ).format(n=len(bad), r=bad),
                bad,
            )
        if not enc:
            raise ValueError("encode_batch: no sequences")
        bos, eos = (0 if self.bos_idx is None else 1), (0 if self.eos_idx is None else 1)
        width = max(int(e.shape[0]) for e in enc) + bos + eos
        tokens = np.full((len(enc), width), self.pad_idx, dtype=np.int64)
        if bos:
            tokens[:, 0] = int(self.bos_idx)
        for i, e in enumerate(enc):
            n = int(e.shape[0])
            tokens[i, bos : bos + n] = e
            if eos:
                tokens[i, bos + n] = int(self.eos_idx)
        return tokens, ok

    def stats(self) -> dict:
        return {
            "encoder": "token_lut",
            "single_char_tokens": self.n_single,
            "sequences": self._n_seqs,
            "tokens": self._n_tokens,
            "fallback": self._n_fallback,
            "has_fallback": self.fallback is not None,
        }


def line_fields(encoder, key: str = "lut") -> Dict[str, str]:
    """Return an encoder's stats as string fields for `opt_core.report.kv`."""
    s = encoder.stats() if hasattr(encoder, "stats") else dict(encoder)
    if s.get("encoder") == "onehot_lut":
        return {key: "onehot_lut", "symbols": str(s["symbols"]), "calls": str(s["calls"])}
    return {key: "token_lut", "seqs": str(s["sequences"]), "tokens": str(s["tokens"]), "fallback": str(s["fallback"])}
