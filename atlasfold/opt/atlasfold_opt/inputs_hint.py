"""Read the input FASTA at startup to get its token counts and length buckets."""

import argparse
import os
from typing import Dict, List, Sequence

# Fallback buckets, as in atlasfold.common.featurize.DEFAULT_BUCKETS.
BUCKETS = (32, 64, 128, 192, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048)


def buckets() -> Sequence[int]:
    try:
        from atlasfold.common import featurize as F

        return tuple(int(b) for b in F.DEFAULT_BUCKETS)
    except Exception:  # noqa: BLE001
        return BUCKETS


def bucket_of(tokens: int, table: Sequence[int] = None) -> int:
    """Return the smallest bucket that fits `tokens`, or `tokens` itself if none does."""
    for b in table or buckets():
        if tokens <= b:
            return int(b)
    return int(tokens)


def paths(argv: Sequence[str]) -> argparse.Namespace:
    """Parse the path flags from `argv` the same way upstream's argument parser does."""
    parser = argparse.ArgumentParser(add_help=False)
    for flags in (("-i", "--input-fasta"), ("-o", "--out-dir"), ("--model-path",), ("--lm-path",), ("--cache-dir",)):
        parser.add_argument(*flags, nargs="?")
    return parser.parse_known_args(list(argv or ()))[0]


def read_records(path: str) -> List[Dict]:
    out, name, seq = [], None, []

    def flush():
        if name is not None:
            s = "".join(seq).replace(" ", "")
            out.append({"name": name, "tokens": sum(len(c) for c in s.split(":"))})

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                name = (line[1:].split() or ["unnamed"])[0]
                seq = []
            else:
                seq.append(line)
    flush()
    return out


def from_argv(argv: Sequence[str]) -> Dict:
    path = paths(argv).input_fasta
    if not path or not os.path.isfile(path):
        return {}
    try:
        recs = read_records(path)
    except Exception:  # noqa: BLE001
        return {}
    if not recs:
        return {}
    table = buckets()
    bks = [bucket_of(r["tokens"], table) for r in recs]
    return {
        "path": path,
        "records": len(recs),
        "max_tokens": max(r["tokens"] for r in recs),
        "min_bucket": min(bks),
        "max_bucket": max(bks),
    }
