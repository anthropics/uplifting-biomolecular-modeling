"""On-disk cache of weight files' sha256 digests, keyed by path and stat fields.

Writes use a temporary file and os.replace so concurrent readers never see partial contents.
"""

import hashlib
import json
import os
import tempfile
import time

MEMO_NAME = "weights_digests.json"
CHUNK = 8 << 20


def sha256_file(path, chunk=CHUNK):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stat_key(path):
    real = os.path.realpath(path)
    st = os.stat(real)
    return json.dumps([real, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino])


def _load(memo_path):
    try:
        with open(memo_path) as fh:
            table = json.load(fh)
    except (OSError, ValueError):
        return {}
    return table if isinstance(table, dict) else {}


def _store(memo_path, table):
    os.makedirs(os.path.dirname(memo_path) or ".", exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(memo_path) or ".", delete=False) as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
    os.replace(fh.name, memo_path)


def digest(path, memo_dir, refresh=False, hasher=sha256_file):
    """Return (hexdigest, cached_utc), where cached_utc is None if this call hashed the file."""
    key = stat_key(path)
    memo_path = os.path.join(memo_dir, MEMO_NAME)
    if not refresh:
        entry = _load(memo_path).get(key)
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str) and len(entry["sha256"]) == 64:
            return entry["sha256"], entry.get("utc") or "unknown-time"
    hexdigest = hasher(os.path.realpath(path))
    if not (isinstance(hexdigest, str) and len(hexdigest) == 64):
        raise ValueError("hasher returned %r, not a sha256 hex digest" % (hexdigest,))
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    table = _load(memo_path)
    table[key] = {"sha256": hexdigest, "utc": utc}
    _store(memo_path, table)
    return hexdigest, None


def rank_digest(path, memo_dir):
    """Read the digest cached by the launching process, raising on a miss."""
    entry = _load(os.path.join(memo_dir, MEMO_NAME)).get(stat_key(path))
    if not (isinstance(entry, dict) and isinstance(entry.get("sha256"), str)):
        raise RuntimeError(
            "weights digest memo miss in a rank process: the launching process digests before ranks start (%s)" % path
        )
    return entry["sha256"], entry.get("utc") or "unknown-time"


def word(words, cached_utc):
    """Append the cache timestamp to a status label if the digest was cached."""
    return words if cached_utc is None else "%s (cached digest %s)" % (words, cached_utc)
