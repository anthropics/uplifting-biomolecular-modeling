"""Cache sha256 digests of weight files on disk, keyed by path, size, mtime, inode and ctime."""

import functools
import hashlib
import json
import os
import sys
import time

MEMO_NAME = "weights_digests.json"
CHUNK = 8 << 20


def sha256_file(path, chunk=CHUNK):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def real_path(path):
    from opt_core import weights_folder  # Deferred so the kit can check opt_core's version first.

    return weights_folder.real(path)


def stat_key(path):
    real = real_path(path)
    st = os.stat(real)
    # Inode and ctime catch replaced files.
    return json.dumps([real, st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns])


def _load(memo_path):
    try:
        with open(memo_path) as fh:
            table = json.load(fh)
    except (OSError, ValueError):
        return {}
    return table if isinstance(table, dict) else {}


def _store(memo_path, table):
    os.makedirs(os.path.dirname(memo_path) or ".", exist_ok=True)
    tmp = "%s.tmp.%d" % (memo_path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
    os.replace(tmp, memo_path)


@functools.cache
def _note_earlier(memo_dir):
    print(
        f"NOTE: using weight checksums that an earlier release cached in {memo_dir}, which can miss a replaced file. "
        "To renew them, run the same command once while that directory is writable",
        file=sys.stderr,
    )


def _cached(key, memo_dir):
    """Return the cached entry for `key`, or an entry without ctime cached after the file last changed."""
    table = _load(os.path.join(memo_dir, MEMO_NAME))
    *fields, ctime_ns = json.loads(key)
    earlier = json.dumps(fields)
    # Use the entry without ctime only if the cache is read-only and has no ctime entry for this file.
    if os.access(memo_dir, os.W_OK) or any(k.startswith(earlier[:-1] + ",") for k in table):
        return table.get(key)
    entry = table.get(earlier)
    if isinstance(entry, dict) and time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ctime_ns // 10**9)) < str(
        entry.get("utc") or ""
    ):
        _note_earlier(memo_dir)
        return entry
    return None


def digest(path, memo_dir, refresh=False, hasher=sha256_file):
    """Return (hexdigest, cached_utc), with cached_utc None if this call hashed the file."""
    key = stat_key(path)
    memo_path = os.path.join(memo_dir, MEMO_NAME)
    if not refresh:
        entry = _cached(key, memo_dir)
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
    entry = _cached(stat_key(path), memo_dir)
    if not (isinstance(entry, dict) and isinstance(entry.get("sha256"), str)):
        raise RuntimeError(
            "cached checksum not found for weights file %s. The launching process must compute "
            "it before the ranks start" % path
        )
    return entry["sha256"], entry.get("utc") or "unknown-time"


def word(identity, cached_utc):
    return identity if cached_utc is None else "%s (checksum cached at %s)" % (identity, cached_utc)
