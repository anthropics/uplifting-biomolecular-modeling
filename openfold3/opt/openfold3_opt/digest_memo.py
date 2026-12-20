"""On-disk cache of SHA-256 digests for weight files, keyed by stat fields."""

import hashlib
import json
import os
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
    from opt_core import weights_folder  # Lazy import lets the kit check opt_core's version first.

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


def digest(path, memo_dir, refresh=False, hasher=sha256_file):
    """Return (hexdigest, cached_utc), where cached_utc is None if just computed."""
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


def word(identity, cached_utc):
    return identity if cached_utc is None else "%s (checksum cached at %s)" % (identity, cached_utc)
