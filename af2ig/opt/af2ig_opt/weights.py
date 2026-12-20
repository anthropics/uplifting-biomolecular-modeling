"""Download the AlphaFold-2 parameter file into DIR/params/ and check its pinned sha256.

Follows dl_binder_design's README ('Download AlphaFold2 Model Weights').

Usage:
    python -m af2ig_opt.weights DIR
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import sys
import tarfile
from typing import Callable, List, Optional

PREFIX = "[af2ig-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
TMP_SUFFIX = ".download_tmp"
CHUNK = 8 << 20
PROGRESS_EVERY = 512 << 20


class _HashingReader:
    """Wrap a stream to hash and count bytes read, printing progress."""

    def __init__(self, raw, total, out):
        self.raw, self.total, self.out = raw, total, out
        self.sha256, self.bytes, self._next = hashlib.sha256(), 0, PROGRESS_EVERY

    def read(self, size=-1):
        b = self.raw.read(size)
        if b:
            self.sha256.update(b)
            self.bytes += len(b)
            if self.bytes >= self._next:
                print(
                    f"{PREFIX}   {self.bytes / 1e9:.1f} GB of {self.total / 1e9:.1f} GB read"
                    if self.total
                    else f"{PREFIX}   {self.bytes / 1e9:.1f} GB read",
                    file=self.out,
                    flush=True,
                )
                self._next += PROGRESS_EVERY
        return b

    def drain(self):
        while self.read(CHUNK):
            pass


def _urlopen(url):
    import urllib.request

    return urllib.request.urlopen(url, timeout=120)  # noqa: S310


def fetch_member(source: dict, member: str, target: str, opener: Callable = _urlopen, out=None) -> dict:
    """Stream the archive at `source['url']` and extract the entry named `member` to `target`.

    Entries are matched by basename. Returns {archive_sha256, archive_bytes, archive_pinned,
    member_bytes}.
    """
    out = out or sys.stdout
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + TMP_SUFFIX
    if os.path.lexists(tmp):
        os.remove(tmp)  # Remove the leftover temp file first, in case it is a link.
        print(f"{PREFIX}   removed incomplete download {tmp}", file=out, flush=True)
    resp = opener(source["url"])
    try:
        total = getattr(resp, "length", None)
        if total is None:
            try:
                total = int(resp.headers.get("Content-Length"))  # type: ignore[union-attr]
            except Exception:
                total = source.get("bytes") or 0  # noqa: BLE001
        reader = _HashingReader(resp, int(total or source.get("bytes") or 0), out)
        want = os.path.basename(member)
        got = None
        with tarfile.open(fileobj=reader, mode="r|*") as tf:
            for ti in tf:
                if not ti.isfile() or os.path.basename(ti.name) != want:
                    continue
                src = tf.extractfile(ti)
                with open(tmp, "xb") as fh:
                    shutil.copyfileobj(src, fh, CHUNK)
                got = ti.size
                if os.path.getsize(tmp) != ti.size:
                    raise OSError(f"{tmp} is incomplete ({os.path.getsize(tmp)} of {ti.size} bytes)")
        reader.drain()  # Read the remaining bytes so the archive hash covers all of them.
    finally:
        close = getattr(resp, "close", None)
        if close:
            close()
    if got is None:
        raise FileNotFoundError(
            f"the archive at {source['url']} holds no member named {want} ({reader.bytes} bytes read)"
        )
    os.replace(tmp, target)
    digest = reader.sha256.hexdigest()
    return {
        "archive_sha256": digest,
        "archive_bytes": reader.bytes,
        "archive_pinned": digest == source.get("sha256"),
        "member_bytes": got,
    }


def _routes_gate(params_dir: str) -> dict:
    """Check the weights in `params_dir` with `stack.weights_gate`, recomputing the cached hash."""
    from . import stack

    environ = dict(os.environ)
    environ[stack.ENV_AF2_PARAMS] = params_dir
    return stack.weights_gate(environ=environ, refresh=True)


def fetch(
    params_dir: str,
    pins: Optional[dict] = None,
    opener: Optional[Callable] = None,
    matcher: Optional[Callable[[str], dict]] = None,
    out=None,
) -> int:
    """Download the parameter file if missing, then check its sha256 against the pin."""
    out = out or sys.stdout
    from . import stack

    params_dir = stack.absolute(params_dir)
    os.makedirs(params_dir, exist_ok=True)
    if pins is None:
        pins = stack.pins()
    W = pins["weights"]
    rel = W["file"]
    target = os.path.join(params_dir, rel)
    matcher = matcher or _routes_gate
    if os.path.isfile(target):
        print(f"{PREFIX} {rel}: present", file=out, flush=True)
    else:
        src = W.get("source") or {}
        if not src.get("url"):
            print(f"{PREFIX} FAILED: stock/PINS.json has no download URL for {rel}", file=out, flush=True)
            return EXIT_FAIL
        print(
            f"{PREFIX} {rel}: fetching {src['url']} ({src.get('bytes', '?')} bytes). Only {rel} "
            f"({W.get('bytes', '?')} bytes) is kept",
            file=out,
            flush=True,
        )
        try:
            r = fetch_member(src, rel, target, opener=opener or _urlopen, out=out)
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED fetching {rel}: {type(e).__name__}: {e}", file=out, flush=True)
            return EXIT_FAIL
        line = f"{PREFIX}   archive read: {r['archive_bytes']} bytes, sha256 {r['archive_sha256'][:16]}…"
        print(
            line
            + (
                " (the pinned archive)"
                if r["archive_pinned"]
                else f" (expected {str(src.get('sha256'))[:16]}…, so the weights file itself is checked next)"
            ),
            file=out,
            flush=True,
        )
    v = matcher(params_dir)
    if not v.get("pinned"):
        have = v.get("sha256")
        print(
            f"{PREFIX} REFUSED: {rel} under {params_dir} "
            + (
                (
                    f"has sha256 {str(have)[:16]}…, expected {str(v.get('pin') or W['sha256'])[:16]}…. To download it "
                    "again, move the file aside and rerun this command."
                )
                if have
                else f"is missing ({'; '.join(v.get('bad') or []) or 'absent'})"
            ),
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    note = f"; {v['memo_note']}" if v.get("memo_note") else ""
    print(
        f"{PREFIX} WEIGHTS OK: 1/1 files verified in {params_dir} ({rel} sha256 {str(v.get('sha256'))[:16]}…{note}). "
        f"To use them, run: export AF2_PARAMS={shlex.quote(params_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m af2ig_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
