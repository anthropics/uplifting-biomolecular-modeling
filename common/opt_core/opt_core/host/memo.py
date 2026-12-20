"""Content-addressed cache for costly host-side builds such as features, MSAs and embeddings.

Keys must cover every input that determines the value, including the seed. Pickled disk entries are
loaded only if their sha256 matches and the cache files pass owner and permission checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Mapping, Optional

from .. import report
from .events import HostEvent, HostRefused

LEVER = "host.memo"
DIGEST_VERSION = "d1"  # Part of every key. Change it whenever the encoding below changes.


class MemoMismatch(RuntimeError):
    """Raised when a verification rebuild disagrees with the cached value."""

    def __init__(self, name: str, key: str, cached_digest: str, fresh_digest: str) -> None:
        self.event = HostEvent(
            LEVER,
            "MISMATCH",
            "verify",
            {"name": name, "key": key, "cached": cached_digest[:16], "fresh": fresh_digest[:16]},
        )
        super().__init__(f"HOST {LEVER} MISMATCH " + report.kv(*self.event.pairs()))


def _feed(h: "hashlib._Hash", tag: bytes, payload: bytes) -> None:
    h.update(tag)
    h.update(struct.pack("<Q", len(payload)))
    h.update(payload)


def _walk(h: "hashlib._Hash", obj: Any) -> None:
    t = type(obj)
    mod = t.__module__
    if obj is None:
        _feed(h, b"N", b"")
    elif t is bool:
        _feed(h, b"B", b"1" if obj else b"0")
    elif t is int:
        _feed(h, b"I", str(obj).encode())
    elif t is float:
        _feed(h, b"F", struct.pack("<d", obj))
    elif t is str:
        _feed(h, b"S", obj.encode("utf-8", "surrogatepass"))
    elif t in (bytes, bytearray, memoryview):
        _feed(h, b"Y", bytes(obj))
    elif t in (tuple, list):
        _feed(h, b"L" if t is list else b"T", str(len(obj)).encode())
        for x in obj:
            _walk(h, x)
    elif t in (dict, OrderedDict) or isinstance(obj, Mapping):
        items = list(obj.items())
        for k, _ in items:
            if type(k) not in (str, int):
                raise HostRefused(LEVER, "undigestible:mapping_key", key_type=type(k).__name__)
        items.sort(key=lambda kv_: (type(kv_[0]).__name__, str(kv_[0])))
        _feed(h, b"D", str(len(items)).encode())
        for k, v in items:
            _walk(h, k)
            _walk(h, v)
    elif t in (set, frozenset):
        raise HostRefused(LEVER, "undigestible:set", hint="pass a sorted list")
    elif hasattr(obj, "__opt_core_digest__"):
        _feed(h, b"O", t.__name__.encode())
        _walk(h, obj.__opt_core_digest__())
    elif mod == "numpy" or mod.startswith("numpy."):
        np = sys.modules.get("numpy")
        if np is None or not isinstance(obj, (np.ndarray, np.generic)):
            raise HostRefused(LEVER, "undigestible:" + t.__name__)
        if getattr(getattr(obj, "dtype", None), "kind", "") == "O":
            raise HostRefused(LEVER, "undigestible:ndarray[object]", hint="object arrays are not supported")
        arr = np.ascontiguousarray(obj)
        _feed(h, b"A", (arr.dtype.str + "|" + ",".join(str(s) for s in arr.shape)).encode())
        _feed(h, b"a", arr.tobytes())
    elif mod == "torch" or mod.startswith("torch."):
        torch = sys.modules.get("torch")
        if torch is None or not isinstance(obj, torch.Tensor):
            raise HostRefused(LEVER, "undigestible:" + t.__name__)
        ten = obj.detach()
        if ten.device.type != "cpu":
            ten = ten.cpu()
        ten = ten.contiguous()
        _feed(h, b"P", (str(ten.dtype) + "|" + ",".join(str(s) for s in ten.shape)).encode())
        raw = ten.reshape(-1).view(torch.uint8) if ten.numel() else ten.new_empty((0,), dtype=torch.uint8)
        _feed(h, b"p", raw.numpy().tobytes())
    else:
        raise HostRefused(LEVER, "undigestible:" + t.__name__, module=mod)


def digest(obj: Any) -> str:
    """Return the sha256 hex digest of a canonical encoding of `obj`.

    Unsupported types raise HostRefused.
    """
    h = hashlib.sha256()
    h.update(DIGEST_VERSION.encode())
    _walk(h, obj)
    return h.hexdigest()


def file_digest(path: str, chunk: int = 1 << 20) -> str:
    """Return the sha256 hex digest of a file's contents.

    Use it in cache keys instead of the file's path or mtime.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def default_equal(a: Any, b: Any) -> bool:
    return digest(a) == digest(b)


def _refusal(*paths: str) -> Optional[str]:
    """Return why these cache files or their shared directory can't be trusted, or None."""
    uid = os.geteuid()
    # Stat the unnormalized path so links and ".." resolve as open() does.
    for p in (os.path.dirname(paths[0]) or ".",) + paths:
        st = os.stat(p)
        if st.st_mode & 0o022:
            return f"{p} is writable by group or others (mode {st.st_mode & 0o7777:04o}). To fix, run chmod go-w {p}"
        if uid != 0 and st.st_uid not in (uid, 0):
            return (
                f"{p} is owned by uid {st.st_uid}, not by this process (uid {uid}) or root; use a "
                f"disk_dir of your own, or chown {p}"
            )
    return None


class Memo:
    def __init__(
        self,
        name: str,
        *,
        max_entries: Optional[int] = 8,
        disk_dir: Optional[str] = None,
        verify_every: int = 0,
        equal: Callable[[Any, Any], bool] = default_equal,
        strict_disk: bool = False,
    ) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be >= 1 or None (unbounded)")
        if verify_every < 0:
            raise ValueError("verify_every must be >= 0")
        self.name = str(name)
        self.max_entries = max_entries
        self.disk_dir = disk_dir
        self.verify_every = int(verify_every)
        self.equal = equal
        self.strict_disk = bool(strict_disk)
        self._entries: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self._key_locks: Dict[str, threading.Lock] = {}
        self._t = {
            "hits": 0, "misses": 0, "builds": 0, "evictions": 0, "verified": 0, "mismatches": 0, "disk_hits": 0,
            "disk_writes": 0, "disk_corrupt": 0, "disk_unpicklable": 0, "disk_write_failed": 0, "build_s": 0.0,
        }
        self._bypass: Dict[str, int] = {}
        self.events = []
        if disk_dir is not None:
            os.makedirs(disk_dir, mode=0o755, exist_ok=True)  # Mode 0o755 so that `_refusal` accepts the directory.

    def key(self, parts: Mapping[str, Any]) -> str:
        if not isinstance(parts, Mapping) or not parts:
            raise HostRefused(LEVER, "undigestible:parts", hint="parts must be a non-empty mapping of all build inputs")
        return digest({"memo": self.name, "parts": parts})

    def get_or_build(self, parts: Mapping[str, Any], build: Callable[[], Any], *, bypass: Optional[str] = None) -> Any:
        """Return the cached value for `parts`, or build it.

        Set `bypass` to a reason string to skip the cache.
        """
        if bypass:
            return self._bypassed(bypass, build)
        k = self.key(parts)
        with self._lock:
            if k in self._entries:
                self._entries.move_to_end(k)
                value = self._entries[k]
                self._t["hits"] += 1
                nth = self._t["hits"]
                hit = True
            else:
                hit = False
                lock = self._key_locks.setdefault(k, threading.Lock())
        if hit:
            self._maybe_verify(k, value, build, nth)
            return value
        try:
            with lock:  # One builder per key. Waiting callers then find the value in memory.
                with self._lock:
                    if k in self._entries:
                        self._entries.move_to_end(k)
                        self._t["hits"] += 1
                        return self._entries[k]
                    self._t["misses"] += 1
                value, from_disk = self._disk_read(k)
                if not from_disk:
                    t0 = time.perf_counter()
                    value = build()
                    dt = time.perf_counter() - t0
                    with self._lock:
                        self._t["builds"] += 1
                        self._t["build_s"] += dt
                    self._disk_write(k, parts, value)
                with self._lock:
                    self._entries[k] = value
                    self._entries.move_to_end(k)
                    if self.max_entries is not None:
                        while len(self._entries) > self.max_entries:
                            self._entries.popitem(last=False)
                            self._t["evictions"] += 1
                return value
        finally:
            with self._lock:  # Drop the key's lock even if the build fails.
                self._key_locks.pop(k, None)

    def _bypassed(self, reason: str, build: Callable[[], Any]) -> Any:
        with self._lock:
            first = reason not in self._bypass
            self._bypass[reason] = self._bypass.get(reason, 0) + 1
            if first:
                self.events.append(HostEvent(LEVER, "BYPASS", str(reason), {"name": self.name}))
        return build()

    def _maybe_verify(self, k: str, cached: Any, build: Callable[[], Any], nth_hit: int) -> None:
        if not self.verify_every or nth_hit % self.verify_every:
            return
        fresh = build()
        with self._lock:
            self._t["verified"] += 1
        if not self.equal(cached, fresh):
            with self._lock:
                self._t["mismatches"] += 1
            try:
                cd, fd = digest(cached), digest(fresh)
            except HostRefused:
                cd, fd = "n/a", "n/a"
            exc = MemoMismatch(self.name, k[:16], cd, fd)
            self.events.append(exc.event)
            raise exc

    def _paths(self, k: str):
        return os.path.join(self.disk_dir, k + ".pkl"), os.path.join(self.disk_dir, k + ".json")

    def _disk_read(self, k: str):
        if self.disk_dir is None:
            return None, False
        pkl, meta = self._paths(k)
        if not (os.path.isfile(pkl) and os.path.isfile(meta)):
            return None, False
        try:
            why = _refusal(pkl, meta)
        except OSError as exc:
            why = f"{pkl} could not be checked ({exc})"
        if why is not None:  # Treat a rejected entry as absent without reading it.
            with self._lock:
                self._t["disk_corrupt"] += 1
            print(
                f"[opt_core.host.memo:{self.name}] Cannot use cache entry {pkl}, falling back to rebuilding it: {why}",
                file=sys.stderr,
                flush=True,
            )
            return None, False
        try:
            with open(meta, encoding="utf-8") as fh:
                doc = json.load(fh)
            with open(pkl, "rb") as fh:
                raw = fh.read()
            if hashlib.sha256(raw).hexdigest() != doc.get("value_sha256") or doc.get("key") != k:
                print(
                    f"[opt_core.host.memo:{self.name}] Cache entry {pkl} is truncated or corrupted (checksum or key "
                    f"does not match {meta}), "
                    f"{'aborting because strict_disk is set' if self.strict_disk else 'falling back to rebuilding and overwriting it'}.",
                    file=sys.stderr,
                    flush=True,
                )
                raise ValueError("sha256 mismatch")
            value = pickle.loads(raw)
        except Exception as exc:
            with self._lock:
                self._t["disk_corrupt"] += 1
                if self._t["disk_corrupt"] == 1:
                    self.events.append(
                        HostEvent(
                            LEVER,
                            "FALLBACK",
                            "disk_corrupt",
                            {"name": self.name, "key": k[:16], "error": type(exc).__name__},
                        )
                    )
            if self.strict_disk:
                raise HostRefused(LEVER, "disk_corrupt", name=self.name, key=k[:16], error=type(exc).__name__)
            return None, False
        with self._lock:
            self._t["disk_hits"] += 1
        return value, True

    def _disk_write(self, k: str, parts: Mapping[str, Any], value: Any) -> None:
        if self.disk_dir is None:
            return
        try:
            raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001  # Unpicklable values are cached in memory only.
            with self._lock:
                self._t["disk_unpicklable"] += 1
                if self._t["disk_unpicklable"] == 1:
                    self.events.append(
                        HostEvent(
                            LEVER,
                            "FALLBACK",
                            "disk_unpicklable",
                            {"name": self.name, "key": k[:16], "error": type(exc).__name__},
                        )
                    )
            return
        doc = {
            "memo": self.name,
            "key": k,
            "digest_version": DIGEST_VERSION,
            "parts_digest": digest(dict(parts)),
            "value_sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "written_unix": time.time(),
        }
        pkl, meta = self._paths(k)
        try:
            for path, payload in ((pkl, raw), (meta, json.dumps(doc, sort_keys=True).encode())):
                fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=self.disk_dir)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(payload)
                    os.replace(tmp, path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
        except OSError as exc:
            with self._lock:
                self._t["disk_write_failed"] += 1
                if self._t["disk_write_failed"] == 1:
                    self.events.append(
                        HostEvent(
                            LEVER,
                            "FALLBACK",
                            "disk_write_failed",
                            {"name": self.name, "key": k[:16], "error": type(exc).__name__},
                        )
                    )
            return
        with self._lock:
            self._t["disk_writes"] += 1

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def evidence(self) -> dict:
        return {
            "lever": LEVER,
            "memo": self.name,
            "max_entries": "unbounded" if self.max_entries is None else self.max_entries,
            "disk": self.disk_dir or "none",
            "verify_every": self.verify_every,
        }

    def active_line(self, tag: str, name: str = "F6.feature_cache", origin: str = "core") -> str:
        ev = self.evidence()
        return HostEvent(LEVER, "ACTIVE", "", {k: v for k, v in ev.items() if k != "lever"}).lever_line(
            tag, name, origin
        )

    def tally(self) -> dict:
        with self._lock:
            out = dict(self._t)
            out["bypass"] = dict(self._bypass)
            out["entries"] = len(self._entries)
        out["name"] = self.name
        out["build_s"] = round(out["build_s"], 3)
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = OrderedDict()
        for k in (
            "name", "hits", "misses", "builds", "bypass", "evictions", "verified", "mismatches", "disk_hits",
            "disk_writes", "disk_corrupt", "disk_unpicklable", "disk_write_failed", "entries", "build_s",
        ):
            fields[k] = t[k]
        return HostEvent(LEVER, "TALLY", "", fields).line(tag)

    def register_exit_tally(self, tag: str) -> bool:
        return report.register_exit_tally(tag + ":" + LEVER + ":" + self.name, lambda: self.tally_line(tag))
