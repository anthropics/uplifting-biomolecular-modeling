"""Test helpers for comparing log lines and manifests, and running sharded code on threads."""

from __future__ import annotations

import re
import threading
import traceback
from typing import Callable, Iterable, Mapping, Sequence


def _matches(spec: str, line: str) -> bool:
    if spec.startswith("re:"):
        return re.search(spec[3:], line) is not None
    return spec == line


def golden_lines(expected: Sequence[str], produced: Iterable[str], forbid: Sequence[str] = ()) -> dict:
    """Match produced lines against literal or `re:` regex specs, and report forbidden lines."""
    produced = [ln.rstrip("\n") for ln in produced]
    unmatched = [spec for spec in expected if not any(_matches(spec, ln) for ln in produced)]
    forbidden = [ln for ln in produced if any(_matches(spec, ln) for spec in forbid)]
    return {"unmatched": unmatched, "forbidden": forbidden, "ok": not unmatched and not forbidden}


def _flatten(doc, prefix: str = "") -> dict:
    out = {}
    if isinstance(doc, Mapping):
        for k, v in doc.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        if not doc:
            out[prefix.rstrip(".")] = {}
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            out.update(_flatten(v, f"{prefix}{i}."))
        if not doc:
            out[prefix.rstrip(".")] = []
    else:
        out[prefix.rstrip(".")] = doc
    return out


def manifest_diff(record: Mapping, new: Mapping, volatile: Sequence[str] = ()) -> dict:
    """Compare manifests by dotted path, ignoring value changes under `volatile` paths."""
    a, b = _flatten(record), _flatten(new)

    def is_volatile(path):
        return any(path == v or path.startswith(v + ".") for v in volatile)

    added = sorted(k for k in b if k not in a)
    removed = sorted(k for k in a if k not in b)
    changed = {k: (a[k], b[k]) for k in sorted(set(a) & set(b)) if a[k] != b[k] and not is_volatile(k)}
    return {"added": added, "removed": removed, "changed": changed, "ok": not removed and not changed}


def run_ranks(P: int, fn: Callable, *args, timeout_s: float = 600.0, **kwargs) -> list:
    """Run `fn(rank, P, *args, **kwargs)` on P threads and return results ordered by rank.

    Threads share the global torch RNG and monkeypatches, so create random inputs and patches
    before calling.
    """
    from .mem.rowpair.dist import ThreadHub, clear_layout_cache, register_thread_comm, unregister_thread_comm

    P = int(P)
    hub = ThreadHub(P)
    out = [None] * P
    err = [None] * P

    def body(r):
        register_thread_comm(r, P, hub)
        try:
            out[r] = fn(r, P, *args, **kwargs)
        except BaseException as e:  # noqa: BLE001
            err[r] = (e, traceback.format_exc())
            try:
                hub.bar.abort()  # Unblock peers waiting in a collective.
            except Exception:  # noqa: BLE001
                pass
        finally:
            unregister_thread_comm()

    clear_layout_cache()
    threads = [threading.Thread(target=body, args=(r,), name=f"rank{r}", daemon=True) for r in range(P)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout_s)
    alive = [t.name for t in threads if t.is_alive()]
    if alive:
        try:
            hub.bar.abort()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"run_ranks(P={P}): ranks {alive} still running after {timeout_s}s (a rank skipped a collective?)"
        )
    first = [r for r in range(P) if err[r] is not None and not isinstance(err[r][0], threading.BrokenBarrierError)]
    rest = [r for r in range(P) if err[r] is not None]
    for r in first + rest:
        raise RuntimeError(f"rank {r} failed:\n{err[r][1]}")
    return out
