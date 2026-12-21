"""Check whether compiled-kernel caches were warm by comparing file snapshots."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from typing import Iterable, Mapping, Optional

from .. import report

VERDICTS = ("HIT", "MISS", "n/a")
GROUP_PREFIX, GROUP_SUFFIX = "__grp__", ".json"  # Triton writes one `__grp__<kernel>.json` file per compiled kernel.


def snapshot(root: Optional[str], only: Optional[Iterable[str]] = None) -> dict:
    """Map relative paths under `root` to each file's hash, mtime, size and any read error.

    Files that disappear during the walk are skipped.
    """
    out: dict = {}
    if not root or not os.path.isdir(root):
        return out
    wanted = None if only is None else set(only)
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            if wanted is not None and rel not in wanted:
                continue
            try:
                st = os.stat(p)
                with open(p, "rb") as fh:
                    digest = hashlib.sha256(fh.read()).hexdigest()
            except FileNotFoundError:
                continue
            except OSError as e:
                out[rel] = {"sha256": None, "mtime_ns": None, "bytes": None, "unreadable": type(e).__name__}
                continue
            out[rel] = {"sha256": digest, "mtime_ns": st.st_mtime_ns, "bytes": st.st_size, "unreadable": None}
    return out


def kernel_groups(relpaths: Iterable[str]) -> list:
    """Return the sorted Triton kernel names among `__grp__<kernel>.json` paths."""
    names = set()
    for r in relpaths:
        b = os.path.basename(r)
        if b.startswith(GROUP_PREFIX) and b.endswith(GROUP_SUFFIX):
            names.add(b[len(GROUP_PREFIX) : -len(GROUP_SUFFIX)])
    return sorted(names)


def cache_witness(
    before: Mapping,
    after: Mapping,
    *,
    own: Optional[Iterable[str]] = None,
    real_compiles: Optional[int] = None,
    listed: int = 20,
) -> dict:
    """Compare before and after snapshots of one cache directory."""
    own_set = set(before) if own is None else set(own)
    unreadable = sorted(
        r
        for r in set(before) | set(after)
        if (before.get(r) or {}).get("unreadable") or (after.get(r) or {}).get("unreadable")
    )
    bad = set(unreadable)
    changed = sorted(
        r
        for r in own_set
        if r in before
        and r in after
        and r not in bad
        and (after[r]["sha256"] != before[r]["sha256"] or after[r]["mtime_ns"] != before[r]["mtime_ns"])
    )
    missing = sorted(r for r in own_set if r in before and r not in after)
    new = sorted(r for r in after if r not in before and r not in own_set)
    real = None if real_compiles is None else int(real_compiles)
    hit = not changed and not missing and not new and not unreadable and (real is None or real == 0)
    return {
        "verdict": "HIT" if hit else "MISS",
        "n_entries": len(after),
        "n_changed": len(changed),
        "n_missing": len(missing),
        "n_new": len(new),
        "n_unreadable": len(unreadable),
        "changed": changed[:listed],
        "missing": missing[:listed],
        "new": new[:listed],
        "unreadable": unreadable[:listed],
        "groups": kernel_groups(new),
        "real_compiles": real,
    }


def line_fields(name: str, witness: Optional[Mapping] = None, *, reason: Optional[str] = None, **fields) -> dict:
    """Return the fields of a cache log line as strings, in output order."""
    if witness is None:
        out = {"name": str(name), "verdict": "n/a", "reason": str(reason or "no cache directory for this code path")}
    else:
        w = witness
        out = {
            "name": str(name),
            "verdict": str(w["verdict"]),
            "entries": str(w["n_entries"]),
            "changed": str(w["n_changed"]),
            "missing": str(w["n_missing"]),
            "new": str(w["n_new"]),
            "unreadable": str(w["n_unreadable"]),
            "groups": report.join(w["groups"]),
            "compiles": "none" if w["real_compiles"] is None else str(w["real_compiles"]),
        }
    for k, v in fields.items():
        out[str(k)] = report.kv((k, v)).split("=", 1)[1]
    return out


def witness_line(
    tag: str, name: str, witness: Optional[Mapping] = None, *, reason: Optional[str] = None, **fields
) -> str:
    return f"{report.prefix(tag)} CACHE {report.kv(*line_fields(name, witness, reason=reason, **fields).items())}"


class CompileCounter:
    """Count Triton compilations, treating calls under `real_compile_s` seconds as cache loads.

    On newer Triton versions, this only sees kernels in already imported modules that match
    `module_prefixes`.
    """

    def __init__(self, real_compile_s: float = 0.5, module_prefixes: Iterable[str] = ()):
        self.real_compile_s = float(real_compile_s)
        self.module_prefixes = tuple(module_prefixes)
        self.n = 0
        self.calls: list = []
        self.max_s = 0.0
        self.where: Optional[str] = None
        self._wrapped: list = []

    def _wrap(self, orig):
        me = self

        def compile(src, *args, **kwargs):  # noqa: A001
            t = time.perf_counter()
            try:
                return orig(src, *args, **kwargs)
            finally:
                dt = time.perf_counter() - t
                name = (
                    getattr(getattr(src, "fn", None), "__name__", None)
                    or getattr(src, "name", None)
                    or type(src).__name__
                )
                me.calls.append((str(name), round(dt, 4)))
                me.max_s = max(me.max_s, dt)
                if dt >= me.real_compile_s:
                    me.n += 1

        return compile

    def install(self) -> "CompileCounter":
        """Wrap Triton's compile functions. Repeated calls do nothing."""
        if self.where is not None:
            return self
        bound = []
        try:
            # Import triton lazily so this module still loads on machines without triton.
            from triton.runtime import jit as jitmod  # noqa: PLC0415
            from triton.runtime.jit import JITFunction  # noqa: PLC0415

            try:
                from triton.runtime.autotuner import Autotuner  # noqa: PLC0415
            except Exception:  # noqa: BLE001
                Autotuner = ()  # noqa: N806
            if callable(getattr(jitmod, "compile", None)):
                orig = jitmod.compile
                jitmod.compile = self._wrap(orig)
                self._wrapped.append((jitmod, "compile", orig))
                bound.append("triton.runtime.jit.compile (module global)")
            seen = set()
            n_inst = 0
            if self.module_prefixes:
                for mname, mod in list(sys.modules.items()):
                    if mod is None or not mname.startswith(self.module_prefixes):
                        continue
                    for attr in dir(mod):
                        obj = getattr(mod, attr, None)
                        if Autotuner and isinstance(obj, Autotuner):
                            obj = getattr(obj, "fn", None)
                        if (
                            isinstance(obj, JITFunction)
                            and id(obj) not in seen
                            and "compile" in getattr(obj, "__dict__", {})
                        ):
                            seen.add(id(obj))
                            orig = obj.compile
                            obj.compile = self._wrap(orig)
                            self._wrapped.append((obj, "compile", orig))
                            n_inst += 1
            if n_inst:
                bound.append(
                    f"JITFunction.compile on {n_inst} kernel instance(s) under {','.join(self.module_prefixes)}"
                )
        except Exception as e:  # noqa: BLE001
            # Without a usable Triton, only the file snapshots determine a cache hit.
            bound.append(f"not enabled ({type(e).__name__}: {str(e)[:80]})")
        self.where = "; ".join(bound) or "not enabled (no compile attribute found)"
        return self

    def uninstall(self) -> None:
        for obj, attr, orig in reversed(self._wrapped):
            try:
                setattr(obj, attr, orig)
            except Exception:  # noqa: BLE001
                pass
        self._wrapped = []

    def report(self) -> dict:
        return {
            "real_compiles": self.n,
            "calls": len(self.calls),
            "max_call_s": round(self.max_s, 4),
            "per_call": self.calls[-40:],
            "bound": self.where,
        }
