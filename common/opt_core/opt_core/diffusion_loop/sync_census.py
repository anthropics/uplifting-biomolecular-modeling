"""Count CPU-GPU synchronizations made by one sampling step, grouped by call site."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

_SYNC_TEXT = "synchroniz"  # Substring of torch's sync warning, "called a synchronizing CUDA operation".


@dataclass
class SyncSite:
    where: str
    count: int
    text: str


@dataclass
class SyncCensus:
    syncs: int = 0
    sites: List[SyncSite] = field(default_factory=list)
    result: Any = None

    def evidence_fields(self) -> dict:
        return {"syncs": self.syncs, "sites": len(self.sites)}

    def at_most(self, n: int, name: str = "sync_census"):
        """Return a `Gate` that passes when `syncs <= n`."""
        from opt_core.gates import Gate

        details = {"syncs": self.syncs, "limit": int(n), "sites": [(s.where, s.count) for s in self.sites[:8]]}
        if self.syncs <= n:
            return Gate(name=name, ok=True, details=details)
        top = ", ".join(f"{s.where}×{s.count}" for s in self.sites[:3])
        return Gate(
            name=name,
            ok=False,
            details=details,
            reason=f"step made {self.syncs} host syncs, expected at most {n} (top call sites: {top})",
        )


def sync_census(fn: Callable[[], Any], torch_module: Any = None) -> SyncCensus:
    """Run `fn()` under CUDA sync debug mode and count syncs by call site."""
    torch = torch_module
    if torch is None:
        import torch  # noqa: F811
    previous = torch.cuda.get_sync_debug_mode()
    records: list = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            result = fn()
        records = list(caught)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    by_site: dict = {}
    other: list = []
    for w in records:
        text = str(w.message)
        if _SYNC_TEXT in text.lower():
            where = f"{w.filename}:{w.lineno}"
            site = by_site.get(where)
            if site is None:
                by_site[where] = SyncSite(where=where, count=1, text=text.splitlines()[0][:200])
            else:
                site.count += 1
        else:
            other.append(w)
    for w in other:  # Re-emit unrelated warnings.
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    sites = sorted(by_site.values(), key=lambda s: (-s.count, s.where))
    return SyncCensus(syncs=sum(s.count for s in sites), sites=sites, result=result)
