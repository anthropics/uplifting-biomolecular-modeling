"""Events that host-side optimizations report, and their log line formats."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .. import report

EVENTS = ("ACTIVE", "TALLY", "REFUSED", "BYPASS", "FALLBACK", "MISMATCH")


@dataclass
class HostEvent:
    lever: str  # Optimization name, such as host.memo or host.workers.
    event: str
    reason: str = ""  # Short reason code, such as no_cuda or missing:torch.
    fields: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.event not in EVENTS:
            raise ValueError(f"unknown host event {self.event!r} (known: {', '.join(EVENTS)})")

    def pairs(self) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        if self.reason:
            out.append(("reason", self.reason))
        out.extend(self.fields.items())
        return out

    def line(self, tag: str) -> str:
        """Format the event as a `HOST` log line."""
        body = report.kv(*self.pairs())
        return f"{report.prefix(tag)} HOST {self.lever} {self.event}" + (" " + body if body else "")

    def lever_line(self, tag: str, name: str, origin: str = "core") -> str:
        """Format an `ACTIVE` or `REFUSED` event as a per-optimization status line."""
        if origin not in ("core", "kit"):
            raise ValueError("origin must be 'core' or 'kit'")
        if self.event == "ACTIVE":
            head = [("name", name), ("state", "on")]
        elif self.event == "REFUSED":
            head = [("name", name), ("state", "skipped"), ("reason", self.reason or "refused")]
        else:
            raise ValueError(f"{self.event} is a record (use .line), not an activation state")
        fields = [(k, v) for k, v in self.fields.items()]
        return f"{report.prefix(tag)} LEVER " + report.kv(*(head + [("impl", self.lever), ("origin", origin)] + fields))

    def as_dict(self) -> dict:
        return {"lever": self.lever, "event": self.event, "reason": self.reason, "fields": dict(self.fields)}


class HostRefused(RuntimeError):
    """Raised when a host-side optimization's precondition is not met."""

    def __init__(self, lever: str, reason: str, **fields: Any) -> None:
        self.event = HostEvent(lever, "REFUSED", reason, dict(fields))
        super().__init__(f"HOST {lever} REFUSED " + report.kv(*self.event.pairs()))


def _version_tuple(text: str) -> Tuple[int, ...]:
    out = []
    for part in str(text).split("+")[0].split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def framework(name: str) -> Optional[Any]:
    """Return the module if it imports, else None."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def require(lever: str, name: str, min_version: Optional[str] = None) -> Any:
    """Import a module, raising HostRefused if missing or older than `min_version`."""
    mod = framework(name)
    if mod is None:
        raise HostRefused(lever, f"missing:{name}")
    if min_version is not None:
        found = getattr(mod, "__version__", "0")
        if _version_tuple(found) < _version_tuple(min_version):
            raise HostRefused(lever, f"too_old:{name}", found=found, need=min_version)
    return mod
