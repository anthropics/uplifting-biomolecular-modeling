"""Decide whether to capture a CUDA graph or run eager, by token count.

A cached graph keeps a private memory pool for its activations, which can exhaust GPU memory at
large token counts.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

__all__ = ["parse_cap", "decide", "GateDecision"]


class GateDecision(object):
    """Result of :func:`decide`."""

    __slots__ = ("name", "capture", "n_tokens", "cap", "reason", "need_bytes", "budget_bytes")

    def __init__(
        self,
        name: str,
        capture: bool,
        n_tokens: int,
        cap: Optional[int],
        reason: str,
        need_bytes: Optional[int] = None,
        budget_bytes: Optional[int] = None,
    ):
        self.name, self.capture, self.n_tokens, self.cap, self.reason = (
            str(name),
            bool(capture),
            int(n_tokens),
            cap,
            str(reason),
        )
        self.need_bytes, self.budget_bytes = need_bytes, budget_bytes

    @property
    def mode(self) -> str:
        if self.capture:
            return "capture"
        return "off" if self.reason == "off" else "eager"

    @property
    def fragment(self) -> str:
        if self.capture:
            return f"{self.name}=capture"
        if self.reason == "off":
            return f"{self.name}=off"
        return f"{self.name}=eager:{self.reason if self.reason != 'n_tok>cap' else 'n_tok>' + str(self.cap)}"

    def facts(self) -> Dict[str, object]:
        out = {
            self.name: self.fragment.split("=", 1)[1],
            f"{self.name}_cap": ("none" if self.cap is None else self.cap),
            "n_tok": self.n_tokens,
            "gate": self.reason,
        }
        if self.need_bytes is not None:
            out[f"{self.name}_need_gib"] = round(int(self.need_bytes) / 2**30, 2)
            out[f"{self.name}_budget_gib"] = (
                None if self.budget_bytes is None else round(int(self.budget_bytes) / 2**30, 2)
            )
        return out

    def __repr__(self) -> str:
        return (
            f"GateDecision({self.fragment!r}, mode={self.mode!r}, n_tokens={self.n_tokens}, "
            f"cap={self.cap!r}, reason={self.reason!r})"
        )


def parse_cap(value: Union[str, int, None], default: Optional[int]) -> Optional[int]:
    """Parse a token cap from a string or int.

    Returns 0 to disable capture, or None for no cap.
    """
    if value is None:
        return default
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"graph cap {value!r}: must be >= 0")
        return int(value)
    s = str(value).strip().lower()
    if s == "":
        return default
    if s in ("off", "never", "0", "eager"):
        return 0
    if s in ("always", "inf", "none", "nocap", "unlimited"):
        return None
    try:
        v = int(s)
    except ValueError:
        raise ValueError(f"graph cap {value!r}: expected a non-negative integer, 'off', or 'always'") from None
    if v < 0:
        raise ValueError(f"graph cap {value!r}: must be >= 0")
    return v


def decide(
    n_tokens: int,
    cap: Optional[int],
    name: str = "graph",
    enabled: bool = True,
    need_bytes: Optional[int] = None,
    budget_bytes: Optional[int] = None,
) -> GateDecision:
    """Decide whether to capture for `n_tokens` under a token cap and optional byte budget."""
    n = int(n_tokens)
    if not enabled or cap == 0:
        return GateDecision(name, False, n, 0 if cap == 0 else cap, "off", need_bytes, budget_bytes)
    c = None if cap is None else int(cap)
    if c is not None and n > c:
        return GateDecision(name, False, n, c, "n_tok>cap", need_bytes, budget_bytes)
    if need_bytes is not None and budget_bytes is not None and int(need_bytes) > int(budget_bytes):
        return GateDecision(name, False, n, c, "bytes>budget", need_bytes, budget_bytes)
    return GateDecision(name, True, n, c, "no_cap" if c is None else "within_cap", need_bytes, budget_bytes)
