"""Choose the attention sub-batch (chunk) size for one traced JAX executable.

None means unchunked. A size other than upstream's can reorder floating-point sums, so results may differ.

This module does not import jax.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple, Union

Request = Union[None, int, str]
SOURCES = ("requested", "auto:fits", "auto:exceeds", "auto:no_device", "stock", "kit")
WHEN_DEVICE_UNKNOWN = ("stock", "unchunked")
_NONE_WORDS = ("none", "null", "0", "", "unchunked")


class PolicyError(ValueError):
    """Raised for a malformed request or inconsistent arguments."""


def parse_request(text: Optional[str], default: Request = "auto") -> Request:
    """Parse a sub-batch request into None, a positive chunk size or a keyword.

    Return `default` when `text` is None.
    """
    if text is None:
        return default
    v = str(text).strip().lower()
    if v in _NONE_WORDS:
        return None
    if v in ("auto", "stock"):
        return v
    try:
        n = int(v)
    except ValueError:
        raise PolicyError(f"sub-batch request {text!r} is not one of: auto, stock, none, <positive integer>") from None
    if n <= 0:
        raise PolicyError(
            f"sub-batch size must be a positive integer (or 0 or 'none' to disable chunking), got {text!r}"
        )
    return n


@dataclass(frozen=True)
class QuadraticPeak:
    """Peak-bytes estimate `(a*t*t + b*t + c) * unit * (1 + margin)` at `t` tokens."""

    a: float
    b: float
    c: float
    unit: float = 1e9
    margin: float = 0.10

    def __call__(self, tokens: int) -> int:
        t = float(tokens)
        return int((self.a * t * t + self.b * t + self.c) * self.unit * (1.0 + self.margin))

    def describe(self) -> str:
        return f"({self.a:g}*t^2+{self.b:g}*t+{self.c:g})*{self.unit:g}*(1+{self.margin:g})"


def fit_quadratic(points: Sequence[Tuple[float, float]], *, unit: float = 1.0, margin: float = 0.10) -> QuadraticPeak:
    """Fit a QuadraticPeak to three or more `(tokens, peak)` points by least squares.

    Pass `unit=1e9` if the peaks are in GB rather than bytes.
    """
    pts = [(float(t), float(p)) for t, p in points]
    if len(pts) < 3:
        raise PolicyError(f"fit_quadratic needs >= 3 (tokens, peak) points, got {len(pts)}")
    s = [[0.0] * 3 for _ in range(3)]
    r = [0.0, 0.0, 0.0]
    for t, p in pts:
        basis = (t * t, t, 1.0)
        for i in range(3):
            r[i] += basis[i] * p
            for j in range(3):
                s[i][j] += basis[i] * basis[j]
    a, b, c = _solve3(s, r)
    return QuadraticPeak(a=a, b=b, c=c, unit=unit, margin=margin)


def _solve3(m, r):
    """Solve a 3x3 system by Gaussian elimination with partial pivoting."""
    a = [row[:] + [r[i]] for i, row in enumerate(m)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda i: abs(a[i][col]))
        if abs(a[piv][col]) < 1e-300:
            raise PolicyError("fit_quadratic: singular system (need three distinct token counts)")
        a[col], a[piv] = a[piv], a[col]
        for i in range(3):
            if i != col:
                f = a[i][col] / a[col][col]
                for j in range(col, 4):
                    a[i][j] -= f * a[col][j]
    return tuple(a[i][3] / a[i][i] for i in range(3))


@dataclass
class SubbatchDecision:
    """A sub-batch decision. `value` is the chunk size, or None for unchunked."""

    value: Optional[int]
    source: str
    tokens: int
    stock_value: Optional[int]
    estimated_bytes: Optional[int] = None
    device_bytes: Optional[int] = None
    requested: Request = "auto"
    details: dict = field(default_factory=dict)

    def fields(self, prefix: str = "subbatch") -> dict:
        out = {prefix: "none" if self.value is None else self.value, f"{prefix}_source": self.source}
        if self.estimated_bytes is not None:
            out[f"{prefix}_est_gb"] = round(self.estimated_bytes / 1e9, 1)
        if self.device_bytes is not None:
            out[f"{prefix}_dev_gb"] = int(round(self.device_bytes / 1e9))
        return out

    def words(self, prefix: str = "subbatch") -> list:
        """Return status-line entries if `auto` was requested but the device memory size is unknown."""
        from ..report import word as _word  # noqa: PLC0415

        if self.source == "auto:no_device":
            return [_word(prefix, "no_device", self.details.get("when_device_unknown", "stock"))]
        return []

    def reason(self) -> str:
        v = "unchunked" if self.value is None else f"chunks of {self.value}"
        if self.source == "requested":
            return f"sub-batch {v}: requested"
        if self.source == "stock":
            return f"sub-batch {v}: the original size rule at {self.tokens} tokens"
        if self.source == "kit":
            return f"sub-batch {v}: the kit's default"
        est = f"{(self.estimated_bytes or 0) / 1e9:.1f} GB"
        if self.source == "auto:fits":
            return f"sub-batch {v}: estimated forward+backward peak {est} fits {self.device_bytes / 1e9:.0f} GB"
        if self.source == "auto:exceeds":
            return (
                f"sub-batch {v}: estimated forward+backward peak {est} exceeds {self.device_bytes / 1e9:.0f} GB, "
                "keeping the original chunk size"
            )
        return f"sub-batch {v}: device memory size unknown (when_device_unknown policy)"

    def as_dict(self) -> dict:
        return {
            "value": self.value,
            "source": self.source,
            "tokens": self.tokens,
            "stock_value": self.stock_value,
            "estimated_bytes": self.estimated_bytes,
            "device_bytes": self.device_bytes,
            "requested": self.requested if not isinstance(self.requested, str) else str(self.requested),
            "details": dict(self.details),
        }


def fixed(*, tokens: int, value: Optional[int], stock_value: Optional[int]) -> SubbatchDecision:
    if int(tokens) <= 0:
        raise PolicyError(f"tokens must be a positive count, got {tokens!r}")
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
        raise PolicyError(f"value must be a positive int (a chunk) or None (unchunked), got {value!r}")
    return SubbatchDecision(value=value, source="kit", tokens=int(tokens), stock_value=stock_value, requested=value)


def choose(
    *,
    tokens: int,
    stock_value: Optional[int],
    requested: Request = "auto",
    device_bytes: Optional[int] = None,
    peak_estimator: Optional[Callable[[int], int]] = None,
    stock_rule: Optional[Callable[[int], Optional[int]]] = None,
    when_device_unknown: str = "stock",
) -> SubbatchDecision:
    """Decide the sub-batch chunk size for one executable traced at `tokens`.

    Pass `stock_value=None` only when upstream runs this attention unchunked.
    """
    if int(tokens) <= 0:
        raise PolicyError(f"tokens must be a positive count, got {tokens!r}")
    tokens = int(tokens)
    if stock_value is not None and (
        not isinstance(stock_value, int) or isinstance(stock_value, bool) or stock_value <= 0
    ):
        raise PolicyError(
            f"stock_value must be a positive int (the original model's chunk size) or None, got {stock_value!r}"
        )
    if when_device_unknown not in WHEN_DEVICE_UNKNOWN:
        raise PolicyError(f"when_device_unknown={when_device_unknown!r} is not one of {WHEN_DEVICE_UNKNOWN}")
    if requested is None or (isinstance(requested, int) and not isinstance(requested, bool)):
        if isinstance(requested, int) and requested <= 0:
            raise PolicyError(f"requested chunk must be positive, got {requested}")
        return SubbatchDecision(
            value=requested,
            source="requested",
            tokens=tokens,
            stock_value=stock_value,
            device_bytes=device_bytes,
            requested=requested,
        )
    if requested == "stock":
        if stock_rule is None:
            raise PolicyError(
                "requested='stock' requires stock_rule, a function that maps a token count to a chunk size or None"
            )
        return SubbatchDecision(
            value=stock_rule(tokens),
            source="stock",
            tokens=tokens,
            stock_value=stock_value,
            device_bytes=device_bytes,
            requested="stock",
        )
    if requested != "auto":
        raise PolicyError(f"requested={requested!r} is not None, a positive int, 'auto' or 'stock'")
    if peak_estimator is None:
        raise PolicyError(
            "requested='auto' requires peak_estimator, a function that maps a token count to the "
            "estimated peak memory in bytes"
        )
    est = int(peak_estimator(tokens))
    if device_bytes is None or int(device_bytes) <= 0:
        value = stock_value if when_device_unknown == "stock" else None
        return SubbatchDecision(
            value=value,
            source="auto:no_device",
            tokens=tokens,
            stock_value=stock_value,
            estimated_bytes=est,
            device_bytes=None,
            requested="auto",
            details={"when_device_unknown": when_device_unknown},
        )
    device_bytes = int(device_bytes)
    if est > device_bytes:
        return SubbatchDecision(
            value=stock_value,
            source="auto:exceeds",
            tokens=tokens,
            stock_value=stock_value,
            estimated_bytes=est,
            device_bytes=device_bytes,
            requested="auto",
        )
    return SubbatchDecision(
        value=None,
        source="auto:fits",
        tokens=tokens,
        stock_value=stock_value,
        estimated_bytes=est,
        device_bytes=device_bytes,
        requested="auto",
    )


def threshold_rule(threshold_tokens: int, chunk: int) -> Callable[[int], Optional[int]]:
    """Return a size rule giving `chunk` above `threshold_tokens` tokens, else None."""

    def rule(tokens: int) -> Optional[int]:
        return chunk if int(tokens) > int(threshold_tokens) else None

    rule.__name__ = f"threshold_rule({threshold_tokens},{chunk})"
    return rule
