"""Shape checks for the Triton kernels' 32-bit element indexing."""

import sys

__all__ = ["EXTENT", "ShapeCeiling", "strided_extent", "fits", "max_leading", "check", "line"]

EXTENT = 2**31
STOCK_WORD = "canUse32BitIndexMath"
PREFIX = "[evo2-kit] Input too large:"


class ShapeCeiling(RuntimeError):
    """Raised when a shape exceeds a Triton kernel's 32-bit indexing."""


def strided_extent(shape, strides) -> int:
    shape = [int(n) for n in shape]
    strides = [int(s) for s in strides]
    if any(n <= 0 for n in shape):
        return 0
    return sum((n - 1) * s for n, s in zip(shape, strides)) + 1


def fits(*extents) -> bool:
    return max(int(e) for e in extents) <= EXTENT


def max_leading(extent_per: int, extent_rest: int) -> int:
    """Return the largest size of the first dimension that fits 32-bit indexing."""
    extent_per = int(extent_per)
    extent_rest = int(extent_rest)
    if extent_rest > EXTENT:
        return 0
    if extent_per <= 0:
        return sys.maxsize
    return (EXTENT - extent_rest) // extent_per + 1


def line(lever: str, what: str, extent: int, hint: str) -> str:
    return (
        f"{PREFIX} {what} has {int(extent):,} elements, but the {lever} kernel supports at most 2^31. Use {hint}. "
        f"The original has the same limit ({STOCK_WORD})."
    )


def check(lever: str, what: str, extents, hint: str) -> None:
    if fits(*extents):
        return None
    msg = line(lever, what, max(int(e) for e in extents), hint)
    print(msg, file=sys.stderr, flush=True)
    raise ShapeCeiling(msg)
