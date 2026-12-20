"""Padded token counts for upstream padding rules and kernel tile sizes."""

from typing import Optional

__all__ = ["KERNEL_TILE", "STOCK_BUCKETS", "CROP_SIZES", "RECOMPILE_PADDING", "POLICIES", "padded_len"]

from opt_core.kernels.fpf_pallas_serve import required_multiple as _required_multiple

# Least common multiple of the default triangle attention tile sizes on H100.
KERNEL_TILE = _required_multiple("triattn", cc="9.0")
STOCK_BUCKETS = (32, 64, 128, 256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)
CROP_SIZES = (256, 384, 512, 768, 1024, 1536, 2048)
RECOMPILE_PADDING = 10
POLICIES = ("none", "af3_buckets", "recompile_abs10", "crop_sizes", "kernel_tile")


def _round_up(n: int, t: int) -> int:
    return ((n + t - 1) // t) * t


def padded_len(
    n: int, policy: str, *, tile: Optional[int] = None, max_len: Optional[int] = None, cc: Optional[str] = None
) -> int:
    """Return the padded token count for `n` real tokens under `policy`."""
    n = int(n)
    if n < 1:
        raise ValueError(f"padded_len: n must be >= 1, got {n}")
    if policy == "none":
        return n
    if policy in ("af3_buckets", "crop_sizes"):
        for b in STOCK_BUCKETS if policy == "af3_buckets" else CROP_SIZES:
            if b >= n:
                return b
        return n
    if policy == "recompile_abs10":
        p = n + RECOMPILE_PADDING
        return min(p, int(max_len)) if max_len is not None else p
    if policy == "kernel_tile":
        t = (
            int(tile)
            if tile is not None
            else (
                max(_required_multiple("triattn", cc=cc), _required_multiple("trimul", cc=cc))
                if cc is not None
                else KERNEL_TILE
            )
        )
        if t < 1:
            raise ValueError(f"padded_len: tile must be >= 1, got {t}")
        return _round_up(n, t)
    raise ValueError(f"padded_len: unknown policy {policy!r}; valid: {', '.join(POLICIES)}")
