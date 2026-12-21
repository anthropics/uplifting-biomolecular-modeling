"""Minimum size for sharding pair rows across ranks."""

from __future__ import annotations

from typing import Dict, List, Tuple

BLOCK_UNIT = 16  # Minimum number of rows per rank.
EXIT_BELOW_FLOOR = 70
REASON = "small_n_unsharded"


def row_parts(N: int, world: int, align: int) -> List[Tuple[int, int]]:
    from opt_core.mem.rowpair.dist import row_parts as _row_parts

    return _row_parts(int(N), int(world), int(align))


def verdict(N: int, world: int, align: int) -> Dict[str, object]:
    """Check that every rank gets at least `BLOCK_UNIT` rows."""
    N, world, align = int(N), int(world), int(align)
    parts = row_parts(N, world, align) if N > 0 else [(0, 0)] * world
    rows = [e - s for s, e in parts]
    j = min(range(world), key=lambda r: rows[r])
    return {
        "ok": bool(N > 0 and rows[j] >= BLOCK_UNIT),
        "N": N,
        "world": world,
        "align": align,
        "parts": parts,
        "rows": rows,
        "min_rank": j,
        "min_rows": rows[j],
        "block": BLOCK_UNIT,
    }


def words(v: Dict[str, object], unit: str = "tokens") -> str:
    return (
        f"{v['N']} {unit} at P={v['world']}, split into row blocks aligned to {v['align']}, give per-rank row "
        f"counts {v['rows']}: rank {v['min_rank']} would get {v['min_rows']} rows, fewer than the minimum of "
        f"{v['block']} rows per rank"
    )


class BelowFloor(SystemExit):
    def __init__(self, v: Dict[str, object]):
        super().__init__(EXIT_BELOW_FLOOR)
        self.verdict = v


def check_featurised(batch, world: int, align: int, log=None) -> Dict[str, object]:
    """Raise `BelowFloor` if the batch is too small to shard.

    Call before any collective so that no other rank is left waiting.
    """
    tm = batch["token_mask"] if isinstance(batch, dict) else batch.get("token_mask")
    v = verdict(int(tm.shape[-1]), world, align)
    if not v["ok"]:
        if log is not None:
            log(
                f"query too small to shard: {words(v)}. This rank exits with code {EXIT_BELOW_FLOOR} before any "
                f"collective, and the launcher runs the query unsharded ({REASON})"
            )
        raise BelowFloor(v)
    return v
