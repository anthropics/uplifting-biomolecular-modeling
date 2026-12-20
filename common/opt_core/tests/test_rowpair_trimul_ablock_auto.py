"""Tests for planning tri-mul A-block rows from free GPU memory."""

import pytest

from opt_core.mem.rowpair import trimul as T

GiB = 2**30
C, ELT, P = 128, 2, 8
B300_TOTAL = 275_040 * 2**20
H100_TOTAL = 81_559 * 2**20


def u_bytes(N, P_):  # Bytes of one rank's z shard.
    return -(-N // P_) * N * C * ELT


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("ROWPAIR_TRIMUL_ROWS_A", "ROWPAIR_TRIMUL_ABLOCK"):
        monkeypatch.delenv(k, raising=False)


# Free device bytes, by token count.
FREE_BYTES = {70320: int(120e9), 66720: int(135e9)}
TOTAL_B = int(287.429e9)


@pytest.mark.parametrize("N,max_ra,min_passes", [(70320, 1472, 6), (66720, 1392, 6)])
def test_66k_70k_plan_the_largest_block_that_fits(N, max_ra, min_passes):
    Rmax = -(-N // P)
    free = FREE_BYTES[N]
    cap, src = T.ablock_auto_cap(Rmax, N, C, ELT, free)
    assert src == "auto" and cap % 128 == 0 and 128 <= cap <= 1536 < Rmax
    assert (
        2 * cap * N * C * ELT <= T.ABLOCK_BLOCK_FRAC * free
        and 2 * (cap + 128) * N * C * ELT > T.ABLOCK_BLOCK_FRAC * free
    )
    ra, passes, src2 = T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=free)
    assert (
        src2 == "auto"
        and passes >= min_passes
        and ra <= max_ra
        and ra % 16 == 0
        and ra * passes >= Rmax
        and ra * (passes - 1) < Rmax
    )
    print(
        f"N={N} x{P}: free {free / 1e9:.1f} GB -> cap {cap} -> schedule {passes} x {ra} rows (limit {min_passes} x "
        f"{max_ra}); working set {2 * ra * N * C * ELT / 1e9:.1f} GB"
    )


def test_schedules_at_66k_and_70k():
    assert T.ablock_rows(8340, None, N=66720, C=C, elt_bytes=ELT, free_bytes=FREE_BYTES[66720]) == (1392, 6, "auto")
    assert T.ablock_rows(8790, None, N=70320, C=C, elt_bytes=ELT, free_bytes=FREE_BYTES[70320]) == (1264, 7, "auto")
    assert T.ablock_rows(8790, None, N=70320, C=C, elt_bytes=ELT, free_bytes=int(0.7 * FREE_BYTES[70320]))[1] >= 9


def test_60k_x8_stays_whole():
    N = 60120
    Rmax = -(-N // P)
    u = u_bytes(N, P)
    free = int(TOTAL_B - 1.07 * u)
    ra, passes, src = T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=free)
    print(f"N={N} x{P}: u {u / 1e9:.1f} GB, free ~{free / 1e9:.1f} GB -> {src} {passes} x {ra}")
    assert (ra, passes, src) == (Rmax, 1, "whole") and u <= T.ABLOCK_WHOLE_FRAC * free


@pytest.mark.parametrize(
    "N,P_,total,other_gib",
    [
        (52000, 8, B300_TOTAL, 45),
        (48000, 8, B300_TOTAL, 45),
        (5120, 2, H100_TOTAL, 8),
        (10240, 2, H100_TOTAL, 8),
        (10240, 4, H100_TOTAL, 8),
        (10240, 8, H100_TOTAL, 8),
        (15360, 4, H100_TOTAL, 8),
        (15360, 8, H100_TOTAL, 8),
        (20480, 4, H100_TOTAL, 8),
        (23040, 8, H100_TOTAL, 8),
    ],
)
def test_shapes_whose_plane_fits_plan_whole(N, P_, total, other_gib):
    Rmax = -(-N // P_)
    u = u_bytes(N, P_)
    free = total - u - other_gib * GiB  # The z shard and other model buffers are already resident.
    cap, src = T.ablock_auto_cap(Rmax, N, C, ELT, free)
    assert (cap, src) == (Rmax, "whole"), (N, P_, u / GiB, free / GiB)
    assert T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=free) == (Rmax, 1, "whole")


def test_sources_and_precedence(monkeypatch):
    Rmax, N = 8790, 70320
    assert T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=None) == (Rmax, 1, "whole")
    assert T.ablock_rows(Rmax, None) == (Rmax, 1, "whole")
    assert T.ablock_rows(Rmax, 1536, N=N, C=C, elt_bytes=ELT, free_bytes=60 * GiB) == (1472, 6, "fixed")
    monkeypatch.setenv("ROWPAIR_TRIMUL_ROWS_A", "1536")
    assert T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=200 * GiB) == (1472, 6, "env")
    monkeypatch.setenv("ROWPAIR_TRIMUL_ABLOCK", "0")
    assert T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=60 * GiB) == (Rmax, 1, "off")


def test_planner_constants_are_ordered():
    assert 0 < T.ABLOCK_BLOCK_FRAC <= T.ABLOCK_WHOLE_FRAC < 1


def test_whole_threshold_boundary_blocks_above_080():
    N, P_ = 23040, 4
    Rmax = -(-N // P_)
    u = u_bytes(N, P_)
    free = H100_TOTAL - u - 8 * GiB
    assert 0.75 < u / free < 0.80 and T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=free) == (
        Rmax,
        1,
        "whole",
    )
    free85 = int(u / 0.85)
    ra, passes, src = T.ablock_rows(Rmax, None, N=N, C=C, elt_bytes=ELT, free_bytes=free85)
    assert src == "auto" and passes >= 3 and 2 * ra * N * C * ELT < u
    N6 = 60120
    u6 = u_bytes(N6, P)
    free6 = int(TOTAL_B - 1.07 * u6)
    assert u6 / free6 <= T.ABLOCK_WHOLE_FRAC - 0.08
