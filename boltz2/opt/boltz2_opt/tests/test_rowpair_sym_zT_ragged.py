"""Test that ragged row shards use the same (z + z^T) block size on every rank."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
torch = pytest.importorskip("torch")
pytest.importorskip("opt_core.mem.rowpair.dist", reason="opt_core (opt_core.mem.rowpair) is required")

from boltz2_opt import rowpair  # noqa: E402

C_Z, ELT = 128, 4
RAGGED = [(199, 2), (201, 2), (481, 2), (41, 2), (199, 4), (203, 8)]
EVEN = [(612, 2), (956, 2), (4048, 2), (1400, 2), (10120, 4)]


def _lays(N, P):
    from opt_core.mem.rowpair import dist as D

    return [D.Layout(N, P, q, B=1, align=1) for q in range(P)]


def _rounds(lays, step):
    return max(math.ceil(l.R / step) for l in lays)


@pytest.mark.parametrize("N,P", RAGGED + EVEN)
def test_sym_zT_step_is_one_value_on_every_rank(N, P, monkeypatch):
    from opt_core.mem.rowpair import shard as SHD

    monkeypatch.delenv("ROWPAIR_ROWBLK_MB", raising=False)
    lays = _lays(N, P)
    assert sum(l.R for l in lays) == N and max(l.R for l in lays) - min(l.R for l in lays) <= 1
    steps = [rowpair._sym_zT_step(l, N, C_Z, ELT) for l in lays]
    assert len(set(steps)) == 1, (N, P, steps)
    assert len({_rounds(lays, s) for s in steps}) == 1
    step = steps[0]
    assert 1 <= step <= max(l.R for l in lays)
    budget, _ = SHD.choose_block_rows(N=N, C=C_Z, elem_bytes=ELT, n_max=None)
    assert step == min(int(budget), max(l.R for l in lays))
    if (N, P) in RAGGED and budget >= max(l.R for l in lays):
        local = [max(1, min(int(budget), l.R)) for l in lays]
        assert len(set(local)) > 1 and len({_rounds(lays, s) for s in local}) > 1, (N, P, local)


def _disto_entry(rank, P, N: int, dm, z):
    from opt_core.mem.rowpair import dist as D, evidence as EV

    torch.set_num_threads(1)
    P_, r = D.world()
    assert (P_, r) == (P, rank)
    lay = D.Layout.checked(N, P, r, B=1, align=1)
    assert rowpair._sym_blocks_streamed() is True
    z_loc = z[:, lay.r0 : lay.r1].contiguous()
    cm = D.comm()
    c0 = int(cm.stats.get("comm_calls", 0))
    with torch.no_grad():
        out = rowpair._distogram_rows(dm, z_loc, lay)
    calls = int(cm.stats.get("comm_calls", 0)) - c0
    sch = dict(EV.schedule() or {})
    return {
        "rank": r,
        "rows": (lay.r0, lay.r1),
        "out": out.clone(),
        "comm_calls": calls,
        "disto_zT": sch.get("disto_zT"),
        "disto_zT_rows": sch.get("disto_zT_rows"),
    }


@pytest.mark.parametrize("N,P", [(41, 2), (43, 4), (40, 2)])
def test_distogram_rows_blocks_on_threaded_ranks_ragged(N, P, monkeypatch):
    pytest.importorskip(
        "boltz.model.modules.trunkv2",
        reason="the pure-python boltz 2.2.1 model code is required (pip install --no-deps boltz==2.2.1 einops)",
    )
    from boltz.model.modules.trunkv2 import DistogramModule
    from opt_core import testing

    monkeypatch.delenv(rowpair.SYM_ZT_ENV, raising=False)
    monkeypatch.setenv("ROWPAIR_ROWBLK_MB", "1")
    C = 32
    torch.manual_seed(3)
    dm = DistogramModule(C, 10).eval()
    z = torch.randn(1, N, N, C)
    with torch.no_grad():
        ref = dm(z)
    rowpair._STATE.setdefault("calls", {}).setdefault("transposes", 0)
    rowpair._STATE["calls"].setdefault("distogram_rows", 0)
    outs = testing.run_ranks(P, _disto_entry, N, dm, z, timeout_s=60)  # Use a timeout in case a collective hangs.
    assert [o["rank"] for o in outs] == list(range(P))
    assert len({o["comm_calls"] for o in outs}) == 1, [o["comm_calls"] for o in outs]
    assert all(o["disto_zT"] == "blocks" for o in outs), [o["disto_zT"] for o in outs]
    for o in outs:
        r0, r1 = o["rows"]
        d = (o["out"] - ref[:, r0:r1]).abs().max().item() / max(ref.abs().max().item(), 1e-30)
        assert d <= 1e-5, (o["rank"], d)
    assert sum(o["rows"][1] - o["rows"][0] for o in outs) == N
