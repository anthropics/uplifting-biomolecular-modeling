"""Test row-sharded ending triangle attention against upstream OpenFold3 on CPU."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("openfold3.core.model.latent.base_blocks")
pytest.importorskip("opt_core.mem.rowpair.pairstack")

from openfold3_ob0_opt.tests.test_tp_rowpair_pairstack_cpu import ACHUNK, CHUNK, F, N, TOL, build  # noqa: E402

P_CASES = [2, 3]


def _rank(rank: int, P: int, n: int):
    torch.set_num_threads(1)
    from opt_core.mem.rowpair import dist as D
    from opt_core.mem.rowpair.triatt import gather_triangle_bias
    from openfold3_ob0_opt.tp_rowpair import pairstack as PS

    lay = D.ctx(n, align=CHUNK)
    assert int(lay.P) == P, (lay.P, P)
    blk, _stack, z, mask, _s, _smask = build()
    ta = blk.tri_att_end
    zT, maskT = z[0].transpose(-2, -3).contiguous(), mask[0].transpose(-1, -2).contiguous()
    out = {"rank": rank, "P": P, "rows": f"{lay.r0}:{lay.r1}", "metrics": {}}
    with torch.no_grad():
        ref = ta(zT.unsqueeze(0), mask=maskT.unsqueeze(0), transpose_bias=True, chunk_size=ACHUNK, **F)[0]
        for name, transpose_bias in (("ending.z_frame", True), ("ending.transposed_frame", False)):
            fns = PS.triatt_fns(ta, transpose_bias=transpose_bias)
            x = fns.ln(zT[lay.r0 : lay.r1])
            tb_full = gather_triangle_bias(fns.bias(x), lay)
            o = fns.attend(x, maskT[lay.r0 : lay.r1], tb_full, (0, int(lay.R)))
            got, want = o, ref[lay.r0 : lay.r1]
            out["metrics"][name] = {
                "maxabs": float((want - got).abs().max()),
                "equal": bool(torch.equal(want, got)),
                "finite": bool(torch.isfinite(got).all()),
            }
    return out


@pytest.mark.parametrize("P", P_CASES)
def test_triatt_ending_bias_frame_vs_stock(P):
    from opt_core.testing import run_ranks

    res = run_ranks(P, _rank, N, timeout_s=600.0)
    assert len(res) == P, res
    for r in res:
        ok, wrong = r["metrics"]["ending.z_frame"], r["metrics"]["ending.transposed_frame"]
        assert ok["finite"] and ok["maxabs"] <= TOL, r
        assert wrong["maxabs"] > 100 * TOL, r  # Without `transpose_bias`, the output must differ clearly from upstream.


def test_ending_node_is_bound_with_transpose_bias():
    import inspect
    from openfold3_ob0_opt.tp_rowpair import pairstack as PS

    for fn in (PS.pair_block_fns, PS.pairformer_block_fns):
        src = inspect.getsource(fn)
        assert "triatt_end=triatt_fns(blk.tri_att_end, transpose_bias=True)" in src, fn.__name__
        assert "triatt_start=triatt_fns(blk.tri_att_start)" in src, fn.__name__
