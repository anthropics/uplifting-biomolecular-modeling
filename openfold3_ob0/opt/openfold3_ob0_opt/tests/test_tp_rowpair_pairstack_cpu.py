"""Check that the row-sharded pair block and PairFormer stack match openfold3 on CPU."""

import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("openfold3.core.model.latent.pairformer")
pytest.importorskip("opt_core.mem.rowpair.pairstack")

N, C_Z, C_S, H_APB, NBLK, CHUNK, ACHUNK = int(os.environ.get("TPT_N", "52")), 16, 24, 4, 2, 8, 4
TOL = 1e-5
F = dict(
    use_deepspeed_evo_attention=False, use_cueq_triangle_kernels=False, use_triton_triangle_kernels=False, use_lma=False
)


def _randomise(mod, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return mod.eval()


def build():
    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.latent.pairformer import PairFormerStack

    common = dict(
        c_hidden_mul=C_Z,
        c_hidden_pair_att=8,
        no_heads_pair=4,
        transition_type="swiglu",
        transition_n=2,
        pair_dropout=0.25,
        fuse_projection_weights=False,
        inf=1e9,
    )
    blk = _randomise(PairBlock(c_z=C_Z, **common), 1)
    stack = _randomise(
        PairFormerStack(
            c_s=C_S,
            c_z=C_Z,
            c_hidden_pair_bias=C_S // H_APB,
            no_heads_pair_bias=H_APB,
            no_blocks=NBLK,
            blocks_per_ckpt=None,
            tune_chunk_size=False,
            **common,
        ),
        3,
    )
    g = torch.Generator().manual_seed(7)
    z = torch.randn(1, N, N, C_Z, generator=g)
    mask = (torch.rand(1, N, N, generator=g) > 0.03).float()
    s = torch.randn(1, N, C_S, generator=g)
    smask = (torch.rand(1, N, generator=g) > 0.05).float()
    return blk, stack, z, mask, s, smask


def references(blk, stack, z, mask, s, smask):
    with torch.no_grad():
        ref_blk = blk(
            z.clone(),
            pair_mask=mask,
            chunk_size=CHUNK,
            inplace_safe=True,
            _mask_trans=True,
            _attn_chunk_size=ACHUNK,
            **F,
        )
        ref_s, ref_z = stack(
            s.clone(), z.clone(), smask, mask, chunk_size=CHUNK, inplace_safe=True, _mask_trans=True, **F
        )
    return ref_blk, ref_s, ref_z


def _entry(n: int):
    import torch

    torch.set_num_threads(1)
    from opt_core.mem.rowpair import dist as D
    from opt_core.mem.rowpair.shard import unshard_rows
    from openfold3_ob0_opt.tp_rowpair import pairstack as PS

    # Use several triangle-multiplication sub-blocks per rank at this N.
    os.environ.setdefault("ROWPAIR_TRIMUL_SUB", "8")
    P, r = D.world()
    lay = D.ctx(n, align=CHUNK)
    blk, stack, z, mask, s, smask = build()
    ref_blk, ref_s, ref_z = references(blk, stack, z, mask, s, smask)
    out = {"rank": r, "P": P, "rows": f"{lay.r0}:{lay.r1}", "metrics": {}}

    def rows(t):
        return t[..., lay.r0 : lay.r1, :, :].clone().contiguous()

    def cmp(name, ref, got):
        d = float((ref - got).abs().max())
        out["metrics"][name] = {
            "maxabs": d,
            "equal": bool(torch.equal(ref, got)),
            "finite": bool(torch.isfinite(got).all()),
        }

    with torch.no_grad():
        zb = PS.pair_block_rows(
            blk,
            rows(z),
            mask[..., lay.r0 : lay.r1, :].clone(),
            lay,
            chunk_size=CHUNK,
            inplace_safe=True,
            _mask_trans=True,
            _attn_chunk_size=ACHUNK,
            **F,
        )
        cmp("pairblock", ref_blk[0], unshard_rows(zb[0].contiguous(), lay, dim=0))
        s_out, z_out = PS.pairformer_stack_rows(
            stack,
            s.clone(),
            rows(z),
            smask,
            mask[..., lay.r0 : lay.r1, :].clone(),
            lay,
            chunk_size=CHUNK,
            inplace_safe=True,
            _mask_trans=True,
            **F,
        )
        cmp("stack.z", ref_z[0], unshard_rows(z_out[0].contiguous(), lay, dim=0))
        cmp("stack.s", ref_s, s_out)
    out["ok"] = all(m["maxabs"] <= TOL and m["finite"] for m in out["metrics"].values())
    print("TPT_RANK_RESULT", out, flush=True)
    return out


def _mp(P, entry, *args):
    from openfold3_ob0_opt.tests._stubs import pin_for_pickling

    # Other tests drop this module from sys.modules, but multiprocessing pickles `_entry` by reference.
    pin_for_pickling(globals())
    from opt_core.mem.rowpair import launch

    os.environ["OMP_NUM_THREADS"] = "1"
    return launch.run_sharded(
        P, entry, *args, mode="big", backend="gloo", cpu_ok=True, nccl_timeout_s=300, run_timeout_s=1200
    )


def _results(res):
    if isinstance(res, dict) and "metrics" in res:
        return [res]
    if isinstance(res, (list, tuple)):
        return [r for r in res if isinstance(r, dict)]
    if isinstance(res, dict):
        return [v for v in res.values() if isinstance(v, dict) and "metrics" in v] or [res]
    return [res]


@pytest.mark.parametrize("P", [2, 3])
def test_pairstack_equals_stock(P):
    res = _results(_mp(P, _entry, N))
    assert res, res
    for r in res:
        assert r.get("ok") is True, r


def _entry_kernels(n: int):
    os.environ["ROWPAIR_TRIATT_CORE"] = "torch"
    from openfold3_ob0_opt.tp_rowpair import pairstack as PS

    out = _entry(n)
    a, m = PS.triatt_census(), PS.trimul_census()
    out["census"] = {
        "triatt": {k: a[k] for k in ("kernel", "bound", "calls", "served", "fallback", "fallback_by")},
        "trimul": {k: m[k] for k in ("kernels", "bound", "served", "fallback", "fallback_by")},
    }
    out["ok"] = bool(
        out["ok"]
        and a["kernel"] == "flash_triattn"
        and a["bound"] > 0
        and a["calls"] > 0
        and a["served"] == 0
        and a["fallback"] == a["calls"]
        and set(a["fallback_by"]) == {"kernel_torch"}
        and m["kernels"] == "fpf_v4"
        and m["bound"] > 0
        and m["served"] == 0
        and set(m["fallback_by"]) == {"below_gate"}
    )
    print("TPT_RANK_CENSUS", out["census"], flush=True)
    return out


def test_pairstack_with_the_kernel_words_equals_stock_on_cpu():
    pytest.importorskip("opt_core.mem.rowpair.trimul_fused")
    res = _results(_mp(2, _entry_kernels, N))
    assert res, res
    for r in res:
        assert r.get("ok") is True, r


def test_refuses_at_P1_by_name():
    from opt_core.mem.rowpair import RowpairRefused
    from opt_core.mem.rowpair import dist as D
    from openfold3_ob0_opt.tp_rowpair import pairstack as PS

    blk, stack, z, mask, s, smask = build()
    lay = D.ctx(N, align=CHUNK)
    assert int(lay.P) == 1
    with pytest.raises(RowpairRefused):
        with torch.no_grad():
            PS.pair_block_rows(
                blk,
                z.clone(),
                mask.clone(),
                lay,
                chunk_size=CHUNK,
                inplace_safe=True,
                _mask_trans=True,
                _attn_chunk_size=ACHUNK,
                **F,
            )


if __name__ == "__main__":
    for P in [int(a) for a in sys.argv[1:]] or [2]:
        print(_mp(P, _entry, N))
