"""Tests for the triangle-multiplication optimizations in ef2_trimul.py."""

import contextlib
import os
import sys

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:
    pytest = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformers.models.esmfold2.modeling_esmfold2_common as C  # noqa: E402
import ef2_trimul as tm  # noqa: E402

dev = "cuda"
AMP = torch.amp.autocast("cuda", dtype=torch.bfloat16)
D = 256


def skipif(cond, reason=""):
    def deco(f):
        f._skip = bool(cond) or getattr(f, "_skip", False)
        return pytest.mark.skipif(cond, reason=reason)(f) if pytest else f

    return deco


def parametrize(names, values):
    def deco(f):
        f._param = (names, values)
        return pytest.mark.parametrize(names, values)(f) if pytest else f

    return deco


@contextlib.contextmanager
def raises(exc):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


cuda = skipif(not torch.cuda.is_available(), reason="CUDA only")
CC = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (0, 0)


def make_block(seed=0):
    torch.manual_seed(seed)
    blk = C.PairUpdateBlock(d_pair=D, expansion_ratio=4)
    for m in blk.modules():
        if isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.normal_(m.weight, 1.0, 0.1)
            torch.nn.init.normal_(m.bias, 0.0, 0.1)
    return blk.to(dev).eval().requires_grad_(False)


def make_inputs(N, B=1, seed=0, masked_tail=0):
    g = torch.Generator(device=dev).manual_seed(1000 + N + seed)
    z = (torch.randn(B, N, N, D, device=dev, generator=g) * 4).to(torch.bfloat16)
    mask = torch.ones(B, N, N, device=dev)
    if masked_tail:
        mask[:, -masked_tail:, :] = 0
        mask[:, :, -masked_tail:] = 0
    gout = torch.randn(B, N, N, D, device=dev, generator=g).to(torch.bfloat16)
    return z, mask, gout


def gold(blk, z_bf16, mask, gout):
    """Return the fp64 reference output and input gradient of both triangle updates."""
    z = z_bf16.detach().double().requires_grad_(True)
    cur = z
    for tri in (blk.tri_mul_out, blk.tri_mul_in):
        eng = tri._engine
        P = {n: p.detach().double() for n, p in eng.named_parameters()}
        x = F.layer_norm(cur, (D,), P["norm_start.weight"], P["norm_start.bias"], C._EPS)
        sig, gate = (x @ P["proj_bundle.weight"].t()).split(2 * D, dim=-1)
        l, r = (sig * torch.sigmoid(gate) * mask.double().unsqueeze(-1)).chunk(2, dim=-1)
        con = torch.einsum(eng._einsum_equation, l, r)
        cur = cur + (
            F.layer_norm(con, (D,), P["norm_mix.weight"], P["norm_mix.bias"], C._EPS) @ P["proj_emit.weight"].t()
        ) * torch.sigmoid(x @ P["proj_gate.weight"].t())
    cur.backward(gout.double())
    return cur.detach(), z.grad.detach()


def run_stock(blk, z, mask, gout, backend=None):
    blk.set_kernel_backend(backend)
    blk.set_chunk_size(None)
    zz = z.clone().requires_grad_(True)
    with torch.enable_grad(), AMP:
        p = zz + blk.tri_mul_out(zz, mask=mask)
        p = p + blk.tri_mul_in(p, mask=mask)
    p.backward(gout)
    blk.set_kernel_backend(None)
    return p.detach(), zz.grad.detach()


def run_fused(blk, z, mask, gout):
    zz = z.clone().requires_grad_(True)
    with torch.enable_grad(), AMP:
        p = tm.pair_trimul_residual(blk, zz, mask, variant="fused")
    p.backward(gout)
    return p.detach(), zz.grad.detach()


def relrms(a, ref):
    a = a.double().flatten()
    ref = ref.double().flatten()
    return ((a - ref).norm() / ref.norm()).item()


@cuda
@parametrize("N,B,masked", [(72, 2, 0), (129, 1, 9), (200, 1, 0)])
def test_fused_within_stock_error_class(N, B, masked):
    blk = make_block(N)
    z, mask, gout = make_inputs(N, B, masked_tail=masked)
    o64, g64 = gold(blk, z, mask, gout)
    o_s, g_s = run_stock(blk, z, mask, gout)
    o_f, g_f = run_fused(blk, z, mask, gout)
    assert torch.isfinite(o_f).all() and torch.isfinite(g_f).all()
    for name, f, s in (("out", relrms(o_f, o64), relrms(o_s, o64)), ("dz", relrms(g_f, g64), relrms(g_s, g64))):
        assert f <= 1.25 * s, (N, B, name, f, s)
    assert F.cosine_similarity(g_f.flatten().double(), g64.flatten(), dim=0).item() > 0.99999


@cuda
def test_fused_padded_operands_are_zero_and_masked_rows_inert():
    blk = make_block(3)
    N = 129
    z, mask, gout = make_inputs(N, 1, masked_tail=17)
    cache = {}
    w = tm._weights(blk.tri_mul_out._engine, cache)
    with torch.enable_grad(), AMP:
        zz = z.clone().requires_grad_(True)
        out = tm._TriMulResidual.apply(zz, mask, w)
    ab, o = out.grad_fn.saved_tensors[1], out.grad_fn.saved_tensors[2]
    Np = tm._padded(N)
    assert ab.shape[-2:] == (Np, Np) and Np % tm.PAD == 0 and Np >= N
    assert ab[..., N:, :].abs().max().item() == 0 and ab[..., :, N:].abs().max().item() == 0
    assert o[..., N:, :].abs().max().item() == 0 and o[..., :, N:].abs().max().item() == 0
    o_s, g_s = run_stock(blk, z, mask, gout)
    o_f, g_f = run_fused(blk, z, mask, gout)
    o64, g64 = gold(blk, z, mask, gout)
    assert relrms(o_f, o64) <= 1.25 * relrms(o_s, o64) and relrms(g_f, g64) <= 1.25 * relrms(g_s, g64)


@cuda
def test_fused_700_tokens_within_stock_error_class():
    blk = make_block(7)
    N = 700
    z, mask, gout = make_inputs(N, 1)
    o64, g64 = gold(blk, z, mask, gout)
    o_s, g_s = run_stock(blk, z, mask, gout, backend=C.BACKEND_CUEQ if C.CUE_AVAILABLE else None)
    o_f, g_f = run_fused(blk, z, mask, gout)
    assert relrms(o_f, o64) <= 1.25 * relrms(o_s, o64), (relrms(o_f, o64), relrms(o_s, o64))
    assert relrms(g_f, g64) <= 1.25 * relrms(g_s, g64), (relrms(g_f, g64), relrms(g_s, g64))
    del o64, g64
    torch.cuda.empty_cache()


@cuda
def test_fused_int64_row_space():
    blk = make_block(11)
    N = 1470
    z, mask, gout = make_inputs(N, 1, masked_tail=5)
    assert tm._padded(N) ** 2 * 4 * D >= 2**31
    o_s, g_s = run_stock(blk, z, mask, gout, backend=C.BACKEND_CUEQ if C.CUE_AVAILABLE else None)
    o_f, g_f = run_fused(blk, z, mask, gout)
    assert torch.isfinite(o_f).all() and torch.isfinite(g_f).all()
    assert relrms(o_f, o_s) < 1e-2 and relrms(g_f, g_s) < 1e-2, (relrms(o_f, o_s), relrms(g_f, g_s))
    del o_s, g_s, o_f, g_f, z, gout
    torch.cuda.empty_cache()


@contextlib.contextmanager
def gemm_table(use: bool):
    prev = tm.GEMM_TABLE["use"]
    tm.GEMM_TABLE["use"] = use
    try:
        yield
    finally:
        tm.GEMM_TABLE["use"] = prev


def test_gemm_table_per_cc():
    assert tm._gg_table((9, 0)) == (tm._GG_SM90, "sm_90") and tm._gg_table((8, 0)) == (tm._GG_SM80, "sm_80")
    assert tm._gg_table((8, 6)) == (None, "vendored:cc_untuned:sm_86") and tm._gg_table((12, 0))[0] is None
    with gemm_table(False):
        assert tm._gg_table((9, 0)) == (None, "vendored:off") and tm._gg_table((8, 0)) == (None, "vendored:off")
    assert set(tm._GG_SM90) == {"dual_fwd", "dual_bwd", "og_fwd", "og_bwd"} and all(
        e["route"] in ("kit", "vendored_tiles") for e in tm._GG_SM90.values()
    )
    # sm_80: the vendored kernels retiled (no TMA); TILE_K as each kernel ships it (the K loop unchanged)
    assert set(tm._GG_SM80) <= {"dual_fwd", "dual_bwd", "og_fwd", "og_bwd"} and all(
        e["route"] == "vendored_tiles" and e["TILE_K"] == (32 if k == "dual_fwd" else 64)
        for k, e in tm._GG_SM80.items()
    )
    assert all(512 % e["TILE_N"] == 0 for t in tm._GG_BY_CC.values() for k, e in t.items() if k.startswith("dual"))


@cuda
@skipif(
    tm._gg_table(CC)[0] is None,
    reason=(
        f"cc_untuned: ef2_trimul carries no gated-GEMM launch table for sm_{CC[0]}{CC[1]} (the vendored launches run "
        "there; nothing to prove)"
    ),
)
@parametrize("N,B,masked", [(257, 1, 0), (129, 2, 9), (431, 1, 3), (640, 1, 0), (800, 1, 5)])
def test_gemm_table_bitwise(N, B, masked):
    blk = make_block(N % 7)
    z, mask, gout = make_inputs(N, B=B, masked_tail=masked)
    with gemm_table(False):
        p0, g0 = run_fused(blk, z, mask, gout)
    p1, g1 = run_fused(blk, z, mask, gout)
    assert tm.GEMM_TABLE["use"] and tm._gg_table()[1] == f"sm_{CC[0]}{CC[1]}"
    assert torch.equal(p1, p0), f"pair differs: max |d| {(p1.float() - p0.float()).abs().max().item():.3g}"
    assert torch.equal(g1, g0), f"d pair differs: max |d| {(g1.float() - g0.float()).abs().max().item():.3g}"
    trunk = _trunk(1)
    h = tm.enable(trunk, variant="fused")
    try:
        assert h.gemm == f"sm_{CC[0]}{CC[1]}" and tm.describe(h).endswith(f"gemm=sm_{CC[0]}{CC[1]}")
    finally:
        tm.disable(trunk)


def _trunk(n_layers, seed=0):
    trunk = C.FoldingTrunk(n_layers=n_layers).to(dev).eval().requires_grad_(False)
    for i, b in enumerate(trunk.blocks):
        b.load_state_dict(make_block(seed + i).state_dict())
    return trunk


def _trunk_step(trunk, z, mask, gout):
    zz = z.clone().requires_grad_(True)
    with torch.enable_grad(), AMP:
        o = trunk(zz, pair_attention_mask=mask)
    o.backward(gout)
    return o.detach(), zz.grad.detach()


@cuda
def test_enable_disable_roundtrip_and_state_neutral():
    import ef2_state_guard as sg

    trunk = _trunk(2)
    N = 72
    z, mask, gout = make_inputs(N, 1)
    o0, g0 = _trunk_step(trunk, z, mask, gout)
    ref = sg.snapshot()
    h = tm.enable(trunk, variant="fused")
    assert not sg.diff(sg.snapshot(), ref)
    o1, g1 = _trunk_step(trunk, z, mask, gout)
    # 2 blocks x 2 triangle updates x (forward + checkpoint recompute).
    assert h.stats["served"] == 8 and h.stats["fallback"] == 0, h.stats
    with torch.no_grad(), AMP:
        trunk(z, pair_attention_mask=mask)
    assert h.stats["fallback"] == 4, h.stats
    assert F.cosine_similarity(g1.flatten().double(), g0.flatten().double(), dim=0).item() > 0.9999
    assert relrms(o1, o0) < 2e-2 and relrms(g1, g0) < 2e-2, (relrms(o1, o0), relrms(g1, g0))
    trunk.set_kernel_backend(None)  # Rebuilds every block's row_drop, which the optimization must re-patch.
    o1b, g1b = _trunk_step(trunk, z, mask, gout)
    assert torch.equal(o1b, o1) and torch.equal(g1b, g1)
    tm.disable(trunk)
    assert not sg.diff(sg.snapshot(), ref)
    assert (
        not hasattr(trunk.blocks[0].tri_mul_out, "_ef2_trimul_orig_forward")
        and "_ef2_trimul_handle" not in trunk.__dict__
    )
    o2, g2 = _trunk_step(trunk, z, mask, gout)
    assert torch.equal(o2, o0) and torch.equal(g2, g0)


@cuda
def test_fused_refuses_agk_trimul_blocks_and_composes_with_agk_transition():
    import ef2_autograd_kernels as agk

    trunk = _trunk(3, seed=20)
    N = 64
    z, mask, gout = make_inputs(N, 1)
    o0, g0 = _trunk_step(trunk, z, mask, gout)
    agk.enable(trunk, trimul="bmm2", transition="refround_lean", checkpoint="none")
    with raises(RuntimeError):
        tm.enable(trunk, variant="fused")
    agk.disable(trunk)
    agk.enable(trunk, trimul=None, transition="refround_lean", checkpoint="ckpt:1")
    h = tm.enable(trunk, variant="fused")
    o1, g1 = _trunk_step(trunk, z, mask, gout)
    assert h.stats["served"] >= 6, h.stats
    assert torch.isfinite(g1).all()
    assert F.cosine_similarity(g1.flatten().double(), g0.flatten().double(), dim=0).item() > 0.9999
    o1b, g1b = _trunk_step(trunk, z, mask, gout)
    assert torch.equal(o1b, o1) and torch.equal(g1b, g1)
    tm.disable(trunk)
    agk.disable(trunk)
    o2, g2 = _trunk_step(trunk, z, mask, gout)
    assert torch.equal(o2, o0) and torch.equal(g2, g0)


@cuda
def test_fused_inside_compiled_block_with_checkpoint():
    from torch.utils.checkpoint import checkpoint

    N = 129
    blk = make_block(0)
    z, mask, gout = make_inputs(N, masked_tail=5)
    tm.enable(blk, variant="fused")
    try:

        def run(b):
            zz = z.detach().clone().requires_grad_(True)
            with torch.enable_grad(), AMP:
                o = checkpoint(lambda x: b(x, pair_attention_mask=mask), zz, use_reentrant=False)
                o = checkpoint(lambda x: b(x, pair_attention_mask=mask), o, use_reentrant=False)
            o.backward(gout)
            return o.detach(), zz.grad.detach()

        o_e, g_e = run(blk)
        orig_fwd = blk.forward
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        blk.forward = torch.compile(blk.forward)
        try:
            o_c1, g_c1 = run(blk)
            o_c2, g_c2 = run(blk)
        finally:
            blk.forward = orig_fwd
        assert torch.equal(o_c1, o_c2) and torch.equal(g_c1, g_c2), (
            "compiled block + lever not deterministic run-to-run"
        )
        e_o = relrms(o_c1, o_e)
        e_g = relrms(g_c1, g_e)
        assert e_o < 5e-3 and e_g < 1e-2, (e_o, e_g)
        h = blk.__dict__["_ef2_trimul_handle"]
        assert h.stats["served"] >= 12 and h.stats["fallback"] == 0, h.stats
    finally:
        tm.disable(blk)
        torch._dynamo.reset()


@cuda
def test_fused_late_trajectory_statistics_within_stock_error_class():
    N = 257
    blk = make_block(3)
    g = torch.Generator(device="cuda").manual_seed(7)
    row_scale = torch.rand(1, N, N, 1, device="cuda", generator=g) * 135 + 15  # Per-position std from 15 to 150.
    z = (
        torch.randn(1, N, N, D, device="cuda", generator=g) * row_scale
        + torch.randn(1, N, N, 1, device="cuda", generator=g) * 5
    ).to(torch.bfloat16)
    mask = torch.ones(1, N, N, device="cuda")
    gout = (
        torch.randn(1, N, N, D, device="cuda", generator=g)
        * 3e-7
        * torch.exp(torch.randn(1, N, N, 1, device="cuda", generator=g))
    ).to(torch.bfloat16)
    o64, g64 = gold(blk, z, mask, gout)
    o_s, g_s = run_stock(blk, z, mask, gout)
    o_f, g_f = run_fused(blk, z, mask, gout)
    es_o, es_g = relrms(o_s, o64), relrms(g_s, g64)
    ef_o, ef_g = relrms(o_f, o64), relrms(g_f, g64)
    assert ef_o <= 1.25 * es_o and ef_g <= 1.25 * es_g, (ef_o, es_o, ef_g, es_g)
    cos = torch.nn.functional.cosine_similarity(g_f.double().flatten(), g_s.double().flatten(), dim=0).item()
    assert cos > 0.9999, cos


if __name__ == "__main__":
    import traceback

    sel = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    n_pass = n_fail = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn) or sel not in name:
            continue
        if getattr(fn, "_skip", False):
            print("SKIP", name)
            continue
        combos = [dict()]
        if hasattr(fn, "_param"):
            names = [n.strip() for n in fn._param[0].split(",")]
            combos = [dict(zip(names, v if isinstance(v, (tuple, list)) else (v,))) for v in fn._param[1]]
        for kw in combos:
            try:
                fn(**kw)
                n_pass += 1
                print("PASS", name, kw, flush=True)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                print("FAIL", name, kw, type(e).__name__, str(e)[:400], flush=True)
                traceback.print_exc()
            torch.cuda.empty_cache()
    print(f"RESULT passed={n_pass} failed={n_fail}")
    sys.exit(1 if n_fail else 0)
