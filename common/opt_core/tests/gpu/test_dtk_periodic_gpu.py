"""GPU tests for ln_modulate, gate_residual and swiglu in dtk_kernels."""

import pytest

torch = pytest.importorskip("torch", reason="needs torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
try:
    import triton  # noqa: F401
except ImportError:
    pytest.skip("needs Triton", allow_module_level=True)
from opt_core.kernels import dtk_kernels as D  # noqa: E402

DEV = torch.device("cuda")
# (B samples, N tokens, C channels). Periodic operands repeat every N rows.
SHAPES = [(128, 100, 768), (16, 500, 768), (40, 154, 384)]


def _rows(B, N, C, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(B * N, C, generator=g).to(DEV, dtype)
    blk = lambda: torch.randn(N, C, generator=g).to(DEV, dtype)
    return x, blk(), blk(), (1 + 0.1 * torch.randn(C, generator=g)).to(DEV), (0.1 * torch.randn(C, generator=g)).to(DEV)


@pytest.mark.parametrize("B,N,C", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("rms", [False, True], ids=["ln", "rms"])
def test_ln_modulate_periodic_operand_is_bitwise_the_materialised_operand(B, N, C, dtype, rms):
    x, sc, sh, w, b = _rows(B, N, C, dtype, 1)
    y_per = D.ln_modulate(x, sc, sh, weight=w, bias=b, rms=rms, mod_period=N)
    y_mat = D.ln_modulate(x, sc.repeat(B, 1), sh.repeat(B, 1), weight=w, bias=b, rms=rms)
    assert torch.equal(y_per, y_mat)
    assert torch.equal(y_per, D.ln_modulate(x, sc, sh, weight=w, bias=b, rms=rms, mod_period=N)), "run-to-run bitwise"
    assert torch.isfinite(y_per.float()).all()


@pytest.mark.parametrize("B,N,C", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("res", [False, True], ids=["nores", "res"])
def test_gate_residual_periodic_gate_is_bitwise_the_materialised_gate(B, N, C, dtype, res):
    x, g, r0, _w, _b = _rows(B, N, C, dtype, 2)
    resid = torch.randn_like(x) if res else None
    y_per = D.gate_residual(x, gate=g, res=resid, gate_period=N)
    y_mat = D.gate_residual(x, gate=g.repeat(B, 1), res=resid)
    assert torch.equal(y_per, y_mat)
    assert torch.equal(y_per, D.gate_residual(x, gate=g, res=resid, gate_period=N)), "run-to-run bitwise"


@pytest.mark.parametrize("B,N,C", SHAPES[:2])
def test_gate_given_post_sigmoid(B, N, C):
    x, g, _r, _w, _b = _rows(B, N, C, torch.float32, 3)
    y_pre = D.gate_residual(x, gate=g, gate_period=N)
    y_post = D.gate_residual(x, gate=torch.sigmoid(g), gate_period=N, sigmoid_gate=False)
    assert (y_pre - y_post).abs().max().item() <= 1e-5 * (1 + y_pre.abs().max().item())
    assert torch.equal(y_post, D.gate_residual(x, gate=torch.sigmoid(g), gate_period=N, sigmoid_gate=False))


@pytest.mark.parametrize("B,N,C", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_swiglu_third_factor_and_out(B, N, C, dtype):
    g = torch.Generator(device="cpu").manual_seed(4)
    h = 2 * C
    abc = torch.randn(B * N, 3 * h, generator=g).to(DEV, dtype)
    ab, c = abc[:, : 2 * h], abc[:, 2 * h :]
    y3 = D.swiglu(ab, c=c)
    y2 = D.swiglu(ab, out_dtype=torch.float32).mul(c.float())
    if dtype == torch.float32:
        assert torch.equal(y3, y2)
    else:
        d = (y3.float() - y2.to(dtype).float()).abs()
        ulp = torch.finfo(dtype).eps * y2.abs().clamp_min(1e-30)
        assert bool((d <= ulp).all()), float(d.max())  # Allow a difference of 1 bf16 ulp.
    out = torch.empty(B * N, h, device=DEV, dtype=dtype)
    r = D.swiglu(ab, c=c, out=out)
    assert r.data_ptr() == out.data_ptr() and torch.equal(out, y3)
    assert torch.equal(y3, D.swiglu(ab, c=c)), "run-to-run bitwise"
