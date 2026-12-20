"""GPU tests for shared_bias_attn, attention with a bias shared across samples."""

import math

import pytest

torch = pytest.importorskip("torch", reason="needs torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
from opt_core.attn import shared_bias_attn as SBA  # noqa: E402
from opt_core.attn.sdpa_bias import Refused  # noqa: E402

TM = SBA.triton_major()
if not TM:
    pytest.skip("needs Triton", allow_module_level=True)
DEV = torch.device("cuda")
TOL = {"tf32": 3e-3, "ieee": 3e-5, "tf32x3": 3e-5}  # Relative RMS tolerance against float64.


def _token(S, L, H=16, D=48, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g).to(DEV)
    return r(1, S, H, L, D), r(1, S, H, L, D), r(1, S, H, L, D), 0.5 * r(1, 1, H, L, L)


def _atom(G, S, H=4, D=32, Lq=32, Lk=128, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g).to(DEV)
    return r(G, S, H, Lq, D), r(G, S, H, Lk, D), r(G, S, H, Lk, D), 0.5 * r(G, 1, H, Lq, Lk)


def _relrms(a, ref):
    a, ref = a.double(), ref.double()
    return float(((a - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()))


@pytest.mark.parametrize("S,L", [(10, 216), (40, 216), (40, 416), (80, 616)])
@pytest.mark.parametrize("ip", ["tf32", "ieee"])
def test_token_cell_is_served_accurate_and_bitwise_repeatable(S, L, ip):
    q, k, v, bias = _token(S, L)
    scale = 1.0 / math.sqrt(q.shape[-1])
    out, ev = SBA.attention(q, k, v, bias, scale=scale, input_precision=ip)
    assert ev.startswith("served:flash_triattn:" + ip) and "pad48to64" in ev, ev
    assert out.shape == q.shape and out.dtype == q.dtype
    ref = SBA.reference(q, k, v, bias, scale=scale, dtype=torch.float64)
    rr = _relrms(out, ref)
    out2, ev2 = SBA.attention(q, k, v, bias, scale=scale, input_precision=ip)
    bit = bool(torch.equal(out, out2))
    assert rr < TOL[ip], (ip, rr)
    assert bit, "output differs between identical runs"
    assert torch.isfinite(out).all()


def test_expanded_sample_axis_is_read_as_shared():
    q, k, v, bias = _token(10, 216)
    scale = 1.0 / math.sqrt(48)
    out_a, ev_a = SBA.attention(q, k, v, bias, scale=scale)
    out_b, ev_b = SBA.attention(q, k, v, bias.expand(1, 10, 16, 216, 216), scale=scale)
    assert ev_a == ev_b and torch.equal(out_a, out_b)


@pytest.mark.parametrize("G,S", [(54, 10), (154, 40)])
def test_atom_window_cell_served_on_triton3_refused_before_launch_on_triton2(G, S):
    q, k, v, bias = _atom(G, S)
    scale = 1.0 / math.sqrt(32)
    if TM < 3:
        with pytest.raises(Refused) as e:
            SBA.attention(q, k, v, bias, scale=scale, input_precision="tf32")
        assert e.value.event.startswith("cell_uncertified:t%d:float32:d32" % TM), e.value.event
        return
    out, ev = SBA.attention(q, k, v, bias, scale=scale, input_precision="tf32")
    assert ev.startswith("served:flash_triattn:tf32") and "pad" not in ev, ev
    ref = SBA.reference(q, k, v, bias, scale=scale, dtype=torch.float64)
    rr = _relrms(out, ref)
    bit = bool(torch.equal(out, SBA.attention(q, k, v, bias, scale=scale, input_precision="tf32")[0]))
    assert rr < TOL["tf32"] and bit


def test_lengths_below_the_cell_floor_are_refused_before_launch_on_triton2_and_served_named_on_triton3():
    q, k, v, bias = _token(10, 100)
    if TM is not None and TM >= 3:
        out, ev = SBA.attention(q, k, v, bias, scale=1.0 / math.sqrt(48))
        assert ":unverified(len_lt_" in ev and bool(torch.isfinite(out).all()), ev
        return
    # On Triton 2, untested configs are rejected before launch, as they can crash its compiler.
    with pytest.raises(Refused) as e:
        SBA.attention(q, k, v, bias, scale=1.0 / math.sqrt(48))
    assert e.value.event.startswith("cell_uncertified:"), e.value.event


def test_a_real_per_sample_bias_is_refused_by_name_or_served_as_rows1():
    q, k, v, bias = _token(4, 216)
    b4 = bias.repeat(1, 4, 1, 1, 1).contiguous()
    with pytest.raises(Refused) as e:
        SBA.attention(q, k, v, b4, scale=1.0 / math.sqrt(48))
    assert e.value.event == "bias_per_sample", e.value.event
    out, ev = SBA.attention(q, k, v, b4, scale=1.0 / math.sqrt(48), per_sample="rows1")
    assert "rows1" in ev.split("served:flash_triattn:")[1].split(":"), ev
    out_s, _ = SBA.attention(q, k, v, bias, scale=1.0 / math.sqrt(48))
    assert (out - out_s).abs().max().item() < 1e-3
