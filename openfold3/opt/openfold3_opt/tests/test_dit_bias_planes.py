"""Tests that `_bias_planes` returns the DiT pair bias contiguous along the key dimension."""

import pytest

torch = pytest.importorskip("torch", reason="needs torch")

from openfold3_opt.cells.dit_attn import _bias_planes


@pytest.mark.parametrize("nb,H,N", [(1, 16, 24), (1, 4, 7), (2, 16, 12)])
def test_upstreams_permuted_view_comes_out_key_contiguous_and_equal(nb, H, N):
    z = torch.randn(nb, N, N, H)
    view = z.permute(0, 3, 1, 2)  # [nb, H, N, N] with key stride H.
    assert view.stride(-1) == H != 1
    pb = _bias_planes(view, nb, H, N)
    assert pb.shape == (nb, H, N, N) and pb.stride(-1) == 1
    assert torch.equal(pb, view.reshape(nb, H, N, N))


@pytest.mark.parametrize("nb,H,N", [(1, 16, 24), (5, 16, 8)])
def test_a_key_contiguous_bias_passes_through_untouched(nb, H, N):
    b = torch.randn(nb, H, N, N)
    pb = _bias_planes(b, nb, H, N)
    assert pb.data_ptr() == b.data_ptr() and pb.stride() == b.stride()
    flat = torch.randn(nb * H, N, N)
    pf = _bias_planes(flat, nb, H, N)
    assert pf.data_ptr() == flat.data_ptr() and pf.stride(-1) == 1
