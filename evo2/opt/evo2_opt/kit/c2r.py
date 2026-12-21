# Restates code from vortex's engine.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the FFT convolutions cache their
# filters' spectra, and reuse their buffers.
"""Hyena FFT convolutions that write the inverse FFT to a buffer separate from the zero-padded input.

That buffer shares storage with the full spectrum, which the inverse FFT overwrites.
"""

from __future__ import annotations

import torch

from evo2_opt.kit import compact as C

N_C2R_PER_FORWARD = 28  # 14 HCL plus 14 HCM blocks in evo2-40b-1m.


class Deps8:
    def __init__(self, base):
        self.base = base
        self.pad_cfg = (32, 128)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def io(self, Bn, Dn, n, Ln, device):
        key = ((Bn, Dn, n), str(device))
        buf = self.base.io_buf.get(key)
        if buf is None:
            buf = self.base.io_buf[key] = torch.zeros(Bn, Dn, n, dtype=torch.float32, device=device)
            self.CTR["c_io_alloc"] += 1
        self.CTR["c_tail_zero"] += 1  # The tail stays zero from allocation, since the inverse FFT writes elsewhere.
        return buf

    def clear_stores(self):
        self.base.clear_stores()

    def tails_are_zero(self) -> dict:
        """Report, for each I/O buffer, whether its tail is zero and its storage differs from the output's."""
        rep = {}
        for key, buf in self.base.io_buf.items():
            (Bn, Dn, n), dev = key
            Ln = n // 2
            tail_nonzero = int(torch.count_nonzero(buf[..., Ln:]).item())
            ob = self.base.full_spec.get(key)
            rep[str(key)] = {
                "tail_nonzero": tail_nonzero,
                "out_present": ob is not None,
                "distinct_storage": (ob is not None and ob.data_ptr() != buf.data_ptr()),
            }
        return rep


def parallel_iir_c8(
    d: Deps8,
    self,
    z_pre,
    h,
    D,
    L,
    poles,
    residues,
    t,
    dims,
    layer_idx,
    inference_params=None,
    prefill_style="fft",
    fftconv_fn=None,
    padding_mask=None,
    use_flashfft=False,
    column_split_hyena=False,
    long_fir_threshold=None,
):
    """Run the HCL convolution, writing the inverse FFT to a separate buffer."""
    assert (
        inference_params is None
        and not use_flashfft
        and long_fir_threshold is None
        and not column_split_hyena
        and padding_mask is None
    )
    fft_size = 2 * L
    hidden_size = dims[0]
    x2, x1, v = z_pre.split([hidden_size, hidden_size, hidden_size], dim=1)
    if self.hyena_flip_x1x2:
        x1, x2 = x2, x1
    key = (layer_idx, int(L), str(x1.device))
    if key not in d.H_cache:
        assert h.numel() > 0, "The long filter was freed before its spectrum was cached"
        d.H_cache[key] = torch.fft.rfft(h.to(dtype=torch.float32), n=fft_size) / fft_size
        C.drop_h(d, key)
    H = d.H_cache[key]
    Bn, Dn, Ln = x1.shape
    BD, BL = d.pad_cfg
    buf = d.io(Bn, Dn, fft_size, Ln, x1.device)
    d.launch(d.pad_kernel, d.grid(Bn, Dn, Ln, BD, BL))(
        x1, v, buf, Bn, Dn, Ln, x1.stride(0), x1.stride(1), x1.stride(2), buf.stride(0), buf.stride(1),
        BLOCK_D=BD,
        BLOCK_L=BL,
    )
    X = d.cf.r2c_full(buf, d.full(Bn, Dn, fft_size, x1.device))
    Y = d.spec(Bn, Dn, fft_size, x1.device)
    torch.mul(X, H, out=Y)
    d.CTR["c_mul_packed"] += 1
    y = d.cf.c2r(Y, fft_size, d.out(Bn, Dn, fft_size, x1.device))
    out = torch.empty((Bn, Dn, Ln), dtype=torch.bfloat16, device=x1.device)
    d.launch(d.hcl_epilogue, d.grid(Bn, Dn, Ln, BD, BL))(
        y, x1, v, x2, D, out, Bn, Dn, Ln, y.stride(0), y.stride(1), x1.stride(0), x1.stride(1), x1.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=BD,
        BLOCK_L=BL,
    )
    d.CTR["hcl_compact"] += 1
    d.CTR["c2r_dedicated_out"] += 1
    return out.permute(0, 2, 1)


def parallel_fir_c8(
    d: Deps8,
    self,
    fir_fn,
    u,
    weight,
    bias,
    L,
    dims,
    groups=None,
    gated_bias=False,
    column_split_hyena=False,
    dim_last=True,
    fir_length=3,
    gate=False,
    inference_params=None,
    prefill_mode=None,
    padding_mask=None,
):
    """Run the HCM convolution for supported calls, else fall back to `parallel_fir_v2`."""
    if (
        fir_length >= 128
        and gate
        and not dim_last
        and inference_params is None
        and padding_mask is None
        and fir_fn == torch.nn.functional.conv1d
        and bias is not None
    ):
        hidden_size = dims[0]
        x2, x1, v = u.split([hidden_size, hidden_size, hidden_size], dim=1)
        if self.hyena_flip_x1x2:
            x1, x2 = x2, x1
        Bn, Dn, Ln = x1.shape
        fft_size = 2 * Ln
        key = (self.layer_idx, Ln, str(u.device))
        BD, BL = d.pad_cfg
        buf = d.io(Bn, Dn, fft_size, Ln, u.device)
        d.launch(d.pad_kernel, d.grid(Bn, Dn, Ln, BD, BL))(
            x1, v, buf, Bn, Dn, Ln, x1.stride(0), x1.stride(1), x1.stride(2), buf.stride(0), buf.stride(1),
            BLOCK_D=BD,
            BLOCK_L=BL,
        )
        X = d.cf.r2c_half(buf, d.spec(Bn, Dn, fft_size, u.device))
        if key not in d.kf_cache:
            d.kf_cache[key] = C.hcm_spectrum(d, weight, groups, X, Bn, Dn, Ln, fft_size, u.device)
        C.mul_spectrum_(X, d.kf_cache[key], Bn, Dn)
        d.CTR["c_mul_inplace"] += 1
        y = d.cf.c2r(X, fft_size, d.out(Bn, Dn, fft_size, u.device))
        out = torch.empty((Bn, Dn, Ln), dtype=torch.bfloat16, device=u.device)
        d.launch(d.hcm_epilogue, d.grid(Bn, Dn, Ln, BD, BL))(
            y, x1, v, x2, bias, out, Bn, Dn, Ln, y.stride(0), y.stride(1), x1.stride(0), x1.stride(1), x1.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_D=BD,
            BLOCK_L=BL,
        )
        d.CTR["hcm_compact"] += 1
        d.CTR["c2r_dedicated_out"] += 1
        return out, None
    return d.parallel_fir_v2(
        self,
        fir_fn,
        u,
        weight,
        bias,
        L,
        dims,
        groups=groups,
        gated_bias=gated_bias,
        column_split_hyena=column_split_hyena,
        dim_last=dim_last,
        fir_length=fir_length,
        gate=gate,
        inference_params=inference_params,
        prefill_mode=prefill_mode,
        padding_mask=padding_mask,
    )


def expected8(base: dict, n_hcl: int, n_hcm: int) -> dict:
    c = dict(base)
    c["c2r_dedicated_out"] = n_hcl + n_hcm
    assert "c_tail_memset" not in c
    return c
