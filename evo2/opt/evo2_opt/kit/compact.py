# Restates code from vortex's engine.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the FFT convolutions cache their
# filters' spectra, and reuse their buffers.
"""Half-spectrum FFT convolutions for long (HCL) and medium (HCM) Hyena layers."""

from __future__ import annotations

import torch

from evo2_opt.kit import kshapes as KS


class Deps:
    def __init__(
        self, pad_kernel, hcl_epilogue, hcm_epilogue, grid, H_cache, kf_cache, filter_cache, adj, cached_compute_filter,
        cf, parallel_fir_v2, CTR,
        launch=None,
        full_factory=None,
    ):
        self.pad_kernel, self.hcl_epilogue, self.hcm_epilogue, self.grid = pad_kernel, hcl_epilogue, hcm_epilogue, grid
        self.H_cache, self.kf_cache, self.filter_cache, self.adj, self.cached_compute_filter = (
            H_cache,
            kf_cache,
            filter_cache,
            adj,
            cached_compute_filter,
        )
        self.cf, self.parallel_fir_v2, self.CTR = cf, parallel_fir_v2, CTR
        self.launch = launch or (lambda kernel, grid: kernel[grid])
        self.full_factory = full_factory
        self.spec_half: dict = {}
        self.full_spec: dict = {}
        self.io_buf: dict = {}
        self.placeholder: dict = {}
        self.h_keys: dict = {}

    def spec(self, Bn, Dn, n, device):
        key = ((Bn, Dn, n // 2 + 1), str(device))
        if key not in self.spec_half:
            # Allocate a normal tensor so the cached buffer stays writable outside inference mode.
            with torch.inference_mode(False):
                self.spec_half[key] = torch.empty(Bn, Dn, n // 2 + 1, dtype=torch.complex64, device=device)
        return self.spec_half[key]

    def full(self, Bn, Dn, n, device):
        key = ((Bn, Dn, n), str(device))
        if key not in self.full_spec:
            self.full_spec[key] = (
                self.full_factory(Bn, Dn, n, device)
                if self.full_factory
                else torch.empty(Bn, Dn, n, dtype=torch.complex64, device=device)
            )
        return self.full_spec[key]

    def out(self, Bn, Dn, n, device):
        """Return a (B, D, n) fp32 view of the full spectrum buffer for the c2r output.

        This is safe because the spectrum is read first and a device's Hyena layers share one stream.
        """
        full = self.full(Bn, Dn, n, device)
        return torch.view_as_real(full).reshape(-1)[: Bn * Dn * n].view(Bn, Dn, n)

    def io(self, Bn, Dn, n, Ln, device):
        key = ((Bn, Dn, n), str(device))
        buf = self.io_buf.get(key)
        if buf is None:
            buf = self.io_buf[key] = torch.zeros(Bn, Dn, n, dtype=torch.float32, device=device)
            self.CTR["c_io_alloc"] += 1
        else:
            # Re-zero the padding, since the last c2r wrote all n columns.
            buf[..., Ln:].zero_()
            self.CTR["c_tail_memset"] += 1
        self.CTR["c_tail_zero"] += 1
        return buf

    def clear_stores(self):
        self.spec_half.clear()
        self.io_buf.clear()
        self.full_spec.clear()
        self.h_keys.clear()


def hcm_spectrum(d: Deps, weight, groups, X, Bn, Dn, Ln, fft_size, device):
    """Return (FIR spectrum, group size), keeping one row per group when that is bit-exact."""
    k = weight[:, :, :Ln].to(torch.float32)
    k_f = torch.fft.rfft(k, n=fft_size) / fft_size
    k_full = d.adj(torch.empty((Bn, Dn, Ln), device=device), k_f)
    R = KS.group_rows(Dn, groups)
    if R > 1:
        F = k_f.shape[-1]
        rows = k_f.reshape(Dn, F).view(Dn // R, R, F)
        k_g = rows[:, :1].contiguous()
        if torch.equal(
            torch.view_as_real(rows[:, 1:]), torch.view_as_real(rows[:, :1].expand(Dn // R, R - 1, F))
        ) and torch.equal(
            torch.view_as_real(torch.mul(X, k_full)),
            torch.view_as_real(torch.mul(X.view(Bn, Dn // R, R, F), k_g).view(Bn, Dn, F)),
        ):
            d.CTR["c_kf_group_rows"] += 1
            return k_g, R
    d.CTR["c_kf_full_rows"] += 1
    return k_full, 1


def mul_spectrum_(X, entry, Bn, Dn):
    k, R = entry
    if R > 1:
        Xg = X.view(Bn, Dn // R, R, X.shape[-1])
        torch.mul(Xg, k, out=Xg)
    else:
        torch.mul(X, k, out=X)


def drop_h(d: Deps, hkey) -> None:
    """Evict a layer's time-domain filter once its spectrum H is cached."""
    fkey = d.h_keys.pop(hkey, None)
    if fkey is not None and fkey in d.filter_cache:
        del d.filter_cache[fkey]
        d.CTR["c_h_dropped"] += 1


def parallel_iir_c(
    d: Deps,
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
    """Compute the HCL long convolution via FFT, reusing cached buffers."""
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
        drop_h(d, key)
    H = d.H_cache[key]
    Bn, Dn, Ln = x1.shape
    buf = d.io(Bn, Dn, fft_size, Ln, x1.device)
    d.launch(d.pad_kernel, d.grid(Bn, Dn, Ln))(
        x1, v, buf, Bn, Dn, Ln, x1.stride(0), x1.stride(1), x1.stride(2), buf.stride(0), buf.stride(1),
        BLOCK_D=32,
        BLOCK_L=128,
    )
    # Use the full r2c plan, as upstream's HCL does. X is the first n/2+1 bins of its output.
    X = d.cf.r2c_full(buf, d.full(Bn, Dn, fft_size, x1.device))
    Y = d.spec(Bn, Dn, fft_size, x1.device)
    torch.mul(X, H, out=Y)
    d.CTR["c_mul_packed"] += 1
    y = d.cf.c2r(Y, fft_size, buf)
    out = torch.empty((Bn, Dn, Ln), dtype=torch.bfloat16, device=x1.device)
    d.launch(d.hcl_epilogue, d.grid(Bn, Dn, Ln))(
        y, x1, v, x2, D, out, Bn, Dn, Ln, y.stride(0), y.stride(1), x1.stride(0), x1.stride(1), x1.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=32,
        BLOCK_L=128,
    )
    d.CTR["hcl_compact"] += 1
    return out.permute(0, 2, 1)


def parallel_fir_c(
    d: Deps,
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
    """Compute the HCM convolution via FFT, or fall back to `parallel_fir_v2`."""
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
        buf = d.io(Bn, Dn, fft_size, Ln, u.device)
        d.launch(d.pad_kernel, d.grid(Bn, Dn, Ln))(
            x1, v, buf, Bn, Dn, Ln, x1.stride(0), x1.stride(1), x1.stride(2), buf.stride(0), buf.stride(1),
            BLOCK_D=32,
            BLOCK_L=128,
        )
        # Use a one-sided r2c with the same layout as torch.fft.rfft's _fft_r2c.
        X = d.cf.r2c_half(buf, d.spec(Bn, Dn, fft_size, u.device))
        if key not in d.kf_cache:
            d.kf_cache[key] = hcm_spectrum(d, weight, groups, X, Bn, Dn, Ln, fft_size, u.device)
        mul_spectrum_(X, d.kf_cache[key], Bn, Dn)
        d.CTR["c_mul_inplace"] += 1
        y = d.cf.c2r(X, fft_size, buf)
        out = torch.empty((Bn, Dn, Ln), dtype=torch.bfloat16, device=u.device)
        d.launch(d.hcm_epilogue, d.grid(Bn, Dn, Ln))(
            y, x1, v, x2, bias, out, Bn, Dn, Ln, y.stride(0), y.stride(1), x1.stride(0), x1.stride(1), x1.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_D=32,
            BLOCK_L=128,
        )
        d.CTR["hcm_compact"] += 1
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


def compute_filter_c(d: Deps, self, L, device):
    """Return the layer's filter, or an empty placeholder once its spectrum H is cached."""
    key = (id(self), int(L), str(device))
    hkey = (self.layer_idx, int(L), str(device))
    if hkey in d.H_cache:
        if key in d.filter_cache:
            del d.filter_cache[key]
            d.CTR["c_h_dropped"] += 1
        d.CTR["c_h_placeholder"] += 1
        d.CTR["hcl_filter_cache_hit"] += 1
        ph = d.placeholder.get(str(device))
        if ph is None:
            ph = d.placeholder[str(device)] = torch.empty((1, 0, 0), dtype=torch.float32, device=device)
        return ph, torch.float32, None, None
    d.h_keys[hkey] = key
    return d.cached_compute_filter(self, L, device)


# These one-sided r2c plan parameters repeat the layout of torch.fft.rfft (_fft_r2c with
# onesided=True). compact_apply._CuFFTHalf reads them.
def r2c_half_plan_args(n: int, batch: int):
    """cufftXtMakePlanMany(plan, rank=1, n=[n], inembed=[n], istride=1, idist=n, CUDA_R_32F, onembed=[n/2+1], ostride=1, odist=n/2+1, CUDA_C_32F, batch, ws, CUDA_C_32F)."""
    return {
        "rank": 1,
        "n": [n],
        "inembed": [n],
        "istride": 1,
        "idist": n,
        "itype": "CUDA_R_32F",
        "onembed": [n // 2 + 1],
        "ostride": 1,
        "odist": n // 2 + 1,
        "otype": "CUDA_C_32F",
        "batch": batch,
        "exec": "CUDA_C_32F",
    }


def r2c_full_plan_args(n: int, batch: int):
    """Return the full r2c plan parameters.

    They repeat torch's _fft_r2c plan with onesided=False, which upstream's HCL layers use.
    """
    return {
        "rank": 1, "n": [n], "inembed": [n], "istride": 1, "idist": n, "itype": "CUDA_R_32F", "onembed": [n],
        "ostride": 1, "odist": n, "otype": "CUDA_C_32F", "batch": batch, "exec": "CUDA_C_32F",
    }


def c2r_plan_args(n: int, batch: int):
    """The c2r plan (torch _fft_c2r): inembed=[n], istride=1, idist=n/2+1, CUDA_C_32F ->
    onembed=[n], ostride=1, odist=n, CUDA_R_32F.
    """
    return {
        "rank": 1, "n": [n], "inembed": [n], "istride": 1, "idist": n // 2 + 1, "itype": "CUDA_C_32F", "onembed": [n],
        "ostride": 1, "odist": n, "otype": "CUDA_R_32F", "batch": batch, "exec": "CUDA_C_32F",
    }


REPLACED = ("hcl_fused_v2", "hcm_fused_v2", "e60_r2c_nofill", "e59_c2r_noclone")


def compact_expected(base: dict, n_hcl: int, n_hcm: int) -> dict:
    """Return the expected counters for each forward after the first."""
    c = dict(base)
    for k in REPLACED:
        assert k in c, k
        del c[k]
    c.update(
        {
            "hcl_compact": n_hcl,
            "hcm_compact": n_hcm,
            "c_r2c_full": n_hcl,
            "c_r2c_half": n_hcm,
            "c_c2r_alias": n_hcl + n_hcm,
            "c_mul_packed": n_hcl,
            "c_mul_inplace": n_hcm,
            "c_tail_zero": n_hcl + n_hcm,
            "c_h_placeholder": n_hcl,
        }
    )
    return c


def compact_fill(base_fill: dict, n_hcl: int, n_hcm: int) -> dict:
    c = dict(base_fill)
    for k in REPLACED:
        assert k in c, k
        del c[k]
    c.update(
        {
            "hcl_compact": n_hcl,
            "hcm_compact": n_hcm,
            "c_r2c_full": n_hcl,
            "c_r2c_half": n_hcm,
            "c_c2r_alias": n_hcl + n_hcm,
            "c_mul_packed": n_hcl,
            "c_mul_inplace": n_hcm,
        }
    )
    return c
