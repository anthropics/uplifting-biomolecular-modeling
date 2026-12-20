"""Shape rules for vortex FFT convolutions."""


def fft_sizes(L: int) -> tuple:
    n = 2 * int(L)
    return n, n // 2 + 1


def shared_floats(B: int, D: int, L: int) -> int:
    """Return the number of floats in one buffer shared by the spectrum and inverse FFT."""
    n, F = fft_sizes(L)
    spec, out = int(B) * int(D) * F * 2, int(B) * int(D) * n
    assert spec >= out, (spec, out)
    return spec


def resident_shape_bytes(B: int, D: int, L: int) -> dict:
    n, F = fft_sizes(L)
    return {
        "pad_fp32": B * D * n * 4,
        "spectrum_then_output_fp32": shared_floats(B, D, L) * 4,
        "product_complex64": B * D * F * 8,
    }


def spectrum_bytes(D: int, L: int) -> int:
    return int(D) * (int(L) + 1) * 8


def is_hcm_fft_call(
    *,
    fir_length: int,
    gate: bool,
    dim_last: bool,
    has_inference_params: bool,
    has_padding_mask: bool,
    has_bias: bool,
    fir_is_conv1d: bool,
    column_split_hyena: bool,
    use_hcm_kernel: bool,
    hcm_bound: bool,
) -> bool:
    return (
        fir_length >= 128
        and gate
        and not dim_last
        and not has_inference_params
        and not has_padding_mask
        and has_bias
        and fir_is_conv1d
        and not column_split_hyena
        and use_hcm_kernel
        and hcm_bound
    )


SPECTRA_BUDGET = (1, 7)  # Max share of GPU memory for filter spectra cached by kfft.py.


def spectra_budget_bytes(total_memory: int) -> int:
    return int(total_memory) * SPECTRA_BUDGET[0] // SPECTRA_BUDGET[1]


def fits_budget(resident_bytes: int, new_bytes: int, total_memory: int) -> bool:
    return int(resident_bytes) + int(new_bytes) <= spectra_budget_bytes(total_memory)


def group_rows(D: int, groups) -> int:
    g = int(groups) if groups else 0
    return int(D) // g if g > 0 and int(D) % g == 0 and g < int(D) else 1


def filter_tiles(D: int, tile: int) -> list:
    D, tile = int(D), int(tile)
    assert D > 0 and tile > 0, (D, tile)
    return [(d0, min(D, d0 + tile)) for d0 in range(0, D, tile)]


def out_view_floats(B: int, D: int, L: int) -> tuple:
    n, _ = fft_sizes(L)
    return int(B) * int(D) * n, int(B) * int(D) * n * 2
