"""Match ATen's reduce geometry for per-row partial sums in the bf16 RMSNorm kernel."""

CHUNK = 4096  # Handled row widths are multiples of this many elements.


def _last_pow2(n: int) -> int:
    return 1 << (max(int(n), 1).bit_length() - 1)


def aten_partials(rows: int, H: int):
    """Return ATen's per-row partial sum count, or None for cases not modeled here.

    Follows Reduce.cuh setReduceConfig (MAX_NUM_THREADS 512, warp 32, input_vec_size 4) for a
    contiguous bf16 input of shape (rows, H).
    """
    if H % 4 != 0 or H // 4 <= 128:
        return None
    dim0 = H // 4
    d0 = _last_pow2(dim0) if dim0 < 512 else 512
    d1 = _last_pow2(rows) if rows < 512 else 512
    bw = min(d0, 32)
    bh = min(d1, 512 // bw)
    bw = min(d0, 512 // bh)
    T = bw
    if -(-H // bw) >= min(16 * bh, 256):
        T = bw * bh
        # ATen may split a row across several CTAs here, which the Triton kernel does not reproduce.
        if -(-H // T) >= 256:
            return None
    if T < 32 or T > 512 or H % (4 * T) != 0:
        return None
    return T


def row_rule(rows: int, H: int):
    if rows < 1 or H % CHUNK != 0:
        return None
    return aten_partials(rows, H)
