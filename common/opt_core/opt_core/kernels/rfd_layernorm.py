"""Replace F.layer_norm with a Triton row kernel for some fp32 CUDA inputs.

Results can differ from torch in the last bit, which can change RFdiffusion samples.
"""

import os
import torch
from opt_core.oom import is_oom
from opt_core.kernels import safe_settings as _safe
import torch.nn.functional as F

_state = dict(applied=False, n_triton=0, n_fallback=0, reason='')
_orig_layer_norm = F.layer_norm

# Settings per compute capability. Inputs smaller than `min_numel` stay on torch. `warps` holds (max
# BLOCK, num_warps) pairs.
_SETTINGS = {'min_numel': 1 << 18, 'warps': ((64, 1), (128, 2), (512, 4), (1024, 8))}
_SETTINGS_BY_CC = {
    '8.0|*': {'min_numel': 1 << 18, 'warps': ((64, 1), (128, 2), (512, 4), (1024, 8))},
}
_MIN_NUMEL = None  # Overrides the GPU's `min_numel` when set. 0 disables the check.
_resolved = {}

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _ln_fwd_kernel(X, Y, W, B, stride_x, N, eps, BLOCK: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)  # int64 so row offsets can't overflow.
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        y = xc * rstd
        if HAS_W:
            w = tl.load(W + cols, mask=mask, other=0.0)
            y = y * w
        if HAS_B:
            b = tl.load(B + cols, mask=mask, other=0.0)
            y = y + b
        tl.store(Y + row * N + cols, y, mask=mask)

    HAVE_TRITON = True
except Exception as e:  # pragma: no cover
    HAVE_TRITON = False
    _state['reason'] = f'triton unavailable: {e}'


_compiled = {}  # Compiled kernels keyed by specialization, for low-overhead launches.
_fast = dict(ok=None)


def _launch(x2, y, w, b, stride, N, eps, M, BLOCK, HAS_W, HAS_B, nw):
    if _fast['ok'] is not False:
        key = (
            BLOCK, HAS_W, HAS_B, nw, N % 16 == 0, stride % 16 == 0, N == 1, stride == 1,
            x2.data_ptr() % 16 == 0, y.data_ptr() % 16 == 0, w.data_ptr() % 16 == 0, b.data_ptr() % 16 == 0,
        )
        try:
            ck = _compiled.get(key)
            if ck is None:
                ck = _ln_fwd_kernel.warmup(
                    x2, y, w, b, stride, N, eps, BLOCK=BLOCK, HAS_W=HAS_W, HAS_B=HAS_B, num_warps=nw, grid=(1,)
                )
                _compiled[key] = ck
            ck[(M, 1, 1)](x2, y, w, b, stride, N, eps)
            if _fast['ok'] is None:
                # Check the fast launch path once against the regular JIT launch.
                y_chk = torch.empty_like(y)
                _ln_fwd_kernel[(M,)](x2, y_chk, w, b, stride, N, eps, BLOCK=BLOCK, HAS_W=HAS_W, HAS_B=HAS_B, num_warps=nw)
                torch.cuda.synchronize()
                _fast['ok'] = bool(torch.equal(y, y_chk))
                if not _fast['ok']:
                    _state['reason'] = 'fast launch path disabled: results differ from the JIT path'
                    y.copy_(y_chk)
            return
        except Exception as e:  # Fall back to the regular launch on Triton API differences.
            if is_oom(e):
                raise
            _fast['ok'] = False
            _state['reason'] = f'fast launch unavailable: {type(e).__name__}: {str(e)[:120]}'
    _ln_fwd_kernel[(M,)](x2, y, w, b, stride, N, eps, BLOCK=BLOCK, HAS_W=HAS_W, HAS_B=HAS_B, num_warps=nw)


def settings_for(device=None):
    return _safe.row_for_device(_SETTINGS_BY_CC, device, _SETTINGS, cache=_resolved)


def min_numel(device=None):
    return int(_MIN_NUMEL) if _MIN_NUMEL is not None else int(settings_for(device)['min_numel'])


def num_warps(BLOCK, device=None):
    return int(_safe.pick_by_block(settings_for(device)['warps'], BLOCK))


def _rows_view(x, N):
    if x.is_contiguous():
        return x.view(-1, N), N
    if x.stride(-1) == 1 and x.dim() == 2:
        return x, x.stride(0)
    xc = x.contiguous()
    return xc.view(-1, N), N


def triton_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    if (
        (not HAVE_TRITON)
        or (not input.is_cuda)
        or input.dtype != torch.float32
        or len(normalized_shape) != 1
        or not (8 <= int(normalized_shape[0]) <= 1024)
        or (torch.is_grad_enabled() and input.requires_grad)
        or input.numel() < min_numel(input.device)
    ):
        _state['n_fallback'] += 1
        return _orig_layer_norm(input, normalized_shape, weight, bias, eps)
    N = int(normalized_shape[0])
    x2, stride = _rows_view(input, N)
    M = x2.shape[0]
    y = torch.empty((M, N), device=input.device, dtype=input.dtype)
    BLOCK = triton.next_power_of_2(N)
    nw = num_warps(BLOCK, input.device)
    w = weight if weight is not None else y
    b = bias if bias is not None else y
    _launch(x2, y, w, b, stride, N, eps, M, BLOCK, weight is not None, bias is not None, nw)
    _state['n_triton'] += 1
    return y.view(input.shape)


def apply():
    if os.environ.get('RFD_TRITON_LN', '1') == '0':
        _state['reason'] = 'disabled by RFD_TRITON_LN=0'
        return False
    if not HAVE_TRITON:
        return False
    if _state['applied']:
        return True
    F.layer_norm = triton_layer_norm
    torch.nn.functional.layer_norm = triton_layer_norm
    _state['applied'] = True
    print(
        'rfd_layernorm: K2 optimization enabled (Triton LayerNorm for CUDA fp32 inputs). Results are not bitwise '
        'identical to the original code.',
        flush=True,
    )
    return True


def unapply():
    F.layer_norm = _orig_layer_norm
    torch.nn.functional.layer_norm = _orig_layer_norm
    _state['applied'] = False


def stats():
    return dict(_state, fast_launch=_fast['ok'], n_compiled=len(_compiled))


def selftest(device='cuda'):
    rows = []
    g = torch.Generator(device=device).manual_seed(0)
    for M, N, contig in [
        (38025, 128, True), (38025, 128, False), (37830, 32, True), (38025, 64, True), (195, 256, True), (195, 8, True),
        (84681, 128, True), (84681, 32, True),
    ]:
        if contig:
            x = torch.randn(M, N, device=device, generator=g) * 3 + 0.5
        else:
            x = (torch.randn(N, M, device=device, generator=g) * 3 + 0.5).t()
        w = torch.randn(N, device=device, generator=g)
        b = torch.randn(N, device=device, generator=g)
        ref64 = _orig_layer_norm(x.double(), (N,), w.double(), b.double(), 1e-5)
        y0 = _orig_layer_norm(x, (N,), w, b, 1e-5)
        y1 = triton_layer_norm(x, (N,), w, b, 1e-5)
        y2 = triton_layer_norm(x, (N,), w, b, 1e-5)
        rows.append(
            dict(
                M=M,
                N=N,
                contig=contig,
                bitwise_vs_torch=bool(torch.equal(y0, y1)),
                maxdiff_vs_torch=float((y0 - y1).abs().max()),
                torch_err_fp64=float((y0.double() - ref64).abs().max()),
                triton_err_fp64=float((y1.double() - ref64).abs().max()),
                run_to_run_bitwise=bool(torch.equal(y1, y2)),
            )
        )
    return rows
