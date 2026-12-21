# Triton kernels for the radial MLPs in RFdiffusion's SE(3) layers, in fp32 without TF32.
#
# radial_trunk_kernel fuses the first two layers of all four radial MLPs. radial_conv_kernel fuses
# the last layer with the per-edge contraction.
#
# Reductions run in a different order, so outputs are not bit-identical to upstream.
import torch
import triton
import triton.language as tl

from . import geometry


def _dot_kwargs():
    # Triton 3.0+ takes input_precision, older versions take allow_tf32.
    import inspect

    try:
        sig = inspect.signature(tl.dot)
        if "input_precision" in sig.parameters:
            return dict(mode=1)
    except (ValueError, TypeError):
        pass
    return dict(mode=0)


_DOT_MODE = _dot_kwargs()["mode"]


@triton.jit
def _dot_ieee(a, b, MODE: tl.constexpr):
    if MODE == 1:
        return tl.dot(a, b, input_precision="ieee")
    else:
        return tl.dot(a, b, allow_tf32=False)


@triton.jit
def _ln_relu(h, gamma, beta, N: tl.constexpr, EPS: tl.constexpr):
    # LayerNorm over axis 1 as in torch.nn.LayerNorm, then ReLU.
    mean = tl.sum(h, axis=1) / N
    hc = h - mean[:, None]
    var = tl.sum(hc * hc, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + EPS)
    y = hc * rstd[:, None] * gamma[None, :] + beta[None, :]
    return tl.where(y <= 0.0, 0.0, y)  # Propagates NaN like torch.relu.


@triton.jit
def radial_trunk_kernel(
    inv_ptr, w1_ptr, b1_ptr, g1_ptr, be1_ptr, w2_ptr, b2_ptr, g2_ptr, be2_ptr, hid_ptr,
    E,
    D_IN: tl.constexpr,
    DP: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    e_off = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_off < E
    e_row = e_off.to(tl.int64)  # 64-bit offsets, since E * row width can exceed 2**31.
    dcol = tl.arange(0, DP)
    hcol = tl.arange(0, H)
    x = tl.load(
        inv_ptr + e_row[:, None] * D_IN + dcol[None, :], mask=e_mask[:, None] & (dcol[None, :] < D_IN), other=0.0
    )
    for g in range(G):
        w1t = tl.load(
            w1_ptr + g * H * D_IN + hcol[None, :] * D_IN + dcol[:, None], mask=(dcol[:, None] < D_IN), other=0.0
        )
        h1 = _dot_ieee(x, w1t, MODE)
        b1 = tl.load(b1_ptr + g * H + hcol)
        ga1 = tl.load(g1_ptr + g * H + hcol)
        bt1 = tl.load(be1_ptr + g * H + hcol)
        h1 = _ln_relu(h1 + b1[None, :], ga1, bt1, H, EPS)
        w2t = tl.load(w2_ptr + g * H * H + hcol[None, :] * H + hcol[:, None])
        h2 = _dot_ieee(h1, w2t, MODE)
        b2 = tl.load(b2_ptr + g * H + hcol)
        ga2 = tl.load(g2_ptr + g * H + hcol)
        bt2 = tl.load(be2_ptr + g * H + hcol)
        h2 = _ln_relu(h2 + b2[None, :], ga2, bt2, H, EPS)
        tl.store(hid_ptr + (e_row[:, None] + g * E) * H + hcol[None, :], h2, mask=e_mask[:, None])


@triton.jit
def radial_conv_kernel(
    hid_ptr,
    w3_ptr,
    tmp_ptr,
    out_ptr,
    E,
    H: tl.constexpr,
    CO: tl.constexpr,
    J: tl.constexpr,
    JP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_E: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = tl.program_id(0)
    e_off = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_off < E
    e_row = e_off.to(tl.int64)  # 64-bit offsets, as in radial_trunk_kernel.
    hcol = tl.arange(0, H)
    jcol = tl.arange(0, JP)
    kcol = tl.arange(0, KP)
    hid = tl.load(hid_ptr + e_row[:, None] * H + hcol[None, :], mask=e_mask[:, None], other=0.0)
    t = tl.load(
        tmp_ptr + e_row[:, None, None] * (J * K) + jcol[None, :, None] * K + kcol[None, None, :],
        mask=e_mask[:, None, None] & (jcol[None, :, None] < J) & (kcol[None, None, :] < K),
        other=0.0,
    )
    for co in range(CO):
        w = tl.load(w3_ptr + (co * J + jcol[None, :]) * H + hcol[:, None], mask=(jcol[None, :] < J), other=0.0)
        r = _dot_ieee(hid, w, MODE)
        o = tl.sum(r[:, :, None] * t, axis=1)
        tl.store(
            out_ptr + e_row[:, None] * (CO * K) + co * K + kcol[None, :], o, mask=e_mask[:, None] & (kcol[None, :] < K)
        )


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


_CC = {}


def _cc(device):
    i = device.index if device.index is not None else torch.cuda.current_device()
    if i not in _CC:
        _CC[i] = geometry.capability_key(torch.cuda.get_device_capability(i))
    return _CC[i]


def radial_trunk(inv, W1, B1, G1, BE1, W2, B2, G2, BE2, eps=1e-5, BLOCK_E=None, num_warps=geometry.NUM_WARPS):
    """Run the first two layers of G radial MLPs, returning [G, E, H].

    Inputs must be contiguous fp32 tensors, and this function does not check that.
    """
    E, D_IN = inv.shape
    G, H, _ = W1.shape
    hid = torch.empty((G, E, H), device=inv.device, dtype=torch.float32)
    DP = max(16, _next_pow2(D_IN))
    if BLOCK_E is None:
        BLOCK_E = geometry.trunk_block_e(_cc(inv.device))
    grid = (triton.cdiv(E, BLOCK_E),)
    radial_trunk_kernel[grid](
        inv, W1, B1, G1, BE1, W2, B2, G2, BE2, hid, E,
        D_IN=D_IN,
        DP=DP,
        H=H,
        G=G,
        EPS=eps,
        BLOCK_E=BLOCK_E,
        MODE=_DOT_MODE,
        num_warps=num_warps,
    )
    return hid


def radial_conv(hid, w3, tmp, CO, J, K, BLOCK_E=None, num_warps=geometry.NUM_WARPS):
    """Apply the last radial layer and contract with tmp, returning [E, CO, K]."""
    E, H = hid.shape
    assert w3.shape == (CO * J, H) and tuple(tmp.shape) == (E, J, K), (tuple(w3.shape), tuple(tmp.shape), CO, J, K)
    assert hid.is_contiguous() and tmp.is_contiguous() and w3.is_contiguous()
    out = torch.empty((E, CO, K), device=hid.device, dtype=torch.float32)
    JP = max(16, _next_pow2(J))
    KP = _next_pow2(K)
    if BLOCK_E is None:
        BLOCK_E = geometry.conv_block_e(_cc(hid.device), JP * KP)
    grid = (triton.cdiv(E, BLOCK_E),)
    radial_conv_kernel[grid](
        hid, w3, tmp, out, E, H=H, CO=CO, J=J, JP=JP, K=K, KP=KP, BLOCK_E=BLOCK_E, MODE=_DOT_MODE, num_warps=num_warps
    )
    return out
