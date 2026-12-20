"""Triangle multiplication with the same math as TriangleMultiplication.forward.

Uses a channel-major layout to avoid the copies einsum makes.
"""

import torch
import torch.nn.functional as F
from .trunk import BF, CFG, F32, bfw, ln_bf16, ln_f32

__all__ = ["trimul_bmm"]


def _trimul_as_traced(mod, z, mask):
    """Compute triangle multiplication with upstream's einsum contractions."""
    zn = ln_bf16(z, mod.c, mod.layernorm_z_in.weight, mod.layernorm_z_in.bias)
    Wp, Wg = (bfw(layer.weight).split(2 * mod.d) for layer in (mod.merged_linear_p, mod.merged_linear_g))

    def direction(k, equation, keep):
        ab = F.linear(zn, Wp[k]).mul_(F.linear(zn, Wg[k]).sigmoid_()).masked_fill_(~keep[..., None], 0)
        return ln_f32(torch.einsum(equation, *ab.chunk(2, -1)).to(F32, memory_format=torch.contiguous_format), mod.d)

    x = direction(0, "...ikd,...jkd->...ijd", mask) + direction(1, "...kid,...kjd->...ijd", mask.transpose(1, 2))
    return F.linear(x.to(BF), bfw(mod.linear_z_out.weight)) * torch.sigmoid(F.linear(zn, Wg[2]))


def trimul_bmm(mod, z, mask):
    if CFG["as_traced"]:
        return _trimul_as_traced(mod, z, mask)
    B, N, _, C = z.shape
    D = mod.d
    zn = ln_bf16(z, C, mod.layernorm_z_in.weight, mod.layernorm_z_in.bias)
    zf = zn.reshape(B, N * N, C)
    Wp, Wg = bfw(mod.merged_linear_p.weight), bfw(mod.merged_linear_g.weight)
    pT = torch.matmul(Wp, zf.transpose(1, 2))  # [B, 4*D, N*N], channel-major
    gT = torch.sigmoid(torch.matmul(Wg[: 4 * D], zf.transpose(1, 2)))
    out_gate = torch.sigmoid(F.linear(zn, Wg[4 * D :]))
    abT = torch.mul(pT, gT).reshape(B, 4 * D, N, N)
    del pT, gT, zf, zn
    # Mask in place to avoid four [B, D, N, N] copies.
    abT[:, : 2 * D].masked_fill_(torch.bitwise_not(mask).reshape(B, 1, N, N), 0)
    abT[:, 2 * D :].masked_fill_(torch.bitwise_not(mask.transpose(1, 2)).reshape(B, 1, N, N), 0)
    a1, b1, a2, b2 = abT[:, 0 * D : 1 * D], abT[:, 1 * D : 2 * D], abT[:, 2 * D : 3 * D], abT[:, 3 * D : 4 * D]
    del abT
    x1 = torch.matmul(a1, b1.transpose(-1, -2))
    del a1, b1
    x2 = torch.matmul(a2.transpose(-1, -2), b2)
    del a2, b2
    x1 = x1.permute(0, 2, 3, 1).to(F32, memory_format=torch.contiguous_format)
    x2 = x2.permute(0, 2, 3, 1).to(F32, memory_format=torch.contiguous_format)
    x = torch.add(ln_f32(x1, D), ln_f32(x2, D))
    del x1, x2
    x = F.linear(x.to(BF), bfw(mod.linear_z_out.weight))
    return torch.mul(x, out_gate)
