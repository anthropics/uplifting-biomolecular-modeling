# Fused kernel for the AF3 atom-to-token aggregation, a masked mean of relu over each token's atoms,
# as in xfold nn/atom_cross_attention.py AtomCrossAttEncoder.forward.
#
# The kernel sums in a different order than upstream, so results can differ slightly.
import torch
import triton
import triton.language as tl


@triton.jit
def _token_mean_relu_kernel(X, IDX, W, INV, OUT, N, C, s_xs, s_xm, s_os, s_on, A: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    s = pid // N
    n = pid % N
    cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = cols < C
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    s64 = s.to(tl.int64)
    for a in range(A):
        w = tl.load(W + n * A + a)
        row = tl.load(IDX + n * A + a).to(tl.int64)
        x = tl.load(X + s64 * s_xs + row * s_xm + cols, mask=cm & (w != 0.0), other=0.0).to(tl.float32)
        acc += w * tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)  # Propagate NaN, as torch.relu does.
    inv = tl.load(INV + n)
    tl.store(OUT + s64 * s_os + n * s_on + cols, acc * inv, mask=cm)


def operands(gather_idxs, gather_mask, token_atoms_mask, eps=1e-10):
    """Precompute atom weights, inverse atom counts and gather indices for `token_mean_relu`."""
    m = token_atoms_mask.to(torch.float32)
    w = (m * gather_mask.to(torch.float32)).contiguous()
    inv = (1.0 / torch.clamp(m.sum(dim=-1), min=eps)).contiguous()
    idx = gather_idxs.contiguous()
    assert w.shape == idx.shape and w.dim() == 2, (w.shape, idx.shape)
    return {"agg_w": w, "agg_inv": inv, "agg_idx": idx}


def token_mean_relu(x, idx, w, inv, out=None, BLOCK_C=256, num_warps=2):
    """Pool atom activations [S, M, C] into fp32 token activations [S, N, C]."""
    S, M, C = x.shape
    N, A = w.shape
    assert x.stride(-1) == 1 and idx.shape == (N, A) and inv.shape == (N,), (x.shape, x.stride(), idx.shape, inv.shape)
    assert (
        w.dtype == torch.float32
        and inv.dtype == torch.float32
        and w.is_contiguous()
        and idx.is_contiguous()
        and inv.is_contiguous()
    )
    if out is None:
        out = torch.empty((S, N, C), device=x.device, dtype=torch.float32)
    assert out.shape == (S, N, C) and out.stride(-1) == 1
    grid = (S * N, triton.cdiv(C, BLOCK_C))
    _token_mean_relu_kernel[grid](
        x, idx, w, inv, out, N, C, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
        A=A,
        BLOCK_C=BLOCK_C,
        num_warps=num_warps,
    )
    return out


def reference(x, idx, gather_mask, token_atoms_mask, eps=1e-10):
    """Compute `token_mean_relu` with upstream's torch operations."""
    S, M, C = x.shape
    N, A = idx.shape
    g = x[:, idx.reshape(-1).long(), :].reshape(S, N, A, C) * gather_mask.reshape(1, N, A, 1).to(x.dtype)
    m = token_atoms_mask.reshape(1, N, A, 1).to(torch.float32)
    return torch.sum(m * torch.relu(g), dim=-2) / torch.clamp(torch.sum(m, dim=-2), min=eps)


def warmup(C, A=24, device="cuda"):
    N, S, M = 4, 2, 3 * 32
    idx = torch.randint(0, M, (N, A), device=device)
    w = torch.ones((N, A), device=device)
    inv = torch.full((N,), 1.0 / A, device=device)
    for dt in (torch.bfloat16, torch.float32):
        token_mean_relu(torch.zeros((S, M, C), device=device, dtype=dt), idx, w, inv)
    torch.cuda.synchronize()
