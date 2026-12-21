# Copyright Generate Biomedicines, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# From Caliby's chroma/layers/complexity.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): adds a Triton
# kernel for the low-complexity penalty.

"""Layers for computing sequence complexities.
"""

import numpy as np
import torch
import torch.nn.functional as F

from chroma.constants import AA20
from chroma.layers.graph import collect_neighbors


def compositions(S: torch.Tensor, C: torch.LongTensor, w: int = 30):
    """Compute local compositions per residue.

    Args:
        S (torch.Tensor): Sequence tensor with shape `(num_batch, num_residues)`
            (long) or `(num_batch, num_residues, num_alphabet)` (float).
        C (torch.LongTensor): Chain map with shape `(num_batch, num_residues)`.
        w (int, optional): Window size.

    Returns:
        P (torch.Tensor): Local compositions with shape
            `(num_batch, num_residues - w + 1, num_alphabet)`.
        N (torch.Tensor): Local counts with shape
            `(num_batch, num_residues - w + 1, num_alphabet)`.
        mask_P (torch.Tensor): Mask with shape
            `(num_batch, num_residues - w + 1)`.
    """
    device = S.device
    Q = len(AA20)
    mask_i = (C > 0).float()
    if len(S.shape) == 2:
        S = F.one_hot(S, Q)

    # Build neighborhoods and masks
    S_onehot = mask_i[..., None] * S
    kx = torch.arange(w, device=S.device) - w // 2
    edge_idx = (
        torch.arange(S.shape[1], device=S.device)[None, :, None] + kx[None, None, :]
    )
    edge_idx = edge_idx.expand(S.shape[0], -1, -1)
    mask_ij = (edge_idx > 0) & (edge_idx < S.shape[1])
    edge_idx = edge_idx.clamp(min=0, max=S.shape[1] - 1)
    C_i = C[..., None]
    C_j = collect_neighbors(C_i, edge_idx)[..., 0]
    mask_ij = (mask_ij & C_j.eq(C_i) & (C_i > 0) & (C_j > 0)).float()

    # Sum neighborhood composition
    S_j = mask_ij[..., None] * collect_neighbors(S_onehot, edge_idx)
    N = S_j.sum(2)

    num_N = N.sum(-1, keepdims=True)
    P = N / (num_N + 1e-5)
    mask_i = ((num_N[..., 0] > 0) & (C > 0)).float()
    mask_ij = mask_i[..., None] * mask_ij
    return P, N, edge_idx, mask_i, mask_ij


# KIT: modified region (2026-08-23), which adds fused exact LCP entropy rows.
# With CALIBY_X_LCP=1, the differentiable naive-entropy path on CUDA fp32, for alphabets of 2 to 63
# symbols, runs one Triton kernel that follows the identical fp32 op sequence of upstream's code.
# The match is claimed only for alphabet size Q <= 32.
# The kernel computes N_ij = (D[..., None, :] + eye).clamp(min=0), P = N_ij / (N_ij.sum(-1) + eps)
# and H_ij = -(P * log(P + eps)).sum(-1) with D = N_neighbors - S[:, :, None, :] using IEEE
# fadd/fmul/fdiv (fp fusion disabled), libdevice logf (bit-identical to torch.log over all positive
# fp32) and the exact reduction tree of ATen's last-dim fp32 sum for a length-Q row (Reduce.cuh,
# torch 2.6: block_width = min(last_pow2(Q), 32) lanes; lane t holds ((0+x_t)+(0+x_{t+L}))+0+0; then
# shfl_down offsets 1,2,4, and so on).
import os as _x_os
from caliby_opt.bg_writers import FORKING as _X_FORKING
from opt_core.oom import is_oom

_X_LCP_DISABLED_REASON = None  # Reason the kernel is unavailable, or None if it is usable.


try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice as _ld
    except Exception:
        from triton.language.extra.cuda import libdevice as _ld

    @triton.jit
    def _x_tree(x_lo, x_hi):
        z = tl.zeros_like(x_lo)
        p = ((z + x_lo) + (z + x_hi)) + z
        p = p + z
        a, b = tl.split(tl.reshape(p, [p.shape[0], p.shape[1] // 2, 2]))
        s = a + b
        if s.shape[1] >= 2:
            a, b = tl.split(tl.reshape(s, [s.shape[0], s.shape[1] // 2, 2]))
            s = a + b
        if s.shape[1] >= 2:
            a, b = tl.split(tl.reshape(s, [s.shape[0], s.shape[1] // 2, 2]))
            s = a + b
        if s.shape[1] >= 2:
            a, b = tl.split(tl.reshape(s, [s.shape[0], s.shape[1] // 2, 2]))
            s = a + b
        if s.shape[1] >= 2:
            a, b = tl.split(tl.reshape(s, [s.shape[0], s.shape[1] // 2, 2]))
            s = a + b
        return tl.reshape(s, [p.shape[0]])

    @triton.jit
    def _x_lcp_rows_kernel(D_ptr, H_ptr, R, eps, Q: tl.constexpr, L: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        rm = rows < R
        cols_lo = tl.arange(0, L)
        cols_hi = L + tl.arange(0, L)
        m_lo = rm[:, None] & (cols_lo[None, :] < Q)
        m_hi = rm[:, None] & (cols_hi[None, :] < Q)
        d_lo = tl.load(D_ptr + rows[:, None] * Q + cols_lo[None, :], mask=m_lo, other=0.0)
        d_hi = tl.load(D_ptr + rows[:, None] * Q + cols_hi[None, :], mask=m_hi, other=0.0)
        zpad = tl.zeros_like(d_hi)
        for a in tl.static_range(Q):
            e_lo = (cols_lo[None, :] == a).to(tl.float32)
            e_hi = (cols_hi[None, :] == a).to(tl.float32)
            v_lo = d_lo + e_lo
            v_hi = d_hi + e_hi
            v_lo = tl.where(v_lo < 0.0, 0.0, v_lo)
            v_hi = tl.where(v_hi < 0.0, 0.0, v_hi)
            v_hi = tl.where(cols_hi[None, :] < Q, v_hi, zpad)
            n_tot = _x_tree(v_lo, v_hi)
            den = n_tot + eps
            p_lo = tl.div_rn(v_lo, den[:, None])
            p_hi = tl.div_rn(v_hi, den[:, None])
            q_lo = p_lo * _ld.log(p_lo + eps)
            q_hi = p_hi * _ld.log(p_hi + eps)
            # Pad with the identity value +0.0 (the `ident` of ATen's sum).
            q_hi = tl.where(cols_hi[None, :] < Q, q_hi, zpad)
            hs = _x_tree(q_lo, q_hi)
            # Negate by flipping the sign bit, as ATen does, so +0.0 gives -0.0.
            h = (hs.to(tl.int32, bitcast=True) ^ (-2147483648)).to(tl.float32, bitcast=True)
            tl.store(H_ptr + rows * Q + a, h, mask=rm)
except Exception as _exc:  # pragma: no cover
    _X_LCP_DISABLED_REASON = repr(_exc)


def _x_lcp_level() -> int:
    try:
        return int(_x_os.environ.get("CALIBY_X_LCP", "0"))
    except ValueError:
        return 0


# Launch geometry (rows per program, num_warps). It does not change the result bits.
_X_LCP_GEOMETRY = (8, 2)


def _x_fused_entropy_rows(D: torch.Tensor, eps: float = 1e-11) -> torch.Tensor:
    """Return the entropy of (D[..., None, :] + eye).clamp(min=0) over the last dim.

    Bitwise equal to estimate_entropy(method="naive") for Q <= 32 columns. D must be fp32 with 2 to
    63 columns, which is not checked here.
    """
    Q = D.shape[-1]
    L = 1
    while L * 2 <= Q:
        L *= 2
    L = min(L, 32)
    Dc = D.contiguous()
    R = Dc.numel() // Q
    H = torch.empty_like(Dc)
    BLOCK, warps = _X_LCP_GEOMETRY
    grid = ((R + BLOCK - 1) // BLOCK,)
    # A worker that another thread forked now would keep the pipes of Triton's compilers open.
    with _X_FORKING, torch.cuda.device_of(D):  # Triton launches on the current device
        _x_lcp_rows_kernel[grid](Dc, H, R, float(np.float32(eps)), Q=Q, L=L, BLOCK=BLOCK, num_warps=warps, enable_fp_fusion=False)
    return H


def _x_lcp_usable(S: torch.Tensor, method: str) -> bool:
    """Return True if the fused kernel applies."""
    if _x_lcp_level() < 1 or method != "naive" or not S.is_cuda or S.dtype != torch.float32:
        return False
    from caliby_opt import script_patches

    # The kernel would bypass patches to torch or estimate_entropy.
    if not script_patches.is_shipped(estimate_entropy) or script_patches.calls_a_torch_patch(__name__):
        script_patches.gated("CALIBY_X_LCP", "own_entropy")
        return False
    Q = S.shape[-1]
    L = 1
    while L * 2 <= Q:
        L *= 2
    if not (2 <= L <= 32 and Q <= 2 * L):
        return False
    return True


def _x_entropy_rows(D: torch.Tensor) -> torch.Tensor:
    """Compute entropies with the Triton kernel, or upstream's code if it is unavailable."""
    global _X_LCP_DISABLED_REASON
    if _X_LCP_DISABLED_REASON is None:
        try:
            return _x_fused_entropy_rows(D)
        except Exception as exc:
            if is_oom(exc):
                raise
            _X_LCP_DISABLED_REASON = repr(exc)
    from caliby_opt import report

    report.lose(f"Triton couldn't build or launch its kernel. It needs a C compiler and a writable cache. The error was {_X_LCP_DISABLED_REASON}", "CALIBY_X_LCP")
    # Process in chunks, since many sequences may be sampled at once.
    eye = torch.eye(D.shape[-1], device=D.device)
    return torch.cat([estimate_entropy((part[..., None, :] + eye).clamp(min=0), method="naive") for part in D.flatten(0, 1).split(256)]).view_as(D)


def complexity_lcp(
    S: torch.LongTensor,
    C: torch.LongTensor,
    w: int = 30,
    entropy_min: float = 2.32,
    method: str = "naive",
    differentiable=True,
    eps: float = 1e-5,
    min_coverage=0.9,
    # entropy_min: float = 2.52,
    # method = "chao-shen"
) -> torch.Tensor:
    """Compute the Local Composition Perplexity metric.

    Args:
        S (torch.Tensor): Sequence tensor with shape `(num_batch, num_residues)`
            (index tensor) or `(num_batch, num_residues, num_alphabet)`.
        C (torch.LongTensor): Chain map with shape `(num_batch, num_residues)`.
        w (int): Window size.
        grad_pseudocount (float): Pseudocount for stabilizing entropy gradients
            on backwards pass.
        eps (float): Small number for numerical stability in division and logarithms.

    Returns:
        U (torch.Tensor): Complexities with shape `(num_batch)`.
    """

    # adjust window size based on sequence length
    if S.shape[1] < w:
        w = S.shape[1]

    P, N, edge_idx, mask_i, mask_ij = compositions(S, C, w)

    # Only count windows with `min_coverage`
    min_N = int(min_coverage * w)
    mask_coverage = N.sum(-1) > int(min_coverage * w)

    H = estimate_entropy(N, method=method)
    U = mask_coverage * (torch.exp(H) - np.exp(entropy_min)).clamp(max=0).square()

    # Compute entropy as a function of perturbed counts
    if differentiable and len(S.shape) == 3:
        # Compute how a mutation changes entropy for each neighbor
        N_neighbors = collect_neighbors(N, edge_idx)
        mask_coverage_j = collect_neighbors(mask_coverage[..., None], edge_idx)
        if _x_lcp_usable(S, method):
            # Compute H_ij without materializing the large N_ij tensor (KIT). The input D
            # is the same as in upstream's expression below.
            H_ij = _x_entropy_rows((N_neighbors - S[:, :, None, :]).detach())
        else:
            N_ij = (N_neighbors - S[:, :, None, :])[..., None, :] + torch.eye(
                N.shape[-1], device=N.device
            )[None, None, None, ...]
            N_ij = N_ij.clamp(min=0)
            H_ij = estimate_entropy(N_ij, method=method)
        U_ij = (torch.exp(H_ij) - np.exp(entropy_min)).clamp(max=0).square()
        U_ij = mask_ij[..., None] * mask_coverage_j * U_ij
        U_differentiable = (U_ij.detach() * S[:, :, None, :]).sum([-1, -2])
        U = U.detach() + U_differentiable - U_differentiable.detach()

    U = (mask_i * U).sum(1)
    return U


def complexity_scores_lcp_t(
    t,
    S: torch.LongTensor,
    C: torch.LongTensor,
    idx: torch.LongTensor,
    edge_idx_t: torch.LongTensor,
    mask_ij_t: torch.Tensor,
    w: int = 30,
    entropy_min: float = 2.515,
    eps: float = 1e-5,
    method: str = "chao-shen",
) -> torch.Tensor:
    """Compute local LCP scores for autoregressive decoding."""
    Q = len(AA20)
    O = F.one_hot(S, Q)
    O_j = collect_neighbors(O, edge_idx_t)
    idx_i = idx[:, t, None]
    C_i = C[:, t, None]
    idx_j = collect_neighbors(idx[..., None], edge_idx_t)[..., 0]
    C_j = collect_neighbors(C[..., None], edge_idx_t)[..., 0]

    # Sum valid neighbor counts
    is_near = (idx_i - idx_j).abs() <= w / 2
    same_chain = C_i == C_j
    valid_ij_t = (is_near * same_chain * (mask_ij_t > 0)).float()[..., None]
    N_k = (valid_ij_t * O_j).sum(-2)

    # Compute counts under all possible extensions
    N_k = N_k[:, :, None, :] + torch.eye(Q, device=N_k.device)[None, None, ...]

    H = estimate_entropy(N_k, method=method)
    U = -(torch.exp(H) - np.exp(entropy_min)).clamp(max=0).square()
    return U


def estimate_entropy(
    N: torch.Tensor, method: str = "chao-shen", eps: float = 1e-11
) -> torch.Tensor:
    """Estimate entropy from counts.

        See Chao, A., & Shen, T. J. (2003) for more details.

    Args:
        N (torch.Tensor): Tensor of counts with shape `(..., num_bins)`.

    Returns:
        H (torch.Tensor): Estimated entropy with shape `(...)`.
    """
    N = N.float()
    N_total = N.sum(-1, keepdims=True)
    P = N / (N_total + eps)

    if method == "chao-shen":
        # Estimate coverage and adjusted frequencies
        singletons = N.long().eq(1).sum(-1, keepdims=True).float()
        C = 1.0 - singletons / (N_total + eps)
        P_adjust = C * P
        P_inclusion = (1.0 - (1.0 - P_adjust) ** N_total).clamp(min=eps)
        H = -(P_adjust * torch.log(P_adjust.clamp(min=eps)) / P_inclusion).sum(-1)
    elif method == "miller-maddow":
        bins = (N > 0).float().sum(-1)
        bias = (bins - 1) / (2 * N_total[..., 0] + eps)
        H = -(P * torch.log(P + eps)).sum(-1) + bias
    elif method == "laplace":
        N = N.float() + 1 / N.shape[-1]
        N_total = N.sum(-1, keepdims=True)
        P = N / (N_total + eps)
        H = -(P * torch.log(P)).sum(-1)
    else:
        H = -(P * torch.log(P + eps)).sum(-1)
    return H
