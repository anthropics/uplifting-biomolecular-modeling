"""Column cross-attention with K and V built in the layout its matmuls read (mode `exact`).

GPNStarColCrossAttention.forward passes per-head views of K and V to the math SDPA backend. That
backend follows ATen's attention.cpp, _scaled_dot_product_attention_math, with s a double, applied
as a float scalar:

    s = sqrt(scale)
    q = query * s
    attn = matmul(q, key.transpose(-2, -1) * s)
    attn += attn_mask
    attn = _safe_softmax(attn, -1)
    out = matmul(attn, value)

In that code, at::matmul folds the (B, L, A) batch dimensions of its 5-D operands with
expand().reshape(-1, ., .). For the transpose_for_scores views of K and V, that reshape cannot be a
view. Each layer therefore copies the scaled K^T and V into contiguous tensors before cuBLAS reads
each operand exactly once (a batched gemv for q @ K^T with one query row, a batched gemv/bmm for
attn @ V).

This module avoids those copies by changing how the operands are built. Apart from context_fused, it
runs the same torch operations with the same scalars, in the same order, on operands that are BUILT
in their final layout straight from the distinct clade rows of the unified / de-duplicated K/V GEMM
(which this lever requires): the distinct key rows are multiplied by s BEFORE the gather (an
elementwise multiply by the same float scalar gives the same bits wherever the element sits, so
scaling then gathering == gathering then scaling, bit for bit) and gathered directly into a
contiguous (B, L, A, D, C) tensor; the distinct value rows are gathered directly into a contiguous
(B, L, A, C, D) tensor.

torch.matmul's reshape of those is a view with exactly the sizes and strides of the contiguous clone
stock makes, the query operand is formed by the stock expression itself, so cuBLAS receives the same
problem (transposes, m/n/k, leading dimensions, batch strides) on the same values and runs the
same kernels: scores, softmax and context are the stock's bit for bit. That equality is checked on the
GPU by the kit's tests, only with TF32 on; the reduced GEMM feeding it keeps its own layer-0
self-check (patches._reduced_kv's, reproduced here on the distinct rows).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..report import warning
from . import patches as P

_TRITON = {"state": None, "why": None}  # `state` is None until probed, then True if Triton is usable.
_kt_kernel = None
_v_kernel = None
_pv_kernel = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _kt_gather_kernel(
        out_ptr, ku_ptr, idx_ptr, SU, C: tl.constexpr, AH: tl.constexpr, BLOCK_AD: tl.constexpr, BLOCK_C: tl.constexpr
    ):
        # Gather K^T: out[bl, ad, c] = ku[idx[bl, c], ad].
        bl = tl.program_id(0).to(tl.int64)
        ad = tl.program_id(1) * BLOCK_AD + tl.arange(0, BLOCK_AD)
        c = tl.arange(0, BLOCK_C)
        cm = c < C
        u = tl.load(idx_ptr + bl * C + c, mask=cm, other=0)
        val = tl.load(ku_ptr + u[None, :] * SU + ad[:, None], mask=cm[None, :], other=0.0)
        tl.store(out_ptr + bl * (AH * C) + ad[:, None] * C + c[None, :], val, mask=cm[None, :])

    @triton.jit
    def _v_gather_kernel(
        out_ptr, vu_ptr, idx_ptr, SU, C: tl.constexpr, A: tl.constexpr, D: tl.constexpr, BLOCK_C: tl.constexpr
    ):
        # Gather V: out[bl, a, c, :] = vu[idx[bl, c], a*D:(a+1)*D].
        bl = tl.program_id(0).to(tl.int64)
        a = tl.program_id(1)
        c = tl.arange(0, BLOCK_C)
        cm = c < C
        d = tl.arange(0, D)
        u = tl.load(idx_ptr + bl * C + c, mask=cm, other=0)
        val = tl.load(vu_ptr + u[:, None] * SU + a * D + d[None, :], mask=cm[:, None], other=0.0)
        tl.store(out_ptr + (bl * A + a) * (C * D) + c[:, None] * D + d[None, :], val, mask=cm[:, None])

    _FMA = getattr(tl, "fma", None) or tl.math.fma

    @triton.jit
    def _pv_fused_kernel(out_ptr, p_ptr, vu_ptr, idx_ptr, SU, C: tl.constexpr, A: tl.constexpr, D: tl.constexpr):
        # out (BL, A, D):  out[bl, a, :] = sum_{c=0}^{C-1} p[bl, a, c] * vu[idx[bl, c], a*D:(a+1)*D]  as ONE fp32 fma chain per element, c
        # increasing from 0 with the accumulator starting at 0 -- the summation order of cuBLAS's batched gemv for these problems (an
        # observed property of the library, so it is CHECKED per batch shape at run time against the by-construction path: see _context).
        # V is never materialised: the distinct rows are read from the (L2-resident) table, 2 KiB contiguous per clade.
        bl = tl.program_id(0).to(tl.int64)
        a = tl.arange(0, A)
        d = tl.arange(0, D)
        acc = tl.zeros((A, D), dtype=tl.float32)
        for c in tl.static_range(C):
            u = tl.load(idx_ptr + bl * C + c)
            vrow = tl.load(vu_ptr + u * SU + a[:, None] * D + d[None, :])
            pc = tl.load(p_ptr + (bl * A + a) * C + c)
            acc = _FMA(vrow, pc[:, None], acc)
        tl.store(out_ptr + (bl * A + a[:, None]) * D + d[None, :], acc)

    _kt_kernel, _v_kernel, _pv_kernel = _kt_gather_kernel, _v_gather_kernel, _pv_fused_kernel
except Exception as _e:  # noqa: BLE001
    _TRITON["state"], _TRITON["why"] = False, f"could not import Triton ({type(_e).__name__})"

_BLOCK_AD = 64
COLATTN_LAYER_FACTOR = 1.25  # Estimated peak transient memory per layer, as a multiple of K's size.


def _block_c(C: int) -> int:
    return max(16, 1 << (int(C) - 1).bit_length())


def _kt_gather_torch(ku: Tensor, idx2: Tensor, out: Tensor) -> Tensor:
    BL, C = idx2.shape
    U, AH = ku.shape
    kut = ku.t()
    return torch.gather(kut.unsqueeze(0).expand(BL, AH, U), 2, idx2.view(BL, 1, C).expand(BL, AH, C), out=out)


def _v_gather_torch(vu: Tensor, idx2: Tensor, A: int, D: int, out: Tensor) -> Tensor:
    BL, C = idx2.shape
    U = vu.shape[0]
    vu3 = vu.unflatten(1, (A, D)).transpose(0, 1)
    return torch.gather(vu3.unsqueeze(0).expand(BL, A, U, D), 2, idx2.view(BL, 1, C, 1).expand(BL, A, C, D), out=out)


def _kt_gather_triton(ku: Tensor, idx2: Tensor, out: Tensor) -> Tensor:
    BL, C = idx2.shape
    U, AH = ku.shape
    if AH % _BLOCK_AD:
        return _kt_gather_torch(ku, idx2, out)
    _kt_kernel[(BL, AH // _BLOCK_AD)](
        out, ku, idx2, ku.stride(0), C=C, AH=AH, BLOCK_AD=_BLOCK_AD, BLOCK_C=_block_c(C), num_warps=4
    )
    return out


def _v_gather_triton(vu: Tensor, idx2: Tensor, A: int, D: int, out: Tensor) -> Tensor:
    BL, C = idx2.shape
    if D & (D - 1):
        return _v_gather_torch(vu, idx2, A, D, out)
    _v_kernel[(BL, A)](out, vu, idx2, vu.stride(0), C=C, A=A, D=D, BLOCK_C=_block_c(C), num_warps=4)
    return out


def _triton_ok(device) -> bool:
    """Check once per process that the Triton gathers match torch.gather bit for bit."""
    if _TRITON["state"] is None:
        try:
            g = torch.Generator(device=device).manual_seed(1234)
            U, A, D, C, BL = 37, 8, 64, 45, 6
            ku = torch.randn((U, A * D), device=device, generator=g)
            # Use strided rows to mimic a slice of the fused K/V projection.
            vu2 = torch.randn((U, 2 * A * D), device=device, generator=g)[:, A * D :]
            idx2 = torch.randint(0, U, (BL, C), device=device, generator=g)
            a = _kt_gather_triton(ku, idx2, torch.empty((BL, A * D, C), device=device))
            b = _kt_gather_torch(ku, idx2, torch.empty((BL, A * D, C), device=device))
            c = _v_gather_triton(vu2, idx2, A, D, torch.empty((BL, A, C, D), device=device))
            d = _v_gather_torch(vu2, idx2, A, D, torch.empty((BL, A, C, D), device=device))
            torch.cuda.synchronize(device)
            ok = bool(torch.equal(a, b)) and bool(torch.equal(c, d))
            _TRITON["state"], _TRITON["why"] = ok, (None if ok else "their output differs from torch.gather")
        except Exception as e:  # noqa: BLE001
            _TRITON["state"], _TRITON["why"] = False, f"{type(e).__name__}: {str(e)[:160]}"
        if not _TRITON["state"]:
            warning(
                f"the Triton gather kernels are unavailable ({_TRITON['why']}). Using "
                "torch.gather (slower, same output)."
            )
    return bool(_TRITON["state"])


def gather_keys_transposed(k_rows: Tensor, idx: Tensor, A: int, D: int) -> Tensor:
    """Gather key rows into a contiguous [B, L, A, D, C] K^T."""
    B, L, C = idx.shape
    AH = A * D
    if k_rows.stride(-1) != 1:
        k_rows = k_rows.contiguous()
    out = torch.empty((B * L, AH, C), dtype=k_rows.dtype, device=k_rows.device)
    idx2 = idx.view(B * L, C)
    if k_rows.is_cuda and _triton_ok(k_rows.device):
        _kt_gather_triton(k_rows, idx2, out)
    else:
        _kt_gather_torch(k_rows, idx2, out)
    return out.view(B, L, A, D, C)


def gather_values_rows(v_rows: Tensor, idx2: Tensor, A: int, D: int) -> Tensor:
    R, C = idx2.shape
    if v_rows.stride(-1) != 1:
        v_rows = v_rows.contiguous()
    if not idx2.is_contiguous():
        idx2 = idx2.contiguous()
    out = torch.empty((R, A, C, D), dtype=v_rows.dtype, device=v_rows.device)
    if v_rows.is_cuda and _triton_ok(v_rows.device):
        _v_gather_triton(v_rows, idx2, A, D, out)
    else:
        _v_gather_torch(v_rows, idx2, A, D, out)
    return out


def gather_values(v_rows: Tensor, idx: Tensor, A: int, D: int) -> Tensor:
    """Gather value rows into a contiguous [B, L, A, C, D] tensor."""
    B, L, C = idx.shape
    return gather_values_rows(v_rows, idx.view(B * L, C), A, D).view(B, L, A, C, D)


# cuBLAS runs a batched gemv over chunks of this many problems; the problems of the last, partial chunk get their own
# launch and heuristic (split-k when few), so exactly those are handed to cuBLAS itself on operands gathered for them
CUBLAS_BATCH_CHUNK = 65535


def context_fused(probs: Tensor, v_rows: Tensor, idx: Tensor, A: int, D: int) -> Tensor:
    """Return the attention context.

    This computes attn @ V without materialising V: probs (B, L, A, T=1, C) contiguous fp32 ->
    context (B, L, A, 1, D), each element ONE fma chain over the clades in increasing order (the
    order cuBLAS's gemv uses for every problem of a full 65 535-problem chunk); the P mod 65 535
    trailing problems go to torch.matmul on V rows gathered for them alone (cuBLAS treats them as
    their own launch either way). Before this is used for a batch shape, its result is checked bit
    for bit against torch.matmul (see _context).
    """
    B, L, C = idx.shape
    BL = B * L
    P = BL * A
    if v_rows.stride(-1) != 1:
        v_rows = v_rows.contiguous()
    idx2 = idx.view(BL, C)
    p3 = probs.view(BL, A, C)
    out = torch.empty((BL, A, D), dtype=probs.dtype, device=probs.device)
    _pv_kernel[(BL,)](out, p3, v_rows, idx2, v_rows.stride(0), C=C, A=A, D=D, num_warps=4)
    r = P % CUBLAS_BATCH_CHUNK
    if r:
        bl0 = (P - r) // A
        v_tail = gather_values_rows(v_rows, idx2[bl0:], A, D).view(-1, C, D)[(P - r) - bl0 * A :]
        out.view(P, 1, D)[P - r :] = torch.matmul(p3.view(P, 1, C)[P - r :], v_tail)
    return out.view(B, L, A, 1, D)


def fused_pv_applicable(probs: Tensor, idx: Tensor, A: int, D: int) -> bool:
    return (
        _pv_kernel is not None
        and bool(_TRITON["state"])
        and probs.is_cuda
        and probs.dtype == torch.float32
        and probs.dim() == 5
        and probs.shape[3] == 1
        and probs.is_contiguous()
        and (A & (A - 1)) == 0
        and (D & (D - 1)) == 0
    )


# The functions below compute attention op for op as ATen's math SDPA does.

COLATTN_MIN_TOKENS = 2048  # Minimum B*L for this path. Smaller inputs are launch-bound.

_SAFE_SOFTMAX = getattr(torch.ops.aten, "_safe_softmax", None)  # Math SDPA uses _safe_softmax in torch >= 2.5.


def _softmax_as_sdpa(x: Tensor) -> Tensor:
    return _SAFE_SOFTMAX(x, -1) if _SAFE_SOFTMAX is not None else torch.softmax(x, -1)


def _distinct_kv_checked(self, st, X: Tensor, idx: Tensor, source_embeddings: Tensor):
    """Return K and optionally V for the distinct rows, or None if the self-check fails."""
    check = bool(st.validate and getattr(self, "_is_layer0", False))
    vkey = (int(X.shape[0]), int(st.kv_m_stock))
    status = st.kv_validation.get(vkey) if check else True
    if check and status is False:
        P._register_reject(st, getattr(st, "kv_mode_used", st.dedup), vkey)
        st.kv_fallback_full = True
        st.kv_input = None
        return None
    if st.debug_force_oom:
        st.debug_force_oom -= 1
        raise torch.cuda.OutOfMemoryError("forced by debug_force_oom")
    Ah = self.all_head_size
    v_u = None
    if st.fuse_kv_unified:
        if not hasattr(self, "_w_kv"):
            self._w_kv = torch.cat([self.key.weight, self.value.weight], 0).contiguous()
            self._b_kv = torch.cat([self.key.bias, self.value.bias], 0).contiguous()
        kv = F.linear(X, self._w_kv, self._b_kv)
        k_u, v_u = kv[:, :Ah], kv[:, Ah:]
    else:
        k_u = self.key(X)
    if status is None:
        K_ref = self.key(source_embeddings)
        ok = P._equal_gathered(k_u, idx, K_ref)
        del K_ref
        if ok:
            if v_u is None:
                v_u = self.value(X)
            V_ref = self.value(source_embeddings)
            ok = P._equal_gathered(v_u, idx, V_ref)
            del V_ref
        if st.debug_force_reject:
            st.debug_force_reject -= 1
            ok = False
        st.kv_validation[vkey] = ok
        mode_used = getattr(st, "kv_mode_used", st.dedup)
        st.validation_log.append(
            {
                "rows": vkey[0],
                "stock_rows": vkey[1],
                "ok": ok,
                "mode": {False: "p3b", True: "dedup", "static": "sdedup"}.get(mode_used, str(mode_used)),
            }
        )
        if not ok:  # On mismatch, use upstream projections for the rest of this forward.
            P._register_reject(st, mode_used, vkey)
            st.kv_fallback_full = True
            st.kv_input = None
            return None
    return k_u, v_u


def _attend_from_rows(
    self,
    X: Tensor,
    idx: Tensor,
    k_u: Tensor,
    v_u,
    hidden_states: Tensor,
    attention_mask: Tensor,
    evol_time_bias: Tensor,
):
    A, D = int(self.num_attention_heads), int(self.attention_head_size)
    scale = 1 / math.sqrt(self.attention_head_size)
    s = math.sqrt(scale)  # Math SDPA scales q and K each by sqrt(scale), so do the same to match bit for bit.
    query_layer = self.transpose_for_scores(self.query(hidden_states))  # [B, L, A, T, D], computed as upstream does.
    mask = attention_mask + evol_time_bias.to(query_layer.dtype)  # Same expression as upstream.
    if torch.is_autocast_enabled():  # Round the mask and the result to the autocast dtype, as upstream does.
        half = query_layer.dtype
        wide = half if torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed() else torch.float32
        v_u = self.value(X) if v_u is None else v_u
        with torch.autocast("cuda", enabled=False):
            scores = torch.matmul(query_layer.to(wide) * s, gather_keys_transposed(k_u.to(wide) * s, idx, A, D)).add_(
                mask.to(half)
            )
            return (
                torch.matmul(_softmax_as_sdpa(scores), gather_values(v_u.to(wide), idx, A, D))
                .to(half)
                .transpose(-2, -3)
                .flatten(-2),
            )
    # [B, L, A, D, C], laid out like ATen's contiguous copy of scaled K^T.
    kT = gather_keys_transposed(k_u * s, idx, A, D)
    del k_u
    # (B, L, A, T, C); matmul's reshape of kT is a view with the clone's strides
    scores = torch.matmul(query_layer * s, kT)
    del kT
    scores.add_(mask)
    probs = _softmax_as_sdpa(scores)
    del scores
    if v_u is None:
        v_u = self.value(X)
    ctx = _context(self, probs, v_u, idx, A, D)
    del v_u
    ctx = ctx.transpose(-2, -3).contiguous()
    return (ctx.view(*(ctx.size()[:-2] + (self.all_head_size,))),)


def _context(self, probs: Tensor, v_u: Tensor, idx: Tensor, A: int, D: int) -> Tensor:
    """Compute attn @ V.

    The default path gathers V into upstream's contiguous (B, L, A, C, D) layout, so by construction
    torch.matmul makes the same cuBLAS call. The faster context_fused needs no full-size V. It is
    used only for batch shapes where it matches the default path bit for bit. Each shape's first
    forward pass computes both at layer 0 and compares them with torch.equal. The outcome is
    recorded in st.colattn_fused and st.validation_log.
    """
    st = self._exact_state
    key = (int(idx.shape[0]) * int(idx.shape[1]), int(idx.shape[2]))
    verdict = st.colattn_fused.get(key) if getattr(st, "colattn_fuse", True) else False
    if verdict is None and not fused_pv_applicable(probs, idx, A, D):
        verdict = st.colattn_fused[key] = False
    if verdict is True:
        return context_fused(probs, v_u, idx, A, D)
    V = gather_values(v_u, idx, A, D)
    ctx = torch.matmul(probs, V)
    del V
    if verdict is None:
        if getattr(self, "_is_layer0", False):
            try:
                ok = bool(torch.equal(context_fused(probs, v_u, idx, A, D), ctx))
            except Exception:  # noqa: BLE001
                ok = False
            st.colattn_fused[key] = ok
            st.validation_log.append(
                {"rows": key[0] * key[1], "stock_rows": key[0] * key[1], "ok": ok, "mode": "colattn_pv"}
            )
    return ctx


def _col_forward_layout(
    self, hidden_states, source_embeddings, attention_mask=None, evol_time_bias=None, output_attentions=False
):
    """Compute cross-attention in place of GPNStarColCrossAttention.forward in `exact` mode."""
    if attention_mask is None or evol_time_bias is None:
        raise ValueError("attention_mask and evol_time_bias are required")
    st = self._exact_state
    X, idx = st.kv_input, st.kv_index
    if (
        output_attentions
        or self.training
        or not getattr(st, "colattn", False)
        or st.kv_fallback_full
        or X is None
        or idx is None
        or not hidden_states.is_cuda
        or hidden_states.dim() != 4
        or idx.dim() != 3
        or hidden_states.shape[0] * hidden_states.shape[1] < int(getattr(st, "colattn_min_tokens", COLATTN_MIN_TOKENS))
    ):
        return P._col_forward_unified(
            self, hidden_states, source_embeddings, attention_mask, evol_time_bias, output_attentions
        )
    oom = False
    try:
        kv = _distinct_kv_checked(self, st, X, idx, source_embeddings)
        if kv is not None:
            return _attend_from_rows(self, X, idx, kv[0], kv[1], hidden_states, attention_mask, evol_time_bias)
    except torch.cuda.OutOfMemoryError:  # Fall back to upstream K/V projections for this batch shape.
        oom = True
    if oom:
        kv = None
        P._memory_fallback(st, int(st.kv_m_stock), where="optimized key/value projections")
    return P._col_forward_unified(
        self, hidden_states, source_embeddings, attention_mask, evol_time_bias, output_attentions
    )


def patch_col_attention_layout(model: nn.Module, enabled: bool = True) -> None:
    """Install the column-attention layout patch on every layer.

    Requires patch_unified_kv first.
    """
    core = P.core_model(model)
    st = P._state(model)
    layers = list(core.encoder.layer)
    if not layers or not hasattr(layers[0].attention.col_attention.self, "_is_layer0"):
        raise RuntimeError("call patch_unified_kv before patch_col_attention_layout")
    st.colattn = bool(enabled)
    st.layer_factor = COLATTN_LAYER_FACTOR if st.colattn else P.MEMORY_STOCK_LAYER_FACTOR
    st.colattn_min_tokens = int(COLATTN_MIN_TOKENS)
    st.colattn_fuse = True
    st.colattn_fused = {}
    for layer in layers:
        ca = layer.attention.col_attention.self
        ca.forward = _col_forward_layout.__get__(ca, type(ca))


ExactState = P.ExactState
ExactState.colattn = False
ExactState.layer_factor = P.MEMORY_STOCK_LAYER_FACTOR
ExactState.colattn_min_tokens = COLATTN_MIN_TOKENS
ExactState.colattn_fuse = True
ExactState.colattn_fused = None
