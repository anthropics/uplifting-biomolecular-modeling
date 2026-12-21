"""Kernels for the AlphaFold3-family (xfold-form) TriangleMultiplication.

Repeats the `TriangleMultiplication.forward` of xfold, an AF3-family torch implementation, using
whole-tensor GEMMs. Projection weights are re-interleaved into the module's [2c, c] layout. Keep
torch and triton imports inside functions so this module imports without them.

The layouts in `CONFIGS` run the same operations. The `upstream` layout differs from the others in
which tensors cuBLAS receives as copies and which as views. Each matches xfold bit for bit only
where this was measured, because cuBLAS chooses its kernel per problem shape and layout.
TRIMUL_CELLS.json records those cases (see rows.af3t_form.configs).

In `hm_fused` with 16-bit dtypes, each gating step is one kernel that repeats ATen's rounding
points. The masked product and the final product are each rounded to the dtype of the projection P.
The sigmoid is computed in fp32 as 1 / (1 + expf(-x)) and rounded to the dtype of the gate G.

The LayerNorm kernel repeats the arithmetic order of the Triton tutorial's fused layer-norm forward.
"""

CONFIGS = ("upstream", "hm_view", "hm_copy", "hm_fused")
DEFAULT_CONFIG = "upstream"
LN_ROWS = 8
TILE = 64
_KEYS = ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")
_STATE = {"ln": None, "tr": None, "gate": None}
EQ_OUT, EQ_IN = "cik,cjk->cij", "ckj,cki->cij"


def supported(z, mask, w, backward=False):
    """Return None if these tensors are supported, else the reason they are not."""
    import torch

    if not z.is_cuda:
        return "device:%s" % z.device.type
    if z.dtype not in (torch.bfloat16, torch.float32):
        return "dtype:%s(bf16|fp32)" % str(z.dtype).replace("torch.", "")
    if z.dim() not in (3, 4):
        return "rank:%d(z [N,N,c] | [B,N,N,c])" % z.dim()
    lead = tuple(z.shape[:-3])
    if mask is not None and tuple(mask.shape) != lead + tuple(z.shape[-3:-1]):
        return "mask_shape:%s(z %s)" % (tuple(mask.shape), tuple(z.shape))
    if backward or (
        torch.is_grad_enabled() and (z.requires_grad or any(getattr(w.get(k), "requires_grad", False) for k in _KEYS))
    ):
        return "backward(not supported: this kernel is forward-only)"
    missing = [k for k in _KEYS if w.get(k) is None]
    if missing:
        return "weights_missing:%s" % "+".join(missing)
    C = int(z.shape[-1])
    for k in ("w_ap", "w_bp", "w_ag", "w_bg", "w_o", "w_og"):
        if tuple(w[k].shape) != (C, C):
            return "weight_shape:%s%s(c %d: the module has c_hidden == c)" % (k, tuple(w[k].shape), C)
    try:
        import triton  # noqa: F401
    except ImportError:
        return "import:triton"
    return None


def _ln_kernel():
    """Return the Triton row LayerNorm kernel.

    It follows upstream's row LayerNorm, with the arithmetic order of the Triton tutorial's fused
    layer-norm forward.
    """
    if _STATE["ln"] is not None:
        return _STATE["ln"]
    import triton
    import triton.language as tl

    @triton.jit
    def _ln_fwd_rows(
        X, Y, W, B, M, N, eps, ROWS: tl.constexpr, BLOCK_SIZE: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        for r in range(ROWS):
            row = pid * ROWS + r
            if row < M:
                Xr = X + row * N
                Yr = Y + row * N
                mean = 0
                _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    a = tl.load(Xr + cols, mask=cols < N, other=0.0).to(tl.float32)
                    _mean += a
                mean = tl.sum(_mean, axis=0) / N
                _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    x = tl.load(Xr + cols, mask=cols < N, other=0.0).to(tl.float32)
                    x = tl.where(cols < N, x - mean, 0.)
                    _var += x * x
                var = tl.sum(_var, axis=0) / N
                rstd = 1 / tl.sqrt(var + eps)
                for off in range(0, N, BLOCK_SIZE):
                    cols = off + tl.arange(0, BLOCK_SIZE)
                    m = cols < N
                    if HAS_W:
                        w = tl.load(W + cols, mask=m)
                        if HAS_B:
                            b = tl.load(B + cols, mask=m)
                    x = tl.load(Xr + cols, mask=m, other=0.0).to(tl.float32)
                    x_hat = (x - mean) * rstd
                    if HAS_W:
                        y = x_hat * w
                        if HAS_B:
                            y += b
                    else:
                        y = x_hat
                    tl.store(Yr + cols, y, mask=m)

    _STATE["ln"] = _ln_fwd_rows
    return _ln_fwd_rows


def layer_norm_rows(x2, w, b, eps, rows=LN_ROWS):
    import torch
    import triton

    assert x2.dim() == 2 and x2.is_contiguous(), (tuple(x2.shape), x2.stride())
    M, C = int(x2.shape[0]), int(x2.shape[1])
    y = torch.empty_like(x2)
    BLOCK = triton.next_power_of_2(C)
    if BLOCK > 65536 // x2.element_size():
        raise ValueError("af3t_form: layer_norm width %d exceeds the fused kernel's 64 KB row limit" % C)
    nw = min(max(BLOCK // 256, 1), 8)
    grid = (triton.cdiv(M, rows),)
    _ln_kernel()[grid](x2, y, w if w is not None else x2, b if b is not None else x2, M, C, eps,
                       ROWS=rows, BLOCK_SIZE=BLOCK, HAS_W=w is not None, HAS_B=b is not None, num_warps=nw)
    return y


def _tr_kernel():
    if _STATE["tr"] is not None:
        return _STATE["tr"]
    import triton
    import triton.language as tl

    @triton.jit
    def _tile_transpose(SRC, DST, X, Y, s_sb, s_sx, s_sy, s_db, s_dx, s_dy, TX: tl.constexpr, TY: tl.constexpr):
        b = tl.program_id(2).to(tl.int64)
        xs = (tl.program_id(0) * TX + tl.arange(0, TX)).to(tl.int64)
        ys = (tl.program_id(1) * TY + tl.arange(0, TY)).to(tl.int64)
        m = (ys[:, None] < Y) & (xs[None, :] < X)
        v = tl.load(SRC + b * s_sb + ys[:, None] * s_sy + xs[None, :] * s_sx, mask=m)
        tl.store(DST + b * s_db + ys[:, None] * s_dy + xs[None, :] * s_dx, v, mask=m)

    _STATE["tr"] = _tile_transpose
    return _tile_transpose


def channels_last(X3):
    """Copy [c, N, N] to a contiguous [N, N, c] with a tiled transpose."""
    import torch
    import triton

    c, N, _ = X3.shape
    out = torch.empty((N, N, c), dtype=X3.dtype, device=X3.device)
    sc, si, sj = X3.stride()
    if sj == 1:
        grid = (triton.cdiv(N, TILE), triton.cdiv(c, TILE), N)
        _tr_kernel()[grid](X3, out, N, c, si, sj, sc, N * c, c, 1, TX=TILE, TY=TILE, num_warps=4)
    else:
        grid = (triton.cdiv(N, TILE), triton.cdiv(c, TILE), N)
        _tr_kernel()[grid](X3, out, N, c, sj, si, sc, c, N * c, 1, TX=TILE, TY=TILE, num_warps=4)
    return out


def _gate_kernel():
    """Return a Triton kernel that gates P by a mask and sigmoid(G) in one pass.

    `ORDER=0` follows ATen's three elementwise statements (mul_ by the mask in opmath fp32 rounded
    to P's dtype, sigmoid in fp32 with expf and an IEEE division rounded to G's dtype, mul_ rounded
    to P's dtype).
    """
    if _STATE["gate"] is not None:
        return _STATE["gate"]
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice
    except ImportError:
        from triton.language.extra.cuda import libdevice

    @triton.jit
    def _gate_fused(
        P, G, MASK, n, M, W, HAS_MASK: tl.constexpr, MASK_MOD: tl.constexpr, BLOCK: tl.constexpr, ORDER: tl.constexpr
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        p = tl.load(P + offs, mask=ok, other=0.0)
        pf = p.to(tl.float32)
        if HAS_MASK:
            if MASK_MOD:
                midx = offs % M
            else:
                midx = offs // W
            mk = tl.load(MASK + midx, mask=ok, other=0.0).to(tl.float32)
        if ORDER == 0:
            if HAS_MASK:
                pf = (pf * mk).to(p.dtype).to(tl.float32)
        g = tl.load(G + offs, mask=ok, other=0.0)
        sg = tl.fdiv(1.0, 1.0 + libdevice.exp(-g.to(tl.float32)), ieee_rounding=True)
        sg = sg.to(g.dtype).to(tl.float32)
        if ORDER == 0:
            tl.store(P + offs, (pf * sg).to(p.dtype), mask=ok)
        else:
            v = (sg * pf).to(g.dtype).to(tl.float32)
            if HAS_MASK:
                v = (v * mk).to(g.dtype).to(tl.float32)
            tl.store(P + offs, v.to(p.dtype), mask=ok)

    _STATE["gate"] = _gate_fused
    return _gate_fused


def gate_(P, G, mask=None, mask_mod=None, block=2048, order=0):
    """Multiply P in place by sigmoid(G) and an optional contiguous mask, rounding as ATen does.

    `order=0` computes P *= mask, then P *= sigmoid(G). `order=1` follows the OpenFold-family
    module's `g.sigmoid_(); g.mul_(p); g.mul_(mask)`.
    """
    import triton

    assert P.is_contiguous() and G.is_contiguous() and P.shape == G.shape and P.dtype == G.dtype, (
        P.shape,
        G.shape,
        P.dtype,
        G.dtype,
    )
    n = P.numel()
    grid = (triton.cdiv(n, block),)
    _gate_kernel()[grid](
        P,
        G,
        mask if mask is not None else P,
        n,
        int(mask_mod or 1),
        int(P.shape[-1]),
        HAS_MASK=mask is not None,
        MASK_MOD=mask_mod is not None,
        BLOCK=block,
        ORDER=int(order),
        num_warps=4,
    )
    return P


def _gemm_dtype(x):
    """Return bf16 under bf16 autocast, else the dtype of x."""
    import torch

    if x.dtype == torch.bfloat16:
        return torch.bfloat16
    if torch.is_autocast_enabled():
        dt = (
            torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else torch.get_autocast_gpu_dtype()
        )
        if dt == torch.bfloat16:
            return torch.bfloat16
    return x.dtype


def _wsig(*ts):
    out = []
    for t in ts:
        try:
            ver = t._version
        except RuntimeError:  # Inference tensors do not track version counter, so leave the version unset.
            ver = None
        out.append((id(t), ver, t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device)))
    return tuple(out)


def _cached(cache, key, make, *srcs):
    """Return `make()` memoized in `cache` under `key` for these source tensors.

    A hit requires the same tensor objects, so one module's cached weights are never reused for another.
    """
    sig = _wsig(*srcs)
    hit = cache.get(key)
    if (
        hit is not None
        and isinstance(hit, tuple)
        and len(hit) == 3
        and hit[0] == sig
        and all(a is b for a, b in zip(hit[1], srcs))
    ):
        return hit[2]
    v = make()
    cache[key] = (sig, tuple(srcs), v)
    return v


def _w2(cache, name, w_even, w_odd, dt):
    """Rebuild the module's interleaved [2c, c] weight from its even and odd rows."""
    import torch

    def make():
        c = int(w_even.shape[0])
        out = torch.empty((2 * c, int(w_even.shape[1])), dtype=dt, device=w_even.device)
        out[0::2].copy_(w_even.detach())
        out[1::2].copy_(w_odd.detach())
        return out

    return _cached(cache, "%s_%s" % (name, str(dt).replace("torch.", "")), make, w_even, w_odd)


def _ln(x, w, b, eps, cache, name):
    import torch

    C = int(x.shape[-1])
    xc = x.contiguous()
    wf = _cached(cache, name + "_w", lambda: w.detach().to(torch.float32).contiguous(), w)
    bf = _cached(cache, name + "_b", lambda: b.detach().to(torch.float32).contiguous(), b)
    return layer_norm_rows(xc.view(-1, C), wf, bf, eps).view(xc.shape)


def _one(z, mask, out, w, eps, residual, cache, config):
    """Run triangle multiplication on one sample: z [N, N, c], mask None or [N, N]."""
    import torch
    import torch.nn.functional as F

    N, _, C = z.shape
    M = N * N
    x = _ln(z, w["ln_in_w"], w["ln_in_b"], eps, cache, "ln_in")
    gdt = _gemm_dtype(x)
    xg = x if x.dtype == gdt else x.to(gdt)
    # For incoming edges, swap the a and b projections.
    if out:
        wp_e, wp_o, wg_e, wg_o = w["w_ap"], w["w_bp"], w["w_ag"], w["w_bg"]
    else:
        wp_e, wp_o, wg_e, wg_o = w["w_bp"], w["w_ap"], w["w_bg"], w["w_ag"]
    Wp = _w2(cache, "wp_" + ("out" if out else "in"), wp_e, wp_o, gdt)
    Wg = _w2(cache, "wg_" + ("out" if out else "in"), wg_e, wg_o, gdt)
    eq = EQ_OUT if out else EQ_IN
    with torch.autocast(device_type="cuda", enabled=False):
        if config == "upstream":
            P = F.linear(xg, Wp)
            if mask is not None:
                P.mul_(mask.unsqueeze(-1))
            P.mul_(torch.sigmoid(F.linear(xg, Wg)))
            Pv = P.permute(2, 0, 1).reshape(C, 2, N, N)
            a, b = Pv[:, 0], Pv[:, 1]
            X = torch.einsum(eq, a, b)
            Xc = X.permute(1, 2, 0).contiguous()
        else:
            x2t = xg.reshape(M, C).t()
            PT = torch.matmul(Wp, x2t)
            # The fused gate matches ATen only for 16-bit dtypes.
            if config == "hm_fused" and gdt in (torch.bfloat16, torch.float16):
                mk = None if mask is None else mask.reshape(M).contiguous()
                gate_(PT, torch.matmul(Wg, x2t), mk, mask_mod=M)
            else:
                if mask is not None:
                    PT.mul_(mask.reshape(1, M))
                PT.mul_(torch.sigmoid(torch.matmul(Wg, x2t)))
            ev = PT[0::2].reshape(C, N, N)
            od = PT[1::2].reshape(C, N, N)
            if out:
                X = torch.bmm(ev, od.transpose(1, 2))
            else:  # Keep upstream's operand order, then permute the [c, j, i] result to [c, i, j].
                X = torch.bmm(ev.transpose(1, 2), od).permute(0, 2, 1)
            del PT, ev, od
            Xc = X.permute(1, 2, 0).contiguous() if config == "hm_copy" else channels_last(X)
        del X
        y = _ln(Xc, w["ln_out_w"], w["ln_out_b"], eps, cache, "ln_out")
        del Xc
        gdt2 = _gemm_dtype(y)
        u = F.linear(
            y if y.dtype == gdt2 else y.to(gdt2),
            _cached(cache, "wo_" + str(gdt2), lambda: w["w_o"].detach().to(gdt2).contiguous(), w["w_o"]),
        )
        del y
        Gout = F.linear(
            xg, _cached(cache, "wog_" + str(gdt), lambda: w["w_og"].detach().to(gdt).contiguous(), w["w_og"])
        )
        if config == "hm_fused" and u.dtype == Gout.dtype and u.dtype in (torch.bfloat16, torch.float16):
            gate_(u, Gout)
        else:
            u.mul_(torch.sigmoid(Gout))
    if residual:
        return z + u
    return u


def forward(z, mask, direction, w, eps=1e-5, residual=False, cache=None, config=None):
    """Run triangle multiplication on z [N, N, c] or [B, N, N, c].

    Returns the update in the GEMM dtype, or z + update when `residual` is set.
    """
    import torch

    why = supported(z, mask, w)
    if why:
        raise ValueError("af3t_form: " + why)
    cache = cache if cache is not None else {}
    config = config or DEFAULT_CONFIG
    if config not in CONFIGS:
        raise ValueError("af3t_form: config:%s(expected one of %s)" % (config, "|".join(CONFIGS)))
    out = str(direction).lower().startswith("out")
    if z.dim() == 3:
        return _one(z, mask, out, w, eps, residual, cache, config)
    outs = [
        _one(z[i], None if mask is None else mask[i], out, w, eps, residual, cache, config)
        for i in range(int(z.shape[0]))
    ]
    return torch.stack(outs, 0)
