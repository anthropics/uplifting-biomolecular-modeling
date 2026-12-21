"""Run OpenFold's triangle multiplicative update for inference.

Follows TriangleMultiplicativeUpdate._inference_forward, whose projections and contraction are:
    p_a, p_b = sigmoid(gate) * value * mask, with every product rounded in this order, in place
    X[i,j,h] = sum_k p_a[i,k,h] p_b[j,k,h]   (outgoing)  |  sum_k p_a[k,i,h] p_b[k,j,h]   (incoming)
        cuBLAS batched NN GEMM over h on contiguous [h,i,k] x [h,k,j] operands -- the layouts
        and, column block by column block of 256, the problem shapes upstream's einsum hands it.

Class: EXACT vs that statement BY MEASUREMENT (cuBLAS chooses its kernel per problem shape;
TRIMUL_CELLS.json records the stacks and cells where the row measured bitwise-identical to the
engine module, and a kit's first-call proof holds it per process).

The `exactln` kernel is ATen's LayerNorm kernel replicated bit for bit.

The projections take no biases, as in OpenFold3.

LayerNorm is row-wise and the projections reduce over c_z only, so issuing them once over the whole
tensor changes no bit; the contraction keeps upstream's 256-column blocks so cuBLAS is handed
upstream's problem shapes in the `replica` configuration.
"""

CHUNK = 256  # Upstream's column block size for the contraction.
# These configurations run the same operations but differ in which tensors reach cuBLAS as copies
# and which as strided views. The arithmetic is identical, but cuBLAS chooses its kernel per layout.
# So a configuration is exact only where TRIMUL_CELLS.json records a measured bitwise match. The
# "upstream" configuration repeats upstream's projection calls, operand copies and output layout.
#
# With `fused` and 16-bit planes, each gating step runs in one kernel that repeats ATen's rounding
# points. The sigmoid, 1 / (1 + expf(-x)), and each product are computed in fp32 and rounded to the
# GEMM dtype.
CONFIGS = {
    "replica": {"planes": "replica", "bview": False, "xout": "chunk", "fused": False},
    "upstream": {"planes": "rows", "bview": False, "xout": "chunk", "fused": False},
    "hm": {"planes": "hm", "bview": False, "xout": "direct", "fused": False},
    "hm_view": {"planes": "hm", "bview": True, "xout": "direct", "fused": False},
    "hm_chunk": {"planes": "hm", "bview": False, "xout": "chunk", "fused": False},
    "hm_fused": {"planes": "hm", "bview": True, "xout": "direct", "fused": True},
}
DEFAULT_CONFIG = "replica"
LN_WORD = "exactln"

_KEYS = ("ln_in_w", "ln_in_b", "w_ag", "w_ap", "w_bg", "w_bp", "ln_out_w", "ln_out_b", "w_o", "w_og")


def supported(z, mask, w, backward=False):
    """Return None if these tensors are supported, else the reason they are not."""
    import torch

    if not z.is_cuda:
        return "device:%s" % z.device.type
    if z.dtype not in (torch.bfloat16, torch.float32):
        return "dtype:%s(bf16|fp32)" % str(z.dtype).replace("torch.", "")
    if z.dim() != 4:
        return "rank:%d(z [B,N,N,c])" % z.dim()
    if mask is not None and (mask.dim() != 3 or tuple(mask.shape) != tuple(z.shape[:3])):
        return "mask_shape:%s(z %s)" % (tuple(mask.shape), tuple(z.shape[:3]))
    if backward or (
        torch.is_grad_enabled() and (z.requires_grad or any(getattr(w.get(k), "requires_grad", False) for k in _KEYS))
    ):
        return "backward(not supported: this kernel is forward-only)"
    missing = [k for k in _KEYS if w.get(k) is None]
    if missing:
        return "weights_missing:%s" % "+".join(missing)
    if int(w["w_ap"].shape[1]) != int(z.shape[-1]) or int(w["w_o"].shape[0]) != int(z.shape[-1]):
        return "weight_shape:w_ap%s,w_o%s(c_z %d)" % (tuple(w["w_ap"].shape), tuple(w["w_o"].shape), int(z.shape[-1]))
    return None


def _gemm_dtype(x):
    """Return the matmul dtype that OpenFold's Linear uses for input x."""
    import torch

    if x.dtype == torch.bfloat16:
        return torch.bfloat16
    if torch.is_autocast_enabled():
        try:
            adt = torch.get_autocast_dtype("cuda")
        except AttributeError:  # Older torch versions lack torch.get_autocast_dtype.
            adt = torch.get_autocast_gpu_dtype()
        if adt == torch.bfloat16:
            return torch.bfloat16
    return x.dtype


def _wsig(t):
    try:
        ver = t._version
    except RuntimeError:  # Inference tensors do not track version counter.
        ver = None
    return (id(t), ver, t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))


def _cast(cache, name, t, dtype):
    """Return t cast to dtype, cached under name and keyed to this exact tensor.

    The entry keeps t alive so that a recycled address cannot match and return a stale cast.
    """
    if t.dtype == dtype:
        return t
    key = ("of3_form.cast", name, str(dtype))
    sig = _wsig(t)
    hit = cache.get(key) if cache is not None else None
    if hit is not None and hit[0] == sig and hit[1] is t:
        return hit[2]
    v = t.detach().to(dtype=dtype)
    if cache is not None:
        cache[key] = (sig, t, v)
    return v


def _layer_norm(x, w, b, eps, cache, name):
    """Apply OpenFold's LayerNorm, using the `exactln` kernel where it supports the input."""
    import torch
    import torch.nn.functional as F

    C = int(x.shape[-1])
    if x.dtype == torch.bfloat16:
        w, b = _cast(cache, name + "_w", w, torch.bfloat16), _cast(cache, name + "_b", b, torch.bfloat16)
    else:
        w, b = _cast(cache, name + "_w32", w, x.dtype), _cast(cache, name + "_b32", b, x.dtype)
    x2 = x.reshape(-1, C)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    with torch.autocast(device_type="cuda", enabled=False):
        skey = ("of3_form.ln_sel", str(x.dtype), C)
        served = cache.get(skey) if cache is not None else None
        if served != "aten" and x2.data_ptr() % 16 == 0:
            from opt_core.kernels import ln as KL

            try:
                y, sel = KL.layer_norm(
                    x2, (C,), w, b, eps, word=LN_WORD, selection=(served if served is not None else None)
                )
            except KL.Refusal as e:  # Fall back to ATen's LayerNorm, which is what upstream runs.
                if cache is not None:
                    cache[skey] = "aten"
                    cache["of3_form.ln"] = "aten"
                    cache["of3_form.ln_reason"] = ("%s" % e)[:160]
            else:
                if cache is not None and served is None:
                    cache[skey] = sel
                    cache["of3_form.ln"] = "%s%s" % (
                        sel.row,
                        (":" + sel.variant) if getattr(sel, "variant", None) else "",
                    )
                return y.reshape(x.shape)
        return F.layer_norm(x2, (C,), w, b, eps).reshape(x.shape)


def _linear(x, wt, cache, name, gdt):
    import torch
    import torch.nn.functional as F

    with torch.autocast(device_type="cuda", enabled=False):
        return F.linear(x if x.dtype == gdt else x.to(gdt), _cast(cache, name, wt, gdt))


def _plane(x, wg, wp, m, cache, tag, gdt):
    """Compute a gated, masked projection in upstream's order of operations."""
    p = _linear(x, wg, cache, tag + "g", gdt)
    p.sigmoid_()
    p.mul_(_linear(x, wp, cache, tag + "p", gdt))
    if m is not None:
        p.mul_(m)
    return p


def _contract_rows(xg, m, w, out, cache, gdt, B, N, chunk):
    import torch

    pa = _plane(xg, w["w_ag"], w["w_ap"], m, cache, "a", gdt)
    pb = _plane(xg, w["w_bg"], w["w_bp"], m, cache, "b", gdt)
    H = int(pa.shape[-1])
    if out:
        A = pa.permute(0, 3, 1, 2).contiguous()
    else:
        A = pa.permute(0, 3, 2, 1).contiguous()
    del pa
    X = torch.empty((B, N, N, H), dtype=A.dtype, device=xg.device)
    for j0 in range(0, N, chunk):
        j1 = min(N, j0 + chunk)
        if out:
            bv = pb[:, j0:j1, :, :].permute(0, 3, 2, 1)
        else:
            bv = pb[:, :, j0:j1, :].permute(0, 3, 1, 2)
        Xc = torch.einsum("...ij,...jk->...ik", A, bv)
        X[:, :, j0:j1, :].copy_(Xc.permute(0, 2, 3, 1))
        del Xc, bv
    return X


def _plane_hm(x2t, wg, wp, m1, cache, tag, gdt, H, N, fused=False):
    import torch

    g = torch.matmul(_cast(cache, tag + "g", wg, gdt), x2t)
    # The fused kernel's sigmoid matches ATen's only after rounding to 16 bits.
    if fused and gdt in (torch.bfloat16, torch.float16):
        from .af3t_form import gate_

        p = torch.matmul(_cast(cache, tag + "p", wp, gdt), x2t)
        mk = None if m1 is None else m1.reshape(-1)
        if mk is not None and not mk.is_contiguous():
            mk = mk.contiguous()
        gate_(p, g, mk, mask_mod=(int(mk.numel()) if mk is not None else None), order=1)
        return p.view(H, N, N)
    g.sigmoid_()
    g.mul_(torch.matmul(_cast(cache, tag + "p", wp, gdt), x2t))
    if m1 is not None:
        g.mul_(m1)
    return g.view(H, N, N)


def _contract_hm(xg, m, w, out, cache, gdt, N, chunk, cfg):
    """Compute the contraction from channel-first projections. Requires B == 1."""
    import torch

    H = int(w["w_ap"].shape[0])
    M = N * N
    x2t = xg.reshape(M, -1).t()
    m1 = None if m is None else m.reshape(1, M)
    with torch.autocast(device_type="cuda", enabled=False):
        PaT = _plane_hm(x2t, w["w_ag"], w["w_ap"], m1, cache, "a", gdt, H, N, cfg.get("fused", False))
        PbT = _plane_hm(x2t, w["w_bg"], w["w_bp"], m1, cache, "b", gdt, H, N, cfg.get("fused", False))
    if out:
        A3 = PaT
        Bm = PbT.transpose(1, 2)
        if not cfg["bview"]:
            Bm = Bm.contiguous()
    else:
        A3 = PaT.transpose(1, 2)
        if not cfg["bview"]:
            A3 = A3.contiguous()
        Bm = PbT
    if cfg["xout"] == "direct":
        XT = torch.empty((H, N, N), dtype=PaT.dtype, device=xg.device)
        for j0 in range(0, N, chunk):
            j1 = min(N, j0 + chunk)
            torch.bmm(A3, Bm[:, :, j0:j1], out=XT[:, :, j0:j1])
        del A3, Bm, PaT, PbT
        if cfg.get("fused", False):
            from .af3t_form import channels_last

            return channels_last(XT)[None]
        return XT.permute(1, 2, 0).contiguous()[None]
    X = torch.empty((1, N, N, H), dtype=PaT.dtype, device=xg.device)
    for j0 in range(0, N, chunk):
        j1 = min(N, j0 + chunk)
        Xc = torch.einsum("...ij,...jk->...ik", A3, Bm[:, :, j0:j1])
        X[0, :, j0:j1, :].copy_(Xc.permute(1, 2, 0))
        del Xc
    del A3, Bm, PaT, PbT
    return X


def _forward_replica(xg, m, w, out, cache, gdt, B, N, chunk, eps):
    """Repeat OpenFold's inference path call by call after the input LayerNorm.

    That LayerNorm is row-wise, so running it on the whole tensor is exact. `a` is stored as a
    contiguous [B,H,N,N] tensor, exactly as upstream's row-block writes leave it.

    The output is computed in upstream's column blocks. They step by 256 within each half of z, [0,
    ceil(N/2)) and [ceil(N/2), N), rather than across the whole axis. Column slices of the input are
    made contiguous, as upstream's LayerNorm output is. Each block repeats upstream's `torch.einsum`
    call with the same operand shapes and strides, so the same cuBLAS kernel runs.

    Upstream rotates a z-cache because it writes in place. The update here is out of place, so no
    z-cache is needed and no operation changes.
    """
    import torch

    H = int(w["w_ap"].shape[0])
    C = int(w["w_o"].shape[0])
    pa = _plane(xg, w["w_ag"], w["w_ap"], m, cache, "a", gdt)
    if out:
        a = pa.permute(0, 3, 1, 2).contiguous()
    else:
        a = pa.permute(0, 3, 2, 1).contiguous()
    del pa
    u = torch.empty((B, N, N, C), dtype=gdt, device=xg.device)
    half = N // 2 + N % 2
    bounds = [(j0, min(j0 + chunk, half)) for j0 in range(0, half, chunk)] + [
        (j0, min(j0 + chunk, N)) for j0 in range(half, N, chunk)
    ]
    for j0, j1 in bounds:
        if out:
            xb = xg[:, j0:j1, :, :]
            mb = None if m is None else m[:, j0:j1, :, :]
            pb = _plane(xb, w["w_bg"], w["w_bp"], mb, cache, "b", gdt)
            bv = pb.permute(0, 3, 1, 2).transpose(-1, -2)
        else:
            xb = xg[:, :, j0:j1, :].contiguous()
            mb = None if m is None else m[:, :, j0:j1, :].contiguous()
            pb = _plane(xb, w["w_bg"], w["w_bp"], mb, cache, "b", gdt)
            bv = pb.permute(0, 3, 1, 2)
        Xc = torch.einsum("...ij,...jk->...ik", a, bv)
        del pb, bv
        xc = Xc.permute(0, 2, 3, 1)
        y = _layer_norm(xc, w["ln_out_w"], w["ln_out_b"], eps, cache, "ln_out")
        del Xc, xc
        gdt2 = _gemm_dtype(y)
        ub = _linear(y, w["w_o"], cache, "o", gdt2)
        del y
        g = _linear(xg[:, :, j0:j1, :].contiguous(), w["w_og"], cache, "og", gdt)
        g.sigmoid_()
        ub.mul_(g)
        del g
        u[:, :, j0:j1, :].copy_(ub)
        del ub
    return u


def forward(z, mask, direction, w, eps=1e-5, residual=False, cache=None, chunk=CHUNK, config=None):
    """Apply the triangle multiplicative update to z [B,N,N,c_z].

    Returns the update in the GEMM dtype, or z + update if `residual`.
    """
    import torch

    why = supported(z, mask, w)
    if why:
        raise ValueError("of3_form: " + why)
    cache = cache if cache is not None else {}
    out = str(direction).lower().startswith("out")
    B, N, _, C = z.shape
    x = _layer_norm(z, w["ln_in_w"], w["ln_in_b"], eps, cache, "ln_in")
    gdt = _gemm_dtype(x)
    xg = x if x.dtype == gdt else x.to(gdt)
    m = None if mask is None else mask.unsqueeze(-1)
    cfg = CONFIGS[config or DEFAULT_CONFIG]
    if cfg.get("fused", False):
        try:
            import triton  # noqa: F401
        except ImportError:  # Without triton, run the same operations with ATen kernels.
            cfg = CONFIGS["hm_view"]
    if cfg["planes"] == "replica":
        u = _forward_replica(xg, m, w, out, cache, gdt, B, N, int(chunk), eps)
        if residual:
            return z + u if z.dtype == u.dtype else (z + u.to(z.dtype))
        return u
    if cfg["planes"] == "hm" and B == 1:
        X = _contract_hm(xg, m, w, out, cache, gdt, N, int(chunk), cfg)
    else:
        X = _contract_rows(xg, m, w, out, cache, gdt, B, N, int(chunk))
    y = _layer_norm(X, w["ln_out_w"], w["ln_out_b"], eps, cache, "ln_out")
    del X
    gdt2 = _gemm_dtype(y)
    u = _linear(y, w["w_o"], cache, "o", gdt2)
    del y
    g = _linear(xg, w["w_og"], cache, "og", gdt)
    if (
        cfg.get("fused", False)
        and u.dtype == g.dtype
        and u.dtype in (torch.bfloat16, torch.float16)
        and u.is_contiguous()
        and g.is_contiguous()
    ):
        from .af3t_form import gate_

        gate_(u, g, order=1)
    else:
        g.sigmoid_()
        u.mul_(g)
    del g
    if residual:
        return z + u if z.dtype == u.dtype else (z + u.to(z.dtype))
    return u
