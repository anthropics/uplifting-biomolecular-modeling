"""Faster OpenDDE pair transition under bf16 autocast.

Computes the transition as upstream's own code under bf16 autocast, minus its redundant passes. The
`sep16` path uses the module's own LayerNorm and is bitwise identical to upstream's code for
`Transition` on compute capability 9.0 and 8.0.

`sep16` casts the LayerNorm output to bf16 once. The input projections repeat upstream's cuBLAS bf16
GEMM calls (same M, N, K, dtypes and layouts), so they run the same kernels and give the same bits.
One Triton kernel computes SiLU and the product in fp32, and repeats upstream's rounding to bf16
after each. It calls libdevice's expf, which equals CUDA's expf. The output projection is written in
place. The residual add is done by the caller, or per chunk by transition_into.
"""

__version__ = "0.2.0"
import os, sys, json, torch, torch.nn.functional as F
from opt_core.lost import raise_if_from_a_signal

STATS = {
    "calls": 0,
    "kernel_calls": 0,
    "prov_calls": 0,
    "fallback": 0,
    "fallback_reasons": {},
    "chunks": 0,
    "residual_calls": 0,
}
# Rows per chunk, as in opendde primitives._TRANSITION_FLAT_CHUNK_ROWS (1.0.0 .. 1.1.1), so peak
# memory matches upstream.
_FLAT_CHUNK_ROWS = 262144
CELL = (384, 1536)
VARIANT = "sep16"
try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _ld
    except Exception:  # pragma: no cover
        try:
            from triton.language.extra.cuda import libdevice as _ld
        except Exception:
            _ld = None
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False


def _bind():
    b = sys.modules.get("odde_transition_bind")
    if b is None:
        try:
            import odde_transition_bind as b  # noqa: F811
        except Exception:  # noqa: BLE001
            return None
    return b if b.active() else None


def _note(why):
    STATS["fallback"] += 1
    STATS["fallback_reasons"][why] = STATS["fallback_reasons"].get(why, 0) + 1
    if STATS["fallback"] <= 2 or os.environ.get("FPF_VERBOSE"):
        if not why.startswith("cell-") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(f"[fpf_transition_odde] Falling back to the original implementation: {why}", flush=True)


def _chunks(x2, size):
    if x2.shape[0] > _FLAT_CHUNK_ROWS:
        return x2.split(_FLAT_CHUNK_ROWS, dim=0)
    if size >= 3200:
        return torch.chunk(x2, 8, dim=0)
    return (x2,)


if _HAS_TRITON:

    @triton.jit
    def _silu_mul_kernel(A, B, H, n, BLOCK: tl.constexpr, USE_LD: tl.constexpr):
        pid = tl.program_id(0)
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < n
        a16 = tl.load(A + off, mask=m, other=0.0)
        b16 = tl.load(B + off, mask=m, other=0.0)
        af = a16.to(tl.float32)
        if USE_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        s16 = (af / (1.0 + e)).to(tl.bfloat16)  # Matches F.silu on bf16: compute in fp32, round once.
        h = (b16.to(tl.float32) * s16.to(tl.float32)).to(tl.bfloat16)
        tl.store(H + off, h, mask=m)


def silu_mul16(a16, b16, out=None):
    assert (
        a16.dtype == b16.dtype == torch.bfloat16
        and a16.is_contiguous()
        and b16.is_contiguous()
        and a16.shape == b16.shape
    )
    h = out if out is not None else torch.empty_like(b16)
    n = a16.numel()
    BLOCK = 2048
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](a16, b16, h, n, BLOCK=BLOCK, USE_LD=(_ld is not None), num_warps=4)
    return h


def _w16(module, device):
    c = getattr(module, "_fpf_odde_w16", None)
    wa, wb, wo = module.linear_no_bias_a.weight, module.linear_no_bias_b.weight, module.linear_no_bias.weight
    key = (
        wa.data_ptr(),
        wb.data_ptr(),
        wo.data_ptr(),
        *(w.is_inference() or w._version for w in (wa, wb, wo)),
        str(device),
    )
    if c is None or c["key"] != key:
        with torch.no_grad():
            c = {
                "key": key,
                "wa": wa.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                "wb": wb.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
                "wo": wo.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
            }
        module._fpf_odde_w16 = c
    return c


def _hidden16(module, y16, w):
    # identical cuBLAS calls to autocast's linear(bf16(y), bf16(W))
    a16 = F.linear(y16, w["wa"])
    b16 = F.linear(y16, w["wb"])
    return silu_mul16(a16, b16, out=b16) if _HAS_TRITON else b16.mul_(F.silu(a16, inplace=True))


_UNDECIDED = set()  # Input shapes for which kernel selection failed, so that it isn't tried again.


def _decide(module, x):
    """Ask odde_transition_bind, if enabled, which kernel should handle this call."""
    B = _bind()
    if B is None or (_UNDECIDED and x.shape in _UNDECIDED):
        return None, None
    try:
        return B, B.decide(module, x)
    except Exception as e:  # noqa: BLE001  # Fall back to `sep16` if kernel selection fails.
        raise_if_from_a_signal(e)
        _note(f"provider-decide:{type(e).__name__}")
        _UNDECIDED.add(x.shape)
        return None, None


def forward_sep16(module, x):
    STATS["calls"] += 1
    ok, why = eligible_sep16(module, x)
    if not ok:
        _note(why)
        return module._fpf_odde_orig_forward(x) if hasattr(module, "_fpf_odde_orig_forward") else None
    B, dec = _decide(module, x)
    prov = dec is not None and dec.kind == "provider"
    served = None
    w = _w16(module, x.device)
    other = x.shape[:-1]
    x2 = x.reshape(-1, module.c_in)
    out = torch.empty((x2.shape[0], module.c_in), dtype=torch.bfloat16, device=x.device)
    start = 0
    with torch.autocast("cuda", enabled=False):
        for chunk in _chunks(x2, x.shape[-2]):
            y16 = module.layernorm1(chunk).to(torch.bfloat16)
            if prov:
                try:
                    u16 = B.serve_chunk(module, chunk, y16, dec)
                    rows = u16.shape[0]
                    out[start : start + rows].copy_(u16)
                    del y16, u16
                    start += rows
                    STATS["chunks"] += 1
                    STATS["prov_calls"] += 1
                    served = dec.row
                    continue
                except B.Aside as a:
                    prov = False
                    dec = dec.aside(a.reason)
            h16 = _hidden16(module, y16, w)
            rows = h16.shape[0]
            # Repeat upstream's output GEMM (F.linear's shape and layout) in place to avoid a copy.
            torch.mm(h16, w["wo"].t(), out=out[start : start + rows])
            del y16, h16
            start += rows
            STATS["chunks"] += 1
            STATS["kernel_calls"] += 1
            served = VARIANT
    if B is not None and dec is not None:
        B.note_call(dec, served if served not in (None, VARIANT) else B.SINGLETON)
    return out.reshape(*other, module.c_in)


def transition_into_sep16(module, z):
    """Add the transition output to z in place, chunk by chunk.

    Same result as upstream's single add, since chunks cover disjoint rows.
    """
    STATS["calls"] += 1
    STATS["residual_calls"] += 1
    ok, why = eligible_sep16(module, z)
    if not ok or not z.is_contiguous():
        _note(why or "residual-needs-contiguous-z"); z += (module._fpf_odde_orig_forward(z) if hasattr(module, "_fpf_odde_orig_forward") else module.forward(z)); return z
    B, dec = _decide(module, z)
    prov = dec is not None and dec.kind == "provider"
    served = None
    w = _w16(module, z.device)
    z2 = z.view(-1, module.c_in)
    start = 0
    with torch.autocast("cuda", enabled=False):
        for chunk in _chunks(z2, z.shape[-2]):
            y16 = module.layernorm1(chunk).to(torch.bfloat16)
            if prov:
                try:
                    u16 = B.serve_chunk(module, chunk, y16, dec)
                    rows = u16.shape[0]
                    z2[start : start + rows].add_(u16)
                    del y16, u16
                    start += rows
                    STATS["chunks"] += 1
                    STATS["prov_calls"] += 1
                    served = dec.row
                    continue
                except B.Aside as a:
                    prov = False
                    dec = dec.aside(a.reason)
            h16 = _hidden16(module, y16, w)
            rows = h16.shape[0]
            u16 = torch.mm(h16, w["wo"].t())
            z2[start : start + rows].add_(u16)
            del y16, h16, u16
            start += rows
            STATS["chunks"] += 1
            STATS["kernel_calls"] += 1
            served = VARIANT
    if B is not None and dec is not None:
        B.note_call(dec, served if served not in (None, VARIANT) else B.SINGLETON)
    return z


def eligible_sep16(module, x):
    if not (torch.is_tensor(x) and x.is_cuda):
        return False, "not-cuda"
    if not _HAS_TRITON:
        return False, "no-triton"
    if module.training:
        return False, "training"
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, *module.parameters())):
        return False, "gradient-needed"  # The kernels have no backward pass.
    if (module.c_in, module.linear_no_bias.weight.shape[1]) != CELL:
        return False, f"cell-{module.c_in}-{module.linear_no_bias.weight.shape[1]}"
    for lin in (module.linear_no_bias_a, module.linear_no_bias_b, module.linear_no_bias):
        if getattr(lin, "bias", None) is not None or getattr(lin, "precision", None) is not None:
            return False, "linear-variant"
    if x.dtype == torch.float32:
        if not (torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16):
            return False, "fp32-input-without-bf16-autocast"
    elif x.dtype != torch.bfloat16:
        return False, f"dtype-{x.dtype}"
    return True, ""


eligible = eligible_sep16
forward, transition_into = forward_sep16, transition_into_sep16


def apply(module):
    """Replace module.forward with `forward`, unless already applied."""
    if getattr(module, "_fpf_odde_applied", False):
        return module
    module._fpf_odde_orig_forward = module.forward
    import types

    module.forward = types.MethodType(lambda self, x: forward(self, x), module)
    module._fpf_odde_applied = True
    return module


def describe():
    B = _bind()
    return {
        "version": __version__,
        "cell": CELL,
        "variant": VARIANT,
        "stats": json.loads(json.dumps(STATS)),
        "class": "matches the original module under bf16 autocast (fp32 or bf16 z), using the module's own LayerNorm",
        "provider_word": getattr(B, "WORD", None) if B is not None else None,
    }
