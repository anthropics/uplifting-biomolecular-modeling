"""Fused pair Transition forward (LayerNorm, SwiGLU MLP, residual) as one sm_90a CUDA kernel.

Loads a prebuilt cubin. On other GPUs, or if loading or the self-test fails, callers use the default
forward. Rounding differs slightly from upstream, so do not use this kernel in `exact` mode.
The kernel is forward only. The caller's autograd node supplies the backward.
"""

import collections
import os

import torch

import ef2_t16_nvjit as ef2_nvjit

NAME = "ef2_t16_transition"
VERSION = "transition_cute.1.0"
STATS = collections.Counter()
_BF16 = torch.bfloat16
BH, NSLOT = 64, 5  # Hidden units per chunk and weight-ring slots. Must match the .cuh.
# x tile, weight ring, mbarriers and 1 KB alignment slack.
SMEM_BYTES = 128 * 256 * 2 + NSLOT * (BH * 256 * 2) + (4 + 2 * NSLOT) * 8 + 1024
D_PAIR, HIDDEN = 256, 1024
SOURCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ef2_t16")
_STATE = dict(kernel=None, src=None, nsm=None, loadcheck=None, engaged=None, reason=None, reason_text=None, device=None)


def _source():
    if _STATE["src"] is None:
        p = os.path.join(SOURCE_DIR, "ef2_transition_cute.cuh")
        with open(p) as f:
            _STATE["src"] = f.read()
    return _STATE["src"]


def nvrtc_sources():
    return [
        dict(
            tag=f"ef2_transition_cute {VERSION}",
            src=_source(),
            name="ef2_transition_cute.cu",
            macros=None,
            opts=(),
            spill_free=True,
        )
    ]


def kernel():
    """Return the kernel, loading the cubin and running the self-test on first use."""
    k = _STATE["kernel"]
    if k is None:
        dev = ef2_nvjit.require_device(SMEM_BYTES, who=NAME)
        spec = nvrtc_sources()[0]
        cub = ef2_nvjit.shipped_cubin(
            spec["src"], spec["name"], macros=spec["macros"], opts=spec["opts"], tag=spec["tag"]
        )
        k = ef2_nvjit.Kernel(cub, "ef2_transition", smem_bytes=SMEM_BYTES)
        _STATE["kernel"], _STATE["nsm"] = k, dev.multi_processor_count
        STATS["compiles"] += int(cub.source in ("compiled", "memory"))
        STATS["builds"] += 1
        _STATE["loadcheck"] = canary(k, expect=(cub.manifest or {}).get("canary_digest"))
    return k


# The row counts give many tiles per CTA and a partial last tile.
CANARY = dict(rows=(147461, 262147), launches=50, rounds_of=10, seed=20260911, tol=0.0625)


def canary_operands(M, seed, dev):
    import types

    g = torch.Generator(device="cpu")
    g.manual_seed(seed + M)
    H = 1024
    x = torch.randn(M, 256, generator=g).to(dev, _BF16)
    norm = types.SimpleNamespace(
        weight=(1.0 + 0.1 * torch.randn(256, generator=g)).to(dev),
        bias=(0.05 * torch.randn(256, generator=g)).to(dev),
        eps=1e-5,
    )
    ffn = types.SimpleNamespace(
        w12=types.SimpleNamespace(weight=(torch.randn(2 * H, 256, generator=g) / 16.0).to(dev)),
        w3=types.SimpleNamespace(weight=(torch.randn(256, H, generator=g) / 32.0).to(dev)),
        hidden_features=H,
    )
    return x, norm, ffn


def _worse(worst, x):
    """Return the running maximum, keeping NaN once seen."""
    return x if (x != x or (worst == worst and x > worst)) else worst


def canary(k=None, expect=None):
    """Check that the kernel is deterministic and close to reference_recipe().

    Raises NvjitUnavailable on failure.
    """
    import hashlib

    k = k or kernel()
    dev = torch.device("cuda", torch.cuda.current_device())
    nsm = _STATE["nsm"] or torch.cuda.get_device_properties(dev).multi_processor_count
    h = hashlib.sha256()
    passes = 0
    worst_r = 0.0
    worst_f = 0.0
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        for M in CANARY["rows"]:
            x, norm, ffn = canary_operands(M, CANARY["seed"], dev)
            pack = pack_transition(norm, ffn)
            grid_x, n_tiles = grid_for(M, nsm)
            tmx = ef2_nvjit.TensorMap(x, dims=[256, M], strides_bytes=[512], box=[64, 64], swizzle=128)

            def launch(out):
                k(
                    (grid_x, 1, 1), (384, 1, 1), tmx, pack["tmW12"], pack["tmW3"], x, out, pack["ln_w"], pack["ln_b"],
                    int(M), int(n_tiles), float(pack["eps"]), 1,
                )

            gold = torch.empty_like(x)
            launch(gold)
            torch.cuda.synchronize(dev)
            d_recipe = 0.0
            d_fp32 = 0.0
            for i in range(0, M, 65536):  # Chunk rows so the [rows, 2048] intermediates stay small.
                sl = slice(i, min(M, i + 65536))
                d_recipe = _worse(
                    d_recipe, (gold[sl].float() - reference_recipe(x[sl], norm, ffn).float()).abs().max().item()
                )
                d_fp32 = max(
                    d_fp32, (gold[sl].float() - reference_fp32(x[sl], norm, ffn, master=False)).abs().max().item()
                )
            if not (d_recipe <= CANARY["tol"]):
                raise ef2_nvjit.NvjitUnavailable(
                    f"{NAME}: canary FAILED on {torch.cuda.get_device_name(dev)} at {M} rows: max error "
                    f"{d_recipe:.4g} > {CANARY['tol']} (cubin {k.cubin_sha256[:12]}). Falling back to the "
                    "default transition kernels."
                )
            worst_r = max(worst_r, d_recipe)
            worst_f = max(worst_f, d_fp32)
            R = CANARY["rounds_of"]
            bufs = [torch.empty_like(x) for _ in range(R)]
            flags = torch.zeros(R, dtype=torch.int64, device=dev)
            done = 0
            while done < CANARY["launches"]:
                for b in bufs:  # Launch back to back with no host sync or other work in between.
                    launch(b)
                for i, b in enumerate(bufs):
                    flags[i] += (b != gold).any()
                done += R
            torch.cuda.synchronize(dev)
            nbad = int(flags.sum().item())
            if nbad:
                raise ef2_nvjit.NvjitUnavailable(
                    f"{NAME}: canary FAILED on {torch.cuda.get_device_name(dev)} at {M} rows: {nbad} of {done} "
                    f"launches differ from launch 0 (cubin {k.cubin_sha256[:12]}), so the kernel is not "
                    "deterministic. Falling back to the default transition kernels."
                )
            passes += done + 1
            h.update(gold.cpu().contiguous().view(torch.uint8).numpy().tobytes())
            del bufs, gold, pack, x
    digest = h.hexdigest()
    return dict(
        word=f"pass:{passes}",
        passes=passes,
        max_abs_recipe=worst_r,
        max_abs_fp32=worst_f,
        digest=digest,
        bitwise=(None if not expect else digest == expect),
        rows="/".join(str(m) for m in CANARY["rows"]),
    )


def _check_ptr_arg(name, t, dtype, shape=None):
    """Raise unless t is a contiguous CUDA tensor of the given dtype and shape."""
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != dtype
        or not t.is_cuda
        or not t.is_contiguous()
        or (shape is not None and tuple(t.shape) != tuple(shape))
    ):
        raise RuntimeError(
            f"{NAME}: kernel argument {name}: expected contiguous CUDA {dtype} "
            f"{tuple(shape) if shape is not None else ''}, got {type(t).__name__} {getattr(t, 'dtype', None)} "
            f"{tuple(getattr(t, 'shape', ()))} cuda={getattr(t, 'is_cuda', None)}"
        )


def pack_transition(norm, ffn):
    H = ffn.hidden_features
    if H != 1024:
        raise RuntimeError(f"{NAME}: hidden_features {H} not supported (the kernel supports 1024)")
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        W12 = ffn.w12.weight.detach().to(dtype=_BF16, copy=True).contiguous()
        W3 = ffn.w3.weight.detach().to(dtype=_BF16, copy=True).contiguous()
        ln_w = norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        ln_b = (
            norm.bias.detach().to(dtype=torch.float32, copy=True) if norm.bias is not None else torch.zeros_like(ln_w)
        ).contiguous()
    return _pack_tensors(W12, W3, ln_w, ln_b, float(norm.eps))


def _pack_tensors(W12, W3, ln_w, ln_b, eps):
    H = HIDDEN
    _check_ptr_arg("W12", W12, _BF16, (2 * H, 256))
    _check_ptr_arg("W3", W3, _BF16, (256, H))
    _check_ptr_arg("ln_w", ln_w, torch.float32, (256,))
    _check_ptr_arg("ln_b", ln_b, torch.float32, (256,))
    tmW12 = ef2_nvjit.TensorMap(W12, dims=[256, 2 * H], strides_bytes=[512], box=[64, BH], swizzle=128)
    tmW3 = ef2_nvjit.TensorMap(W3, dims=[H, 256], strides_bytes=[2 * H], box=[BH, 256], swizzle=128)
    return dict(W12=W12, W3=W3, ln_w=ln_w, ln_b=ln_b, tmW12=tmW12, tmW3=tmW3, H=H, eps=float(eps))


_TMX_CACHE = collections.OrderedDict()


def _tmx(x2d):
    """Return a TMA descriptor for x2d, cached by (address, rows).

    The cache holds no tensor references, so activations are not kept alive.
    """
    key = (x2d.data_ptr(), x2d.shape[0])
    tm = _TMX_CACHE.get(key)
    if tm is None:
        tm = ef2_nvjit.TensorMap(
            x2d, dims=[256, x2d.shape[0]], strides_bytes=[512], box=[64, 64], swizzle=128, keep=False
        )
        _TMX_CACHE[key] = tm
        while len(_TMX_CACHE) > 256:
            _TMX_CACHE.popitem(last=False)
    else:
        _TMX_CACHE.move_to_end(key)
    return tm


def grid_for(M, nsm):
    n_tiles = (M + 127) // 128
    return min(n_tiles, max(int(nsm), 1)), n_tiles


def transition_cute(x2d, pack, out=None, residual=True):
    """Return x + Transition(x), or Transition(x) if not residual, for x2d [M, 256] bf16."""
    M, K = x2d.shape
    _check_ptr_arg("x", x2d, _BF16, (M, 256))
    k = kernel()
    if out is None:
        out = torch.empty_like(x2d)
    _check_ptr_arg("out", out, _BF16, (M, 256))
    if M < 1 or out.data_ptr() == x2d.data_ptr():
        raise RuntimeError(
            f"{NAME}: M={M}, in-place={out.data_ptr() == x2d.data_ptr()} (the kernel supports "
            "only M >= 1, out of place)"
        )
    _check_ptr_arg("ln_w", pack["ln_w"], torch.float32, (256,))
    _check_ptr_arg("ln_b", pack["ln_b"], torch.float32, (256,))
    grid_x, n_tiles = grid_for(M, _STATE["nsm"])
    k(
        (grid_x, 1, 1), (384, 1, 1), _tmx(x2d), pack["tmW12"], pack["tmW3"], x2d, out, pack["ln_w"], pack["ln_b"],
        int(M), int(n_tiles), float(pack["eps"]), (1 if residual else 0),
    )
    STATS["calls"] += 1
    return out


def reference_fp32(x, norm, ffn, master=True):
    xf = x.float()
    w = (lambda t: t.detach().float()) if master else (lambda t: t.detach().to(_BF16).float())
    xn = torch.nn.functional.layer_norm(
        xf, (xf.shape[-1],), w(norm.weight), w(norm.bias) if norm.bias is not None else None, norm.eps
    )
    x12 = xn @ w(ffn.w12.weight).t()
    x1, x2 = x12.split(ffn.hidden_features, dim=-1)
    return xf + (torch.nn.functional.silu(x1) * x2) @ w(ffn.w3.weight).t()


def reference_recipe(x, norm, ffn):
    """Emulate the kernel in PyTorch, including its bf16 rounding."""
    xf = x.float()
    lw = norm.weight.detach().float()
    lb = norm.bias.detach().float() if norm.bias is not None else torch.zeros_like(lw)
    mu = xf.mean(-1, keepdim=True)
    var = ((xf - mu) ** 2).mean(-1, keepdim=True)
    xh = ((xf - mu) * torch.rsqrt(var + norm.eps) * lw + lb).to(_BF16).float()
    x12 = xh @ ffn.w12.weight.detach().to(_BF16).float().t()
    a, b = x12.split(ffn.hidden_features, dim=-1)
    h = (torch.nn.functional.silu(a) * b).to(_BF16).float()
    return (xf + h @ ffn.w3.weight.detach().to(_BF16).float().t()).to(_BF16)


def _reason_word(e) -> str:
    t = str(e)
    if " is sm_" in t and "only" in t:
        import re

        m = re.search(r" is (sm_\d+);", t)
        return f"not_sm_90:{m.group(1) if m else 'other'}"
    for needle, word in (
        ("no CUDA device", "no_cuda"),
        ("dynamic shared memory", "smem"),
        ("cuda.bindings", "no_cuda_bindings"),
        ("no shipped cubin", "cubin_absent"),
        ("file is absent", "cubin_absent"),
        ("source key", "cubin_source_key"),
        ("sha256", "cubin_sha256"),
        ("acceptable build", "cubin_manifest"),
        ("reports regs=", "cubin_device_record"),
        ("reports spill_bytes=", "cubin_device_record"),
        ("local memory", "cubin_local_memory"),
        ("canary FAILED", "canary_failed"),
        ("CUDA driver error", "driver_error"),
    ):
        if needle in t:
            return word
    return "load_failed"


def engage() -> dict:
    """Load and self-test the kernel once per process, before CUDA-graph capture.

    NvjitUnavailable is recorded rather than raised, and live() then returns False.
    """
    if _STATE["engaged"] is None:
        try:
            if torch.cuda.is_available():
                _STATE["device"] = torch.cuda.get_device_name(torch.cuda.current_device()).replace(" ", "_")
            kernel()
            _STATE["engaged"], _STATE["reason"], _STATE["reason_text"] = True, None, None
        except ef2_nvjit.NvjitUnavailable as e:
            _STATE["engaged"], _STATE["reason"], _STATE["reason_text"] = False, _reason_word(e), str(e)
            _STATE["kernel"] = None
    return describe()


def live() -> bool:
    return _STATE["engaged"] is True and _STATE["kernel"] is not None


def servable_weights(w) -> bool:
    try:
        W12, W3, lw, lb = w["W12"], w["W3"], w["LN_W32"], w["LN_B32"]
    except (KeyError, TypeError):
        return False
    return (
        tuple(W12.shape) == (2 * HIDDEN, D_PAIR)
        and tuple(W3.shape) == (D_PAIR, HIDDEN)
        and tuple(lw.shape) == (D_PAIR,)
        and tuple(lb.shape) == (D_PAIR,)
        and W12.dtype == _BF16
        and W3.dtype == _BF16
        and lw.dtype == torch.float32
        and lb.dtype == torch.float32
        and all(t.is_cuda and t.is_contiguous() for t in (W12, W3, lw, lb))
    )


def pack_kd3(w, eps):
    return _entry(w, eps)["pack"]


def _entry(w, eps):
    """Return cached packed weights and forward function, rebuilt when w["ver"] changes."""
    ent = w.get("t16_pack")
    if ent is not None and ent.get("ver") == w.get("ver"):
        return ent
    pack = _pack_tensors(w["W12"], w["W3"], w["LN_W32"], w["LN_B32"], float(eps)) if servable_weights(w) else None
    fwd = None
    if pack is not None:

        def fwd(x2d, _pack=pack):
            return transition_cute(x2d, _pack, residual=True)

    ent = dict(ver=w.get("ver"), pack=pack, fwd=fwd)
    w["t16_pack"] = ent
    STATS["packs"] += int(pack is not None)
    return ent


def forward_for(w, eps):
    """Return a fused forward function for weights w, or None to use the default forward."""
    if not live():
        STATS["fallthrough_not_live"] += 1
        return None
    fwd = _entry(w, eps)["fwd"]
    if fwd is None:
        STATS["fallthrough_shape"] += 1
    return fwd


def kernel_evidence():
    k = _STATE.get("kernel")
    ev = k.evidence() if k is not None else {}
    lc = _STATE.get("loadcheck")
    if lc:
        ev["canary"] = (
            f"{lc['word']}:"
            f"{'bitwise' if lc.get('bitwise') else ('unrecorded' if lc.get('bitwise') is None else 'differs')}:"
            f"{lc['digest'][:12]}:max_abs={lc['max_abs_recipe']:.3g}"
        )
    return ev


def stats() -> dict:
    fb = {k[len("fallthrough_") :]: int(v) for k, v in STATS.items() if k.startswith("fallthrough_") and v}
    return dict(served=int(STATS.get("calls", 0)), fallback=fb, packs=int(STATS.get("packs", 0)))


def describe() -> dict:
    state = "on" if live() else ("stepped_aside" if _STATE["engaged"] is False else "off")
    return dict(
        name=NAME,
        state=state,
        reason=_STATE["reason"],
        reason_text=_STATE["reason_text"],
        version=VERSION,
        device=_STATE["device"],
        kernel=kernel_evidence(),
        **stats(),
    )


def reset() -> None:
    _STATE.update(kernel=None, nsm=None, loadcheck=None, engaged=None, reason=None, reason_text=None, device=None)
    _TMX_CACHE.clear()
    STATS.clear()
