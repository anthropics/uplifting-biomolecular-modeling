"""Patch torch.nn.functional.layer_norm with `exactln`, a bit-exact replica of ATen's CUDA
layer_norm forward, torch 2.12.0.

Supported CUDA calls with at least MIN_NUMEL elements use the replica, and other calls use torch's
layer_norm. A supported call is one over the last dimension whose ATen dispatch is the
vectorized kernel (fp32 or bf16 x, C % 4 == 0, 4 <= C <= 1024). Under bf16 autocast the replica computes in
fp32 with an fp32 output, as autocast does, and it computes outside autocast in the input's dtype
(fp32; or bf16 storage with fp32 arithmetic, ATen's `<BFloat16, float>` instantiation).

The first eager call for each width, dtype, affine setting and layout also runs torch's layer_norm,
and that combination uses the replica only if the bits match.

The replica matches the LayerNorm results of the pinned torch version (2.12.0+cu130); `apply()`
refuses by name on another torch (`torch_version:...`, the carried package's pin) or a compute
capability the core LayerNorm provider does not admit (its word) — the lever steps aside BY NAME
(dispositions()); a missing NVRTC route exits the worker 3 through worker_launch, never a silent
stock run.
"""

import os
import sys
import time
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
NAME = "exactln"
SWITCH = "BOLTZ_EXACTLN"
VARIANTS = ("core",)  # Use the replica bundled with opt_core.
CORE_ROW = "exactln"
LEVERS = ("exactln",)
PACKAGE = "exactln"
MIN_NUMEL = 1 << 20  # Smaller inputs use torch's layer_norm, which launches faster.
RESID_MIN_NUMEL = 1 << 26  # Smaller calls are host-bound, so they skip the fused residual add.
# Compile these fp32 kernels in apply(), since none can be loaded during CUDA graph capture.
PRECOMPILE = {"widths": (64, 128, 256, 384, 512, 768), "affine": (3, 0)}
FUSE_RESID = False  # Set by apply() from BOLTZ_EXACTLN_RESID: fuse the pair residual add with the next LayerNorm.
EXPECTED = (
    "below_min_numel", "capturing_uncompiled", "capturing_unverified", "grad", "cpu", "copied_input", "dtype",
    "resid_probe_unused", "resid_probe_dtype", "resid_site_off", "resid_below_min_numel",
    "resid_u_layout", "resid_u_align", "resid_z_layout",
)  # Expected fallback reasons.
_STATE: Dict[str, Any] = {
    "disabled": {}, "applied": [], "variant": None, "orig": None, "E": None, "served": {}, "fallback": {},
    "fallback_classes": {}, "errors": {}, "calls": 0, "t_apply": None, "facts": {}, "first_error": None,
    "class_ok": {}, "selftest": {},
}
SWITCH_RESID = "BOLTZ_EXACTLN_RESID"  # Enables the fused residual add. Requires BOLTZ_EXACTLN.


def variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    return v if v in VARIANTS else None


def requested(environ=None) -> bool:
    return variant(environ) is not None


def active() -> bool:
    """Return True once apply() has replaced layer_norm."""
    return bool(_STATE["applied"])


def _load_package(v: Optional[str] = None):
    """Import `exactln` from opt_core and register it as sys.modules["exactln"]."""
    if PACKAGE not in sys.modules or not getattr(sys.modules[PACKAGE], "__name__", "").startswith("opt_core."):
        from opt_core.kernels import ln as _LN

        sys.modules[PACKAGE] = _LN.carried_module(CORE_ROW)
    return sys.modules[PACKAGE]


def _provider_word(v: Optional[str] = None, E=None) -> str:
    """Return a label naming the opt_core version that provides the kernel."""
    try:
        import opt_core

        return f"core:opt_core-{opt_core.__version__}"
    except Exception:  # noqa: BLE001
        return "core"


def _cnt(d: Dict[str, int], k: str, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def resid_variant(environ=None) -> Optional[str]:
    env = os.environ if environ is None else environ
    v = env.get(SWITCH_RESID, "").strip().lower()
    return v if v in ("on",) else None


def _bits_equal(a, b) -> bool:
    """Return whether two tensors match in dtype, shape and bits."""
    import torch

    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    it = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}.get(a.dtype)
    if it is None:
        return bool(torch.equal(a, b))
    return bool(torch.equal(a.contiguous().view(it), b.contiguous().view(it)))


def _class_key(kind: str, pl: dict, extra: str = "") -> str:
    lay = "copy" if pl.get("copy") else ("strided" if pl.get("stride_outer") else "contig")
    return f"{kind}:C{pl['C']}:a{pl['affine']}:{pl['tin']}/{pl['tpar']}>{pl['tout']}:{lay}{extra}"


def _selftest(key: str, replica_out, stock_fn) -> bool:
    """Compare replica output with upstream bit for bit and record the result for `key`."""
    ref = stock_fn()
    outs = replica_out if isinstance(replica_out, tuple) else (replica_out,)
    refs = ref if isinstance(ref, tuple) else (ref,)
    ok = len(outs) == len(refs) and all(_bits_equal(o, r) for o, r in zip(outs, refs))
    _STATE["class_ok"][key] = ok
    _STATE["selftest"][key] = "pass" if ok else "MISMATCH"
    if not ok:
        _cnt(_STATE["fallback"], f"bitcmp_mismatch:{key}")
        sys.stderr.write(
            f"[{TAG}] exactln BIT-COMPARE MISMATCH class={key}: falling back to torch layer_norm for this shape for "
            "the rest of the process\n"
        )
    return ok


def face_word(cc, torch_version) -> Optional[str]:
    """Return why `exactln` doesn't support this GPU or torch version, or None."""
    from opt_core.kernels import ln as LN

    try:
        LN.admits(CORE_ROW, tuple(cc), "fp32")
    except LN.Refusal as e:
        return _word(str(getattr(e, "kind", e)))
    pin = getattr(LN.carried_module(CORE_ROW), "TORCH_PIN", None)
    if pin and not str(torch_version).startswith(str(pin)):
        return _word(f"torch_version:{torch_version}!={pin}")
    return None


def _word(text: str) -> str:
    return "_".join(str(text).split())[:80]


def dispositions() -> Dict[str, str]:
    """Return the optimizations skipped on this GPU or torch, with the reason."""
    return dict(_STATE.get("disabled") or {})


def apply(spec: Optional[str] = None) -> List[str]:
    """Patch torch.nn.functional.layer_norm process-wide.

    `spec` overrides BOLTZ_EXACTLN.
    """
    if _STATE["applied"]:
        return list(_STATE["applied"])
    raw = (os.environ.get(SWITCH, "") if spec is None else str(spec)).strip().lower()
    if raw == "on":
        raise RuntimeError(f"{SWITCH}=on is not supported. Use {SWITCH}=core")
    v = variant() if spec is None else (raw if raw in VARIANTS else None)
    if v is None:
        return []
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("no_cuda: exactln requires CUDA, but there is no CUDA device in this process")
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    cc = f"{p.major}{p.minor}"
    word = face_word((p.major, p.minor), torch.__version__)
    if word is not None:  # Unsupported GPU or torch version, so leave layer_norm unpatched.
        _STATE["disabled"] = {lever: word for lever in LEVERS}
        sys.stderr.write(
            f"[{TAG}] {NAME}: not supported on sm_{cc} with torch {torch.__version__} ({word}). Falling back to "
            "torch.nn.functional.layer_norm.\n"
        )
        return []
    try:
        import cuda.bindings  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"no_cuda_bindings: {type(e).__name__}: {e}")
    E = _load_package(v)
    t0 = time.time()
    E.precompile(PRECOMPILE["widths"], dtypes=("float32",), affine=PRECOMPILE["affine"])
    _STATE["facts"] = {
        "precompile_s": round(time.time() - t0, 2),
        "cc": cc,
        "device": p.name,
        "cc_proven": True,
        "torch_pin": getattr(E, "TORCH_PIN", None),
        "provider": _provider_word(v, E),
    }
    orig = F.layer_norm
    served, fallback, errors = _STATE["served"], _STATE["fallback"], _STATE["errors"]
    bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32

    def _layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        _STATE["calls"] += 1
        if not input.is_cuda:
            _cnt(fallback, "cpu")
            return orig(input, normalized_shape, weight, bias, eps)
        if input.numel() < MIN_NUMEL:
            _cnt(fallback, "below_min_numel")
            _cnt(_STATE["fallback_classes"], f"C{input.shape[-1]}:{str(input.dtype).replace('torch.', '')}")
            return orig(input, normalized_shape, weight, bias, eps)
        if torch.is_grad_enabled() and (input.requires_grad or (weight is not None and weight.requires_grad)):
            _cnt(fallback, "grad")
            return orig(input, normalized_shape, weight, bias, eps)
        capturing = torch.cuda.is_current_stream_capturing()
        x, w, b, widen = input, weight, bias, False
        if torch.is_autocast_enabled("cuda"):
            # Match autocast, which runs layer_norm in fp32 on widened inputs.
            if (
                torch.get_autocast_dtype("cuda") != bf16
                or x.dtype == fp16
                or (w is not None and w.dtype == fp16)
                or (b is not None and b.dtype == fp16)
            ):
                _cnt(fallback, "fp16_autocast")
                return orig(input, normalized_shape, weight, bias, eps)
            if x.dtype == bf16:
                widen = True
                if w is not None and w.dtype == bf16:
                    w = w.float()
                if b is not None and b.dtype == bf16:
                    b = b.float()
            elif x.dtype != fp32:
                _cnt(fallback, f"dtype:{x.dtype}".replace("torch.", ""))
                return orig(input, normalized_shape, weight, bias, eps)
            elif (w is not None and w.dtype == bf16) or (b is not None and b.dtype == bf16):
                w = w.float() if w is not None else None
                b = b.float() if b is not None else None
        # Reuse an fp32 LayerNorm already computed by the fused residual pass.
        if _SLOT and not widen and x.dtype == fp32:
            ln = _take_slot(w, b, eps, x, fp32)
            if ln is not None:
                return ln
        refused = None
        try:
            sig = E.call_signature(x, normalized_shape, w, b, widen, None)
            hot = _HOT.get(sig)
            if hot is None:
                pl = E.plan(x, normalized_shape, w, b, widen=widen)
                hot = (pl, _class_key("ln", pl))
                if len(_HOT) < 4096:
                    _HOT[sig] = hot
            pl, ck = hot
            v_ = _STATE["class_ok"].get(ck)
            if v_ is False:
                raise E.Unsupported(f"bitcmp_refused:{ck}")
            if capturing and not E.is_compiled(pl["tin"], pl["tpar"], pl["tout"], pl["C"], pl["affine"]):
                raise E.Unsupported("capturing_uncompiled")
            if capturing and v_ is None:
                raise E.Unsupported("capturing_unverified")
            y = E.layer_norm(x, normalized_shape, w, b, eps, widen=widen, _plan=pl)
            if v_ is None and not _selftest(ck, y, lambda: orig(input, normalized_shape, weight, bias, eps)):
                return orig(input, normalized_shape, weight, bias, eps)
        except E.Unsupported as u:
            refused = u.reason
        except Exception as e:  # noqa: BLE001  # Count the error and fall back to torch's layer_norm.
            k = type(e).__name__
            _cnt(errors, k)
            if _STATE["first_error"] is None:
                _STATE["first_error"] = f"{k}: {e}"
            if errors[k] <= 2:
                sys.stderr.write(
                    f"[{TAG}] exactln: {k}: {e}. Falling back to torch.nn.functional.layer_norm for this call.\n"
                )
            return orig(input, normalized_shape, weight, bias, eps)
        if refused is not None:
            _cnt(fallback, refused)
            return orig(input, normalized_shape, weight, bias, eps)
        key = (
            f"C{pl['C']}:{str(x.dtype).replace('torch.', '')}{'>float32' if widen else ''}:"
            f"{'copy' if pl['copy'] else ('strided' if pl['stride_outer'] else 'contig')}"
        )
        _cnt(served, key)
        return y

    _layer_norm._exactln_orig = orig
    F.layer_norm = _layer_norm
    torch.nn.functional.layer_norm = _layer_norm
    _STATE.update(orig=orig, E=E, variant=v, applied=list(LEVERS), t_apply=time.time())
    global FUSE_RESID
    FUSE_RESID = resid_variant() is not None
    if FUSE_RESID:
        E.precompile_resid(widths=(128,), u_dtypes=("bfloat16",), ln_dtypes=("bfloat16", "float32"), affine=(3,))
        _STATE["applied"] = list(LEVERS) + ["exactln_resid"]
    _STATE["patched"] = ["torch.nn.functional.layer_norm"] + _fuse_pair_bias_ln(torch) + _register_resid_fuser()
    if os.environ.get("BOLTZ_LEVERS_VERBOSE", "1") == "1":
        print(
            f"[{TAG}] exactln APPLIED variant={v} precompiled={len(E.facts()['kernels'])} kernels in "
            f"{_STATE['facts']['precompile_s']}s (disk_hits={E.facts()['disk_hits']}) on {p.name} (sm_{cc}) "
            f"torch {torch.__version__}",
            flush=True,
        )
    return list(_STATE["applied"])


def _register_resid_fuser() -> List[str]:
    """Set boltz_trunk_levers.RESID_FUSER now, or when that module is imported."""
    if not FUSE_RESID:
        return []
    name = "boltz_trunk_levers"

    def _set(mod):
        if hasattr(mod, "RESID_FUSER"):
            mod.RESID_FUSER = resid_fuser
            _STATE["fuser_registered"] = True

    if name in sys.modules:
        _set(sys.modules[name])
        return [f"{name}.RESID_FUSER"]
    import importlib.abc
    import importlib.machinery

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                _set(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
    return [f"{name}.RESID_FUSER (on import)"]


def remove() -> None:
    if not _STATE["applied"]:
        return
    import torch.nn.functional as F

    F.layer_norm = _STATE["orig"]
    if _STATE.get("orig_apb_init") is not None:
        import boltz.model.layers.attentionv2 as AV2

        AV2.AttentionPairBias.__init__ = _STATE["orig_apb_init"]
    _STATE["applied"] = []


_SLOT: Dict[str, Any] = {}  # LayerNorm output precomputed by resid_fuser for the next matching layer_norm call.
_HOT: Dict[tuple, Any] = {}  # Maps a call signature to (plan, class key).


_PREF: Dict[Any, Any] = {}  # Maps a call site to the dtype of its cached LayerNorm output, or "off".


def _site_key(z, transpose_ln, ln_autocast, site=None):
    return (str(site or ""), int(z.shape[-1]), int(z.numel() // z.shape[-1]), bool(transpose_ln), bool(ln_autocast))


def _version(t):
    """Return the tensor's version counter, or None for an inference-mode tensor."""
    try:
        return t._version
    except Exception:  # noqa: BLE001
        return None


def resid_fuser(z, u, next_ln, transpose_ln: bool = False, ln_autocast: bool = True, site=None):
    """Return `z + u` from the fused kernel, or None if the caller should fall back.

    Errors are counted, not raised.
    """
    try:
        return _resid_fuser_impl(z, u, next_ln, transpose_ln, ln_autocast, site)
    except Exception as e:  # noqa: BLE001
        k = type(e).__name__
        _cnt(_STATE["errors"], k)
        if _STATE["first_error"] is None:
            _STATE["first_error"] = f"resid_fuser {k}: {e}"
            sys.stderr.write(f"[{TAG}] exactln resid_fuser: {k}: {e}. Falling back to the original residual add.\n")
        _SLOT.clear()
        return None


def _resid_fuser_impl(z, u, next_ln, transpose_ln: bool = False, ln_autocast: bool = True, site=None):
    """Compute `z + u` and cache the LayerNorm of the sum in `_SLOT` for the next block."""
    import torch

    E = _STATE["E"]
    if E is None or not _STATE["applied"] or not FUSE_RESID:
        return None
    fb = _STATE["fallback"]
    if _SLOT:  # The last cached output went unused. Switch its call site to fp32, or stop fusing there.
        k_ = _SLOT.get("site")
        was = _SLOT.get("dtype")
        _SLOT.clear()
        nxt = torch.float32 if was == torch.bfloat16 else "off"
        if _PREF.get(k_) != "off":
            _PREF[k_] = nxt
            _cnt(fb, "resid_probe_unused")
        else:
            _cnt(fb, "resid_ln_unused")
    if z.numel() < RESID_MIN_NUMEL:
        _cnt(fb, "resid_below_min_numel")
        _STATE["calls"] -= 1
        return None
    site = _site_key(z, transpose_ln, ln_autocast, site)
    if _PREF.get(site) == "off":
        _cnt(fb, "resid_site_off")
        return None
    if not (
        z.is_cuda
        and z.dtype == torch.float32
        and u.dtype in (torch.bfloat16, torch.float32)
        and tuple(u.shape) == tuple(z.shape)
    ):
        _cnt(fb, "resid_form")
        return None
    if z.numel() < MIN_NUMEL:
        _cnt(fb, "below_min_numel")
        _cnt(_STATE["fallback_classes"], f"resid:C{z.shape[-1]}:{str(z.dtype).replace('torch.', '')}")
        return None
    if torch.is_grad_enabled() and (z.requires_grad or u.requires_grad):
        _cnt(fb, "grad")
        return None
    w, b, eps = getattr(next_ln, "weight", None), getattr(next_ln, "bias", None), float(getattr(next_ln, "eps", 1e-5))
    _STATE["calls"] += 1
    pref = _PREF.get(site)
    ln_dtype = (
        pref
        if pref in (torch.bfloat16, torch.float32)
        else ((torch.bfloat16 if int(z.shape[-1]) == 128 else torch.float32) if ln_autocast else torch.float32)
    )
    try:
        ck = (
            f"resid:C{z.shape[-1]}:a{(1 if w is not None else 0) | (2 if b is not None else 0)}:u="
            f"{str(u.dtype).replace('torch.', '')}"
            f"{'T' if not u.is_contiguous() else 'N'}:ln{'T' if transpose_ln else 'N'}>"
            f"{str(ln_dtype).replace('torch.', '')}"
        )
        v_ = _STATE["class_ok"].get(ck)
        if v_ is False:
            raise E.Unsupported(f"bitcmp_refused:{ck}")
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and v_ is None:
            raise E.Unsupported("capturing_unverified")
        z_new, ln = E.resid_layer_norm(
            z if z.is_contiguous() else z.contiguous(),
            u,
            w,
            b,
            eps,
            ln_transposed=bool(transpose_ln),
            ln_dtype=ln_dtype,
            precompiled_only=capturing,
        )
        if v_ is None:
            orig = _STATE["orig"]
            C_ = int(z.shape[-1])

            def _stock():
                zs = z + u
                xs = zs.transpose(-2, -3) if transpose_ln else zs
                return zs, orig(xs, (C_,), w, b, eps).to(ln_dtype)

            if not _selftest(ck, (z_new, ln), _stock):
                _STATE["calls"] -= 1
                return None
    except E.Unsupported as ex:
        _cnt(fb, ex.reason)
        _STATE["calls"] -= 1
        return None
    except Exception as e:  # noqa: BLE001
        k = type(e).__name__
        _cnt(_STATE["errors"], k)
        if _STATE["first_error"] is None:
            _STATE["first_error"] = f"{k}: {e}"
        return None
    _SLOT.update(
        ptr=z_new.data_ptr(),
        shape=tuple(z_new.shape),
        transposed=bool(transpose_ln),
        w=(w.data_ptr() if w is not None else 0),
        b=(b.data_ptr() if b is not None else 0),
        eps=eps,
        ln=ln,
        version=_version(z_new),
        dtype=ln_dtype,
        site=site,
    )
    _cnt(
        _STATE["served"],
        f"resid:C{z.shape[-1]}:{'lnT' if transpose_ln else 'lnN'}:"
        f"{'uT' if not u.is_contiguous() else 'uN'}>{str(ln_dtype).replace('torch.', '')}@{site[0] or '-'}",
    )
    return z_new


def _take_slot(w, b, eps, x, want_dtype):
    """Return the cached LayerNorm from `_SLOT` if it matches this call, else None."""
    if not _SLOT:
        return None
    try:
        return _take_slot_impl(w, b, eps, x, want_dtype)
    except Exception:  # noqa: BLE001
        _SLOT.clear()
        return None


def _take_slot_impl(w, b, eps, x, want_dtype):
    import torch

    transposed = x.dim() >= 3 and x.stride(-3) < x.stride(-2)
    shape = tuple(x.shape) if not transposed else tuple(x.shape[:-3]) + (x.shape[-2], x.shape[-3], x.shape[-1])
    hit = (
        _SLOT["ptr"] == x.data_ptr()
        and _SLOT["shape"] == shape
        and _SLOT["transposed"] == transposed
        and x.dtype == torch.float32
        and _SLOT["w"] == (w.data_ptr() if w is not None else 0)
        and _SLOT["b"] == (b.data_ptr() if b is not None else 0)
        and _SLOT["eps"] == float(eps)
        and _version(x) == _SLOT["version"]
        and (x.is_contiguous() if not transposed else x.transpose(-2, -3).is_contiguous())
    )
    if not hit:
        return None
    parked = _SLOT["dtype"]
    site = _SLOT.get("site")
    if parked == want_dtype:
        ln = _SLOT["ln"]
        _SLOT.clear()
        _cnt(_STATE["served"], "resid_ln_taken")
        return ln
    # Cached output is fp32 but bf16 is wanted. Cast it, and cache bf16 for this site from now on.
    if parked == torch.float32 and want_dtype == torch.bfloat16:
        ln = _SLOT["ln"].to(torch.bfloat16)
        _SLOT.clear()
        _PREF[site] = torch.bfloat16
        _cnt(_STATE["served"], "resid_ln_taken_cast")
        return ln
    _SLOT.clear()  # A cached bf16 output can't be used for an fp32 call. Cache fp32 for this site from now on.
    _PREF[site] = torch.float32
    _cnt(_STATE["fallback"], "resid_probe_dtype")
    return None


def ln_to_bf16(module, x):
    """Return `module(x).to(torch.bfloat16)`, fusing the cast into the kernel if possible."""
    import torch

    E = _STATE["E"]
    if E is None or not _STATE["applied"]:
        return module(x).to(torch.bfloat16)
    ns = getattr(module, "normalized_shape", None) or getattr(module, "c_in", None)
    w, b, eps = getattr(module, "weight", None), getattr(module, "bias", None), float(getattr(module, "eps", 1e-5))
    if _SLOT and x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
        ln = _take_slot(w, b, eps, x, torch.bfloat16)
        if ln is not None:
            return ln
    _STATE["calls"] += 1
    if not (
        x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and x.dtype in (torch.float32, torch.bfloat16)
        and (w is None or w.dtype == torch.float32)
        and (b is None or b.dtype == torch.float32)
    ):
        _cnt(_STATE["fallback"], "cast_site_form")
        _STATE["calls"] -= 1
        return module(x).to(torch.bfloat16)
    if x.numel() < MIN_NUMEL or (torch.is_grad_enabled() and x.requires_grad):
        _STATE["calls"] -= 1  # The patched layer_norm counts this call.
        return module(x).to(torch.bfloat16)
    widen = x.dtype == torch.bfloat16
    try:
        sig = E.call_signature(x, ns, w, b, widen, torch.bfloat16)
        hot = _HOT.get(sig)
        if hot is None:
            pl = E.plan(x, ns, w, b, widen=widen)
            hot = (pl, _class_key("ln", dict(pl, tout="bfloat16"), ":cast"))
            if len(_HOT) < 4096:
                _HOT[sig] = hot
        pl, ck = hot
        v_ = _STATE["class_ok"].get(ck)
        if v_ is False:
            raise E.Unsupported(f"bitcmp_refused:{ck}")
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not E.is_compiled(pl["tin"], pl["tpar"], "bfloat16", pl["C"], pl["affine"]):
            raise E.Unsupported("capturing_uncompiled")
        if capturing and v_ is None:
            raise E.Unsupported("capturing_unverified")
        y = E.layer_norm(x, ns, w, b, eps, widen=widen, out_dtype=torch.bfloat16, _plan=pl)
        if v_ is None:
            orig = _STATE["orig"]
            nst = (int(ns),) if isinstance(ns, int) else tuple(int(v) for v in ns)
            if not _selftest(ck, y, lambda: orig(x, nst, w, b, eps).to(torch.bfloat16)):
                _STATE["calls"] -= 1
                return module(x).to(torch.bfloat16)
    except E.Unsupported as u:
        _cnt(_STATE["fallback"], u.reason)
        _STATE["calls"] -= 1
        return module(x).to(torch.bfloat16)
    except Exception as e:  # noqa: BLE001
        k = type(e).__name__
        _cnt(_STATE["errors"], k)
        if _STATE["first_error"] is None:
            _STATE["first_error"] = f"{k}: {e}"
        return module(x).to(torch.bfloat16)
    _cnt(
        _STATE["served"],
        f"C{pl['C']}:{str(x.dtype).replace('torch.', '')}>bfloat16:"
        f"{'copy' if pl['copy'] else ('strided' if pl['stride_outer'] else 'contig')}",
    )
    return y


def _fuse_pair_bias_ln(torch):
    """Make AttentionPairBias.proj_z's LayerNorm store bf16 directly under bf16 autocast.

    This avoids writing the [N, N, c_z] fp32 intermediate.
    """
    import boltz.model.layers.attentionv2 as AV2

    nn = torch.nn

    class _PairBiasLayerNorm(nn.LayerNorm):
        def forward(self, x):  # noqa: D401
            # Pairformer sequence attention disables autocast, so it skips this branch.
            if x.is_cuda and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16:
                return ln_to_bf16(_Plain(self), x)
            return nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)

    class _Plain:  # Plain LayerNorm forward, avoiding recursion into the patched forward.
        __slots__ = ("m",)

        def __init__(self, m):
            self.m = m

        def __call__(self, x):
            m = self.m
            return nn.functional.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps)

        def __getattr__(self, k):
            return getattr(self.m, k)

    orig_init = AV2.AttentionPairBias.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        pz = getattr(self, "proj_z", None)
        if (
            isinstance(pz, nn.Sequential)
            and len(pz) >= 2
            and type(pz[0]) is nn.LayerNorm
            and isinstance(pz[1], nn.Linear)
        ):
            pz[0].__class__ = _PairBiasLayerNorm
            _STATE["reclassed"] = _STATE.get("reclassed", 0) + 1

    AV2.AttentionPairBias.__init__ = __init__
    _STATE["orig_apb_init"] = orig_init
    return ["AttentionPairBias.__init__(proj_z[0] -> bf16-storing LayerNorm)"]


def census() -> Dict[str, Any]:
    E = _STATE["E"]
    kstats = dict(E.facts()["stats"]) if E is not None else {}
    fb = dict(_STATE["fallback"])
    if kstats.get("copied_input"):
        # Making an input contiguous, as ATen does, is not a fallback.
        fb_extra = {"copied_input": kstats["copied_input"]}
    else:
        fb_extra = {}
    return {
        "calls": _STATE["calls"],
        "served": dict(_STATE["served"]),
        "served_total": sum(_STATE["served"].values()),
        "fallback": fb,
        "fallback_classes": dict(_STATE["fallback_classes"]),
        "errors": dict(_STATE["errors"]),
        "facts": fb_extra,
        "kernels": (E.facts()["kernels"] if E is not None else []),
        "kernel_stats": kstats,
        "compiles": (E.facts()["compiles"] if E is not None else 0),
        "compile_s": (E.facts()["compile_s"] if E is not None else 0.0),
    }


def unexpected() -> List[str]:
    return sorted(k for k in _STATE["fallback"] if not (k in EXPECTED or k.split(":")[0] in EXPECTED))


def verdict() -> Dict[str, Any]:
    """Report whether the patch was applied and ran without errors or unexpected fallbacks.

    For an ok result, `idle` is True if there were calls but all fell back.
    """
    if not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    if _STATE["errors"]:
        return {"ok": False, "idle": False, "reason": f"errors:{dict(_STATE['errors'])} first={_STATE['first_error']}"}
    un = unexpected()
    if un:
        return {"ok": False, "idle": False, "reason": f"undeclared_fallback:{','.join(un)}"}
    idle = _STATE["calls"] > 0 and sum(_STATE["served"].values()) == 0
    return {
        "ok": True,
        "idle": bool(idle),
        "reason": "no call used the kernel (every call was below MIN_NUMEL or used the original code as expected)"
        if idle
        else None,
    }


def line() -> str:
    st = "on" if _STATE["applied"] else "off"
    c = census()
    sc = _STATE.get("selftest") or {}
    served_ln = sum(n for k, n in _STATE["served"].items() if not k.startswith("resid"))
    return (
        f"LEVER name=exactln state={st} variant={_STATE['variant']} served={served_ln} "
        f"fallback={sum(c['fallback'].values())} errors={sum(c['errors'].values())} "
        f"selftest={sum(1 for v in sc.values() if v == 'pass')}/{len(sc)}pass min_numel={MIN_NUMEL} "
        f"torch_pin={_STATE['facts'].get('torch_pin')} cc={_STATE['facts'].get('cc')} "
        f"cc_proven={_STATE['facts'].get('cc_proven')} provider={_STATE['facts'].get('provider')}"
    )


def resid_line() -> str:
    st = "on" if (FUSE_RESID and _STATE["applied"]) else "off"
    sv = _STATE["served"]
    fused = sum(n for k, n in sv.items() if k.startswith("resid:"))
    taken = sv.get("resid_ln_taken", 0)
    unused = _STATE["fallback"].get("resid_ln_unused", 0)
    reason = (
        ""
        if st == "on"
        else (
            " reason=requires_exactln"
            if resid_variant() and not _STATE["applied"]
            else (" reason=word_absent" if not resid_variant() else "")
        )
    )
    below = _STATE["fallback"].get("resid_below_min_numel", 0)
    return (
        f"LEVER name=exactln_resid state={st} fused={fused} ln_taken={taken} ln_unused={unused} "
        f"below_min_numel={below} min_numel={RESID_MIN_NUMEL} "
        f"registered={bool(_STATE.get('fuser_registered'))}{reason}"
    )


def lines() -> List[str]:
    return [line(), resid_line()]


def report() -> Dict[str, Any]:
    if not _STATE["applied"]:
        return {"applied": [], "line": None, "census": None, "gate": None, "variant": None, "disabled": dispositions()}
    return {
        "applied": list(_STATE["applied"]),
        "variant": _STATE["variant"],
        "line": line(),
        "census": census(),
        "gate": verdict(),
        "min_numel": MIN_NUMEL,
        "torch_pin": _STATE["facts"].get("torch_pin"),
        "expected": list(EXPECTED),
        "facts": dict(_STATE["facts"]),
        "patched": list(_STATE.get("patched") or []),
        "reclassed_pair_bias_ln": int(_STATE.get("reclassed", 0)),
        "fuse_resid": bool(FUSE_RESID),
        "fuser_registered": bool(_STATE.get("fuser_registered")),
        "selftest": dict(_STATE.get("selftest") or {}),
        "lines": lines(),
        "impl": "opt_core.kernels.ln:exactln/exactln_fwd.cu",
        "provider": _STATE["facts"].get("provider"),
    }
