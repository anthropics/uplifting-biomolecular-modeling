"""Use opt_core's bit-exact exactln kernel for large ESMFold2 LayerNorm calls.

exactln is an NVRTC-compiled replica of ATen's `vectorized_layer_norm_kernel` forward. The match is
established only on compute capability 9.0 and 8.0. For bf16 input under autocast, exactln widens to
fp32 in registers instead of first materializing an fp32 copy.
"""

import collections
import sys
import time
import types

import torch
import torch.nn.functional as F

LEVERS = ("xln",)
MIN_CORE = (0, 5, 28, 0)
FLOOR_ROWS = 4096  # Below this many rows, ATen's kernel is faster.
MIN_C, MAX_C = 4, 1024
EXCLUDE_PREFIXES = (
    "_esmc.",
    "language_model.model.",
    "structure_head.diffusion_module.token_transformer.",
    "structure_head.diffusion_module.s_step_norm",
    "structure_head.diffusion_module.token_norm",
)
PRECOMPILE = {  # Widths to compile before CUDA graph capture, keyed by (input, weight, output) dtype.
    ("float32", "float32", "float32"): (128, 256, 384, 512),
    ("bfloat16", "float32", "float32"): (128, 256),
}
AFFINE_BOTH = 3

STATS = collections.Counter()  # Counts of calls handled by exactln and of fallback reasons.
_STATE = {"on": False, "refusal": None, "sites": {}, "patched": [], "facts": {}, "install_s": None, "E": None}


class XlnUnavailable(RuntimeError):
    def __init__(self, reason):
        super().__init__(f"ef2_xln: the xln optimization is not supported in this environment: {reason}")
        self.reason = reason


def _slug(s):
    return str(s).strip().replace(" ", "_").replace("=", ":")[:80]


def _core_version():
    import opt_core

    parts = []
    for p in str(getattr(opt_core, "__version__", "0")).split(".")[:4]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts), str(getattr(opt_core, "__version__", "?"))


def _autocast_state():
    try:
        en = torch.is_autocast_enabled("cuda")
        return en, (torch.get_autocast_dtype("cuda") if en else None)
    except TypeError:
        en = torch.is_autocast_enabled()
        return en, (torch.get_autocast_gpu_dtype() if en else None)


def _site_family(name):
    for fam, key in (
        ("msa_encoder", "msa_encoder."),
        ("parcae", "parcae_input_norm"),
        ("base_z", "language_model.base_z"),
        ("confidence", "confidence_head."),
        ("conditioning", "structure_head.diffusion_module.conditioning."),
        ("atom", "atom"),
    ):
        if key in name:
            return fam
    return "other"


def eligible_sites(model):
    """Return (name, module) for each LayerNorm that `install` patches."""
    out = []
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.LayerNorm):
            continue
        if any(name.startswith(p) for p in EXCLUDE_PREFIXES):
            continue
        shape = tuple(m.normalized_shape)
        if len(shape) != 1:
            continue
        C = int(shape[-1])
        if C % 4 or C < MIN_C or C > MAX_C:
            continue
        if m.weight is None or m.bias is None:
            continue
        out.append((name, m))
    return out


def _xln_forward(self, input):
    """Run exactln on large CUDA fp32 or bf16 inputs when supported, else F.layer_norm."""
    C = int(self.normalized_shape[-1])
    if not input.is_cuda:
        STATS["not_cuda"] += 1
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
    rows = input.numel() // C if C else 0
    if rows < FLOOR_ROWS:
        STATS["below_floor"] += 1
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
    w, b = self.weight, self.bias
    if torch.is_grad_enabled():  # exactln has no backward pass.
        STATS["grad"] += 1
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
    ac, ac_dtype = _autocast_state()
    x = input
    if x.dtype == torch.bfloat16:
        if ac or w.dtype == torch.float32:  # As under autocast, return fp32 output for bf16 input.
            widen = True
            if w.dtype != torch.float32:
                w, b = w.float(), b.float()
        else:
            widen = False
    elif x.dtype == torch.float32:
        widen = False
        if w.dtype != torch.float32:
            if not ac:
                STATS["dtype:mixed"] += 1
                return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
            w, b = w.float(), b.float()
    else:
        STATS["dtype:" + str(x.dtype).replace("torch.", "")] += 1
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
    E = _STATE["E"]
    try:
        y = E.layer_norm(x, (C,), w, b, self.eps, widen=widen)
    except E.Unsupported as e:
        STATS["fallback:" + _slug(getattr(e, "reason", type(e).__name__))] += 1
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)
    STATS["served"] += 1
    return y


def _refuse(reason, strict):
    _STATE["on"] = False
    _STATE["refusal"] = reason
    print(
        f"[ef2_xln] xln optimization unavailable, falling back to the original LayerNorm: {reason}",
        file=sys.stderr,
        flush=True,
    )
    if strict:
        raise XlnUnavailable(reason)
    return describe()


def install(model, xln=True, strict=False, precompile=True):
    """Patch eligible LayerNorms to use exactln and precompile its kernels.

    On an unsupported setup, patch nothing and record the reason, or raise XlnUnavailable if strict.
    """
    if not xln:
        return describe()
    t0 = time.time()
    ver, ver_s = _core_version()
    if ver < MIN_CORE:
        return _refuse(f"core_below_0.5.28.0:{ver_s}", strict)
    try:
        from opt_core.kernels import ln as LN  # noqa: F401
        from opt_core.kernels.ln import exactln as E
    except Exception as e:  # noqa: BLE001
        return _refuse("import:opt_core.kernels.ln:" + type(e).__name__, strict)
    if not torch.cuda.is_available():
        return _refuse("no_cuda", strict)
    try:
        dev = next(
            (p.device for p in model.parameters() if p.is_cuda), torch.device("cuda", torch.cuda.current_device())
        )
    except Exception:  # noqa: BLE001
        dev = torch.device("cuda", torch.cuda.current_device())
    cc = torch.cuda.get_device_capability(dev)
    ccw = f"{cc[0]}.{cc[1]}"
    proven = tuple(str(c) for c in getattr(LN, "EXACTLN_PROVEN_CC", ("9.0", "8.0")))
    if ccw not in proven:
        return _refuse(f"cc:{ccw}_not_proven", strict)
    try:
        import cuda.bindings.nvrtc  # noqa: F401
        import cuda.bindings.driver  # noqa: F401
    except Exception:  # noqa: BLE001
        return _refuse("import:cuda.bindings(nvrtc)", strict)
    sites = eligible_sites(model)
    if not sites:
        return _refuse("no_sites", strict)
    _STATE["E"] = E
    if precompile:
        try:
            with torch.cuda.device(dev):
                for (tin, tpar, tout), widths in PRECOMPILE.items():
                    for C in widths:
                        E._compile(tin, tpar, tout, int(C), AFFINE_BOTH, E._rows_per_warp(int(C)))
        except Exception as e:  # noqa: BLE001
            return _refuse("compile:" + type(e).__name__ + ":" + _slug(str(e))[:60], strict)
    fams = collections.Counter()
    for name, m in sites:
        m.forward = types.MethodType(_xln_forward, m)
        _STATE["patched"].append(m)
        fams[_site_family(name)] += 1
    _STATE["sites"] = dict(fams)
    try:
        _STATE["facts"] = dict(E.facts())
    except Exception:  # noqa: BLE001
        _STATE["facts"] = {}
    _STATE["on"] = True
    _STATE["refusal"] = None
    _STATE["install_s"] = round(time.time() - t0, 2)
    _STATE["cc"] = ccw
    _STATE["core"] = ver_s
    return describe()


def uninstall(model=None):
    """Restore the class forward on patched modules."""
    for m in _STATE["patched"]:
        try:
            del m.forward
        except AttributeError:
            pass
    _STATE["patched"] = []
    _STATE["on"] = False
    return describe()


def levers_on():
    return {"xln": bool(_STATE["on"])}


def refusal():
    return _STATE["refusal"]


def stats():
    out = {"xln_sites": int(sum(_STATE["sites"].values())) if _STATE["sites"] else 0}
    fb = 0
    for k, v in STATS.items():
        if k == "served":
            out["xln_served"] = int(v)
        elif k == "below_floor":
            out["xln_below_floor"] = int(v)
        else:
            fb += int(v)
            out["xln_" + k.replace(":", "_").replace(".", "_")] = int(v)
    out.setdefault("xln_served", 0)
    out.setdefault("xln_below_floor", 0)
    out["xln_fallback"] = fb
    return out


def evidence():
    f = _STATE.get("facts") or {}
    return {
        "sites": int(sum((_STATE["sites"] or {}).values())),
        "floor_rows": FLOOR_ROWS,
        "core": str(_STATE.get("core") or "?"),
        "kernels": len(f.get("kernels") or ()),
        "cc": str(_STATE.get("cc") or "?"),
        "provider": "opt_core.kernels.ln.exactln",
    }


def describe():
    return {
        "levers": levers_on(),
        "refusal": _STATE["refusal"],
        "sites": dict(_STATE["sites"] or {}),
        "floor_rows": FLOOR_ROWS,
        "install_s": _STATE["install_s"],
        "kernels": list((_STATE.get("facts") or {}).get("kernels") or ()),
        "torch_pin": (_STATE.get("facts") or {}).get("torch_pin"),
        "stats": stats(),
    }
