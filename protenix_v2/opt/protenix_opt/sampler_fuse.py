"""Install fused Triton kernels for the diffusion transformer's elementwise chains.

Calls under autocast, or with operands that are not fp32 and contiguous, run the upstream code.

Numerics: bitwise vs upstream's chains — fp32 (the sampler runs with autocast disabled), libdevice
`expf` and IEEE division as ATen's CUDA kernels compute them, no FMA contraction
(`dit_fuse.py` docstring).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional

from . import _core  # noqa: F401  # Makes opt_core importable when the package is not installed.
from .report import TAG

ENV = "PTX_SAMPLER_FUSE"
TARGET = "runner.inference"
CLASS, METHOD = "InferenceRunner", "__init__"
STRATEGY = "LOCAL.dit_fused_kernels"
MARK = "DIT_FUSE:"
LEVERS = "ada,gate,res,swiglu"
KIT = "DIT_FUSE"
TOOLS = "tools"
_STATE: Dict[str, Any] = {"on": False, "patch": None, "patched": False, "models": 0, "report": None, "error": None}
KERNELS = ("ada_tail", "res_gate", "swiglu", "attn_gate")
KINDS = ("ada", "gate", "res", "swiglu")
SITE_KINDS = ("ada", "gate", "block")
SITE_MODULE = "dit_fuse_patch"
_REGIME: Dict[str, Any] = {
    "keyed": False,
    "gated": 0,
    "stock_calls": {k: 0 for k in SITE_KINDS},
    "offsig_calls": {k: 0 for k in KINDS},
}


def from_env(environ=None) -> bool:
    """Return whether PTX_SAMPLER_FUSE enables the fused kernels."""
    v = (environ if environ is not None else os.environ).get(ENV)
    if v is None or v == "" or v == "0":
        return False
    if v == "1":
        return True
    raise ValueError(
        f"{ENV}={v!r}: expected 1 (enable fused elementwise kernels in the diffusion transformer), 0 or unset"
    )


def tools_dir() -> str:
    from . import kits

    return os.path.join(kits.kit_dir(KIT), TOOLS)


def _import_patch_module():
    """Import dit_fuse_patch with its directory on sys.path, since it imports dit_fuse by bare name."""
    d = tools_dir()
    if not os.path.isfile(os.path.join(d, "dit_fuse_patch.py")):
        raise RuntimeError(
            f"sampler_fuse: {d}/dit_fuse_patch.py not found. Expected the DIT_FUSE files in {os.path.dirname(d)}"
        )
    if d not in sys.path:
        sys.path.insert(0, d)
    import dit_fuse_patch  # noqa: E402

    return dit_fuse_patch


def install_on(runner) -> None:
    """Install the fused kernels on the runner's built model."""
    mod = _import_patch_module()
    try:
        rep = mod.install(runner.model, levers=LEVERS)
        key_kernels(kernel_module(mod))
        _REGIME["gated"] += gate_sites(mod._dm(runner.model))
    except Exception as e:
        _STATE["error"] = repr(e)
        sys.stderr.write(f"{TAG} sampler_fuse: dit_fuse_patch.install failed: {e!r}\n")
        sys.stderr.flush()
        raise
    _STATE["models"] += 1
    _STATE["patched"] = True
    _STATE["report"] = {k: v for k, v in dict(rep).items() if k != "cfg"}
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(f"{TAG} sampler_fuse: installed levers={LEVERS} sites={_sites(_STATE['report'])}\n")
        sys.stderr.flush()


def in_signature(*tensors) -> bool:
    """Return whether every non-None tensor is fp32 and contiguous."""
    import torch

    return all(t is None or (t.dtype == torch.float32 and t.is_contiguous()) for t in tensors)


def _stock_ada_tail(a_n, x1, x2):
    import torch

    return torch.sigmoid(x1) * a_n + x2


def _stock_res_gate(gl, x, res=None, _kind="res"):
    import torch

    out = torch.sigmoid(gl) * x
    return out + res if res is not None else out


def _stock_swiglu(x, y):
    import torch.nn.functional as F

    return F.silu(x) * y


def _stock_attn_gate(o, g_logits):
    import torch

    H, C = o.shape[-3], o.shape[-1]  # o is [..., H, N, C], g_logits is [..., N, H*C].
    og = o.transpose(-2, -3) * torch.sigmoid(g_logits).view(g_logits.shape[:-1] + (H, C))
    return og.reshape(og.shape[:-2] + (H * C,))


STOCK_EXPRESSIONS = {
    "ada_tail": ("ada", _stock_ada_tail),
    "res_gate": ("res", _stock_res_gate),
    "swiglu": ("swiglu", _stock_swiglu),
    "attn_gate": ("gate", _stock_attn_gate),
}


def regime_dispatch(name: str, fused):
    """Wrap a fused kernel to run the upstream expression on unsupported operands."""
    kind0, stock = STOCK_EXPRESSIONS[name]

    def entry(*args, **kwargs):
        if in_signature(*[a for a in args if a is not None and hasattr(a, "dtype")]):
            return fused(*args, **kwargs)
        kind = kwargs.get("_kind", kind0) if name == "res_gate" else kind0
        _REGIME["offsig_calls"][kind] = _REGIME["offsig_calls"].get(kind, 0) + 1
        return stock(*args, **kwargs)

    entry.__name__ = f"{name}_keyed"
    entry.__wrapped__ = fused
    entry._sampler_fuse_keyed = True
    return entry


def kernel_module(patch_module):
    df = getattr(patch_module, "DF", None) or sys.modules.get("dit_fuse")
    if df is None or any(not callable(getattr(df, n, None)) for n in KERNELS):
        raise RuntimeError(
            f"sampler_fuse: cannot import kernel module dit_fuse with entry points {KERNELS} from "
            f"{getattr(patch_module, '__file__', patch_module)}"
        )
    return df


def key_kernels(df) -> bool:
    if all(getattr(getattr(df, n, None), "_sampler_fuse_keyed", False) for n in KERNELS):
        _REGIME["keyed"] = True
        return False
    for n in KERNELS:
        f = getattr(df, n)
        if not getattr(f, "_sampler_fuse_keyed", False):
            setattr(df, n, regime_dispatch(n, f))
    _REGIME["keyed"] = True
    return True


def bf16_regime() -> bool:
    """Return whether CUDA autocast is enabled."""
    import torch

    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:  # Older torch takes no device argument.
        return bool(torch.is_autocast_enabled())


def regime_gate(kind: str, site_fn, stock_fn):
    """Wrap a patched method to fall back to upstream when autocast is on."""

    def site(*args, **kwargs):
        if bf16_regime():
            _REGIME["stock_calls"][kind] = _REGIME["stock_calls"].get(kind, 0) + 1
            return stock_fn(*args, **kwargs)
        return site_fn(*args, **kwargs)

    site.__wrapped__ = site_fn
    site._sampler_fuse_gated = kind
    return site


SITE_ATTRS = {"forward": None, "_wrap_up": "gate"}


def gate_sites(diffusion_module) -> int:
    """Apply `regime_gate` to dit_fuse_patch's `forward` and `_wrap_up`, returning the count."""
    n = 0
    for m in diffusion_module.modules():
        for attr, kind in SITE_ATTRS.items():
            fn = m.__dict__.get(attr)
            if fn is None or getattr(fn, "_sampler_fuse_gated", None) or getattr(fn, "__module__", None) != SITE_MODULE:
                continue
            k = kind or ("ada" if type(m).__name__ == "AdaptiveLayerNorm" else "block")
            stock = getattr(type(m), attr).__get__(m, type(m))
            m.__dict__[attr] = regime_gate(k, fn, stock)
            n += 1
    return n


def regime_stock_calls() -> Dict[str, int]:
    return {k: int(_REGIME["stock_calls"].get(k, 0)) for k in SITE_KINDS}


def offsig_calls() -> Dict[str, int]:
    return {k: int(_REGIME["offsig_calls"].get(k, 0)) for k in KINDS}


def regime_word(fused: Dict[str, int], stock: Dict[str, int]) -> str:
    f, s_ = sum(fused.values()), sum(stock.values())
    if s_ == 0:
        return "fp32"
    return "bf16" if f == 0 else "fp32+bf16"


def _sites(rep: Optional[dict]) -> Dict[str, int]:
    rep = rep or {}
    return {
        "ada": int(rep.get("n_ada") or 0),
        "gate": int(rep.get("n_gate") or 0),
        "res": int(rep.get("n_res_apb") or 0),
        "swiglu": int(rep.get("n_ctb") or 0),
    }


def install() -> str:
    """Register the runner hook and return a status string."""
    from . import runner_seam

    _STATE["on"] = True
    runner_seam.add("sampler_fuse", install_on)
    _STATE["patch"] = runner_seam.arm()
    return f"{MARK}{LEVERS}({'patched' if _STATE['patch'].state == 'installed' else 'armed'})"


def calls() -> Dict[str, int]:
    df = sys.modules.get("dit_fuse")
    c = (getattr(df, "STATS", {}) or {}).get("calls") if df is not None else None
    return {k: int(v) for k, v in dict(c or {}).items()}


def stock_chain_calls() -> int:
    df = sys.modules.get("dit_fuse")
    v = (getattr(df, "STATS", {}) or {}).get("fallback") if df is not None else None
    return int(v or 0)


def evidence() -> list:
    st = state()
    s = st["sites"]
    c = st["calls"]
    r = st["regime_stock_calls"]
    return (
        [("models", st["models"])]
        + [(k, s[k]) for k in ("ada", "gate", "res", "swiglu")]
        + [(f"calls_{k}", c[k]) for k in sorted(c)]
        + [
            ("stock_chain_calls", st["stock_chain_calls"]),
            ("fused_calls", st["fused_calls"]),
            ("gated_sites", st["gated_sites"]),
        ]
        + [(f"regime_stock_{k}", r[k]) for k in SITE_KINDS]
        + [
            ("regime_stock_calls", sum(r.values())),
            ("offsig_calls", sum(st["offsig_calls"].values())),
            ("regime", st["regime"]),
        ]
    )


def state() -> dict:
    """Return counters and install status for the end-of-run report."""
    patch = _STATE["patch"]
    patched = _STATE["patched"] or (patch is not None and patch.state == "installed")
    c, r = calls(), regime_stock_calls()
    return {
        "on": _STATE["on"],
        "patched": patched,
        "models": _STATE["models"],
        "sites": _sites(_STATE["report"]),
        "report": _STATE["report"],
        "calls": c,
        "fused_calls": sum(c.values()),
        "stock_chain_calls": stock_chain_calls(),
        "regime_stock_calls": r,
        "offsig_calls": offsig_calls(),
        "regime": regime_word(c, {**r, **{"offsig_" + k: v for k, v in offsig_calls().items()}}),
        "gated_sites": _REGIME["gated"],
        "keyed": _REGIME["keyed"],
        "error": _STATE["error"],
        "tools": tools_dir() if _STATE["on"] else None,
    }
