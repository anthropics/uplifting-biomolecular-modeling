"""Fused pair-bias attention for the OF3 Pairformer trunk and confidence head.

Patches `AttentionPairBias.forward` to use a fused attention kernel. Unsupported calls run the
upstream forward. Outputs differ slightly from upstream. With HIGH_PRECISION="override", calls
asking for high-precision attention run on 16-bit operands with fp32 logit accumulation and
softmax statistics.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Callable, Dict, Optional

from opt_core.of3_sampler import dit_rows as DR

PREFIX = "[opt_core/apb_trunk]"
ENV = "OF3_FAMILY_APB_TRUNK"
ENV_MIN = "OF3_FAMILY_APB_TRUNK_MIN_TOKENS"
ENV_PRODUCER = "OF3_FAMILY_APB_TRUNK_PRODUCER"
PRODUCER_DEFAULT = "mm"
PRODUCERS = ("ln_proj", "mm")
CONFLICT_ENV = "OF3T_APB"  # Enables another patch of AttentionPairBias.forward. Setting it with `ENV` is an error.
ENV_HIGH_PRECISION = "OF3_FAMILY_APB_TRUNK_HIGH_PRECISION"  # Overrides HIGH_PRECISION for this process.
ENV_SCOPE = "OF3_FAMILY_APB_TRUNK_SCOPE"
HIGH_PRECISION = "honour"  # How to treat calls that request high-precision attention.
M_APB = None  # Import path of the module defining AttentionPairBias, set by configure().
M_CONF = None
CONF_CLASS = "PairformerEmbedding"
VALUES = ("1",)
HIGH_PRECISION_WORDS = ("honour", "override")
SCOPE_WORDS = ("trunk+confidence", "trunk")
MIN_DEFAULT = 0
CORE_MODULE = DR.APB_CORE_MODULE
FLAGS = (
    "use_deepspeed_evo_attention",
    "use_triton_triangle_kernels",
    "use_lma",
    "use_cueq_triangle_kernels",
    "use_high_precision_attention",
)
KNOWN_KW = FLAGS + ("mask", "s")
CONFIGURABLE = (
    "PREFIX", "ENV", "ENV_MIN", "ENV_HIGH_PRECISION", "ENV_SCOPE", "ENV_PRODUCER", "PRODUCER_DEFAULT", "CONFLICT_ENV",
    "HIGH_PRECISION", "M_APB", "M_CONF",
)


def configure(**kw) -> None:
    """Set module-level options such as env var names and defaults."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        if k == "HIGH_PRECISION" and v not in HIGH_PRECISION_WORDS:
            raise ValueError(
                f"{__name__}.configure: HIGH_PRECISION={v!r} is not one of {'|'.join(HIGH_PRECISION_WORDS)}"
            )
        if k == "PRODUCER_DEFAULT" and v not in PRODUCERS:
            raise ValueError(f"{__name__}.configure: PRODUCER_DEFAULT={v!r} is not one of {'|'.join(PRODUCERS)}")
        globals()[k] = v


# Whether the kernel has ever worked at each shape. If not, it isn't retried, since each try may compile it again.
_WORKS = {}
STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "impl": None,
    "served": 0,
    "served_confidence": 0,
    "fallback": {},
    "errors": {},
    "first": None,
    "min_tokens": MIN_DEFAULT,
    "producer": "headmajor_mm",
    "producer_fallback": {},
    "high_precision": None,
    "scope": "trunk+confidence",
    "conf_depth": 0,
    "high_precision_asked": 0,
    "high_precision_overridden": 0,
}
_CORE: Dict[str, Any] = {"mod": None}
_LNPROJ: Dict[str, Any] = {"mod": None}
_PRODUCER: Dict[str, Optional[Callable]] = {"fn": None}
_ONCE = set()


class Refuse(Exception):
    """Raised to fall back to the upstream forward before the fused kernel runs."""


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if once_key in _ONCE:
            return
        _ONCE.add(once_key)
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def _hp() -> str:
    return STATE["high_precision"] or HIGH_PRECISION


def _words(environ) -> tuple:
    """Return the validated (high_precision, scope) settings from the environment."""
    hp = (environ.get(ENV_HIGH_PRECISION) or "").strip() if ENV_HIGH_PRECISION else ""
    if hp and hp not in HIGH_PRECISION_WORDS:
        raise ValueError(f"{ENV_HIGH_PRECISION}={hp!r} is not one of {'|'.join(HIGH_PRECISION_WORDS)}")
    sc = (environ.get(ENV_SCOPE) or "").strip() if ENV_SCOPE else ""
    if sc and sc not in SCOPE_WORDS:
        raise ValueError(f"{ENV_SCOPE}={sc!r} is not one of {'|'.join(SCOPE_WORDS)}")
    if sc == "trunk" and not M_CONF:
        raise ValueError(f"{ENV_SCOPE}=trunk requires the confidence head module to be set with configure(M_CONF=)")
    return (hp or HIGH_PRECISION), (sc or "trunk+confidence")


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    mt = (environ.get(ENV_MIN) or "").strip()
    if mt and not mt.isdigit():
        raise ValueError(f"{ENV_MIN}={mt!r} is not a non-negative integer token count")
    if (environ.get(CONFLICT_ENV) or "").strip():
        raise ValueError(
            f"{ENV} and {CONFLICT_ENV} both replace the trunk's AttentionPairBias.forward. Set only one of them."
        )
    _words(environ)
    pr = (environ.get(ENV_PRODUCER) or "").strip()
    if pr and pr not in PRODUCERS:
        raise ValueError(f"{ENV_PRODUCER}={pr!r} is not one of {'|'.join(PRODUCERS)}")
    return True


def use_producer(name: str, fn: Optional[Callable]) -> None:
    """Register fn(module, z, dtype) to compute the [*, H, N, N] pair bias.

    Pass None to use headmajor_bias.
    """
    _PRODUCER["fn"] = fn
    STATE["producer"] = name if fn is not None else "headmajor_mm"


def headmajor_bias(module, z, dtype):
    """Compute linear_z(layer_norm_z(z)) as a head-major [*, H, N, N] tensor."""
    import torch

    zn = module.layer_norm_z(z)
    lead = tuple(zn.shape[:-3])
    N1, N2, C = int(zn.shape[-3]), int(zn.shape[-2]), int(zn.shape[-1])
    w = module.linear_z.weight
    H = int(w.shape[0])
    zn3 = zn.reshape((-1, N1 * N2, C))
    if zn3.dtype != dtype:
        zn3 = zn3.to(dtype)
    pb = torch.matmul(w.to(dtype), zn3.transpose(1, 2))  # [B, H, N*N]
    b = getattr(module.linear_z, "bias", None)
    if b is not None:
        pb = pb + b.to(pb.dtype)[None, :, None]
    return pb.view(lead + (H, N1, N2)) if lead else pb.view(H, N1, N2)


def lnproj_bias(module, z, dtype):
    """Compute the pair bias with the fused ln_proj kernel, falling back to headmajor_bias."""
    import torch

    K = _LNPROJ["mod"]
    lz, ln = module.linear_z, module.layer_norm_z
    if (
        K is None
        or getattr(lz, "bias", None) is not None
        or dtype not in (torch.bfloat16, torch.float32)
        or not z.is_cuda
    ):
        why = (
            "no-kernel"
            if K is None
            else "linear-bias"
            if getattr(lz, "bias", None) is not None
            else f"dtype-{dtype}"
            if z.is_cuda
            else "device"
        )
        _count(STATE["producer_fallback"], why)
        return headmajor_bias(module, z, dtype)
    key = (id(lz.weight), id(ln.weight), str(z.device), dtype == torch.float32)
    cache = module.__dict__.setdefault("_apb_lnproj", {})
    P = cache.get(key)
    if P is None:
        try:
            P = K.pack_pair_bias_weights(
                ln.weight.detach(),
                None if getattr(ln, "bias", None) is None else ln.bias.detach(),
                lz.weight.detach(),
                float(getattr(ln, "eps", 1e-5)),
                z.device,
                dot_fp32=(dtype == torch.float32),
            )
        except K.Unsupported as e:
            _count(STATE["producer_fallback"], "pack:" + e.reason)
            return headmajor_bias(module, z, dtype)
        cache.clear()
        cache[key] = P
    z4 = z if z.dim() == 4 else z.reshape((-1,) + tuple(z.shape[-3:])) if z.dim() > 4 else z.unsqueeze(0)
    try:
        # [B, H, N, N] view of a buffer with padded rows.
        pb = K.pair_bias(
            z4, P, out_layout="bhij", out_dtype=dtype, **({"float16": True} if z.dtype == torch.float16 else {})
        )
    except K.Unsupported as e:
        _count(STATE["producer_fallback"], e.reason)
        return headmajor_bias(module, z, dtype)
    lead = tuple(z.shape[:-3])
    return pb.view(lead + tuple(pb.shape[1:])) if z.dim() > 4 else pb if z.dim() == 4 else pb[0]


def _select_producer(environ) -> None:
    """Register lnproj_bias if it is selected and available, unless a producer is already set."""
    want = (environ.get(ENV_PRODUCER) or "").strip() or PRODUCER_DEFAULT
    if want != "ln_proj" or _PRODUCER["fn"] is not None:
        return
    try:
        from opt_core.kernels import route
        import importlib

        route("ln_proj")
        _LNPROJ["mod"] = importlib.import_module("ln_proj")
    except ImportError as e:
        _log(
            f"ln_proj kernel unavailable ({type(e).__name__}: {e}), falling back to the module's LayerNorm and a "
            "head-major GEMM for the pair bias"
        )
        return
    use_producer("ln_proj", lnproj_bias)


def _core():
    if _CORE["mod"] is None:
        C, why = DR.resolve_apb_core("auto")
        if C is None:
            raise RuntimeError(
                f"{PREFIX} {CORE_MODULE} is unavailable ({why}). Set {ENV} to an empty value, or reinstall opt_core "
                "at the version required in opt/pyproject.toml."
            )
        _CORE["mod"] = C
    return _CORE["mod"]


_PLAN: Dict[tuple, tuple] = {}
_PLAN_MAX = 1024


def plan(module, a, z, mask, flags: dict):
    """Check whether the fused path supports this call, caching the (ok, reason) result."""
    import torch

    in_conf = STATE["conf_depth"] > 0
    mha = getattr(module, "mha", None)
    key = (
        id(module),
        getattr(mha, "c_hidden", None),
        getattr(mha, "no_heads", None),
        module.training,
        torch.is_grad_enabled(),
        getattr(getattr(module, "linear_z", None), "precision", None),
        a.shape,
        a.dtype,
        a.device,
        None if z is None else (z.shape, z.dtype, z.device),
        None if mask is None else (mask.shape, mask.device),
        DR.compute_dtype(a),
        tuple(sorted((k, bool(v)) for k, v in flags.items())),
        STATE["min_tokens"],
        _hp(),
        STATE["scope"],
        in_conf,
    )
    hit = _PLAN.get(key)
    if hit is not None:
        return hit
    verdict = _plan(module, a, z, mask, flags)
    if len(_PLAN) >= _PLAN_MAX:
        _PLAN.clear()
    _PLAN[key] = verdict
    return verdict


def _plan(module, a, z, mask, flags: dict):
    import torch

    if STATE["scope"] == "trunk" and STATE["conf_depth"] > 0:
        return False, "scope:confidence"
    for k, v in flags.items():
        if v and not (k == "use_high_precision_attention" and _hp() == "override"):
            return False, "flag:" + k
    if module.training or torch.is_grad_enabled():
        return False, "grad_enabled"
    if not a.is_cuda:
        return False, "device:not_cuda"
    if z is None:
        return False, "no_pair"
    cd = DR.compute_dtype(a)
    if cd not in (torch.bfloat16, torch.float16):
        return False, "dtype:%s" % str(cd).replace("torch.", "")
    if a.dim() < 2 or z.dim() < 3:
        return False, "rank"
    N = int(a.shape[-2])
    if N < STATE["min_tokens"]:
        return False, "gated:min_tokens"
    if int(z.shape[-2]) != N or int(z.shape[-3]) != N:
        return False, "shape:z"
    mha = getattr(module, "mha", None)
    if (
        mha is None
        or not hasattr(mha, "_prep_qkv")
        or not hasattr(mha, "linear_o")
        or getattr(module, "linear_z", None) is None
        or getattr(module, "layer_norm_z", None) is None
        or getattr(module, "layer_norm_a", None) is None
    ):
        return False, "module_layout"
    # The head-major GEMM would ignore a per-layer precision override.
    if getattr(module.linear_z, "precision", None) is not None:
        return False, "linear_precision"
    if int(getattr(mha, "c_hidden", 0)) > 64 or int(getattr(mha, "c_hidden", 0)) < 1:
        return False, "head_dim:%s" % getattr(mha, "c_hidden", "?")
    S = 1
    for d in a.shape[:-2]:
        S *= int(d)
    SB = 1
    for d in z.shape[:-3]:
        SB *= int(d)
    if SB not in (1, S):
        return False, "shape:z_lead"
    if mask is not None:
        if int(mask.shape[-1]) != N:
            return False, "shape:mask"
        try:
            torch.broadcast_shapes(tuple(mask.shape), tuple(a.shape[:-1]))
        except RuntimeError:
            return False, "shape:mask_lead"
    return True, ""


def served_forward(module, a, z, mask, high_precision_asked: bool = False):
    """Run the fused attention and return the module output [*, N, c_q]."""
    C = _core()
    mha = module.mha
    lead = tuple(a.shape[:-2])
    N = int(a.shape[-2])
    H = int(mha.no_heads)
    D = int(mha.c_hidden)
    S = 1
    for d in lead:
        S *= int(d)
    cd = DR.compute_dtype(a)
    a_ln = module.layer_norm_a(a)
    fn = _PRODUCER["fn"]
    pb = fn(module, z, cd) if fn is not None else headmajor_bias(module, z, cd)
    if tuple(pb.shape[-3:]) != (H, N, N):
        raise Refuse("producer_shape")
    pb = pb.reshape((-1, H, N, N))  # [SB, H, N, N], SB in {1, S}
    km = None
    if mask is not None:
        mlead = 1
        for d in mask.shape[:-1]:
            mlead *= int(d)
        km = mask.reshape(1, N) if mlead == 1 else mask.expand(tuple(a.shape[:-1])).reshape(S, N)
    # q is already scaled by 1/sqrt(D), so the kernel uses scale=1.0.
    q, k, v = mha._prep_qkv(a_ln, a_ln, apply_scale=True)
    q4, k4, v4 = (t.reshape((S, H, N, D)) for t in (q, k, v))
    g = mha.linear_g(a_ln) if getattr(mha, "linear_g", None) is not None else None
    g3 = g.reshape((S, N, H * D)) if g is not None else None
    o = C.pair_bias_attention(
        q4,
        k4,
        v4,
        pb,
        km,
        gate=g3,
        num_samples=S,
        num_heads=H,
        layout="shnd",
        scale=1.0,
        inf=float(getattr(module, "inf", 1e9)),
    )  # [S, N, H*D]
    if high_precision_asked:
        STATE["high_precision_asked"] += 1
        STATE["high_precision_overridden"] += 1
    if STATE["conf_depth"] > 0:
        STATE["served_confidence"] += 1
    if STATE["first"] is None:
        STATE["first"] = "a%s:%s:S%d:H%d:N%d:D%d:bias%s:%s:hp%d" % (
            tuple(a.shape), str(cd).replace("torch.", ""), S, H, N, D, tuple(pb.shape),
            "x".join(str(int(x)) for x in pb.stride()), int(bool(high_precision_asked)),
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                "first optimized call a=%s %s heads=%dx%d samples=%d bias=%s strides=%s producer=%s"
                % (tuple(a.shape), cd, H, D, S, tuple(pb.shape), tuple(pb.stride()), STATE["producer"])
            )
    return mha.linear_o(o.view(lead + (N, H * D)))


def _patch(mod) -> bool:
    APB = mod.AttentionPairBias
    if getattr(APB.forward, "_of3opt_apb_trunk", False):
        return False
    orig = APB.forward

    def forward(self, a, z, *args, **kw):
        stock = lambda: orig(self, a, z, *args, **kw)  # noqa: E731
        if STATE["state"] != "on" or type(self) is not APB or getattr(self, "use_ada_layer_norm", False):
            return stock()  # Subclasses and the diffusion transformer's AdaLN variant are not handled here.
        mask = kw.get("mask")
        flags = {k: kw.get(k, False) for k in FLAGS}
        unknown = (
            sorted(k for k in kw if k not in KNOWN_KW)
            + (["positional_args"] if args else [])
            + (["s"] if kw.get("s") is not None else [])
        )
        try:
            ok, why = (False, "kwargs:" + ",".join(unknown)) if unknown else plan(self, a, z, mask, flags)
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            ok, why = False, "plan_error:%s" % type(e).__name__
        if not ok:
            _count(STATE["fallback"], why)
            _log(
                "call a=%s: falling back to the original forward (fallback:%s)" % (tuple(a.shape), why),
                once_key=("fb", why),
            )
            return stock()
        if _WORKS.get(a.shape) is False:
            return stock()
        try:
            out = served_forward(self, a, z, mask, high_precision_asked=bool(flags["use_high_precision_attention"]))
            _WORKS[a.shape] = True
            STATE["served"] += 1
            return out
        except Refuse as e:
            why = str(e) or "refused"
        except _core().Unsupported as e:
            why = "core:%s" % getattr(e, "event", "unsupported")
        except Exception as e:  # noqa: BLE001  # Inputs are untouched, so the upstream forward can rerun the call.
            from ..oom import is_oom

            if is_oom(e):
                raise
            why = "error:%s" % type(e).__name__
            _WORKS.setdefault(a.shape, False)
            _count(STATE["errors"], why)
            _log(
                "optimized code path raised %r on a=%s, falling back to the original forward (%s)"
                % (e, tuple(a.shape), why),
                once_key=("err", why),
            )
        _count(STATE["fallback"], why)
        _log(
            "call a=%s: falling back to the original forward (fallback:%s)" % (tuple(a.shape), why),
            once_key=("fb", why),
        )
        return stock()

    forward._of3opt_apb_trunk = True
    forward.__wrapped__ = orig
    APB.forward = forward
    return True


def _patch_conf(mod) -> bool:
    """Wrap CONF_CLASS.forward to track calls made inside the confidence head."""
    cls = getattr(mod, CONF_CLASS, None)
    if cls is None:
        raise RuntimeError(f"{PREFIX} {getattr(mod, '__name__', mod)} has no {CONF_CLASS}")
    if getattr(cls.forward, "_of3opt_apb_trunk_conf", False):
        return False
    orig = cls.forward

    def forward(self, *args, **kw):
        STATE["conf_depth"] += 1
        try:
            return orig(self, *args, **kw)
        finally:
            STATE["conf_depth"] -= 1

    forward._of3opt_apb_trunk_conf = True
    forward.__wrapped__ = orig
    cls.forward = forward
    return True


def census_line() -> str:
    core_c = None
    try:
        core_c = _CORE["mod"].census() if _CORE["mod"] is not None else None
    except Exception:  # noqa: BLE001
        pass
    return (
        f"{PREFIX} LEVER name=apb_trunk state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" impl={STATE['impl']} min_tokens={STATE['min_tokens']} served={STATE['served']} "
        f"served_confidence={STATE['served_confidence']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'} "
        f"producer={STATE['producer']} producer_fallback="
        f"{','.join('%s:%d' % kv for kv in sorted(STATE['producer_fallback'].items())) or 'none'} "
        f"high_precision={_hp()} scope={STATE['scope']} high_precision_asked={STATE['high_precision_asked']} "
        f"high_precision_overridden={STATE['high_precision_overridden']}"
        + (f" core_census={core_c}" if core_c is not None else "")
        + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Patch AttentionPairBias.forward class-wide. Idempotent."""
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_APB:
        raise RuntimeError(f"{PREFIX} not configured: the kit adapter must call configure(M_APB=) before install")
    C = _core()
    STATE["min_tokens"] = int((environ.get(ENV_MIN) or "").strip() or MIN_DEFAULT)
    hp, scope = _words(environ)
    STATE["high_precision"] = hp if hp != HIGH_PRECISION else None
    STATE["scope"] = scope
    _select_producer(environ)
    import importlib

    if M_CONF:
        _patch_conf(importlib.import_module(M_CONF))
    _patch(importlib.import_module(M_APB))
    STATE["state"] = "on"
    STATE["impl"] = getattr(C.kernel(), "__file__", None)
    STATE["installed"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: optimized AttentionPairBias.forward for the pairformer "
            f"({'trunk and confidence head' if scope != 'trunk' else 'trunk'} instances"
            f"{'' if scope != 'trunk' else '; confidence head calls use the original forward (scope:confidence)'}), "
            f"using {CORE_MODULE}.pair_bias_attention from {STATE['impl']}. min_tokens={STATE['min_tokens']} "
            f"producer={STATE['producer']} high_precision={hp} scope={scope}"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
