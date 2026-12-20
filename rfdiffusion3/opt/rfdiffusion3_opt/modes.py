"""Defines the modes and the environment variables that each one sets.

Set the variables before importing `rfd3.model`. The optimizations do not support classifier-free
guidance, low-memory mode or the symmetry sampler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from opt_core.modes import ModeError, ModeTable, mode_argument

MODES: Tuple[str, ...] = ("exact", "fast", "off")  # Must match _autoload.MODES.
DEFAULT_MODE = "fast"
TABLE = ModeTable(
    modes=MODES,
    default=DEFAULT_MODE,
    unknown_message=lambda v: f"'{str(v).strip().lower()}' is not a mode ({'|'.join(MODES)})",
)
VARIANTS: Tuple[str, ...] = ("design",)
KIT_SWITCH = "RFD3_HOIST"
KIT_FZT_SWITCH = "RFD3_FZT"
KIT_GRAPH_SWITCH = "RFD3_CUDAGRAPH"
KIT_COMPILE_SWITCH = "RFD3_COMPILE"
KIT_GATHER_SWITCH = "RFD3_GATHER_ATTN"
KIT_TOKEN_SDPA_SWITCH = "RFD3_TOKEN_SDPA"
KIT_INIT_CHUNK_SWITCH = "RFD3_INIT_CHUNK"
KIT_INIT_CHUNK_MODULE = "rfd3.model.layers.layer_utils"
KIT_PARTS = ("pll", "downcast", "valid", "where", "dedup")
KIT_HOIST_MODULE = "rfd3.model.hoist"
KIT_FZT_MODULE = "rfd3.model.layers.layer_utils"
KIT_GRAPH_MODULE = "rfd3.model.cudagraph_sampler"


@dataclass(frozen=True)
class KitMode:
    name: str
    env: Dict[str, str]
    tier: str  # Agreement with upstream: `exact` or `tolerance`.
    kit_class: str
    default: bool = False
    doc: str = ""


KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode(
        "exact",
        {KIT_SWITCH: "1", KIT_FZT_SWITCH: "1", KIT_GRAPH_SWITCH: "1", KIT_INIT_CHUNK_SWITCH: "1"},
        "exact",
        "Can reproduce the original's designs",
        default=DEFAULT_MODE == "exact",
        doc="cached step-invariant results, a fused transition kernel and a CUDA graph",
    ),
    "fast": KitMode(
        "fast",
        {
            KIT_SWITCH: "1",
            KIT_FZT_SWITCH: "1",
            KIT_GRAPH_SWITCH: "1",
            KIT_INIT_CHUNK_SWITCH: "1",
            KIT_COMPILE_SWITCH: "1",
            KIT_TOKEN_SDPA_SWITCH: "1",
            KIT_GATHER_SWITCH: "1",
        },
        "tolerance",
        "Small numerical differences from the original",
        default=DEFAULT_MODE == "fast",
        doc="exact mode's optimizations, plus torch.compile and faster attention kernels",
    ),
}

from .routes import (
    COMPILE_REFUSED,
    COMPILE_UNDER_EXACT,
    COMPILE_UNDER_FAST,
    KERNEL_ACCELERATORS,
    ROUTES,
    Route,  # noqa: E402,F401
    route_of,
    route_refusal,
)


CFG_KEY = "inference_sampler.use_classifier_free_guidance"
CFG_SCALE_KEY = "inference_sampler.cfg_scale"
LOWMEM_KEY = "low_memory_mode"
SAMPLER_KIND_KEY = "inference_sampler.kind"
SYMMETRY_KIND = "symmetry"
STOCK_PATH = "Use --mode off (or RFDIFFUSION3_OPT=off) for this run."
UNSERVED: Dict[str, str] = {  # Upstream features that modes other than `off` cannot run, with the reason.
    "classifier-free guidance": ("it needs two denoiser passes per step"),
    "low_memory_mode": ("the optimizations need the full pair representation in memory"),
    "symmetry sampler": ("the CUDA graph only works with the default sampler"),
}


def unserved_reason(mode: str, feature: str, asked: str) -> str:
    """Return the error message for a feature that the mode does not support."""
    return f"{mode} mode doesn't support this setting: {feature} ({asked}), because {UNSERVED[feature]}. {STOCK_PATH}"


def cfg_active(switch, scale=None) -> bool:
    """Return whether classifier-free guidance is on, as in upstream's RFD3.py:65-67."""
    from .settings import is_true

    if not is_true(switch):
        return False
    if scale is None:
        return True
    try:
        return float(scale) != 1.0
    except (TypeError, ValueError):
        return True


def cfg_requested(tokens_or_kv) -> bool:
    from .settings import kv_of

    kv = kv_of(tokens_or_kv)
    return cfg_active(kv.get(CFG_KEY), kv.get(CFG_SCALE_KEY))


def lowmem_requested(tokens_or_kv) -> bool:
    from .settings import is_true, kv_of

    return is_true(kv_of(tokens_or_kv).get(LOWMEM_KEY))


def symmetry_requested(tokens_or_kv) -> bool:
    from .settings import kv_of

    v = kv_of(tokens_or_kv).get(SAMPLER_KIND_KEY)
    return v is not None and v.strip().strip("'\"").lower() == SYMMETRY_KIND


def line_unserved(tokens, mode: str) -> Optional[str]:
    """Return a message if the design arguments need an unsupported feature, else None."""
    if mode == "off":
        return None
    if cfg_requested(tokens):
        return unserved_reason(mode, "classifier-free guidance", f"{CFG_KEY}=true")
    if lowmem_requested(tokens):
        return unserved_reason(mode, "low_memory_mode", f"{LOWMEM_KEY}=true")
    if symmetry_requested(tokens):
        return unserved_reason(mode, "symmetry sampler", f"{SAMPLER_KIND_KEY}={SYMMETRY_KIND}")
    return None


@dataclass(frozen=True)
class Resolution:
    mode: str
    variant: str
    env: Dict[str, str]
    tier: Optional[str]
    kit_class: Optional[str]
    activation_point: str
    default: bool = False
    notes: Tuple[str, ...] = field(default_factory=tuple)


ACTIVATION_POINT = "environment variables, set before rfd3.model is imported"


def normalize(mode: Optional[str]) -> str:
    m = (mode or "").strip().lower()
    return m or DEFAULT_MODE


def mode_of(cli: Optional[str], environ_value: Optional[str]) -> str:
    """Return the mode from `--mode`, else RFDIFFUSION3_OPT, else the default."""
    return mode_argument(cli, environ_value, TABLE)


def resolve(mode: Optional[str], variant: Optional[str] = None) -> Resolution:
    """Return the environment variables and metadata for a mode.

    Raises ValueError for an unknown mode or variant.
    """
    m = normalize(mode)
    v = (variant or VARIANTS[0]).strip().lower()
    if v not in VARIANTS:
        raise ValueError(f"'{v}' is not a variant ({'|'.join(VARIANTS)})")
    try:
        m = TABLE.check(m)
    except ModeError as e:
        raise ValueError(str(e)) from None
    if m == "off":
        return Resolution("off", v, {}, None, None, "none (runs the original code)")
    km = KIT_MODES[m]
    return Resolution(m, v, dict(km.env), km.tier, km.kit_class, ACTIVATION_POINT, km.default)


def describe_env(env: Dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in env.items()) or "none"


def jit_cache_key() -> str:
    """Return the JIT cache key, e.g. torch2.13.0-cu130-sm90.

    Raises instead of returning a partial key, which could mix caches built for different
    library versions.
    """
    import torch
    from opt_core.jit_cache import key

    tv = torch.__version__.split("+")[0]
    if not torch.version.cuda:
        raise RuntimeError("PyTorch was built without CUDA support. Install a CUDA build of PyTorch.")
    cc = torch.cuda.get_device_capability(0)
    return key(version=tv, cuda=torch.version.cuda, cc=f"{cc[0]}.{cc[1]}")
