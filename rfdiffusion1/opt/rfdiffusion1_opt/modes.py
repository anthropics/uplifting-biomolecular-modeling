"""Define the optimizations, driver flags and environment that each mode enables.

`fast` designs at a fixed seed are not bit-identical to upstream's.
"""

import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

from . import registry
from .registry import BASE_DRIVER, KIT_BASE

DEFAULT_MODE_RULE = "fast is the default mode"
DEFAULT_MODE = "fast"
MODE_NAMES: Tuple[str, ...] = ("off", "exact", "fast")

K_LEVERS: Tuple[str, ...] = ("C1", "P", "E_einsum", "W1", "IO1")
K_FLAGS: Tuple[str, ...] = tuple(registry.flags(K_LEVERS))
K_LINE = " ".join(K_FLAGS)
TOLERANCE_LEVERS: Tuple[str, ...] = ("T2", "K2", "TF32")  # Optimizations that change numerics.
FAST_LEVERS: Tuple[str, ...] = K_LEVERS + TOLERANCE_LEVERS
FAST_FLAGS: Tuple[str, ...] = tuple(registry.flags(FAST_LEVERS))


@dataclass(frozen=True)
class Mode:
    name: str
    tier: Optional[int]  # 1 = exact, 2 = fast, None = upstream.
    levers: Tuple[str, ...]  # Optimization ids from registry.py.
    attach: str
    driver_chain: Tuple[Tuple[str, str], ...]
    flags: Tuple[str, ...] = ()
    env: Dict[str, str] = field(default_factory=dict)
    note: str = ""


MODES: Dict[str, Mode] = {
    "off": Mode("off", None, (), "stock-cli", (), note="the original RFdiffusion"),
    "exact": Mode(
        "exact",
        1,
        ("U1",) + K_LEVERS,
        "driver",
        ((KIT_BASE, BASE_DRIVER),),
        K_FLAGS,
        registry.env(K_LEVERS),
        note=(
            "cached constants (C1), faster preprocessing (P), faster einsum (E_einsum), CUDA graphs (W1) and "
            "a faster PDB writer (IO1)"
        ),
    ),
    "fast": Mode(
        "fast",
        2,
        ("U1",) + FAST_LEVERS,
        "driver",
        ((KIT_BASE, BASE_DRIVER),),
        FAST_FLAGS,
        registry.env(FAST_LEVERS),
        note="exact, plus a Triton SE(3) layer (T2), a Triton LayerNorm (K2) and TF32 matrix multiplication",
    ),
}


def serve_flags(mode: str) -> Tuple[str, ...]:
    return ()


NOT_SERVED: Dict[str, str] = {
    "off": "--pack does not work with --mode off. Remove --pack, or use exact or fast mode.",
}


@dataclass(frozen=True)
class Settings:
    """Hydra overrides for the upstream command and the driver, plus derived driver flags."""

    stock_overrides: Tuple[str, ...]
    driver_flags: Tuple[str, ...]
    compose_overrides: Tuple[str, ...] = ()


# The driver hard-codes these keys, so override them with the user's value or upstream's default.
DRIVER_FIXED: Tuple[str, ...] = ("inference.write_trajectory", "inference.cautious", "inference.deterministic")
DRIVER_FIXED_DOC = "opt/forward/fast_inference/drivers/rfd_bench.py:140"
# Upstream defaults, as in stock/src/config/inference/base.yaml:13, :17, :21.
UPSTREAM_DEFAULTS: Dict[str, str] = {
    "inference.write_trajectory": "True",
    "inference.cautious": "True",
    "inference.deterministic": "False",
}
# These keys are set per case, so they are left out of `compose_overrides`.
TARGET_KEYS: Tuple[str, ...] = (
    "inference.input_pdb",
    "inference.output_prefix",
    "inference.num_designs",
    "inference.design_startnum",
    "contigmap.contigs",
    "ppi.hotspot_res",
    "inference.model_directory_path",
)
NO_TRAJ_FLAG = "--no-traj"  # Driver flag that suppresses trajectory output when 1.
_BOOL = {"true": True, "false": False, "1": True, "0": False}


def settings_of(overrides=None, attach: str = "stock-cli", det: bool = False) -> Settings:
    """Build Settings from hydra overrides for the upstream CLI or the driver."""
    from . import upstream_args as _ua

    ov = [str(o) for o in (overrides or [])]
    if attach != "driver":
        return Settings(tuple(ov), (), ())
    ua = _ua.parse(ov)
    if ua.flags or ua.stray:
        raise ModeError(
            "expected settings of the form KEY=VALUE, such as inference.write_trajectory=False, but "
            f"got {ua.flags + ua.stray}"
        )
    typed = ua.typed()
    for k in DRIVER_FIXED:
        if k in typed and str(typed[k]).strip().lower() not in _BOOL:
            raise ModeError(f"{k} must be True or False, got {typed[k]!r}")
    defaults = dict(UPSTREAM_DEFAULTS, **({"inference.deterministic": "True"} if det else {}))
    comp = [
        f"{k}={'True' if _BOOL[typed[k].strip().lower()] else 'False'}" if k in typed else f"{k}={defaults[k]}"
        for k in DRIVER_FIXED
    ]
    comp += [
        f"{p}{k}" + (f"={v}" if v is not None else "")
        for p, k, v in ua.overrides
        if not (p in ("", "++") and k in DRIVER_FIXED + TARGET_KEYS)
    ]
    traj = _BOOL[
        (typed.get("inference.write_trajectory") or UPSTREAM_DEFAULTS["inference.write_trajectory"]).strip().lower()
    ]
    return Settings(tuple(ov), (NO_TRAJ_FLAG, "0" if traj else "1"), tuple(comp))


class ModeError(ValueError):
    """Raised for an unknown mode, invalid overrides, or a mode that `--pack` cannot run."""


@dataclass(frozen=True)
class Resolution:
    mode: str
    tier: Optional[int]
    levers: Tuple[str, ...]
    attach: str
    driver_chain: Tuple[Tuple[str, str], ...]
    flags: Tuple[str, ...]
    env: Dict[str, str]
    settings: Settings
    note: str
    served: bool = False

    @property
    def line(self) -> str:
        env = " ".join(f"{k}={v}" for k, v in self.env.items())
        chain = " ".join(f"<{kit}>/{rel}" for kit, rel in self.driver_chain)
        body = " ".join((chain,) + self.flags) if self.driver_chain else "stock CLI"
        return (env + " " if env else "") + body


def default_mode(served: bool = False) -> str:
    return DEFAULT_MODE


def resolve(mode: Optional[str], overrides=None, served: bool = False, det: bool = False) -> Resolution:
    """Resolve a mode name, or the default if None, into its full configuration."""
    if mode is None or not str(mode).strip():
        mode = default_mode(served)
    m = str(mode).strip().lower()
    if m not in MODE_NAMES:
        raise ModeError(f"unknown mode {mode!r} (expected {'|'.join(MODE_NAMES)})")
    md = MODES[m]
    if m == "exact" and tf32_forced():  # With forced TF32, E_einsum could change the results.
        levers = tuple(lever for lever in md.levers if lever != "E_einsum")
        md = replace(md, levers=levers, flags=tuple(registry.flags(levers)))
    s = settings_of(overrides, md.attach, det=det)
    if not served:
        return Resolution(md.name, md.tier, md.levers, md.attach, md.driver_chain, md.flags, dict(md.env), s, md.note)
    if m in NOT_SERVED:
        raise ModeError(NOT_SERVED[m])
    return Resolution(
        md.name, md.tier, md.levers, md.attach, md.driver_chain, md.flags + serve_flags(m), dict(md.env), s,
        md.note + "; run by several workers under CUDA MPS",
        served=True,
    )


def table() -> List[dict]:
    """Return each mode's configuration with and without `--pack`, or why `--pack` is rejected."""
    rows = []
    for m in MODE_NAMES:
        md = MODES[m]
        rows.append(
            {
                "mode": m,
                "defined": True,
                "tier": md.tier,
                "levers": list(md.levers),
                "flags": list(md.flags),
                "env": dict(md.env),
                "attach": md.attach,
                "driver_chain": [f"{k}/{r}" for k, r in md.driver_chain],
                "note": md.note,
            }
        )
    for m in MODE_NAMES:
        try:
            r = resolve(m, served=True)
        except ModeError as e:
            rows.append(
                {"mode": m, "served": True, "defined": False, "levers": [], "flags": [], "env": {}, "fact": str(e)}
            )
            continue
        rows.append(
            {
                "mode": m,
                "served": True,
                "defined": True,
                "tier": r.tier,
                "levers": list(r.levers),
                "flags": list(r.flags),
                "env": dict(r.env),
                "attach": r.attach,
                "driver_chain": [f"{k}/{rel}" for k, rel in r.driver_chain],
                "note": r.note,
            }
        )
    return rows


NUMERICS: Dict[str, dict] = {
    "exact": {
        "policy": "fp32_strict",
        "matmul": "highest",
        "matmul_tf32": False,
        "cudnn_tf32": False,
        "autocast": None,
        "set_by": "rfd_bench.py --tf32 0",
    },
    "off": {"policy": "untouched"},
}
NUMERICS["fast"] = {
    "policy": "tf32",
    "matmul": "highest",
    "matmul_tf32": True,
    "cudnn_tf32": True,
    "autocast": None,
    "set_by": "rfd_bench.py --tf32 1",
}
LIVE_KEYS = ("matmul_tf32", "cudnn_tf32", "autocast")
RECORD_KEYS = {"matmul_tf32": "allow_tf32_matmul", "cudnn_tf32": "cudnn_tf32", "autocast": "autocast_enabled"}


def tf32_forced() -> bool:
    return any(os.environ.get(name) == "1" for name in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"))


def numerics(mode: str, record: Optional[Dict[str, object]] = None, levers: Optional[Tuple[str, ...]] = None) -> dict:
    """Return a mode's expected precision settings, or compare them with the driver's record."""
    decl = NUMERICS[mode]
    # Without TF32, `fast` uses the same fp32 policy as `exact`.
    if decl.get("policy") == "tf32" and levers is not None and "TF32" not in levers:
        decl = NUMERICS["exact"]
    if mode == "exact" and tf32_forced():
        decl = NUMERICS["off"]
    d = dict(decl, source="declared")
    if record is not None and decl["policy"] != "untouched":
        live = {k: record.get(RECORD_KEYS[k]) for k in LIVE_KEYS if RECORD_KEYS[k] in record}
        if "autocast" in live:
            live["autocast"] = True if live["autocast"] else None
        d["mismatch"] = [k for k in LIVE_KEYS if k in live and live[k] != decl[k]]
        d["missing"] = [k for k in ("matmul_tf32", "cudnn_tf32") if k not in live]
        if record.get("param_dtype") not in (None, "torch.float32"):
            d["mismatch"].append("dtype")
        d.update(live, source="torch")
    return d
