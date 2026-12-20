"""Registry of the Mosaic kit's optimizations.

An optimization's `klass` is `exact` (bit-identical to upstream), `fast` (numerics may differ),
`big` (saves GPU memory) or `qol` (saves startup time). Its `route` is how it is enabled: `env`
(environment variables), `flag` (a driver flag) or `install` (an in-process hook).
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

KIT_FAST_DIR = "mosaic_fast"  # Subpackage installed as mosaic/fast/.
KLASSES = ("exact", "fast", "big", "qol")
ROUTES = ("env", "flag", "install")
LEVERS_FLAG = "--levers"  # Driver flag that takes a mode, such as `fast`.


@dataclass(frozen=True)
class Lever:
    name: str  # Short ID, such as P1 or E1.
    title: str
    kit_file: str  # File that implements it.
    cls: str  # Category, such as `forward` or `datapath`.
    tier: str  # `bitwise` if `klass` is `exact` or `qol`, otherwise `tier2`.
    probe: Tuple[str, str, str]  # How to tell from results.json that it was applied.
    wired: bool  # False if no mode enables it.
    klass: str = "qol"  # Optimization class, one of KLASSES.
    route: str = "flag"
    module: Optional[str] = None  # Module that provides the in-process hook.
    flag: Optional[str] = None  # Driver flag text that enables it, or None.
    origin: str = "kit"  # "kit" or "core" (opt_core).
    needs: Tuple[str, ...] = ()  # Optimizations that must also be enabled for this one.
    env: Tuple[str, ...] = ()  # Environment variables set to enable this optimization.


LEVERS: Dict[str, Lever] = {
    "P1": Lever(
        "P1",
        "a persistent compilation cache, which in exact also pins XLA's autotuning",
        f"{KIT_FAST_DIR}/repro_cache.py",
        "serving",
        "bitwise",
        ("manifest", "identity_key_pre.jax_compilation_cache_dir", "nonempty"),
        True,
        klass="qol",
        route="env",
        env=(
            "JAX_COMPILATION_CACHE_DIR",
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
            "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
            "XLA_FLAGS",
        ),
    ),
    "P2": Lever(
        "P2",
        "Boltz-2's weights loaded without the random initialization",
        f"{KIT_FAST_DIR}/fastload.py",
        "serving",
        "bitwise",
        ("manifest", "load_path", "startswith:P2"),
        True,
        klass="qol",
        route="flag",
        flag="--weights fastinit",
    ),
    "P3": Lever(
        "P3",
        "features read from the file that warm wrote",
        f"{KIT_FAST_DIR}/frozen.py",
        "datapath",
        "bitwise",
        ("manifest", "features.source", "startswith:frozen npz"),
        True,
        klass="qol",
        route="flag",
        flag='--features-in "$F1" --features-sha "$FSHA"',
    ),
    "P5": Lever(
        "P5",
        "pairformer blocks recomputed in groups for the backward pass, to save memory",
        f"{KIT_FAST_DIR}/memlevers.py",
        "forward",
        "tier2",
        ("manifest", "levers.P5.state", "equals:on"),
        True,
        klass="big",
        route="install",
        module="mosaic.fast.memlevers",
        flag="--levers big",
        origin="kit",
    ),
    "E1": Lever(
        "E1",
        "the template module skipped when there is no template",
        f"{KIT_FAST_DIR}/dead_template.py",
        "orchestration",
        "tier2",
        ("manifest", "levers.E1.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.dead_template",
        flag="--levers fast",
        origin="kit",
    ),
    "P6": Lever(
        "P6",
        "the sampler's matrix products in TF32",
        f"{KIT_FAST_DIR}/precision.py",
        "forward",
        "tier2",
        ("manifest", "levers.P6.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.precision",
        flag="--levers fast",
        origin="kit",
    ),
    "K1": Lever(
        "K1",
        "triangle attention on opt_core's kernels",
        f"{KIT_FAST_DIR}/flashattn.py",
        "forward",
        "tier2",
        ("manifest", "levers.K1.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.flashattn",
        flag="--levers fast",
        origin="core",
    ),
    "E10": Lever(
        "E10",
        "the sampler's transformer layers unrolled",
        f"{KIT_FAST_DIR}/layer_unroll.py",
        "forward",
        "tier2",
        ("manifest", "levers.E10.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.layer_unroll",
        flag="--levers fast",
        origin="kit",
    ),
    "F6": Lever(
        "F6",
        "triangle multiplication in a channel-major layout",
        f"{KIT_FAST_DIR}/trimul_layout.py",
        "forward",
        "tier2",
        ("manifest", "levers.F6.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.trimul_layout",
        flag="--levers fast",
        origin="kit",
    ),
    "F8": Lever(
        "F8",
        "triangle multiplication on opt_core's kernels",
        f"{KIT_FAST_DIR}/trimul_fused.py",
        "forward",
        "tier2",
        ("manifest", "levers.F8.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.trimul_fused",
        needs=("F6",),
        flag="--levers fast",
        origin="kit",
    ),
    "F9": Lever(
        "F9",
        "the pair transition on fused Pallas kernels",
        f"{KIT_FAST_DIR}/transition_fused.py",
        "forward",
        "tier2",
        ("manifest", "levers.F9.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.transition_fused",
        flag="--levers fast",
        origin="kit",
    ),
    "P7": Lever(
        "P7",
        "the pair track on bfloat16 operands",
        f"{KIT_FAST_DIR}/halfpair.py",
        "forward",
        "tier2",
        ("manifest", "levers.P7.state", "equals:on"),
        True,
        klass="fast",
        route="install",
        module="mosaic.fast.halfpair",
        flag="--levers fast",
        origin="kit",
    ),
}
for _k, _v in LEVERS.items():  # Validate the table at import.
    assert _v.klass in KLASSES and _v.route in ROUTES, (_k, _v.klass, _v.route)
    assert (_v.tier == "bitwise") == (_v.klass in ("exact", "qol")), (_k, _v.tier, _v.klass)
    assert not (_v.wired and _v.route == "install" and not _v.module), _k
    assert all(n in LEVERS and n != _k and LEVERS[n].route == _v.route == "install" for n in _v.needs), (_k, _v.needs)
    assert bool(_v.env) == (_v.route == "env"), (_k, _v.route, _v.env)
WIRED: Tuple[str, ...] = tuple(k for k, v in LEVERS.items() if v.wired)
# Optimizations with in-process hooks, including ones no mode enables.
INSTALL: Tuple[str, ...] = tuple(k for k, v in LEVERS.items() if v.route == "install")
# Optimizations that can be applied in-process without driver flags.
IN_PROCESS: Tuple[str, ...] = tuple(k for k in WIRED if LEVERS[k].route in ("env", "install"))
# Optimizations that replace a function call in the driver.
CALL_SITE: Tuple[str, ...] = tuple(k for k in WIRED if LEVERS[k].route == "flag")


def probe_key(name: str) -> Tuple[str, str, str]:
    """Return the `probe` field for an optimization with an in-process hook."""
    return ("manifest", f"levers.{name}.state", "equals:on")
