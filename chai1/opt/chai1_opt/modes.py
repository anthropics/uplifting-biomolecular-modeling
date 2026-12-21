"""Chai-1 modes and the optimizations each one enables.

Every mode except `off` runs the exported model re-expressed as eager PyTorch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
KIT_MODE_NAMES: Tuple[str, ...] = ("exact", "fast", "big")

ENV = "CHAI1_OPT"  # CHAI1_OPT=<mode> selects a mode.
WORKER_RELPATH = "chai_worker.py"  # Relative path of the kit's driver script.
PROTO_RELPATH = os.path.join("kit", "chai_proto.py")
EAGER_STACK_RELPATH = os.path.join("chai1_eager", "stack.py")
EAGER_PACKAGE = "chai1_eager"
DSTEP_STACKX_RELPATH = os.path.join("chai1_fastln", "stackx.py")
DSTEP_PACKAGE = "chai1_fastln"

PINNED_STACK = "torch 2.13.0+cu130"  # Documentation only. No code checks it against the installed stack.


@dataclass(frozen=True)
class KitMode:
    name: str
    levels: Tuple[str, ...]  # Literal --levels list passed to the driver.
    eager: Optional[str]  # Optimization level of the eager model to install, or None.
    tier: str
    driver_path: str
    dstep: Tuple[str, ...] = ()
    in_process: Tuple[str, ...] = ()  # Optimizations that don't need the driver. enable() installs most of them.
    stack: Optional[str] = None
    notes: Tuple[str, ...] = field(default_factory=tuple)
    memory: Tuple[str, ...] = ()  # Memory optimizations from big.LINE.
    memory_gated: Tuple[str, ...] = ()  # Memory optimizations applied only to large crops.
    memory_free: Tuple[str, ...] = ()  # Memory optimizations applied at every size.
    memory_gate: int = 0  # Crop size at which `memory_gated` optimizations are applied.
    # Names from OPTIN_LEVERS that the mode enables. `alloc` must be set before CUDA init.
    implied_optin: Tuple[str, ...] = ()
    pairtrack: Tuple[str, ...] = ()
    postproc: Tuple[str, ...] = ()
    stack_rule: Optional[str] = None  # If `triton`, check that a C compiler is available.

    @property
    def levels_arg(self) -> str:
        return ",".join(self.levels)

    @property
    def lever_names(self) -> Tuple[str, ...]:
        """Return the mode's optimizations in the order of the activation log line.

        Excludes `memory_free`, `memory_gated` and `implied_optin`.
        """
        return (
            self.levels
            + ((self.eager,) if self.eager else ())
            + self.dstep
            + self.pairtrack
            + self.postproc
            + self.memory
        )

    @property
    def dstep_arg(self) -> str:
        return ",".join(self.dstep) if self.dstep else "none"


MEMORY_GATE_N: int = 2048  # Default threshold for GATED_MEMORY, equal to Chai-1's largest crop size.
GATED_MEMORY: Tuple[str, ...] = ("msa_chunk", "nograph")  # Lets a 2048-token crop with a deep MSA fit on one 80 GB GPU.

KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode(
        name="exact",
        levels=("W1", "W2", "W5"),
        eager="tier1",
        dstep=("hoist2",),
        pairtrack=("templ_empty", "exactln", "msa_pad", "transition"),
        postproc=("rankcc", "tailasync", "confmemo", "prefetch"),
        implied_optin=("alloc",),
        memory_gated=GATED_MEMORY,
        memory_gate=MEMORY_GATE_N,
        tier=(
            "an optimized eager PyTorch implementation that is bitwise identical to the original Chai-1 "
            "under deterministic settings"
        ),
        driver_path="the original chai1.run_folding_on_context, called once per seed with the eager PyTorch modules",
        # W2 and prefetch depend on the worker loop, so they are omitted.
        in_process=(
            "W1", "W5", "tier1", "hoist2", "templ_empty", "exactln", "msa_pad", "transition", "rankcc",
            "tailasync", "confmemo",
        ),
        stack=PINNED_STACK,
        stack_rule="bitwise",
        notes=(
            "the denoiser uses a CUDA graph by default, but not under deterministic settings",
            (
                "with default numerics, seeds 1..n match the original Chai-1 bit for bit, but seed 0 differs within "
                "normal run-to-run variation"
            ),
            (
                "for inputs over 1536 tokens (crop size 2048), MSA pair-weighted averaging runs in 1024-row blocks "
                "and the denoiser runs without a CUDA graph"
            ),
        ),
    ),
    "fast": KitMode(
        name="fast",
        levels=("W1", "W2", "W5"),
        eager="tier1",
        dstep=("hoist2", "compiled", "dit_attn"),
        pairtrack=("templ_empty", "v4trimul", "exactln", "triattn", "msa_pad", "transition", "trunk_n"),
        postproc=("rankcc", "tailasync", "confmemo", "prefetch"),
        implied_optin=("tf32", "alloc"),
        memory_free=("msa_rows",),
        memory_gated=GATED_MEMORY,
        memory_gate=MEMORY_GATE_N,
        tier=(
            "exact mode plus TF32, fused kernels and less trunk padding, with results that differ from the original "
            "Chai-1 within its seed-to-seed variation"
        ),
        driver_path="the original chai1.run_folding_on_context, called once per seed with the eager PyTorch modules",
        in_process=(
            "W1", "W5", "tier1", "hoist2", "compiled", "dit_attn", "templ_empty", "v4trimul", "exactln", "triattn",
            "msa_pad", "transition", "trunk_n", "rankcc", "tailasync", "confmemo",
        ),
        stack=PINNED_STACK,
        stack_rule="triton",
        notes=(
            "the denoiser runs without a CUDA graph under deterministic settings",
            (
                "for inputs over 1536 tokens (crop size 2048), MSA pair-weighted averaging runs in 1024-row blocks "
                "and the denoiser runs without a CUDA graph"
            ),
        ),
    ),
}
KIT_MODES["big"] = KitMode(
    name="big",
    levels=KIT_MODES["fast"].levels,
    eager=KIT_MODES["fast"].eager,
    dstep=KIT_MODES["fast"].dstep,
    pairtrack=KIT_MODES["fast"].pairtrack,
    postproc=KIT_MODES["fast"].postproc,
    memory=("msa_rows", "msa_chunk", "trunk_chunk", "opm_chunk", "nograph"),  # Must match big.LINE.
    implied_optin=KIT_MODES["fast"].implied_optin,
    tier=(
        "fast mode plus memory optimizations that fit up to 2048 tokens on one 80 GB GPU, within the "
        "same numerical tolerance"
    ),
    driver_path=KIT_MODES["fast"].driver_path + "; fully masked MSA rows are skipped in the trunk",
    in_process=KIT_MODES["fast"].in_process + ("msa_rows", "msa_chunk", "trunk_chunk", "opm_chunk", "nograph", "alloc"),
    stack=KIT_MODES["fast"].stack,
    stack_rule=KIT_MODES["fast"].stack_rule,
    notes=KIT_MODES["fast"].notes + ("the memory optimizations cannot be disabled in big mode",),
)

DEFAULT_MODE: str = "fast"
DRIVER_LEVERS: Tuple[str, ...] = ("W1", "W2", "W5")
EAGER_LEVERS: Tuple[str, ...] = ("tier1",)
DSTEP_LEVERS: Tuple[str, ...] = ("hoist2", "compiled", "dit_attn")
PAIRTRACK_LEVERS: Tuple[str, ...] = (
    "v4trimul",
    "templ_empty",
    "exactln",
    "triattn",
    "msa_pad",
    "transition",
    "trunk_n",
)
POSTPROC_LEVERS = ("rankcc", "tailasync", "confmemo", "prefetch")


@dataclass(frozen=True)
class OptIn:
    name: str
    modes: Tuple[str, ...]
    tier: str


OPTIN_LEVERS: Dict[str, OptIn] = {
    "tf32": OptIn(
        name="tf32",
        modes=("fast", "big"),
        tier="uses TF32 for fp32 matrix multiplications, so results are not bitwise identical to the original code",
    ),
    "alloc": OptIn(
        name="alloc",
        modes=("exact", "fast", "big"),
        tier="changes only the CUDA caching allocator's settings, so outputs are unchanged",
    ),
}


def with_implied(mode: str, optin: Tuple[str, ...]) -> Tuple[str, ...]:
    implied = KIT_MODES[mode].implied_optin if mode in KIT_MODES else ()
    return parse_optin(tuple(implied) + tuple(optin))


def parse_optin(spec) -> Tuple[str, ...]:
    if spec is None:
        return ()
    names = spec.split(",") if isinstance(spec, str) else list(spec)
    out = []
    for n in (x.strip() for x in names):
        if n and n not in out:
            out.append(n)
    return tuple(out)


def optin_refusal(mode: str, optin: Tuple[str, ...]) -> Optional[str]:
    if not optin:
        return None
    unknown = [n for n in optin if n not in OPTIN_LEVERS]
    if unknown:
        return f"unknown opt-in optimization(s) {','.join(unknown)} (available: {','.join(OPTIN_LEVERS)})"
    barred = [n for n in optin if mode not in OPTIN_LEVERS[n].modes]
    if barred:
        return "; ".join(
            f"opt-in optimization {n} is not supported in mode {mode}, only in {'|'.join(OPTIN_LEVERS[n].modes)} "
            f"({OPTIN_LEVERS[n].tier})"
            for n in barred
        )
    return None


def kit_mode(name: str) -> KitMode:
    if name not in KIT_MODES:
        raise KeyError(f"invalid kit mode {name!r}, expected one of {'|'.join(KIT_MODE_NAMES)}")
    return KIT_MODES[name]


def driver_levels(mode: str) -> str:
    return kit_mode(mode).levels_arg


def eager_lever(mode: str) -> Optional[str]:
    return kit_mode(mode).eager


def refusal(mode: str, *, in_process: bool = False) -> Optional[str]:
    """Return why `mode` can't run, or None if it can."""
    if mode == "off":
        return None
    why = levers_off_refusal(mode)
    if why:
        return why
    km = kit_mode(mode)
    if in_process and not km.in_process:
        return f"mode {mode} cannot be enabled in-process; use `chai1-opt pred --mode {mode}`"
    return None


ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"  # Comma-separated optimizations to disable for one run, for ablation.
NOT_SWITCHABLE: Dict[str, str] = {
    "tier1": (
        "it is the eager PyTorch implementation that the other model optimizations depend on, so use "
        "--mode off to run without it"
    ),
    "W1": "it keeps the model's modules loaded in memory, and other optimizations depend on it",
}
BIG_LINE_REASON = (
    "big mode's memory optimizations cannot be disabled, while exact and fast can disable msa_chunk "
    "and nograph individually"
)
_ROWS: Dict[str, KitMode] = dict(KIT_MODES)


def levers_off_names(environ=None) -> Tuple[str, ...]:
    environ = os.environ if environ is None else environ
    out = []
    for w in (environ.get(ENV_LEVERS_OFF) or "").split(","):
        w = w.strip()
        if w and w not in out:
            out.append(w)
    return tuple(out)


def row_levers(km: KitMode) -> Tuple[str, ...]:
    out = []
    for n in tuple(km.lever_names) + tuple(km.memory_free) + tuple(km.memory_gated) + tuple(km.implied_optin):
        if n not in out:
            out.append(n)
    return tuple(out)


def not_switchable(km: KitMode) -> Dict[str, str]:
    """Return {name: reason} for optimizations in `km` that can't be turned off individually."""
    out = {n: why for n, why in NOT_SWITCHABLE.items() if n in row_levers(km)}
    for n in km.memory:
        out.setdefault(n, BIG_LINE_REASON)
    return out


def without(km: KitMode, names) -> KitMode:
    names = set(names)
    keep = lambda t: tuple(n for n in t if n not in names)  # noqa: E731
    return replace(
        km,
        levels=keep(km.levels),
        dstep=keep(km.dstep),
        pairtrack=keep(km.pairtrack),
        postproc=keep(km.postproc),
        memory_free=keep(km.memory_free),
        memory_gated=keep(km.memory_gated),
        implied_optin=keep(km.implied_optin),
        in_process=keep(km.in_process),
    )


def levers_off_refusal(mode: str, environ=None) -> Optional[str]:
    """Return why MODEL_OPT_LEVERS_OFF can't be applied to `mode`, or None."""
    names = levers_off_names(environ)
    if not names or mode not in _ROWS:
        return None
    km = _ROWS[mode]
    known = row_levers(km)
    raw = (os.environ if environ is None else environ).get(ENV_LEVERS_OFF)
    unknown = [n for n in names if n not in known]
    if unknown:
        return (
            f"{ENV_LEVERS_OFF}={raw!r} lists {','.join(unknown)}, which mode {mode} does not use (its "
            f"optimizations: {','.join(known)})"
        )
    cannot = not_switchable(km)
    stuck = [n for n in names if n in cannot]
    if stuck:
        return "; ".join(
            f"{ENV_LEVERS_OFF}={raw!r}: optimization {n} of mode {mode} cannot be disabled on its own ({cannot[n]})"
            for n in stuck
        )
    return None


def levers_off_for(mode: str, environ=None) -> Tuple[str, ...]:
    """Return the optimizations that MODEL_OPT_LEVERS_OFF disables for `mode`."""
    names = levers_off_names(environ)
    if not names or mode not in _ROWS:
        return ()
    km = _ROWS[mode]
    cannot = not_switchable(km)
    return tuple(n for n in row_levers(km) if n in names and n not in cannot)


def no_compile_to_env(environ=None) -> str:
    """Add `compiled` to MODEL_OPT_LEVERS_OFF for `--no-compile`, and return the new value.

    Call this before apply_levers_off, or `compiled` stays enabled.
    """
    env = os.environ if environ is None else environ
    names = [n for n in (env.get(ENV_LEVERS_OFF) or "").replace(" ", "").split(",") if n]
    if "compiled" not in names:
        names.append("compiled")
    env[ENV_LEVERS_OFF] = ",".join(names)
    return env[ENV_LEVERS_OFF]


def aoti_packages_present(environ=None) -> int:
    """Count AOTInductor packages of the compiled denoiser step for the current cache key."""
    import glob
    from . import jit

    env = os.environ if environ is None else environ
    root = env.get(jit.ENV_ROOT)
    if not root:
        return 0
    key = env.get(jit.ENV_KEY) or jit.cache_key(None, env)
    return len(glob.glob(os.path.join(root, key, "aoti", "dstep_c*_s*_*.pt2")))


COMPILE_NO_LAYOUT_META = "no_layout_meta"  # Must match chai1_fastln.aoti's value for packages without layout metadata.


def aoti_packages_layout_state(environ=None):
    import glob, json
    from . import jit

    env = os.environ if environ is None else environ
    root = env.get(jit.ENV_ROOT)
    if not root:
        return None
    key = env.get(jit.ENV_KEY) or jit.cache_key(None, env)
    d = os.path.join(root, key, "aoti")
    pkgs = glob.glob(os.path.join(d, "dstep_c*_s*_*.pt2"))
    if not pkgs:
        return None
    for p in sorted(pkgs):
        try:
            with open(p[:-4] + ".meta.json") as fh:
                meta = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if meta.get("inputs") and meta.get("input_strides"):
            return "meta"
    return COMPILE_NO_LAYOUT_META


COMPILE_CPU_ISA_MISMATCH = "cpu_isa_mismatch"  # Must match chai1_fastln.cpu_isa.WORD.
CPU_ISA_RELPATH = os.path.join("chai1_fastln", "cpu_isa.py")


def _cpu_isa_probe():
    import importlib.util, sys

    m = sys.modules.get("chai1_fastln.cpu_isa")
    if m is not None:
        return m
    from . import stack  # Lazy import: stack imports this module.

    path = os.path.join(stack.dstep_home(), CPU_ISA_RELPATH)
    spec = importlib.util.spec_from_file_location("_chai1_fastln_cpu_isa_probe", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"probe module not found: {path}")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def aoti_packages_isa_state(environ=None):
    import glob, json
    from . import jit

    env = os.environ if environ is None else environ
    root = env.get(jit.ENV_ROOT)
    if not root:
        return None
    key = env.get(jit.ENV_KEY) or jit.cache_key(None, env)
    pkgs = sorted(glob.glob(os.path.join(root, key, "aoti", "dstep_c*_s*_*.pt2")))
    if not pkgs:
        return None
    try:
        P = _cpu_isa_probe()
    except Exception:  # noqa: BLE001
        return None
    verdicts = []
    for p in pkgs:
        try:
            with open(p[:-4] + ".meta.json") as fh:
                meta = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if not (meta.get("inputs") and meta.get("input_strides")):
            continue
        verdicts.append(P.verdict(p, env).get("ok"))
    if not verdicts:
        return None
    return "ok" if any(v is None or v for v in verdicts) else COMPILE_CPU_ISA_MISMATCH


COMPILE_ASIDE_CC80 = "no_aoti_packages_cc80"  # Must match chai1_fastln.aoti.ASIDE_CC80.
_CC80_TARGET_WORDS = ("a100", "sm80", "cc80", "cc8.0", "8.0")


def compile_card_aside_word(environ=None):
    """Return COMPILE_ASIDE_CC80 if MODEL_OPT_TARGET_GPU names an sm_80 GPU, else None.

    Does not query the GPU, since the allocator must be configured before CUDA is initialized.
    """
    env = os.environ if environ is None else environ
    w = str(env.get("MODEL_OPT_TARGET_GPU") or "").strip().lower()
    return COMPILE_ASIDE_CC80 if w and any(w.startswith(x) for x in _CC80_TARGET_WORDS) else None


def compile_word(rep: dict, environ=None):
    """Return the `compile=` token for the activation log line."""
    if "compiled" in (rep.get("levers_applied") or []):
        state = None
        try:
            state = None if rep.get("det") else aoti_packages_layout_state(environ)
        except Exception:  # noqa: BLE001  # Computing this status must never break the activation log line.
            state = None
        if state == "meta":
            try:
                isa = aoti_packages_isa_state(environ)
            except Exception:  # noqa: BLE001
                isa = None
            if isa == COMPILE_CPU_ISA_MISMATCH:
                return f"off:{COMPILE_CPU_ISA_MISMATCH}"
            return "on:aoti"
        if state == COMPILE_NO_LAYOUT_META:
            return f"off:{COMPILE_NO_LAYOUT_META}"
        why = compile_card_aside_word(environ)
        if why:
            return f"off:card:{why}"
        return "on:dynamo"
    if "compiled" in (rep.get("levers_off") or []) or (
        "compiled" in levers_off_names() and rep.get("mode") in ("fast", "big")
    ):
        return "off:user"
    return None


def apply_levers_off(environ=None) -> Tuple[str, ...]:
    """Rebuild KIT_MODES without the optimizations listed in MODEL_OPT_LEVERS_OFF.

    Skips names that levers_off_refusal would reject. Returns all listed names.
    """
    names = levers_off_names(environ)
    for mode, km in _ROWS.items():
        KIT_MODES[mode] = without(km, levers_off_for(mode, environ)) if names else km
    return names


apply_levers_off()
