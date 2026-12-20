"""Map each mode to its optimizations and token padding."""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence, Tuple

MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
REFUSED_MODES: Dict[str, str] = {}
DEFAULT_MODE = "fast"
ENV_MODE = "AF3_TORCH_OPT"

N_GPU_DEFAULT = 1
N_GPU_SUPPORTED: Tuple[int, ...] = (1, 2, 4, 8)  # GPU counts supported by `--mode big --n_gpu`.
N_GPU_MODES: Tuple[str, ...] = ("big",)

# Key of the kit's LEVER_SETS that each mode uses.
MODE_SETS: Dict[str, str] = {"off": "eager", "exact": "fastest", "fast": "fastest", "big": "fastest"}
# Whether `FusedDiT` from opt/forward/dtk replaces the diffusion token transformer.
MODE_DTK: Dict[str, bool] = {"off": False, "exact": False, "fast": True, "big": True}

MODE_FILTER: Dict[str, str] = {"exact": "EXACT"}
FASTNN_MODES = ("off", "exact")  # Modes that run xfold's fastnn Triton kernels by default.
# Token padding policy per mode.
MODE_PADDING: Dict[str, str] = {"off": "none", "exact": "none", "fast": "kernel_tile", "big": "kernel_tile"}
MODE_PACKAGE_LEVERS: Dict[str, Tuple[str, ...]] = {
    "off": (),
    "exact": (
        "template_dedupe", "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "castcache", "prefetch",
        "write_behind", "autotune_cache", "feat_par",
    ),
    "fast": (
        "template_dedupe", "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "canonical_noise",
        "prefetch", "write_behind", "autotune_cache", "feat_par",
    ),
    "big": (
        "template_dedupe", "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "canonical_noise",
        "prefetch", "write_behind", "autotune_cache", "feat_par",
    ),
}
API_RELPATH = os.path.join("af3_torch", "af3_torch_api.py")
LEVER_SETS_NAME = "LEVER_SETS"
ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"  # Comma-separated optimizations to disable for one run.


from opt_core.modes import UnsupportedMode, levers_label, literal_assignment  # noqa: E402,F401


class LeversOffRefused(UnsupportedMode):
    """Raised for a MODEL_OPT_LEVERS_OFF name this kit or mode cannot disable."""


def levers_off(environ: Optional[dict] = None) -> Tuple[str, ...]:
    """Parse MODEL_OPT_LEVERS_OFF into unique names, in order."""
    raw = (os.environ if environ is None else environ).get(ENV_LEVERS_OFF) or ""
    out: list = []
    for w in raw.split(","):
        w = w.strip()
        if w and w not in out:
            out.append(w)
    return tuple(out)


def kit_lever_names(sets: Optional[Dict[str, Tuple[str, ...]]] = None) -> Tuple[str, ...]:
    """Return every optimization name that MODEL_OPT_LEVERS_OFF may list."""
    from . import big as _big, registry as _registry

    sets = kit_lever_sets() if sets is None else sets
    out: list = []
    for name in [l for v in sets.values() for l in v] + list(_registry.LEVERS) + list(_big.LEVER_ORDER):
        if name not in out:
            out.append(name)
    return tuple(out)


def kit_lever_sets(kit: Optional[str] = None) -> Dict[str, Tuple[str, ...]]:
    """Parse LEVER_SETS from af3_torch_api.py without importing it.

    That module needs torch, which is installed in a separate environment.
    """
    from .stack import kit_home

    path = os.path.join(kit or kit_home(), API_RELPATH)
    try:
        sets = literal_assignment(path, LEVER_SETS_NAME)
    except ValueError as e:
        raise RuntimeError(f"could not read {LEVER_SETS_NAME}: {e}")
    if not isinstance(sets, dict) or not all(
        isinstance(k, str) and isinstance(v, (tuple, list)) for k, v in sets.items()
    ):
        raise RuntimeError(f"{path}: {LEVER_SETS_NAME} must be a dict that maps names to tuples of optimization names")
    return {k: tuple(v) for k, v in sets.items()}


def resolve(mode: str, kit: Optional[str] = None, environ: Optional[dict] = None) -> dict:
    """Return a mode's settings and optimizations, minus any listed in MODEL_OPT_LEVERS_OFF."""
    if mode in REFUSED_MODES:
        raise UnsupportedMode(REFUSED_MODES[mode])
    if mode not in MODES:
        raise UnsupportedMode(f"unknown mode {mode!r}; modes are {' | '.join(MODES)}")
    sets = kit_lever_sets(kit)
    set_name = MODE_SETS[mode]
    if set_name not in sets:
        raise RuntimeError(f"mode {mode!r} requires the set {set_name!r}, but LEVER_SETS only has {sorted(sets)}")
    lever_set, lever_names = set_name, sets[set_name]
    if mode in MODE_FILTER:
        from . import registry as _registry

        keep = getattr(_registry, MODE_FILTER[mode])
        unknown = [l for l in keep if l not in sets[set_name]]
        if unknown:
            raise RuntimeError(
                f"mode {mode!r} needs the optimizations {unknown}, which are not in the set "
                f"{set_name!r}: {sets[set_name]}"
            )
        lever_set, lever_names = mode, tuple(l for l in lever_names if l in keep)
    sel = None
    if mode == "big":
        from . import big as _big

        present, why = _big.mem_present()
        if not present:
            raise UnsupportedMode(why)
        sel = _big.selection()
        lever_set, lever_names = "big", _big.build_levers(lever_names, sel["levers"])
    pkg = MODE_PACKAGE_LEVERS[mode]
    if MODE_PADDING[mode] == "kernel_tile" and "canonical_noise" not in pkg:
        raise RuntimeError(
            f"mode {mode!r}: kernel_tile padding requires canonical_noise in MODE_PACKAGE_LEVERS. Without it, the "
            "sampler's noise would depend on the padded length"
        )
    dtk = MODE_DTK[mode]
    off = levers_off(environ)
    if off:
        from . import big as _big

        known = kit_lever_names(sets)
        selection = list(lever_names) + list(pkg) + (["dtk"] if dtk else []) + (list(sel["levers"]) if sel else [])
        unknown = [n for n in off if n not in known]
        if unknown:
            raise LeversOffRefused(
                f"{ENV_LEVERS_OFF}={','.join(off)}: unknown optimization: {', '.join(unknown)} "
                f"(available: {', '.join(known)})"
            )
        absent = [n for n in off if n not in selection]
        if absent:
            hint = ""
            if "hoist" in absent and "stepgraph" in selection:
                hint = ". In this mode, hoist is part of stepgraph, so turn off stepgraph instead."
            elif "stepgraph" in absent and sel is not None and "hoist" in selection:
                hint = ". Mode big uses hoist in place of stepgraph, so turn off hoist instead."
            raise LeversOffRefused(
                f"{ENV_LEVERS_OFF}={','.join(off)}: mode {mode!r} does not use {', '.join(absent)} "
                f"(it uses {levers_label(selection) if selection else 'no optimizations'}){hint}"
            )
        if sel is not None:
            gone = [l for l in sel["levers"] if l in off]
            sel = dict(sel, levers=[l for l in sel["levers"] if l not in off])
            if gone:
                sel["disabled"] = gone
            lever_names = _big.build_levers(tuple(l for l in sets[set_name] if l not in off), sel["levers"])
        lever_names = tuple(l for l in lever_names if l not in off)
        pkg = tuple(l for l in pkg if l not in off)
        dtk = dtk and "dtk" not in off
    return {
        "mode": mode,
        "lever_set": lever_set,
        "levers": tuple(lever_names),
        "dtk": dtk,
        "big": sel,
        "package_levers": tuple(pkg),
        "padding": MODE_PADDING[mode],
        "fastnn": mode in FASTNN_MODES,
        "levers_off": tuple(off),
    }


def mode_from_env(environ: Optional[dict] = None) -> str:
    env = os.environ if environ is None else environ
    return (env.get(ENV_MODE) or "").strip() or DEFAULT_MODE


# Upstream CLI defaults. `--num_diffusion_samples` follows run_alphafold.py:198-202, and `--fastnn`
# follows run_alphafold.py:98-102.
STOCK_NUM_DIFFUSION_SAMPLES = 5
UPSTREAM_SAMPLES = STOCK_NUM_DIFFUSION_SAMPLES
