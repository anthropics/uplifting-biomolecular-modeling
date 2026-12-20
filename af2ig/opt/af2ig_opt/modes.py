"""Map each mode to the driver's command-line flags.

The flags are checked against the `levers` block of MANIFEST.json. MODEL_OPT_LEVERS_OFF lists
optimizations to disable.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import registry

ENV = "AF2IG_OPT"
ENV_JIT_ROOT, ENV_JIT_ROOT_COMMON = ENV + "_JIT_ROOT", "MODEL_OPT_JIT_ROOT"
ENV_TIER = ENV + "_TIER"  # Environment variable that sets the mode for opt_core's kernel dispatcher.
F32_PRODUCTS = "tf32"  # Float32 matmul precision for the fused triangle kernels.
TIER_WORDS = ("fast", "big")
ENV_LEVERS_OFF = registry.LEVERS_OFF_ENV
DEPLOYMENT_SWITCH = "JAX_COMPILATION_CACHE_DIR"
FLAG_PREFETCH, PREFETCH_DEPTH = "-prefetch", 2
FLAG_OVERLAP, OVERLAP_DEPTH = "-overlap_output", 1
FLAG_PROGRAMS, PROGRAMS_DIR_TOKEN = "-program_cache", "DIR"
PRECOMPILE_THREADS = 6  # Default `-precompile` threads, each using about 3 GB of host RAM.
SUBBATCH_ROWS = 128  # Rows per inference sub-batch chunk. Upstream uses 4.
MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
DEFAULT_MODE = "fast"
FOLDED: Dict[str, str] = {}
KIT_MANIFEST_RELPATH = "MANIFEST.json"
DRIVER_RELPATH = os.path.join("af2_initial_guess", "predict_pdb.py")
FLAG_TMPL = "-tmpl_pointwise_sub"
# Sub-batch size for template pointwise attention, per mode. None keeps upstream's 128.
# `big` keeps 128 because 8192 can raise peak memory.
TMPL_ROWS: Dict[str, Optional[int]] = {"fast": 8192, "big": None}
ENV_TMPL = ENV + "_TMPL_POINTWISE_SUB"
FLAG_PRECOMPILE, FLAG_SUBBATCH, FLAG_FLASH, FLAG_FUSED, FLAG_FTRIMUL, FLAG_OPM, FLAG_PRESET = (
    "-precompile",
    "-subbatch",
    "-flash_attn",
    "-fused_triattn",
    "-fused_trimul",
    "-opm_reassoc",
    registry.PRESET_FLAG,
)
PRESET_LEVERS = (registry.L6, registry.L1, registry.U1)  # Optimizations that `-fast` expands to, as in predict_pdb.py.


@dataclass(frozen=True)
class KitMode:
    name: str
    what: str
    determinism: str = ""


KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode("exact", "speed-ups that don't change results", "identical to stock with --det 1"),
    "fast": KitMode("fast", "exact, plus fused kernels and larger sub-batches", "differs slightly from stock"),
    "big": KitMode(
        "big", "fast, with a larger GPU memory pool and the original template sub-batch", "differs slightly from stock"
    ),
}
STOCK_DETERMINISM = "reproducible only with --det 1"
DETERMINISM: Dict[str, str] = {"off": STOCK_DETERMINISM, **{m: km.determinism for m, km in KIT_MODES.items()}}


@dataclass
class Resolution:
    mode: str
    flags: List[str]
    levers: List[str] = field(default_factory=list)
    precompile: Optional[int] = None
    subbatch: Optional[int] = None
    source: str = ""
    levers_off: List[str] = field(default_factory=list)
    levers_off_ignored: List[str] = field(default_factory=list)
    tmpl_rows: Optional[int] = None
    core_dtype: Optional[str] = None
    folded_into: Optional[str] = None

    def describe(self) -> str:
        return " ".join(shlex.quote(a) for a in self.flags) or "none"


def kit_levers(kit_home: str) -> dict:
    """Load the `levers` block of the kit's MANIFEST.json."""
    with open(os.path.join(kit_home, KIT_MANIFEST_RELPATH), "r", encoding="utf-8") as fh:
        lv = json.load(fh)["levers"]
    for k in ("exact_default_stack", "tier2_opt_in"):
        if k not in lv:
            raise ValueError(f"{KIT_MANIFEST_RELPATH}: levers.{k} missing")
    return lv


def parse_exact_stack(text: str) -> dict:
    """Parse `exact_default_stack` into its preset and extra flags."""
    m = re.match(r"^\s*(\S+)\s*\(=\s*([^)]*)\)\s*((?:\+\s*\S+\s+\S+\s*)*)$", text)
    if not m:
        raise ValueError(f"MANIFEST levers.exact_default_stack unreadable: {text!r}")
    extras = [e.split() for e in re.findall(r"\+\s*(\S+\s+\S+)", m.group(3) or "")]
    return {
        "preset": m.group(1),
        "preset_expands_to": m.group(2).split(),
        "extra": extras[0] if extras else [],
        "extras": extras,
    }


def levers_off_from(environ: Optional[dict] = None) -> List[str]:
    """Return optimization ids listed in MODEL_OPT_LEVERS_OFF."""
    environ = os.environ if environ is None else environ
    out: List[str] = []
    for t in re.split(r"[,\s]+", environ.get(ENV_LEVERS_OFF) or ""):
        if t and t not in out:
            out.append(t)
    return out


def precompile_threads() -> Tuple[int, str]:
    return PRECOMPILE_THREADS, "modes.PRECOMPILE_THREADS"


FLAG_TRIMUL = "-trimul_chunk"
TRIMUL_ROWS = 256
TRIMUL_MIN_RESIDUES = 1473  # Minimum compiled length, in residues, for chunked triangle multiplication.
ENV_TRIMUL = ENV + "_TRIMUL_CHUNK"
EXIT_NO_KERNELS = 75  # Driver exit code when a kernel fails to start.
EXIT_LAYER_REPLACED = 76
ENV_NEEDS_GPU = "AF2IG_NEEDS_GPU"  # Set by `warm --lengths`, which is of no use on the CPU.
XLA_GRAPHS = "--xla_gpu_enable_command_buffer=FUSION,CONDITIONAL"
ENV_MEM_FRACTION, MEM_FRACTION = "XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95"


def trimul_flag_value() -> str:
    return f"{TRIMUL_ROWS}:{TRIMUL_MIN_RESIDUES}"


def tmpl_rows(mode: str, environ=None) -> Optional[int]:
    """Return the template pointwise attention sub-batch size, or None for upstream's default."""
    if mode not in ("fast", "big"):
        return None
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_TMPL) or "").strip().lower()
    if v in ("", "table", "default"):
        return TMPL_ROWS.get(mode)
    if v in ("off", "0", "stock"):
        return None
    if v.isdigit() and int(v) > 0:
        return int(v)
    raise ValueError(f"{ENV_TMPL}={environ.get(ENV_TMPL)!r}: expected <rows> | off")


def trimul_opt_in(environ=None) -> Optional[str]:
    """Return the opted-in `-trimul_chunk` value, or None."""
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_TRIMUL) or "").strip().lower()
    if v in ("", "off", "0", "no", "false"):
        return None
    if v in ("on", "1", "yes", "true", "table"):
        return trimul_flag_value()
    m = re.fullmatch(r"(\d+):(\d+)", v)
    if not m or int(m.group(1)) <= 0 or int(m.group(2)) <= 0:
        raise ValueError(f"{ENV_TRIMUL} must be 'on', 'off' or <rows>:<min residues>, got {environ.get(ENV_TRIMUL)!r}")
    return f"{int(m.group(1))}:{int(m.group(2))}"


def resolve(
    mode: str,
    kit_home: str,
    precompile: Optional[int] = None,
    levers_off=(),
    trimul: Optional[str] = None,
    tmpl: Optional[int] = -1,
) -> Resolution:
    """Return the driver flags for `mode`, minus the optimizations in `levers_off`."""
    if mode == "off":
        if precompile is not None:
            raise ValueError("--precompile cannot be used with --mode off")
        return Resolution("off", [], [], source="stock: no optimizations")
    if mode not in KIT_MODES:
        raise ValueError(f"unknown mode {mode!r} (expected {'|'.join(MODES)})")
    word, mode = mode, FOLDED.get(mode, mode)
    lv = kit_levers(kit_home)
    ex = parse_exact_stack(lv["exact_default_stack"])
    segs: List[Tuple[Tuple[str, ...], List[str]]] = [(tuple(PRESET_LEVERS), [ex["preset"]])]
    if [e[0] for e in ex["extras"]] != [FLAG_PRECOMPILE, FLAG_PROGRAMS, FLAG_PREFETCH, FLAG_OVERLAP]:
        raise ValueError(
            f"MANIFEST levers.exact_default_stack does not read '+ {FLAG_PRECOMPILE} N + {FLAG_PROGRAMS} "
            f"{PROGRAMS_DIR_TOKEN} + {FLAG_PREFETCH} N + {FLAG_OVERLAP} N': {ex['extras']}"
        )
    n = precompile if (precompile is not None and precompile > 0) else precompile_threads()[0]
    segs.append(((registry.L7,), [FLAG_PRECOMPILE, str(n)]))
    padded = mode in ("fast", "big")
    if padded:
        tier2 = list(lv["tier2_opt_in"])
        for want in (FLAG_SUBBATCH, FLAG_FLASH, FLAG_FUSED, FLAG_FTRIMUL, FLAG_OPM, FLAG_TMPL):
            if want not in tier2:
                raise ValueError(f"MANIFEST levers.tier2_opt_in does not list {want}: {tier2}")
        segs += [
            ((registry.L9,), [FLAG_SUBBATCH, str(SUBBATCH_ROWS)]),
            ((registry.L8,), [FLAG_FLASH]),
            ((registry.L10,), [FLAG_FUSED]),
            ((registry.L11,), [FLAG_FTRIMUL]),
            ((registry.L12,), [FLAG_OPM]),
        ]
        rows = TMPL_ROWS.get(mode) if tmpl == -1 else tmpl
        if rows:
            segs.append(((registry.L18,), [FLAG_TMPL, str(int(rows))]))
        segs.append(((registry.L19,), []))
    if mode == "big":
        memory = list(lv.get("memory_line") or [])
        opt_in = list(lv.get("memory_opt_in") or [])
        if memory != [ENV_MEM_FRACTION] or opt_in != [FLAG_TRIMUL]:
            raise ValueError(
                f"MANIFEST levers.memory_line / memory_opt_in do not read [{ENV_MEM_FRACTION}] / "
                f"[{FLAG_TRIMUL}]: {memory} / {opt_in}"
            )
        if trimul:
            segs.append(((registry.TRIMUL,), [FLAG_TRIMUL, trimul]))
        segs.append(((registry.MEMF,), []))
    segs.append((("L13",), [FLAG_PROGRAMS, PROGRAMS_DIR_TOKEN]))
    segs.append(((registry.L15,), [FLAG_PREFETCH, str(PREFETCH_DEPTH)]))
    segs.append(((registry.L16,), [FLAG_OVERLAP, str(OVERLAP_DEPTH)]))
    deployment = list(lv.get("deployment") or [])
    if deployment != [DEPLOYMENT_SWITCH]:
        raise ValueError(f"MANIFEST levers.deployment does not read [{DEPLOYMENT_SWITCH}]: {deployment}")
    segs.append(((registry.CCACHE,), []))
    composition = [l for lvs, _ in segs for l in lvs]
    off = [l for l in levers_off if l in composition]
    ignored = [l for l in levers_off if l not in composition]
    flags: List[str] = []
    levers: List[str] = []
    for lvs, toks in segs:
        keep = [l for l in lvs if l not in off]
        if not keep:
            continue
        if len(keep) < len(lvs):  # Part of the preset is disabled, so pass the rest as separate flags.
            toks = [registry.LEVERS[l].flag for l in keep]
        flags += toks
        levers += keep
    n_run = n if registry.L7 in levers else 0
    res = Resolution(
        word,
        flags,
        levers,
        precompile=n_run,
        subbatch=SUBBATCH_ROWS if registry.L9 in levers else None,
        tmpl_rows=(int(flags[flags.index(FLAG_TMPL) + 1]) if FLAG_TMPL in flags else None),
        core_dtype=(registry.L19_WORD if registry.L19 in levers else None),
        source=f"{KIT_MANIFEST_RELPATH} levers.exact_default_stack (-precompile {n_run}, -program_cache <jit "
        f"root>/<stack key>/programs, -prefetch {PREFETCH_DEPTH}, -overlap_output {OVERLAP_DEPTH})"
        + (
            f" + levers.tier2_opt_in {FLAG_SUBBATCH} {FLAG_FLASH} {FLAG_FUSED} {FLAG_FTRIMUL} {FLAG_OPM}"
            if padded
            else ""
        )
        + (
            (
                " + levers.memory_line"
                + (f" + levers.memory_opt_in {FLAG_TRIMUL} {trimul} ({ENV_TRIMUL})" if trimul else "")
            )
            if mode == "big"
            else ""
        )
        + " + levers.deployment"
        + (f" minus {ENV_LEVERS_OFF}={','.join(off)}" if off else "")
        + (f" ({word} runs as {mode})" if word != mode else ""),
        levers_off=off,
        levers_off_ignored=ignored,
    )
    res.folded_into = mode if word != mode else None
    return res


def tier_word(environ=None) -> str:
    """Return the dispatcher mode from AF2IG_OPT_TIER, defaulting to `fast`."""
    environ = os.environ if environ is None else environ
    w = str(environ.get(ENV_TIER, "") or "").strip().lower()
    return w if w in TIER_WORDS else "fast"
