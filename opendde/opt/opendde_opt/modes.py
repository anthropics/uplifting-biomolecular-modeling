"""Define each mode's configuration: kit paths, exported variables and optimizations.

A `Line` is the full configuration that a mode runs. `off` exports no kit variables and puts no kit
directory on the path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from . import registry
from . import MODES

# Kit directories under opendde/opt/.
KIT_DIRS = {
    "fast_inference": "forward/fast_inference",
}
ACCEL = "fast_inference/levers/ACCEL"
PAIR_KERNELS = "fast_inference/levers/PAIR_KERNELS"  # Trunk optimizations and their kernel bindings.
DITFAST_TOOLS = "fast_inference/levers/DITFAST/tools"
KIT_LAYER = "fast_inference/levers/KIT"
SRC = "fast_inference/src"
KIT_PATH_ORDER = (ACCEL, PAIR_KERNELS, DITFAST_TOOLS, KIT_LAYER, SRC)
XL = "fast_inference/levers/XL"
XL_PATH_ORDER = KIT_PATH_ORDER + (XL,)
OFFLOAD = "fast_inference/levers/OFFLOAD"
# ACCEL's sitecustomize.py also runs the one in OFFLOAD.
OFFLOAD_PATH_ORDER = (ACCEL, OFFLOAD, PAIR_KERNELS, DITFAST_TOOLS, KIT_LAYER, SRC)
SAMPLER = "fast_inference/levers/SAMPLER"
HOOK = ACCEL  # The hook's sitecustomize.py must be first on the path.
SHIM = "sitecustomize.py"

ARM_SWITCHES = (
    "ODDE_ARM_Z", "ODDE_ARM_U", "ODDE_ARM_U2_TRIMUL", "ODDE_ARM_U3", "ODDE_ARM_T_TRIMUL", "ODDE_ARM_T_SCOPE",
    "ODDE_TRIATTN",
    "ODDE_TRIATTN_CONF",
    "ODDE_TRIMUL",
    "ODDE_TRANSITION",
)
FPF_SWITCHES = ("FPF_ENGINE", "FPF_OPS", "FPF_IMPL", "FPF_CROSSCHECK", "FPF_CROSSCHECK_REF", "FPF_STRICT", "FPF_DIMS")
TEST_HOOKS = (
    "ODDE_SERVED_DETERMINISTIC",
    "DIT_HOIST_CROSSCHECK",
    "ODDE_SAMPLER_PROBE",
)  # Test hooks, never exported by a mode.
OTHER_LINE_SWITCHES = ("ODDE_DIT_ATTN", "ODDE_LN")
SAMPLER_SWITCHES = (
    "ODDE_ATOM_ATTN",
    "ODDE_COND_DEDUPE",
    "ODDE_DIT_FUSED",
    "ODDE_DIT_LOWP",
    "ODDE_ATOM_FUSED",
    "ODDE_DIT_ATTN_EXACT",
    "ODDE_DIT_ATTN_FP16",
)
SUPERSEDED_SWITCHES = ()
OFFLOAD_SWITCHES = (
    "ODDE_OFFLOAD", "ODDE_OFFLOAD_STRICT", "ODDE_OFFLOAD_ROWS", "ODDE_OFFLOAD_CC", "ODDE_OFFLOAD_MEMFRAC",
    "ODDE_OFFLOAD_XBUF", "ODDE_OFFLOAD_PIN", "ODDE_OFFLOAD_PITCHED", "ODDE_OFFLOAD_DIFFZ", "ODDE_OFFLOAD_DIFFZ_PERM",
    "ODDE_OFFLOAD_DIFFZ_RELEASE", "ODDE_OFFLOAD_DIFFZ_ROWS", "ODDE_OFFLOAD_DCHUNK", "ODDE_OFFLOAD_FORCE_CHUNK",
    "ODDE_OFFLOAD_FREE_TEMPL", "ODDE_OFFLOAD_BIGLN_LIMIT", "ODDE_OFFLOAD_ZINIT", "ODDE_OFFLOAD_PWA_W",
    "ODDE_OFFLOAD_OPM_ROWS", "ODDE_OFFLOAD_DISTO", "ODDE_OFFLOAD_LAZY_RELP", "ODDE_OFFLOAD_CYCLE_CKPT",
    "ODDE_OFFLOAD_CKPT_DIR", "ODDE_OFFLOAD_RESUME", "ODDE_OFFLOAD_CKPT_MAX_GB", "ODDE_OFFLOAD_LOG",
)
XL_SWITCHES = ("ODDE_XL", "ODDE_XL_STRICT", "ODDE_XL_CROSSCHECK")
ALLOCATOR = "PYTORCH_CUDA_ALLOC_CONF"  # Set by the big-mode lines and by `alloc_auto`.
# Raise if an optimization fails to install. carryon.py and ownprogram.py handle that error.
STRICT = {"ODDE_SERVED_LEVERS_STRICT": "1"}

_S_EXPORTS = {
    "ODDE_SERVED_LEVERS": "1",
    "CUEQ_TRITON_CACHE_DIR": "$KIT/levers/KIT/cueq_cache_shipped",
    "ODDE_ADDON_LEVERS": "dit_hoist,dit_align",
    "ODDE_ARM_Z": "1",
    **STRICT,
}
# Upstream environment variables that force bf16 autocast. Every line unsets them.
UPSTREAM_EXPOSED_UNUSED = ("OPENDDE_FORCE_SAMPLE_DIFFUSION_AMP", "OPENDDE_FORCE_CONFIDENCE_AMP")
# Environment variables that a line unsets unless it exports them.
_ALL_SWITCHES = tuple(
    dict.fromkeys(
        tuple(_S_EXPORTS)
        + UPSTREAM_EXPOSED_UNUSED
        + ARM_SWITCHES
        + OTHER_LINE_SWITCHES
        + SUPERSEDED_SWITCHES
        + FPF_SWITCHES
        + XL_SWITCHES
        + OFFLOAD_SWITCHES
        + TEST_HOOKS
        + (ALLOCATOR, "CUEQ_TRITON_TUNING")
        + SAMPLER_SWITCHES
    )
)
_S_UNSET = tuple(k for k in _ALL_SWITCHES if k not in _S_EXPORTS)
# Default pair offload settings. With ODDE_OFFLOAD_STRICT, the process exits if offloading fails to install.
_OFFLOAD_EXPORTS = {
    "ODDE_OFFLOAD": "all",
    "ODDE_OFFLOAD_STRICT": "1",
    "ODDE_OFFLOAD_ROWS": "256",
    "ODDE_OFFLOAD_CC": "auto",
    "ODDE_OFFLOAD_MEMFRAC": "0.80",
    "ODDE_OFFLOAD_XBUF": "host",
    "ODDE_OFFLOAD_PIN": "1",
    "ODDE_OFFLOAD_PITCHED": "1",
    "ODDE_OFFLOAD_DIFFZ": "1",
    "ODDE_OFFLOAD_DIFFZ_PERM": "1",
    "ODDE_OFFLOAD_DIFFZ_RELEASE": "1",
    "ODDE_OFFLOAD_DIFFZ_ROWS": "0",
    "ODDE_OFFLOAD_FREE_TEMPL": "1",
    "ODDE_OFFLOAD_BIGLN_LIMIT": str(1 << 31),
    "ODDE_OFFLOAD_ZINIT": "recompute",
    "ODDE_OFFLOAD_PWA_W": "full",
    "ODDE_OFFLOAD_OPM_ROWS": "0",
    "ODDE_OFFLOAD_DISTO": "rows",
    "ODDE_OFFLOAD_CYCLE_CKPT": "1",
}
_OFFLOAD_LEVERS = (
    "pair_offload_struct",
    "pair_offload_trunk",
    "pair_offload_conf",
    "diffz",
    "bigln_guard",
    "free_templ",
)
EXPANDABLE = "expandable_segments:True"
_XL_EXACT = {"ODDE_XL": "tri_ln", "ODDE_XL_STRICT": "1"}
_XL_LEVERS = ("xl_tri_ln",)
# Exact-mode TriMul, bound to `odde_trimul_bind`.
_FPF_EXACT = {
    "FPF_ENGINE": "opendde",
    "FPF_OPS": "trimul_out,trimul_in",
    "FPF_IMPL": "trimul_out=odde_trimul_bind:trimul_out,trimul_in=odde_trimul_bind:trimul_in",
}
_TRANSITION_EXACT = {"ODDE_TRANSITION": "exact"}
_TRIMUL_EXACT = {"ODDE_TRIMUL": "exact"}  # Without this, `odde_trimul_bind` raises FPFFallback and upstream runs.


def _with(exports: dict, add: dict) -> dict:
    return {**exports, **add}


def _unset_but(*keep: str) -> tuple:
    return tuple(k for k in _S_UNSET if k not in keep)


def _unset_for(exports: dict) -> tuple:
    return tuple(k for k in _ALL_SWITCHES if k not in exports)


@dataclass(frozen=True)
class Line:
    name: str
    hook: str | None  # Kit directory whose sitecustomize.py loads the optimizations.
    path_order: tuple
    exports: dict  # `$KIT` in a value expands to the fast_inference directory.
    unset: tuple
    levers: tuple
    tier: str  # One of "exact", "tolerance" or "tier2".
    note: str = ""
    fpf: str | None = None  # If set, in-process activation calls `fpf_engines.enable_from_env()`.
    allocator: str | None = None


_S_LEVERS = (
    "served_levers_hook", "cueq_tuned_cache", "dit_hoist", "dit_align", "arm_z",
    "drop_bond_mask",
    "lnstream",
    "tmpl_dedup", "keep_pool",
    "sched_host",
    "structok_sync",
    "json_oneshot",
    "prefetch",
    "zprep_hoist",
)
_U_LEVERS = tuple(x for x in _S_LEVERS if x != "arm_z") + ("arm_u",)
# Sampler optimizations. These values select opt_core's fast, big or exact pair-bias attention kernels.
SAMPLER_FAST_WORD, SAMPLER_BIG_WORD, SAMPLER_EXACT_WORD = "fast", "big", "exact"
_SP_FAST_EXPORTS = {
    "ODDE_DIT_ATTN": SAMPLER_FAST_WORD,
    "ODDE_ATOM_ATTN": SAMPLER_FAST_WORD,
    "ODDE_COND_DEDUPE": "1",
    "ODDE_DIT_FUSED": "1",
    "ODDE_DIT_LOWP": "fp16",
    "ODDE_ATOM_FUSED": "1",
}
_SP_FAST_LEVERS = ("dit_attn_apb", "atom_attn_apb", "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused")
_SP_EXACT_EXPORTS = {"ODDE_DIT_ATTN": SAMPLER_EXACT_WORD}
_SP_EXACT_LEVERS = ("dit_attn_exact",)
SAMPLER_LEVERS = _SP_FAST_LEVERS + _SP_EXACT_LEVERS

_TRIATTN_EXACT = {"ODDE_TRIATTN": "exact", "ODDE_ARM_T_SCOPE": "all"}
LINES: dict[str, Line] = {
    "S1": Line(
        "S1",
        HOOK,
        KIT_PATH_ORDER,
        _with(_S_EXPORTS, {**_FPF_EXACT, **_TRIATTN_EXACT, **_SP_EXACT_EXPORTS, **_TRIMUL_EXACT, **_TRANSITION_EXACT}),
        _unset_but(*_FPF_EXACT, *_TRIATTN_EXACT, *_SP_EXACT_EXPORTS, *_TRIMUL_EXACT, *_TRANSITION_EXACT),
        # No chunk_lift, which is not bit-identical at every size.
        _S_LEVERS
        + ("fpf_trimul_exact", "alloc_auto")
        + ("stepgraph", "triattn_exact", "triattn_conf")
        + _SP_EXACT_LEVERS
        + ("trimul_exact", "transition_exact"),
        "exact",
        "exact mode: optimized TriMul and attention kernels that give the same output as the "
        "original OpenDDE with `--det 1`",
        fpf="exact",
    ),
    "LSTAR2A": Line(
        "LSTAR2A",
        HOOK,
        KIT_PATH_ORDER,
        _with(
            _S_EXPORTS,
            {
                "ODDE_ARM_U": "1",
                "ODDE_ARM_U2_TRIMUL": "1",
                "ODDE_ARM_T_SCOPE": "all",
                "ODDE_TRIATTN": "fast",
                **_SP_FAST_EXPORTS,
                "ODDE_TRIMUL": "fast",
                "ODDE_LN": "fast",
                "ODDE_TRANSITION": "fast",
            },
        ),
        _unset_but(
            "ODDE_ARM_U", "ODDE_ARM_U2_TRIMUL", "ODDE_ARM_T_SCOPE", "ODDE_TRIATTN", *_SP_FAST_EXPORTS, "ODDE_TRIMUL",
            "ODDE_LN", "ODDE_TRANSITION",
        ),
        _U_LEVERS
        + ("alloc_auto", "arm_u23", "chunk_lift", "stepgraph", "triattn_core", "triattn_conf")
        + _SP_FAST_LEVERS
        + ("trimul_core", "ln_core", "transition_core"),
        "tier2",
        "fast mode: bf16 pair-stack kernels and fused diffusion kernels, with results that differ numerically "
        "from the original OpenDDE",
    ),
}
# Lines whose trunk optimizations are dropped when every input is below the small-input token threshold.
SMALL_LINES = ("S1", "LSTAR2A", "BIG_F")
LEVER_SWITCHES: dict[str, tuple] = {  # Optimization -> environment variables that enable it.
    "arm_z": ("ODDE_ARM_Z",),
    # Disabling `arm_u` also removes ODDE_ARM_Z, because `arm_u` includes `arm_z`.
    "arm_u": ("ODDE_ARM_U", "ODDE_ARM_T_SCOPE", "ODDE_ARM_Z"),
    "arm_u23": ("ODDE_ARM_U2_TRIMUL",),
    "trimul_core": ("ODDE_TRIMUL",),
    "transition_core": ("ODDE_TRANSITION",),
    "transition_exact": ("ODDE_TRANSITION",),
    "trimul_exact": ("ODDE_TRIMUL",),
    "ln_core": ("ODDE_LN",),
    "triattn_core": ("ODDE_TRIATTN",),
    "triattn_exact": ("ODDE_TRIATTN", "ODDE_ARM_T_SCOPE"),
    "triattn_conf": (),
    "fpf_trimul_exact": tuple(_FPF_EXACT),
    "xl_tri_ln": tuple(_XL_EXACT),
    "dit_attn_bf16": ("ODDE_DIT_ATTN",),
    "chunk_lift": (),
    "lnstream": (),
    "tmpl_dedup": (),
    "keep_pool": (),
    "structok_sync": (),
    "zprep_hoist": (),
    "sched_host": (),
    "sampler_amp": (),
    "writer_overlap": (),
    "json_oneshot": (),
    "prefetch": (),
    "stepgraph": (),
    "drop_bond_mask": (),
    "alloc_auto": (),
    "cueq_tuned_cache": ("CUEQ_TRITON_CACHE_DIR",),
    "served_levers_hook": ("ODDE_SERVED_LEVERS", "ODDE_SERVED_LEVERS_STRICT", "ODDE_ADDON_LEVERS"),
    "dit_hoist": (),
    "dit_align": (),
    "struct_pair_bf16": (),
    "tp_triatt": (),
    "no_dit_hoist": (),
    "sample_chunk": (),
    "pair_offload_trunk": (),
    "pair_offload_struct": (),
    "pair_offload_conf": (),
    "free_templ": (),
    "diffz": (),
    "dit_attn_apb": ("ODDE_DIT_ATTN",),
    "atom_attn_apb": ("ODDE_ATOM_ATTN",),
    "cond_dedupe": ("ODDE_COND_DEDUPE",),
    "dit_fused": ("ODDE_DIT_FUSED",),
    "dit_lowp": ("ODDE_DIT_LOWP",),
    "atom_fused": ("ODDE_ATOM_FUSED",),
    "dit_attn_exact": ("ODDE_DIT_ATTN",),
}
# Optimizations disabled by removing their name from a comma-separated variable.
LEVER_VALUE_SWITCHES: dict[str, tuple] = {
    "dit_hoist": ("ODDE_ADDON_LEVERS", "dit_hoist"),
    "dit_align": ("ODDE_ADDON_LEVERS", "dit_align"),
}
LEVER_OFF_EXPORTS: dict[str, dict] = {  # Exports that turn an optimization off when it is removed.
    "struct_pair_bf16": {"ODDE_TP_STRUCT_PAIR_DTYPE": "fp32"},
    "triattn_conf": {"ODDE_TRIATTN_CONF": "stock"},
    "tp_triatt": {"ROWPAIR_TRIATT_CORE": "torch"},
    "free_templ": {"ODDE_OFFLOAD_FREE_TEMPL": "0"},
    "diffz": {"ODDE_OFFLOAD_DIFFZ": "0"},
}
# Apply a LEVER_OFF_EXPORTS entry only if the variable named here is exported.
LEVER_OFF_EXPORTS_WITH: dict[str, str] = {"triattn_conf": "ODDE_TRIATTN"}
LEVER_DEPENDENTS: dict[str, tuple] = {  # Removing an optimization also removes its dependents.
    "served_levers_hook": ("dit_hoist", "dit_align", "arm_z", "arm_u", "arm_u23", "dit_attn_bf16") + SAMPLER_LEVERS,
    "dit_hoist": ("dit_align",),  # Keeping `dit_align` would re-enable `dit_hoist`.
    "arm_u": ("arm_u23", "triattn_core", "triattn_conf", "trimul_core", "transition_core"),
    "arm_z": ("triattn_exact", "triattn_conf", "transition_exact"),
    "triattn_core": ("triattn_conf",),
    "triattn_exact": ("triattn_conf",),
    "arm_u23": ("trimul_core",),
    "fpf_trimul_exact": ("trimul_exact",),
    "diffz": ("bigln_guard",),
    "dit_attn_apb": ("dit_fused", "dit_lowp"),
    "atom_attn_apb": ("atom_fused",),
    "dit_fused": ("dit_lowp",),
    "lnstream": ("stepgraph",),  # Without `lnstream`, the step graph cannot capture upstream's LayerNorm launches.
}
LEVER_NOT_SHEDDABLE: dict[str, str] = {  # Optimizations that cannot be removed alone, with the reason.
    "rowpair_tp": "the row-sharded pair representation is controlled by --n_gpu (use --n_gpu 1 instead)",
    "bigln_guard": (
        "a guard for the diffz code path of the offload optimization (torch 2.7.1 LayerNorm limit of 2^32 elements), "
        "disabled together with diffz"
    ),
}
_OFFLOAD_STAGE_OF_ROW = {"pair_offload_trunk": "trunk", "pair_offload_struct": "struct", "pair_offload_conf": "conf"}


def line_without(line: Line, levers: tuple) -> Line:
    """Return `line` with the given optimizations and their dependents removed."""
    drop = [x for x in levers if x in line.levers]
    if not drop:
        return line
    # Check the requested optimizations before adding their dependents.
    fixed = [x for x in drop if x in LEVER_NOT_SHEDDABLE]
    if fixed:
        raise ValueError(
            f"configuration {line.name}: "
            f"{', '.join(f'{x} cannot be disabled on its own: {LEVER_NOT_SHEDDABLE[x]}' for x in fixed)}"
        )
    unknown = [x for x in drop if x not in LEVER_SWITCHES]
    if unknown:
        raise ValueError(
            f"configuration {line.name}: cannot disable optimization(s) {unknown}, no rule in modes.LEVER_SWITCHES"
        )
    for x in list(drop):
        stack = list(LEVER_DEPENDENTS.get(x, ()))
        while stack:
            d = stack.pop()
            if d in line.levers and d not in drop:
                drop.append(d)
                stack.extend(LEVER_DEPENDENTS.get(d, ()))
    mem = [x for x in drop if line.name in BIG_LINES and x in BIG_MEM_LEVERS.get(line.name, ())]
    stage_rows = [x for x in drop if x in _OFFLOAD_STAGE_OF_ROW and "ODDE_OFFLOAD" in line.exports]
    if mem or stage_rows:
        on = [m for m in BIG_MEM_LEVERS[line.name] if m not in mem and _mem_lever_on(line, m)]
        stages = [
            s for s in (line.exports.get("ODDE_OFFLOAD") or "").replace("all", "trunk,struct,conf").split(",") if s
        ]
        stages = [s for s in stages if s not in {_OFFLOAD_STAGE_OF_ROW[r] for r in stage_rows}]
        if stage_rows and not stages:
            on = [m for m in on if m != "pair_offload"]
        base = big_line(line.name, tuple(on), note=line.note)
        if "pair_offload" in on and stage_rows:
            ex = dict(base.exports)
            ex["ODDE_OFFLOAD"] = ",".join(stages)
            staged = {r for st in stages for r in _OFFLOAD_STAGE_ROWS.get(st, ())} | {"diffz", "bigln_guard"}
            lv = tuple(x for x in base.levers if x not in _OFFLOAD_LEVERS or x in staged)
            base = Line(
                base.name, base.hook, base.path_order, ex, _unset_for(ex), lv, base.tier, base.note,
                fpf=base.fpf,
                allocator=base.allocator,
            )
        rest = tuple(x for x in drop if x not in mem and x not in stage_rows)
        out = line_without(base, rest) if rest else base
        return out if out.levers != line.levers or out.exports != line.exports else line
    keep = tuple(x for x in line.levers if x not in drop)
    exports = {k: v for k, v in line.exports.items() if not any(k in LEVER_SWITCHES.get(x, ()) for x in drop)}
    for x in drop:
        sw, tok = LEVER_VALUE_SWITCHES.get(x, (None, None))
        if sw and sw in exports:
            toks = [t for t in exports[sw].split(",") if t and t != tok]
            if toks:
                exports[sw] = ",".join(toks)
            else:
                del exports[sw]
        for k, v in LEVER_OFF_EXPORTS.get(x, {}).items():
            exports[k] = v
    for x, need in LEVER_OFF_EXPORTS_WITH.items():
        if need not in exports:
            for k in LEVER_OFF_EXPORTS.get(x, {}):
                exports.pop(k, None)
    fpf = line.fpf if "fpf_trimul_exact" not in drop else None
    path = line.path_order if "xl_tri_ln" not in drop else tuple(d for d in line.path_order if d != XL)
    return Line(
        line.name, line.hook, path, exports, _unset_for(exports), keep, line.tier, line.note,
        fpf=fpf,
        allocator=line.allocator,
    )


def _mem_lever_on(line: Line, m: str) -> bool:
    """Return whether memory optimization `m` of the `big` mode is active on `line`."""
    if m == "pair_offload":
        return bool(line.exports.get("ODDE_OFFLOAD"))
    if m == "no_dit_hoist":
        return "dit_hoist" not in line.levers
    rows = BIG_KIT_ROWS.get(m, ())
    return any(r in line.levers for r in rows) if rows else False


BIG_BASE_MODE = "fast"
BIG_BASE = "LSTAR2A"
BIG_LINES = ("BIG_F", "BIG_TP")
BIG_OFFLOAD_LINES = ("BIG_F",)
BIG_OFFLOAD_LINE = "BIG_F"
BIG_TP_LINE = "BIG_TP"
# TORCH_NCCL_AVOID_RECORD_STREAMS lets the allocator reuse memory right after opt_core's blocking collectives.
TP_EXPORTS = {
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "ROWPAIR_TRANSPOSE_INPLACE": "1",
    "ODDE_TP_STRUCT_PAIR_DTYPE": "bf16",
    "ROWPAIR_PARK_ZINIT": "1",
    "ROWPAIR_PARK_ZRES": "1",
    "ODDE_TP_STRUCT_TRIMUL_RB": "128",
    "ROWPAIR_NCCL_TIMEOUT_S": "600",
    "ROWPAIR_RANK_THREADS": "auto",
    "ROWPAIR_TRIATT_STAGE": "once",
}
TP_STRUCT_BF16_LEVER = "struct_pair_bf16"
TP_LEVER = "rowpair_tp"
TP_KERNEL_LEVERS = ("tp_triatt",)
BIG_MEM_LEVERS: dict[str, tuple] = {  # Line -> memory optimizations, in apply order.
    "BIG_F": ("pair_offload", "no_dit_hoist", "sample_chunk"),
    "BIG_TP": ("no_dit_hoist", "sample_chunk"),
}
BIG_OFFLOAD_STAGES = {"BIG_F": "all"}
_OFFLOAD_STAGE_ROWS = {
    "struct": ("pair_offload_struct", "free_templ"),
    "trunk": ("pair_offload_trunk",),
    "conf": ("pair_offload_conf",),
}
BIG_DROP = (
    # Fast-mode optimizations disabled on every big-mode line.
    "alloc_auto",
    "zprep_hoist",
    "dit_fused",
    "dit_lowp",
)
# Fast-mode optimizations disabled on the multi-GPU big-mode line.
BIG_TP_DROP = (
    "chunk_lift", "stepgraph", "keep_pool", "sched_host", "structok_sync", "tmpl_dedup", "zprep_hoist",
    "writer_overlap",
    "prefetch",
)  # Rank processes do not support DataLoader workers.
BIG_KIT_ROWS: dict[str, tuple] = {
    "pair_offload": _OFFLOAD_LEVERS,
    "no_dit_hoist": ("no_dit_hoist",),
    "sample_chunk": ("sample_chunk",),
}
# Memory optimization -> optimizations it disables.
BIG_KIT_ROWS_OFF: dict[str, tuple] = {
    "no_dit_hoist": ("dit_hoist", "dit_align"),
    "pair_offload": ("chunk_lift", "stepgraph", "keep_pool", "tmpl_dedup"),
}
_BIG_NOTES = {
    "BIG_F": (
        "fast mode with memory optimizations for large inputs: pair tensors kept in pinned host RAM and processed in "
        "blocks, diffusion samples generated in chunks, and the expandable-segments allocator"
    ),
    "BIG_TP": (
        "fast mode with memory optimizations for --n_gpu > 1: pair tensors sharded by row across GPUs, diffusion "
        "samples generated in chunks, and the expandable-segments allocator"
    ),
}


BIG_TRIMUL_WORD = "big"
BIG_TRIATTN_WORD = "big"
BIG_TRANSITION_WORD = "big"
BIG_LN_WORD = "big"
BIG_WORD_SWITCHES = {
    "ODDE_TRIMUL": BIG_TRIMUL_WORD,
    "ODDE_DIT_ATTN": SAMPLER_BIG_WORD,
    "ODDE_ATOM_ATTN": SAMPLER_BIG_WORD,
    "ODDE_LN": BIG_LN_WORD,
    "ODDE_TRANSITION": BIG_TRANSITION_WORD,
    "ODDE_TRIATTN": BIG_TRIATTN_WORD,
}


def big_line(name: str, mem_levers: tuple, settings: dict | None = None, note: str = "") -> Line:
    """Build a big-mode line from the fast line and the given memory optimizations."""
    settings = settings or {}
    base = LINES[BIG_BASE]
    exports = dict(base.exports)
    for _sw, _w in BIG_WORD_SWITCHES.items():
        if _sw in exports:
            exports[_sw] = _w
    levers = [x for x in base.levers if x not in BIG_DROP]
    exports = {
        k: v
        for k, v in exports.items()
        if k not in _XL_EXACT and not any(k in LEVER_SWITCHES.get(x, ()) for x in BIG_DROP)
    }
    levers = [x for x in levers if x not in _XL_LEVERS]
    path = OFFLOAD_PATH_ORDER if (name in BIG_OFFLOAD_LINES and "pair_offload" in mem_levers) else KIT_PATH_ORDER
    if "no_dit_hoist" in mem_levers:
        exports.pop("ODDE_ADDON_LEVERS", None)
    if name == BIG_TP_LINE:
        levers = [x for x in levers if x not in BIG_TP_DROP]
        exports.update(TP_EXPORTS)
        levers = levers + [TP_STRUCT_BF16_LEVER]
    stages = BIG_OFFLOAD_STAGES.get(name, "all")
    if "pair_offload" in mem_levers:
        exports.update(_OFFLOAD_EXPORTS)
        exports["ODDE_OFFLOAD"] = stages
        for switch, s in (
            ("ODDE_OFFLOAD_ROWS", "rows"),
            ("ODDE_OFFLOAD_CC", "cc"),
            ("ODDE_OFFLOAD_MEMFRAC", "memfrac"),
            ("ODDE_OFFLOAD_PIN", "pin"),
        ):
            if settings.get(("pair_offload", s)):
                exports[switch] = str(settings[("pair_offload", s)])
        if exports.get("ODDE_OFFLOAD_PIN") not in ("0", "1"):
            raise ValueError(
                f"ERROR: invalid pair_offload pin={exports.get('ODDE_OFFLOAD_PIN')!r}, expected 1 (pinned host "
                "buffers, fails if they cannot be allocated) or 0 (pageable host buffers)"
            )
    for m in mem_levers:
        levers = [x for x in levers if x not in BIG_KIT_ROWS_OFF.get(m, ())]
    for m in mem_levers:
        levers += [x for x in BIG_KIT_ROWS.get(m, ()) if x not in levers]
    if "pair_offload" in mem_levers and stages != "all":
        staged = {r for st in stages.split(",") for r in _OFFLOAD_STAGE_ROWS.get(st, ())} | {"diffz", "bigln_guard"}
        levers = [x for x in levers if x not in _OFFLOAD_LEVERS or x in staged]
    if name == BIG_TP_LINE:
        levers.append(TP_LEVER)
        levers += list(TP_KERNEL_LEVERS)
    return Line(
        name, HOOK, path, exports, _unset_for(exports), tuple(levers), "tier2", note or _BIG_NOTES[name],
        allocator=EXPANDABLE,
    )


LINES.update({n: big_line(n, BIG_MEM_LEVERS[n]) for n in BIG_LINES})

MODE_LINES: dict[str, str | None] = {"off": None, "exact": "S1", "fast": "LSTAR2A", "big": "BIG_F"}
DETERMINISM: dict[str, str] = {
    "off": "the original OpenDDE's `--det` behavior (PyTorch deterministic algorithms, no kit settings)",
    "exact": (
        "bitwise vs stock UNDER the deterministic recipe (`det.py`, `--det 1`); at shipped defaults (`--det 0`): "
        "band — the composition replaces the stock's kernels (FPF TriMul, "
        "ARM Z), a different deterministic order than stock's own run-to-run variation"
    ),
    "fast": "deterministic with `--det 1` (`--det 0` = default numerics)",
    "big": (
        "deterministic with `--det 1`, but chunked sampling and bf16 kernels make results differ from the original "
        "OpenDDE at any `--det` level"
    ),
}
assert MODE_LINES[BIG_BASE_MODE] == BIG_BASE
DEFAULT_MODE = "fast"


class OpenModeError(ValueError):
    """Raised when a mode is misconfigured or cannot be applied."""


@dataclass
class Resolution:
    mode: str | None
    line: Line | None
    tree: str
    exports: dict = field(default_factory=dict)
    unset: tuple = ()
    sys_path: list = field(default_factory=list)
    hook_dir: str | None = None
    shim: str | None = None
    levers: tuple = ()
    notes: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.mode or (self.line.name if self.line else "off")

    def pythonpath(self) -> str:
        return os.pathsep.join(self.sys_path)


def check_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    return m


def kit_dir(tree: str, key: str) -> str:
    head, _, rest = key.partition("/")
    if head not in KIT_DIRS:
        raise KeyError(f"unknown kit key {key!r}")
    return os.path.join(tree, "opt", KIT_DIRS[head], *([rest] if rest else []))


def kit_layer(tree: str) -> str:
    return kit_dir(tree, KIT_LAYER)


def is_mode_name(mode_or_line: str) -> bool:
    """Return True if the name is a mode name rather than a line name."""
    key = (mode_or_line or "").strip()
    return key not in LINES and key.lower() in MODES


def line_of(mode_or_line: str) -> Line | None:
    """Return the Line for a mode or line name, or None for `off`."""
    key = (mode_or_line or "").strip()
    if key in LINES:
        return LINES[key]
    if key.lower() in MODES:
        ln = MODE_LINES[key.lower()]
        return LINES[ln] if ln else None
    if key.upper() in LINES:
        return LINES[key.upper()]
    raise ValueError(
        f"unknown mode or configuration {mode_or_line!r}. Modes: {', '.join(MODES)}. Configurations: {', '.join(LINES)}"
    )


def expandable_is_off(env) -> bool:
    return "expandable_segments:False" in env.get(ALLOCATOR, "").replace(" ", "")


def resolve(mode_or_line: str, tree: str, environ: dict | None = None) -> Resolution:
    """Resolve a mode or line name to exports, sys.path and hook shim.

    Does not modify os.environ.
    """
    env = os.environ if environ is None else environ
    key = (mode_or_line or "").strip()
    is_mode = is_mode_name(key)
    line = line_of(key)
    if line is not None and line.name in BIG_LINES:
        from . import big as _big

        line = _big.compose(line.name, env)
    if line is not None and line.name in SMALL_LINES and not (set(line.levers) & set(_OFFLOAD_LEVERS)):
        from . import smalln as _smalln

        line = _smalln.compose(line, env)
    if line is not None and "chunk_lift" in line.levers:
        from . import chunklift as _chunklift

        line = _chunklift.compose(line)
    if line is not None and "stepgraph" in line.levers:
        from . import stepgraph as _stepgraph

        line = _stepgraph.compose(line)
    from . import stockknob as _stockknob

    line = _stockknob.compose(line, env)
    from . import ablate as _ablate

    line = _ablate.compose(line, env)
    res = Resolution(mode=key.lower() if is_mode else None, line=line, tree=tree)
    if line is None:
        res.notes.append(
            "off (original OpenDDE code): no optimization environment variables set and no kit directories on the path"
        )
        return res
    if line.name in BIG_LINES and line is not LINES[line.name]:
        res.notes.append(f"big: {line.note}")
    kr = kit_dir(tree, "fast_inference")
    res.exports = {k: v.replace("$KIT", kr) for k, v in line.exports.items()}
    res.unset = tuple(k for k in line.unset if not (line.allocator and k == ALLOCATOR))
    res.sys_path = [kit_dir(tree, k) for k in line.path_order]
    if line.hook:
        res.hook_dir = kit_dir(tree, line.hook)
        res.shim = os.path.join(res.hook_dir, SHIM)
    elif line.path_order:
        res.hook_dir = res.sys_path[0]
        res.shim = os.path.join(res.hook_dir, SHIM)
    res.levers = tuple(line.levers)
    for k in res.unset:
        if env.get(k) not in (None, ""):
            res.notes.append(f"{k}={env.get(k)!r} must not be set for configuration {line.name}, unsetting it")
    if line.allocator:
        res.exports[ALLOCATOR] = env[ALLOCATOR] if expandable_is_off(env) else line.allocator
    elif env.get(ALLOCATOR):
        res.notes.append(
            f"{ALLOCATOR}={env.get(ALLOCATOR)!r} must not be set for configuration {line.name}, unsetting it"
        )
    return res


def describe_line(res: Resolution) -> str:
    if res.line is None:
        return "off"
    parts = []
    for k, v in res.exports.items():
        if v.startswith(res.tree):
            v = "$MODEL_OPT" + v[len(res.tree) :]
        parts.append(f"{k}={v}")
    hook = f"hook={os.path.basename(res.line.hook)}" if res.line.hook else "hook=none"
    return f"{res.line.name}({hook}; {' '.join(parts)})"


def jit_cache_key() -> str:
    import sys as _sys
    from opt_core import jit_cache

    try:
        return jit_cache.key()
    except jit_cache.StackKeyUnknown as e:
        k = jit_cache.key(strict=False)
        _sys.stderr.write(
            f"[opendde-opt] JIT cache key {k!r} is incomplete in this environment ({e}). On a GPU "
            "machine the full key is used.\n"
        )
        return k


_KNOB_SITES = {"triatt_kernel": "cueq_triatt", "trimul_kernel": "cueq_trimul"}  # Must match settings.KERNEL_KNOBS.
RUN_FACTS = ("ODDE_STOCK_KNOBS",)
KERNEL_SITES = ("cueq_triatt", "cueq_trimul")  # Must match lncensus.KERNEL_SITES.


def route_word(line, mode: str | None, n_gpu: int = 1) -> str:
    """Return the label for a line, adding `_x<P>` for P > 1 GPUs."""
    if line is None:
        base = "stock"
    else:
        base = mode if mode in ("exact", "fast", "big") else f"line-{line.name}"
    return base + (f"_x{int(n_gpu)}" if int(n_gpu or 1) > 1 else "")


def kernel_expectations(line, *, ln_requested: bool, n_gpu: int = 1, knobs: dict | None = None) -> dict:
    """Return which of upstream's accelerated kernels are expected to run for `line`."""
    exp = {
        "fast_layernorm": (
            {"kind": "engaged", "reason": None}
            if ln_requested
            else {"kind": "off-by-route", "reason": "LAYERNORM_TYPE_unset(upstream_default_torch:layers.py:25-30)"}
        )
    }
    for site in KERNEL_SITES:
        owners = [lv for lv in (line.levers if line is not None else ()) if lv in registry.KERNEL_SITE_OWNERS[site]]
        exp[site] = {
            "kind": "off-by-route" if owners else "engaged",
            "reason": "+".join(owners) if owners else None,
            "resolved": "cuequivariance",
            "need_stack": True,
        }
        flag = next((f for f, st in _KNOB_SITES.items() if st == site), None)
        if flag and (knobs or {}).get(flag):
            exp[site] = {"kind": "user", "reason": f"{flag}={knobs[flag]}", "resolved": None, "need_stack": False}
    return exp
