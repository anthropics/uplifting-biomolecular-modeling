"""Define the optimizations and environment variables that each Boltz-2 mode enables.

Modes other than `off` run in a persistent worker process.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .registry import DIT as _DIT, TRUNK as _TRUNK

MODE_NAMES = ("off", "exact", "fast", "big")
DEFAULT_MODE = "fast"
PINNED_ROUTE = "worker"

# CUDA graphs and caching for the diffusion sampler.
_SAMPLER_ROW = {"BOLTZ_SAMPLER_ROLLOUT": "graph", "BOLTZ_DIT_HOIST": "2"}
# Token transformer optimizations for `exact`, bit-identical to upstream. `sba` uses ATen's
# roundings, and `smx` is a softmax replica compared bitwise at run time.
_DITEXACT_ROW = {"BOLTZ_DIT_EXACT": "par,mask,sba,smx,glue"}
# Trunk CUDA graphs, used up to 300 tokens.
# Do not add `sovl` here. It races with the `resid` optimization at small sizes.
_GRAPH_TRUNK_ROW = {"BOLTZ_GRAPH_TRUNK": "pf,pfnoseq,templ", "BOLTZ_GRAPH_TRUNK_MAX_TOKENS": "300"}
# Mode `exact` keeps cuEquivariance kernels on and aims for bit-identical output, with optimizations
# such as the ATen layer_norm replica.
# Variables of `exact` that `fast` does not inherit.
_EXACT_ONLY = ("BOLTZ_DIT_EXACT", "BOLTZ_TRIATTN_EXACT", "BOLTZ_EXACTLN_RESID")
_EXACT_ROW = dict(
    {"BOLTZ_LEVERS": "resid,mask2", **_SAMPLER_ROW, "BOLTZ_SAMPLER_ALIGN": "aligncap", **_DITEXACT_ROW},
    BOLTZ_FPF_TRIMUL="exact",
    BOLTZ_FPF_TRIMUL_PROVIDER="exact",
    BOLTZ_TRANSITION="exact",
    BOLTZ_PAIRBLOCK="cueq",
    BOLTZ_TRIATTN_EXACT="1",
    BOLTZ_TEMPL_SKIP="1",
    BOLTZ_EXACTLN="core",  # Bitwise replica of ATen's layer_norm forward.
    BOLTZ_EXACTLN_RESID="on",
    **_GRAPH_TRUNK_ROW,
    # Remove redundant work, such as casts and masks in MSA chunk loops, using
    # upstream's function bodies, verbatim.
    BOLTZ_WASTE="chunkcast,opmmask,opmdiv,ctorskip",
    BOLTZ_MSA2="pwa2x,trans2x",  # Fused MSA kernels, compared bitwise against upstream at run time.
    BOLTZ_ATOM="keys,glue",
    BOLTZ_WRITER="overlap",
    BOLTZ_PREFETCH="persistent",
)
# Mode `fast` builds on `exact` with lower-precision kernels or reordered reductions.
_FAST_ROW = dict(
    {k: v for k, v in _EXACT_ROW.items() if k not in _EXACT_ONLY and k not in ("BOLTZ_WRITER", "BOLTZ_PREFETCH")},
    BOLTZ_PAIRBLOCK="default",
    BOLTZ_PAIRBLOCK_C64="1",
    BOLTZ_TRANSITION="fast",
    BOLTZ_FPF_TRIMUL="1",
    BOLTZ_FPF_TRIMUL_PROVIDER="fast",
    BOLTZ_FPF_MSA="opm,pwa",
    **_GRAPH_TRUNK_ROW,
    BOLTZ_PAIRFUSE="bf16,trimul=core.fast,triatt=core.fast,transition=core.fast",
    BOLTZ_SAMPLER_ALIGN="jacobi64",
    BOLTZ_SAMPLER_DIT="bf16",
    BOLTZ_MSA2="trans2",
    BOLTZ_CONF="condproj",
    BOLTZ_ATOM="keys,fused",
    BOLTZ_ATOM_GEMM="bf16",
    BOLTZ_WRITER=_EXACT_ROW["BOLTZ_WRITER"],
    BOLTZ_PREFETCH="persistent",
)
_F2_ROW = {"BOLTZ_TRIATTN": "flash", "BOLTZ_TRIATTN_MIN_TOKENS": "300"}
_TRIMUL_ROW = {k: _FAST_ROW[k] for k in ("BOLTZ_FPF_TRIMUL", "BOLTZ_FPF_TRIMUL_PROVIDER")}
# Memory-saving settings for `big`, chunking 256 rows at a time.
_XL_ROW = {
    "BOLTZ_XL": "1",
    "BOLTZ_XL_LEVERS": "trans,cond,free,relpos",
    "BOLTZ_XL_MIN_TOKENS": "0",
    "BOLTZ_XL_TRANS_ROWS": "256",
    "BOLTZ_XL_COND_ROWS": "256",
    "BOLTZ_XL_COND_FP32": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
# Mode `big` builds on `fast` but drops optimizations that hold resident memory.
# Pair stack options for `big`: flash triangle attention, or the fused pair stack of `fast`.
BIG_ATTN_BASES = ("flash", "pairtrack")
BIG_ATTN_BASE = "pairtrack"
_PAIRTRACK_WORDS = ("BOLTZ_PAIRBLOCK", "BOLTZ_TRANSITION", "BOLTZ_PAIRFUSE", "BOLTZ_CONF")
_BIG_OUT_WORDS = _PAIRTRACK_WORDS if BIG_ATTN_BASE == "flash" else ()
# Token count above which `rollout` falls back to the eager sampler.
SAMPLER_MAX_TOKENS_ENV = "BOLTZ_SAMPLER_MAX_TOKENS"
# Sampler optimizations that `big` disables to save memory.
BIG_SAMPLER_GROUP = ("rollout", "dit_hoist", "align_jacobi64")
# Limits for BIG_SAMPLER_GROUP, as (minimum GPU memory in MiB, max tokens).
BIG_SAMPLER_CEILINGS = ((79_000, 2000), (39_000, 1200))
# Build the fused DiT weights at sample() entry and free them at exit.
_BIG_DIT_WORD = _FAST_ROW["BOLTZ_SAMPLER_DIT"] + ",weights=sample"
_BIG_PAIRFUSE_WORD = "bf16,trimul=core.big,triatt=core.big,transition=core.big"
_BIG_ATOM_WORDS = {"BOLTZ_ATOM_GEMM": (_FAST_ROW["BOLTZ_ATOM_GEMM"], ("BOLTZ_ATOM_RELEASE", "sample"))}
_BIG_ROW = {
    **{
        kk: vv
        for k, v in _FAST_ROW.items()
        if k not in _BIG_OUT_WORDS and k not in ("BOLTZ_WRITER", "BOLTZ_PREFETCH")
        for kk, vv in (
            [(k, _BIG_PAIRFUSE_WORD)]
            if k == "BOLTZ_PAIRFUSE"
            else [(k, "big")]
            if k == "BOLTZ_FPF_TRIMUL_PROVIDER"
            else [(k, _BIG_DIT_WORD)]
            if k == "BOLTZ_SAMPLER_DIT"
            else [(k, v), _BIG_ATOM_WORDS[k][1]]
            if k in _BIG_ATOM_WORDS
            else [(k, v), (SAMPLER_MAX_TOKENS_ENV, "card")]
            if k == "BOLTZ_SAMPLER_ALIGN"
            else [(k, v)]
        )
    },
    **(_F2_ROW if BIG_ATTN_BASE == "flash" else {}),
    "BOLTZ_PRECISION": "dit_tf32",
    **_XL_ROW,
    "BOLTZ_WRITER": _FAST_ROW["BOLTZ_WRITER"],
    "BOLTZ_PREFETCH": _FAST_ROW["BOLTZ_PREFETCH"],
}
_BIG_ROW["BOLTZ_TRANSITION"] = "big"


# Kit files, relative to boltz2/opt/.
_WORKER_FILES_COMMON = [
    f"{_TRUNK}/boltz_trunk_levers.py",
    f"{_DIT}/src/boltz_graph_patch.py",
    f"{_DIT}/src/boltz_dit_hoist.py",
    f"{_DIT}/src/make_worker_variant.py",
]
_F2_FILES = [f"{_TRUNK}/boltz_flash_triattn_patch.py"]
ROUTED_KERNELS: Dict[str, List[str]] = {"exact": [], "fast": [], "big": ["flash_triattn"]}
KERNEL_EXPORTS: Dict[str, Dict[str, str]] = {}

# Patch modules to attach. Hooks on the same upstream module run in list order, so `graph` comes
# after the patches whose kernels it captures.
_EXACT_ATTACH = [
    "templ", "trimul", "transition", "pairblock", "triattn_exact", "sampler", "ditexact", "exactln", "waste", "msa2",
    "graph", "templskip", "atom", "writer", "prefetch",
]
_FAST_ATTACH = [
    "templ", "trimul", "transition", "pairblock", "pairfuse", "sampler", "exactln", "waste", "msa", "msa2", "conf",
    "graph", "templskip", "atom", "writer", "prefetch",
]

MODES: Dict[str, dict] = {
    "off": {
        "tier": None,
        "levers": [],
        "env": {},
        "route": "stock_cli",
    },
    "exact": {
        "tier": 1,
        "levers": [
            "resid", "mask2", "rollout", "dit_hoist", "align_aligncap", "dit_par", "dit_mask", "dit_sba", "dit_smx",
            "dit_glue", "fpf_trimul_exact", "fused_transition", "pairblock", "triattn_exact", "templ_skip", "exactln",
            "exactln_resid", "graph_trunk", "waste_chunkcast", "waste_opmmask", "waste_opmdiv", "waste_ctorskip",
            "msa_pwa_exact", "msa_trans2_exact", "atom_keys_gather", "atom_glue_hoist", "writer_overlap", "prefetch",
        ],
        "env": dict(_EXACT_ROW),
        "off": {},
        "route": PINNED_ROUTE,
        "worker_base": f"{_TRUNK}/src/bz_worker_lev.py",
        "variant": "bz2dit",
        "kernels": "on",
        "stage": list(_WORKER_FILES_COMMON),
        "attach": list(_EXACT_ATTACH),
    },
    "fast": {
        "tier": 2,
        "levers": [
            "resid", "mask2", "rollout", "dit_hoist", "align_jacobi64", "dit_fused", "pairblock", "flash_triattn",
            "pairblock_c64", "templ_skip", "fused_transition", "fpf_trimul", "fpf_opm", "fpf_pwa", "pairfuse",
            "exactln", "graph_trunk", "waste_chunkcast", "waste_opmmask", "waste_opmdiv", "waste_ctorskip",
            "msa_trans2", "condproj", "atom_keys_gather", "atom_fused", "atom_gemm", "writer_overlap", "prefetch",
        ],
        "env": dict(_FAST_ROW),
        "off": {},
        "attach": list(_FAST_ATTACH),
        "route": PINNED_ROUTE,
        "worker_base": f"{_TRUNK}/src/bz_worker_levf2.py",
        "variant": "bz2dit",
        "kernels": "on",
        "stage": list(_WORKER_FILES_COMMON) + list(_F2_FILES),
    },
    "big": {
        "tier": 2,
        "levers": (
            [
                "resid", "mask2", "rollout", "dit_hoist", "align_jacobi64", "dit_fused", "templ_skip",
                "flash_triattn", "fpf_trimul", "fpf_opm", "fpf_pwa", "exactln", "graph_trunk", "waste_chunkcast",
                "waste_opmmask", "waste_opmdiv", "waste_ctorskip", "msa_trans2", "atom_keys_gather", "atom_fused",
                "atom_gemm", "dit_tf32", "xl_trans", "xl_cond", "xl_free", "relpos_lazy", "expandable_segments",
                "writer_overlap", "prefetch",
            ]
            if BIG_ATTN_BASE == "flash"
            else [
                "resid", "mask2", "rollout", "dit_hoist", "align_jacobi64", "dit_fused", "pairblock", "flash_triattn",
                "pairblock_c64", "templ_skip", "fused_transition", "fpf_trimul", "fpf_opm", "fpf_pwa", "pairfuse",
                "exactln", "graph_trunk", "waste_chunkcast", "waste_opmmask", "waste_opmdiv", "waste_ctorskip",
                "msa_trans2", "condproj", "atom_keys_gather", "atom_fused", "atom_gemm", "dit_tf32", "xl_trans",
                "xl_cond", "xl_free", "relpos_lazy", "expandable_segments", "writer_overlap", "prefetch",
            ]
        ),
        "env": dict(_BIG_ROW),
        "sampler_ceiling": True,
        "off": {
            "rollout": "rule:big_no_graphs",  # No CUDA graphs in `big`.
            "dit_hoist": "needs:rollout",  # The `dit_hoist` cache is read inside the captured `rollout` loop.
            "graph_trunk": "rule:big_no_graphs",
            "fpf_pwa": "measured_memory_2.8GiB_alloc_peak",  # Fused pair-weighted averaging increases peak memory.
        },
        "route": PINNED_ROUTE,
        "worker_base": f"{_TRUNK}/src/bz_worker_levf2.py",
        "variant": "bz2dit",
        "kernels": "on",
        "attach": (
            [
                "templ", "trimul", "sampler", "exactln", "waste", "msa", "msa2", "graph", "templskip", "atom",
                "precision", "xl", "writer", "prefetch",
            ]
            if BIG_ATTN_BASE == "flash"
            # `xl` comes after the Transition patches that it wraps.
            else [
                "templ", "trimul", "transition", "pairblock", "pairfuse", "sampler", "exactln", "waste", "msa", "msa2",
                "conf", "graph", "templskip", "atom", "precision", "xl", "writer", "prefetch",
            ]
        ),
        "stage": list(_WORKER_FILES_COMMON) + list(_F2_FILES),
    },
}

# Default worker arguments. worker_args() overrides `kernels`.
WORKER_ARGS = {"mode": "fast", "kernels": "off", "num_workers": "1", "pipeline": "1", "keep_on_gpu": "1"}

# Per-mode reporting variables, which do not change results.
EVIDENCE_ENV = {"off": {}, "exact": {}, "fast": {"BOLTZ_TRIATTN_REPORT": "1"}, "big": {"BOLTZ_TRIATTN_REPORT": "1"}}
VERBOSE_WORDS = ("BOLTZ_GRAPH_DEBUG", "BOLTZ_DIT_HOIST_DEBUG", "BOLTZ_SAMPLER_DEBUG", "BOLTZ_WASTE_VERBOSE")

# Environment variables set when `big` runs on several GPUs.
TP_EXPORTS = {
    "ROWPAIR_TRIATT_STAGE": "once",
    "ROWPAIR_HOST_SLAB": "lease",
    "ROWPAIR_RANK_THREADS": "auto",
    "ROWPAIR_PARK_ZINIT": "recompute",
    "ROWPAIR_MSA_HOST": "rank0",
    "ROWPAIR_CONF_PARK_ZTRUNK": "1",
    "ROWPAIR_TRANSPOSE_INPLACE": "1",
    # With this or ROWPAIR_CONF_PARK_ZTRUNK on, the trunk pair output `z` is consumed, and reading
    # it afterward raises an error.
    "ROWPAIR_FREE_ZTRUNK": "1",
    "ROWPAIR_MSA_M_LAYOUT": "token_sharded",
    "ROWPAIR_TRIATT_CORE": "tier:big",
    "ROWPAIR_TRIMUL_KERNELS": "fpf_v4",
}


def placement_findings(exports: Dict[str, Optional[str]], schedule: Dict[str, object]) -> Tuple[List[str], List[str]]:
    """Compare a rank's reported placements with its ROWPAIR_* settings.

    Returns (fallbacks, problems).
    """
    fallbacks: List[str] = []
    problems: List[str] = []
    on = lambda k: str(exports.get(k) or "").strip() not in ("", "0")  # noqa: E731
    if on("ROWPAIR_PARK_ZINIT"):
        w = schedule.get("park_z_init")
        if w is None or str(w) == "device":
            fallbacks.append(
                f"park_z_init={w} under ROWPAIR_PARK_ZINIT=1 (the initial pair shard stayed on the device)"
            )
        elif str(w).startswith("host_pageable"):
            fallbacks.append(f"park_z_init={w} (pinned host memory unavailable, using pageable host memory)")
    want = str(exports.get("ROWPAIR_MSA_HOST") or "").strip()
    if want not in ("", "0"):
        want = "all" if want == "1" else want
        got = schedule.get("msa_host")
        if str(got) != want:
            problems.append(
                f"msa_host={got} under ROWPAIR_MSA_HOST={want} (host placement of the raw MSA features was not "
                "enabled in the MSA module)"
            )
        where = str(schedule.get("msa_host_where") or "")
        if "host_pageable" in where:
            fallbacks.append(
                f"msa_host_where={where} (pinned host memory unavailable for a raw MSA feature, "
                "using pageable host memory)"
            )
    words = [w for w in str(schedule.get("conf_ztrunk") or "").split(",") if w and w != "-"]
    entry = schedule.get("conf_ztrunk_entry")
    if on("ROWPAIR_CONF_PARK_ZTRUNK"):
        if entry is None or not str(entry).startswith("parked:"):
            fallbacks.append(
                f"conf_ztrunk_entry={entry} under ROWPAIR_CONF_PARK_ZTRUNK=1 (the trunk shard was not moved to the "
                "host at the start of sampling)"
            )
        elif "host_pageable" in str(entry):
            fallbacks.append(f"conf_ztrunk_entry={entry} (pinned host memory unavailable, using pageable host memory)")
        bad = [w for w in words if not w.startswith("parked:")]
        if bad:
            fallbacks.append(
                f"conf_ztrunk={','.join(words)} under ROWPAIR_CONF_PARK_ZTRUNK=1 (a confidence pass "
                "read a resident trunk shard)"
            )
    elif on("ROWPAIR_FREE_ZTRUNK") and words and words[-1] != "inplace":
        fallbacks.append(
            f"conf_ztrunk={','.join(words)} under ROWPAIR_FREE_ZTRUNK=1 without host offloading (the last confidence "
            "pass did not embed in place)"
        )
    want_m = str(exports.get("ROWPAIR_MSA_M_LAYOUT") or "").strip()
    if want_m and want_m not in ("token_sharded", "replicated"):
        problems.append(f"ROWPAIR_MSA_M_LAYOUT={want_m} is not a valid layout, expected token_sharded or replicated")
    elif want_m:
        got = schedule.get("msa_m")
        if str(got) != want_m:
            problems.append(
                f"msa_m={got} with ROWPAIR_MSA_M_LAYOUT={want_m} (the MSA module did not use the requested layout)"
            )
    if on("ROWPAIR_TRANSPOSE_INPLACE"):
        tf = schedule.get("pairstack_transpose")
        if str(tf) != "inplace":
            problems.append(
                f"pairstack_transpose={tf} under ROWPAIR_TRANSPOSE_INPLACE=1 (the ending-node transpose in the pair "
                "block did not run in place)"
            )
    ps = schedule.get("conf_pairstack")
    if ps is not None and str(ps) != "inplace":
        problems.append(
            f"conf_pairstack={ps} (the confidence Pairformer ran on a copy of the pair rows, so two copies of "
            "the shard were in memory)"
        )
    return fallbacks, problems


# Why modes other than `off` cannot run through upstream's CLI.
CLI_ROUTE = {
    "off": None,
    "exact": ("exact mode cannot run inside `boltz predict`. Use `boltz2-opt pred --mode exact` (route=worker)"),
    "fast": ("fast mode cannot run inside `boltz predict`. Use `boltz2-opt pred --mode fast` (route=worker)"),
    "big": ("big mode cannot run inside `boltz predict`. Use `boltz2-opt pred --mode big` (route=worker)"),
}


LEVER_ATTACH = {  # Maps optimizations to the patch modules that install them.
    "fpf_trimul_exact": "trimul",
    "fpf_trimul": "trimul",
    "fused_transition": "transition",
    "pairblock": "pairblock",
    "pairblock_c64": "pairblock",
    "triattn_exact": "triattn_exact",
    "templ_skip": "templskip",
    "fpf_opm": "msa",
    "fpf_pwa": "msa",
    "xl_trans": "xl",
    "xl_cond": "xl",
    "xl_free": "xl",
    "relpos_lazy": "xl",
    "expandable_segments": "xl",
    "writer_overlap": "writer",
    "prefetch": "prefetch",
    "rollout": "sampler",
    "align_jacobi64": "sampler",
    "align_aligncap": "sampler",
    "dit_fused": "sampler",
    "condproj": "conf",
    "tfeat": "conf",
    "tdummy": "conf",
    "dit_smx": "ditexact",
    "dit_glue": "ditexact",
    "exactln_resid": "exactln",
    "msa_pwa_exact": "msa2",
    "dit_par": "ditexact",
    "dit_mask": "ditexact",
    "dit_sba": "ditexact",
    "exactln": "exactln",
    "graph_trunk": "graph",
    "pairfuse": "pairfuse",
    "waste_chunkcast": "waste",
    "waste_opmmask": "waste",
    "waste_opmdiv": "waste",
    "waste_ctorskip": "waste",
    "msa_trans2": "msa2",
    "msa_trans2_exact": "msa2",
    "atom_keys_gather": "atom",
    "atom_glue_hoist": "atom",
    "atom_fused": "atom",
    "atom_gemm": "atom",
    "dit_tf32": "precision",
    "dit_bf16": "precision",
    "dit_attn_bf16": "precision",
    "seq_bf16": "precision",
}
CARD_ATTACH_OF = LEVER_ATTACH
NEEDS = {  # Maps optimizations to their prerequisites.
    "dit_par": ("dit_hoist",),
    "dit_mask": ("dit_hoist",),
    "dit_sba": ("dit_hoist",),
    "dit_smx": ("dit_hoist",),
    "dit_glue": ("dit_hoist",),
    "dit_fused": ("rollout",),
    "align_jacobi64": ("rollout",),
    "align_aligncap": ("rollout",),
    "exactln_resid": ("exactln",),
    "pairblock_c64": ("pairblock",),
    "triattn_exact": ("pairblock",),
    "atom_gemm": ("atom_fused",),
}
NEEDS_IN = {"fast": {"flash_triattn": ("pairblock",)}, "big": {"dit_fused": ()}}


def _unit(lever: str) -> str:
    import re as _re
    from .registry import LEVERS as _L

    m = _re.match(r"\s*([A-Za-z0-9_.]+)", str(_L[lever].get("value") or ""))
    return m.group(1) if m else ""


OFF_KEYS = ("card_off", "off", "run_off", "tp_off")


def take_off(row: dict, lever: str, reason: str, key: str, env_names=None, attach=None) -> None:
    """Disable `lever` in `row`, record `reason` under row[key], and disable its dependents."""
    from .registry import LEVERS as _L

    if lever not in row.get("levers", []):
        return
    row["levers"] = [x for x in row["levers"] if x != lever]
    env = dict(row.get("env") or {})
    sw = _L[lever]["switch"]
    if env_names is not None:
        for k in env_names:
            env.pop(k, None)
    elif sw in env:
        if any(_L[x]["switch"] == sw for x in row["levers"]):
            unit = _unit(lever)
            env[sw] = ",".join(t for t in (w.strip() for w in env[sw].split(",")) if t and t != unit)
        else:
            for k in [k for k in env if k == sw or k.startswith(sw + "_")]:
                env.pop(k)
    for k in _L[lever].get("words") or ():
        env.pop(k, None)
    row["env"] = env
    a = attach or LEVER_ATTACH.get(lever)
    if a and a not in {LEVER_ATTACH.get(x) for x in row["levers"]}:
        row["attach"] = [x for x in (row.get("attach") or []) if x != a]
    row.setdefault(key, {})[lever] = str(reason)
    needs = dict(NEEDS)
    needs.update(NEEDS_IN.get(row.get("mode") or "", {}))
    for dep, on in needs.items():
        if dep in row["levers"] and lever in on:
            take_off(row, dep, (f"needs:{lever}" if key == "off" else reason), key)


# Optimizations each mode disables per compute capability.
#
# On 8.0 exact's fused pair transition and fused triangle-attention block serve inside a row range,
# by name — a per-call size gate inside each lever, opt_core.attn.pair_fused.exact_rows_rule /
# pairblock.CARD_ROWS (boltz2_opt.rowfloor), not a lever leaving the row; the exact TriMul is the
# core provider's exact tier word on 8.0 as on 9.0 (its vouched kernel row or the library op by
# name, per cell); the layer_norm replica proves its bits at its first call on any card in
# opt_core.kernels.ln.EXACTLN_PROVEN_CC; the token transformer's fused softmax / glue replicas and
# the MSA transition's replica prove theirs per class at run time on 8.0 as on 9.0 (ditexact
# PROVEN_CC, msa2.EXACT_PIN["cc"]["trans2x"]). The MSA PairWeightedAveraging's exact cell is pinned
# to 9.0 by name, msa2.EXACT_PIN["cc"]["pwa2x"] (its sm_90 candidate set proves one A100 class in
# three), so on 8.0 that unit leaves the exact row; the exact tri-attention lever asks the core
# provider's `exact` tier word, which names the row per card itself.
CARD_DROPS: Dict[str, Dict[str, Dict[str, dict]]] = {
    # On sm_80, the fused atom kernels use extra GPU memory outside torch's allocator.
    "8.0": {
        "big": {"atom_fused": {"reason": "measured_memory_nvml_+3.5GB:sm_80"}},
        "exact": {"msa_pwa_exact": {"reason": "pin:cc80"}},
    },
    "10.0": {
        "exact": {
            "dit_smx": {"reason": "unproven_cc:sm_100"},
            "dit_glue": {"reason": "unproven_cc:sm_100"},
            "exactln": {"reason": "cc_unproven:sm_100", "env": ("BOLTZ_EXACTLN",), "attach": "exactln"},
            "msa_pwa_exact": {"reason": "pin:cc100"},
            "msa_trans2_exact": {"reason": "pin:cc100"},
        },
        "fast": {
            "exactln": {"reason": "cc_unproven:sm_100", "env": ("BOLTZ_EXACTLN",), "attach": "exactln"},
            "pairblock_c64": {"reason": "no_cell:sm_100", "env": ("BOLTZ_PAIRBLOCK_C64",)},
        },
        "big": {
            "exactln": {"reason": "cc_unproven:sm_100", "env": ("BOLTZ_EXACTLN",), "attach": "exactln"},
            "pairblock_c64": {"reason": "no_cell:sm_100", "env": ("BOLTZ_PAIRBLOCK_C64",)},
        },
    },
}
_CARD: Dict[str, Optional[str]] = {"cc": None, "memory_mib": None}


def set_card(cc: Optional[str], memory_mib=None) -> None:
    _CARD["cc"] = cc or None
    try:
        _CARD["memory_mib"] = int(memory_mib) if memory_mib is not None else None
    except (TypeError, ValueError):
        _CARD["memory_mib"] = None


def card_memory_mib():
    return _CARD.get("memory_mib")


def sampler_ceiling(memory_mib) -> Optional[int]:
    """Return the `big` sampler token limit for a GPU with `memory_mib` MiB."""
    if memory_mib is None:
        return None
    for floor, tokens in sorted(BIG_SAMPLER_CEILINGS, reverse=True):
        if int(memory_mib) >= floor:
            return int(tokens)
    return 0


def card() -> Optional[str]:
    return _CARD["cc"]


def card_drops(mode: str, cc: Optional[str] = None) -> Dict[str, dict]:
    cc, mode = cc if cc is not None else _CARD["cc"], (mode or "").strip().lower()
    # Unlisted GPUs other than sm_90 disable the same optimizations as sm_100, plus `pairblock` in `exact`.
    if cc and cc not in (*CARD_DROPS, "9.0"):
        drops = CARD_DROPS["10.0"].get(mode, {}) | ({"pairblock": {}} if mode == "exact" else {})
        return {lever: {**drop, "reason": "unproven_cc:sm_" + cc.replace(".", "")} for lever, drop in drops.items()}
    return dict(CARD_DROPS.get(cc, {}).get(mode, {}))


def _distinct_sample_chunks(given: dict) -> bool:
    """Return True if upstream splits diffusion samples into chunks of different sizes."""
    from . import settings as _settings  # settings imports this module, so import it at call time.

    d = _settings.stock_defaults()
    try:
        D = int(
            given.get("diffusion_samples") if given.get("diffusion_samples") is not None else d["diffusion_samples"]
        )
        Mps = int(
            given.get("max_parallel_samples")
            if given.get("max_parallel_samples") is not None
            else d["max_parallel_samples"]
        )
    except (TypeError, ValueError):
        return False
    return len(set(_settings.upstream_sample_chunks(D, Mps))) > 1


RUN_DROPS: Dict[str, dict] = {
    "no_kernels": {"modes": ("exact",), "levers": tuple(MODES["exact"]["levers"])},
    # `--use_potentials` steers each sampling step, which these optimizations do not support.
    "use_potentials": {"modes": ("exact", "fast", "big"), "levers": ("rollout", "graph_sampler", "dit_hoist")},
    "distinct_sample_chunks": {
        "modes": ("exact", "fast", "big"),
        "levers": ("rollout", "graph_sampler", "dit_hoist"),
        "when": _distinct_sample_chunks,
    },
}
_RUN_OFF: Dict[str, str] = {}

# Optimizations that `big` disables when the pair stack is sharded across GPUs.
TP_DROPS: Dict[str, Dict[str, str]] = {
    "big": {
        "graph_trunk": "replaced_by_rowpair:the_pairformer_stacks_are_the_sharded_drivers_statements",
        "rollout": "xP_line_unchanged:each_rank_runs_the_stock_eager_sampler",
        "dit_hoist": "xP_line_unchanged:each_rank_runs_the_stock_eager_sampler",
        "align_jacobi64": "xP_line_unchanged:each_rank_runs_the_stock_eager_sampler",
        "dit_fused": "xP_line_unchanged:each_rank_runs_the_stock_eager_sampler",
        "atom_fused": "xP_line_not_measured:each_rank_runs_the_stock_atom_layers",
        "atom_gemm": "xP_line_not_measured:each_rank_runs_the_stock_atom_layers",
        "writer_overlap": "xP_line_not_measured:rank_0_writes_inline_as_shipped",
        "templ_skip": "replaced_by_rowpair:all-dummy_template_passes_elided_in_the_row_statement",
        **(
            {
                lv: "replaced_by_rowpair:the_pair_stacks_are_the_sharded_drivers_row_statements"
                for lv in ("pairblock", "pairblock_c64", "fused_transition", "pairfuse")
            }
            if BIG_ATTN_BASE == "pairtrack"
            else {}
        ),
    },
}
_TP: Dict[str, int] = {"P": 1}


_WEIGHTS = {"original": False}


def set_original_weights(original: bool) -> None:
    """Use fp16 instead of bf16 in the sampler for the original Boltz-2 checkpoint.

    bf16 distorts bond lengths with this checkpoint. Other checkpoints keep bf16, which has a wider range.
    """
    _WEIGHTS["original"] = original


def _tabled(m: str) -> dict:
    """Return a copy of MODES[m] minus the optimizations excluded by mode, GPU or GPU count."""
    row = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v) for k, v in MODES[m].items()}
    row["mode"] = m
    row["cli_route"] = CLI_ROUTE[m]
    abl = dict(row.pop("off", {}) or {})
    if _WEIGHTS["original"]:
        row["env"] |= {
            name: words.replace("bf16", "fp16")
            for name, words in row["env"].items()
            if name in ("BOLTZ_SAMPLER_DIT", "BOLTZ_ATOM_GEMM")
        }
    for lever, d in card_drops(m).items():
        take_off(
            row, lever, d["reason"], "card_off", env_names=tuple(d.get("env") or ()) or None, attach=d.get("attach")
        )
    if _TP["P"] > 1:
        for lever, why in tp_drops(m).items():
            take_off(row, lever, why, "tp_off")
    if row.pop("sampler_ceiling", False) and BIG_SAMPLER_GROUP[0] in row["levers"]:
        nmax = sampler_ceiling(_CARD.get("memory_mib"))
        if nmax is None:
            row["sampler_max_tokens"] = None
        elif nmax <= 0:
            floor = min(f for f, _ in BIG_SAMPLER_CEILINGS)
            for lever in BIG_SAMPLER_GROUP:
                take_off(row, lever, f"card_memory_below:{floor}MiB", "card_off")
            row["sampler_max_tokens"] = 0
        else:
            row["env"][SAMPLER_MAX_TOKENS_ENV] = str(nmax)
            row["sampler_max_tokens"] = nmax
    for lever, why in abl.items():
        if lever not in MODES[m]["levers"]:
            raise ValueError(
                f"mode '{m}' disables '{lever}', which is not one of its optimizations ({','.join(MODES[m]['levers'])})"
            )
        take_off(row, lever, why or "ablation", "off")
    conditional_riders(row, "off")
    return row


CONDITIONAL_RIDERS = {
    "atom_keys_gather": {
        "unless_any": ("dit_hoist",),
        "if_all": ("atom_fused",),
        "reason": "no_call_site:needs_dit_hoist_or_the_stock_atom_layers",
    },
    "condproj": {
        "unless_any": (),
        "if_all": ("xl_cond",),
        "reason": "site_taken_by:xl_cond(DiffusionConditioning.forward)",
    },
}


def conditional_riders(row: dict, key: str) -> None:
    for lever, c in CONDITIONAL_RIDERS.items():
        lv = row.get("levers") or []
        if lever in lv and not any(x in lv for x in c["unless_any"]) and all(x in lv for x in c["if_all"]):
            take_off(row, lever, c["reason"], key)


def run_drops_for(mode: str, given: dict) -> Dict[str, str]:
    m = (mode or DEFAULT_MODE).strip().lower()
    if m not in MODES:
        return {}
    row = _tabled(m)
    for opt, d in RUN_DROPS.items():
        hit = d["when"](given) if callable(d.get("when")) else given.get(opt)
        if hit and m in d["modes"]:
            for lever in d["levers"]:
                take_off(row, lever, opt, "run_off")
    return dict(row.get("run_off") or {})


def set_run_drops(drops: Optional[Dict[str, str]]) -> None:
    """Set the optimizations disabled for this run.

    Call before resolve().
    """
    _RUN_OFF.clear()
    _RUN_OFF.update(drops or {})


def tp_drops(mode: str, n_gpu: Optional[int] = None) -> Dict[str, str]:
    P = int(_TP["P"] if n_gpu is None else (n_gpu or 1))
    return dict(TP_DROPS.get((mode or "").strip().lower(), {})) if P > 1 else {}


def set_n_gpu(n_gpu) -> None:
    """Set this run's GPU count.

    Call before resolve().
    """
    _TP["P"] = max(1, int(n_gpu or 1))


def n_gpu_set() -> int:
    return int(_TP["P"])


_INPUTS = {"ligand": False}


def set_ligand(ligand: bool) -> None:
    """Use float16 in the fused pair stack for ligand inputs.

    With bf16 pair tensors, ligands can miss their binding pocket more often.
    """
    _INPUTS["ligand"] = ligand


def resolve(mode: Optional[str]) -> dict:
    """Return the resolved configuration for `mode`, recording each disabled optimization.

    Raises ValueError for an unknown mode.
    """
    m = (mode or DEFAULT_MODE).strip().lower()
    if m not in MODES:
        raise ValueError(f"unknown mode '{mode}', expected one of {'|'.join(MODE_NAMES)}")
    row = _tabled(m)
    for lever, why in list(_RUN_OFF.items()):
        take_off(row, lever, why, "run_off")
    if _INPUTS["ligand"] and "BOLTZ_PAIRFUSE" in row["env"]:
        # On A100, use v2 because the other transition kernels need a bf16 copy.
        transition = "v2" if _CARD["cc"] == "8.0" else m
        row["env"]["BOLTZ_PAIRFUSE"] = f"f16,trimul=v4,triatt=core.{m},transition=core.{transition}"
    if "no_kernels" in _RUN_OFF.values():
        row["kernels"] = "off"
    # Disabling `dit_hoist` for a run can leave `atom_keys_gather` with no call site.
    conditional_riders(row, "run_off")
    return row


def off_levers(row: dict) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key in OFF_KEYS:
        out.update(row.get(key) or {})
    return out


def env_row(mode: str) -> Dict[str, str]:
    return dict(resolve(mode)["env"])


def levers(mode: str) -> List[str]:
    return list(resolve(mode)["levers"])


def worker_args(mode: str) -> Dict[str, str]:
    return dict(WORKER_ARGS, kernels=resolve(mode)["kernels"])


KERNELS_OFF_FLAG = "--no_kernels"  # Upstream's flag to disable kernels, as in main.py:1033-1037.
KERNELS_TP_REPLACED = {"cueq_trimul": "replaced_by_rowpair"}


def kernels_expected(mode: str, n_gpu: int = 1, stock_args: Optional[List[str]] = None) -> Dict[str, str]:
    from .kernels import ACCELERATORS

    m = resolve(mode)["mode"]
    if m == "off":
        on = KERNELS_OFF_FLAG not in list(stock_args or [])
        reason = KERNELS_OFF_FLAG
    else:
        on = worker_args(m)["kernels"] == "on"
        reason = "worker--kernels=off"
    exp = {a: ("engaged" if on else f"off-by-route:{reason}") for a in ACCELERATORS}
    if on and int(n_gpu or 1) > 1:
        for a, why in KERNELS_TP_REPLACED.items():
            exp[a] = f"off-by-route:{why}"
    return exp


GUARD_ATTACHMENTS = ("templ",)


def attachments(mode: str) -> List[str]:
    return list(resolve(mode).get("attach") or [])


def lever_attachments(mode: str) -> List[str]:
    return [a for a in attachments(mode) if a not in GUARD_ATTACHMENTS]


def routed_kernels(mode: str) -> List[str]:
    return list(ROUTED_KERNELS.get(resolve(mode)["mode"], []))


def kernel_exports(name: str) -> Dict[str, str]:
    return dict(KERNEL_EXPORTS.get(name, {}))


def stage_files(mode: str) -> List[str]:
    r = resolve(mode)
    if r["route"] != PINNED_ROUTE:
        return []
    return list(r["stage"]) + [r["worker_base"]]


def jit_cache_key() -> str:
    """Return a JIT cache key like torch2.12.0-cu130-sm90, or 'unknown' without CUDA."""
    try:
        import torch

        v = torch.__version__.split("+")[0]
        cu = (torch.version.cuda or "").replace(".", "")
        cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        if not cu or cap is None:
            return "unknown"
        return f"torch{v}-cu{cu}-sm{cap[0]}{cap[1]}"
    except Exception:
        return "unknown"


LEVERS_OFF_ENV = "MODEL_OPT_LEVERS_OFF"
COMPILE_WORD = "compile"
COMPILE_LEVERS: Tuple[str, ...] = ()


def levers_off_words(env: Optional[dict] = None) -> Tuple[str, ...]:
    raw = (os.environ if env is None else env).get(LEVERS_OFF_ENV, "") or ""
    out: List[str] = []
    for w in raw.replace(",", " ").split():
        if w not in out:
            out.append(w)
    return tuple(out)


def add_levers_off_word(word: str) -> str:
    words = levers_off_words()
    if word not in words:
        words = words + (word,)
    os.environ[LEVERS_OFF_ENV] = ",".join(words)
    return os.environ[LEVERS_OFF_ENV]


def compile_word(env: Optional[dict] = None) -> str:
    if COMPILE_WORD in levers_off_words(env):
        return "off:user"
    return "on" if COMPILE_LEVERS else "off:none_in_kit"


def env_mode() -> Optional[str]:
    v = os.environ.get("BOLTZ2_OPT", "").strip().lower()
    return v or None
