"""Define each mode's environment variables, hooks and optimizations.

Mode `off` runs upstream without these optimizations. Mode `exact` keeps upstream's cuEquivariance
triangle kernels and adds optimizations that aim for outputs identical to upstream's under the
deterministic settings.

Among them, `transition_exact` runs each supported pair-stack SwiGLU transition, after its own
LayerNorm, as one kernel with upstream's arithmetic. `trimul_exact` sends the pair stacks' triangle
multiplication to opt_core in exact mode. `triatt_exact` does the same for the cuEquivariance
triangle attention call. Both are verified bitwise per call configuration. `trimul_form`, which no
mode enables, sends triangle multiplications that skip cuEquivariance (the template pair stack) to
the exact `of3_form` kernel, with form `of3_module`. It is verified bitwise per call configuration
and token count.

Mode `exact` also runs the diffusion sampler under CUDA graphs up to 512 tokens, and eagerly above
that or without a token count.
"""

import importlib.metadata
import os
import shutil
import subprocess
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Dict, List, Mapping, Optional, Tuple

MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
# How each mode handles determinism, CUDA graphs and seeds.
DETERMINISM: Dict[str, Dict[str, str]] = {
    "off": {
        "recipe": "det.apply_env(level) for the subprocess that runs the original code (no kit options set)",
        "graphs": "none",
        "seed": "same as the original code (runner YAML or --num-model-seeds)",
        "equality": (
            "deterministic runs of the original code use --det 1 with STOCK_DET_YAML (cuEquivariance triangle "
            "kernels on, DS4Sci attention off)"
        ),
    },
    "exact": {
        "recipe": (
            "det.apply_env(level, graphed=graphed_call(...)): the sampler uses CUDA graphs up to 512 tokens and runs "
            "eagerly for larger or unknown sizes"
        ),
        "graphs": (
            "CUDA graphs for diffusion sampling up to 512 tokens, with cuEquivariance or PyTorch "
            "attention instead of DS4Sci"
        ),
        "seed": "upstream's",
        "equality": (
            "structures and confidences are bitwise identical to the original code when both run with "
            "--det 1 and STOCK_DET_YAML"
        ),
    },
    "fast": {
        "recipe": "det.apply_env(level, graphed=True)",
        "graphs": "CUDA graphs for diffusion sampling",
        "seed": "upstream's",
        "equality": "not bitwise identical to the original code, but within its seed-to-seed variation",
    },
    "big": {
        "recipe": (
            "det.apply_env(level, graphed=graphed_call(...)): the sampler uses CUDA graphs on one GPU below "
            "OF3O_MIN_TOKENS and runs eagerly otherwise"
        ),
        "graphs": (
            "CUDA graphs for the diffusion sampler and Pairformer trunk on one GPU below "
            "OF3O_MIN_TOKENS, otherwise none"
        ),
        "seed": "upstream's",
        "equality": (
            "not bitwise identical to off or exact mode, but within seed-to-seed variation and reproducible with "
            "--det 1 at a fixed GPU count"
        ),
    },
}
DEFAULT_MODE = "fast"
EXACT_LINES: Tuple[str, ...] = ("cueq",)
DEFAULT_EXACT_LINE = "cueq"
# Variants of `big`: `resident` runs in one process, `tp` in one process per GPU.
BIG_LINES: Tuple[str, ...] = ("resident", "tp")
DEFAULT_BIG_LINE = "resident"


@dataclass(frozen=True)
class LineParam:
    """An option of one mode variant, set by a flag or environment variable."""

    name: str
    flag: str
    env: str
    values: Tuple[str, ...]
    default: Optional[str] = None


# The GPU count comes from `--n_gpu` or OPENFOLD3_OPT_N_GPU, defaults to 1 and is never auto-detected.
N_GPU_VALUES: Tuple[str, ...] = ("1", "2", "4", "8")
TP_LINES: Tuple[str, ...] = ("tp",)
LINE_PARAMS: Dict[Tuple[str, Optional[str]], LineParam] = {
    ("big", "tp"): LineParam(
        name="n_gpu", flag="--n_gpu", env="OPENFOLD3_OPT_N_GPU", values=("2", "4", "8"), default="1"
    ),
}
FAST_PRECISION = "bf16"
FAST_BF16_YAML = os.path.join("opt", "openfold3_opt", "fast_bf16_predict.yml")
MODE_LINES: Dict[str, Tuple[str, ...]] = {"exact": EXACT_LINES, "big": BIG_LINES}
TIER = {"off": "stock", "exact": "exact", "fast": "tolerance"}
LINE_TIER: Dict[Tuple[str, Optional[str]], str] = {("big", "resident"): "tolerance", ("big", "tp"): "tolerance"}

# The sampler's CUDA graphs can be turned off above a polymer token cap to save memory.
GRAPHS_LEVERS: Tuple[str, ...] = ("cuda_graphs", "graphs_strict")
GRAPHS_ENVS: Tuple[str, ...] = ("OF3_CUDA_GRAPHS", "OF3_GRAPHS_STRICT")
ENV_GRAPHS_MAX_TOKENS = "OPENFOLD3_OPT_GRAPHS_MAX_TOKENS"
GRAPHS_MAX_TOKENS: Optional[int] = None
ENV_GRAPHS_KEEP = "OPENFOLD3_OPT_GRAPHS_KEEP"  # Controls reuse of captured CUDA graphs across queries.
GRAPH_GATE_NAME = "graph"

# Confidence optimizations are dropped below CONF_MIN_TOKENS polymer tokens.
CONF_LEVERS: Tuple[str, ...] = ("confhead", "conf_chunked")
CONF_HOOK = "confhead"
CONF_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_CONFHEAD", "OF3O_CONF_MODE", "OF3O_CONF_TM_BACKEND")
CONF_ENVS_BELOW: Mapping[str, str] = {"OF3O_CONF_MODE": "stock"}
CONF_MIN_TOKENS = 2048
CONF_GATE_NAME = "conf"
ENV_CONFHEAD = "OPENFOLD3_OPT_CONFHEAD"


def graphs_cap(
    environ: Optional[Mapping[str, str]] = None, default: Optional[int] = GRAPHS_MAX_TOKENS
) -> Optional[int]:
    """Return the graph capture cap: None for no cap, 0 for never, else a token limit."""
    from opt_core.mem.graph_gate import parse_cap

    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_GRAPHS_MAX_TOKENS)
    try:
        return parse_cap(raw, default)
    except ValueError as e:
        raise ValueError(f"{ENV_GRAPHS_MAX_TOKENS}={raw!r}: {e}") from None


def graphs_gate(levers, n_tokens: Optional[int], cap: Optional[int]):
    """Decide whether to capture CUDA graphs, or return None if not applicable."""
    if "cuda_graphs" not in levers:
        return None
    if n_tokens is None and cap not in (None, 0):
        return None
    from opt_core.mem.graph_gate import decide

    return decide(0 if n_tokens is None else int(n_tokens), cap, name=GRAPH_GATE_NAME)


def conf_gate(line: "Line", n_tokens: Optional[int]) -> Optional[dict]:
    """Decide by token count whether to use the confidence optimizations."""
    if not any(l in CONF_LEVERS for l in line.levers):
        return None
    from opt_core.attn.size_gate import SizeGate

    gate = SizeGate(CONF_GATE_NAME, min_tokens=CONF_MIN_TOKENS, source="modes.CONF_MIN_TOKENS")
    if n_tokens is None:
        served, reason = True, "n_tok_unknown"
    else:
        d = gate.decide(int(n_tokens))
        served, reason = d.served, d.event
    return {
        "served": served,
        "reason": reason,
        "fragment": f"{CONF_GATE_NAME}={reason} min_tokens={CONF_MIN_TOKENS}",
        "min_tokens": CONF_MIN_TOKENS,
    }


# Below OF3O_MIN_TOKENS polymer tokens, `big/resident` runs the `fast` configuration. Offload stays
# on when the token count is unknown, to be safe on memory.
OF3O_GATE_ENV = "OF3O_MIN_TOKENS"
OF3O_GATE_NAME = "of3o_gate"
OF3O_HOOK = "offload"
OF3O_GATE_BY_CARD: Mapping[str, int] = {"H100": 1401, "A100": 1401}
OF3O_GATE_DEFAULT = 1401
OF3O_UNIT_LEVERS: Tuple[str, ...] = (
    "trimul_hostsnap", "triatt_lean", "trans_inplace", "cond_once", "input_rows", "recycle_rows", "templ_host",
    "conf_chunked", "bigln_guard", "host_pool", "chunk_pin",
)


def of3o_min_tokens(environ: Optional[Mapping[str, str]] = None) -> Tuple[Optional[int], str]:
    """Return the token threshold for offloading and where it came from."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(OF3O_GATE_ENV) or "").strip()
    if raw:
        if raw.lower() == "none":
            return None, "env"
        try:
            n = int(raw)
        except ValueError:
            raise ValueError(f"{OF3O_GATE_ENV}={raw!r}: expected an integer token count or `none`") from None
        if n < 0:
            raise ValueError(f"{OF3O_GATE_ENV}={raw!r}: expected >= 0")
        return n, "env"
    gpu = (environ.get("MODEL_OPT_TARGET_GPU") or "").strip().upper()
    if gpu in OF3O_GATE_BY_CARD:
        return OF3O_GATE_BY_CARD[gpu], f"card:{gpu}"
    return OF3O_GATE_DEFAULT, "default"


def of3o_gate(line: "Line", n_tokens: Optional[int], environ: Optional[Mapping[str, str]] = None) -> Optional[dict]:
    """Decide by token count whether to offload, or return None if `line` has no offload hook."""
    if OF3O_HOOK not in line.hooks:
        return None
    gate, source = of3o_min_tokens(environ)
    if gate is None:
        engaged, reason = True, "no_gate"
    elif n_tokens is None:
        engaged, reason = True, "n_tok_unknown"
    else:
        engaged = int(n_tokens) >= gate
        reason = "engaged" if engaged else "aside:lt_min"
    frag = f"{OF3O_GATE_NAME}={reason} min_tokens={'none' if gate is None else gate}({source})"
    return {"engaged": engaged, "reason": reason, "fragment": frag, "min_tokens": gate, "source": source}


def of3o_aside(line: "Line") -> "Line":
    """Return the `fast` configuration, used below the offload token threshold."""
    fast = LINES[("fast", None)]
    return _dc_replace(
        fast,
        runner_yaml=fast.runner_yaml or ASIDE_YAML,
        source=line.source
        + " | below the of3o token threshold, runs the fast mode configuration including CUDA graphs",
    )


def effective_line(
    mode: str, el: Optional[str], environ: Optional[Mapping[str, str]] = None, n_tokens: Optional[int] = None
) -> "Line":
    """Return the configuration that a mode uses at this token count."""
    ln = LINES[(mode, el)]
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    g = of3o_gate(ln, n_tokens, environ)
    return of3o_aside(ln) if g is not None and not g["engaged"] else ln


# On large inputs, `big/resident` replaces these pair kernels with lower-memory row-block versions.
REACH_LEVERS: Tuple[str, ...] = ("trimul_v4", "trimul_provider", "triatt_block", "triatt_provider", "pair_transition")
REACH_LINES: Tuple[Tuple[str, Optional[str]], ...] = (("big", "resident"),)
REACH_GATE_ENV = "OPENFOLD3_OPT_REACH_GATE"
REACH_GATE_NAME = "reach"
REACH_GATE_REASON = "reach_gate"
# These polymer token thresholds are tuned for 80 GB GPUs.
REACH_GATE_BY_CARD: Mapping[str, int] = {"H100": 4500, "A100": 4500}
REACH_GATE_DEFAULT = 4500


def reach_min_tokens(environ: Optional[Mapping[str, str]] = None) -> Tuple[Optional[int], str]:
    environ = os.environ if environ is None else environ
    raw = (environ.get(REACH_GATE_ENV) or "").strip()
    if raw:
        if raw.lower() == "none":
            return None, "env"
        try:
            n = int(raw)
        except ValueError:
            raise ValueError(f"{REACH_GATE_ENV}={raw!r}: expected an integer token count or `none`") from None
        if n < 0:
            raise ValueError(f"{REACH_GATE_ENV}={raw!r}: expected >= 0")
        return n, "env"
    gpu = (environ.get("MODEL_OPT_TARGET_GPU") or "").strip().upper()
    if gpu in REACH_GATE_BY_CARD:
        return REACH_GATE_BY_CARD[gpu], f"card:{gpu}"
    return REACH_GATE_DEFAULT, "default"


def reach_gate(
    mode: str, el: Optional[str], levers, n_tokens: Optional[int], environ: Optional[Mapping[str, str]] = None
) -> Optional[dict]:
    """Decide which pair kernels to disable for a large input, or return None to keep all."""
    if (mode, el) not in REACH_LINES:
        return None
    off = tuple(n for n in levers if n in REACH_LEVERS)
    if not off or n_tokens is None or int(n_tokens) <= 0:
        return None
    gate, source = reach_min_tokens(environ)
    if gate is None or int(n_tokens) < gate:
        return None
    reason = f"aside:n_tok>={gate}"
    return {
        "aside": True,
        "reason": reason,
        "fragment": f"{REACH_GATE_NAME}={reason} min_tokens={gate}({source})",
        "min_tokens": gate,
        "source": source,
        "off": off,
    }


def apply_reach_gate(res: "Resolution", environ: Mapping[str, str], engaged: bool = True) -> None:
    """Drop the REACH_LEVERS pair kernels and their variables at or above the token threshold.

    Call after apply_levers_off, with `res.n_tokens` set.
    """
    if not engaged:
        return
    try:
        rg = reach_gate(res.mode, res.line, res.levers, res.n_tokens, environ)
    except ValueError as e:
        res.conflicts.append(str(e))
        return
    if rg is None:
        return
    off = list(rg["off"])
    drop: List[str] = []
    for n in off:
        if n not in PAIR_CELL_LEVERS:
            drop += [k for k in LEVER_SWITCHES.get(n, ()) if k not in drop]
    if any(n in PAIR_CELL_LEVERS for n in off):
        left = [n for n in PAIR_CELL_LEVERS if n in res.levers and n not in off]
        if left and PAIR_ENVS[0] in res.exports:
            res.exports[PAIR_ENVS[0]] = ":".join(left)
        else:
            drop += [k for k in PAIR_ENVS if k not in drop]
    for k in drop:
        res.exports.pop(k, None)
        if k not in res.unsets and k not in LEVERS_OFF_KEPT_SETTABLE:
            res.unsets.append(k)
    res.levers = [l for l in res.levers if l not in off]
    res.hooks = [h for h in res.hooks if h not in HOOK_ARMING or any(k in res.exports for k in HOOK_ARMING[h])]
    res.reach_gate, res.reach_reason, res.reach_min_tokens, res.reach_off = (
        rg["fragment"],
        rg["reason"],
        rg["min_tokens"],
        off,
    )
    res.notes.append(
        f"reach gate: {','.join(off)} disabled at {rg['min_tokens']} or more polymer tokens ({rg['source']}). The "
        "trunk uses the offload row-block code instead"
    )


ITEM_GATE_NAME = "ITEM GATE"
OF3O_ASIDE_WORD = "fast"


def of3o_item_groups(
    line: "Line", tokens_each: Mapping[str, Optional[int]], environ: Optional[Mapping[str, str]] = None
) -> Optional[dict]:
    """Split queries by token count into those that use offloading and those that do not."""
    if OF3O_HOOK not in line.hooks:
        return None
    gate, source = of3o_min_tokens(environ)
    below, engaged, tokens = [], [], {}
    for name, n in tokens_each.items():
        n = int(n) if n is not None else 0
        tokens[str(name)] = n
        g = of3o_gate(line, n if n > 0 else None, environ)
        (engaged if g["engaged"] else below).append(str(name))
    return {"below": tuple(below), "engaged": tuple(engaged), "tokens": tokens, "min_tokens": gate, "source": source}


def item_gate_line(groups: Mapping, engaged_line: str = "resident") -> str:
    t = groups.get("tokens") or {}

    def toks(names):
        return ",".join(str(t.get(n, "?")) for n in names) or "-"

    gate = groups.get("min_tokens")
    return (
        f"{ITEM_GATE_NAME}: below={len(groups['below'])} ({toks(groups['below'])}) line={OF3O_ASIDE_WORD} | "
        f"engaged={len(groups['engaged'])} ({toks(groups['engaged'])}) line={engaged_line} "
        f"gate={'none' if gate is None else gate} source={groups.get('source')}"
    )


def tier(mode: str, line: Optional[str] = None) -> str:
    """Return the accuracy level of a mode and variant: `stock`, `exact` or `tolerance`."""
    if (mode, line) in LINE_TIER:
        return LINE_TIER[(mode, line)]
    return TIER[mode]


# Set per rank by the `tp` launcher, not by any mode.
RUN_VARS: Tuple[str, ...] = ("OF3TP_WORLD", "OF3TP_RANK", "OF3TP_ADDR", "OF3TP_PORT", "OF3TP_CHUNK")

KITS: Dict[str, str] = {
    "fast_inference": os.path.join("opt", "forward", "fast_inference"),
    "trunk_kernels": os.path.join("opt", "forward", "trunk_kernels"),
    "offload": os.path.join("opt", "forward", "offload"),
}
HOOK_DIR: Dict[str, str] = {"fast_inference": "of3_levers", "trunk_kernels": "of3t_hook", "offload": "of3o"}
PORTS: Tuple[str, ...] = ("offload",)
HOOK_FILE = "sitecustomize.py"
# Upstream's predict preset with cuEquivariance triangle kernels and bf16 mixed precision.
STOCK_YAML = os.path.join("opt", "openfold3_opt", "stock_cueq_on_predict.yml")
# STOCK_YAML with DS4Sci attention off, for deterministic runs.
STOCK_DET_YAML = os.path.join("opt", "openfold3_opt", "stock_cueq_on_det_predict.yml")
# Config with DS4Sci and cuEquivariance off.
KERNELS_OFF_YAML = os.path.join(KITS["fast_inference"], "config", "stock_predict.yml")
SHIPPED_YAML = os.path.join("opt", "openfold3_opt", "shipped_predict.yml")
KIT_LEVERS_ENV = "OF3T_KIT_LEVERS"
OFFLOAD_KIT_LEVERS_ENV = "OF3O_KIT_LEVERS"
CONFHEAD_CHAIN_ENV = "OPENFOLD3_OPT_CONFHEAD_CHAIN"
PAIRFUSED_CHAIN_ENV = "OPENFOLD3_OPT_PAIR_CHAIN"
KIT_LEVERS_ENVS = (KIT_LEVERS_ENV, OFFLOAD_KIT_LEVERS_ENV, CONFHEAD_CHAIN_ENV, PAIRFUSED_CHAIN_ENV)
CONFHEAD_HOOK_DIR = os.path.join("opt", "openfold3_opt", "hooks", "confhead")
CELLS_HOOK_DIR = os.path.join("opt", "openfold3_opt", "hooks", "cells")
DIT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_DIT", "OPENFOLD3_OPT_DIT_MIN_TOKENS", "OPENFOLD3_OPT_DIT_CORE")
APB_WORD_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_APB_TIER", "OPENFOLD3_OPT_APB_WORD")
DIT_GLUE_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_DIT_GLUE",
    "OPENFOLD3_OPT_DIT_GLUE_MIN_TOKENS",
    "OPENFOLD3_OPT_DIT_GLUE_CORE",
    "OPENFOLD3_OPT_DIT_GLUE_ROWS",
)
APB_TRUNK_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_APB_TRUNK",
    "OPENFOLD3_OPT_APB_TRUNK_MIN_TOKENS",
    "OPENFOLD3_OPT_APB_TRUNK_HIGH_PRECISION",
    "OPENFOLD3_OPT_APB_TRUNK_SCOPE",
    "OPENFOLD3_OPT_APB_TRUNK_PRODUCER",
)
TOKEN_AGG_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TOKEN_AGG",)
ATOM_WINDOW_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_ATOM_WINDOW",
    "OPENFOLD3_OPT_ATOM_WINDOW_PRECISION",
    "OPENFOLD3_OPT_ATOM_WINDOW_INV",
)
TEMPL_EMBED_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TEMPL_EMBED",)
ATOM_HOIST_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_ATOM_HOIST",
    "OPENFOLD3_OPT_ATOM_HOIST_MAX_GB",
    "OPENFOLD3_OPT_ATOM_HOIST_INV",
)
CASTCACHE_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_CASTCACHE",)
EXACTLN_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_EXACTLN", "OPENFOLD3_OPT_EXACTLN_WORD")
LN_PROVIDER_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_LN_PROVIDER", "OPENFOLD3_OPT_LN_TIER", "OPENFOLD3_OPT_LN_WORD")
APB_HOIST_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_APB_HOIST",)
TRUNK_GRAPH_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TRUNK_GRAPH", "OPENFOLD3_OPT_TRUNK_GRAPH_NMAX")
ASIDE_YAML = FAST_BF16_YAML  # Runner config when `big/resident` falls back to `fast` below its token minimum.
POST_RELEASE_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_POST_RELEASE",
    "OPENFOLD3_OPT_POST_RELEASE_NTOK",
    "OPENFOLD3_OPT_POST_RELEASE_MIN_FREE_GB",
)
TUNER_GUARD_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TUNER_GUARD",)
POSTFWD_MEM_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_POSTFWD_MEM", "OPENFOLD3_OPT_POSTFWD_MEM_MIB")
SYNC_HOIST_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_SYNC_HOIST", "OPENFOLD3_OPT_SYNC_HOIST_PARTS")
LOADER_WORKERS_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_LOADER_WORKERS", "OPENFOLD3_OPT_LOADER_WORKERS_CAP")
TRIATT_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TRIATT_EXACT",)
TRIMUL_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TRIMUL_EXACT", "OPENFOLD3_OPT_TRIMUL_EXACT_FORM")
TRANSITION_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_TRANSITION_EXACT",)
TRIMUL_PROVIDER_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_TRIMUL_PROVIDER",
    "OPENFOLD3_OPT_TRIMUL_WORD",
    "OPENFOLD3_OPT_TRIMUL_TIER",
)
FASTJSON_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_FASTJSON", "OPENFOLD3_OPT_FASTJSON_ROUTE")
WRITER_OVERLAP_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_WRITER_OVERLAP", "OPENFOLD3_OPT_WRITER_OVERLAP_ROUTE")
HOSTFEAT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_HOSTFEAT", "OPENFOLD3_OPT_HOSTFEAT_PARTS")
CKPT_MMAP_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_CKPT_MMAP",)
ROLLOUT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OPT_ROLLOUT",)
PAIR_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OPT_PAIR",
    "OPENFOLD3_OPT_PAIR_IMPL",
    "OPENFOLD3_OPT_PAIR_CORE",
    "OPENFOLD3_OPT_PAIR_LN",
    "OPENFOLD3_OPT_PAIR_STRICT",
)
# Environment variables per optimization, with the enabling variable first.
CELL_FAMILIES: Tuple[Tuple[str, ...], ...] = (
    PAIR_ENVS, ROLLOUT_ENVS, DIT_ENVS, DIT_GLUE_ENVS, APB_TRUNK_ENVS, TOKEN_AGG_ENVS, ATOM_WINDOW_ENVS, ATOM_HOIST_ENVS,
    TEMPL_EMBED_ENVS, CASTCACHE_ENVS, EXACTLN_ENVS, LN_PROVIDER_ENVS, APB_HOIST_ENVS, TRUNK_GRAPH_ENVS,
    POST_RELEASE_ENVS, TUNER_GUARD_ENVS, FASTJSON_ENVS, WRITER_OVERLAP_ENVS, HOSTFEAT_ENVS, CKPT_MMAP_ENVS,
    POSTFWD_MEM_ENVS, LOADER_WORKERS_ENVS, SYNC_HOIST_ENVS, TRIATT_EXACT_ENVS, TRIMUL_EXACT_ENVS, TRANSITION_EXACT_ENVS,
    TRIMUL_PROVIDER_ENVS, APB_WORD_ENVS,
)
# Optimizations that the package installs at activation rather than through a hook.
ACTIVATION_CELLS: Tuple[str, ...] = ("fastjson", "writer_overlap", "hostfeat", "ckpt_mmap")
# These variables do not enable any hook.
ACTIVATION_FAMILIES: Tuple[Tuple[str, ...], ...] = (FASTJSON_ENVS, WRITER_OVERLAP_ENVS, HOSTFEAT_ENVS, CKPT_MMAP_ENVS)
TP_ROWPAIR_HOOK_DIR = os.path.join("opt", "openfold3_opt", "tp_rowpair", "hook")
PACKAGE_HOOKS: Dict[str, str] = {
    "confhead": CONFHEAD_HOOK_DIR,
    "tp_rowpair": TP_ROWPAIR_HOOK_DIR,
    "cells": CELLS_HOOK_DIR,
}
CHAIN_ENV: Dict[str, str] = {
    "confhead": CONFHEAD_CHAIN_ENV,
    "cells": PAIRFUSED_CHAIN_ENV,
    "offload": OFFLOAD_KIT_LEVERS_ENV,
    "trunk_kernels": KIT_LEVERS_ENV,
}
OFFLOAD_SHIPPED_C16_YAML = os.path.join(KITS["offload"], "config", "shipped_predict_c16.yml")
BIG_BF16_C16_YAML = os.path.join("opt", "openfold3_opt", "big_bf16_c16_predict.yml")
OFFLOAD_C16_YAML = os.path.join(KITS["offload"], "config", "stock_predict_c16.yml")


@dataclass(frozen=True)
class Line:
    """Configuration of one mode: hooks, variables to export or unset, and optimizations."""

    hooks: Tuple[str, ...]
    env: Mapping[str, str]
    unset: Tuple[str, ...]
    kit_levers: Optional[str]
    levers: Tuple[str, ...]
    source: str
    kit_levers_env: str = KIT_LEVERS_ENV
    runner_yaml: Optional[str] = None
    stock_kernels: bool = False  # If True, keep upstream's cuEquivariance kernels enabled.
    # Default token cap for the CUDA-graphed sampler, or None for no cap. When set, the sampler runs
    # eagerly above it or when the token count is unknown.
    graphs_max_tokens: Optional[int] = None


ALLOC_POLICY = "expandable"
ALLOC_ENV: Dict[str, str] = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
_TP_ENV: Dict[str, str] = {
    "OF3TP_TRIATT_QBLOCK": "256",
    "OF3TP_TRIATT_ROWBLOCK": "256",
    "OF3TP_APB_QBLOCK": "256",
    "OF3TP_APB_ROWBLOCK": "256",
    "OF3TP_TRIMUL_SUB": "128",
    "OF3_FAST_INIT": "1",
    **ALLOC_ENV,
}
"""Row-block sizes and other settings for the multi-GPU `tp` configuration."""
NOISE_SYNC_SWITCH = "OF3TP_DIFF_NOISE_SYNC"


def replicated_sync_policy(line: str, det_level: int, environ: Optional[dict] = None) -> str:
    """Set how `tp` ranks sync replicated tensors and return a summary.

    At determinism level 0, ranks can differ slightly, so rank 0's tensors are broadcast.
    """
    environ = os.environ if environ is None else environ
    v, why = (
        ("guard", f"det {det_level}: strict, the run fails if a replicated tensor differs across ranks")
        if det_level >= 1
        else ("bcast", f"det {det_level}: rank 0's copy is used at every sync point")
    )
    environ[NOISE_SYNC_SWITCH] = v  # Read by `tp_rowpair.install()`, which runs later.
    return (
        f"noise_sync={v} ({why}) diff_noise={'guard' if v == 'guard' else 'bcast_rank0_state'} "
        "sampler_exit=rank0_coordinates(diff_rank_spread_A recorded, run fails above 1 A)"
    )


_TP_UNSET: Tuple[str, ...] = (
    "OF3_CUDA_GRAPHS", "OF3_GRAPHS_STRICT", "OF3T_KIT_LEVERS", "OF3T_TEMPL_DISTINCT", "OF3T_PAIRCACHE", "OF3T_TRIMUL",
    "OF3T_TRIATT", "OF3T_APB",
)

LINES: Dict[Tuple[str, Optional[str]], Line] = {
    ("exact", "cueq"): Line(
        hooks=("cells", "trunk_kernels", "fast_inference"),
        env={
            "OF3_FAST_INIT": "1",
            "OF3_CUDA_GRAPHS": "1",
            "OF3_GRAPHS_STRICT": "1",
            "OF3T_TEMPL_DISTINCT": "1",
            "OF3T_PAIRCACHE": "1",
            "OPENFOLD3_OPT_ATOM_HOIST": "1",
            "OPENFOLD3_OPT_CASTCACHE": "1",
            "OPENFOLD3_OPT_EXACTLN": "1",
            "OPENFOLD3_OPT_APB_HOIST": "1",
            "OPENFOLD3_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OPT_SYNC_HOIST": "1",
            "OPENFOLD3_OPT_FASTJSON": "1",
            "OPENFOLD3_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OPT_CKPT_MMAP": "1",
            "OPENFOLD3_OPT_TRIATT_EXACT": "1",
            "OPENFOLD3_OPT_TRIMUL_EXACT": "1",
            "OPENFOLD3_OPT_TRANSITION_EXACT": "1",
        },
        unset=("OF3T_TRIATT", "OF3T_TRIMUL", "OF3T_APB"),
        kit_levers="fast_inference",
        levers=(
            "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct", "paircache", "atom_hoist", "castcache",
            "exactln", "apb_hoist", "triatt_exact", "trimul_exact", "transition_exact", "post_release", "sync_hoist",
            "postfwd_mem", "loader_workers", "fastjson", "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
        stock_kernels=True,
        graphs_max_tokens=512,
        source="the trunk-kernels and fast-inference optimizations",
    ),
    ("fast", None): Line(
        hooks=("cells", "trunk_kernels", "fast_inference"),
        env={
            "OF3_FAST_INIT": "1",
            "OF3_CUDA_GRAPHS": "1",
            "OF3_GRAPHS_STRICT": "1",
            "OF3T_TEMPL_DISTINCT": "1",
            "OF3T_PAIRCACHE": "1",
            "OPENFOLD3_OPT_PAIR": "trimul_v4:triatt_block:pair_transition",
            "OPENFOLD3_OPT_PAIR_IMPL": "fpf",
            "OPENFOLD3_OPT_PAIR_CORE": "provider",
            "OPENFOLD3_OPT_PAIR_STRICT": "1",
            "OPENFOLD3_OPT_TRIMUL_PROVIDER": "1",
            "OPENFOLD3_OPT_TRIMUL_TIER": "fast",
            "OPENFOLD3_OPT_ROLLOUT": "bf16",
            "OPENFOLD3_OPT_DIT": "flash_bias_attn",
            "OPENFOLD3_OPT_APB_TIER": "fast",
            "OPENFOLD3_OPT_DIT_GLUE": "1",
            "OPENFOLD3_OPT_TOKEN_AGG": "seg_reduce",
            "OPENFOLD3_OPT_ATOM_WINDOW": "1",
            "OPENFOLD3_OPT_ATOM_HOIST": "1",
            "OPENFOLD3_OPT_APB_TRUNK": "1",
            "OPENFOLD3_OPT_TEMPL_EMBED": "1",
            "OPENFOLD3_OPT_CASTCACHE": "1",
            "OPENFOLD3_OPT_LN_PROVIDER": "1",
            "OPENFOLD3_OPT_LN_TIER": "fast",
            "OPENFOLD3_OPT_APB_HOIST": "1",
            "OPENFOLD3_OPT_TRUNK_GRAPH": "1",
            "OPENFOLD3_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OPT_TUNER_GUARD": "1",
            "OPENFOLD3_OPT_SYNC_HOIST": "1",
            "OPENFOLD3_OPT_FASTJSON": "1",
            "OPENFOLD3_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OPT_CKPT_MMAP": "1",
            **ALLOC_ENV,
        },
        # OPENFOLD3_OPT_PAIR_LN stays unset to keep the default fused LayerNorm.
        unset=("OF3T_APB", "OF3T_TRIATT", "OPENFOLD3_OPT_PAIR_LN"),
        kit_levers="fast_inference",
        levers=(
            "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct", "paircache", "trimul_v4", "trimul_provider",
            "triatt_block", "triatt_provider", "pair_transition", "rollout_bf16", "dit_attn", "dit_glue", "token_agg",
            "atom_window", "atom_hoist", "apb_trunk", "templ_embed", "castcache", "ln_provider", "apb_hoist",
            "trunk_graph", "post_release", "tuner_guard", "sync_hoist", "alloc_expandable", "postfwd_mem",
            "loader_workers", "fastjson", "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
        source="the trunk-kernels and fast-inference optimizations",
    ),
    ("big", "tp"): Line(
        hooks=("cells", "tp_rowpair", "fast_inference"),
        env=dict(
            _TP_ENV,
            OPENFOLD3_OPT_FASTJSON="1",
            OPENFOLD3_OPT_LOADER_WORKERS="1",
            OPENFOLD3_OPT_HOSTFEAT="1",
            OPENFOLD3_OPT_CKPT_MMAP="1",
        ),
        unset=_TP_UNSET,
        kit_levers=None,
        levers=(
            "fast_init", "tp_shard_s", "sample_loop", "tp_triatt", "tp_trimul", "loader_workers", "fastjson",
            "hostfeat", "ckpt_mmap",
        ),
        runner_yaml=BIG_BF16_C16_YAML,
        source="the kit's row-sharded path",
    ),
    ("off", None): Line(
        hooks=(),
        env={},
        unset=(),
        kit_levers=None,
        levers=(),
        source="the original OpenFold3 code, no optimizations enabled",
    ),
    # Single-GPU `big` variant: `fast` without its memory-costly optimizations, plus offloading.
    # Leave `trunk_graph` off, because offloading synchronizes and would break CUDA graph capture.
    ("big", "resident"): Line(
        hooks=("confhead", "offload", "cells", "trunk_kernels", "fast_inference"),
        env={
            "OPENFOLD3_OPT_CONFHEAD": "1",
            "OF3_FAST_INIT": "1",
            "OF3O_LAYER": "1",
            "OF3O_ROWS": "128",
            "OF3O_COND_ROWS": "128",
            "OF3O_INPUT_ROWS": "128",
            "OF3O_EMBED_ROWS": "1",
            "OF3O_TEMPL_ROWS": "128",
            "OF3O_TEMPL_EMBED_ROWS": "128",
            "OF3O_RECYCLE_ROWS": "128",
            "OF3O_CONF_MODE": "chunked",
            "OF3O_CONF_TM_BACKEND": "blockreduce",
            "OF3O_PIN_BUDGET_GB": "600",
            "OF3O_PIN_POLICY": "census",
            "OF3O_LNSAFE": "1",
            "OF3O_TEMPL_FIX": "0",
            "OPENFOLD3_OPT_FASTJSON": "1",
            "OPENFOLD3_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OPT_CKPT_MMAP": "1",
            "OF3T_TEMPL_DISTINCT": "1",
            "OPENFOLD3_OPT_PAIR": "trimul_v4:triatt_block:pair_transition",
            "OPENFOLD3_OPT_PAIR_IMPL": "fpf",
            "OPENFOLD3_OPT_PAIR_CORE": "provider:big",
            "OPENFOLD3_OPT_PAIR_STRICT": "1",
            "OPENFOLD3_OPT_TRIMUL_PROVIDER": "1",
            "OPENFOLD3_OPT_TRIMUL_TIER": "big",
            "OPENFOLD3_OPT_APB_TRUNK": "1",
            "OPENFOLD3_OPT_TEMPL_EMBED": "1",
            "OPENFOLD3_OPT_LN_PROVIDER": "1",
            "OPENFOLD3_OPT_LN_TIER": "big",
            "OPENFOLD3_OPT_APB_HOIST": "1",
            "OPENFOLD3_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OPT_TUNER_GUARD": "1",
            "OPENFOLD3_OPT_SYNC_HOIST": "1",
            "OPENFOLD3_OPT_ROLLOUT": "bf16",
            "OPENFOLD3_OPT_DIT": "flash_bias_attn",
            "OPENFOLD3_OPT_APB_TIER": "big",
            "OPENFOLD3_OPT_TOKEN_AGG": "seg_reduce",
            "OPENFOLD3_OPT_ATOM_WINDOW": "1",
            **ALLOC_ENV,
        },
        # CUDA graphs and the pair cache cost device memory.
        unset=(
            "OF3_CUDA_GRAPHS",
            "OF3_GRAPHS_STRICT",
            "OF3T_PAIRCACHE",
            "OF3O_CHUNK",
            "OF3T_APB",
            "OF3T_TRIATT",
            "OPENFOLD3_OPT_PAIR_LN",
        ),
        kit_levers=None,
        levers=(
            "fast_init", "trimul_hostsnap", "triatt_lean", "trans_inplace", "cond_once", "input_rows", "recycle_rows",
            "templ_host", "conf_chunked", "confhead", "bigln_guard", "host_pool", "templ_distinct", "trimul_v4",
            "trimul_provider", "triatt_block", "triatt_provider", "pair_transition", "rollout_bf16", "dit_attn",
            "token_agg", "atom_window", "apb_trunk", "templ_embed", "ln_provider", "apb_hoist", "post_release",
            "tuner_guard", "sync_hoist", "alloc_expandable", "postfwd_mem", "loader_workers", "fastjson",
            "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
        runner_yaml=BIG_BF16_C16_YAML,
        source="the offload, trunk-kernels and fast-inference optimizations",
        kit_levers_env=OFFLOAD_KIT_LEVERS_ENV,
    ),
}


# These variable prefixes must also be listed under `must_be_absent_prefixes` in stock/PINS.json.
SWITCH_PREFIXES: Tuple[str, ...] = ("OF3_", "OF3T_", "OF3TP_", "OF3O_")
# Variables exempt from the SWITCH_PREFIXES check in resolve().
NOT_LEVERS: Tuple[str, ...] = ("OF3_DETERMINISTIC", "OF3O_MIN_TOKENS") + RUN_VARS
# Variables that enable individual offload optimizations, on by default.
OFFLOAD_UNIT_SWITCHES: Tuple[str, ...] = (
    "OF3O_TRIMUL", "OF3O_TRIATT", "OF3O_TRANS", "OF3O_COND", "OF3O_INPUT", "OF3O_TEMPL",
    "OF3O_RUN_TRUNK", "OF3O_FORWARD",
)

ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"
"""Comma-separated optimizations to disable for one run, for ablation."""
LEVERS_OFF_TAKES: Dict[str, Tuple[str, ...]] = {
    "cuda_graphs": ("graphs_strict",),
    "conf_chunked": ("confhead",),
    "triatt_block": ("triatt_provider",),
    "trimul_v4": ("trimul_provider",),
    "trimul_exact": ("trimul_form",),
}
"""Optimizations that are also disabled when the key is disabled."""
LEVERS_OFF_STUCK: Dict[str, str] = {
    "graphs_strict": (
        "it is the capture-failure policy of cuda_graphs and is re-enabled on every graphed call in deterministic "
        "mode (disable cuda_graphs instead, which also disables graphs_strict)"
    ),
    **{
        n: "it is a fixed part of the offload configuration (you can disable the fused kernel and trunk-kernels "
        "optimizations, fast_init, conf_chunked, confhead and alloc_expandable)"
        for n in (
            "trimul_hostsnap", "triatt_lean", "trans_inplace", "cond_once", "input_rows", "recycle_rows", "templ_host",
            "bigln_guard", "host_pool",
        )
    },
    **{
        n: "it has no switch of its own and is always enabled in big/tp mode (to turn off its two kernel "
        "optimizations, set ROWPAIR_TRIATT_CORE=torch or ROWPAIR_TRIMUL_KERNELS=torch)"
        for n in ("tp_shard_s", "sample_loop", "tp_triatt", "tp_trimul")
    },
}
"""Optimizations that cannot be disabled alone, with the reason."""
PAIR_CELL_LEVERS: Tuple[str, ...] = ("trimul_v4", "triatt_block", "pair_transition")
LEVER_SWITCHES: Dict[str, Tuple[str, ...]] = {  # Environment variables dropped when their optimization is disabled.
    "fast_init": ("OF3_FAST_INIT",),
    "cuda_graphs": GRAPHS_ENVS,
    "graphs_strict": ("OF3_GRAPHS_STRICT",),
    "templ_distinct": ("OF3T_TEMPL_DISTINCT",),
    "paircache": ("OF3T_PAIRCACHE",),
    "trimul_cueq": ("OF3T_TRIMUL",),
    "rollout_bf16": ROLLOUT_ENVS,
    "dit_attn": DIT_ENVS,
    "dit_glue": DIT_GLUE_ENVS,
    "apb_trunk": APB_TRUNK_ENVS,
    "token_agg": TOKEN_AGG_ENVS,
    "atom_window": ATOM_WINDOW_ENVS,
    "atom_hoist": ATOM_HOIST_ENVS,
    "templ_embed": TEMPL_EMBED_ENVS,
    "castcache": CASTCACHE_ENVS,
    "exactln": EXACTLN_ENVS,
    "ln_provider": LN_PROVIDER_ENVS,
    "apb_hoist": APB_HOIST_ENVS,
    "trunk_graph": TRUNK_GRAPH_ENVS,
    "post_release": POST_RELEASE_ENVS,
    "tuner_guard": TUNER_GUARD_ENVS,
    "sync_hoist": SYNC_HOIST_ENVS,
    "fastjson": FASTJSON_ENVS,
    "writer_overlap": WRITER_OVERLAP_ENVS,
    "hostfeat": HOSTFEAT_ENVS,
    "ckpt_mmap": CKPT_MMAP_ENVS,
    "postfwd_mem": POSTFWD_MEM_ENVS,
    "loader_workers": LOADER_WORKERS_ENVS,
    "alloc_expandable": tuple(ALLOC_ENV),
    "triatt_exact": TRIATT_EXACT_ENVS,
    "trimul_exact": TRIMUL_EXACT_ENVS,
    "trimul_form": TRIMUL_EXACT_ENVS[1:],
    "transition_exact": TRANSITION_EXACT_ENVS,
    "triatt_provider": ("OPENFOLD3_OPT_PAIR_CORE",),
    "trimul_provider": (TRIMUL_PROVIDER_ENVS[0], TRIMUL_PROVIDER_ENVS[2]),
    "confhead": (ENV_CONFHEAD,),
    "conf_chunked": ("OF3O_CONF_TM_BACKEND",),
}
# Variables that may still be set when their optimization is disabled.
LEVERS_OFF_KEPT_SETTABLE: Tuple[str, ...] = tuple(ALLOC_ENV)
COMPILE_STATE = "none"
LEVERS_OFF_NOOP: Dict[str, str] = {
    "compile": f"has no effect, since no mode of this kit uses compilation (compile={COMPILE_STATE})",
}
HOOK_ARMING: Dict[str, Tuple[str, ...]] = {
    "fast_inference": ("OF3_FAST_INIT", "OF3_CUDA_GRAPHS"),
    "cells": tuple(fam[0] for fam in CELL_FAMILIES if fam not in ACTIVATION_FAMILIES),
    "confhead": (ENV_CONFHEAD,),
}
"""Hooks that are dropped when none of their variables is set."""


def levers_off_names(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """Parse MODEL_OPT_LEVERS_OFF into unique names, keeping order."""
    environ = os.environ if environ is None else environ
    out: List[str] = []
    for w in (environ.get(ENV_LEVERS_OFF) or "").split(","):
        w = w.strip()
        if w and w not in out:
            out.append(w)
    return tuple(out)


def levers_off_ignored(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    if not levers_off_names(environ):
        return None
    return (
        f"{ENV_LEVERS_OFF}={environ.get(ENV_LEVERS_OFF)!r} is ignored with --mode off, which runs the original "
        "code with no optimizations"
    )


def apply_levers_off(res: "Resolution", ln: "Line", environ: Mapping[str, str]) -> None:
    """Remove the optimizations named in MODEL_OPT_LEVERS_OFF from a resolution."""
    names = levers_off_names(environ)
    if not names:
        return
    raw = environ.get(ENV_LEVERS_OFF)
    if res.mode == "off":
        res.notes.append(levers_off_ignored(environ))
        return
    noop = [n for n in names if n in LEVERS_OFF_NOOP]
    if noop:
        res.notes.extend(f"{ENV_LEVERS_OFF}: {n} — {LEVERS_OFF_NOOP[n]}" for n in noop)
        names = tuple(n for n in names if n not in LEVERS_OFF_NOOP)
        if not names:
            return
    sel = f"{res.mode}{'/' + res.line if res.line else ''}"
    line_levers = tuple(ln.levers)
    unknown = [n for n in names if n not in line_levers]
    if unknown:
        res.conflicts.append(
            f"{ENV_LEVERS_OFF}={raw!r}: unknown optimization(s) {','.join(unknown)} for {sel} mode (available: "
            f"{','.join(line_levers)})"
        )
        return
    stuck = [n for n in names if n in LEVERS_OFF_STUCK]
    if stuck:
        res.conflicts.extend(
            f"{ENV_LEVERS_OFF}={raw!r}: cannot disable optimization {n} of {sel} mode on its own, "
            f"because {LEVERS_OFF_STUCK[n]}"
            for n in stuck
        )
        return
    asked = set(names)
    for n in names:
        asked.update(t for t in LEVERS_OFF_TAKES.get(n, ()) if t in line_levers)
    off = [n for n in line_levers if n in asked]
    drop: List[str] = []
    for n in off:
        if n not in PAIR_CELL_LEVERS:
            drop += [k for k in LEVER_SWITCHES.get(n, ()) if k not in drop]
    if any(n in PAIR_CELL_LEVERS for n in off):
        left = [n for n in PAIR_CELL_LEVERS if n in line_levers and n not in off]
        if left and PAIR_ENVS[0] in res.exports:
            res.exports[PAIR_ENVS[0]] = ":".join(left)
        else:
            drop += [k for k in PAIR_ENVS if k not in drop]
    if "conf_chunked" in off:
        for k, v in CONF_ENVS_BELOW.items():
            if k in res.exports:
                res.exports[k] = v
    for k in drop:
        res.exports.pop(k, None)
        if k not in res.unsets and k not in LEVERS_OFF_KEPT_SETTABLE:
            res.unsets.append(k)
    res.levers = [l for l in res.levers if l not in off]
    res.hooks = [h for h in res.hooks if h not in HOOK_ARMING or any(k in res.exports for k in HOOK_ARMING[h])]
    res.levers_off = list(off)
    taken = [n for n in off if n not in names]
    res.notes.append(
        f"{ENV_LEVERS_OFF}: {','.join(off)} disabled"
        + (f" (including {','.join(taken)}, disabled along with them)" if taken else "")
        + f" in {sel} mode"
    )


@dataclass
class Resolution:
    mode: str
    line: Optional[str]  # Configuration name within the mode, or None for `fast` and `off`.
    tier: str
    hooks: List[str] = field(default_factory=list)
    hook_dirs: List[str] = field(default_factory=list)
    entry_hook: Optional[str] = None
    exports: Dict[str, str] = field(default_factory=dict)
    unsets: List[str] = field(default_factory=list)
    levers: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    source: str = ""
    size_gate: Optional[str] = None
    gate_reason: Optional[str] = None
    precision: Optional[str] = None
    conf_gate: Optional[str] = None
    conf_reason: Optional[str] = None
    n_tokens: Optional[int] = None
    levers_off: List[str] = field(default_factory=list)
    reach_gate: Optional[str] = None
    reach_reason: Optional[str] = None
    reach_min_tokens: Optional[int] = None
    reach_off: List[str] = field(default_factory=list)
    of3o_gate: Optional[str] = None
    of3o_reason: Optional[str] = None
    of3o_min_tokens: Optional[int] = None


def unknown_mode_message(mode) -> str:
    return f"unknown mode {mode!r}; expected one of {'|'.join(MODES)}"


def table():
    from opt_core.modes import ModeTable

    return ModeTable(modes=MODES, default=DEFAULT_MODE, unknown_message=unknown_mode_message)


def check_mode(mode: str) -> str:
    """Return the normalized mode name, raising ValueError if unknown or empty."""
    if not (mode or "").strip():
        raise ValueError(unknown_mode_message(mode))
    return table().check(mode)


def stock_kernel_line(ln: Line) -> bool:
    """Return whether the configuration uses upstream's cuEquivariance kernels."""
    return bool(ln.stock_kernels)


def line_graphed(ln: Line) -> bool:
    """Return whether the configuration enables the `cuda_graphs` optimization."""
    return ln.env.get("OF3_CUDA_GRAPHS") == "1"


def graphed(mode: str, line: Optional[str] = None) -> bool:
    """Return whether a mode enables CUDA graphs, ignoring token thresholds."""
    mode = check_mode(mode)
    if mode == "off":
        return False
    return line_graphed(LINES[(mode, line)])


def graphed_call(
    mode: str, line: Optional[str] = None, n_tokens: Optional[int] = None, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Return whether the diffusion sampler uses CUDA graphs at this token count."""
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    ln = effective_line(check_mode(mode), line, environ, n_tokens)
    if "cuda_graphs" not in ln.levers or "cuda_graphs" in levers_off_names(environ):
        return False
    cap = graphs_cap(environ, line_graphs_cap(ln))
    d = graphs_gate(ln.levers, n_tokens, cap)
    if d is None:
        # Without a token count, configurations with a default graph cap run eagerly.
        return not (ln.graphs_max_tokens is not None and n_tokens is None and cap not in (None, 0))
    return bool(d.capture)


def line_graphs_cap(ln: "Line") -> Optional[int]:
    return ln.graphs_max_tokens if ln.graphs_max_tokens is not None else GRAPHS_MAX_TOKENS


def line_arg(mode: str, environ: Optional[Mapping[str, str]] = None, n_gpu=None) -> Optional[str]:
    """Return the mode's variant, chosen by GPU count for `big`."""
    mode = check_mode(mode)
    if mode not in MODE_LINES:
        return None
    if mode == "exact":
        return DEFAULT_EXACT_LINE
    return "tp" if n_gpu_of(n_gpu, environ, strict=False) > 1 else DEFAULT_BIG_LINE


def n_gpu_of(n_gpu=None, environ: Optional[Mapping[str, str]] = None, strict: bool = True) -> int:
    """Return the GPU count from `--n_gpu`, OPENFOLD3_OPT_N_GPU, or 1."""
    from opt_core.mem import ngpu

    environ = os.environ if environ is None else environ
    prm = LINE_PARAMS[("big", "tp")]
    raw = n_gpu if n_gpu not in (None, "") else ((environ.get(prm.env) or "").strip() or prm.default)
    try:
        p = ngpu.check_n_gpu(raw)
    except ValueError as e:
        if not strict:
            return 1
        raise ValueError(f"{prm.flag} / {prm.env}: {e}") from None
    if str(p) not in N_GPU_VALUES:
        if not strict:
            return p
        raise ValueError(
            f"n_gpu={p} is not supported. Set {prm.flag} P or {prm.env}=P with P in {'|'.join(N_GPU_VALUES)}"
        )
    return p


def check_n_gpu_route(mode: str, line: Optional[str], n_gpu=None, environ: Optional[Mapping[str, str]] = None) -> int:
    from opt_core.mem import ngpu

    p = n_gpu_of(n_gpu, environ)
    try:
        ngpu.refuse_unless_big(p, check_mode(mode))
    except ngpu.NGpuRefused as e:
        raise ValueError(str(e.reason)) from None
    if p > 1 and line not in TP_LINES:
        raise ValueError(
            f"n_gpu={p} requires the row-sharded big/tp configuration, but the selected "
            f"configuration big/{line} uses one GPU"
        )
    if p == 1 and check_mode(mode) == "big" and line in TP_LINES:
        raise ValueError(
            f"big/{line} requires --n_gpu P with P in {'|'.join(LINE_PARAMS[('big', line)].values)}, got n_gpu=1"
        )
    return p


def tp_settable() -> set:
    from .tp_rowpair import env as _tpenv

    return set(_tpenv.ENV_MAP) | set(getattr(_tpenv, "KIT_SWITCHES", ()))


def foreign_params(
    mode: str,
    line: Optional[str],
    args: Optional[Mapping[str, object]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Return errors for options that belong to another mode or variant."""
    environ = os.environ if environ is None else environ
    selected = f"{mode}/{line}" if line else mode
    own = {prm.name for (m, owner), prm in LINE_PARAMS.items() if (m, owner) == (mode, line)}
    out = []
    named = set()
    for (m, owner), prm in LINE_PARAMS.items():
        if (m, owner) == (mode, line) or prm.name in own or prm.name in named:
            continue
        named.add(prm.name)
        via = []
        one_gpu = lambda v: prm.name == "n_gpu" and str(v).strip() == "1"
        if args is not None and args.get(prm.name) not in (None, "") and not one_gpu(args.get(prm.name)):
            via.append(f"{prm.flag} {args.get(prm.name)}")
        if (environ.get(prm.env) or "").strip() and not one_gpu(environ.get(prm.env)):
            via.append(f"{prm.env}={environ.get(prm.env)}")
        if via:
            if prm.name == "n_gpu":
                from opt_core.mem import ngpu

                out.append(
                    ngpu.REFUSE_MODE + f" ({' / '.join(via)}; selected: {selected})"
                    if mode != ngpu.MEMORY_MODE
                    else (
                        f"{' / '.join(via)} requires the row-sharded big/tp configuration, but the selected "
                        f"configuration {selected} uses one GPU"
                    )
                )
                continue
            out.append(
                f"{' / '.join(via)} applies only to {m}/{owner}, not to the selected {selected}. "
                f"Use --mode {m} or unset it"
            )
    return out


REQUIRED_PRODUCERS = ("opt_core.mem.ngpu", "opt_core.arch")  # Modules that `core_refusal` checks for.
PRODUCER_MISSING = "producer_missing"


def core_refusal() -> Optional[str]:
    from ._autoload import core_refusal as _probe

    return _probe()


def rank_world(environ: Optional[Mapping[str, str]] = None) -> int:
    environ = os.environ if environ is None else environ
    w = (environ.get("OF3TP_WORLD") or "").strip()
    return int(w) if w.isdigit() and int(w) >= 1 else 1


def check_tp_world(n_gpu=None, environ: Optional[Mapping[str, str]] = None) -> int:
    """Return the multi-GPU world size, raising ValueError if unsupported."""
    environ = os.environ if environ is None else environ
    prm = LINE_PARAMS[("big", "tp")]
    raw = environ.get(prm.env) if n_gpu in (None, "") else n_gpu
    try:
        n = int(str(raw).strip()) if raw not in (None, "") else None
    except ValueError:
        n = None
    if n is None or str(n) not in prm.values:
        raise ValueError(
            f"big/tp requires --n_gpu P with P in {'|'.join(prm.values)} ({prm.flag} P or {prm.env}=P), got {raw!r}"
        )
    return n


def line_of(mode: str, environ: Optional[Mapping[str, str]] = None, n_gpu=None) -> Tuple[Optional[str], Line]:
    mode = check_mode(mode)
    if mode in MODE_LINES:
        el = line_arg(mode, environ, n_gpu)
        return el, LINES[(mode, el)]
    return None, LINES[(mode, None)]


def hook_dir(home: str, kit: str) -> str:
    if kit in PACKAGE_HOOKS:
        return os.path.join(home, PACKAGE_HOOKS[kit])
    return os.path.join(home, KITS[kit], HOOK_DIR[kit])


def hook_dirs_of(home: str, kit: str) -> List[str]:
    return [os.path.abspath(hook_dir(home, kit))]


def resolve(
    mode: str, home: str, environ: Optional[Mapping[str, str]] = None, n_tokens: Optional[int] = None, n_gpu=None
) -> Resolution:
    """Resolve a mode into hook directories, exports and optimizations.

    Preset variables that contradict the configuration are reported as conflicts, not overridden.
    """
    environ = os.environ if environ is None else environ
    el, ln = line_of(mode, environ, n_gpu)
    og = of3o_gate(ln, None if (n_tokens is not None and int(n_tokens) <= 0) else n_tokens, environ)
    if og is not None and not og["engaged"]:
        ln = of3o_aside(ln)
    res = Resolution(
        mode=check_mode(mode),
        line=el,
        tier=tier(check_mode(mode), el),
        hooks=list(ln.hooks),
        levers=list(ln.levers),
        source=ln.source,
    )
    if og is not None:
        res.of3o_gate, res.of3o_reason, res.of3o_min_tokens = og["fragment"], og["reason"], og["min_tokens"]
    res.exports = dict(ln.env)
    res.unsets = list(ln.unset)
    apply_levers_off(res, ln, environ)
    # Ligand-only queries count no polymer tokens, so treat zero as unknown.
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    res.n_tokens = n_tokens
    apply_reach_gate(res, environ, engaged=(og is None or og["engaged"]))
    g = conf_gate(ln, n_tokens) if any(l in CONF_LEVERS for l in res.levers) else None
    if g is not None:
        res.conf_gate, res.conf_reason = g["fragment"], g["reason"]
        if not g["served"]:
            res.hooks = [h for h in res.hooks if h != CONF_HOOK]
            res.levers = [l for l in res.levers if l not in CONF_LEVERS]
            for k in CONF_ENVS:
                if k in res.exports:
                    if k in CONF_ENVS_BELOW:
                        res.exports[k] = CONF_ENVS_BELOW[k]
                    else:
                        del res.exports[k]
                        res.unsets.append(k)
    res.hook_dirs = [hook_dir(home, k) for k in res.hooks]
    res.entry_hook = os.path.join(res.hook_dirs[0], HOOK_FILE) if res.hook_dirs else None
    if ln.kit_levers and ln.kit_levers in res.hooks:
        res.exports[ln.kit_levers_env] = hook_dir(home, ln.kit_levers)
    for a, b in zip(res.hooks, res.hooks[1:]):  # Point each chaining hook at the next hook's directory.
        if a in CHAIN_ENV and CHAIN_ENV[a] not in res.exports:
            res.exports[CHAIN_ENV[a]] = hook_dir(home, b)
    if res.mode == "fast":
        res.precision = FAST_PRECISION
    if res.mode == "big" and ln.runner_yaml:
        from .stock_pred import effective_precision

        res.precision = effective_precision(os.path.join(home, ln.runner_yaml)).split(" ")[0]
    try:
        cap = graphs_cap(environ, line_graphs_cap(ln))
    except ValueError as e:
        res.conflicts.append(str(e))
        cap = line_graphs_cap(ln)
    d = graphs_gate(res.levers, n_tokens, cap)

    def _eager():
        for k in GRAPHS_ENVS:
            res.exports.pop(k, None)
        res.unsets += [k for k in GRAPHS_ENVS if k not in res.unsets]
        res.levers = [l for l in res.levers if l not in GRAPHS_LEVERS]

    if d is not None:
        res.size_gate, res.gate_reason = d.fragment, d.reason
        if not d.capture:
            _eager()
    elif "cuda_graphs" in res.levers:
        if ln.graphs_max_tokens is not None:
            res.size_gate, res.gate_reason = f"{GRAPH_GATE_NAME}=eager:n_tok_unknown", "n_tok_unknown"
            _eager()
        else:
            res.size_gate, res.gate_reason = f"{GRAPH_GATE_NAME}=capture", "n_tok_unknown"
    alloc_env = None
    if ALLOC_ENV.keys() <= res.exports.keys():
        from opt_core.mem import torch_alloc as _ta

        alloc_env = _ta.ENV
        assert ALLOC_ENV == _ta.env_row(ALLOC_POLICY), (ALLOC_ENV, _ta.env_row(ALLOC_POLICY))
        cur = environ.get(_ta.ENV) or _ta.with_users_cap(ALLOC_ENV[_ta.ENV], environ)
        try:
            have = _ta.parse_conf(cur)
            pre = have.get("expandable_segments")
            declined = pre is not None and pre.strip().lower() != "true"
            stage: Dict[str, str] = {}
            _ta.export(
                ALLOC_POLICY,
                environ=stage,
                lever="alloc_expandable",
                graphs_on="cuda_graphs" in res.levers,
                allow_with_graphs=True,
                cuda_initialized=False,
            )
            if not declined:  # Keep the caller's setting if it disables expandable segments.
                have.update(_ta.parse_conf(stage[_ta.ENV]))
            res.exports[_ta.ENV] = _ta.without_split(_ta.format_conf(have), "openfold3-opt")
        except (_ta.MemLeverRefused, ValueError) as e:
            res.conflicts.append(str(e))
    for k, v in res.exports.items():
        cur = environ.get(k)
        if k == "OF3O_PIN_BUDGET_GB":  # The user may override the pinned memory budget.
            res.exports[k] = cur or v
        elif cur is not None and cur != v and k != alloc_env:
            res.conflicts.append(
                f"{k}={cur!r} is set in the environment, but {res.mode}{'/' + el if el else ''} mode sets it to {v!r}"
            )
    for k in res.unsets:
        if environ.get(k) not in (None, ""):
            res.conflicts.append(
                f"{k}={environ.get(k)!r} is set in the environment, but {res.mode}{'/' + el if el else ''} "
                "mode requires it to be unset"
            )
    if res.mode != "off":  # Reject preset optimization variables that this configuration does not set or allow.
        settable = {*NOT_LEVERS, "OF3O_PIN_BUDGET_GB"} | (tp_settable() if res.line in TP_LINES else set())
        for k in environ:
            if (
                k.startswith(SWITCH_PREFIXES)
                and k not in res.exports
                and k not in res.unsets
                and k not in settable
                and (environ.get(k) or "").strip()
            ):
                res.conflicts.append(
                    f"{k}={environ.get(k)!r} is set in the environment but is not used by "
                    f"{res.mode}{'/' + el if el else ''} mode. Unset it, since each mode sets its own variables"
                )
        for fam in CELL_FAMILIES:
            if fam[0] in res.exports:
                continue
            for k in fam:
                if (environ.get(k) or "").strip() and k not in res.unsets:
                    res.conflicts.append(
                        f"{k}={environ.get(k)!r} is set in the environment, but {res.mode}{'/' + el if el else ''} "
                        "mode does not include this optimization. Unset it, since each mode sets its own variables"
                    )
    res.conflicts.extend(foreign_params(res.mode, res.line, environ=environ))
    if res.mode == "big" and res.line in TP_LINES:
        if not (environ.get("OF3TP_RANK") or "").strip() or not (environ.get("OF3TP_WORLD") or "").strip():
            res.conflicts.append(
                "this process is not a big/tp rank (OF3TP_RANK/OF3TP_WORLD not set). Run `openfold3_opt pred --mode "
                f"big --n_gpu P` (P in {'|'.join(LINE_PARAMS[('big', 'tp')].values)}), since big/tp cannot be enabled "
                "through environment variables or .pth"
            )
        else:
            try:
                check_tp_world(environ.get("OF3TP_WORLD"), environ)
            except ValueError as e:
                res.conflicts.append(str(e))
    return res


def describe_line(res: Resolution) -> str:
    if res.mode == "off":
        return "off"
    kv = " ".join(f"{k}={v}" for k, v in res.exports.items() if k not in KIT_LEVERS_ENVS)
    return (
        f"{res.line + ': ' if res.line else ''}{kv} @ "
        f"{'>'.join(d + '(' + h + ')' for h, d in zip(res.hooks, hook_spellings(res)))}"
    )


def hook_spellings(res: Resolution) -> List[str]:
    out = []
    for h, d in zip(res.hooks, res.hook_dirs):
        if h in PACKAGE_HOOKS:
            out.append(PACKAGE_HOOKS[h].replace(os.sep, "/"))
            continue
        kit_dir, dd = KITS[h].replace(os.sep, "/"), d.replace(os.sep, "/")
        parent = kit_dir.rsplit("/", 1)[0]
        i = dd.rfind("/" + kit_dir + "/")
        j = dd.rfind("/" + parent + "/")
        out.append(
            dd[i + len(kit_dir) + 2 :] if i >= 0 else (dd[j + len(parent) + 2 :] if j >= 0 else os.path.basename(dd))
        )
    return out


def openfold3_version() -> Optional[str]:
    try:
        return importlib.metadata.version("openfold3")
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_version() -> Optional[str]:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def triton_version() -> Optional[str]:
    try:
        return importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return None


def nvidia_smi_query(
    fields: str = "name,compute_cap,memory.total", path_env: Optional[str] = None
) -> Optional[List[str]]:
    """Return the first GPU's nvidia-smi query fields, without a CUDA context."""
    exe = shutil.which("nvidia-smi", path=path_env)
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20
        )
    except Exception:
        return None
    lines = (r.stdout or "").strip().splitlines()
    return [x.strip() for x in lines[0].split(",")] if r.returncode == 0 and lines else None


def nvidia_smi_compute_cap(path_env: Optional[str] = None) -> Optional[str]:
    row = nvidia_smi_query("compute_cap", path_env)
    return row[0] if row else None


def jit_cache_key(version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None) -> str:
    """Return the JIT cache key `torch<ver>-cu<cuda>-sm<cc>`, or `unknown`."""
    import sys
    from opt_core import jit_cache

    try:
        return jit_cache.key(version, cuda, cc)
    except jit_cache.StackKeyUnknown as e:
        sys.stderr.write(f"[openfold3-opt] could not determine the kernel cache key: {e}\n")
        return "unknown"
