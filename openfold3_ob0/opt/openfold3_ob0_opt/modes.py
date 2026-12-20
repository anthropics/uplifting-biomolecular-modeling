"""Defines the optimizations and environment variables that each mode enables.

`big` mode uses the `resident` configuration on one GPU and `tp` on several.
"""

import importlib.metadata
import os
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Dict, List, Mapping, Optional, Tuple

MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
# Notes on each mode's reproducibility and how closely it matches upstream.
DETERMINISM: Dict[str, Dict[str, str]] = {
    "off": {
        "recipe": "det.apply_env(level) for the subprocess that runs the original code (no kit options set)",
        "graphs": "none",
        "seed": "same as the original code (runner YAML or --num-model-seeds)",
        "equality": "deterministic runs of the original code use --det 1 with STOCK_DET_YAML",
    },
    "exact": {
        "recipe": (
            "det.apply_env(level, graphed=graphed_call(...)): the sampler uses CUDA graphs up to 512 tokens and runs "
            "eagerly for larger or unknown sizes"
        ),
        "graphs": "the diffusion sampler step runs in a CUDA graph (OF3_CUDA_GRAPHS=1 OF3_GRAPHS_STRICT=1)",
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
EXACT_LINE = "cueq"  # Only configuration of `exact` mode.
# Passes the resolved mode to child processes so they don't resolve it again.
ENV_RESOLVED = "OPENFOLD3_OB0_OPT_RESOLVED"
BIG_LINES: Tuple[str, ...] = ("resident", "tp")  # Configurations of `big` mode. `tp` needs 2, 4 or 8 GPUs.
BIG_RESIDENT = "resident"


@dataclass(frozen=True)
class LineParam:
    """Parameter of a configuration: CLI flag, env variable, values and default."""

    name: str
    flag: str
    env: str
    values: Tuple[str, ...]
    default: Optional[str] = None


# Valid `--n_gpu` values. The default is 1, and counts above 1 need `big` mode.
N_GPU_VALUES: Tuple[str, ...] = ("1", "2", "4", "8")
TP_LINES: Tuple[str, ...] = ("tp",)
LINE_PARAMS: Dict[Tuple[str, Optional[str]], LineParam] = {
    ("big", "tp"): LineParam(
        name="n_gpu", flag="--n_gpu", env="OPENFOLD3_OB0_OPT_N_GPU", values=("2", "4", "8"), default="1"
    ),
}
# Modes with named configurations, which are chosen automatically.
MODE_LINES: Dict[str, Tuple[str, ...]] = {"exact": (EXACT_LINE,), "big": BIG_LINES}
FAST_PRECISION = "bf16"
TIER = {"off": "stock", "exact": "exact", "fast": "tolerance"}
LINE_TIER: Dict[Tuple[str, Optional[str]], str] = {("big", "resident"): "tolerance", ("big", "tp"): "tolerance"}

# CUDA graph capture of the diffusion step, with an optional polymer-token cap.
GRAPHS_LEVERS: Tuple[str, ...] = ("cuda_graphs", "graphs_strict")
GRAPHS_ENVS: Tuple[str, ...] = ("OF3_CUDA_GRAPHS", "OF3_GRAPHS_STRICT")
ENV_GRAPHS_MAX_TOKENS = "OPENFOLD3_OB0_OPT_GRAPHS_MAX_TOKENS"
# Confidence dtype, bf16 or fp32. A value preset by the user overrides the mode's default.
ENV_CONF_DTYPE = "OPENFOLD3_OB0_OPT_CONF_DTYPE"
ENV_CONF_DTYPE_SOURCE = "OPENFOLD3_OB0_OPT_CONF_DTYPE_SOURCE"
CONF_DTYPE_LEVER = "conf_dtype"
ENV_Z_DTYPE = "OPENFOLD3_OB0_OPT_Z_DTYPE"  # Dtype of the trunk outputs passed to diffusion, bf16 or fp32.
ENV_Z_DTYPE_SOURCE = "OPENFOLD3_OB0_OPT_Z_DTYPE_SOURCE"
Z_DTYPE_LEVER = "z_dtype"
DTYPE_KNOB_ENVS: Tuple[str, ...] = (ENV_CONF_DTYPE, ENV_CONF_DTYPE_SOURCE, ENV_Z_DTYPE, ENV_Z_DTYPE_SOURCE)
GRAPHS_MAX_TOKENS: Optional[int] = None
# Whether to reuse a captured graph for inputs that differ only in unused features. On by default.
ENV_GRAPHS_KEEP = "OPENFOLD3_OB0_OPT_GRAPHS_KEEP"
GRAPH_GATE_NAME = "graph"

# Below `CONF_MIN_TOKENS` polymer tokens, `resident` skips these confidence optimizations.
CONF_LEVERS: Tuple[str, ...] = ("confhead", "conf_chunked")
CONF_HOOK = "confhead"
CONF_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_CONFHEAD", "OF3O_CONF_MODE", "OF3O_CONF_TM_BACKEND")
CONF_ENVS_BELOW: Mapping[str, str] = {"OF3O_CONF_MODE": "stock"}
CONF_MIN_TOKENS = 2048
CONF_GATE_NAME = "conf"
ENV_CONFHEAD = "OPENFOLD3_OB0_OPT_CONFHEAD"


def graphs_cap(
    environ: Optional[Mapping[str, str]] = None, default: Optional[int] = GRAPHS_MAX_TOKENS
) -> Optional[int]:
    """Parse the CUDA graph token cap from the environment."""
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
    """Decide whether the confidence optimizations apply at this token count."""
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


# `resident` uses offloading unless the input has fewer than `OF3O_MIN_TOKENS` polymer tokens, in
# which case it runs the `fast` configuration.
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
    """Return the token threshold for offloading as (min_tokens, source)."""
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
    """Decide whether to use offloading at this token count."""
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
    """Return the `fast` configuration used for inputs too small to need offloading."""
    fast = LINES[("fast", None)]
    return _dc_replace(
        fast,
        source=line.source
        + " | below the of3o token threshold, runs the fast mode configuration including CUDA graphs",
    )


def effective_line(
    mode: str, el: Optional[str], environ: Optional[Mapping[str, str]] = None, n_tokens: Optional[int] = None
) -> "Line":
    """Return the configuration to run for `n_tokens` polymer tokens."""
    ln = LINES[(mode, el)]
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    g = of3o_gate(ln, n_tokens, environ)
    return of3o_aside(ln) if g is not None and not g["engaged"] else ln


# For very large inputs, `resident` disables these pair kernels, trading speed for lower peak memory.
REACH_LEVERS: Tuple[str, ...] = ("trimul_v4", "trimul_provider", "triatt_block", "triatt_provider", "pair_transition")
REACH_LINES: Tuple[Tuple[str, Optional[str]], ...] = (("big", "resident"),)
REACH_GATE_ENV = "OPENFOLD3_OB0_OPT_REACH_GATE"
REACH_GATE_NAME = "reach"
REACH_GATE_REASON = "reach_gate"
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
    """Return which pair optimizations to disable at this token count, or None."""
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
    """Remove the pair optimizations that `reach_gate` disables from a Resolution.

    Call after apply_levers_off. Set res.n_tokens first, or the gate never applies.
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
OF3O_ASIDE_WORD = "fast-composed"


def of3o_item_groups(
    line: "Line", tokens_each: Mapping[str, Optional[int]], environ: Optional[Mapping[str, str]] = None
) -> Optional[dict]:
    """Split queries by whether they use offloading, based on their token counts."""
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
    if (mode, line) in LINE_TIER:
        return LINE_TIER[(mode, line)]
    return TIER[mode]


# Set per rank by the tensor-parallel launcher, never exported by a configuration.
RUN_VARS: Tuple[str, ...] = ("OF3TP_WORLD", "OF3TP_RANK", "OF3TP_ADDR", "OF3TP_PORT", "OF3TP_CHUNK")

KITS: Dict[str, str] = {
    "fast_inference": os.path.join("opt", "forward", "fast_inference"),
    "trunk_kernels": os.path.join("opt", "forward", "trunk_kernels"),
    "offload": os.path.join("opt", "forward", "offload"),
}
HOOK_DIR: Dict[str, str] = {"fast_inference": "of3_levers", "trunk_kernels": "of3t_hook", "offload": "of3o"}
PORTS: Tuple[str, ...] = ("offload",)
ERRATA: Dict[str, str] = {}
HOOK_FILE = "sitecustomize.py"
PKG_REL = os.path.join("opt", "openfold3_ob0_opt")
SHIPPED_YAML = os.path.join(PKG_REL, "shipped_predict.yml")
CHUNK_SIZE_PINNED = 1024
# Upstream baseline: cuEquivariance triangle kernels, bf16-mixed, pinned chunk size.
STOCK_YAML = os.path.join(PKG_REL, "stock_cueq_bf16_notune_predict.yml")
STOCK_DET_YAML = STOCK_YAML  # DeepSpeed attention is nondeterministic, so keep it disabled in STOCK_YAML.
KERNELS_OFF_YAML = os.path.join(PKG_REL, "stock_kernels_off_32_predict.yml")
CUEQ_CAPTURES: bool = True  # cuEquivariance can stay enabled because the captured diffusion step doesn't use it.
# Kernel flags that are safe to use under CUDA graph capture.
CAPTURE_SAFE_KERNEL_FLAGS: Tuple[str, ...] = ("use_triton_triangle_kernels",) + (
    ("use_cueq_triangle_kernels",) if CUEQ_CAPTURES else ()
)
KIT_LEVERS_ENV = "OF3T_KIT_LEVERS"  # Names the hook directory that of3t_hook chains to.
OFFLOAD_KIT_LEVERS_ENV = "OF3O_KIT_LEVERS"
CONFHEAD_CHAIN_ENV = "OPENFOLD3_OB0_OPT_CONFHEAD_CHAIN"
PAIRFUSED_CHAIN_ENV = "OPENFOLD3_OB0_OPT_PAIR_CHAIN"
KIT_LEVERS_ENVS = (KIT_LEVERS_ENV, OFFLOAD_KIT_LEVERS_ENV, CONFHEAD_CHAIN_ENV, PAIRFUSED_CHAIN_ENV)
CONFHEAD_HOOK_DIR = os.path.join("opt", "openfold3_ob0_opt", "hooks", "confhead")
CELLS_HOOK_DIR = os.path.join("opt", "openfold3_ob0_opt", "hooks", "cells")
ROLLOUT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_ROLLOUT", "OPENFOLD3_OB0_OPT_ROLLOUT_MIN_TOKENS")
DIT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_DIT", "OPENFOLD3_OB0_OPT_DIT_MIN_TOKENS", "OPENFOLD3_OB0_OPT_DIT_CORE")
APB_WORD_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_APB_TIER", "OPENFOLD3_OB0_OPT_APB_WORD")
DIT_GLUE_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_DIT_GLUE",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_CORE",
    "OPENFOLD3_OB0_OPT_DIT_GLUE_ROWS",
)
APB_TRUNK_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_APB_TRUNK",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_MIN_TOKENS",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_HIGH_PRECISION",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_SCOPE",
    "OPENFOLD3_OB0_OPT_APB_TRUNK_PRODUCER",
)
TOKEN_AGG_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TOKEN_AGG",)
ATOM_WINDOW_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW",
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW_PRECISION",
    "OPENFOLD3_OB0_OPT_ATOM_WINDOW_INV",
)
ATOM_HOIST_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_ATOM_HOIST",
    "OPENFOLD3_OB0_OPT_ATOM_HOIST_MAX_GB",
    "OPENFOLD3_OB0_OPT_ATOM_HOIST_INV",
)
TEMPL_EMBED_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TEMPL_EMBED",)
EXACTLN_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_EXACTLN", "OPENFOLD3_OB0_OPT_EXACTLN_WORD")
LN_PROVIDER_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_LN_PROVIDER",
    "OPENFOLD3_OB0_OPT_LN_TIER",
    "OPENFOLD3_OB0_OPT_LN_WORD",
)
CASTCACHE_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_CASTCACHE",)
APB_HOIST_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_APB_HOIST",)
TRUNK_GRAPH_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TRUNK_GRAPH", "OPENFOLD3_OB0_OPT_TRUNK_GRAPH_NMAX")
TRIATT_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TRIATT_EXACT",)
TRIMUL_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TRIMUL_EXACT", "OPENFOLD3_OB0_OPT_TRIMUL_EXACT_FORM")
TRIMUL_PROVIDER_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_TRIMUL_PROVIDER",
    "OPENFOLD3_OB0_OPT_TRIMUL_WORD",
    "OPENFOLD3_OB0_OPT_TRIMUL_TIER",
)
TRANSITION_EXACT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TRANSITION_EXACT",)
POST_RELEASE_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_POST_RELEASE",
    "OPENFOLD3_OB0_OPT_POST_RELEASE_NTOK",
    "OPENFOLD3_OB0_OPT_POST_RELEASE_MIN_FREE_GB",
)
TUNER_GUARD_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_TUNER_GUARD",)
POSTFWD_MEM_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_POSTFWD_MEM", "OPENFOLD3_OB0_OPT_POSTFWD_MEM_MIB")
LOADER_WORKERS_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_LOADER_WORKERS", "OPENFOLD3_OB0_OPT_LOADER_WORKERS_CAP")
FASTJSON_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_FASTJSON", "OPENFOLD3_OB0_OPT_FASTJSON_ROUTE")
WRITER_OVERLAP_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_WRITER_OVERLAP", "OPENFOLD3_OB0_OPT_WRITER_OVERLAP_ROUTE")
HOSTFEAT_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_HOSTFEAT", "OPENFOLD3_OB0_OPT_HOSTFEAT_PARTS")
CKPT_MMAP_ENVS: Tuple[str, ...] = ("OPENFOLD3_OB0_OPT_CKPT_MMAP",)
PAIR_ENVS: Tuple[str, ...] = (
    "OPENFOLD3_OB0_OPT_PAIR",
    "OPENFOLD3_OB0_OPT_PAIR_IMPL",
    "OPENFOLD3_OB0_OPT_PAIR_CORE",
    "OPENFOLD3_OB0_OPT_PAIR_LN",
    "OPENFOLD3_OB0_OPT_PAIR_STRICT",
)
# Each group lists an optimization's environment variables, starting with the one that enables it.
CELL_FAMILIES: Tuple[Tuple[str, ...], ...] = (
    PAIR_ENVS, ROLLOUT_ENVS, DIT_ENVS, DIT_GLUE_ENVS, APB_TRUNK_ENVS, TOKEN_AGG_ENVS, ATOM_WINDOW_ENVS, ATOM_HOIST_ENVS,
    TEMPL_EMBED_ENVS, CASTCACHE_ENVS, EXACTLN_ENVS, LN_PROVIDER_ENVS, APB_HOIST_ENVS, TRUNK_GRAPH_ENVS,
    POST_RELEASE_ENVS, TUNER_GUARD_ENVS, FASTJSON_ENVS, WRITER_OVERLAP_ENVS, HOSTFEAT_ENVS, CKPT_MMAP_ENVS,
    POSTFWD_MEM_ENVS, LOADER_WORKERS_ENVS, TRIATT_EXACT_ENVS, TRIMUL_EXACT_ENVS, TRIMUL_PROVIDER_ENVS,
    TRANSITION_EXACT_ENVS, APB_WORD_ENVS,
)
# Groups for optimizations installed directly by stack.activate() rather than by a hook.
ACTIVATION_FAMILIES: Tuple[Tuple[str, ...], ...] = (FASTJSON_ENVS, WRITER_OVERLAP_ENVS, HOSTFEAT_ENVS, CKPT_MMAP_ENVS)
TP_ROWPAIR_HOOK_DIR = os.path.join("opt", "openfold3_ob0_opt", "tp_rowpair", "hook")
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
# Runner config for `big` mode: kernels off, bf16-mixed, chunk size 16.
BIG_BF16_C16_YAML = os.path.join(PKG_REL, "big_bf16_c16_predict.yml")


@dataclass(frozen=True)
class Line:
    """Hook chain, environment and optimizations for one mode's configuration.

    `hooks` are in PYTHONPATH order. The first hook runs and chains the rest.
    """

    hooks: Tuple[str, ...]
    env: Mapping[str, str]
    unset: Tuple[str, ...]
    kit_levers: Optional[str]
    levers: Tuple[str, ...]
    source: str
    hook_dirs: Mapping[str, str] = field(default_factory=dict)
    kit_levers_env: str = KIT_LEVERS_ENV
    # Default token cap for graph capture, or None. With a cap, unknown token counts run eager.
    graphs_max_tokens: Optional[int] = None
    runner_yaml: Optional[str] = None


ALLOC_POLICY = "expandable"
# Must equal torch_alloc.env_row(ALLOC_POLICY).
ALLOC_ENV: Dict[str, str] = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
_TP_ENV: Dict[str, str] = {
    "OF3TP_TRIATT_QBLOCK": "256",
    "OF3TP_TRIATT_ROWBLOCK": "256",
    "OF3TP_APB_QBLOCK": "256",
    "OF3TP_APB_ROWBLOCK": "256",
    "OF3TP_TRIMUL_SUB": "128",
    "OF3_FAST_INIT": "1",
    **ALLOC_ENV,
    ENV_CONF_DTYPE: "bf16",
    ENV_Z_DTYPE: "bf16",
}
# opt_core's rowpair code reads this variable, so its name must stay unchanged.
NOISE_SYNC_CORE = "ROWPAIR_DIFF_NOISE_SYNC"
"""Sync policy for tensors replicated across GPUs: `bcast` or `guard`."""


def replicated_sync_policy(line: str, det_level: int, environ: Optional[dict] = None) -> str:
    """Set the sync policy for replicated tensors from the determinism level.

    Level 0 uses rank 0's copy (`bcast`). Levels 1 and up fail if ranks differ (`guard`).
    """
    environ = os.environ if environ is None else environ
    v, why = (
        ("guard", f"det {det_level}: strict, the run fails if a replicated tensor differs across ranks")
        if det_level >= 1
        else ("bcast", f"det {det_level}: rank 0's copy is used at every sync point")
    )
    environ[NOISE_SYNC_CORE] = v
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
            "OF3T_TEMPL_DISTINCT": "1",
            "OF3T_PAIRCACHE": "1",
            "OF3_CUDA_GRAPHS": "1",
            "OF3_GRAPHS_STRICT": "1",
            ENV_CONF_DTYPE: "fp32",
            ENV_Z_DTYPE: "fp32",
            "OPENFOLD3_OB0_OPT_ATOM_HOIST": "1",
            "OPENFOLD3_OB0_OPT_CASTCACHE": "1",
            "OPENFOLD3_OB0_OPT_EXACTLN": "1",
            "OPENFOLD3_OB0_OPT_APB_HOIST": "1",
            "OPENFOLD3_OB0_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OB0_OPT_FASTJSON": "1",
            "OPENFOLD3_OB0_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OB0_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OB0_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OB0_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OB0_OPT_CKPT_MMAP": "1",
            "OPENFOLD3_OB0_OPT_TRIATT_EXACT": "1",
            "OPENFOLD3_OB0_OPT_TRIMUL_EXACT": "1",
            "OPENFOLD3_OB0_OPT_TRANSITION_EXACT": "1",
        },
        unset=("OF3T_TRIATT", "OF3T_TRIMUL", "OF3T_APB"),
        # In this mode, CUDA graphs only speed up small inputs.
        kit_levers="fast_inference",
        graphs_max_tokens=512,
        levers=(
            "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct", "paircache", "atom_hoist", "castcache",
            "exactln", "apb_hoist", "triatt_exact", "trimul_exact", "transition_exact", "post_release", "postfwd_mem",
            "loader_workers", "fastjson", "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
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
            "OPENFOLD3_OB0_OPT_PAIR": "trimul_v4:triatt_block:pair_transition",
            "OPENFOLD3_OB0_OPT_PAIR_IMPL": "fpf",
            "OPENFOLD3_OB0_OPT_PAIR_CORE": "provider",
            "OPENFOLD3_OB0_OPT_PAIR_STRICT": "1",
            "OPENFOLD3_OB0_OPT_TRIMUL_PROVIDER": "1",
            "OPENFOLD3_OB0_OPT_TRIMUL_TIER": "fast",
            "OPENFOLD3_OB0_OPT_ROLLOUT": "bf16",
            "OPENFOLD3_OB0_OPT_DIT": "flash_bias_attn",
            "OPENFOLD3_OB0_OPT_APB_TIER": "fast",
            ENV_CONF_DTYPE: "bf16",
            ENV_Z_DTYPE: "bf16",
            "OPENFOLD3_OB0_OPT_DIT_GLUE": "1",
            "OPENFOLD3_OB0_OPT_TOKEN_AGG": "seg_reduce",
            "OPENFOLD3_OB0_OPT_ATOM_WINDOW": "1",
            "OPENFOLD3_OB0_OPT_ATOM_HOIST": "1",
            "OPENFOLD3_OB0_OPT_APB_TRUNK": "1",
            "OPENFOLD3_OB0_OPT_TEMPL_EMBED": "1",
            "OPENFOLD3_OB0_OPT_CASTCACHE": "1",
            "OPENFOLD3_OB0_OPT_LN_PROVIDER": "1",
            "OPENFOLD3_OB0_OPT_LN_TIER": "fast",
            "OPENFOLD3_OB0_OPT_APB_HOIST": "1",
            "OPENFOLD3_OB0_OPT_TRUNK_GRAPH": "1",
            "OPENFOLD3_OB0_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OB0_OPT_TUNER_GUARD": "1",
            "OPENFOLD3_OB0_OPT_FASTJSON": "1",
            "OPENFOLD3_OB0_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OB0_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OB0_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OB0_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OB0_OPT_CKPT_MMAP": "1",
            # Expandable segments leave headroom for the confidence head.
            **ALLOC_ENV,
        },
        unset=("OF3T_TRIMUL", "OF3T_APB", "OF3T_TRIATT", "OPENFOLD3_OB0_OPT_PAIR_LN"),
        kit_levers="fast_inference",
        levers=(
            "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct", "paircache", "trimul_v4", "trimul_provider",
            "triatt_block", "triatt_provider", "pair_transition", "rollout_bf16", "dit_attn", "dit_glue", "token_agg",
            "atom_window", "atom_hoist", "apb_trunk", "templ_embed", "conf_dtype", "z_dtype", "castcache",
            "ln_provider", "apb_hoist", "trunk_graph", "post_release", "tuner_guard", "alloc_expandable", "postfwd_mem",
            "loader_workers", "fastjson", "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
        runner_yaml=STOCK_YAML,
        source="the trunk-kernels and fast-inference optimizations",
    ),
    ("big", "tp"): Line(
        hooks=("cells", "tp_rowpair", "fast_inference"),
        env=dict(
            _TP_ENV,
            OPENFOLD3_OB0_OPT_FASTJSON="1",
            OPENFOLD3_OB0_OPT_LOADER_WORKERS="1",
            OPENFOLD3_OB0_OPT_HOSTFEAT="1",
            OPENFOLD3_OB0_OPT_CKPT_MMAP="1",
        ),
        unset=_TP_UNSET,
        kit_levers=None,
        levers=(
            "fast_init", "tp_shard_s", "sample_loop", "conf_dtype", "z_dtype", "tp_triatt", "tp_trimul",
            "loader_workers", "fastjson", "hostfeat", "ckpt_mmap",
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
    # Single-GPU `big` configuration: offloading plus most of the `fast` optimizations.
    # `trunk_graph` is incompatible because offloading synchronizes inside the captured region.
    ("big", "resident"): Line(
        hooks=("confhead", "offload", "cells", "trunk_kernels", "fast_inference"),
        env={
            "OPENFOLD3_OB0_OPT_CONFHEAD": "1",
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
            **ALLOC_ENV,
            ENV_CONF_DTYPE: "bf16",
            ENV_Z_DTYPE: "bf16",
            "OPENFOLD3_OB0_OPT_FASTJSON": "1",
            "OPENFOLD3_OB0_OPT_POSTFWD_MEM": "1",
            "OPENFOLD3_OB0_OPT_LOADER_WORKERS": "1",
            "OPENFOLD3_OB0_OPT_WRITER_OVERLAP": "1",
            "OPENFOLD3_OB0_OPT_HOSTFEAT": "1",
            "OPENFOLD3_OB0_OPT_CKPT_MMAP": "1",
            "OF3T_TEMPL_DISTINCT": "1",
            "OPENFOLD3_OB0_OPT_PAIR": "trimul_v4:triatt_block:pair_transition",
            "OPENFOLD3_OB0_OPT_PAIR_IMPL": "fpf",
            "OPENFOLD3_OB0_OPT_PAIR_CORE": "provider:big",
            "OPENFOLD3_OB0_OPT_PAIR_STRICT": "1",
            "OPENFOLD3_OB0_OPT_TRIMUL_PROVIDER": "1",
            "OPENFOLD3_OB0_OPT_TRIMUL_TIER": "big",
            # `dit_glue` and `atom_hoist` are left out to save memory.
            "OPENFOLD3_OB0_OPT_ROLLOUT": "bf16",
            "OPENFOLD3_OB0_OPT_DIT": "flash_bias_attn",
            "OPENFOLD3_OB0_OPT_APB_TIER": "big",
            "OPENFOLD3_OB0_OPT_TOKEN_AGG": "seg_reduce",
            "OPENFOLD3_OB0_OPT_ATOM_WINDOW": "1",
            "OPENFOLD3_OB0_OPT_APB_TRUNK": "1",
            "OPENFOLD3_OB0_OPT_TEMPL_EMBED": "1",
            "OPENFOLD3_OB0_OPT_LN_PROVIDER": "1",
            "OPENFOLD3_OB0_OPT_LN_TIER": "big",
            "OPENFOLD3_OB0_OPT_APB_HOIST": "1",
            "OPENFOLD3_OB0_OPT_POST_RELEASE": "1",
            "OPENFOLD3_OB0_OPT_TUNER_GUARD": "1",
        },
        # CUDA graphs and the pair cache cost device memory.
        unset=(
            "OF3_CUDA_GRAPHS",
            "OF3_GRAPHS_STRICT",
            "OF3T_PAIRCACHE",
            "OF3T_TRIMUL",
            "OF3T_APB",
            "OF3T_TRIATT",
            "OPENFOLD3_OB0_OPT_PAIR_LN",
        ),
        kit_levers=None,  # Not needed, since resolve() links the hooks through CHAIN_ENV.
        levers=(
            "fast_init", "trimul_hostsnap", "triatt_lean", "trans_inplace", "cond_once", "input_rows", "recycle_rows",
            "templ_host", "conf_chunked", "confhead", "bigln_guard", "host_pool", "templ_distinct", "trimul_v4",
            "trimul_provider", "triatt_block", "triatt_provider", "pair_transition", "rollout_bf16", "dit_attn",
            "token_agg", "atom_window", "apb_trunk", "templ_embed", "conf_dtype", "z_dtype", "ln_provider", "apb_hoist",
            "post_release", "tuner_guard", "alloc_expandable", "postfwd_mem", "loader_workers", "fastjson",
            "writer_overlap", "hostfeat", "ckpt_mmap",
        ),
        runner_yaml=BIG_BF16_C16_YAML,
        source="the offload, trunk-kernels and fast-inference optimizations",
        kit_levers_env=OFFLOAD_KIT_LEVERS_ENV,
    ),
}


# Prefixes of the kits' environment variables.
SWITCH_PREFIXES: Tuple[str, ...] = ("OF3_", "OF3T_", "OF3TP_", "OF3O_")
# Kit variables that may be preset in any mode.
NOT_LEVERS: Tuple[str, ...] = ("OF3_DETERMINISTIC", "OF3O_MIN_TOKENS") + RUN_VARS
OFFLOAD_UNIT_SWITCHES: Tuple[str, ...] = (
    "OF3O_TRIMUL", "OF3O_TRIATT", "OF3O_TRANS", "OF3O_COND", "OF3O_INPUT", "OF3O_TEMPL",
    "OF3O_RUN_TRUNK", "OF3O_FORWARD",
)

ENV_LEVERS_OFF = "MODEL_OPT_LEVERS_OFF"
"""Comma-separated optimizations to disable for one run, for ablations."""
LEVERS_OFF_TAKES: Dict[str, Tuple[str, ...]] = {
    "cuda_graphs": ("graphs_strict",),
    "conf_chunked": ("confhead",),
    CONF_DTYPE_LEVER: (Z_DTYPE_LEVER,),
    "triatt_block": ("triatt_provider",),
    "trimul_v4": ("trimul_provider",),
    "trimul_exact": ("trimul_form",),
}
"""Optimizations that are disabled along with each key."""
LEVERS_OFF_STUCK: Dict[str, str] = {
    "graphs_strict": (
        "it is the capture-failure policy of cuda_graphs and is re-enabled on every graphed call in deterministic "
        "mode (disable cuda_graphs instead, which also disables graphs_strict)"
    ),
    **{
        n: "it is a fixed part of the offload configuration (you can disable the fused kernel and trunk-kernels "
        "optimizations, fast_init, conf_chunked, confhead, conf_dtype, z_dtype and alloc_expandable)"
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
# Optimizations listed in OPENFOLD3_OB0_OPT_PAIR, joined by ':'.
PAIR_CELL_LEVERS: Tuple[str, ...] = ("trimul_v4", "triatt_block", "pair_transition")
DTYPE_LEVER_WORDS: Dict[str, str] = {CONF_DTYPE_LEVER: ENV_CONF_DTYPE, Z_DTYPE_LEVER: ENV_Z_DTYPE}
DTYPE_OFF_WORD = "fp32"
LEVER_SWITCHES: Dict[str, Tuple[str, ...]] = {  # Environment variables removed when an optimization is disabled.
    "fast_init": ("OF3_FAST_INIT",),
    "cuda_graphs": GRAPHS_ENVS,
    "graphs_strict": ("OF3_GRAPHS_STRICT",),
    "templ_distinct": ("OF3T_TEMPL_DISTINCT",),
    "paircache": ("OF3T_PAIRCACHE",),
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
    "triatt_exact": TRIATT_EXACT_ENVS,
    "trimul_exact": TRIMUL_EXACT_ENVS,
    "trimul_form": TRIMUL_EXACT_ENVS[1:],
    "transition_exact": TRANSITION_EXACT_ENVS,
    "triatt_provider": ("OPENFOLD3_OB0_OPT_PAIR_CORE",),
    "trimul_provider": (TRIMUL_PROVIDER_ENVS[0], TRIMUL_PROVIDER_ENVS[2]),
    "post_release": POST_RELEASE_ENVS,
    "tuner_guard": TUNER_GUARD_ENVS,
    "fastjson": FASTJSON_ENVS,
    "writer_overlap": WRITER_OVERLAP_ENVS,
    "hostfeat": HOSTFEAT_ENVS,
    "ckpt_mmap": CKPT_MMAP_ENVS,
    "postfwd_mem": POSTFWD_MEM_ENVS,
    "loader_workers": LOADER_WORKERS_ENVS,
    "alloc_expandable": tuple(ALLOC_ENV),
    CONF_DTYPE_LEVER: (),
    Z_DTYPE_LEVER: (),
    "confhead": (ENV_CONFHEAD,),
    "conf_chunked": ("OF3O_CONF_TM_BACKEND",),
}
LEVERS_OFF_KEPT_SETTABLE: Tuple[str, ...] = tuple(ALLOC_ENV)
COMPILE_STATE = "none"
"""The `compile=` status value. No mode of this kit uses torch.compile."""
LEVERS_OFF_NOOP: Dict[str, str] = {
    "compile": f"has no effect, since no mode of this kit uses compilation (compile={COMPILE_STATE})",
}
HOOK_ARMING: Dict[str, Tuple[str, ...]] = {
    "fast_inference": ("OF3_FAST_INIT", "OF3_CUDA_GRAPHS"),
    "cells": tuple(fam[0] for fam in CELL_FAMILIES if fam not in ACTIVATION_FAMILIES),
    "confhead": (ENV_CONFHEAD,),
}
"""Hooks that install only when one of their variables is set."""


def levers_off_names(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """Parse MODEL_OPT_LEVERS_OFF into unique names in order."""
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
    """Remove the optimizations named in MODEL_OPT_LEVERS_OFF from a Resolution.

    Names not in this configuration, or names that can't be disabled alone, are recorded as
    conflicts and nothing is removed.
    """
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
        if n in DTYPE_LEVER_WORDS:
            if DTYPE_LEVER_WORDS[n] in res.exports:
                res.exports[DTYPE_LEVER_WORDS[n]] = DTYPE_OFF_WORD
        elif n not in PAIR_CELL_LEVERS:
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
    line: Optional[str]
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
    z_dtype: Optional[str] = None
    conf_dtype: Optional[str] = None
    conf_reason: Optional[str] = None
    n_tokens: Optional[int] = None
    inherited: bool = False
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
    """Return the normalized mode name, or raise ValueError for unknown or empty names."""
    if not (mode or "").strip():
        raise ValueError(unknown_mode_message(mode))
    return table().check(mode)


def line_graphed(ln: Line) -> bool:
    """Return whether `ln` enables the `cuda_graphs` optimization."""
    return ln.env.get("OF3_CUDA_GRAPHS") == "1"


def graphed(mode: str, line: Optional[str] = None) -> bool:
    """Return whether the configuration for `mode` and `line` enables `cuda_graphs`.

    Use `graphed_call` to take the token count into account.
    """
    mode = check_mode(mode)
    if mode == "off":
        return False
    return line_graphed(LINES[(mode, line)])


def graphed_call(
    mode: str, line: Optional[str] = None, n_tokens: Optional[int] = None, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Return whether a call with this token count uses `cuda_graphs`."""
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    ln = effective_line(check_mode(mode), line, environ, n_tokens)
    if "cuda_graphs" not in ln.levers or "cuda_graphs" in levers_off_names(environ):
        return False
    cap = graphs_cap(environ, line_graphs_cap(ln))
    d = graphs_gate(ln.levers, n_tokens, cap)
    if d is None:
        # Run eager if the configuration sets a cap and the token count is unknown.
        return not (ln.graphs_max_tokens is not None and n_tokens is None and cap not in (None, 0))
    return bool(d.capture)


def line_graphs_cap(ln: "Line") -> Optional[int]:
    """Return the default CUDA-graph token cap for `ln`, used if ENV_GRAPHS_MAX_TOKENS is unset."""
    return ln.graphs_max_tokens if ln.graphs_max_tokens is not None else GRAPHS_MAX_TOKENS


def line_for(mode: str, n_gpu=None, environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Return the configuration name for `mode`, using the GPU count for `big`."""
    mode = check_mode(mode)
    if mode == "exact":
        return EXACT_LINE
    if mode == "big":
        return "tp" if n_gpu_of(n_gpu, environ, strict=False) > 1 else BIG_RESIDENT
    return None


def n_gpu_of(n_gpu=None, environ: Optional[Mapping[str, str]] = None, strict: bool = True) -> int:
    """Return the GPU count from `n_gpu` or OPENFOLD3_OB0_OPT_N_GPU, defaulting to 1."""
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
    """Check that the GPU count fits the mode and configuration, and return it."""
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


def foreign_params(
    mode: str,
    line: Optional[str],
    args: Optional[Mapping[str, object]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Return errors for parameters that don't apply to the selected mode or configuration."""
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
                        f"{' / '.join(via)} requires the row-sharded big/tp configuration, but this run uses "
                        f"{selected}, which runs on one GPU"
                    )
                )
                continue
            if owner is None:
                out.append(
                    f"{' / '.join(via)} applies only to {m} mode, not to the selected {selected}. "
                    f"Use --mode {m} or unset it"
                )
            else:
                out.append(f"{' / '.join(via)} applies only to {m}/{owner}, but this run uses {selected}. Unset it")
    return out


REQUIRED_PRODUCERS = ("opt_core.mem.ngpu", "opt_core.arch")  # Modules that `core_refusal` checks for.
PRODUCER_MISSING = "producer_missing"


def core_refusal() -> Optional[str]:
    """Return an error message if opt_core lacks a required module, or None.

    Raises SystemExit if opt_core is absent or too old.
    """
    from ._autoload import core_refusal as _probe

    return _probe()


def rank_world(environ: Optional[Mapping[str, str]] = None) -> int:
    environ = os.environ if environ is None else environ
    w = (environ.get("OF3TP_WORLD") or "").strip()
    return int(w) if w.isdigit() and int(w) >= 1 else 1


def check_tp_world(n_gpu=None, environ: Optional[Mapping[str, str]] = None) -> int:
    """Return the GPU count for `tp`, raising ValueError unless it is 2, 4 or 8."""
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
    el = line_for(mode, n_gpu=n_gpu, environ=environ)
    return el, LINES[(check_mode(mode), el)]


def hook_dir(home: str, kit: str, line: Optional[Line] = None) -> str:
    if line is not None and kit in line.hook_dirs:
        return os.path.join(home, line.hook_dirs[kit])
    if kit in PACKAGE_HOOKS:
        return os.path.join(home, PACKAGE_HOOKS[kit])
    return os.path.join(home, KITS[kit], HOOK_DIR[kit])


def hook_dirs_of(home: str, kit: str) -> List[str]:
    out = [hook_dir(home, kit)] + [hook_dir(home, kit, line=ln) for ln in LINES.values() if kit in ln.hook_dirs]
    return sorted(set(os.path.abspath(d) for d in out))


def freeze(res: "Resolution") -> str:
    """Serialize a Resolution to JSON for child processes."""
    import json
    from dataclasses import asdict

    d = asdict(res)
    d.pop("inherited", None)
    return json.dumps(d, separators=(",", ":"), sort_keys=True, default=str)


def thaw(text: str) -> "Resolution":
    """Parse a Resolution serialized by `freeze` and mark it inherited."""
    import json

    try:
        d = json.loads(text)
        d = {k: v for k, v in d.items() if k in Resolution.__dataclass_fields__ and k != "inherited"}
        res = Resolution(**d)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"{ENV_RESOLVED} does not contain a valid saved configuration ({type(e).__name__}: {e}). This variable is "
            "set by the package at activation and must not be set by hand"
        ) from None
    res.inherited = True
    return res


def inherited_resolution(environ: Optional[Mapping[str, str]] = None) -> Optional["Resolution"]:
    environ = os.environ if environ is None else environ
    text = environ.get(ENV_RESOLVED)
    return thaw(text) if text else None


def tp_settable() -> set:
    from .tp_rowpair import env as _tpenv

    return set(_tpenv.ENV_MAP) | set(getattr(_tpenv, "KIT_SWITCHES", ()))


def dtype_knob_of(
    res: "Resolution", environ: Mapping[str, str], module: str, env: str, env_source: str, lever: str, attr: str
) -> Optional[str]:
    """Resolve one dtype setting, letting a preset environment value override the mode's."""
    import importlib

    mod = importlib.import_module(f"{__package__}.{module}")
    line_word = res.exports.get(env)
    preset = environ.get(env)
    if preset not in (None, ""):
        word = mod.check_word(preset)
        src = (environ.get(env_source) or "").strip().lower()
        source = src if src in mod.SOURCES else "env"
    elif line_word is not None:
        word, source = mod.check_word(line_word), "mode"
    else:
        word, source = None, None
    if word is None:
        res.exports.pop(env, None)
        res.exports.pop(env_source, None)
        setattr(res, attr, None)
    else:
        res.exports[env] = word
        res.exports[env_source] = source
        setattr(res, attr, mod.fragment(word, source))
    if word != "bf16":
        res.levers = [l for l in res.levers if l != lever]
    return word


def conf_dtype_of(res: "Resolution", environ: Mapping[str, str]) -> Optional[str]:
    return dtype_knob_of(
        res, environ, "conf_dtype", ENV_CONF_DTYPE, ENV_CONF_DTYPE_SOURCE, CONF_DTYPE_LEVER, "conf_dtype"
    )


def z_dtype_of(res: "Resolution", environ: Mapping[str, str]) -> Optional[str]:
    return dtype_knob_of(res, environ, "z_dtype", ENV_Z_DTYPE, ENV_Z_DTYPE_SOURCE, Z_DTYPE_LEVER, "z_dtype")


def resolve(
    mode: str, home: str, environ: Optional[Mapping[str, str]] = None, n_tokens: Optional[int] = None, n_gpu=None
) -> Resolution:
    """Resolve `mode` to hooks and environment variables for the kit at `home`.

    Most preset variables that contradict the mode become conflicts. A child process gets its
    parent's frozen Resolution.
    """
    environ = os.environ if environ is None else environ
    inherited = inherited_resolution(environ)
    if inherited is not None:
        if check_mode(mode) != inherited.mode:
            raise ValueError(
                f"{ENV_RESOLVED} was set for {inherited.mode} mode, but this process requests mode {mode!r}. A child "
                "process must use the same mode as the run that started it"
            )
        return inherited
    el, ln = line_of(mode, environ, n_gpu=n_gpu)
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
    # Ligand-only queries have no polymer tokens, so treat the count as unknown.
    if n_tokens is not None and int(n_tokens) <= 0:
        n_tokens = None
    res.n_tokens = n_tokens
    apply_reach_gate(res, environ, engaged=(og is None or og["engaged"]))
    try:
        conf_word = conf_dtype_of(res, environ)
        z_word = z_dtype_of(res, environ)
        # The confidence phase casts to the trunk output's dtype, so fp32 heads need fp32 z.
        if z_word == "bf16" and conf_word == "fp32":
            res.conflicts.append(
                f"{ENV_CONF_DTYPE}=fp32 requires {ENV_Z_DTYPE}=fp32, because the confidence head uses the dtype of "
                "the trunk output. Use `--z-dtype fp32 --conf-dtype fp32` for the OpenFold3 0.5.0 sampling dtypes"
            )
    except ValueError as e:
        res.conflicts.append(str(e))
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
    res.hook_dirs = [hook_dir(home, k, ln) for k in res.hooks]
    res.entry_hook = os.path.join(res.hook_dirs[0], HOOK_FILE) if res.hook_dirs else None
    if ln.kit_levers and ln.kit_levers in res.hooks:
        res.exports[ln.kit_levers_env] = hook_dir(home, ln.kit_levers, ln)
    for a, b in zip(res.hooks, res.hooks[1:]):
        if a in CHAIN_ENV and CHAIN_ENV[a] not in res.exports:
            res.exports[CHAIN_ENV[a]] = hook_dir(home, b, ln)
    if res.mode == "fast":
        res.precision = FAST_PRECISION
    if res.mode == "big" and ln.runner_yaml:
        from .stock_pred import effective_precision

        try:
            res.precision = effective_precision(os.path.join(home, ln.runner_yaml)).split(" ")[0]
        except OSError as e:
            res.conflicts.append(
                f"failed to read runner yaml {ln.runner_yaml} for {res.mode}/{el} mode "
                f"({type(e).__name__}: {e.strerror or e})"
            )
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
    if ALLOC_ENV.keys() <= res.exports.keys():  # Enable expandable segments, merged into any preset allocator settings.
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
            if not declined:  # If the user disabled expandable_segments, keep their setting.
                have.update(_ta.parse_conf(stage[_ta.ENV]))
            res.exports[_ta.ENV] = _ta.without_split(_ta.format_conf(have), "openfold3_ob0-opt")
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
    if res.mode != "off":  # Reject preset kit variables that this mode neither sets nor allows.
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
                "this process is not a big/tp rank (OF3TP_RANK/OF3TP_WORLD not set). Run `openfold3_ob0_opt pred "
                f"--mode big --n_gpu P` (P in {'|'.join(LINE_PARAMS[('big', 'tp')].values)}), since big/tp cannot be "
                "enabled through environment variables or .pth"
            )
        else:
            try:
                check_tp_world(environ.get("OF3TP_WORLD"), environ)
            except ValueError as e:
                res.conflicts.append(str(e))
    return res


def describe_line(res: Resolution) -> str:
    """Format the resolution for the activation log line."""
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


def jit_cache_key(version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None) -> str:
    """Return the compiled-kernel cache key `torch<ver>-cu<cuda>-sm<cc>`, or `unknown`."""
    import sys
    from opt_core import jit_cache

    try:
        return jit_cache.key(version, cuda, cc)
    except jit_cache.StackKeyUnknown as e:
        sys.stderr.write(f"[openfold3_ob0-opt] could not determine the kernel cache key: {e}\n")
        return "unknown"
