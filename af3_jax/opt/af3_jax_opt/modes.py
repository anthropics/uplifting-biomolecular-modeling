"""Defines the kit's modes and resolves each to a script, launcher, flags and environment.

`big` saves memory on large inputs, or shards across `--n_gpu` GPUs.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence

MODES = ("off", "exact", "fast", "big")
DEFAULT_MODE = "fast"
STOCK_SCRIPT, FAST_SCRIPT = "run_alphafold.py", "run_alphafold_fast.py"
PATCHED_SCRIPT_RELPATH = os.path.join("patches", "patched_files", "run_alphafold.py")
ROWS_RELPATH = "rows.sh"
FPF_LAUNCHER = "run_alphafold_flashpairformer.py"
FPF_PACKAGE_INIT = os.path.join("af3_flashpairformer", "__init__.py")
LEVERS_LAUNCHER = "levers_launch.py"
FPF_TREE_LAUNCHER = "fpf_launch.py"
BIG_LAUNCHER = "big_launch.py"
OFF_ARG = "--off"
BIG = "big"
BIG_BASE = "fast"
BIG_DISENGAGED = {  # Fast-mode optimizations that `big` disables whenever it uses its memory optimizations.
    "FPF_TRIMUL": "replaced by TRIMUL_CHUNK",
    "FPF_HOIST": "uses more memory",
    "HOIST_LOGITS": "needs FPF_HOIST",
    "ATOM_COND_HOIST": "needs FPF_HOIST",
    "TRIMUL_CD": "replaced by TRIMUL_CHUNK",
}

BIG_SERVE_EDGE = 5120  # Largest padded token count at which `big` uses the fused pair kernels.
BIG_DISENGAGED_AT_EDGE = {  # Also disabled past BIG_SERVE_EDGE, at unknown size, or with --n_gpu > 1.
    "FPF_TRIATT": "only used on one GPU, up to 5120 tokens",
    "TTR": "only used on one GPU, up to 5120 tokens",
    "COND_SHARE": "only used on one GPU, up to 5120 tokens",
}
# Below this compute capability, `big` also disables the fused pair kernels when using its memory optimizations.
BIG_FUSED_CC_FLOOR = 9.0
BIG_DISENGAGED_BELOW_CC = {"FPF_TRIATT": "uses more memory on this GPU", "TTR": "uses more memory on this GPU"}
# Exact-mode optimizations that replace the fast ones `big` disables.
BIG_FALLBACK = {"GLUT": "FPF_TRIMUL", "ATTNCFG": "FPF_TRIATT"}
BIG_LINES = {BIG: BIG_BASE}
BIG_N_STAR = 1408  # With one GPU, `big` behaves like `fast` up to this padded token count.
BIG_N_STAR_BY_CARD_MIB = ((75_000, 1408), (0, 1408))
BIG_REGIONS = ("fast", "reach")
BIG_NOT_COMPOSED = {  # Memory optimizations that `big` leaves off.
    "SAMPLES_PER_PASS": "slower, and saved no memory at the sizes tested",
    "LOGITS_SHARD": "slower, and saved no memory at the sizes tested",
}
BIG_NGPU_LEVERS: List[str] = []
BIG_MEMORY_LEVERS_LABEL = "transition_shard,cond_shard,trimul_chunk"


def card_memory_mib() -> Optional[int]:
    """Return the first GPU's total memory in MiB, or None."""
    try:
        from .stack import gpu_info

        g = gpu_info()
    except Exception:  # noqa: BLE001
        return None
    return int(g["memory_mib"]) if g and g.get("memory_mib") else None


def card_compute_cap() -> Optional[float]:
    """Return the first GPU's compute capability, or None."""
    try:
        from .stack import gpu_info

        g = gpu_info()
    except Exception:  # noqa: BLE001
        return None
    return float(g["compute_cap"]) if g and g.get("compute_cap") else None


def n_star_for_card(memory_mib: Optional[int]) -> int:
    """Return the padded token count above which `big` uses its memory optimizations."""
    if memory_mib is None:
        return BIG_N_STAR
    for floor, n_star in BIG_N_STAR_BY_CARD_MIB:
        if int(memory_mib) >= floor:
            return n_star
    return BIG_N_STAR_BY_CARD_MIB[-1][1]


def big_region(
    n_est: Optional[int], n_gpu: int = 1, memory_mib: Optional[int] = -1, cc: Optional[float] = -1.0
) -> dict:
    """Decide whether `big` runs an input as `fast` or with memory optimizations."""
    mem = card_memory_mib() if memory_mib == -1 else memory_mib
    cc = (card_compute_cap() if memory_mib == -1 else None) if cc == -1.0 else cc
    n_star = int(n_star_for_card(mem))
    n_padded = None
    if n_est is not None:
        tile = kernel_tile()
        n_padded = -(-int(n_est) // tile) * tile
    base = {
        "n_est": None if n_est is None else int(n_est),
        "n_padded": n_padded,
        "n_star": n_star,
        "n_gpu": int(n_gpu),
        "card_mib": mem,
        "cc": cc,
    }
    if int(n_gpu) > 1:
        return {**base, "region": "reach", "rule": f"each prediction is split across GPUs (n_gpu={int(n_gpu)})"}
    if n_est is None:
        return {**base, "region": "reach", "rule": "the input size is unknown (you can give it with --n_est)"}
    if n_padded <= n_star:
        return {
            **base,
            "region": "fast",
            "rule": (
                f"the input is small (about {n_padded} tokens with padding, and memory saving starts above {n_star})"
            ),
        }
    return {
        **base,
        "region": "reach",
        "rule": f"the input is large (about {n_padded} tokens with padding, which is over {n_star})",
    }


def effective_mode(mode: str, region: Optional[str] = None) -> str:
    """Return the mode that actually runs, which may be `fast` for `big` on small inputs."""
    return BIG_LINES[BIG] if (mode == BIG and region == "fast") else mode


def region_note(reg: dict) -> str:
    """Return a message naming the optimizations that `big` left inactive, and why."""
    if reg["region"] == "fast":
        return (
            f"BIG NOTE region=fast n_est={reg['n_est']} n_star={reg['n_star']}: running like mode fast, because "
            f"{reg['rule']}. These memory optimizations are off: {BIG_MEMORY_LEVERS_LABEL}."
        )
    dis = big_disengaged(reg)
    off = ",".join(sorted(dis))
    kept = [lv for lv in ("FPF_TRIATT", "TTR") if lv not in dis]
    cc = reg.get("cc")
    card_rule = (
        f" FPF_TRIATT+TTR would use more memory on this GPU (cc={float(cc):.1f} < {BIG_FUSED_CC_FLOOR})."
        if (cc is not None and float(cc) < BIG_FUSED_CC_FLOOR and int(reg.get("n_gpu") or 1) == 1)
        else ""
    )
    return (
        f"BIG NOTE region=reach n_est={'unknown' if reg['n_est'] is None else reg['n_est']} n_star={reg['n_star']}: "
        f"saving GPU memory, because {reg['rule']}. These speedups are off: {off}."
        + (f" {'+'.join(kept)} are kept on." if kept else "")
        + card_rule
    )


BIG_UNSIZED = "mode big needs to know the input size. Pass --json_path, --input_dir or --n_est N"
N_EST_FLAG = "--n_est"


class BigUnsized(ValueError):
    """Raised when `--mode big` needs the input size but has no input or `--n_est`.

    `warm` needs the size to choose which compilation cache to build.
    """


def effective_line(
    mode: str,
    input_path: Optional[str] = None,
    n_est: Optional[int] = None,
    n_gpu=1,
    require_size: bool = False,
    record: Optional[dict] = None,
) -> dict:
    """Resolve the effective mode and cache directory suffix for a run."""
    if mode not in KIT_MODES:
        raise UnsupportedMode(f"unknown mode {mode!r}; modes are {' | '.join(MODES)}")
    if mode != BIG:
        return {
            "mode": mode,
            "mode_effective": mode,
            "region": None,
            "record": None,
            "cache_class": KIT_MODES[mode]["cache_class"],
        }
    try:
        from opt_core.mem.ngpu import check_n_gpu

        n_gpu = check_n_gpu(n_gpu)
    except ImportError:
        pass
    if record is not None:
        rec = dict(record)
    else:
        if n_est is not None:
            est = {"n_est": int(n_est), "files": 0, "per_file": {}, "unreadable": [], "given_by": N_EST_FLAG}
        elif input_path:
            from .inputs import token_estimate

            est = token_estimate(input_path)
        else:
            sized_otherwise = isinstance(n_gpu, int) and n_gpu > 1
            if require_size and not sized_otherwise:
                raise BigUnsized(BIG_UNSIZED)
            est = {"n_est": None, "files": 0, "per_file": {}, "unreadable": ["no input given"]}
        rec = {**big_region(est["n_est"], n_gpu), "estimate": est}
    region = rec["region"]
    if region not in BIG_REGIONS:
        raise ValueError(f"unknown region {region!r}; regions: {' | '.join(BIG_REGIONS)}")
    try:
        cache_class = cache_class_of(BIG, region=region)
    except UnsupportedMode as e:  # Don't raise here, since stack.activate reports the same error.
        cache_class, rec = None, {**rec, "cache_class_refused": str(e)}
    return {
        "mode": BIG,
        "mode_effective": effective_mode(BIG, region),
        "region": region,
        "record": rec,
        "cache_class": cache_class,
    }


ROW_NAMES = ("COMMON", "FAST")
KIT_MODES = {  # Per mode: script, optimizations, launcher, cache suffix and bundled kit dirs.
    "off": {"script": STOCK_SCRIPT, "levers": [], "launcher": None, "cache_class": "", "kits": ()},
    "exact": {
        "script": FAST_SCRIPT,
        "levers": ["FIX1", "GLUT", "ATTNCFG", "L1", "WRITER"],
        "launcher": "levers",
        "cache_class": "",
        "kits": ("fast_inference", "pallas"),
    },
    "fast": {
        "script": FAST_SCRIPT,
        "levers": [
            "FIX1", "FPF_TRIMUL", "FPF_TRIATT", "FPF_HOIST", "TTR", "DATTN", "TRIATT_XLA", "SAMPLER_BF16", "ATOM_ATTN",
            "TRIMUL_CD", "HOIST_LOGITS", "COND_SHARE", "ATOM_COND_HOIST", "LNP", "L1", "WRITER",
        ],
        "launcher": "fpf",
        "cache_class": "__fast",
        "kits": ("fast_inference", "fpf"),
    },
    "big": {
        "script": FAST_SCRIPT,
        "levers": ["TRANSITION_SHARD", "COND_SHARD", "TRIMUL_CHUNK"],
        "launcher": "big",
        "cache_class": "__big",
        "kits": ("fast_inference", "pallas", "fpf"),
    },
}


def big_disengaged(size: Optional[dict] = None) -> Dict[str, str]:
    """Return the fast-mode optimizations that `big` disables for an input, with reasons."""
    rec = size or {}
    n_padded, n_gpu = rec.get("n_padded"), int(rec.get("n_gpu") or 1)
    out = dict(BIG_DISENGAGED)
    why = (
        "n_gpu=%d > 1" % n_gpu
        if n_gpu > 1
        else "unknown input size"
        if n_padded is None
        else "n_padded=%d > %d" % (int(n_padded), BIG_SERVE_EDGE)
        if int(n_padded) > BIG_SERVE_EDGE
        else None
    )
    if why:
        out.update({lv: f"{words} [{why}]" for lv, words in BIG_DISENGAGED_AT_EDGE.items()})
    cc = rec.get("cc")
    if cc is not None and float(cc) < BIG_FUSED_CC_FLOOR:
        out.update(
            {
                lv: f"{words} [cc={float(cc):.1f} < {BIG_FUSED_CC_FLOOR}]"
                for lv, words in BIG_DISENGAGED_BELOW_CC.items()
                if lv not in out
            }
        )
    return out


def base_levers_of(line: str = BIG, disengaged: Optional[Dict[str, str]] = None) -> List[str]:
    dis = big_disengaged(None) if disengaged is None else disengaged
    base = [lv for lv in KIT_MODES[BIG_LINES[line]]["levers"] if lv not in ROW_LEVER_FLAGS]
    return [lv for lv in base if lv not in dis] + [fb for fb, vacated_by in BIG_FALLBACK.items() if vacated_by in dis]


def levers_of(mode: str, disengaged: Optional[Dict[str, str]] = None) -> List[str]:
    if mode != BIG:
        return list(KIT_MODES[mode]["levers"])
    from . import big as _b

    why = _b.gate()
    if why:
        raise UnsupportedMode(why)
    rows = [lv for lv in KIT_MODES[BIG_LINES[BIG]]["levers"] if lv in ROW_LEVER_FLAGS]
    return (
        base_levers_of(BIG, disengaged)
        + [lv.upper() for lv in _b.selection()["levers"] if lv.upper() not in BIG_NOT_COMPOSED]
        + rows
    )


PALLAS_LEVER_VARS = {"GLUT": "AF3P_GLU_T", "ATTNCFG": "AF3P_ATTN_CFG"}
FPF_KERNEL_VAR, FPF_HOIST_VAR, FPF_HOIST_OFF = "AF3_FLASHPAIRFORMER", "AF3_DIFFUSION_HOIST", "0"


def lever_switch_vars() -> Dict[str, str]:
    return {**PALLAS_LEVER_VARS, **{lv: next(iter(env)) for lv, env in TREE_LEVER_ENV.items()}}


def fpf_kernel_switch(levers: Sequence[str]) -> str:
    t, a = "FPF_TRIMUL" in levers, "FPF_TRIATT" in levers
    return "both" if (t and a) else "trimul" if t else "triatt" if a else "off"


def with_levers_off(res: dict, names: Sequence[str], n_gpu: int = 1) -> dict:
    """Remove the named optimizations from a resolved configuration."""
    from . import ablation as _abl

    names = _abl.validate(res["mode"], list(names), res.get("levers") or [], n_gpu=n_gpu)
    if not names:
        return res
    out = dict(res)
    gone = set(names)
    levers = [l for l in res["levers"] if l not in gone]
    env = dict(res.get("env") or {})
    switch = lever_switch_vars()
    for l in names:
        if l in switch:
            env.pop(switch[l], None)
    if gone & set(SERVED_KERNELS.values()):
        env[FPF_KERNEL_VAR] = fpf_kernel_switch(levers)
    if "FPF_HOIST" in gone:
        env[FPF_HOIST_VAR] = FPF_HOIST_OFF
    row_gone = [l for l in names if l in ROW_LEVER_FLAGS]
    flags = list(res.get("flags") or [])
    if row_gone:
        drop = {f for l in row_gone for f in ROW_LEVER_FLAGS[l]}
        flags = [t for t in flags if t.split("=", 1)[0] not in drop]
        out["row_levers"] = [l for l in res.get("row_levers") or [] if l not in gone]
        if not out["row_levers"]:
            out["row"] = ""
    mem_gone = [l.lower() for l in names if l in KIT_MODES[BIG]["levers"]]
    launcher = list(res.get("launcher") or [])
    if mem_gone and launcher:
        if OFF_ARG in launcher:
            i = launcher.index(OFF_ARG)
            launcher[i + 1] = ",".join(launcher[i + 1].split(",") + mem_gone)
        else:
            launcher += [OFF_ARG, ",".join(mem_gone)]
    out.update(levers=levers, env=env, flags=flags, launcher=launcher or res.get("launcher"), ablated=list(names))
    return out


def ablated_per_lever(names: Sequence[str]) -> dict:
    from . import ablation as _abl, registry

    return {
        l: {"name": (registry.LEVERS.get(l) or {}).get("strategy") or l, "state": "off", "reason": _abl.REASON}
        for l in names
    }


def cache_class_of(mode: str, region: Optional[str] = None) -> str:
    mode = effective_mode(mode, region)
    if mode != BIG:
        return KIT_MODES[mode]["cache_class"]
    from . import big as _b

    why = _b.gate()
    if why:
        raise UnsupportedMode(why)
    return KIT_MODES[mode]["cache_class"] + _b.cache_suffix()


KIT_ROW = "FAST"
ROW_LEVER_FLAGS = {
    "L1": ("--featurisation_workers", "--featurisation_prefetch"),
    "WRITER": ("--output_writer",),
}


def exact_only_flags(kit: Optional[str] = None) -> List[str]:
    """Return the flag names in the FAST line of rows.sh, which mode `off` rejects."""
    return sorted({t.split("=", 1)[0] for t in split_row(kit_rows(kit)["FAST"]) if t.startswith("--")})


COMPOSED_KEYS = ("--cache_dir", "--input_dir", "--json_path", "--output_dir")
_ROW_RX = re.compile(r'^(COMMON|FAST)="(.*)"\s*$')
# Pallas settings meant to match upstream bitwise. AF3P_ATTN_CFG is block_q,block_k,num_warps,num_stages.
PALLAS_LEVERS = {"AF3P_GLU_T": "1", "AF3P_ATTN_CFG": "64,64,4,3"}
_FPF_MODE_RX = re.compile(r'_os\.environ\.get\("(AF3_FLASHPAIRFORMER)",\s*"(\w+)"\)')
_FPF_HOIST_RX = re.compile(r'_os\.environ\.get\("(AF3_DIFFUSION_HOIST)",\s*"\w+"\)[^\n]*\bin \(([^)]*)\)')


from opt_core.modes import UnsupportedMode  # noqa: E402


def kit_rows(kit: Optional[str] = None) -> Dict[str, str]:
    """Read the COMMON and FAST flag strings from the kit's rows.sh, unexpanded."""
    from .stack import kit_home

    path = os.path.join(kit or kit_home(), ROWS_RELPATH)
    rows: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            m = _ROW_RX.match(ln)
            if m and m.group(1) not in rows:
                rows[m.group(1)] = m.group(2)
    missing = [r for r in ROW_NAMES if r not in rows]
    if missing:
        raise RuntimeError(f"{path}: can't find the definitions of {missing}. Restore this file")
    return rows


def common_flags(kit: Optional[str] = None) -> List[str]:
    """Return the COMMON flags, minus `$` variables and flags the CLI sets itself."""
    return [
        t for t in kit_rows(kit)["COMMON"].split() if not t.startswith("$") and t.split("=", 1)[0] not in COMPOSED_KEYS
    ]


def pallas_levers() -> Dict[str, str]:
    """Return a copy of the Pallas settings used by `exact`."""
    return dict(PALLAS_LEVERS)


def fpf_env(kit: Optional[str] = None) -> Dict[str, str]:
    """Return the environment variables that enable FlashPairformer, parsed from its source."""
    from .stack import kit_home

    path = os.path.join(kit or kit_home("fpf"), FPF_PACKAGE_INIT)
    with open(path, encoding="utf-8") as f:
        src = f.read()
    m1, m2 = _FPF_MODE_RX.search(src), _FPF_HOIST_RX.search(src)
    if not m1 or not m2:
        raise RuntimeError(
            f"{path}: can't find the settings AF3_FLASHPAIRFORMER and AF3_DIFFUSION_HOIST. Restore this file"
        )
    on_values = [v.strip().strip('"') for v in m2.group(2).split(",")]
    return {m1.group(1): m1.group(2), m2.group(1): on_values[0]}


def split_row(row: str, cache_dir: Optional[str] = None) -> List[str]:
    """Split a flag string into argv tokens, substituting `$CACHE` if given."""
    if cache_dir is not None:
        row = row.replace("$CACHE", cache_dir)
    return row.split()


def launcher(kind: Optional[str]) -> List[str]:
    """Return the argv prefix that runs the script for a launcher kind."""
    from .stack import kit_home, opt_home

    if kind is None:
        return []
    if kind == "levers":
        return [os.path.join(opt_home(), "af3_jax_opt", LEVERS_LAUNCHER), os.path.join(kit_home("pallas"), "patches")]
    if kind == "fpf":
        return [os.path.join(opt_home(), "af3_jax_opt", FPF_TREE_LAUNCHER), os.path.join(kit_home("fpf"), FPF_LAUNCHER)]
    if kind == "big":
        from .stack import core_dir

        return [
            os.path.join(opt_home(), "af3_jax_opt", BIG_LAUNCHER),
            core_dir(),
            os.path.join(kit_home("pallas"), "patches"),
            os.path.join(kit_home("fpf"), FPF_LAUNCHER),
            "--line",
            BIG,
            "--base",
            BIG_LINES[BIG],
            OFF_ARG,
            ",".join(lv.lower() for lv in BIG_NOT_COMPOSED),
        ]
    raise UnsupportedMode(f"unknown launcher kind {kind!r}")


# Environment variables for in-process optimizations, listed in install order.
TREE_LEVER_ENV = {
    "COND_SHARE": {"AF3_JAX_COND_SHARE": "1"},
    "ATOM_COND_HOIST": {"AF3_JAX_ATOM_COND_HOIST": "1"},
    "DATTN": {"AF3_JAX_DATTN": "1"},
    "TTR": {"AF3_JAX_TTR": "fast"},
    "TRIATT_XLA": {"AF3_JAX_TRIATT_XLA": "fast"},
    "SAMPLER_BF16": {"AF3_JAX_SAMPLER_BF16": "1"},
    "ATOM_ATTN": {"AF3_JAX_ATOM_ATTN": "1"},
    "TRIMUL_CD": {"AF3_JAX_TRIMUL_CD": "fast"},
    "LNP": {"AF3_JAX_LNP": "fast"},
    "HOIST_LOGITS": {"AF3_JAX_HOIST_LOGITS": "1"},
}
# Environment variables that tell opt_core which mode's kernels to use.
TIER_WORD_SWITCHES = {
    "DATTN": "AF3_JAX_DATTN",
    "TTR": "AF3_JAX_TTR",
    "TRIATT_XLA": "AF3_JAX_TRIATT_XLA",
    "TRIMUL_CD": "AF3_JAX_TRIMUL_CD",
    "LNP": "AF3_JAX_LNP",
}
INPROCESS_MODULES = {
    "DATTN": "inprocess/dattn.py",
    "TTR": "inprocess/ttr.py",
    "TRIATT_XLA": "inprocess/triatt_xla.py",
    "SAMPLER_BF16": "inprocess/sampler_bf16.py",
    "ATOM_ATTN": "inprocess/atom_attn.py",
    "TRIMUL_CD": "inprocess/trimul_cd.py",
    "LNP": "inprocess/lnp.py",
    "HOIST_LOGITS": "inprocess/hoist_logits.py",
    "COND_SHARE": "inprocess/cond_share.py",
    "ATOM_COND_HOIST": "inprocess/atom_cond_hoist.py",
    **{lv: "big_levers.py" for lv in list(KIT_MODES[BIG]["levers"]) + list(BIG_NOT_COMPOSED) + BIG_NGPU_LEVERS},
}
GRAPH_KINDS = ("kernel", "schedule")


def mode_env(mode: str) -> Dict[str, str]:
    """Return the Pallas and FlashPairformer variables that a mode sets."""
    if mode == "exact":
        return pallas_levers()
    if mode == "fast":
        return fpf_env()
    if mode == BIG:  # Input size is unknown here, so use the conservative set of optimizations.
        return big_env(levers_of(BIG))
    return {}


def big_env(levers: Sequence[str]) -> Dict[str, str]:
    env = dict(fpf_env())
    env[FPF_KERNEL_VAR] = fpf_kernel_switch(levers)
    env[FPF_HOIST_VAR] = "1" if "FPF_HOIST" in levers else FPF_HOIST_OFF
    pal = pallas_levers()
    for lv, var in PALLAS_LEVER_VARS.items():
        if lv not in levers:
            pal.pop(var, None)
    env.update(pal)
    return env


def fpf_env_disengaged() -> Dict[str, str]:
    """Return the environment variables that disable FlashPairformer."""
    return {k: ("off" if k == "AF3_FLASHPAIRFORMER" else "0") for k in fpf_env()}


def tier_word_env(mode: str, levers: Sequence[str], env: Dict[str, str]) -> Dict[str, str]:
    """Return a copy of `env` that selects opt_core's `big` kernels when `mode` is `big`."""
    out = dict(env)
    if mode != BIG:
        return out
    for lever, var in TIER_WORD_SWITCHES.items():
        if lever in levers and var in out:
            out[var] = BIG
    return out


def lever_env(mode: str, levers: Sequence[str]) -> Dict[str, str]:
    """Return the model-process environment variables for a mode and its optimizations."""
    env = dict(big_env(levers) if mode == BIG else mode_env(mode))
    for lever in levers:
        env.update(TREE_LEVER_ENV.get(lever, {}))
    return tier_word_env(mode, levers, env)


TIER_WORD = {"fast": "fast", BIG: "big"}
TIER_WORD_VARS = tuple(TIER_WORD_SWITCHES.values())


def with_tier_word(env: Dict[str, str], mode: str) -> Dict[str, str]:
    if mode != BIG:
        return dict(env)
    return {k: (BIG if k in TIER_WORD_VARS else v) for k, v in env.items()}


def row_lever_flags(levers: List[str], cache_dir: Optional[str] = None, kit: Optional[str] = None) -> List[str]:
    """Return the FAST flags in rows.sh that enable the given optimizations.

    Raises if rows.sh and ROW_LEVER_FLAGS disagree.
    """
    row = split_row(kit_rows(kit)[KIT_ROW], cache_dir)
    owner = {flag: lever for lever, flags in ROW_LEVER_FLAGS.items() for flag in flags}
    unowned = [t for t in row if t.startswith("--") and t.split("=", 1)[0] not in owner]
    if unowned:
        raise RuntimeError(f"{KIT_ROW} in rows.sh contains unknown flags: {unowned}")
    wanted = [l for l in levers if l in ROW_LEVER_FLAGS]
    for lever in wanted:
        if not any(t.split("=", 1)[0] in ROW_LEVER_FLAGS[lever] for t in row):
            raise RuntimeError(f"{KIT_ROW} in rows.sh is missing the flags for {lever}: {ROW_LEVER_FLAGS[lever]}")
    return [t for t in row if t.startswith("--") and owner[t.split("=", 1)[0]] in wanted]


# Every mode, `off` included, pads to kernel-tile multiples so outputs are comparable.
PAD_POLICY = {"off": "kernel_tile", "exact": "kernel_tile", "fast": "kernel_tile", BIG: "kernel_tile"}
# `af3_buckets_served` drops upstream buckets that are not tile multiples.
PAD_POLICIES = ("af3_buckets", "af3_buckets_served", "kernel_tile")


def kernel_tile() -> int:
    """Return opt_core's kernel tile, the padding multiple the fused kernels support."""
    from opt_core.shape_policy import KERNEL_TILE

    return int(KERNEL_TILE)


def pad_buckets(policy: str, tree: Optional[str] = None) -> List[int]:
    """Return the `--buckets` list for a padding policy, or [] for upstream's default.

    Upstream draws diffusion noise at the padded shape, so nondefault padding changes the samples.
    """
    if policy not in PAD_POLICIES:
        raise ValueError(f"unknown padding policy {policy!r}; policies: {' | '.join(PAD_POLICIES)}")
    if policy == "af3_buckets":
        return []
    from . import settings as _settings

    tile, stock = kernel_tile(), _settings.upstream_buckets(tree)
    if max(stock) < tile:
        raise RuntimeError(
            f"the largest default bucket in run_alphafold.py is {max(stock)}, but it must be at least {tile}"
        )
    if policy == "af3_buckets_served":
        return [b for b in stock if b % tile == 0]
    return list(range(tile, max(stock) + 1, tile))


def pad_flags(mode: str, tree: Optional[str] = None) -> List[str]:
    """Return the `--buckets` flag for the mode's padding policy, if any."""
    kept = pad_buckets(PAD_POLICY[mode], tree)
    if not kept:
        return []
    from . import settings as _settings

    return [f"--{_settings.BUCKETS_FLAG_NAME}={','.join(str(b) for b in kept)}"]


def resolve(
    mode: str,
    cache_dir: Optional[str] = None,
    kit: Optional[str] = None,
    region: Optional[str] = None,
    size: Optional[dict] = None,
) -> dict:
    """Resolve a mode into its script, flags, optimizations, launcher and environment.

    `size` is big_region's record, or None if unknown.
    """
    if mode not in KIT_MODES:
        raise UnsupportedMode(f"unknown mode {mode!r}; modes are {' | '.join(MODES)}")
    if mode == BIG and region == "fast":
        out = resolve(effective_mode(mode, region), cache_dir, kit)
        return {**out, "mode": BIG, "base": BIG_LINES[BIG], "disengaged": {}, "region": "fast"}
    if region not in (None, "reach") and mode == BIG:
        raise ValueError(f"unknown region {region!r}; regions: {' | '.join(BIG_REGIONS)}")
    spec = KIT_MODES[mode]
    dis = big_disengaged(size) if mode == BIG else {}
    comp = levers_of(mode, dis if mode == BIG else None)
    levers = [l for l in comp if l not in ROW_LEVER_FLAGS] + [l for l in comp if l in ROW_LEVER_FLAGS]
    row_levers = [l for l in levers if l in ROW_LEVER_FLAGS]
    return {
        "mode": mode,
        "script": spec["script"],
        "row": kit_rows(kit)[KIT_ROW] if row_levers else "",
        "row_levers": row_levers,
        "flags": (row_lever_flags(levers, cache_dir, kit) if row_levers else []) + pad_flags(mode),
        "levers": levers,
        "launcher": launcher(spec["launcher"]),
        "env": lever_env(mode, levers),
        "cache_class": cache_class_of(mode),
        "base": BIG_LINES[BIG] if mode == BIG else None,
        "disengaged": dis,
        "region": ("reach" if mode == BIG else None),
    }


def exact_only(argv: List[str]) -> List[str]:
    """Return the optimization flags in argv that mode `off` rejects."""
    names = set(exact_only_flags())
    return [a for a in argv if a.split("=", 1)[0] in names]


# Status lines from the launchers and optimizations, parsed to confirm what ran.
LEVERS_LINE_RX = re.compile(r"\[af3-jax-opt\] LEVERS active=(\S+)")
FPF_LINE_RX = re.compile(r"af3_flashpairformer: mode=(\w+) \(TriangleMultiplication=(\w+), GridSelfAttention=(\w+)\)")
SERVED_LINE_RX = re.compile(
    r"\[af3-jax-opt\] SERVED trimul fused=(\d+) fallback=(\d+) triatt fused=(\d+) fallback=(\d+) fallback_shapes=(\S+)(?: hoist=([\w:.]+))?(?: tiles=(\S+) cc=(\S+))?(?: dattn=(\w+) dattn_sites=(\S+))?(?: ttr=(\w+) ttr_routed=(\d+) ttr_fallback=(\S+))?(?: sbf16=(\w+) sbf16_sites=(\S+))?(?: txla=(\w+) txla_rows=(\S+) txla_aside=(\S+))?(?: atomattn=(\w+) atomattn_sites=(\S+) atomattn_fallback=(\S+))?(?: hlog=(\w+) hlog_dtype=(\S+))?(?: cshare=(\w+))?(?: achoist=(\w+) achoist_sites=(\S+) achoist_aside=(\S+))?(?: tcd=(\w+) tcd_rows=(\S+) tcd_aside=(\S+)(?: tcd_word=(\S+) tcd_uncovered=(\S+))?)?(?: held=(\S+))?"
)
SERVED_KERNELS = {"trimul": "FPF_TRIMUL", "triatt": "FPF_TRIATT"}
LNP_LINE_RX = re.compile(
    r"\[af3-jax-opt\] LNP served=(\w+) word=(\S+) rows=(\S+) units=(\S+) routed=(\S+) aside=(\S+) uncovered=(\S+)"
)
ROW_LEVER_RX = {
    "L1": re.compile(r"Featurisation prefetch enabled: (\d+) worker"),
    "WRITER": re.compile(r"Output writer enabled: (result extraction)"),
}
TEMPLATES_LINE_RX = re.compile(
    r"\[af3-jax-opt\] TEMPLATES (guard=(?P<guard>\S+)|chain=(?P<chain>\S+) declared=(?P<cdecl>\d+) kept=(?P<ckept>\d+) real=(?P<creal>\d+)/(?P<cmax>\d+) dropped=(?P<dropped>\S+)"
    r"|census declared=(?P<decl>\d+) kept=(?P<kept>\d+) real=(?P<real>\d+) chains_templated=(?P<ct>\d+) chains_all_dummy=(?P<cz>\d+)(?: form=(?P<form>row_born))? verdict=(?P<verdict>\w+))"
)
BIG_LINE_RX = re.compile(r"\[af3-jax-opt\] (ACTIVE mode=big:|BIG )")
from .inprocess import dattn as _dattn_lines  # noqa: E402

DATTN_LINE_RX = _dattn_lines.LINE_RX
EVIDENCE_RXS = (
    LEVERS_LINE_RX,
    FPF_LINE_RX,
    SERVED_LINE_RX,
    LNP_LINE_RX,
    TEMPLATES_LINE_RX,
    BIG_LINE_RX,
    DATTN_LINE_RX,
) + tuple(ROW_LEVER_RX.values())


def templates_census(lines: List[str], declared_in_input: int, mode: str) -> dict:
    """Summarize template usage from the TEMPLATES log lines."""
    guard, censuses, chains = "absent", [], []
    for ln in lines:
        m = TEMPLATES_LINE_RX.search(ln)
        if not m:
            continue
        if m.group("guard"):
            guard = m.group("guard")
        elif m.group("chain"):
            chains.append(
                {
                    "chain": m.group("chain"),
                    "declared": int(m.group("cdecl")),
                    "kept": int(m.group("ckept")),
                    "real": int(m.group("creal")),
                    "max_templates": int(m.group("cmax")),
                    "dropped": [] if m.group("dropped") == "none" else m.group("dropped").split(","),
                }
            )
        elif m.group("verdict"):
            censuses.append(
                {
                    "declared": int(m.group("decl")),
                    "kept": int(m.group("kept")),
                    "real": int(m.group("real")),
                    "chains_templated": int(m.group("ct")),
                    "chains_all_dummy": int(m.group("cz")),
                    "form": m.group("form"),
                    "verdict": m.group("verdict"),
                }
            )
    declared, real = sum(c["declared"] for c in censuses), sum(c["real"] for c in censuses)
    if mode == "off":
        verdict = "uncensused" if declared_in_input else "untemplated"
    elif any(c["verdict"] == "all_dummy" for c in censuses):
        verdict = "all_dummy"
    elif declared_in_input and not censuses:
        verdict = "census_missing"
    elif not declared_in_input and not declared:
        verdict = "untemplated"
    else:
        verdict = "ok"
    token = {
        "untemplated": "none",
        "uncensused": f"uncensused:{declared_in_input}",
        "census_missing": f"census_missing:{declared_in_input}",
        "all_dummy": f"all_dummy:{real}/{declared or declared_in_input}",
        "ok": f"{real}/{declared}",
    }[verdict]
    return {
        "guard": guard,
        "censuses": censuses,
        "chains": chains,
        "declared_in_input": int(declared_in_input),
        "declared": declared,
        "real": real,
        "verdict": verdict,
        "token": token,
    }


REFUSAL_RX = re.compile(r"^\[af3-jax-opt\] NOT ACTIVE: (FPF_TRI(?:MUL|ATT)=\S.*)$")


def only_lost_speed(evidence: dict) -> bool:
    """Return whether the failure was missing optimizations, not a wrong kernel or GPU layout."""
    return not re.search("should be disabled|but expected|n_gpu_mismatch|ROWPAIR(?! per-shard)", evidence["reason"])


def cannot_start(lines: List[str]) -> Optional[str]:
    """Return why FlashPairformer can't run on this GPU, or None.

    Returns None if it can, or if upstream wouldn't run on this GPU by default.
    """
    reason = refusal_reason(lines)
    return reason.partition(". Use ")[0] if reason and not re.search(r"cc(unknown|[1-7]\.?\d\()", reason) else None


def refusal_reason(lines: List[str]) -> Optional[str]:
    """Return the logged reason a FlashPairformer kernel cannot run, or None."""
    for ln in lines:
        mm = REFUSAL_RX.search(ln.strip())
        if mm:
            return mm.group(1)
    return None


def is_evidence_line(ln: str) -> bool:
    """Return whether a log line reports optimization status."""
    return any(rx.search(ln) for rx in EVIDENCE_RXS) or bool(REFUSAL_RX.search(ln.strip()))


def _row_lever_evidence(levers: List[str], lines: List[str]) -> dict:
    short, reported = [], []
    for lever in (l for l in levers if l in ROW_LEVER_RX):
        hits = [ln.strip() for ln in lines if ROW_LEVER_RX[lever].search(ln)]
        reported += hits[:1]
        if not hits:
            short.append(f"{lever} printed no '{ROW_LEVER_RX[lever].pattern.split('(')[0].strip()}' line")
    return {"short": short, "reported": reported}


def lnp_evidence(lines: List[str]) -> dict:
    """Parse the last LNP summary line, with defaults if none was printed."""
    ms = [m for ln in lines for m in [LNP_LINE_RX.search(ln)] if m]
    if not ms:
        return {
            "lnp": "absent",
            "lnp_word": "none",
            "lnp_rows": "none",
            "lnp_units": "none",
            "lnp_routed": "none",
            "lnp_aside": "none",
            "lnp_uncovered": "none",
        }
    m = ms[-1]
    return {
        "lnp": m.group(1),
        "lnp_word": m.group(2),
        "lnp_rows": m.group(3),
        "lnp_units": m.group(4),
        "lnp_routed": m.group(5),
        "lnp_aside": m.group(6),
        "lnp_uncovered": m.group(7),
    }


def per_lever(mode: str, levers: List[str], ev: dict, lines: List[str]) -> dict:
    """Return each optimization's name, state and reason, parsed from the process log."""
    from . import registry

    spec, out = KIT_MODES[mode], {}
    lv = [m.group(1) for ln in lines for m in [LEVERS_LINE_RX.search(ln)] if m]
    active = ([] if lv[-1] == "none" else lv[-1].split("+")) if lv else []
    served, hoist = ev.get("served") or {}, str(ev.get("hoist", "absent"))
    for lever in levers:
        name = (registry.LEVERS.get(lever) or {}).get("strategy") or lever
        st, reason, evidence, fields = "skipped", None, None, {}
        if lever == "FIX1":
            st, evidence = ("on", "in-script") if spec["script"] == FAST_SCRIPT else ("skipped", None)
            reason = None if st == "on" else "the original script doesn't include FIX1"
        elif lever in ("GLUT", "ATTNCFG"):
            st = "on" if f"L-{lever}" in active else "skipped"
            evidence, reason = (
                (f"LEVERS active={'+'.join(active) or 'none'}", None)
                if st == "on"
                else (None, f"not on the LEVERS line (active={'+'.join(active) or 'none'})")
            )
        elif lever in SERVED_KERNELS.values():
            c = served.get(lever)
            if c:
                fields = {"served": c["fused"], "fallback": c["fallback"]}
            if lever in (ev.get("held") or {}):
                reason = ev["held"][lever]
            elif c and c["fused"] and not c["fallback"]:
                st = "on"
            else:
                reason = "no SERVED line" if not c else f"fused={c['fused']} fallback={c['fallback']}"
        elif lever == "FPF_HOIST":
            if hoist.isdigit() and int(hoist) > 0:
                st, evidence = "on", f"hoist={hoist}"
            else:
                reason = f"hoist={hoist}"
        elif lever == "ATOM_ATTN":
            aa = str(ev.get("atomattn", "absent"))
            if aa.isdigit() and int(aa) > 0 and ev.get("atomattn_fallback", "none") == "none":
                st, evidence = "on", f"atomattn={aa} sites={ev.get('atomattn_sites', 'none')}"
            else:
                reason = f"atomattn={aa} fallback={ev.get('atomattn_fallback', 'none')}"
        elif lever == "SAMPLER_BF16":
            sbf16 = str(ev.get("sbf16", "absent"))
            if sbf16.isdigit() and int(sbf16) > 0:
                st, evidence = "on", f"sbf16={sbf16} sites={ev.get('sbf16_sites', 'none')}"
            else:
                reason = f"sbf16={sbf16}"
        elif lever == "TRIATT_XLA":
            txla = str(ev.get("txla", "absent"))
            if txla.isdigit() and int(txla) > 0:
                st, evidence = (
                    "on",
                    f"txla={txla} rows={ev.get('txla_rows', 'none')} aside={ev.get('txla_aside', 'none')}",
                )
            else:
                reason = f"txla={txla} aside={ev.get('txla_aside', 'none')}"
        elif lever == "TRIMUL_CD":
            tcd = str(ev.get("tcd", "absent"))
            if tcd.isdigit() and int(tcd) > 0:
                st, evidence = (
                    "on",
                    (
                        f"tcd={tcd} word={ev.get('tcd_word', 'none')} rows={ev.get('tcd_rows', 'none')} "
                        f"aside={ev.get('tcd_aside', 'none')} uncovered={ev.get('tcd_uncovered', 'none')}"
                    ),
                )
            else:
                reason = f"tcd={tcd} aside={ev.get('tcd_aside', 'none')}"
        elif lever == "LNP":
            lnp = str(ev.get("lnp", "absent"))
            if lnp.isdigit() and int(lnp) > 0 and ev.get("lnp_aside", "none") == "none":
                st, evidence = (
                    "on",
                    (
                        f"lnp={lnp} word={ev.get('lnp_word', 'none')} rows={ev.get('lnp_rows', 'none')} "
                        f"units={ev.get('lnp_units', 'none')} routed={ev.get('lnp_routed', 'none')} "
                        f"uncovered={ev.get('lnp_uncovered', 'none')}"
                    ),
                )
            else:
                reason = f"lnp={lnp} aside={ev.get('lnp_aside', 'none')}"
        elif lever == "HOIST_LOGITS":
            hlog = str(ev.get("hlog", "absent"))
            if hlog.isdigit() and int(hlog) > 0:
                st, evidence = "on", f"hlog={hlog} dtype={ev.get('hlog_dtype', 'none')}"
            elif hlog == "skipped":
                st, reason = "skipped", f"needs FPF_HOIST, which didn't run ({ev.get('hlog_dtype', 'none')})"
            else:
                reason = f"hlog={hlog}"
        elif lever == "COND_SHARE":
            cs = str(ev.get("cshare", "absent"))
            if cs.isdigit() and int(cs) > 0:
                st, evidence = "on", f"cshare={cs}"
            else:
                reason = f"cshare={cs}"
        elif lever == "ATOM_COND_HOIST":
            ach = str(ev.get("achoist", "absent"))
            if ach.isdigit() and int(ach) > 0 and ev.get("achoist_aside", "none") == "none":
                st, evidence = "on", f"achoist={ach} sites={ev.get('achoist_sites', 'none')}"
            elif ach == "skipped":
                st, reason = "skipped", "needs FPF_HOIST, which didn't run"
            else:
                reason = f"achoist={ach} aside={ev.get('achoist_aside', 'none')}"
        elif lever == "TTR":
            ttr = str(ev.get("ttr", "absent"))
            if ttr.isdigit() and int(ttr) > 0 and ev.get("ttr_fallback", "none") == "none":
                st, evidence = "on", f"ttr={ttr} routed={ev.get('ttr_routed', '0')}"
            else:
                reason = f"ttr={ttr} fallback={ev.get('ttr_fallback', 'none')}"
        elif lever == "DATTN":
            dattn = str(ev.get("dattn", "absent"))
            _dattn = _dattn_lines
            cen = _dattn.scan(lines)
            cwords = (
                (
                    f" word={cen['word']} rows={_dattn._fmt(cen['rows'])} aside={_dattn._fmt(cen['aside'])} "
                    f"uncovered={_dattn._fmt(cen['uncovered'])}"
                )
                if cen
                else ""
            )
            if dattn.isdigit() and int(dattn) > 0:
                st, evidence = "on", f"dattn={dattn} sites={ev.get('dattn_sites', 'none')}{cwords}"
            else:
                reason = f"dattn={dattn}{cwords}"
        elif lever in KIT_MODES[BIG]["levers"] or lever in BIG_NGPU_LEVERS:
            b = ev.get("big") or {}
            act, cen = b.get("active") or {}, b.get("census") or {}
            lv_ = lever.lower()
            traced = (cen.get("traced") or {}).get(lv_)
            if (
                lv_ in (act.get("levers") or ())
                and lv_ not in (cen.get("refused") or ())
                and (not cen or lv_ in (cen.get("applied") or ()))
            ):
                if cen and cen.get("verdict") == "ok":
                    st, evidence = "on", f"applied traced={traced}" if traced is not None else "applied"
                else:
                    reason = "no BIG census line at exit" if not cen else f"census verdict={cen.get('verdict')}"
            else:
                reason = (
                    "not on the big ACTIVE line"
                    if not act
                    else (f"refused ({act.get('refused')})" if lv_ in str(act.get("refused")) else "not applied")
                )
        elif lever in ROW_LEVER_RX:
            hits = [ln.strip() for ln in lines if ROW_LEVER_RX[lever].search(ln)]
            if hits:
                st, evidence = "on", "line"
            else:
                reason = "no line"
        elif lever == ROWPAIR:
            rp = ev.get("rowpair") or {}
            if rp.get("ok"):
                st, evidence = (
                    "on",
                    f"installed n_gpu={rp['installed']} {rp.get('installed_fields') or ''}".strip()
                    + (f" notes={len(rp['notes'])}" if rp.get("notes") else ""),
                )
            else:
                reason = rp.get("reason") or "no ROWPAIR line"
        else:
            reason = "no evidence rule for this lever"
        out[lever] = {
            "name": name,
            "state": st,
            "reason": reason,
            "evidence": evidence,
            **({"fields": fields} if fields else {}),
        }
    return out


def _lever_evidence(mode: str, lines: List[str], levers: List[str], n_gpu: int = 1) -> dict:
    """Check that a mode's model process printed the expected optimization status."""
    spec = KIT_MODES[mode]
    if spec["launcher"] == "big":
        from . import big as _b

        memory = set(KIT_MODES[BIG]["levers"]) | (set(BIG_NGPU_LEVERS) if int(n_gpu) > 1 else set())
        own = _b.lever_evidence(lines, expected=[l for l in levers if l in memory])
        base = _lever_evidence("exact", lines, [l for l in levers if l not in memory])
        served = [m for ln in lines for m in [SERVED_LINE_RX.search(ln)] if m]
        fused = (
            [
                f"{SERVED_KERNELS[k]} served fused={n}"
                for k, n in (("trimul", served[-1].group(1)), ("triatt", served[-1].group(3)))
                if int(n) and SERVED_KERNELS[k] not in levers
            ]
            if served
            else []
        )
        if fused:
            base = {
                **base,
                "ok": False,
                "reported": base["reported"] + [served[-1].group(0)],
                "reason": "; ".join(
                    x
                    for x in ([base["reason"]] if base["reason"] else [])
                    + [f"kernels ran that should be disabled: {', '.join(fused)}"]
                ),
            }
        extra = {}
        soft: List[str] = []
        if "FPF_TRIATT" in levers:
            tf, tb = (int(served[-1].group(3)), int(served[-1].group(4))) if served else (0, 0)
            extra = {**extra, "served": {"FPF_TRIATT": {"fused": tf, "fallback": tb}}}
            if not tf and not tb:
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"FPF_TRIATT not served: fused={tf} fallback={tb}"]
                    ),
                }
            elif tb:
                soft.append(
                    f"FPF_TRIATT "
                    + (f"aside:pad{kernel_tile()}:{tb}" if not tf else f"not served: fused={tf} fallback={tb}")
                    + f" at {served[-1].group(5)}"
                )
        if "TTR" in levers:
            ttr, ttr_routed, ttr_fb = (
                ((served[-1].group(11) or "absent"), (served[-1].group(12) or "0"), (served[-1].group(13) or "none"))
                if served
                else ("absent", "0", "none")
            )
            extra = {**extra, "ttr": ttr, "ttr_routed": ttr_routed, "ttr_fallback": ttr_fb}
            if not (ttr.isdigit() and int(ttr) > 0):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"TTR not served: ttr={ttr} fallback={ttr_fb}"]
                    ),
                }
            elif ttr_fb != "none":
                soft.append(f"TTR aside at {ttr_fb}")
        if "DATTN" in levers:
            dattn, sites = (
                ((served[-1].group(9) or "absent"), (served[-1].group(10) or "none")) if served else ("absent", "none")
            )
            extra = {**extra, "dattn": dattn, "dattn_sites": sites}
            if not (dattn.isdigit() and int(dattn) > 0):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x for x in ([base["reason"]] if base["reason"] else []) + [f"DATTN not traced: dattn={dattn}"]
                    ),
                }
        if "SAMPLER_BF16" in levers:
            sbf16, sbf16_sites = (
                ((served[-1].group(14) or "absent"), (served[-1].group(15) or "none")) if served else ("absent", "none")
            )
            extra = {**extra, "sbf16": sbf16, "sbf16_sites": sbf16_sites}
            if not (sbf16.isdigit() and int(sbf16) > 0):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"SAMPLER_BF16 not traced: sbf16={sbf16}"]
                    ),
                }
        if "TRIATT_XLA" in levers:
            txla, txla_rows, txla_aside = (
                ((served[-1].group(16) or "absent"), (served[-1].group(17) or "none"), (served[-1].group(18) or "none"))
                if served
                else ("absent", "none", "none")
            )
            extra = {**extra, "txla": txla, "txla_rows": txla_rows, "txla_aside": txla_aside}
            if not (txla.isdigit() and int(txla) > 0):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"TRIATT_XLA not served: txla={txla} aside={txla_aside}"]
                    ),
                }
        if "ATOM_ATTN" in levers:
            aa, aa_sites, aa_fb = (
                ((served[-1].group(19) or "absent"), (served[-1].group(20) or "none"), (served[-1].group(21) or "none"))
                if served
                else ("absent", "none", "none")
            )
            extra = {**extra, "atomattn": aa, "atomattn_sites": aa_sites, "atomattn_fallback": aa_fb}
            if not (aa.isdigit() and int(aa) > 0) or aa_fb != "none":
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"ATOM_ATTN not served: atomattn={aa} fallback={aa_fb}"]
                    ),
                }
        if "COND_SHARE" in levers:
            cshare = (served[-1].group(24) or "absent") if served else "absent"
            extra = {**extra, "cshare": cshare}
            if not (cshare.isdigit() and int(cshare) > 0):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"COND_SHARE not traced: cshare={cshare}"]
                    ),
                }
        if "HOIST_LOGITS" in levers:
            hlog, hlog_dtype = (
                ((served[-1].group(22) or "absent"), (served[-1].group(23) or "none")) if served else ("absent", "none")
            )
            extra = {**extra, "hlog": hlog, "hlog_dtype": hlog_dtype}
            if not ((hlog.isdigit() and int(hlog) > 0) or hlog == "skipped"):
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"HOIST_LOGITS not traced: hlog={hlog}"]
                    ),
                }
        if "LNP" in levers:
            lf = lnp_evidence(lines)
            extra = {**extra, **lf}
            if not (lf["lnp"].isdigit() and int(lf["lnp"]) > 0) or lf["lnp_aside"] != "none":
                base = {
                    **base,
                    "ok": False,
                    "reason": "; ".join(
                        x
                        for x in ([base["reason"]] if base["reason"] else [])
                        + [f"LNP not served: lnp={lf['lnp']} aside={lf['lnp_aside']}"]
                    ),
                }
        ng = n_gpu_evidence(lines, int(n_gpu), ROWPAIR in levers)
        rp = rowpair_evidence(lines, int(n_gpu)) if ROWPAIR in levers else None
        oks = [own["ok"], base["ok"], ng["ok"]] + ([rp["ok"]] if rp is not None else [])
        return {
            "ok": all(oks) and not soft,
            "reported": own["reported"] + base["reported"],
            "softened": bool(soft) and all(oks),
            "fell_back": soft,
            "reason": "; ".join(
                x for x in (ng["reason"], own["reason"], base["reason"], (rp or {}).get("reason"), *soft) if x
            )
            or None,
            "big": {"active": own["active"], "census": own["census"]},
            "base": {k: base[k] for k in ("ok", "reason")},
            "n_gpu": ng,
            **extra,
            **({"rowpair": rp} if rp is not None else {}),
        }
    row = _row_lever_evidence(levers, lines)
    if spec["launcher"] == "levers":
        seen = [m.group(1) for ln in lines for m in [LEVERS_LINE_RX.search(ln)] if m]
        want = len(pallas_levers()) - len([l for l in ("GLUT", "ATTNCFG") if levers and l not in levers])
        if not seen:
            reason = "no LEVERS line: the launcher did not run"
        else:
            active = [] if seen[-1] == "none" else seen[-1].split("+")
            reason = (
                None
                if len(active) == want
                else (
                    f"levers active={seen[-1]}: {len(active)} enabled, "
                    f"{'but expected' if len(active) > want else 'out of'} {want}"
                )
            )
        reasons = ([reason] if reason else []) + row["short"]
        return {"ok": not reasons, "reported": seen + row["reported"], "reason": "; ".join(reasons) or None}
    if spec["launcher"] == "fpf":
        seen = [m.group(0) for ln in lines for m in [FPF_LINE_RX.search(ln)] if m]
        wanted = {k for k, lv in SERVED_KERNELS.items() if not levers or lv in levers}
        want = fpf_env()[FPF_KERNEL_VAR] if len(wanted) == len(SERVED_KERNELS) else fpf_kernel_switch(levers)
        ev: dict = {"ok": False, "reported": seen + row["reported"], "reason": None}
        if not seen and want != "off":
            return {**ev, "reason": "af3_flashpairformer didn't report that it started"}
        # FlashPairformer prints no install line when both kernels are off.
        got = FPF_LINE_RX.search(seen[-1]).group(1) if seen else "off"
        if got != want:
            return {**ev, "reason": f"af3_flashpairformer mode={got}, but expected {want}"}
        served = [m for ln in lines for m in [SERVED_LINE_RX.search(ln)] if m]
        if not served:
            return {**ev, "reason": "no SERVED line: the model process didn't report which kernels ran"}
        m = served[-1]
        counts = {
            "trimul": {"fused": int(m.group(1)), "fallback": int(m.group(2))},
            "triatt": {"fused": int(m.group(3)), "fallback": int(m.group(4))},
        }
        shapes = [] if m.group(5) == "none" else m.group(5).split(",")
        hoist = m.group(6) or "absent"
        tiles, cc = m.group(7) or "absent", m.group(8) or "absent"
        dattn, dattn_sites = m.group(9) or "absent", m.group(10) or "none"
        ttr, ttr_routed, ttr_fallback = m.group(11) or "absent", m.group(12) or "0", m.group(13) or "none"
        sbf16, sbf16_sites = m.group(14) or "absent", m.group(15) or "none"
        txla, txla_rows, txla_aside = m.group(16) or "absent", m.group(17) or "none", m.group(18) or "none"
        atomattn, atomattn_sites, atomattn_fallback = (
            m.group(19) or "absent",
            m.group(20) or "none",
            m.group(21) or "none",
        )
        hlog, hlog_dtype = m.group(22) or "absent", m.group(23) or "none"
        cshare = m.group(24) or "absent"
        achoist, achoist_sites, achoist_aside = m.group(25) or "absent", m.group(26) or "none", m.group(27) or "none"
        tcd, tcd_rows, tcd_aside, tcd_word, tcd_uncov = (
            m.group(28) or "absent",
            m.group(29) or "none",
            m.group(30) or "none",
            m.group(31) or "none",
            m.group(32) or "none",
        )
        held = (
            {SERVED_KERNELS.get(k, k): w for k, w in (x.split(":", 1) for x in m.group(33).split(",") if ":" in x)}
            if m.group(33)
            else {}
        )
        lf = lnp_evidence(lines)
        degraded = (
            []
            if tiles == "own" or tiles.startswith("own:") or tiles.startswith("safe:") or held
            else [f"FPF kernel settings don't match this GPU: tiles={tiles} cc={cc}"]
        )
        fields = {
            "served": {SERVED_KERNELS[k]: c for k, c in counts.items()},
            "fallback_shapes": shapes,
            "hoist": hoist,
            "tiles": tiles,
            "cc": cc,
            "dattn": dattn,
            "dattn_sites": dattn_sites,
            "ttr": ttr,
            "ttr_routed": ttr_routed,
            "ttr_fallback": ttr_fallback,
            "sbf16": sbf16,
            "sbf16_sites": sbf16_sites,
            "txla": txla,
            "txla_rows": txla_rows,
            "txla_aside": txla_aside,
            "atomattn": atomattn,
            "atomattn_sites": atomattn_sites,
            "atomattn_fallback": atomattn_fallback,
            "hlog": hlog,
            "hlog_dtype": hlog_dtype,
            "cshare": cshare,
            "achoist": achoist,
            "achoist_sites": achoist_sites,
            "achoist_aside": achoist_aside,
            "tcd": tcd,
            "tcd_rows": tcd_rows,
            "tcd_aside": tcd_aside,
            "tcd_word": tcd_word,
            "tcd_uncovered": tcd_uncov,
            **lf,
            **({"held": held} if held else {}),
        }
        declared = {k: [s for s in shapes if s.startswith(k + ":")] for k in counts}
        unserved = [
            (
                f"{SERVED_KERNELS[k]} held: {held[SERVED_KERNELS[k]]} (the kernel doesn't support cc={cc}, so the "
                "original code ran instead)"
            )
            if SERVED_KERNELS[k] in held
            else f"{SERVED_KERNELS[k]} not served: fused={c['fused']} fallback={c['fallback']}"
            + (f" at {','.join(declared[k])}" if c["fallback"] else "")
            for k, c in counts.items()
            if k in wanted and (SERVED_KERNELS[k] in held or (not c["fused"] and not (c["fallback"] and declared[k])))
        ]
        fell_back = [
            f"{SERVED_KERNELS[k]} "
            + (
                f"aside:pad{kernel_tile()}:{c['fallback']}"
                if not c["fused"]
                else f"not served: fused={c['fused']} fallback={c['fallback']}"
            )
            + f" at {','.join(declared[k])}"
            for k, c in counts.items()
            if k in wanted and c["fallback"] and declared[k] and SERVED_KERNELS[k] not in held
        ]
        if "FPF_HOIST" in levers and not (hoist.isdigit() and int(hoist) > 0):
            unserved.append(f"FPF_HOIST not traced: hoist={hoist}")
        if "DATTN" in levers and not (dattn.isdigit() and int(dattn) > 0):
            unserved.append(f"DATTN not traced: dattn={dattn}")
        if "TTR" in levers and not (ttr.isdigit() and int(ttr) > 0):
            unserved.append(f"TTR not traced: ttr={ttr}")
        if "SAMPLER_BF16" in levers and not (sbf16.isdigit() and int(sbf16) > 0):
            unserved.append(f"SAMPLER_BF16 not traced: sbf16={sbf16}")
        if "TRIATT_XLA" in levers and not (txla.isdigit() and int(txla) > 0):
            unserved.append(f"TRIATT_XLA not served: txla={txla} aside={txla_aside}")
        if "ATOM_ATTN" in levers and not (atomattn.isdigit() and int(atomattn) > 0):
            unserved.append(f"ATOM_ATTN not traced: atomattn={atomattn}")
        if "ATOM_ATTN" in levers and atomattn_fallback != "none":
            unserved.append(f"ATOM_ATTN not served at {atomattn_fallback}")
        if "HOIST_LOGITS" in levers and not ((hlog.isdigit() and int(hlog) > 0) or hlog == "skipped"):
            unserved.append(f"HOIST_LOGITS not traced: hlog={hlog}")
        if "COND_SHARE" in levers and not (cshare.isdigit() and int(cshare) > 0):
            unserved.append(f"COND_SHARE not traced: cshare={cshare}")
        if "ATOM_COND_HOIST" in levers and not (
            (achoist.isdigit() and int(achoist) > 0 and achoist_aside == "none") or achoist == "skipped"
        ):
            unserved.append(f"ATOM_COND_HOIST not applied: achoist={achoist} aside={achoist_aside}")
        if "TRIMUL_CD" in levers and not (tcd.isdigit() and int(tcd) > 0):
            unserved.append(f"TRIMUL_CD not served: tcd={tcd} aside={tcd_aside}")
        if "LNP" in levers and not (lf["lnp"].isdigit() and int(lf["lnp"]) > 0):
            unserved.append(f"LNP not served: lnp={lf['lnp']} aside={lf['lnp_aside']}")
        if "LNP" in levers and lf["lnp_aside"] != "none":
            unserved.append(f"LNP refused at {lf['lnp_aside']}")
        if "TTR" in levers and ttr_fallback != "none":
            fell_back.append(f"TTR aside at {ttr_fallback}")
        reasons = unserved + degraded + row["short"]
        return {
            **ev,
            **fields,
            "ok": not reasons and not fell_back,
            "reported": ev["reported"] + [m.group(0)],
            "reason": "; ".join(reasons + fell_back) or None,
            "served_via": "traced",
            "softened": bool(fell_back) and not reasons,
            "fell_back": fell_back,
        }
    return {"ok": not row["short"], "reported": row["reported"], "reason": "; ".join(row["short"]) or None}


def lever_evidence(
    mode: str, lines: List[str], levers: Optional[List[str]] = None, n_gpu: int = 1, region: Optional[str] = None
) -> dict:
    """Check a mode's log lines and report the status of each optimization."""
    mode = effective_mode(mode, region)
    levers = levers_of(mode) if levers is None else list(levers)
    ev = _lever_evidence(mode, lines, levers, n_gpu)
    return {**ev, "per_lever": per_lever(mode, levers, ev, lines)}


# Multi-GPU support for `big` (`--n_gpu`).
ENV_N_GPU = "AF3_JAX_N_GPU"  # GPU count for the model process. Must match big_launch.ENV_N_GPU.
ROWPAIR = "ROWPAIR"  # Row-sharded pair stack, used when n_gpu > 1.
# Optimizations that with_n_gpu turns off when n_gpu > 1. Row sharding uses transcriptions of
# upstream's pair conditioning and its pair, MSA and template stacks.
ROWPAIR_SUPERSEDES = ("TRIMUL_CHUNK", "COND_SHARD", "LOGITS_SHARD", "GLUT", "DATTN", "LNP")
INPROCESS_MODULES[ROWPAIR] = "inprocess/rowpair.py"


def rowpair_mem_fraction_ceilings() -> Dict[int, float]:
    """Return XLA memory fraction ceilings by GPU count, parsed from inprocess/rowpair.py.

    That module runs in the model process, so read its table without importing it.
    """
    import ast

    src = open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "inprocess", "rowpair.py"), encoding="utf-8"
    ).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "MEM_FRACTION_CEILINGS" for t in node.targets
        ):
            return {int(k): float(v) for k, v in ast.literal_eval(node.value).items()}
    raise UnsupportedMode("inprocess/rowpair.py: can't find the definition of MEM_FRACTION_CEILINGS. Restore this file")


def rowpair_mem_fraction_ceiling(n_gpu: int) -> Optional[float]:
    """Return the ceiling for the largest listed count <= n_gpu, or None."""
    table = rowpair_mem_fraction_ceilings()
    keys = sorted(k for k in table if k <= int(n_gpu))
    return table[keys[-1]] if keys else None


def with_n_gpu(res: dict, n_gpu: int) -> dict:
    """Adapt the resolved configuration `res` to run on `n_gpu` GPUs.

    Only `big` accepts n_gpu > 1.
    """
    from opt_core.mem import ngpu

    P = ngpu.refuse_unless_big(ngpu.check_n_gpu(n_gpu), res["mode"])
    out = dict(res, n_gpu=P, sharding=ngpu.sharding_value(P), superseded=[])
    if P == 1:
        return out
    if not res["launcher"]:
        raise UnsupportedMode(f"n_gpu={P}: mode {res['mode']} can't run on multiple GPUs. Use --mode big")
    out["superseded"] = [l for l in res["levers"] if l in ROWPAIR_SUPERSEDES]
    row = [l for l in res["levers"] if l in ROW_LEVER_FLAGS]
    kept = [l for l in res["levers"] if l not in ROWPAIR_SUPERSEDES and l not in ROW_LEVER_FLAGS]
    mem_first = next((i for i, l in enumerate(kept) if l in KIT_MODES[BIG]["levers"]), len(kept))
    ngpu_lv = [l for l in BIG_NGPU_LEVERS if l not in kept] if res["mode"] == BIG else []
    out["levers"] = kept[:mem_first] + ngpu_lv + kept[mem_first:] + [ROWPAIR] + row
    env = dict(res["env"])
    env[ENV_N_GPU] = str(P)
    mem_off = []
    for lv in out["superseded"]:
        if lv in TREE_LEVER_ENV:
            for k in TREE_LEVER_ENV[lv]:
                env.pop(k, None)
        elif lv == "GLUT":
            env.pop("AF3P_GLU_T", None)  # Leave upstream's GLU unpatched for the row-sharded stack.
        else:
            mem_off.append(lv.lower())
    out["env"] = env
    off_word = list(dict.fromkeys([lv.lower() for lv in BIG_NOT_COMPOSED if lv not in ngpu_lv] + mem_off))
    lau = list(res["launcher"])
    if OFF_ARG in lau:
        i = lau.index(OFF_ARG)
        del lau[i : i + 2]
    out["launcher"] = lau + ([OFF_ARG, ",".join(off_word)] if off_word else [])
    return out


# opt_core modules whose presence is checked at startup.
BASE_PRODUCERS = ("opt_core.gates", "opt_core.report", "opt_core.manifest", "opt_core.autoload", "opt_core.mem.ngpu")


def required_producers() -> tuple:
    """Return the opt_core modules to check, including those for `big`."""
    from . import big as _b

    return tuple(dict.fromkeys(BASE_PRODUCERS + tuple(getattr(_b, "CORE_MODULES", ()))))


def missing_producers(names: Optional[Sequence[str]] = None) -> List[str]:
    """Return the modules in `names` that cannot be found, without importing them."""
    import importlib.util

    out = []
    for n in required_producers() if names is None else names:
        try:
            if importlib.util.find_spec(n) is None:
                out.append(n)
        except (ImportError, ValueError):  # find_spec raises when a parent package is missing.
            out.append(n)
    return out


def producer_missing_reason(missing: Sequence[str]) -> str:
    return (
        f"producer_missing:{','.join(missing)} "
        "(opt_core is incomplete or too old. Install the included version with: pip install -e common/opt_core)"
    )


ROWPAIR_INSTALLED_RX = re.compile(r"\[af3-jax-opt\] ROWPAIR installed n_gpu=(\d+) ?(.*)$")
ROWPAIR_REFUSED_RX = re.compile(r"\[af3-jax-opt\] ROWPAIR refused: (.*)$")
ROWPAIR_NOTE_RX = re.compile(r"\[af3-jax-opt\] ROWPAIR NOTE (\w+): (.*)$")
ROWPAIR_FAMILY_RX = re.compile(r"\[af3-jax-opt\] LEVER name=rowpair state=(\w+) ?(.*)$")
ROWPAIR_FALLBACK_RX = re.compile(r"\b(triatt|trimul)_fallback=(\d+)")


def rowpair_evidence(lines: List[str], n_gpu: int) -> dict:
    """Check the output for the row-sharded pair stack's install and status lines."""
    inst = [m for ln in lines for m in [ROWPAIR_INSTALLED_RX.search(ln)] if m]
    ref = [m.group(1).strip() for ln in lines for m in [ROWPAIR_REFUSED_RX.search(ln)] if m]
    fam = [m for ln in lines for m in [ROWPAIR_FAMILY_RX.search(ln)] if m]
    notes = [f"{m.group(1)}: {m.group(2).strip()}" for ln in lines for m in [ROWPAIR_NOTE_RX.search(ln)] if m]
    out = {
        "installed": int(inst[-1].group(1)) if inst else None,
        "installed_fields": inst[-1].group(2).strip() if inst else None,
        "refused": ref[-1] if ref else None,
        "family_state": fam[-1].group(1) if fam else None,
        "family_fields": fam[-1].group(2).strip() if fam else None,
        "notes": notes,
    }
    if ref:
        reason = f"ROWPAIR refused: {ref[-1]}"
    elif not inst:
        reason = "ROWPAIR printed no 'ROWPAIR installed' line (multi-GPU setup didn't finish)"
    elif out["installed"] != int(n_gpu):
        reason = f"ROWPAIR installed n_gpu={out['installed']}, but {n_gpu} GPUs were requested"
    elif not fam:
        reason = "ROWPAIR: no LEVER name=rowpair line at exit (the model process ended before reporting)"
    elif out["family_state"] != "on":
        reason = f"ROWPAIR family line state={out['family_state']} ({(out['family_fields'] or '')[:160]})"
    else:
        reason = None
    ff = out["family_fields"] or ""
    fb = {m.group(1): int(m.group(2)) for m in ROWPAIR_FALLBACK_RX.finditer(ff)}
    out["kernel"] = (re.search(r"\bkernel=(\S+)", ff) or [None, None])[1]
    out["per_shard_fallback"] = {k: v for k, v in fb.items() if v}
    if reason is None and out["per_shard_fallback"]:
        reason = (
            "ROWPAIR per-shard fallback: "
            + " ".join(f"{k}_fallback={v}" for k, v in sorted(out["per_shard_fallback"].items()))
            + f" (kernel={out['kernel']})"
        )
    return {**out, "ok": reason is None, "reason": reason}


# Matches the `big` launcher's ACTIVE line.
LAUNCHER_NGPU_RX = re.compile(r"\[af3-jax-opt\] ACTIVE mode=big:\S* .*?\bn_gpu=(\d+)")


def n_gpu_evidence(lines: List[str], requested: int, rowpair_expected: bool) -> dict:
    """Check that the GPU count the launcher reports matches the request."""
    act = [int(m.group(1)) for ln in lines for m in [LAUNCHER_NGPU_RX.search(ln)] if m]
    inst = [int(m.group(1)) for ln in lines for m in [ROWPAIR_INSTALLED_RX.search(ln)] if m]
    active = act[-1] if act else None
    if active is None:
        reason = f"n_gpu_mismatch requested={requested} active=unreported (no n_gpu on the launcher's ACTIVE line)"
    elif active != int(requested):
        reason = f"n_gpu_mismatch requested={requested} active={active}"
    elif int(requested) == 1 and inst:
        reason = f"n_gpu_mismatch requested=1 active=1 but ROWPAIR installed n_gpu={inst[-1]}"
    elif int(requested) > 1 and not rowpair_expected:
        reason = f"n_gpu_mismatch requested={requested}: ROWPAIR is required on multiple GPUs, but isn't enabled"
    else:
        reason = None
    return {
        "requested": int(requested),
        "active": active,
        "installed": inst[-1] if inst else None,
        "ok": reason is None,
        "reason": reason,
    }


EVIDENCE_RXS = tuple(EVIDENCE_RXS) + (
    ROWPAIR_INSTALLED_RX,
    ROWPAIR_REFUSED_RX,
    ROWPAIR_FAMILY_RX,
    re.compile(r"\[af3-jax-opt\] ROWPAIR runner bound:"),
)
