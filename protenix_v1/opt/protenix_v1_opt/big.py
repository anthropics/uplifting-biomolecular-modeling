# Parts are from several files in Protenix's protenix/model/.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): saves GPU memory by moving tensors to
# the host and working in blocks of rows.
"""Memory-saving `big` mode for Protenix, built on the `fast` mode.

Outputs may differ slightly from upstream, as in `fast`. Some optimizations are enabled only above
token-count thresholds. The patched methods include row-blocked versions of
RelativePositionEncoding.generate_relp, DiffusionConditioning.prepare_cache and
ConfidenceHead.memory_efficient_forward.
"""

from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from opt_core import gates as CORE_GATES
from opt_core import lost as LOST
from opt_core.mem.torch_alloc import custom_allocator
from opt_core import report as CORE_R
from opt_core.oom import is_oom
from opt_core.mem import allocator as ALLOC
from opt_core.mem import apply as mem_apply, Refused
from opt_core.mem import chunk as CHUNK
from opt_core.mem import ckpt as CKPT
from opt_core.mem import compose as COMPOSE
from opt_core.mem.registry import Applied, Ctx, LEVERS as REGISTRY, RefusalError, refuse, register
from opt_core import modes as CORE_MODES

from . import modes as M
from .report import PREFIX, TAG

MODE = "big"
FLAG_PREFIX = "PROTENIX_V1"  # Prefix of the kit's environment variables.
POLICY_LEVERS = ("size",)  # Pseudo-optimization that only records the size settings.
N_TOKEN_ENV = "PROTENIX_V1_BIG_SIZE_N_TOKEN"  # Overrides the estimated token count of the largest input.
BASE_MODE = "fast"

# Optimizations in application order. Allocator settings come first.
LINE: Tuple[str, ...] = (
    "expandable_segments", "cache_release", "chunk_pair", "drop_bond_mask", "relp_lean", "recycle_carry",
    "diffusion_cond_chunk", "conf_head_chunk", "msa_zfree", "diffcache_free", "trimul_torch",
)
# Not applied with `--n_gpu` > 1, where row-sharded code replaces the patched methods.
ROWPAIR_SITELESS: Tuple[str, ...] = ("msa_zfree", "diffcache_free")
MEMORY_GATE_TOKENS = 0  # Token threshold for MEMORY_GATED_LEVERS. 0 enables them for any input of known size.
# Optimizations skipped together at or below MEMORY_GATE_TOKENS.
MEMORY_GATED_LEVERS: Tuple[str, ...] = (
    "cache_release",
    "chunk_pair",
    "recycle_carry",
    "diffusion_cond_chunk",
    "conf_head_chunk",
)
SIZE_GATED_LEVERS: Tuple[str, ...] = MEMORY_GATED_LEVERS + ("trimul_torch",)
# Registered in this module.
KIT_LEVERS: Tuple[str, ...] = (
    "chunk_pair", "trimul_torch", "drop_bond_mask", "relp_lean", "diffusion_cond_chunk", "conf_head_chunk",
    "msa_zfree", "diffcache_free",
)
CORE_LEVERS: Tuple[str, ...] = ("expandable_segments", "cache_release", "recycle_carry")  # Registered by opt_core.mem.

# `fast` optimizations dropped at every size, since they hold buffers, memory pools or weight copies.
BASE_LEVERS_OFF: Tuple[str, ...] = ("hoist", "sg", "keep_pool", "sampler_prep", "dit_fused", "dit_lowp")
# Above this token count, use upstream's row-chunked torch TriMul.
TRIMUL_GATE_ENV, TRIMUL_GATE_TOKENS = "PROTENIX_V1_BIG_TRIMUL_TORCH_TOKENS", 2048
# Supported PROTENIX_V1_BIG_* variables, as {name: (optimization, setting, minimum)}. Must match
# `_autoload.BIG_DECLARED`.
GATE_SETTINGS = {TRIMUL_GATE_ENV: ("trimul_torch", "tokens", 0), N_TOKEN_ENV: ("size", "n_token", 1)}
BIG_PREFIX = FLAG_PREFIX + "_BIG_"
POLYMER_KEYS = ("proteinChain", "dnaSequence", "rnaSequence")

# Default settings per optimization. Only GATE_SETTINGS entries are read from the environment.
SETTINGS: Dict[str, Dict[str, object]] = {
    # The `per_stage` policy is slower and increases peak memory with expandable segments.
    "cache_release": {"policy": "per_unit"},
    "chunk_pair": {"chunk": int(M.MEMORY_PRESET["infer_setting.chunk_size"])},
    "relp_lean": {"rows": 512},
    "recycle_carry": {"park": "host", "pin_max_gb": 24.0, "flush": False},
    "diffusion_cond_chunk": {"rows": 256},
    "conf_head_chunk": {"rows": 256},
    "msa_zfree": {},
    "diffcache_free": {},
    "trimul_torch": {"tokens": TRIMUL_GATE_TOKENS},
    "size": {"n_token": None, "memory_gate_tokens": MEMORY_GATE_TOKENS},
}

# Per-optimization metadata used in the report.
TABLE: Dict[str, Dict[str, str]] = {
    "expandable_segments": {
        "class": "bitwise",
        "strategy": "F7.expandable_segments",
        "impl": "opt_core.mem.allocator",
        "origin": "core",
    },
    "cache_release": {
        "class": "bitwise",
        "strategy": "F7.cache_release",
        "impl": "opt_core.mem.allocator",
        "origin": "core",
    },
    "chunk_pair": {
        "class": "bitwise",
        "strategy": "F7.chunked_eval",
        "impl": "infer_setting (modes.MEMORY_PRESET)",
        "origin": "kit",
    },
    "drop_bond_mask": {
        "class": "bitwise",
        "strategy": "LOCAL.protenix_v1.drop_bond_mask",
        "impl": "big.py (input_feature_dict)",
        "origin": "kit",
    },
    "relp_lean": {
        "class": "bitwise",
        "strategy": "F7.chunked_eval",
        "impl": "big.py (RelativePositionEncoding.generate_relp)",
        "origin": "kit",
    },
    "recycle_carry": {
        "class": "bitwise",
        "strategy": "F7.recycle_carry",
        "impl": "opt_core.mem.ckpt (RecycleCarry) + big.py (Protenix.get_pairformer_output)",
        "origin": "core",
    },
    "diffusion_cond_chunk": {
        "class": "measured",
        "strategy": "F7.chunked_eval",
        "impl": "big.py (DiffusionConditioning.forward) over opt_core.mem.chunk.chunk_rows",
        "origin": "kit",
    },
    "conf_head_chunk": {
        "class": "measured",
        "strategy": "F7.chunked_eval",
        "impl": "big.py (ConfidenceHead.memory_efficient_forward) over opt_core.mem.chunk.chunk_rows",
        "origin": "kit",
    },
    "msa_zfree": {
        "class": "bitwise",
        "strategy": "F7.chunked_eval",
        "impl": "big.py (MSABlock.forward; storage resize to 0, big.free_storage)",
        "origin": "kit",
    },
    "diffcache_free": {
        "class": "bitwise",
        "strategy": "F7.chunked_eval",
        "impl": "big.py (Protenix.run_confidence_head; storage resize to 0, big.free_storage)",
        "origin": "kit",
    },
    "trimul_torch": {
        "class": "measured",
        "strategy": "F7.chunked_eval",
        "impl": "configs.triangle_multiplicative (the original torch path)",
        "origin": "kit",
    },
}

_STATE: Dict[str, Any] = {
    "composition": None,
    "record": None,
    "ctx": None,
    "unit": None,
    "installed": {},
    "undo": [],
    "gate": None,
    "excused": {},
    "units_seen": 0,
    "memory": None,
}


class BigError(RuntimeError):
    """Raised when the `big` mode cannot run as configured."""


def refuse_undeclared(environ=None) -> None:
    """Reject PROTENIX_V1_BIG_* variables not listed in GATE_SETTINGS."""
    environ = os.environ if environ is None else environ
    unknown = sorted(k for k in environ if k.startswith(BIG_PREFIX) and k not in GATE_SETTINGS)
    if unknown:
        raise BigError(
            f"unsupported variables {','.join(unknown)}. The optimizations of big mode cannot be switched "
            f"individually. Supported variables: {', '.join(sorted(GATE_SETTINGS))}"
        )


def line_settings(environ=None) -> Dict[str, Dict[str, object]]:
    """Return the mode's settings, with GATE_SETTINGS values read from the environment."""
    environ = os.environ if environ is None else environ
    settings = {k: dict(v) for k, v in SETTINGS.items()}
    for name, (lever, key, lowest) in GATE_SETTINGS.items():
        raw = environ.get(name)
        if raw is not None and str(raw).strip() != "":
            settings[lever][key] = _token_count(name, lowest)(raw)
    return settings


def _token_count(name: str, lowest: int):
    def cast(raw):
        try:
            v = int(str(raw).strip())
        except ValueError:
            raise BigError(f"{name} must be an integer token count, got {raw!r}") from None
        if v < lowest:
            raise BigError(f"{name} must be a {'positive' if lowest == 1 else 'non-negative'} token count, got {raw!r}")
        return v

    return cast


def gate_tokens(env: str, environ=None) -> int:
    """Return a gate threshold from the environment or its default."""
    lever, key, _ = GATE_SETTINGS[env]
    v = line_settings(environ)[lever][key]
    return int(SETTINGS[lever][key]) if v is None else int(v)


def memory_gate_tokens() -> int:
    return int(SETTINGS["size"]["memory_gate_tokens"])


def gates_for(n_token: Optional[int], environ=None) -> dict:
    """Decide which optimizations to disable for an input of `n_token` tokens."""
    tg = gate_tokens(TRIMUL_GATE_ENV, environ)
    mg = memory_gate_tokens()
    n = -1 if n_token is None else int(n_token)
    nword = n if n >= 0 else "unsized"
    drop: Tuple[str, ...] = BASE_LEVERS_OFF
    off: Dict[str, str] = {
        "hoist": (
            "disabled in big mode: the DiT pair-bias hoist keeps N_token² × N_sample buffers allocated through the "
            "confidence head, where memory use peaks"
        ),
        "sg": (
            "disabled in big mode: sampler CUDA graphs keep a private memory pool until the process exits, which "
            "prevents use of the expandable-segments allocator"
        ),
        "keep_pool": (
            "disabled in big mode: keep_pool would keep the memory that big mode releases before the confidence head"
        ),
    }
    gated: set = set()
    if n <= mg:  # An unknown size counts as below the threshold.
        gated |= set(MEMORY_GATED_LEVERS)
        for lv in MEMORY_GATED_LEVERS:
            off[lv] = f"not applied at N_token {nword} <= {mg} (memory threshold): " + (
                "Protenix uses its own dynamic chunk sizes at this size"
                if lv == "chunk_pair"
                else "the cache release after each input is applied only together with the other memory optimizations"
                if lv == "cache_release"
                else (
                    "Protenix does not chunk below this size, so there is nothing to free and the "
                    "optimization only adds run time"
                )
            )
    if n <= tg:
        gated.add("trimul_torch")
        off["trimul_torch"] = (
            f"not applied at N_token {nword} <= {tg} ({TRIMUL_GATE_ENV}): the fast TriMul kernel handles this size"
        )
    else:
        off["fast"] = (
            f"disabled at N_token {n} > {tg}: trimul_torch uses the original torch path for the triangle multiplication"
        )
        off["gflash"] = (
            f"disabled at N_token {n} > {tg}: the original chunked triangle attention runs instead of the fused kernel"
        )
    P = rowpair_world(environ)
    if P > 1:
        for lv, why in ROWPAIR_REPLACES.items():
            off[lv] = f"replaced_by_rowpair at n_gpu {P}: {why}"
        for lv in ROWPAIR_SITELESS:
            gated.add(lv)
            off[lv] = (
                f"replaced_by_rowpair at n_gpu {P}: the multi-GPU code handles the MSA module, "
                "prepare_cache and the confidence head"
            )
    levers_off: Tuple[str, ...] = tuple(lv for lv in LINE if lv in gated)
    thresholds = {lv: (tg if lv == "trimul_torch" else mg) for lv in SIZE_GATED_LEVERS}
    return {
        "drop": drop,
        "levers_off": levers_off,
        "size_gated_off": tuple(lv for lv in levers_off if lv in SIZE_GATED_LEVERS),
        "off_by_property": off,
        "gates": thresholds,
        "memory_gate_tokens": mg,
        "trimul_gate_tokens": tg,
        "sized": n_token is not None,
        "rowpair_world": P,
    }


ROWPAIR_REPLACES = {  # `fast` optimizations that row-sharded code may bypass when `--n_gpu` > 1.
    "fast": (
        "the triangle multiplication runs row-sharded across GPUs, and the fused TriMul kernel needs the "
        "whole pair tensor on one GPU"
    ),
    "gflash": (
        "each rank runs triangle attention on its own query rows using --triatt_kernel, so the fused kernel is not used"
    ),
    "ttr": "each rank runs the pair transitions on its own rows, so the fused transition is not used",
    "summary_hostidx": (
        "rank 0 computes the summary confidences from the sharded confidence head, so this optimization is not used"
    ),
    "ditattn": "the DiffusionTransformer runs row-sharded, so the fused self-attention kernel is not used",
    "ditattnfp16": "depends on ditattn, which the row-sharded DiffusionTransformer replaces",
    "atomattn": "the atom transformer runs under the row-sharded sampler, so the local-attention kernel is not used",
    "dit_fused": "the DiffusionTransformer runs row-sharded, so the fused single-GPU token stack is not used",
    "dit_lowp": "depends on dit_fused, which the row-sharded DiffusionTransformer replaces",
    "cond_dedupe": (
        "the diffusion conditioning runs under the row-sharded sampler, and the dedupe wrapper applies only if that "
        "code calls DiffusionConditioning.forward"
    ),
    "atom_fused": (
        "the atom transformers run under the row-sharded sampler, and the fused atom stacks apply only if that code "
        "calls atom_transformer.forward"
    ),
    "pfattn": (
        "each rank runs the pairformer single attention on its own query rows, so the fused "
        "attention kernels are not used"
    ),
    "opm_fused": "the MSA module runs row-sharded, so OuterProductMean.forward is not used",
    "pwa_fused": "the MSA module runs row-sharded, so MSAPairWeightedAveraging.forward is not used",
}


def rowpair_world(environ=None) -> int:
    """Return the world size from ROWPAIR_WORLD, or 1."""
    environ = os.environ if environ is None else environ
    try:
        return max(1, int(str(environ.get("ROWPAIR_WORLD", "1")).strip() or "1"))
    except ValueError:
        return 1


def estimate_tokens(input_json_path: str) -> Tuple[int, dict]:
    """Estimate per-item and largest token counts of a Protenix input JSON.

    Only polymer residues are counted. Other entries add no tokens and are listed under `unsized`.
    """
    with open(input_json_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    items = doc if isinstance(doc, list) else [doc]
    largest, per_item, unsized = 0, {}, {}
    for idx, it in enumerate(items):
        n, other = 0, []
        for seq in it.get("sequences") or []:
            for key, val in seq.items():
                if key in POLYMER_KEYS and isinstance(val, dict):
                    n += len(str(val.get("sequence", ""))) * int(val.get("count", 1) or 1)
                else:
                    other.append(str(key))
        name = str(it.get("name", idx))
        per_item[name] = n
        if other:
            unsized[name] = other
        largest = max(largest, n)
    if not per_item:
        raise BigError(f"no input entries found in {input_json_path}")
    return largest, {"per_item": per_item, "unsized": unsized}


def input_from_argv(argv: Optional[List[str]] = None) -> Optional[str]:
    """Return the `--input` value from the command line, or None."""
    from .remote_msa import _option

    short = ("-i",) if argv is not None or sys.argv[1:2] == ["pred"] else ()
    return _option(list(sys.argv if argv is None else argv), ("--input", *short), None)


def input_files(path: str) -> List[str]:
    """Return the sorted JSON files named by an input path, or []."""
    if os.path.isdir(path):
        return sorted(map(str, Path(path).glob("**/*.json" if sys.argv[1:2] == ["pred"] else "*.json")))
    return [path] if (path.endswith(".json") and os.path.isfile(path)) else []


def size_of_run(environ=None, argv=None, also=lambda n_token: False) -> dict:
    """Return the largest item's token count and where it came from.

    Uses PROTENIX_V1_BIG_SIZE_N_TOKEN if set, else an estimate from `--input`, else None.
    """
    environ = os.environ if environ is None else environ
    n = line_settings(environ)["size"]["n_token"]
    if n is not None:
        return {
            "n_token": int(n),
            "source": "environment",
            "input": None,
            "per_item": None,
            "unsized": None,
            "reason": f"{N_TOKEN_ENV}={n}",
        }
    path = input_from_argv(argv)
    files = input_files(path) if path else []
    by_long_flag = any(str(a).partition("=")[0] == "--input" for a in (sys.argv if argv is None else argv))
    n, per_item, unsized = 0, {}, {}
    for f in files:
        try:
            nf, d = estimate_tokens(f)
        except (BigError, OSError, ValueError, TypeError, AttributeError):
            # Upstream reports unreadable files itself.
            continue
        # Counting a file can enable slower, memory-saving code, so files from -i or subfolders
        # count only if `also` returns True.
        if not (by_long_flag and Path(path) in (Path(f), Path(f).parent) or also(nf)):
            continue
        key = (lambda k: f"{os.path.basename(f)}:{k}") if len(files) > 1 else (lambda k: k)
        n = max(n, nf)
        per_item.update({key(k): v for k, v in d["per_item"].items()})
        unsized.update({key(k): v for k, v in d["unsized"].items()})
    if not per_item:
        return {
            "n_token": None,
            "source": "unsized",
            "input": path,
            "per_item": None,
            "unsized": None,
            "reason": (
                "no input JSON on the command line, so the input size is unknown and size-dependent memory "
                "optimizations are not applied (the size of each input is checked at prediction time)"
            ),
        }
    return {
        "n_token": n,
        "source": "estimate",
        "input": path,
        "per_item": per_item,
        "unsized": unsized or None,
        "reason": f"polymer residues of the largest input in {path}"
        + (f" (non-polymer entries not counted: {sorted(unsized)})" if unsized else ""),
    }


def compose(environ=None, argv=None) -> dict:
    """Return the chosen optimizations and size thresholds, cached for calls without arguments."""
    environ_given = environ is not None or argv is not None
    if not environ_given and _STATE["composition"] is not None:
        return _STATE["composition"]
    environ = os.environ if environ is None else environ
    refuse_undeclared(environ)
    from .remote_msa import _option

    memory = functools.cache(lambda: (M.device_memory_mib() or 80 << 10) << 20)
    bf16 = _option(list(sys.argv if argv is None else argv), ("--dtype", "-d"), "bf16") == "bf16"

    def needs_sizing(n_token: int) -> bool:
        """Return True on several GPUs, or if the input may not fit without size-gated optimizations."""
        bytes_per_pair = (9000 if n_token <= 2560 else 6500) if bf16 else 13000
        return rowpair_world(environ) > 1 or bytes_per_pair * n_token**2 + 5e9 > memory()

    size = size_of_run(environ, argv, also=needs_sizing)
    gates = gates_for(size["n_token"], environ)
    base_arm = M.KIT_MODES[BASE_MODE].arm
    drop = gates["drop"]
    parts = base_arm.split("+")
    arm = "+".join(p for p in parts if p not in drop)
    levers = tuple(x for x in LINE if x not in gates["levers_off"])
    comp = {
        "line": MODE,
        "arm": arm,
        "base_arm": base_arm,
        "base": BASE_MODE,
        "levers": levers,
        "drop": tuple(drop),
        "gates": gates,
        "size": size,
    }
    if not environ_given:
        _STATE["composition"] = comp
    return comp


def reset() -> None:
    """Undo installed patches and clear the cached result of `compose`."""
    undo()
    _STATE.update(composition=None)


def _none(ctx: Ctx):
    return None


def _configs(ctx: Ctx, lever: str):
    runner = ctx.hook(lever, "runner")
    configs = getattr(runner, "configs", None)
    if configs is None:
        raise RefusalError(refuse(lever, "runner.configs", "the Protenix runner has no `configs` attribute"))
    return runner, configs


def _cfg_get(configs, dotted: str):
    node = configs
    for part in dotted.split("."):
        node = getattr(node, part, None) if not isinstance(node, dict) else node.get(part)
        if node is None:
            return None
    return node


def _cfg_set(configs, dotted: str, value, lever: str):
    """Set an existing dotted config field in place and return its old value."""
    head, _, leaf = dotted.rpartition(".")
    node = _cfg_get(configs, head) if head else configs
    if node is None or (
        _cfg_get(node, leaf) is None and not (hasattr(node, leaf) or (isinstance(node, dict) and leaf in node))
    ):
        raise RefusalError(refuse(lever, f"configs.{dotted}", f"the runner's configs are missing `{dotted}`"))
    before = _cfg_get(node, leaf)
    if isinstance(node, dict):
        node[leaf] = value
    else:
        setattr(node, leaf, value)
    return before


def _pins() -> dict:
    from . import stack

    return stack.pins()


STOCK_FILE_MODULES = (
    "protenix.model.modules.embedders",
    "protenix.model.modules.diffusion",
    "protenix.model.modules.confidence",
    "protenix.model.protenix",
)


def stock_file_sha256() -> Dict[str, str]:
    """Return the sha256 of each pinned upstream model file, keyed by module name."""
    table = dict((_pins().get("stock") or {}).get("model_files") or {})
    table.pop("rule", None)
    if not table:
        raise RefusalError(
            refuse(
                MODE,
                "PINS.model_files",
                "stock/PINS.json is missing stock.model_files, the checksums required by big mode",
            )
        )
    return table


def _module_pinned(lever: str, modname: str):
    """Import an upstream module, rejecting the optimization unless its sha256 matches the pin.

    The pin matters since an optimization that replaces a method body copies upstream's code.
    """
    import importlib

    want = stock_file_sha256().get(modname)
    if not want:
        raise RefusalError(
            refuse(lever, "PINS.model_files", f"stock/PINS.json stock.model_files has no sha256 for {modname}")
        )
    mod = importlib.import_module(modname)
    got = CORE_GATES.sha256_file(mod.__file__)
    if got != want:
        raise RefusalError(
            refuse(
                lever,
                f"sha256.{modname}",
                f"{mod.__file__} has sha256 {got[:12]}…, expected {want[:12]}… (stock/PINS.json stock.model_files)",
            )
        )
    return mod


def _register_policy_levers() -> None:
    """Register the `size` pseudo-optimization, which only records settings."""
    if all(REGISTRY.get(n) is not None for n in POLICY_LEVERS):
        return
    for name, keys, what in (
        (
            "size",
            ("n_token", "memory_gate_tokens"),
            (
                "the largest token count in the run, from PROTENIX_V1_BIG_SIZE_N_TOKEN or estimated from --input, "
                "and the memory threshold it is compared with"
            ),
        ),
    ):

        def _apply(ctx, _name=name, _keys=keys) -> Applied:
            return Applied(
                lever=_name, settings={k: ctx.setting(_name, k, SETTINGS[_name][k]) for k in _keys}, sites=()
            )

        register(
            name,
            family="setting",
            exact="bitwise",
            replace=True,
            strategy=f"LOCAL.protenix_v1.{name}",
            exact_reason=(
                "a sizing policy that selects which optimizations are enabled and does not change any computation"
            ),
            applies=_none,
            description=what,
            preconditions=(),
            settings=tuple(keys),
        )(_apply)


def _register_kit_levers() -> None:
    """Register this kit's memory optimizations in opt_core's registry."""
    _register_policy_levers()
    if all(REGISTRY.get(n) is not None for n in KIT_LEVERS):
        return

    @register(
        "chunk_pair",
        family="setting",
        exact="bitwise",
        replace=True,
        strategy=TABLE["chunk_pair"]["strategy"],
        exact_reason=(
            "the chunked pair path of the original code at every size, with identical results "
            "under deterministic settings"
        ),
        applies=_none,
        description=(
            "sets infer_setting.chunk_size=<chunk> and dynamic_chunk_size=False on the runner's "
            "configs (modes.MEMORY_PRESET)"
        ),
        preconditions=("runner.configs",),
        settings=("chunk",),
    )
    def chunk_pair(ctx: Ctx) -> Applied:
        chunk = ctx.setting("chunk_pair", "chunk", int(M.MEMORY_PRESET["infer_setting.chunk_size"]), cast=int)
        if chunk < 1:
            raise RefusalError(refuse("chunk_pair", "chunk", f"chunk must be a positive row count, got {chunk}"))
        preset = dict(M.MEMORY_PRESET, **{"infer_setting.chunk_size": chunk})
        return Applied(lever="chunk_pair", settings=preset, sites=("InferenceRunner.configs.infer_setting",))

    @register(
        "trimul_torch",
        family="setting",
        exact="measured",
        replace=True,
        strategy=TABLE["trimul_torch"]["strategy"],
        exact_reason=(
            "uses the torch TriangleMultiplication path of Protenix, chunked over rows, instead of the "
            "cuEquivariance kernel, as Protenix does on compute capability 7.x GPUs"
        ),
        applies=_none,
        description=(
            "sets configs.triangle_multiplicative='torch' so the triangle multiplication in the trunk works in row "
            "blocks instead of full [N,N,128] planes"
        ),
        preconditions=("runner.configs",),
        settings=("tokens",),
    )
    def trimul_torch(ctx: Ctx) -> Applied:
        return Applied(
            lever="trimul_torch",
            settings={"triangle_multiplicative": "torch"},
            sites=(
                "InferenceRunner.configs.triangle_multiplicative",
                "Protenix.configs (the same ConfigDict, protenix.py:98)",
            ),
        )

    @register(
        "msa_zfree",
        family="allocator",
        exact="bitwise",
        replace=True,
        strategy=TABLE["msa_zfree"]["strategy"],
        exact_reason=MSA_ZFREE_REASON,
        applies=_none,
        description=(
            "frees each MSA block's pair input (storage resized to 0) once the block has computed its new z, calling "
            "the original forward unchanged"
        ),
        preconditions=("import:protenix.model.modules.pairformer (MSABlock binds outer_product_mean_msa, pair_stack)",),
        settings=(),
    )
    def msa_zfree(ctx: Ctx) -> Applied:
        return Applied(lever="msa_zfree", settings={}, sites=("MSABlock.forward", "MSAModule.forward"))

    @register(
        "diffcache_free",
        family="allocator",
        exact="bitwise",
        replace=True,
        strategy=TABLE["diffcache_free"]["strategy"],
        exact_reason=DIFFCACHE_FREE_REASON,
        applies=_none,
        description="frees the diffusion sampling caches (pair_z, p_lm, c_l) when the confidence head starts",
        preconditions=("sha256:protenix.model.protenix",),
        settings=(),
    )
    def diffcache_free(ctx: Ctx) -> Applied:
        _module_pinned("diffcache_free", "protenix.model.protenix")
        return Applied(
            lever="diffcache_free",
            settings={},
            sites=(
                "DiffusionConditioning.prepare_cache",
                "AtomAttentionEncoder.prepare_cache",
                "Protenix.run_confidence_head",
            ),
        )

    @register(
        "drop_bond_mask",
        family="setting",
        exact="bitwise",
        replace=True,
        strategy=TABLE["drop_bond_mask"]["strategy"],
        exact_reason="bond_mask is read only by the training loss, and no inference path reads it",
        applies=_none,
        description=(
            "drops the INT64 [N_atom, N_atom] bond_mask from the input features before they are moved to the GPU"
        ),
        preconditions=("runner.predict",),
        settings=(),
    )
    def drop_bond_mask(ctx: Ctx) -> Applied:
        return Applied(lever="drop_bond_mask", settings={"key": "bond_mask"}, sites=("InferenceRunner.predict",))

    @register(
        "relp_lean",
        family="chunk",
        exact="bitwise",
        replace=True,
        strategy=TABLE["relp_lean"]["strategy"],
        exact_reason=(
            "the same fp32 0/1 relative-position features, computed in row blocks without INT64 one-hot intermediates"
        ),
        applies=_none,
        description="computes RelativePositionEncoding.generate_relp in row blocks of <rows> tokens",
        preconditions=("sha256:protenix.model.modules.embedders",),
        settings=("rows",),
    )
    def relp_lean(ctx: Ctx) -> Applied:
        rows = ctx.setting("relp_lean", "rows", 512, cast=int)
        if rows < 1:
            raise RefusalError(refuse("relp_lean", "rows", f"rows must be a positive row count, got {rows}"))
        _module_pinned("relp_lean", "protenix.model.modules.embedders")
        return Applied(lever="relp_lean", settings={"rows": rows}, sites=("RelativePositionEncoding.generate_relp",))

    @register(
        "diffusion_cond_chunk",
        family="chunk",
        exact="measured",
        replace=True,
        strategy=TABLE["diffusion_cond_chunk"]["strategy"],
        exact_reason=(
            "position-wise ops computed in row blocks change the GEMM shapes, so results may differ "
            "slightly from the original"
        ),
        applies=_none,
        description=(
            "computes DiffusionConditioning.prepare_cache in row blocks of <rows> tokens into one [N,N,c_z] output"
        ),
        preconditions=("sha256:protenix.model.modules.diffusion",),
        settings=("rows",),
    )
    def diffusion_cond_chunk(ctx: Ctx) -> Applied:
        rows = ctx.setting("diffusion_cond_chunk", "rows", 256, cast=int)
        if rows < 1:
            raise RefusalError(refuse("diffusion_cond_chunk", "rows", f"rows must be a positive row count, got {rows}"))
        _module_pinned("diffusion_cond_chunk", "protenix.model.modules.diffusion")
        return Applied(
            lever="diffusion_cond_chunk", settings={"rows": rows}, sites=("DiffusionConditioning.prepare_cache",)
        )

    @register(
        "conf_head_chunk",
        family="chunk",
        exact="measured",
        replace=True,
        strategy=TABLE["conf_head_chunk"]["strategy"],
        exact_reason=(
            "the PAE/PDE output layers computed in row blocks change the GEMM shapes, so results may differ "
            "slightly from the original"
        ),
        applies=_none,
        description=(
            "runs ConfidenceHead.memory_efficient_forward with the PAE/PDE output layers in row blocks of <rows> "
            "tokens, keeping logits on the CPU above 2000 tokens as the original does"
        ),
        preconditions=("sha256:protenix.model.modules.confidence",),
        settings=("rows",),
    )
    def conf_head_chunk(ctx: Ctx) -> Applied:
        rows = ctx.setting("conf_head_chunk", "rows", 256, cast=int)
        if rows < 1:
            raise RefusalError(refuse("conf_head_chunk", "rows", f"rows must be a positive row count, got {rows}"))
        _module_pinned("conf_head_chunk", "protenix.model.modules.confidence")
        return Applied(
            lever="conf_head_chunk", settings={"rows": rows}, sites=("ConfidenceHead.memory_efficient_forward",)
        )


def _rec():
    return _STATE.get("record")


def _event(kind: str, lever: str, text: str = "") -> None:
    """Record that an optimization ran, fell back or was skipped for the current item."""
    rec = _rec()
    if rec is None or (kind != "fallback" and lever not in rec.levers):
        return
    try:
        if kind == "mark":
            rec.mark(lever, unit=_STATE.get("unit"), detail=text)
        elif kind == "fallback":
            rec.fallback(lever, text, unit=_STATE.get("unit"))
        else:
            rec.skip(lever, text, unit=_STATE.get("unit"))
    except ValueError as e:
        rec.note(f"{lever}: {kind} event outside a prediction ({text}): {e}")


def _mark(lever: str, detail: str = "") -> None:
    _event("mark", lever, detail)


def _fallback(lever: str, reason: str) -> None:
    _event("fallback", lever, reason)


def _skip(lever: str, reason: str) -> None:
    _event("skip", lever, reason)


def _stage_release() -> bool:
    """Empty the CUDA cache, unless the `cache_release` policy says to skip it."""
    ctx = _STATE.get("ctx")
    rec = _rec()
    if ctx is not None and rec is not None and "cache_release" in rec.levers:
        return ALLOC.release(ctx, "stage", unit=_STATE.get("unit"))
    import torch

    torch.cuda.empty_cache()
    return True


# Accuracy label for chunked diffusion conditioning.
EXACT_DIFFUSION_COND_CHUNK = "band"
EXACT_DIFFUSION_COND_CHUNK_REASON = (
    "fp32 GEMM (up to 3840 tokens the runner's skip_amp.sample_diffusion keeps prepare_cache in fp32): the reduction "
    "order depends on the block size"
)


MSA_ZFREE_REASON = "frees each MSA block's pair input after its last use, without changing any computation"
DIFFCACHE_FREE_REASON = (
    "frees the diffusion sampling caches (pair_z, p_lm, c_l) when the confidence head starts, after their last use, "
    "without changing any computation"
)


def free_storage(t) -> int:
    """Free a tensor's storage in place and return the bytes released.

    The tensor keeps its shape but has no storage, so pass only tensors that are never read again.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001
        return 0
    if not torch.is_tensor(t):
        return 0
    st = t.untyped_storage()
    nb = int(st.nbytes())
    if nb > 0:
        st.resize_(0)
    return nb


def _outside_predict() -> bool:
    """Return whether `predict` has run before but is not running now."""
    return _STATE["unit"] is None and _STATE["units_seen"] > 0


def _free_dead(lever: str, t) -> int:
    return free_storage(t)


def _caller_may_hold(*seen_by: str) -> bool:
    """Return whether user code may hold a tensor that the model passes to the named parts."""
    if (watch := sys.modules.get(f"{__package__}.watch")) is None:
        return False
    if (model := watch.running_model()) is None:
        return True
    return any(m._forward_hooks or m._forward_pre_hooks for name in seen_by for m in getattr(model, name).modules())


def _install_msa_zfree() -> Callable[[], None]:
    """Patch MSABlock to free its input pair tensor once the block has built the new z."""
    import importlib
    import torch

    mod = importlib.import_module("protenix.model.modules.pairformer")
    cls, mcls = mod.MSABlock, mod.MSAModule
    stock, mstock = cls.forward, mcls.forward
    for name in ("outer_product_mean_msa", "pair_stack"):
        if name not in cls.__init__.__code__.co_names:
            raise RefusalError(
                refuse(
                    "msa_zfree",
                    "protenix.model.modules.pairformer",
                    f"MSABlock no longer uses {name!r}, so the points where its pair input can be freed were not found",
                )
            )
    tally = {"unit": object(), "bytes": 0, "blocks": 0, "calls": 0}
    inner = set()  # Running blocks whose input comes from the previous block.

    def _unit_sync():
        u = _STATE.get("unit")
        if tally["unit"] != u:
            tally.update(unit=u, bytes=0, blocks=0, calls=0)

    def forward(self, m, z, *args, _stock=stock, **kwargs):
        _unit_sync()
        tally["calls"] += 1
        if not torch.is_tensor(z) or torch.is_grad_enabled():
            _skip("msa_zfree", "autograd enabled or no pair tensor: nothing released")
            return _stock(self, m, z, *args, **kwargs)
        if self not in inner and _caller_may_hold("msa_module", "template_embedder"):
            _skip("msa_zfree", "the caller may still hold the pair tensor")
            return _stock(self, m, z, *args, **kwargs)
        pending = [z]

        def release(_mod, a, k):  # Runs before msa_stack or pair_stack, once the input z is no longer read.
            if not pending:
                return None
            z_in = pending.pop()
            z_new = (
                k.get("z") if "z" in k else next((t for t in a if torch.is_tensor(t) and t.shape == z_in.shape), None)
            )
            if torch.is_tensor(z_new) and z_new.untyped_storage().data_ptr() == z_in.untyped_storage().data_ptr():
                _skip("msa_zfree", "the residual add returned the input's storage: nothing to release")
                return None
            nb = _free_dead("msa_zfree", z_in)
            tally["bytes"] += nb
            tally["blocks"] += 1
            _mark("msa_zfree", f"blocks={tally['blocks']} released_bytes={tally['bytes']}")
            return None

        handles = [self.pair_stack.register_forward_pre_hook(release, with_kwargs=True)]
        ms = getattr(self, "msa_stack", None)
        if ms is not None and not getattr(self, "is_last_block", False):
            # The last block does not call msa_stack.
            handles.append(ms.register_forward_pre_hook(release, with_kwargs=True))
        try:
            return _stock(self, m, z, *args, **kwargs)
        finally:
            for h in handles:
                h.remove()
            pending.clear()

    def module_forward(self, *a, _stock=mstock, **k):
        inner.update(list(getattr(self, "blocks", ()))[1:])
        try:
            out = _stock(self, *a, **k)
        finally:
            inner.clear()
        _unit_sync()
        if tally["calls"] == 0:
            _skip("msa_zfree", "the MSA blocks did not run on this input (no MSA features)")
        return out

    forward.__wrapped__ = stock
    module_forward.__wrapped__ = mstock
    cls.forward = forward
    mcls.forward = module_forward

    def undo():
        setattr(cls, "forward", stock)
        setattr(mcls, "forward", mstock)

    return undo


def _install_diffcache_free() -> Callable[[], None]:
    """Free the diffusion caches when the confidence head starts, after sampling has ended."""
    import importlib
    import weakref
    import torch

    # Freeing the caches is only known to be safe with the pinned protenix.py.
    _module_pinned("diffcache_free", "protenix.model.protenix")
    PX = importlib.import_module("protenix.model.protenix")
    DM = importlib.import_module("protenix.model.modules.diffusion")
    TF = importlib.import_module("protenix.model.modules.transformer")
    ccls, ecls, pcls = DM.DiffusionConditioning, TF.AtomAttentionEncoder, PX.Protenix
    c_prev, e_prev, p_prev = ccls.prepare_cache, ecls.prepare_cache, pcls.run_confidence_head
    held: List[Any] = []

    def remember(out):
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if torch.is_tensor(t) and t.is_cuda and not torch.is_grad_enabled() and not _caller_may_hold():
                held.append(weakref.ref(t))
        return out

    def cond_prepare_cache(self, *a, _prev=c_prev, **k):
        return remember(_prev(self, *a, **k))

    def enc_prepare_cache(self, *a, _prev=e_prev, **k):
        return remember(_prev(self, *a, **k))

    def run_confidence_head(self, *a, _prev=p_prev, **k):
        alive = [t for t in (r() for r in held) if t is not None]
        held.clear()
        nb = sum(_free_dead("diffcache_free", t) for t in alive)
        del alive
        if nb == 0:
            _skip(
                "diffcache_free",
                "no diffusion cache alive at the confidence head (shared-variable cache off, or already released)",
            )
        else:
            _mark("diffcache_free", f"released_bytes={nb}")
        return _prev(self, *a, **k)

    cond_prepare_cache.__wrapped__ = c_prev
    enc_prepare_cache.__wrapped__ = e_prev
    run_confidence_head.__wrapped__ = p_prev
    cond_prepare_cache._big = getattr(c_prev, "_big", False)
    ccls.prepare_cache = cond_prepare_cache
    ecls.prepare_cache = enc_prepare_cache
    pcls.run_confidence_head = run_confidence_head

    def undo():
        setattr(ccls, "prepare_cache", c_prev)
        setattr(ecls, "prepare_cache", e_prev)
        setattr(pcls, "run_confidence_head", p_prev)
        held.clear()

    return undo


def _install_relp_lean(rows: int) -> Callable[[], None]:
    import torch
    import torch.nn.functional as F

    mod = _module_pinned("relp_lean", "protenix.model.modules.embedders")
    cls = mod.RelativePositionEncoding
    stock = cls.generate_relp

    def generate_relp(self, input_feature_dict, _rows=rows):
        """Compute `relp` in fp32 row blocks (follows embedders.py:150-201)."""
        from . import _relp as RL

        with torch.no_grad():
            asym_id = input_feature_dict["asym_id"]
            n = asym_id.shape[-1]
            out = torch.empty(
                asym_id.shape[:-1] + (n, n, RL.relp_width(self)), dtype=torch.float32, device=asym_id.device
            )
            for i in range(0, n, _rows):
                j = min(i + _rows, n)
                RL.relp_rows_into(self, input_feature_dict, i, j, out[..., i:j, :, :])
            input_feature_dict["relp"] = out
        _mark("relp_lean", f"rows={_rows} n={n}")
        return input_feature_dict

    generate_relp.__wrapped__ = stock
    cls.generate_relp = generate_relp
    return lambda: setattr(cls, "generate_relp", stock)


def _install_recycle_carry(park: str) -> Callable[[], None]:
    """Patch the trunk so RecycleCarry holds z_init between recycles.

    This is Protenix.get_pairformer_output (protenix.py:170-303 of the pinned wheel, stock/PINS.json
    model_files) transcribed line for line, with z_init optionally offloaded to host memory.

    The rest is upstream's own code.
    """
    import torch
    import torch.nn.functional as F
    from opt_core.mem import ckpt as CK

    mod = _module_pinned("recycle_carry", "protenix.model.protenix")
    cls = mod.Protenix
    stock = cls.get_pairformer_output

    def get_pairformer_output(
        self,
        input_feature_dict,
        N_cycle,
        inplace_safe=False,
        chunk_size=None,
        mc_dropout=False,
        mc_dropout_rate=0.4,
        _park=park,
    ):
        if _outside_predict():
            return stock(self, input_feature_dict, N_cycle, inplace_safe, chunk_size, mc_dropout, mc_dropout_rate)
        if self.train_confidence_only:
            self.input_embedder.eval()
            self.template_embedder.eval()
            self.msa_module.eval()
            self.pairformer_stack.eval()
        s_inputs = self.input_embedder(input_feature_dict, inplace_safe=False, chunk_size=chunk_size)
        z_constraint = None
        if "constraint_feature" in input_feature_dict:
            z_constraint = self.constraint_embedder(input_feature_dict["constraint_feature"])
        s_init = self.linear_no_bias_sinit(s_inputs)
        z_init = self.linear_no_bias_zinit1(s_init)[..., None, :] + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        if inplace_safe:
            z_init += self.relative_position_encoding(input_feature_dict["relp"])
            z_init += self.linear_no_bias_token_bond(input_feature_dict["token_bonds"].unsqueeze(dim=-1))
            if z_constraint is not None:
                z_init += z_constraint
        else:
            z_init = z_init + self.relative_position_encoding(input_feature_dict["relp"])
            z_init = z_init + self.linear_no_bias_token_bond(input_feature_dict["token_bonds"].unsqueeze(dim=-1))
            if z_constraint is not None:
                z_init = z_init + z_constraint
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)
        carry = CK.carry_of(_STATE["ctx"])
        with torch.inference_mode(False):
            carry.hold(z_init=z_init)  # With `park='host'`, offload z_init to a host buffer kept between items.
        del z_init
        for cycle_no in range(N_cycle):
            with torch.set_grad_enabled(
                self.training and (not self.train_confidence_only) and cycle_no == (N_cycle - 1)
            ):
                z_init_dev = carry.get("z_init")  # Fresh device copy of z_init, deleted once z is updated.
                if mc_dropout:
                    z = z_init_dev + F.dropout(self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z)), p=self.configs.mc_dropout_rate)
                else:
                    z = z_init_dev + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
                del z_init_dev
                if inplace_safe:
                    if self.template_embedder.n_blocks > 0:
                        z += self.template_embedder(
                            input_feature_dict,
                            z,
                            triangle_multiplicative=self.configs.triangle_multiplicative,
                            triangle_attention=self.configs.triangle_attention,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                    z = self.msa_module(
                        input_feature_dict,
                        z,
                        s_inputs,
                        pair_mask=None,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                else:
                    if self.template_embedder.n_blocks > 0:
                        z = z + self.template_embedder(
                            input_feature_dict,
                            z,
                            triangle_multiplicative=self.configs.triangle_multiplicative,
                            triangle_attention=self.configs.triangle_attention,
                            inplace_safe=inplace_safe,
                            chunk_size=chunk_size,
                        )
                    z = self.msa_module(
                        input_feature_dict,
                        z,
                        s_inputs,
                        pair_mask=None,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        inplace_safe=inplace_safe,
                        chunk_size=chunk_size,
                    )
                s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                s, z = self.pairformer_stack(
                    s,
                    z,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
                carry.seam(cycle_no)
        _mark(
            "recycle_carry", f"park={_park} cycles={N_cycle} held={carry.record['held'].get('z_init', {}).get('bytes')}"
        )
        if self.train_confidence_only:
            self.input_embedder.train()
            self.template_embedder.train()
            self.msa_module.train()
            self.pairformer_stack.train()
        return s_inputs, s, z

    get_pairformer_output.__wrapped__ = stock
    cls.get_pairformer_output = get_pairformer_output
    return lambda: setattr(cls, "get_pairformer_output", stock)


def _install_diffusion_cond_chunk(rows: int) -> Callable[[], None]:
    """Patch DiffusionConditioning to build its pair cache in row blocks.

    Follows prepare_cache (diffusion.py:86-107).
    """
    import torch
    from opt_core.mem import chunk as CHUNK

    mod = _module_pinned("diffusion_cond_chunk", "protenix.model.modules.diffusion")
    cls = mod.DiffusionConditioning
    stock = cls.prepare_cache
    for name in ("relpe", "layernorm_z", "linear_no_bias_z", "transition_z1", "transition_z2"):
        if name not in cls.__init__.__code__.co_names:
            raise RefusalError(
                refuse(
                    "diffusion_cond_chunk",
                    "protenix.model.modules.diffusion",
                    f"DiffusionConditioning no longer uses {name!r}, so the bundled patch does not apply",
                )
            )

    def prepare_cache(self, relp_feature, z_trunk, inplace_safe=False, _rows=rows):
        if _outside_predict():
            return stock(self, relp_feature, z_trunk, inplace_safe)

        def block(z_blk, i0, i1):
            p = torch.cat([z_blk, self.relpe(relp_feature[..., i0:i1, :, :])], dim=-1)
            p = self.linear_no_bias_z(self.layernorm_z(p))
            p += self.transition_z1(p)
            p += self.transition_z2(p)
            return p

        fp32_site = z_trunk.dtype == torch.float32 and not CHUNK.autocast_active(z_trunk.device.type)
        if not fp32_site and not _STATE.get("diffusion_cond_chunk_bf16_seen"):
            _STATE["diffusion_cond_chunk_bf16_seen"] = True
        return CHUNK.chunk_rows(
            block,
            z_trunk,
            -3,
            _rows,
            exact=EXACT_DIFFUSION_COND_CHUNK,
            reason=EXACT_DIFFUSION_COND_CHUNK_REASON,
            record=_rec(),
            with_offsets=True,
            lever="diffusion_cond_chunk",
            site="DiffusionConditioning.prepare_cache",
        )

    prepare_cache.__wrapped__ = stock
    cls.prepare_cache = prepare_cache
    return lambda: setattr(cls, "prepare_cache", stock)


def _install_conf_head_chunk(rows: int) -> Callable[[], None]:
    """Patch ConfidenceHead to compute the PAE and PDE heads in row blocks.

    Follows memory_efficient_forward (confidence.py:258-348).
    """
    import torch
    from opt_core.mem import chunk as CHUNK

    mod = _module_pinned("conf_head_chunk", "protenix.model.modules.confidence")
    cls = mod.ConfidenceHead
    stock = cls.memory_efficient_forward
    one_hot, broadcast_token_to_atom = mod.one_hot, mod.broadcast_token_to_atom
    reason = "fp32 GEMM (the heads run with autocast off): the reduction order depends on the block size"

    def memory_efficient_forward(
        self,
        input_feature_dict,
        s_trunk,
        z_pair,
        pair_mask,
        x_pred_rep_coords,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        _rows=rows,
    ):
        if _outside_predict():
            return stock(
                self, input_feature_dict, s_trunk, z_pair, pair_mask, x_pred_rep_coords, triangle_multiplicative,
                triangle_attention, inplace_safe, chunk_size,
            )
        with torch.amp.autocast("cuda", enabled=False):
            x_pred_rep_coords = x_pred_rep_coords.to(torch.float32)
            distance_pred = torch.cdist(x_pred_rep_coords, x_pred_rep_coords)
        if inplace_safe:
            z_pair += self.linear_no_bias_d(
                one_hot(x=distance_pred, lower_bins=self.lower_bins, upper_bins=self.upper_bins)
            )
            z_pair += self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))
        else:
            z_pair = z_pair + self.linear_no_bias_d(
                one_hot(x=distance_pred, lower_bins=self.lower_bins, upper_bins=self.upper_bins)
            )
            z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance_pred.unsqueeze(dim=-1))
        s_single, z_pair = self.pairformer_stack(
            s_trunk,
            z_pair,
            pair_mask,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        s_single = s_single.to(torch.float32)
        atom_to_token_idx = input_feature_dict["atom_to_token_idx"]
        atom_to_tokatom_idx = input_feature_dict["atom_to_tokatom_idx"]
        n = z_pair.shape[-2]
        # Above 2000 tokens, upstream keeps PAE/PDE logits on the CPU (confidence.py:229-233).
        big = (not self.training) and n > 2000
        with torch.amp.autocast("cuda", enabled=False):

            def pae_rows(z_blk, i0, i1):
                return self.linear_no_bias_pae(self.pae_ln(z_blk.to(torch.float32)))

            def pde_rows(z_blk, i0, i1):
                return self.linear_no_bias_pde(
                    self.pde_ln(z_blk.to(torch.float32) + z_pair[..., :, i0:i1, :].transpose(-2, -3).to(torch.float32))
                )

            outs = {}
            for name, fn, lin in (
                ("pae", pae_rows, self.linear_no_bias_pae),
                ("pde", pde_rows, self.linear_no_bias_pde),
            ):
                out = (
                    torch.empty(z_pair.shape[:-1] + (lin.weight.shape[0],), dtype=torch.float32, device="cpu")
                    if big
                    else None
                )
                outs[name] = CHUNK.chunk_rows(
                    fn,
                    z_pair,
                    -3,
                    _rows,
                    exact="band",
                    reason=reason,
                    record=_rec(),
                    out=out,
                    with_offsets=True,
                    lever="conf_head_chunk",
                    site=f"ConfidenceHead.{name}",
                )
            pae_pred, pde_pred = outs["pae"], outs["pde"]
            a = broadcast_token_to_atom(x_token=s_single, atom_to_token_idx=atom_to_token_idx)
            plddt_pred = torch.einsum("...nc,ncb->...nb", self.plddt_ln(a), self.plddt_weight[atom_to_tokatom_idx])
            resolved_pred = torch.einsum(
                "...nc,ncb->...nb", self.resolved_ln(a), self.resolved_weight[atom_to_tokatom_idx]
            )
        if big:
            _stage_release()  # Upstream calls empty_cache() here (confidence.py:347).
        return plddt_pred, pae_pred, pde_pred, resolved_pred

    memory_efficient_forward.__wrapped__ = stock
    cls.memory_efficient_forward = memory_efficient_forward
    return lambda: setattr(cls, "memory_efficient_forward", stock)


def _base_table():
    """Return this kit's modes other than `big` as a ModeTable."""
    return CORE_MODES.ModeTable(modes=tuple(m for m in M.MODES if m != MODE), default=M.DEFAULT_MODE)


def route_opt_out(rep: Optional[dict]) -> Optional[str]:
    """Return the `--allow-partial` equivalent for runs activated by environment variable, else None."""
    from . import stack as S

    return f"{S.ENV_ALLOW_PARTIAL}=1" if (rep or {}).get("trigger") else None


def rowpair_switches(P: int) -> Dict[str, bool]:
    """Return {name: False} for optimizations replaced by row-sharded code when P > 1."""
    from . import ngpu as NGPU

    return {lv: False for lv in NGPU.SUPERSEDED_LEVERS} if int(P) > 1 else {}


def line_tier(levers) -> str:
    """Return the combined accuracy class of the given optimizations."""
    from opt_core.mem import record as REC

    return REC.compose_exact(TABLE[lv]["class"] for lv in levers if lv in TABLE)


SETTINGS_ONLY = ("expandable_segments", "cache_release", "chunk_pair", "trimul_torch")


def arm(
    res: M.Resolution,
    environ=None,
    *,
    allow_partial: bool = False,
    opt_out: Optional[str] = None,
    switches: Optional[Dict[str, bool]] = None,
) -> dict:
    """Select the memory optimizations and configure the allocator."""
    if _STATE.get("record") is not None:
        return fields()
    comp = compose() if environ is None else compose(environ)
    _register_kit_levers()
    environ = os.environ if environ is None else environ
    hooks = {"recycle_carry": {"device": "cuda", "carried": ["z_init"]}}
    settings = line_settings(environ)
    sel = dict(rowpair_switches(comp["gates"]["rowpair_world"]))
    from . import ablation as A  # Turns off optimizations named in MODEL_OPT_LEVERS_OFF.

    sel.update(A.switches(getattr(res, "ablated", ()) or (), LINE))
    asked = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", "")).replace(" ", "")
    if custom_allocator() or "cudaMallocAsync" in asked:
        sel["expandable_segments"] = False  # Only PyTorch's native allocator has expandable segments.
    elif "expandable_segments:False" in asked and sel.get("expandable_segments", True):
        LOST.go_on(f"[{TAG}]", MODE, {"expandable_segments": "PyTorch's allocator settings turn it off"})
        sel["expandable_segments"] = False
    sel.update(switches or {})
    sel = dict(sorted(sel.items()))
    ctx = Ctx(
        prefix=FLAG_PREFIX,
        tag=TAG,
        framework="torch",
        hooks=hooks,
        settings=settings,
        environ=environ,
        graphs=False,
        extra={
            "line": comp["line"],
            "arm": comp["arm"],
            "n_token": comp["size"]["n_token"],
            "n_token_source": comp["size"]["source"],
            "gates": {k: v for k, v in comp["gates"].items() if k != "off_by_property"},
            "off_by_property": dict(comp["gates"]["off_by_property"]),
        },
        **({"opt_out": opt_out} if opt_out else {}),
    )
    _, bline = COMPOSE.compose_big(
        _base_table(), base=BASE_MODE, levers=comp["levers"], drop=comp["drop"], tier=line_tier(comp["levers"])
    )
    try:
        rec = mem_apply(bline, ctx, base=None, strict=True, switches=sel or None, allow_partial=bool(allow_partial))
    except Refused as e:
        rec = e.record
        names = "; ".join(f"{r.lever}: {r.precondition}: {r.reason}" for r in rec.refused)
        edited = all(r.precondition.startswith("sha256.") for r in rec.refused)
        if edited and not switches and rowpair_world(environ) == 1:
            LOST.go_on(f"[{TAG}]", MODE, {"its memory savings that rely on the original code": names})
            _STATE["edited"], off = True, {name: False for name in LINE if name not in SETTINGS_ONLY}
            return arm(res, environ, allow_partial=allow_partial, opt_out=opt_out, switches=off)
        raise BigError(f"cannot enable big mode: {names}") from None
    _STATE.update(record=rec, ctx=ctx)
    return fields()


# Kernel package that upstream imports lazily for attention and TriMul.
STOCK_ATTENTION_PACKAGE = "cuequivariance_torch"


def preload_stock_attention() -> dict:
    """Import the upstream attention package now, since a lazy import inside the trunk is slower."""
    import importlib
    import time

    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "package": STOCK_ATTENTION_PACKAGE,
                "preloaded": False,
                "reason": "no CUDA device (nothing to preload for)",
            }
    except Exception as e:  # noqa: BLE001
        return {
            "package": STOCK_ATTENTION_PACKAGE,
            "preloaded": False,
            "reason": f"torch unavailable: {type(e).__name__}",
        }
    t0 = time.time()
    try:
        importlib.import_module(STOCK_ATTENTION_PACKAGE)
    except Exception as e:  # noqa: BLE001  # Upstream imports it again on first use and reports any error.
        if is_oom(e):
            raise
        return {"package": STOCK_ATTENTION_PACKAGE, "preloaded": False, "reason": f"{type(e).__name__}: {e}"}
    return {"package": STOCK_ATTENTION_PACKAGE, "preloaded": True, "seconds": round(time.time() - t0, 1)}


def apply(runner, res: M.Resolution) -> dict:
    """Set configs and install method patches on a built runner."""
    if _STATE.get("record") is None:
        try:
            from . import stack as S

            rep = S.status()
            arm(res, allow_partial=bool(rep.get("allow_partial")), opt_out=route_opt_out(rep))
        except BigError as e:
            from .stack import ActivationError

            raise ActivationError(str(e))
    rec, ctx = _STATE["record"], _STATE["ctx"]
    from .stack import ActivationError

    configs = getattr(runner, "configs", None)
    if configs is None:
        raise ActivationError(
            "big: the Protenix runner has no `configs` attribute (chunk_pair needs it to set infer_setting fields)"
        )
    _STATE["stock_attention_preload"] = preload_stock_attention()
    applied, replaced, installed, undo = {}, {}, {}, []
    try:
        for a in rec.applied:
            s = dict(a.settings)
            if a.lever == "chunk_pair":
                preset = {k: v for k, v in s.items() if k.startswith("infer_setting.")}
                for key, value in preset.items():
                    replaced[key] = _cfg_set(configs, key, value, "chunk_pair")
                    applied[key] = value
                installed[a.lever] = preset
            elif a.lever == "trimul_torch":
                replaced["triangle_multiplicative"] = _cfg_set(
                    configs, "triangle_multiplicative", "torch", "trimul_torch"
                )
                applied["triangle_multiplicative"] = "torch"
                mcfg = getattr(getattr(runner, "model", None), "configs", None)
                if mcfg is not None and mcfg is not configs:
                    _cfg_set(mcfg, "triangle_multiplicative", "torch", "trimul_torch")
                installed[a.lever] = {"triangle_multiplicative": "torch"}
            elif a.lever == "drop_bond_mask":
                installed[a.lever] = {}
            elif a.lever == "relp_lean":
                undo.append(_install_relp_lean(int(s["rows"])))
                installed[a.lever] = s
            elif a.lever == "recycle_carry":
                _module_pinned("recycle_carry", "protenix.model.protenix")
                undo.append(_install_recycle_carry(str(s["park"])))
                installed[a.lever] = {k: s[k] for k in ("park", "flush", "pin_max_gb") if k in s}
            elif a.lever == "diffusion_cond_chunk":
                undo.append(_install_diffusion_cond_chunk(int(s["rows"])))
                installed[a.lever] = s
            elif a.lever == "conf_head_chunk":
                undo.append(_install_conf_head_chunk(int(s["rows"])))
                installed[a.lever] = s
            elif a.lever == "msa_zfree":
                undo.append(_install_msa_zfree())
                installed[a.lever] = {}
            elif a.lever == "diffcache_free":
                undo.append(_install_diffcache_free())
                installed[a.lever] = {}
            else:
                installed[a.lever] = s  # Allocator settings, already applied by mem_apply.
    except RefusalError as e:
        for fn in reversed(undo):
            fn()
        raise ActivationError(
            f"big mode cannot be enabled: {e.refusal.lever}: {e.refusal.precondition}: {e.refusal.reason}"
        )
    _STATE.update(installed=installed, undo=undo, memory={"applied": applied, "replaced": replaced})
    _attach_predict(runner)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        CORE_R.emit(line())
    return {"applied": applied, "replaced": replaced}


def _attach_predict(runner) -> None:
    """Wrap this runner's predict to open and close a per-item record."""
    bound = runner.predict

    @functools.wraps(getattr(bound, "__func__", bound))
    def predict(data, *a, **kw):
        unit = before_predict(runner, data)
        try:
            return bound(data, *a, **kw)
        finally:
            after_predict(unit)

    predict.__wrapped__ = bound
    runner.predict = predict


def before_predict(runner, data) -> Optional[str]:
    """Start per-item bookkeeping, drop `bond_mask`, and recheck settings and size gates."""
    rec = _rec()
    if rec is None:
        return None
    name = data.get("sample_name") if isinstance(data, dict) else None
    unit = str(name if name is not None else f"item{_STATE['units_seen']}")
    if unit in rec.units:
        unit = f"{unit}#{_STATE['units_seen']}"
    _STATE["units_seen"] += 1
    rec.unit_begin(unit)
    _STATE["unit"] = unit
    inst = _STATE.get("installed") or {}
    feats = data.get("input_feature_dict") if isinstance(data, dict) else None
    if getattr(getattr(runner, "model", None), "N_cycle", None) == 0:
        _skip("msa_zfree", "N_cycle is 0, so the trunk does not run")
    if "drop_bond_mask" in inst:
        if isinstance(feats, dict) and "bond_mask" in feats:
            t = feats.pop("bond_mask")
            _mark("drop_bond_mask", f"dropped {tuple(getattr(t, 'shape', ()))} {getattr(t, 'dtype', '')}")
        else:
            _skip("drop_bond_mask", "the input has no bond_mask")
    configs = getattr(runner, "configs", None)
    for lever in ("chunk_pair", "trimul_torch"):
        if lever in inst:
            cfg = (
                (getattr(getattr(runner, "model", None), "configs", None) or configs)
                if lever == "trimul_torch"
                else configs
            )
            want = dict(inst[lever])
            have = {k: _cfg_get(cfg, k) for k in want}
            if have == want:
                _mark(lever, ",".join(f"{k}={v}" for k, v in have.items()))
            else:
                _fallback(lever, f"expected configs {want}, got {have}")
    _size_check(data, feats)
    return unit


def _size_check(data, feats) -> None:
    """Log when the actual and estimated token counts fall on opposite sides of a threshold."""
    rec = _rec()
    comp = _STATE.get("composition") or {}
    n = None
    if isinstance(data, dict):
        n = data.get("N_token")
        if n is None and isinstance(feats, dict) and "residue_index" in feats:
            n = getattr(feats["residue_index"], "shape", [None])[-1]
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    if rec is None or not comp:
        return
    if n is None:
        rec.note(f"size_gate: could not read N_token for input {_STATE.get('unit')}, skipping its size check")
    est = comp["size"]["n_token"]
    g = comp["gates"]
    crossed: List[str] = []
    kept: List[str] = []
    if n is not None:
        e = -1 if est is None else est
        for gname, thr, members in (
            ("memory", g.get("memory_gate_tokens", MEMORY_GATE_TOKENS), MEMORY_GATED_LEVERS),
            ("trimul_torch", g["trimul_gate_tokens"], ("trimul_torch",)),
        ):
            side_est, side_run = e > thr, n > thr
            if side_est != side_run:
                crossed.append(
                    f"{gname} threshold {thr}: run sized as {est if est is not None else 'unsized'} "
                    f"({comp['size']['source']}), input has N_token={n}"
                )
                kept += [f"{lv} {'on' if lv in rec.levers else 'off'}" for lv in members]
    entry = {"unit": _STATE.get("unit"), "n_token": n, "estimate": est, "crossed": crossed, "kept": kept}
    rec.extra.setdefault("size_checks", []).append(entry)
    if crossed:
        rec.note(f"size_gate: {'; '.join(crossed)}")
        _STATE.setdefault("size_gate_crossings", []).append(entry)
        from . import report as R

        if est is not None and est > n:
            R.log(
                R.note_line(
                    f"input {_STATE.get('unit')} (N_token={n}) would get other optimizations if run on its own, but "
                    f"keeps those of this run: {', '.join(kept)}"
                )
            )
        else:
            R.log(
                R.note_line(
                    f"input {_STATE.get('unit')} ({n} tokens) runs without some of big's memory savings. If it runs "
                    f"out of memory, set {N_TOKEN_ENV}={n}"
                )
            )


def after_predict(unit: Optional[str]) -> None:
    rec = _rec()
    if rec is None or unit is None:
        return
    ctx = _STATE.get("ctx")
    if ctx is not None:
        ALLOC.release(ctx, "unit", unit=unit)
    rec.unit_end(unit)
    _STATE["unit"] = None


def fields() -> Optional[dict]:
    """Return the report's `big` block, or None outside the mode."""
    rec, comp = _rec(), _STATE.get("composition")
    if rec is None or comp is None:
        return None
    block = rec.manifest_block()
    return {
        "line": comp["line"],
        "arm": comp["arm"],
        "base": comp["base"],
        "base_arm": comp["base_arm"],
        "n_token_estimate": comp["size"]["n_token"],
        "n_token_source": comp["size"]["source"],
        "input": comp["size"]["input"],
        "per_item": comp["size"]["per_item"],
        "unsized": comp["size"]["unsized"],
        "gates": {k: v for k, v in comp["gates"].items() if k != "off_by_property"},
        "off_by_property": dict(comp["gates"]["off_by_property"]),
        "stock_attention_preload": _STATE.get("stock_attention_preload"),
        "levers": list(rec.levers),
        "refused": [r.as_dict() for r in rec.refused],
        "off_by_flag": list(rec.off_by_flag),
        "on_by_flag": list(rec.on_by_flag),
        "exact": rec.exact,
        "exact_per_lever": rec.exact_per_lever,
        "allocator": dict(rec.allocator_settings or {}),
        "installed": dict(_STATE.get("installed") or {}),
        "size_checks": list(rec.extra.get("size_checks") or []),
        "size_gate_crossings": list(_STATE.get("size_gate_crossings") or []),
        "excused_by_property": dict(_STATE.get("excused") or {}),
        "gate": _STATE.get("gate"),
        "record": block,
    }


def line() -> str:
    """Format the BIG log line."""
    f = fields() or {}
    names = lambda xs: [x if isinstance(x, str) else x.get("lever", "?") for x in (xs or [])] or None
    return (
        CORE_R.prefix(TAG)
        + " BIG "
        + CORE_R.kv(
            ("line", f.get("line")),
            ("tokens", f.get("n_token_estimate") if f.get("n_token_estimate") is not None else "-"),
            ("source", f.get("n_token_source")),
            ("base", f.get("base")),
            ("arm", f.get("arm")),
            ("levers", f.get("levers") or "-"),
            ("exact", f.get("exact")),
            ("refused", names(f.get("refused"))),
            ("off", f.get("off_by_flag") or None),
            ("on", f.get("on_by_flag") or None),
            ("property_off", sorted(f.get("off_by_property") or {}) or None),
            ("allocator", f.get("allocator") or None),
        )
    )


def exit_join(
    partial: List[str], reason: Optional[str], evidence: Dict[str, dict], allow_partial: bool, run_ok: bool
) -> Tuple[List[str], Optional[str]]:
    """Update the list of optimizations that did not run as expected in `big` mode."""
    rec, comp = _rec(), _STATE.get("composition")
    if rec is None or comp is None:
        return partial, reason
    off = comp["gates"]["off_by_property"]
    excused = {}
    kept = []
    for lv in partial:
        e = evidence.get(lv) or {}
        if lv in off and not e.get("fallback") and not e.get("served"):
            excused[lv] = {"why": off[lv], "gated": e.get("gated") or {}}
        else:
            kept.append(lv)
    if excused:
        _STATE["excused"] = excused
        reasons = [
            r for r in (reason or "").split("; ") if r and not any(r.startswith(f"{lv} served 0") for lv in excused)
        ]
        reason = "; ".join(reasons) or None
    partial = kept
    rc_in = CORE_R.EXIT_OK if run_ok else CORE_R.EXIT_FAIL
    gate = rec.exit_gate(rc_in, expect_units=bool(run_ok), allow_partial=bool(allow_partial))
    cen = gate.get("census") or {}
    crossings = list(_STATE.get("size_gate_crossings") or [])
    names: List[str] = []
    for lv in gate.get("partial") or []:
        units = [u for u, d in (cen.get("units") or {}).items() if lv in (d.get("partial") or [])]
        names += [f"{lv}@{u}" for u in units] or [f"{lv}:{'refused' if lv in rec.refused_names else 'unobserved'}"]
    gate = dict(gate, size_gate_crossings=crossings, excused_by_property=dict(excused))
    _STATE["gate"] = _json_safe(dict(gate, names=names))
    if names:
        partial = partial + [n for n in names if n not in partial]
        why = [f"big {lv}: {r}" for lv, r in (gate.get("reasons") or {}).items()]
        reason = "; ".join(x for x in ([reason] if reason else []) + why) or None
    return partial, reason


def _json_safe(obj):
    return json.loads(json.dumps(obj, default=str))


def lever_rows(mode: Optional[str], ablated=()) -> List[str]:
    """Return log lines for the memory optimizations, or [] outside the mode."""
    rec, comp = _rec(), _STATE.get("composition")
    if mode != MODE:
        return []
    from . import ablation as A

    abl = {n for n in (ablated or ()) if n in TABLE}
    out: List[str] = []
    gated_off = set((comp or {}).get("gates", {}).get("size_gated_off") or ())
    named = set() if "chunk_pair" in gated_off else {"chunk_pair"}
    if rec is not None:
        skip = {"chunk_pair"} | set(rec.drop) | abl
        out += [l for l in rec.lever_lines(TAG) if l.split(" name=", 1)[1].split(" ", 1)[0] not in skip]
        named |= set(rec.levers) | set(rec.refused_names) | set(rec.off_by_flag)
    for lever, row in TABLE.items():
        impl = row["impl"].split(" ", 1)[0]
        if lever in abl and lever != "chunk_pair":
            out.append(
                CORE_R.lever_line(
                    TAG, lever, "off", reason=A.REASON, impl=impl, origin=row["origin"], strategy=row["strategy"]
                )
            )
            continue
        if lever in named or lever in abl:
            continue
        if rec is None or comp is None:
            out.append(
                CORE_R.lever_line(
                    TAG, lever, "off", reason="not_armed", impl=impl, origin=row["origin"], strategy=row["strategy"]
                )
            )
        elif lever in gated_off:
            out.append(
                CORE_R.lever_line(
                    TAG,
                    lever,
                    "skipped",
                    ("gate", _gate_word(lever, comp)),
                    ("n", _sized_word(comp)),
                    reason="below_gate",
                    impl=impl,
                    origin=row["origin"],
                    strategy=row["strategy"],
                )
            )
        elif lever in comp["gates"]["off_by_property"]:
            out.append(
                CORE_R.lever_line(
                    TAG,
                    lever,
                    "off",
                    ("gate", _gate_word(lever, comp)),
                    reason="property_gate",
                    impl=impl,
                    origin=row["origin"],
                    strategy=row["strategy"],
                )
            )
        else:
            out.append(
                CORE_R.lever_line(
                    TAG, lever, "off", reason="not_applied", impl=impl, origin=row["origin"], strategy=row["strategy"]
                )
            )
    return out


def _gate_word(lever: str, comp: dict) -> str:
    g = comp["gates"]
    thr = (g.get("gates") or {}).get(lever)
    if thr is not None:
        return f"n_token<={thr}"
    if lever == "trimul_torch":
        return f"n_token<={g['trimul_gate_tokens']}"
    if lever in ROWPAIR_SITELESS:
        return "n_gpu<=1"
    if lever == "expandable_segments":
        return "graphs_on"
    return "gate"


def _sized_word(comp: dict):
    n = ((comp or {}).get("size") or {}).get("n_token")
    return n if n is not None else "unsized"


def exit_lines() -> List[str]:
    """Return the mode's exit log line, if any."""
    rec, gate = _rec(), _STATE.get("gate")
    if rec is None or gate is None:
        return []
    text = rec.exit_line(TAG, gate)
    return [text] if text else []


def report(rep: dict) -> Optional[dict]:
    """Return the `memory` record, or None outside this mode."""
    if (rep or {}).get("mode") != MODE:
        return None
    return rep.get("memory")


def attach_name() -> str:
    from . import stack

    return f"{stack.RUNNER_MODULE}.{stack.RUNNER_CLASS}.__init__"


def undo() -> List[str]:
    """Restore upstream methods and undo opt_core's own optimizations."""
    done = []
    for fn in reversed(_STATE.get("undo") or []):
        fn()
        done.append("patch")
    rec = _rec()
    if rec is not None:
        from opt_core.mem import undo as mem_undo

        try:
            done += mem_undo(rec)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            pass
    _STATE.update(
        record=None, ctx=None, unit=None, installed={}, undo=[], gate=None, excused={}, units_seen=0, memory=None
    )
    _STATE.pop("size_gate_crossings", None)
    _STATE.pop("stock_attention_preload", None)
    return done
