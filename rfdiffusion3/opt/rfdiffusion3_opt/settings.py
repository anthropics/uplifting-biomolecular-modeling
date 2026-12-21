"""Build upstream `rfd3 design` command lines and read their hydra overrides."""

from __future__ import annotations

from typing import Dict, List

BATCH_KEY = "diffusion_batch_size"
BATCH_DEFAULT = "8"  # Upstream's default batch size, as in rfdiffusion3.yaml:20.
CKPT_KEY = "ckpt_path"
INPUTS_KEY, OUT_DIR_KEY = "inputs", "out_dir"
COMPILE_KEY = "compile_model"
COMPILE_TOKEN = f"{COMPILE_KEY}=true"
# Accepted spellings of true, including those in OmegaConf's bool grammar.
_TRUE_SPELLINGS = ("true", "1", "yes", "on", "y", "t")


def kv_of(tokens) -> Dict[str, str]:
    if isinstance(tokens, dict):
        return dict(tokens)
    kv: Dict[str, str] = {}
    for tok in tokens or []:
        key, eq, value = str(tok).partition("=")
        if not eq:
            continue
        kv[key.lstrip("+~").strip()] = value
    return kv


def is_true(value) -> bool:
    if isinstance(value, bool):
        return value
    return value is not None and str(value).strip().lower() in _TRUE_SPELLINGS


def compile_requested(tokens_or_kv) -> bool:
    return is_true(kv_of(tokens_or_kv).get(COMPILE_KEY))


def line(tokens: List[str]) -> List[str]:
    return ["rfd3", "design"] + [str(t) for t in tokens]
