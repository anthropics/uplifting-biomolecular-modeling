"""Run the OpenDDE diffusion sampler under bf16 autocast on small inputs.

Upstream disables sampler autocast at or below 3,840 tokens. This re-enables it up to
`MODEL_OPT_SAMPLER_AMP_MAX_TOKENS`.
"""

from __future__ import annotations

import os
import sys

from opt_core import autoload

TARGET = "runner.inference"
FUNC = "update_inference_configs"
TAG = "opendde-opt"
LEVER = "sampler_amp"
WORDS = (LEVER,)
GATE_ENV = "MODEL_OPT_SAMPLER_AMP_MAX_TOKENS"
UPSTREAM_AMP_ABOVE = 3840
GATE_MAX = UPSTREAM_AMP_ABOVE
ABOVE_GATE = "above_gate"
STATS = {
    "installed": False,
    "armed": False,
    "calls": 0,
    "engaged": 0,
    "above_gate": 0,
    "upstream_amp": 0,
    "no_amp_dtype": 0,
    "gate": None,
    "last_n_token": None,
}


class ActivationError(RuntimeError):
    """Raised when `runner.inference` has no `update_inference_configs` to wrap."""


def gate() -> int:
    """Return the token count up to which this module enables autocast."""
    raw = (os.environ.get(GATE_ENV) or "").strip()
    if not raw:
        return GATE_MAX
    try:
        return max(0, int(raw))
    except ValueError:
        raise ValueError(f"{GATE_ENV}={raw!r}: expected a non-negative integer (tokens)") from None


def _dtype_word(configs) -> str:
    d = getattr(configs, "dtype", None)
    return str(d).lower() if d is not None else "bf16"


def decide(n_token: int, configs=None) -> str:
    if configs is not None and _dtype_word(configs) not in ("bf16", "bfloat16", "torch.bfloat16"):
        return "no_amp_dtype"
    if int(n_token) > UPSTREAM_AMP_ABOVE:
        return "upstream_amp"
    if int(n_token) > gate():
        return ABOVE_GATE
    return "engaged"


def make_wrapper(orig):
    def update_inference_configs(configs, n_token, *args, **kwargs):
        configs = orig(configs, n_token, *args, **kwargs)
        STATS["calls"] += 1
        STATS["gate"] = gate()
        STATS["last_n_token"] = int(n_token)
        d = decide(n_token, configs)
        STATS[d] += 1
        if d == "engaged":
            # Equivalent to setting OPENDDE_FORCE_SAMPLE_DIFFUSION_AMP=1, as in runner/inference.py:1511-1512.
            configs.skip_amp.sample_diffusion = False
        return configs

    update_inference_configs._sampler_amp = True
    update_inference_configs._orig = orig
    return update_inference_configs


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"


def install() -> None:
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    try:
        STATS["patch"] = autoload.patch_attr_at_import(TARGET, FUNC, make_wrapper, tag=TAG, name=LEVER)
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def fallbacks(planned) -> list:
    if LEVER not in planned:
        return []
    _sync()
    out = []
    if STATS.get("patch") is not None and TARGET in sys.modules and not STATS["installed"]:
        out.append(f"{LEVER}: {TARGET} is imported but {FUNC} is not patched (the patch did not run)")
    return out


def kit_stats() -> dict:
    _sync()
    d = {k: v for k, v in STATS.items() if k != "patch"}
    d["gate"] = STATS["gate"] if STATS["gate"] is not None else gate()
    return d


def _reset() -> None:
    for k in ("calls", "engaged", "above_gate", "upstream_amp", "no_amp_dtype"):
        STATS[k] = 0
    STATS["gate"] = None
    STATS["last_n_token"] = None
