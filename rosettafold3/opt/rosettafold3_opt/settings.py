"""Validate and build hydra `key=value` overrides that are passed unchanged to `rf3 fold`.

Upstream's sampling defaults apply unless overridden.
"""

from typing import Dict, List, Optional, Sequence

KEYS = ("n_recycles", "diffusion_batch_size", "num_steps", "early_stopping_plddt_threshold")
# Keys the kit writes for each run, rejected as user overrides.
RESERVED = {"inputs": "--input", "out_dir": "--out_dir", "ckpt_path": "--ckpt"}


def check(tokens: Optional[Sequence[str]]) -> List[str]:
    """Validate `key=value` override tokens and reject reserved keys."""
    if isinstance(tokens, (str, bytes)):
        raise ValueError(f"overrides must be a sequence of key=value tokens, not one string: {tokens!r}")
    out: List[str] = []
    for t in tokens or ():
        t = str(t)
        key = t.split("=", 1)[0].lstrip("+~")
        if "=" not in t or not key:
            raise ValueError(
                f"not a key=value override for rf3 fold: {t!r}. Use --input for the input file. Sampling keys include "
                f"{' '.join(f'{k}=…' for k in KEYS)}"
            )
        if key in RESERVED:
            raise ValueError(f"invalid override {t!r}: the kit sets {key}= from {RESERVED[key]}")
        out.append(t)
    return out


def hydra_value(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def parse_value(s: str):
    t = s.strip()
    if t.lower() in ("null", "~", "none"):
        return None
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def overrides(tokens: Optional[Sequence[str]] = None, seed: Optional[int] = None) -> List[str]:
    out = check(tokens)
    if seed is not None:
        refuse_double_seed(out)
        out.append(f"seed={int(seed)}")
    return out


def seed_tokens(tokens: Optional[Sequence[str]]) -> List[str]:
    return [str(t) for t in tokens or () if str(t).split("=", 1)[0].lstrip("+~") == "seed"]


def refuse_double_seed(tokens: Optional[Sequence[str]]):
    given = seed_tokens(tokens)
    if given:
        raise ValueError(f"override {given[0]!r} cannot be used with --seeds. Use either seed=<s> or --seeds S[,S...].")


def upstream_defaults() -> Dict[str, object]:
    from . import stack

    cli = stack.pins()["settings"]["cli_defaults"]
    return {k: cli[k] for k in KEYS}


def describe(tokens: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Return upstream's sampling defaults overlaid with the caller's overrides."""
    toks = check(tokens)
    eff: Dict[str, object] = dict(upstream_defaults())
    for t in toks:
        k, v = t.split("=", 1)
        k = k.lstrip("+~")
        if k in eff:
            eff[k] = parse_value(v)
    return {**eff, "overrides": list(toks)}
