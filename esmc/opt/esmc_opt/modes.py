"""Modes, checkpoint variants and batch-size regimes for ESM C."""

from __future__ import annotations

from typing import Optional

from . import registry

MODES = ("off", "exact")
DEFAULT_MODE = "exact"
STOCK_MODES = ("off",)
VARIANTS = ("300m", "600m", "6b")
REGIMES = ("b1", "batched")
DEFAULT_REGIME = "b1"

# Optimizations that each mode enables, in the order they are applied.
KIT_MODES = {
    "off": (),
    "exact": ("pipe", "fused"),
}

ROUTE_WORDS = {"off": "stock", "exact": "exact"}

# Mode `off` keeps upstream's default of flash attention, since SDPA can give different results.
STOCK_USE_FLASH_ATTN = {"b1": True, "batched": True}
STOCK_RULE_NAMES = {"b1": "stock-b1", "batched": "stock-batched"}


def call_rule(mode: str, regime: Optional[str] = None) -> Optional[str]:
    """Return the label to report if this mode and regime disable flash attention, else None."""
    m, rg = check_mode(mode), check_regime(regime)
    return STOCK_RULE_NAMES[rg] if (m == "off" and STOCK_USE_FLASH_ATTN[rg] is False) else None


# Optional acceleration libraries that upstream can use, and their fallbacks.
ACCELERATORS = {
    "flash_attn": {
        "pin": "flash_attn",
        "dist": "flash_attn",
        "engaged": "flash_attn",
        "fallback": "sdpa",
        "site": "EsmcFlashMultiHeadAttention, unpad_input and pad_input",
    },
    "rotary": {
        "pin": "flash_attn",
        "dist": "flash_attn",
        "engaged": "flash_attn.ops.triton.rotary",
        "fallback": "torch",
        "site": "EsmcTritonRotaryEmbedding and EsmcRotaryEmbedding",
    },
    "te": {
        "pin": "transformer_engine",
        "dist": "transformer_engine",
        "engaged": "transformer_engine",
        "fallback": "torch",
        "site": "te.LayerNormLinear, te.Linear and te.LayerNormMLP",
    },
    "xformers": {
        "pin": None,
        "dist": "xformers",
        "engaged": "xformers",
        "fallback": None,
        "site": "EsmcMultiHeadAttention",
    },
}


def pinned_stack(p: Optional[dict] = None) -> str:
    if p is None:
        from . import stack

        p = stack.pins()
    names = [n for n, s in (p.get("stacks") or {}).items() if str(s.get("role", "")).startswith("pinned stack")]
    if len(names) != 1:
        raise ResolveError(
            f"stock/PINS.json must have one entry with the role 'pinned stack', but has {len(names)}: {names}"
        )
    return names[0]


def _variant_table(field: str) -> dict:
    from . import stack

    return {v: d[field] for v, d in stack.pins()["variants"].items()}


class _Lazy(dict):
    """Map variant names to one field of stock/PINS.json, loaded on first use."""

    def __init__(self, field):
        super().__init__()
        self._field = field
        self._loaded = False

    def _load(self):
        if not self._loaded:
            super().update(_variant_table(self._field))
            self._loaded = True

    def __getitem__(self, k):
        self._load()
        return super().__getitem__(k)

    def __contains__(self, k):
        self._load()
        return super().__contains__(k)

    def items(self):
        self._load()
        return super().items()

    def keys(self):
        self._load()
        return super().keys()


VARIANT_MODEL_NAME = _Lazy("model_name")
VARIANT_HF_REPO = _Lazy("hf_repo")


class ResolveError(ValueError):
    pass


def check_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m not in MODES:
        raise ResolveError(f"mode {mode!r} is not one of {'|'.join(MODES)}")
    return m


def check_variant(variant) -> str:
    """Normalize a variant name, also accepting the SDK model names."""
    v = (variant or "").strip().lower()
    if v not in VARIANTS:
        v = next((k for k in VARIANTS if VARIANT_MODEL_NAME[k] == v), v)
    if v not in VARIANTS:
        raise ResolveError(
            f"variant {variant!r} is not one of {'|'.join(VARIANTS)} (or "
            f"{'|'.join(VARIANT_MODEL_NAME[k] for k in VARIANTS)})"
        )
    return v


def check_regime(regime) -> str:
    r = (regime or DEFAULT_REGIME).strip().lower()
    if r not in REGIMES:
        raise ResolveError(f"regime {regime!r} is not one of {'|'.join(REGIMES)}")
    return r


def regime_of_batch(batch: int) -> str:
    return "batched" if int(batch) > 1 else DEFAULT_REGIME


def resolve(mode: str, variant: str, regime: str = DEFAULT_REGIME) -> dict:
    """Resolve (mode, variant, regime) to the optimizations applied and those skipped, with reasons."""
    m, v, r = check_mode(mode), check_variant(variant), check_regime(regime)
    names = KIT_MODES[m]
    on = registry.levers_for(v, r, names)
    out = {}
    for n in names:
        if n in on:
            continue
        lv = registry.LEVERS[n]
        if v not in lv["variants"]:
            out[n] = f"supports only {'/'.join(lv['variants'])} ({lv['route_condition']})"
        else:
            out[n] = f"supports only regime={lv['regime']} (got {r})"
    return {"mode": m, "variant": v, "regime": r, "levers": tuple(on), "levers_out": out}


def describe(mode: str, variant: Optional[str] = None, regime: Optional[str] = None) -> str:
    """Describe the optimizations applied and skipped for a mode."""
    m = check_mode(mode)
    if m == "off":
        return "the original ESM C runs unchanged"
    if variant is None:
        return "optimizations in exact mode: " + ", ".join(
            f"{n} ({registry.LEVERS[n]['class']}, {registry.LEVERS[n]['dir']})" for n in KIT_MODES[m]
        )
    r = resolve(m, variant, regime)
    ins = ", ".join(f"{n} ({registry.LEVERS[n]['class']}, {registry.LEVERS[n]['dir']})" for n in r["levers"])
    outs = "; ".join(f"{n}: {why}" for n, why in r["levers_out"].items())
    return f"exact variant={r['variant']} regime={r['regime']}: optimizations: {ins}" + (
        f" | not used: {outs}" if outs else ""
    )
