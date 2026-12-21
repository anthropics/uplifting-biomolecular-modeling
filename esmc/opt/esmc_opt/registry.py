"""Registry of ESM C optimizations, the kits that apply them, and supported model sizes."""

from __future__ import annotations

KIT_PACKAGE = "esmc_opt.kits"
KIT_ENV = "ESMC_KIT"  # Marker variable set by the kits.
# Internal environment variables that users should leave unset.
KIT_SWITCHES = {
    "ESMC_KIT": "set by esmc_opt when an optimization is applied; do not set it yourself",
}
KIT_BOOKKEEPING_ENV = {}
KIT_ENV_NAMES = tuple(KIT_SWITCHES)

LEVERS = {
    "pipe": {
        "dir": "pipe",
        "class": "datapath",
        "tier": "exact",
        "what": "faster weight loading (boot) and tokenization (tok)",
        "apply": "esmc_opt.kits.pipe.apply(route, levers, weights_dir)",
        "switches": {"in_mode": "exact", "kit_marker": "ESMC_KIT=pipe"},
        "regime": "any",
        "variants": ("300m", "600m", "6b"),
        "composes": ("boot",),
        "route_condition": "apply() must be called before ESMC.from_pretrained",
    },
    # The residual+LayerNorm kernel mirrors TE's configs for 512 < hidden <= 8192.
    "fused": {
        "dir": "fused",
        "class": "forward",
        "tier": "exact",
        "what": "a forward pass with fused kernels and fewer kernel launches",
        "apply": "esmc_opt.kits.fused.apply(model)",
        "switches": {
            "in_mode": "exact",
            "kit_marker": "ESMC_KIT=fused",
            "knobs": "none (apply(model) takes no options)",
        },
        "regime": "any",
        "variants": ("300m", "600m", "6b"),
        "composes": ("residual_ln", "qk_rotary", "thin"),
        "route_condition": "the model must be ESM C 300M, 600M or 6B",
    },
}

LEVER_ORDER = ("pipe", "fused")  # Apply order: loader and tokenizer patches, then forward kernels on the loaded model.


def lever_module(name: str) -> str:
    return f"{KIT_PACKAGE}.{LEVERS[name]['dir']}"


def levers_for(variant: str, regime: str, names) -> tuple:
    """Return the optimizations in `names` that support `variant` and `regime`."""
    out = []
    for n in names:
        lv = LEVERS[n]
        if variant not in lv["variants"]:
            continue
        if lv["regime"] not in ("any", regime):
            continue
        out.append(n)
    return tuple(out)
