"""Define ProGen2 model names and map package modes to the optimization kits."""

from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

VARIANTS: Tuple[str, ...] = ("small", "medium", "oas", "base", "large", "bfd90", "xlarge")
UPSTREAM_NAME: Dict[str, str] = {v: ("progen2-BFD90" if v == "bfd90" else f"progen2-{v}") for v in VARIANTS}
# Parameter counts, grouped as in sample.py main() L103-107.
SIZE_CLASS: Dict[str, str] = {
    "small": "151M",
    "medium": "764M",
    "oas": "764M",
    "base": "764M",
    "large": "2.7B",
    "bfd90": "2.7B",
    "xlarge": "6.4B",
}
# Upstream `--model` choices, as in sample.py / likelihood.py main(): `models`.
MODEL_NAMES: Tuple[str, ...] = tuple(UPSTREAM_NAME[v] for v in VARIANTS)
MODEL_ALIASES: Dict[str, str] = {"progen2-bfd90": "bfd90"}
# Each script's default `--model`, as in sample.py L112 / likelihood.py L122.
STOCK_DEFAULT_MODEL: Dict[str, str] = {"sample": "progen2-large", "score": "progen2-base"}
ROUTES: Tuple[str, ...] = ("sample", "score")

MODES: Tuple[str, ...] = ("exact", "off")
DEFAULT_MODE = "exact"
NOT_SHIPPED_MODES: Tuple[str, ...] = ("fast", "big")  # Modes offered for other models but rejected for ProGen2.


def variant_of_model(name: str) -> str:
    """Return the variant name for an upstream `--model` name."""
    for v, up in UPSTREAM_NAME.items():
        if name == up:
            return v
    if name in MODEL_ALIASES:
        return MODEL_ALIASES[name]
    raise ValueError(
        f"--model: invalid choice {name!r} (choose from {', '.join(MODEL_NAMES)}; progen2-bfd90 is "
        "accepted for progen2-BFD90)"
    )


SERVING_KIT_RELPATH = os.path.join("serving", "sampling_pipeline")
FORWARD_ROOT_RELPATH = "forward"
SCORING_KIT_MODULE = "progen2_engines.progen2.kits.fast_scoring"
SCORING_KIT_RELPATH = os.path.join(FORWARD_ROOT_RELPATH, "progen2_engines", "progen2", "kits", "fast_scoring")
EW_KIT_MODULE = "progen2_engines.progen2.kits.fused_ops"
EW_KIT_RELPATH = os.path.join(FORWARD_ROOT_RELPATH, "progen2_engines", "progen2", "kits", "fused_ops")
GENERATION_MODULE = "progen2_decode"
GENERATION_LEVER_TABLE = "AUTO_LEVERS"
EW_EXACT_TABLE = "EXACT_LEVERS"
COMPONENTS_FILE = "components.json"


@dataclass(frozen=True)
class KitMode:
    sample: Optional[str]
    score: Optional[str]
    what: str = ""


KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode("serving", "forward", "optimized sampling and scoring, with the same results as the original"),
}


def _assigned_tuple(path: str, name: str) -> Optional[tuple]:
    """Return the tuple or list literal assigned to `name` anywhere in the file, or None."""
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                v = ast.literal_eval(node.value)
            except Exception:
                continue
            if isinstance(v, (tuple, list)):
                return tuple(v)
    return None


def generation_levers(serving_dir: str) -> tuple:
    """Return the generation kit's `AUTO_LEVERS` tuple, read from its source."""
    path = os.path.join(serving_dir, GENERATION_MODULE + ".py")
    t = _assigned_tuple(path, GENERATION_LEVER_TABLE)
    if t is None:
        raise ValueError(f"no {GENERATION_LEVER_TABLE} tuple in {path}")
    return t


def decode_component(serving_dir: str) -> dict:
    """Return the decode component named in `components.json`."""
    with open(os.path.join(serving_dir, COMPONENTS_FILE), "r", encoding="utf-8") as fh:
        c = json.load(fh)
    dk = c.get("decode_kit") or {}
    out = {
        "dir": dk.get("dir"),
        "module": dk.get("module"),
        "level": dk.get("level"),
        "levers": [str(x) for x in (dk.get("levers") or [])],
        "present": False,
    }
    if dk.get("dir"):
        cand = os.path.join(serving_dir, "components", dk["dir"])
        out["present"] = os.path.isdir(cand)
        out["path"] = cand
    return out


def ew_exact_on(ew_dir: str) -> tuple:
    path = os.path.join(ew_dir, "patches.py")
    t = _assigned_tuple(path, EW_EXACT_TABLE)
    if t is None:
        raise ValueError(f"no {EW_EXACT_TABLE} tuple in {path}")
    return t


def scoring_kit_constants(scoring_dir: str) -> dict:
    out = {}
    with open(os.path.join(scoring_dir, "__init__.py"), "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("KIT", "ARM", "ROUTE", "MAX_ROWS_DEFAULT")
        ):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return out


@dataclass
class Resolution:
    mode: str
    variant: Optional[str]
    upstream_name: Optional[str]
    routes: Dict[str, Optional[str]]
    optimizations: Dict[str, list]
    kit_dirs: Dict[str, str]
    notes: list = field(default_factory=list)


SCORING_OPTIMIZATIONS = ("rotary_tables", "one_forward_per_direction", "host_pipeline")


def kit_mode(mode: str) -> KitMode:
    if mode not in KIT_MODES:
        raise ValueError(f"unknown kit mode {mode!r}; expected one of {sorted(KIT_MODES)} (or 'off')")
    return KIT_MODES[mode]


def check_variant(variant: Optional[str]) -> Optional[str]:
    if variant is None:
        return None
    v = variant.strip().lower()
    if v not in VARIANTS:
        raise ValueError(f"unknown model size {variant!r}; expected one of {VARIANTS}")
    return v


def resolve(mode: str, variant: Optional[str], home: str) -> Resolution:
    """Resolve a mode to kit directories and the optimizations they enable."""
    variant = check_variant(variant)
    up = UPSTREAM_NAME.get(variant) if variant else None
    if mode == "off":
        return Resolution(
            mode,
            variant,
            up,
            {"sample": None, "score": None},
            {"sample": [], "score": []},
            {},
            ["running the original code"],
        )
    km = kit_mode(mode)
    serving = os.path.join(home, SERVING_KIT_RELPATH)
    scoring = os.path.join(home, SCORING_KIT_RELPATH)
    ew = os.path.join(home, EW_KIT_RELPATH)
    notes = []
    on = {"sample": [], "score": []}
    kit_dirs = {}
    if km.sample == "serving":
        kit_dirs["serving"] = serving
        comp = decode_component(serving)
        kit_dirs["decode"] = comp.get("path") or os.path.join(serving, "components", str(comp.get("dir")))
        on["sample"] = list(generation_levers(serving)) + [str(x) for x in (comp.get("levers") or [])]
    if km.score == "forward":
        kit_dirs["forward"] = os.path.join(home, FORWARD_ROOT_RELPATH)
        kit_dirs["scoring"] = scoring
        kit_dirs["ew"] = ew
        on["score"] = list(SCORING_OPTIMIZATIONS) + [f"ew:{n}" for n in ew_exact_on(ew)]
    return Resolution(mode, variant, up, {"sample": km.sample, "score": km.score}, on, kit_dirs, notes)


def describe_line(res: Resolution, route: Optional[str] = None) -> str:
    parts = []
    for r in ("sample", "score"):
        if route and r != route:
            continue
        cls = res.routes.get(r)
        if cls == "serving":
            parts.append("sample=serving:" + os.path.basename(SERVING_KIT_RELPATH))
        elif cls == "forward":
            parts.append(
                "score=forward:" + os.path.basename(SCORING_KIT_RELPATH) + "+" + os.path.basename(EW_KIT_RELPATH)
            )
        else:
            parts.append(f"{r}=stock")
    return " ".join(parts)
