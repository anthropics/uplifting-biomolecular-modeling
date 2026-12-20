"""Map package modes and variants to server modes and optimizations.

Server modes are entries of the MODES table in ef2_server.py. Use one variant per process, since
`ef2_w4` patches functions globally.
"""

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .registry import ALL_VARIANTS, LEVERS, FIELD_BASE, FIELD_OPT, FIELD_W4, FIELD_MK, FIELD_MSA, acts_on

VARIANTS: Tuple[str, ...] = ALL_VARIANTS
SERVER_VARIANT: Dict[str, str] = {"fast": "fast", "full_msa": "full", "full_nomsa": "full"}
VARIANT_USES_MSA: Dict[str, bool] = {"fast": False, "full_msa": True, "full_nomsa": False}

ENV_MK, ENV_MSA = "EF2_MK", "EF2_MSA"  # Overrides read by `ef2_server.configure`.
ENV_GRAPH_BUDGET = "EF2_GRAPH_BUDGET_TOKENS"
ENV_GRAPH_BUDGET_TRUNK = "EF2_GRAPH_BUDGET_TOKENS_TRUNK"
ENV_GRAPH_BUDGET_ENCODER = "EF2_GRAPH_BUDGET_TOKENS_ENCODER"
ENV_GRAPH_BUDGET_SAMPLER = "EF2_GRAPH_BUDGET_TOKENS_SAMPLER"
ENV_GRAPH_LRU_SAMPLER = "EF2_GRAPH_LRU_SAMPLER"
ENV_RECYCLE_GRAPH_MAX = "EF2_RECYCLE_GRAPH_MAX_TOKENS"
ENV_CONF_PER_SAMPLE = "EF2_CONF_PER_SAMPLE"
ENV_GRAPH_CAPTURE = "EF2_GRAPH_CAPTURE"  # "0" disables CUDA graph capture at every site.
GRAPH_SITE_BUDGETS = (ENV_GRAPH_BUDGET_TRUNK, ENV_GRAPH_BUDGET_ENCODER, ENV_GRAPH_BUDGET_SAMPLER)
GRAPH_ENV_DEFAULTS = {
    # Must match ef2_opt's import-time defaults.
    ENV_GRAPH_BUDGET: 0,
    ENV_GRAPH_LRU_SAMPLER: 8,
    ENV_GRAPH_BUDGET_TRUNK: -1,
    ENV_GRAPH_BUDGET_ENCODER: -1,
    ENV_GRAPH_BUDGET_SAMPLER: -1,
    ENV_RECYCLE_GRAPH_MAX: 512,
    ENV_GRAPH_CAPTURE: 1,
}
PACKAGE_GRAPH_DEFAULTS = {ENV_GRAPH_LRU_SAMPLER: 2}
# By default in `exact` and `fast`, the sampler skips CUDA graphs above this many tokens to save memory.
PACKAGE_GRAPH_BUDGET_SAMPLER = {ENV_GRAPH_BUDGET_SAMPLER: 1536}
# Default graph capture budget in tokens for the full model under `exact` and `fast`.
PACKAGE_GRAPH_BUDGET_FULL = {ENV_GRAPH_BUDGET: 800}
FULL_BUDGET_MODES: Tuple[str, ...] = ("exact", "fast")
FULL_BUDGET_SERVER_VARIANT = "full"
# Default per-site graph capture budgets in tokens for the ESMFold2-Fast model under `exact` and `fast`.
PACKAGE_GRAPH_BUDGET_FASTMODEL = {ENV_GRAPH_BUDGET_TRUNK: 800, ENV_GRAPH_BUDGET_ENCODER: 800}
FASTMODEL_BUDGET_SERVER_VARIANT = "fast"
# The identity probe compares `ef2_w4` outputs with upstream's. `big` disables it to save memory.
ENV_W4_IDPROBE = "EF2_W4_IDENTITY_PROBE"
SWITCHES = (ENV_MK, ENV_MSA)


@dataclass(frozen=True)
class KitMode:
    server_mode: str
    overrides: Dict[str, str] = field(default_factory=dict)
    what: str = ""
    xl: bool = False
    backend: Optional[str] = None
    blocked: Optional[str] = None
    xl_set: Tuple[str, ...] = ()
    # Keyword overrides for `ef2_xl.apply`. Its `own` option conflicts with ef2_opt's trunk wrapper.
    xl_knobs: Dict[str, object] = field(default_factory=dict)
    line: Optional[str] = None
    drop: Tuple[str, ...] = ()  # Server-mode optimizations that this mode turns off.
    alloc_strict: bool = False  # Warn if the expandable-segments allocator policy can't be set.
    conf_per_sample: bool = False  # Run the confidence head once per structure sample.


# Memory optimizations from `ef2_xl` that leave results bit-identical on the fused backend.
XL_FAST_SET: Tuple[str, ...] = ("x2b", "x3", "x6", "x7", "x8", "x10")
XL_FAST_KNOBS: Dict[str, object] = {"own": False}
FAST_DROP: Tuple[str, ...] = ("disto",)  # `disto` is redundant with x10, which also moves the distogram to the host.
X4_MIN_TOKENS = 1500  # x4 streams ESMC-6B weights from host memory for inputs of at least this many tokens.
BIG_MEMORY_XL: Tuple[str, ...] = ("x4",)
XL_BIG_SET: Tuple[str, ...] = XL_FAST_SET + BIG_MEMORY_XL
XL_BIG_KNOBS: Dict[str, object] = dict(XL_FAST_KNOBS, esmc_min_tok=X4_MIN_TOKENS)
BIG_DROP_MEMORY: Tuple[str, ...] = ("mh",)  # Optimizations that `big` drops from `fast` because they hold memory.
BIG_DROP: Tuple[str, ...] = FAST_DROP + BIG_DROP_MEMORY

BIG_GRAPH_CAPTURE = "0"  # `big` captures no CUDA graphs, so graph optimizations run eagerly.
FAST_LINE = KitMode(
    "opt14_msa",
    {},
    "fused kernels, CUDA graphs and caching, with results within the seed-to-seed variation of the original model",
    xl=True,
    xl_set=XL_FAST_SET,
    xl_knobs=XL_FAST_KNOBS,
    drop=FAST_DROP,
)
BIG_FAST = KitMode(
    FAST_LINE.server_mode,
    dict(FAST_LINE.overrides, **{ENV_GRAPH_CAPTURE: BIG_GRAPH_CAPTURE, ENV_W4_IDPROBE: "0"}),
    "fast mode with lower memory use (no CUDA graphs, ESMC-6B streamed from host memory for inputs of at least "
    f"{X4_MIN_TOKENS} tokens), and the only mode that supports --n_gpu P",
    xl=True,
    xl_set=FAST_LINE.xl_set + BIG_MEMORY_XL,
    xl_knobs=dict(FAST_LINE.xl_knobs, esmc_min_tok=X4_MIN_TOKENS),
    line="fast",
    drop=FAST_LINE.drop + BIG_DROP_MEMORY,
    alloc_strict=True,
    conf_per_sample=True,
)


KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode(
        "opt7x", {}, "bitwise identical to the original ESMFold2 fused backend when run with deterministic settings"
    ),
    "fast": FAST_LINE,
    "big": BIG_FAST,
}
MODES: Tuple[str, ...] = ("exact", "fast", "big", "off")

KIT_LINES: Dict[str, Dict[str, KitMode]] = {
    "big": {
        "fast": KIT_MODES["big"],
    },
}
DEFAULT_LINE: Dict[str, str] = {"big": "fast"}
assert all(KIT_LINES[m][DEFAULT_LINE[m]] is KIT_MODES[m] for m in KIT_LINES)


DEFAULT_MODE = "fast"

SERVER_RELPATH = os.path.join("driver", "ef2_server.py")
DRIVER_RELPATH = os.path.join("driver", "run_ef2_om.py")


def jit_cache_key(
    version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None, strict: bool = True
) -> str:
    """Return the JIT cache key, e.g. `torch2.13.0-cu130-sm90`.

    Raise StackKeyUnknown for an undetermined part, or use `unknown` if strict is False. Use
    strict=False only for display, since the key selects the Triton cache directory.
    """
    from opt_core.jit_cache import key

    return key(version, cuda, cc, strict=strict)


def _dict_literal(node) -> Optional[dict]:
    try:
        v = ast.literal_eval(node)
    except Exception:
        return None
    return v if isinstance(v, dict) else None


def server_table(server_path: str) -> Dict[str, tuple]:
    """Read the server's MODES table from its source, including later `MODES.update` calls."""
    with open(server_path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=server_path)
    table: Dict[str, tuple] = {}
    found = False
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODES" for t in node.targets):
            d = _dict_literal(node.value)
            if d is not None:
                table.update({k: tuple(v) for k, v in d.items()})
                found = True
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            f = node.value.func
            if (
                isinstance(f, ast.Attribute)
                and f.attr == "update"
                and isinstance(f.value, ast.Name)
                and f.value.id == "MODES"
                and node.value.args
            ):
                d = _dict_literal(node.value.args[0])
                if d is not None:
                    table.update({k: tuple(v) for k, v in d.items()})
                    found = True
    if not found:
        raise ValueError(f"no MODES table found in {server_path}")
    return table


def _split(spec: Optional[str], sep: str) -> List[str]:
    return [x for x in (spec or "").replace("+", sep).split(sep) if x] if spec else []


# Must match `GROUPS` in ef2_server.py.
GROUPS: Tuple[str, ...] = ("trimul", "atom", "fz", "msa2", "pair", "hoist", "ln", "dit", "mk", "msa")
GROUP_INSTALL_ORDER: Tuple[str, ...] = (
    "mk", "msa", "w4", "trimul", "atom", "fz", "opt", "msa2", "pair", "hoist", "ln", "dit",
)


def parse_extra(extra: Optional[str]) -> Dict[str, List[str]]:
    """Parse a server mode's fourth field into {group: [flags]}."""
    out: Dict[str, List[str]] = {}
    for tok in [t.strip() for t in str(extra or "").split(";") if t.strip()]:
        name, _, flags = tok.partition(":")
        if name not in GROUPS:
            raise ValueError(f"server MODES: unknown group {name!r} in {extra!r} (known: {', '.join(GROUPS)})")
        out[name] = _split(flags, ",") if flags else []
    return out


def composition(entry: tuple, overrides: Optional[Dict[str, str]] = None) -> dict:
    """Parse a server mode tuple into a composition dict, applying `overrides`."""
    overrides = overrides or {}
    base = entry[0]
    opt = _split(entry[1] if len(entry) > 1 else None, "+")
    w4 = _split(entry[2] if len(entry) > 2 else None, ",")
    groups = parse_extra(entry[3] if len(entry) > 3 else "")
    mk = "mk" in groups
    msa = ",".join(groups.get("msa", []))
    if ENV_MK in overrides:
        mk = overrides[ENV_MK] == "1"
    if ENV_MSA in overrides:
        msa = overrides[ENV_MSA]
    msa_flags = [] if (not msa or msa.lower() in ("0", "off", "none")) else _split(msa, ",")
    budget = int(overrides[ENV_GRAPH_BUDGET]) if ENV_GRAPH_BUDGET in overrides else 0
    return {
        "base": base,
        "opt": opt,
        "w4": w4,
        "mk": mk,
        "msa": msa_flags,
        "has_w4_field": len(entry) > 2,
        "groups": {g: list(v) for g, v in groups.items() if g not in ("mk", "msa")},
        "graph_budget_tokens": budget,
        "graph_capture": str(overrides.get(ENV_GRAPH_CAPTURE, "1")) != "0",
    }


def levers_of(comp: dict) -> List[str]:
    """List the optimization names in a composition, in install order."""
    names: List[str] = []
    if comp["base"] == "fused":
        names.append("fused")
    groups = comp.get("groups") or {}
    for g in GROUP_INSTALL_ORDER:
        if g == "mk":
            names += ["mk"] if comp["mk"] else []
        elif g == "msa":
            names += list(comp["msa"])
        elif g == "w4":
            names += list(comp["w4"])
        elif g == "opt":
            names += list(comp["opt"])
        elif g == "fz":
            names += ["fz"] if "fz" in groups else []
        elif g in groups:
            names += list(groups[g])
    return names


@dataclass
class Resolution:
    mode: str
    variant: Optional[str]
    server_mode: str
    entry: tuple
    overrides: Dict[str, str]
    composition: dict
    levers: List[str]
    levers_for_variant: List[str]
    levers_not_for_variant: List[str]
    levers_unknown: List[str]
    server_variant: Optional[str]
    notes: List[str] = field(default_factory=list)
    line: Optional[str] = None
    xl_set: Tuple[str, ...] = ()
    xl_knobs: Dict[str, object] = field(default_factory=dict)
    drop: Tuple[str, ...] = ()
    ablate: Tuple[str, ...] = ()
    knobs: Dict[str, str] = field(default_factory=dict)
    ablate_tokens: Tuple[str, ...] = ()
    for_route: Tuple[str, ...] = ()
    not_for_route: Dict[str, str] = field(default_factory=dict)
    n_gpu: int = 1
    not_for_class: Dict[str, str] = field(default_factory=dict)
    cc: Optional[str] = None

    @property
    def levers_off(self) -> List[str]:
        """Return the optimizations to pass to configure(off=)."""
        return sorted(
            set(self.drop)
            | set(self.ablate)
            | set(self.not_for_route)
            | set(self.not_for_class)
            | set(self.levers_not_for_variant)
        )


def kit_mode(mode: str, line: Optional[str] = None) -> KitMode:
    if mode not in KIT_MODES:
        raise ValueError(f"unknown kit mode {mode!r}; expected one of {sorted(KIT_MODES)} (or 'off')")
    if line is None:
        return KIT_MODES[mode]
    if mode not in KIT_LINES or line not in KIT_LINES[mode]:
        raise ValueError(
            f"mode {mode!r} has no configuration {line!r}"
            + (f"; expected one of {sorted(KIT_LINES[mode])}" if mode in KIT_LINES else "")
        )
    return KIT_LINES[mode][line]


def check_variant(variant: Optional[str]) -> Optional[str]:
    if variant is None:
        return None
    v = variant.strip().lower()
    if v not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    return v


def route_drop(n_gpu: int) -> Dict[str, str]:
    if int(n_gpu or 1) <= 1:
        return {}
    from . import tp

    return {str(k): str(v) for k, v in dict(tp.not_for_route(int(n_gpu))).items()}


def route_add(n_gpu: int) -> List[str]:
    if int(n_gpu or 1) <= 1:
        return []
    from . import tp

    return [str(n) for n in tp.for_route(int(n_gpu))]


def class_drop(cc: Optional[str], line_set: List[str]) -> Dict[str, str]:
    if not cc:
        return {}
    from .registry import not_on_class

    out: Dict[str, str] = {}
    for n in line_set:
        if n in LEVERS:
            why = not_on_class(LEVERS[n], cc, in_set=line_set)
            if why:
                out[n] = why
    return out


def target_cc(target_gpu: Optional[str]) -> Optional[str]:
    """Map a target GPU name to its compute capability, or None."""
    t = (target_gpu or "").strip().lower()
    for words, cc in (
        (("h100", "h200", "gh200"), "9.0"),
        (("a100", "a800"), "8.0"),
        (("b200", "gb200"), "10.0"),
        (("b300", "gb300"), "10.3"),
        (("l40", "rtx 6000 ada", "l4"), "8.9"),
        (("a10", "a40", "rtx a6000"), "8.6"),
    ):
        if any(t.startswith(w) or t == w for w in words):
            return cc
    return None


def resolve(
    mode: str,
    variant: Optional[str],
    kit_home: str,
    table: Optional[Dict[str, tuple]] = None,
    line: Optional[str] = None,
    ablate: Optional[str] = None,
    n_gpu: int = 1,
    cc: Optional[str] = None,
) -> Resolution:
    """Resolve a package mode to its server mode and final optimization set."""
    from .ablation import parse as _parse_ablation

    table = table if table is not None else server_table(os.path.join(kit_home, SERVER_RELPATH))
    km = kit_mode(mode, line)
    variant = check_variant(variant)
    if km.blocked:
        raise ValueError(f"mode {mode!r} is unavailable ({km.blocked})")
    if km.server_mode not in table:
        raise ValueError(
            f"mode {mode!r} uses server mode {km.server_mode!r}, which is not in the server's MODES "
            f"table ({len(table)} entries)"
        )
    entry = table[km.server_mode]
    comp = composition(entry, km.overrides)
    line_set = [n for n in levers_of(comp) if n not in km.drop] + (list(km.xl_set) if km.xl else [])
    off_route = {k: v for k, v in route_drop(n_gpu).items() if k in line_set}
    line_set = [n for n in line_set if n not in off_route]
    on_route = tuple(n for n in route_add(n_gpu) if n not in line_set)
    line_set = line_set + list(on_route)
    from .registry import class_excludes, superseded_on

    off_class = {n: why for n in line_set if n in LEVERS and (why := class_excludes(LEVERS[n], cc))}
    line_set = [n for n in line_set if n not in off_class]
    ab = _parse_ablation(ablate, line_set, mode)
    levers = [n for n in line_set if n not in ab.levers]
    # Drop optimizations superseded on this GPU class by ones still in the set.
    superseded = {n: why for n in levers if n in LEVERS and (why := superseded_on(LEVERS[n], cc, levers))}
    off_class.update(superseded)
    levers = [n for n in levers if n not in superseded]
    known = [n for n in levers if n in LEVERS]
    unknown = [n for n in levers if n not in LEVERS]
    for_variant = [n for n in known if acts_on(LEVERS[n], variant)]
    not_for_variant = [n for n in known if not acts_on(LEVERS[n], variant)]
    notes = []
    if ab.tokens:
        notes.append(
            f"ablation: {','.join(ab.tokens)} (optimizations disabled: {','.join(ab.levers) or 'none'}; options: "
            f"{','.join(f'{k}={v}' for k, v in ab.knobs.items()) or 'none'})"
        )
    xl_set = tuple(n for n in km.xl_set if n not in ab.levers) if km.xl else ()
    comp = dict(
        comp,
        xl=bool(km.xl),
        alloc_strict=bool(km.alloc_strict),
        conf_per_sample=bool(getattr(km, "conf_per_sample", False)),
    )
    return Resolution(
        mode=mode,
        variant=variant,
        server_mode=km.server_mode,
        entry=entry,
        overrides=dict(km.overrides),
        composition=comp,
        levers=levers,
        levers_for_variant=for_variant,
        levers_not_for_variant=not_for_variant,
        levers_unknown=unknown,
        server_variant=SERVER_VARIANT.get(variant) if variant else None,
        notes=notes,
        line=km.line,
        xl_set=xl_set,
        xl_knobs=dict(km.xl_knobs) if km.xl else {},
        for_route=on_route,
        not_for_route=off_route,
        n_gpu=int(n_gpu or 1),
        drop=tuple(km.drop),
        ablate=tuple(ab.levers),
        knobs=dict(ab.knobs),
        ablate_tokens=tuple(ab.tokens),
        not_for_class=off_class,
        cc=(str(cc) if cc else None),
    )


def describe_line(res: Resolution) -> str:
    """Return the server mode name plus any environment variable overrides."""
    ov = ",".join(f"{k}={v}" for k, v in res.overrides.items())
    return res.server_mode + (f"+{ov}" if ov else "")
