"""Model-agnostic fused triangle-attention and transition kernels for the pair tensor.

Unsupported calls raise `Unsupported` so the caller can fall back to upstream. Callers should keep
only `e.reason` and fall back outside the except block, or the traceback keeps tensors alive.
"""

import importlib
import json
import math
import sys
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

__all__ = [
    "Unsupported", "TRIATTN_KEYS", "TRANSITION_KEYS", "pack_triattn_weights", "pack_transition_weights",
    "transition_plan_words", "cells", "cells_sha256", "find_cell", "pick_cell", "lookup_cell", "preflight",
    "CellDecision", "carried_exports", "supported_triattn", "supported_transition", "prologue", "core_attention",
    "epilogue", "tri_attn_block", "transition", "ln_linear", "ledger", "emit_line", "evidence", "evidence_tail",
    "describe", "allow_candidate", "SERVED_BY_STATUS", "SERVED_VARIANTS", "SERVED_KEYS", "SERVED_CORES", "IMPLS",
    "CORES", "TIER_CORE_PREFIX", "DEFAULT_CORE", "DEFAULT_CORE_TABLE", "DEFAULT_CORE_OFF_WORDS", "default_core_for",
    "tier_core_word", "resolve_tier_core", "Refused", "SAFE_LEVERS", "SAFE_DIMS", "DEFAULT_IMPLS", "safety_net",
    "run_cell", "row_key", "shape_dims", "safe_settings_for_shape", "named_off_entry", "EXACT_ROWS_PREFIX",
    "exact_rows_rule", "exact_rows_word", "exact_rows_facts",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
CELLS_PATH = os.path.join(_HERE, "pair_fused_cells.json")
ALLOW_CANDIDATE_ENV = "OPT_CORE_PF_ALLOW_CANDIDATE"  # Set to 1 to also use table rows with status 'candidate'.
IMPLS = ("fpf", "lnl", "torch")  # `torch` also supports non-power-of-two dims.
CORES = ("flash_triattn", "k2b")
DEFAULT_CORE = "default"  # Choose the attention kernel per call shape from DEFAULT_CORE_TABLE.
TIER_CORE_PREFIX = "tier:"  # `tier:<mode>` uses the attention kernel that kernels.triattn selects for that mode.
TRIATTN_KEYS = ("ln_w", "ln_b", "w_q", "w_k", "w_v", "w_g", "b_g", "w_b", "w_o", "b_o")
TRANSITION_KEYS = ("ln_w", "ln_b", "w_a", "w_b", "w_out")
# (compute capability, dtype, head_dim, heads) -> minimum number of keys for `default` to use `tier:fast`.
DEFAULT_CORE_TABLE: Dict[Tuple[str, str, int, int], int] = {
    ("8.0", "bf16", 16, 4): 512,
    ("8.0", "bf16", 32, 4): 512,
    ("9.0", "bf16", 32, 4): 512,
    ("9.0", "bf16", 16, 4): 1024,
}
# MODEL_OPT_LEVERS_OFF values that disable DEFAULT_CORE_TABLE.
DEFAULT_CORE_OFF_WORDS = ("pair_fused:tier_core", "pair_fused_tier_core")
_CARRIED = (
    "fpf_triatt_pro", "fpf_triatt_epi", "fpf_transition", "fpf_transition_v2", "fpf_glue_v2", "fpf_mkpf", "lnl_fused",
    "fpf_triatt_k2b", "flash_triattn",
)


class Unsupported(Exception):
    """Raised for an unsupported call. `reason` is a short string naming the cause."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason + (": " + detail if detail else ""))
        self.reason = reason
        self.detail = detail


_CELLS: Optional[dict] = None


def cells(path: Optional[str] = None) -> dict:
    """Return the launch-config table, loaded once unless `path` is given."""
    global _CELLS
    if path is not None:
        with open(path) as fh:
            return json.load(fh)
    if _CELLS is None:
        with open(CELLS_PATH) as fh:
            _CELLS = json.load(fh)
    return _CELLS


def cells_sha256() -> str:
    import hashlib

    with open(CELLS_PATH, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


_STACK_MEMO: dict = {}


def _stack(device) -> Tuple[str, str]:
    """Return (compute capability, Triton version) for `device`, memoized."""
    import torch

    dkey = ("current", torch.cuda.current_device()) if device is None else str(device)
    got = _STACK_MEMO.get(dkey)
    if got is not None:
        return got
    mj, mn = torch.cuda.get_device_capability(device)
    try:
        import triton

        p = triton.__version__.split(".")
        tt = f"{p[0]}.{p[1]}"
    except Exception:
        tt = "none"
    got = _STACK_MEMO[dkey] = (f"{mj}.{mn}", tt)
    return got


class Refused(RuntimeError):
    """Raised when a kernel fails to build even with its safe settings."""


SAFE_LEVERS = {
    ("fpf", "transition"): "pair_fused:transition",
    ("fpf", "prologue"): "pair_fused:prologue",
    ("fpf", "epilogue"): "pair_fused:epilogue",
}
SAFE_VARIANTS = {
    ("fpf", "transition"): ("v1", "v1_fp32x"),  # Kernel variants that have safe settings.
    ("fpf", "prologue"): ("v3",),
    ("fpf", "epilogue"): ("v2",),
}
SAFE_DIMS = {
    ("fpf", "transition"): ("c_z", "n_hidden"),
    ("fpf", "prologue"): ("c_z", "H", "D"),
    ("fpf", "epilogue"): ("c_z", "H", "D"),
}
DEFAULT_IMPLS = ("lnl",)  # Implementations that choose their own tile sizes and can run without a table row.
LNL_NET = "pair_fused:lnl"
_NETS: Dict[str, Any] = {}


def safety_net(lever: str):
    """Return this process's SafeNet for `lever`, created on first use."""
    net = _NETS.get(lever)
    if net is None:
        from opt_core.kernels import safe_settings as _ss

        net = _NETS[lever] = _ss.SafeNet(lever, refused=Refused)
    return net


def shape_dims(impl: str, piece: str, key: Sequence[int]) -> Dict[str, int]:
    return dict(zip(SAFE_DIMS.get((impl, piece), ()), (int(k) for k in key)))


def safe_settings_for_shape(impl: str, piece: str, key: Sequence[int], cc: str) -> Tuple[Optional[dict], Optional[str]]:
    lever = SAFE_LEVERS.get((impl, piece))
    if lever is None:
        return None, None
    from opt_core.kernels import safe_settings as _ss

    return _ss.safe_settings_for(lever, cc, shape_dims(impl, piece, key))


def _safe_row(
    impl: str, piece: str, key: Sequence[int], cc: str, variant: Optional[str]
) -> Tuple[Optional[dict], Optional[str]]:
    """Build a table row from the safe settings, or return (None, reason)."""
    lever = SAFE_LEVERS.get((impl, piece))
    if lever is None:
        return None, None
    variants = SAFE_VARIANTS[(impl, piece)]
    if variant is not None and variant not in variants:
        return None, None
    srow, refusal = safe_settings_for_shape(impl, piece, key, cc)
    if srow is None:
        return None, refusal
    return (
        {
            "id": f"safe:{lever}:{cc}",
            "impl": impl,
            "piece": piece,
            "key": [int(k) for k in key],
            "cc": cc,
            "triton": "*",
            "variant": variant if variant is not None else variants[0],
            "cfg": dict(srow["settings"]),
            "status": "safe",
            "safe_status": srow.get("status"),
            "evidence": srow.get("evidence", ""),
        },
        None,
    )


def _default_row(impl: str, piece: str, key: Sequence[int], cc: str) -> dict:
    return {
        "id": f"default:{impl}:{piece}:{cc}",
        "impl": impl,
        "piece": piece,
        "key": [int(k) for k in key],
        "cc": cc,
        "triton": "*",
        "variant": piece,
        "cfg": {},
        "status": "default",
        "evidence": "no tuned configuration for this shape, using the default settings",
    }


def _entry_matches(ent: dict, impl: str, piece: str, key: Sequence[int], cc: str, variant: Optional[str]) -> bool:
    if (
        ent.get("impl", "*") not in ("*", impl)
        or ent.get("piece", "*") not in ("*", piece)
        or ent.get("cc", "*") not in ("*", cc)
    ):
        return False
    k = ent.get("key", "*")
    if k != "*" and [int(x) for x in k] != [int(x) for x in key]:
        return False
    v = ent.get("variant", "*")
    return v == "*" or (variant is not None and v == variant)


def named_off_entry(
    impl: str, piece: str, key: Sequence[int], cc: str, variant: Optional[str] = None
) -> Optional[dict]:
    for ent in cells().get("named_off", ()):
        if _entry_matches(ent, impl, piece, key, cc, variant):
            return ent
    return None


# Row counts at which exact mode rejects a call on some GPUs.
#
# The EXACT construction (impl 'fpf', ln='stock': the caller's own LayerNorm output projected by the
# fused kernels in ONE summation order) equals the stock Linear layers' cuBLAS bf16 GEMMs bit for
# bit only where cuBLAS keeps that order on the running card. `cells()["exact_rows"]` records, per
# compute capability, the row counts at which it does not (measured with an engine's det-1 outputs
# byte-compared against its stock run): below `min_rows` rows (per piece), and — every call of
# `max_rows` rows and more being worked in pieces of `piece_rows` — a remainder piece (rows mod
# piece_rows) outside [min_remainder, piece_rows - top_margin].
#
# Those calls raise Unsupported before any kernel launch, and the caller falls back to upstream.
# This keeps an exact optimization bit-identical at every input size on that GPU. The ln='fused'
# path, which matches only within a tolerance, is never affected. A GPU without an entry has one
# summation order at every row count, so nothing is rejected. Rows are the flattened leading
# dimensions, so [B, N, N, C] has B*N*N rows.
EXACT_ROWS_PREFIX = "exact-rows:"
EXACT_ROWS_PIECES = ("transition", "prologue")


def exact_rows_rule(cc: Optional[str], piece: str) -> Optional[dict]:
    """Return the exact-mode row-count rule for `piece` on `cc`, or None."""
    ex = cells().get("exact_rows") or {}
    card = (ex.get("cards") or {}).get(str(cc or ""))
    if not card:
        return None
    p = (card.get("pieces") or {}).get(piece)
    if p is None:
        return None
    words = ex.get("words") or {}
    return {
        "min_rows": int(p.get("min_rows", 0)),
        "max_rows": int(card["max_rows"]),
        "piece_rows": int(card["piece_rows"]),
        "min_remainder": int(card["min_remainder"]),
        "top_margin": int(card["top_margin"]),
        "below": str(words.get("below", "below_min_rows")),
        "above": str(words.get("above", "above_max_rows")),
        "measured_on": tuple(card.get("measured_on") or ()),
    }


def exact_rows_word(piece: str, cc: Optional[str], rows: int) -> Optional[str]:
    """Return why a call with `rows` rows is rejected, or None if it is supported."""
    r = exact_rows_rule(cc, piece)
    if r is None:
        return None
    rows = int(rows)
    if rows < r["min_rows"]:
        return r["below"]
    if rows >= r["max_rows"]:
        rem = rows % r["piece_rows"]
        if not (r["min_remainder"] <= rem <= r["piece_rows"] - r["top_margin"]):
            return r["above"]
    return None


def exact_rows_facts(cc: Optional[str], piece: str) -> Optional[dict]:
    r = exact_rows_rule(cc, piece)
    if r is None:
        return None
    return {
        "cc": str(cc),
        "min_rows": r["min_rows"],
        "max_rows": r["max_rows"],
        "piece": r["piece_rows"],
        "piece_min": r["min_remainder"],
        "piece_top_margin": r["top_margin"],
        "below": EXACT_ROWS_PREFIX + r["below"],
        "above": EXACT_ROWS_PREFIX + r["above"],
    }


def _exact_rows_check(piece: str, t, C: int) -> None:
    """Raise Unsupported if the row count is outside this GPU's bitwise-exact range."""
    w = exact_rows_word(piece, _stack(t.device)[0], t.numel() // int(C))
    if w is not None:
        r = exact_rows_rule(_stack(t.device)[0], piece) or {}
        raise Unsupported(
            EXACT_ROWS_PREFIX + w,
            f"{t.numel() // int(C)} rows on cc {_stack(t.device)[0]}: the stock GEMMs take another summation order "
            f"there (served: {r.get('min_rows')} <= rows < {r.get('max_rows')}, and above it a remainder rows mod "
            f"{r.get('piece_rows')} within [{r.get('min_remainder')}, "
            f"{r.get('piece_rows', 0) - r.get('top_margin', 0)}]) — the stock statement answers this call",
        )


class CellDecision(NamedTuple):
    """Result of looking up the table row for one (impl, piece, key)."""

    impl: str
    piece: str
    key: Tuple[int, ...]
    cc: str
    triton: str
    row: Optional[dict]
    reason: str
    served_by: str = ""

    @property
    def served(self) -> bool:
        return self.row is not None

    @property
    def safe(self) -> bool:
        return self.served_by == "safe"

    @property
    def off(self) -> bool:
        """True when the table marks this key as off."""
        from opt_core.kernels.cell_words import is_off_word

        return self.row is None and is_off_word(self.reason)

    def word(self, shape: str = "") -> str:
        """Return a short status string for logging."""
        if self.served_by == "safe":
            return "safe:no_cell:" + (shape or "x".join(map(str, self.key)))
        if self.served_by == "default":
            return "default:" + (shape or "x".join(map(str, self.key)))
        if self.row is not None:
            return "served:" + str(self.row.get("variant", "?"))
        if self.off:
            from opt_core.kernels.cell_words import off_why

            return "off:%s:%s" % (off_why(self.reason), shape or "x".join(map(str, self.key)))
        return "refused:" + self.reason


_LOOKUP_MEMO: dict = {}
_LOOKUP_MEMO_MAX = 4096
LOOKUP_MEMO_STATS = {"hit": 0, "miss": 0, "cleared": 0}


def lookup_memo_clear() -> None:
    """Clear memoized lookups. Call after editing a loaded table in place."""
    _LOOKUP_MEMO.clear()
    LOOKUP_MEMO_STATS["cleared"] += 1


def lookup_cell(
    impl: str,
    piece: str,
    key: Sequence[int],
    device=None,
    *,
    variant: Optional[str] = None,
    stack: Optional[Tuple[str, str]] = None,
) -> CellDecision:
    """Look up the table row for (impl, piece, key) without raising."""
    cc, tt = stack if stack is not None else _stack(device)
    key_t = tuple(int(k) for k in key)
    table = cells()
    allow_cand = allow_candidate()
    from opt_core.kernels import safe_settings as _ss  # SAFE_ROWS affects the result, so it is part of the memo key.

    mkey = (
        impl, piece, key_t, cc, tt, variant, allow_cand, id(table), len(table.get("rows", ())),
        len(table.get("named_off", ())), id(_ss.SAFE_ROWS), len(_ss.SAFE_ROWS),
    )
    got = _LOOKUP_MEMO.get(mkey)
    if got is not None:
        LOOKUP_MEMO_STATS["hit"] += 1
        return got
    LOOKUP_MEMO_STATS["miss"] += 1
    if len(_LOOKUP_MEMO) >= _LOOKUP_MEMO_MAX:
        _LOOKUP_MEMO.clear()
    got = _LOOKUP_MEMO[mkey] = _lookup_cell_scan(impl, piece, key_t, cc, tt, variant, allow_cand)
    return got


INHERIT_TOKEN = "inherited_cc:unmeasured"


def measured_columns(
    impl: Optional[str] = None,
    piece: Optional[str] = None,
    key: Optional[Sequence[int]] = None,
    variant: Optional[str] = None,
) -> List[str]:
    """Return the compute capabilities that have a certified row, optionally filtered by key and variant."""
    kk = [int(x) for x in key] if key is not None else None
    out = set()
    for r in cells()["rows"]:
        if r.get("status") != "certified":
            continue
        if impl is not None and (r["impl"] != impl or r["piece"] != piece or [int(x) for x in r["key"]] != kk):
            continue
        if variant is not None and r.get("variant") != variant:
            continue
        out.add(str(r["cc"]))
    return sorted(out, key=lambda c: tuple(int(x) for x in c.split(".")))


REFERENCE_COLUMNS = ("9.0", "8.0")


def inherit_column(
    cc: str,
    impl: Optional[str] = None,
    piece: Optional[str] = None,
    key: Optional[Sequence[int]] = None,
    variant: Optional[str] = None,
) -> Optional[str]:
    """Return the nearest lower compute capability whose rows `cc` inherits, or None."""
    if variant == FOLD_VARIANT:
        return None
    # GPUs in REFERENCE_COLUMNS inherit rows only if they have no certified variant for this key.
    if variant is not None and str(cc) in REFERENCE_COLUMNS:
        variant = None
    cols = measured_columns(impl, piece, key, variant)
    if str(cc) in cols:
        return None
    try:
        mine = tuple(int(x) for x in str(cc).split("."))
    except ValueError:
        return None
    below = [c for c in cols if tuple(int(x) for x in c.split(".")) <= mine]
    return below[-1] if below else None


def _lookup_cell_scan(
    impl: str, piece: str, key_t: Tuple[int, ...], cc: str, tt: str, variant: Optional[str], allow_cand: bool
) -> CellDecision:
    key = list(key_t)
    best = None
    listed_off = None  # First matching row that was skipped because its status is 'candidate'.
    for row in cells()["rows"]:
        if row["impl"] != impl or row["piece"] != piece or [int(k) for k in row["key"]] != key or row["cc"] != cc:
            continue
        if row["triton"] not in (tt, "*"):
            continue
        if variant is not None and row.get("variant") != variant:
            continue
        if row["status"] != "certified" and not (row["status"] == "candidate" and allow_cand):
            if row["status"] == "candidate" and listed_off is None:
                listed_off = row
            continue
        if best is None or (row["triton"] == tt and best["triton"] == "*"):
            best = row
            if row["triton"] == tt:
                break
    if best is not None:
        return CellDecision(
            impl, piece, tuple(key), cc, tt, best, "", f"{cc}|{tt}" if best["triton"] == tt else f"{cc}|*"
        )
    # No usable row on this GPU, so try to inherit one from a lower compute capability.
    col = inherit_column(cc, impl, piece, key_t, variant)
    if col is not None:
        from opt_core.kernels.cell_words import NOT_MEASURED as _NM

        ent0 = named_off_entry(impl, piece, key, cc, variant)
        if ent0 is None or ent0.get("off", _NM) == _NM:
            d = _lookup_cell_scan(impl, piece, key_t, col, tt, variant, False)
            if d.served:
                return CellDecision(
                    impl, piece, tuple(key), cc, tt, d.row, d.reason,
                    "%s;%s(%s->%s)" % (d.served_by, INHERIT_TOKEN, cc, col),
                )
    no_cell = f"no-cell:{impl}:{piece}:{'x'.join(map(str, key))}:{cc}|{tt}"
    ent = named_off_entry(impl, piece, key, cc, variant)
    safe, no_safe = _safe_row(impl, piece, key, cc, variant)
    if ent is None and listed_off is not None and no_safe:
        return CellDecision(impl, piece, tuple(key), cc, tt, None, no_cell + f"+no_safe({no_safe})", "")
    if ent is not None or listed_off is not None:
        from opt_core.kernels.cell_words import with_off, NOT_MEASURED

        return CellDecision(
            impl, piece, tuple(key), cc, tt, None,
            with_off(no_cell, (ent if ent is not None else listed_off).get("off", NOT_MEASURED)), "",
        )
    if safe is not None:
        return CellDecision(impl, piece, tuple(key), cc, tt, safe, "no_cell:" + "x".join(map(str, key)), "safe")
    if impl in DEFAULT_IMPLS and (variant is None or variant == piece):
        return CellDecision(
            impl, piece, tuple(key), cc, tt, _default_row(impl, piece, key, cc),
            "default:" + "x".join(map(str, key)), "default",
        )
    return CellDecision(
        impl, piece, tuple(key), cc, tt, None, no_cell + (f"+no_safe({no_safe})" if no_safe else ""), ""
    )


def preflight(
    wanted: Sequence[Tuple[str, str, Sequence[int]]], device=None, *, stack: Optional[Tuple[str, str]] = None
) -> List[CellDecision]:
    """Return a CellDecision for each wanted (impl, piece, key) without raising or launching."""
    return [lookup_cell(impl, piece, key, device, stack=stack) for impl, piece, key in wanted]


def _table_ccs(impl: str, piece: str) -> List[str]:
    return sorted(
        {r["cc"] for r in cells()["rows"] if r["impl"] == impl and r["piece"] == piece and r["status"] == "certified"},
        key=lambda c: tuple(int(x) for x in c.split(".")),
    )


def find_cell(
    impl: str,
    piece: str,
    key: Sequence[int],
    device,
    *,
    variant: Optional[str] = None,
    stack: Optional[Tuple[str, str]] = None,
) -> dict:
    """Return the launch-config row for (impl, piece, key) on `device`, or raise Unsupported."""
    d = lookup_cell(impl, piece, key, device, variant=variant, stack=stack)
    if d.row is None:
        raise Unsupported(d.reason)
    if d.served_by in ("safe", "default"):
        from opt_core.kernels import safe_settings as _ss

        where = _ss.where_word(d.cc, d.triton)
        if d.served_by == "safe":
            safety_net(SAFE_LEVERS[(impl, piece)]).engage(d.reason, where, cell="x".join(map(str, d.key)))
        else:
            safety_net(LNL_NET if impl == "lnl" else f"pair_fused:{impl}").inform(
                "no tuned configuration for %s %s on cc %s" % (piece, "x".join(map(str, d.key)), d.cc),
                where,
                tuned=_table_ccs(impl, piece),
            )
    return d.row


def run_cell(
    lever: str,
    cc: str,
    triton: str,
    build: Callable[[dict], Any],
    cfg: dict,
    *,
    dims: Optional[Dict[str, int]] = None,
    explicit: bool = False,
    key: Optional[Sequence[int]] = None,
):
    """Call `build(cfg)`, retrying with matching safe settings, if any, when the build fails."""
    from opt_core.kernels import safe_settings as _ss

    srow, no_safe = _ss.safe_settings_for(lever, cc, dims)
    if srow is None and no_safe is None:
        return build(cfg)
    where = _ss.where_word(cc, triton)
    if srow is None:
        try:
            return build(cfg)
        except _ss.catchable() as e:
            if explicit or not _ss.is_build_failure(e):
                raise
            raise Unsupported(f"no-cell:{lever}:build_failed:{type(e).__name__}+no_safe({no_safe})", where) from e
    return safety_net(lever).run(
        build,
        cfg,
        (lambda: dict(srow["settings"])),
        where=where,
        explicit=explicit,
        cell=("x".join(str(int(k)) for k in key) if key is not None else None),
    )


def row_key(row: dict) -> str:
    if row.get("status") in ("safe", "default"):
        return str(row["status"])
    return f"{row.get('cc', '?')}|{row.get('triton', '*')}"


def _count_rows(plan: dict) -> None:
    if plan.get("k2b_cells_note"):
        _K2B_NOTE[0] = str(plan["k2b_cells_note"])
    for v in plan.values():
        if isinstance(v, dict) and ("status" in v and "piece" in v):
            SERVED_KEYS.setdefault(f"{v.get('impl', '?')}.{v['piece']}", set()).add(row_key(v))
        if isinstance(v, dict) and v.get("status") in SERVED_BY_STATUS:
            SERVED_BY_STATUS[v["status"]] += 1
            nm = str(v.get("variant", "?"))
            SERVED_VARIANTS[nm] = SERVED_VARIANTS.get(nm, 0) + 1


def allow_candidate() -> bool:
    return os.environ.get(ALLOW_CANDIDATE_ENV, "") == "1"


def pick_cell(impl: str, piece: str, key: Sequence[int], device, variants: Sequence[str]) -> dict:
    """Return the launch-config row for the first usable variant in `variants`."""
    # Keep only the reason strings. Storing the exception would keep the callers' frames and tensors alive until GC.
    last_words: Optional[Tuple[str, str]] = None
    for v in variants:
        try:
            return find_cell(impl, piece, key, device, variant=v)
        except Unsupported as e:
            last_words = (e.reason, e.detail)
    if last_words is not None:
        raise Unsupported(*last_words) from None
    raise Unsupported(f"no-cell:{impl}:{piece}:{'x'.join(map(str, key))}")


_MODS: Dict[str, Any] = {}
_CHECKED: set = set()
_CARRIED_DATA = {
    "lnl_fused": ("tiles", "lnl_fused.tiles_by_arch.json"),
    "fpf_triatt_k2b": ("cells", os.path.join("fpf_triatt_k2b", "K2B_CELLS.json")),
}
_K2B_TABLE_ID = [""]
_K2B_NOTE = [""]
SERVED_BY_STATUS: Dict[str, int] = {"certified": 0, "candidate": 0}
SERVED_VARIANTS: Dict[str, int] = {}
SERVED_CORES: Dict[str, int] = {}
_TIER_CORE_MEMO: Dict[tuple, tuple] = {}
SERVED_KEYS: Dict[str, set] = {}


def carried_exports(names: Optional[Sequence[str]] = None) -> Dict[str, str]:
    from opt_core import kernels as K

    out: Dict[str, str] = {}
    for name, (param, rel) in _CARRIED_DATA.items():
        if names is not None and name not in names:
            continue
        out.update(K.exports(name, **{param: os.path.join(K.KERNELS_DIR, rel)}))
    return out


def _carried(name: str, sub: Optional[str] = None):
    """Import a bundled kernel module, or raise Unsupported."""
    from opt_core import kernels as K

    modname = name + ("." + sub if sub else "")
    m = _MODS.get(modname)
    if m is not None:
        return m
    if name == "flash_triattn":
        from opt_core.kernels import flash_triattn_serve as FS

        err = None
        try:
            m = FS.kernel_module()
        except Exception as e:
            err = repr(e)[:160]
        if err is not None:
            raise Unsupported("import:flash_triattn", err) from None
        _MODS[modname] = m
        return m
    if name in _CARRIED_DATA:
        path = os.path.join(K.KERNELS_DIR, _CARRIED_DATA[name][1])
        for var, val in carried_exports((name,)).items():
            # Raise if the environment already points the kernel at a different table.
            if os.environ.get(var, val) != val:
                raise Unsupported(f"export:{var}", os.environ.get(var, ""))
            os.environ[var] = val
        if name == "fpf_triatt_k2b":
            import hashlib

            _K2B_TABLE_ID[0] = os.path.basename(path) + "@" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]
    names = [name] + [n for n in K.sums(name).get("runtime_imports", []) if n in K.names()]
    for n in names:
        if n not in K.routed():
            K.route(n)
    if name not in _CHECKED:
        g = K.route_check(name)
        if not g.ok:
            raise Unsupported("route:" + name, str(getattr(g, "reason", ""))[:200])
        _CHECKED.add(name)
    err = None
    try:
        m = importlib.import_module(modname)
    except Exception as e:
        err = repr(e)[:160]
    if err is not None:
        raise Unsupported("import:" + name, err) from None
    root = K.carried_path(name)
    here = os.path.abspath(getattr(m, "__file__", "") or "")
    if not (here == os.path.abspath(root) or here.startswith(os.path.abspath(root) + os.sep)):
        # A module of the same name from elsewhere was imported first.
        raise Unsupported("import:shadowed:" + name, here)
    _MODS[modname] = m
    return m


class TriAttnWeights:
    __slots__ = (
        "C", "H", "D", "HB", "C_out", "eps", "dev", "gate", "affine", "wqkvg", "bqkvg", "b_g", "wb", "wb_pad", "lnw16",
        "lnb16", "lnw32", "lnb32", "wo16", "woT16", "b_o", "_fpf_cache", "shapes",
    )


class TransitionWeights:
    __slots__ = (
        "C", "NH", "n", "eps", "dev", "affine", "wa16", "wb16", "wab16", "wabI16", "wo16", "lnw16", "lnb16", "lnw32",
        "lnb32", "cache", "v2_packed",
    )


def _split_rows(w, order: Sequence[str], want: Sequence[str], rows: int):
    blocks = {nm: w[i * rows : (i + 1) * rows] for i, nm in enumerate(order)}
    return [blocks[nm] for nm in want]


def pack_triattn_weights(
    *,
    w_o,
    n_heads: int,
    head_dim: int,
    ln_w=None,
    ln_b=None,
    w_q=None,
    w_k=None,
    w_v=None,
    w_g=None,
    w_b=None,
    w_qkvg=None,
    qkvg_split: Sequence[str] = ("q", "k", "v", "g"),
    b_g=None,
    b_o=None,
    eps: float = 1e-5,
    device=None,
) -> TriAttnWeights:
    """Pack triangle-attention weights to bf16.

    Call once per module and cache the result.
    """
    import torch

    H, D = int(n_heads), int(head_dim)
    HD = H * D
    if w_qkvg is not None:
        if tuple(w_qkvg.shape[:1]) != (4 * HD,):
            raise Unsupported("w_qkvg-shape", str(tuple(w_qkvg.shape)))
        w_q, w_k, w_v, w_g = _split_rows(w_qkvg, tuple(qkvg_split), ("q", "k", "v", "g"), HD)
    if w_g is None:
        raise Unsupported("gate:none")
    if w_b is None:
        raise Unsupported("bias:none")
    for nm, t in (("w_q", w_q), ("w_k", w_k), ("w_v", w_v), ("w_g", w_g)):
        if t is None or t.dim() != 2 or t.shape[0] != HD:
            raise Unsupported(nm + "-shape", str(None if t is None else tuple(t.shape)))
    C = int(w_q.shape[1])
    if tuple(w_b.shape) != (H, C):
        raise Unsupported("w_b-shape", str(tuple(w_b.shape)))
    if w_o.dim() != 2 or int(w_o.shape[1]) != HD:
        raise Unsupported("w_o-shape", str(tuple(w_o.shape)))
    dev = device if device is not None else w_o.device
    bf = torch.bfloat16
    W = TriAttnWeights()
    with torch.no_grad():
        W.C, W.H, W.D, W.C_out, W.eps, W.dev, W.gate = C, H, D, int(w_o.shape[0]), float(eps), dev, True
        W.affine = ln_w is not None
        try:
            import triton

            HB = max(16, triton.next_power_of_2(H))
        except Exception:
            HB = max(16, 1 << (H - 1).bit_length())
        W.HB = HB
        W.wqkvg = torch.cat([w_q, w_k, w_v, w_g], 0).detach().to(device=dev, dtype=bf).contiguous()
        wb = torch.zeros((HB, C), dtype=bf, device=dev)
        wb[:H] = w_b.detach().to(device=dev, dtype=bf)
        W.wb_pad = wb  # [HB, C]: w_b with heads zero-padded to a power of two >= 16.
        W.wb = w_b.detach().to(device=dev, dtype=bf).contiguous()
        ones = torch.ones(C, device=dev)
        zeros = torch.zeros(C, device=dev)
        lw = ln_w.detach().to(dev) if ln_w is not None else ones
        lb = ln_b.detach().to(dev) if ln_b is not None else zeros
        W.lnw16, W.lnb16 = lw.to(bf).contiguous(), lb.to(bf).contiguous()
        W.lnw32, W.lnb32 = lw.float().contiguous(), lb.float().contiguous()
        W.wo16 = w_o.detach().to(device=dev, dtype=bf).contiguous()
        if b_g is not None:
            if tuple(b_g.shape) != (HD,):
                raise Unsupported("b_g-shape", str(tuple(b_g.shape)))
            W.b_g = b_g.detach().to(device=dev, dtype=bf).contiguous()
            W.bqkvg = torch.cat([torch.zeros(3 * HD, dtype=bf, device=dev), W.b_g], 0).contiguous()
        else:
            W.b_g = None
            W.bqkvg = None
        W.woT16 = W.wo16.t().contiguous()
        W.b_o = b_o.detach().to(device=dev, dtype=bf).contiguous() if b_o is not None else None
    # Cache layout that fpf_triatt_pro's prologue.get_cache and fpf_triatt_epi expect.
    W._fpf_cache = {
        "triatt_pro": dict(
            kind="triatt_pro",
            dev=dev,
            C=C,
            H=H,
            D=D,
            HB=HB,
            wqkvg=W.wqkvg,
            wb=W.wb_pad,
            lnw=W.lnw16,
            lnb=W.lnb16,
            wo=W.wo16,
            eps=W.eps,
            wo16=W.wo16,
        ),
        "triatt_epi": dict(dev=dev, wo16=W.wo16, woT16=W.woT16),
    }
    W.shapes = f"c{C}h{H}d{D}o{W.C_out}"
    return W


def pack_transition_weights(
    *,
    w_out,
    ln_w=None,
    ln_b=None,
    w_a=None,
    w_b=None,
    w_ab=None,
    ab_split: Sequence[str] = ("a", "b"),
    eps: float = 1e-5,
    device=None,
) -> TransitionWeights:
    import torch

    if w_out.dim() != 2:
        raise Unsupported("w_out-shape", str(tuple(w_out.shape)))
    C, NH = int(w_out.shape[0]), int(w_out.shape[1])
    if w_ab is not None:
        if tuple(w_ab.shape) != (2 * NH, C):
            raise Unsupported("w_ab-shape", str(tuple(w_ab.shape)))
        w_a, w_b = _split_rows(w_ab, tuple(ab_split), ("a", "b"), NH)
    for nm, t in (("w_a", w_a), ("w_b", w_b)):
        if t is None or tuple(t.shape) != (NH, C):
            raise Unsupported(nm + "-shape", str(None if t is None else tuple(t.shape)))
    if NH % C != 0:
        raise Unsupported("hidden", f"expected a hidden size that is a multiple of C, got C={C} hidden={NH}")
    dev = device if device is not None else w_out.device
    bf = torch.bfloat16
    T = TransitionWeights()
    with torch.no_grad():
        T.C, T.NH, T.n, T.eps, T.dev, T.affine = C, NH, NH // C, float(eps), dev, ln_w is not None
        T.wa16 = w_a.detach().to(device=dev, dtype=bf).contiguous()
        T.wb16 = w_b.detach().to(device=dev, dtype=bf).contiguous()
        T.wab16 = torch.cat([T.wa16, T.wb16], 0).contiguous()
        T.wabI16 = torch.stack([T.wa16, T.wb16], 1).reshape(2 * NH, C).contiguous()
        T.wo16 = w_out.detach().to(device=dev, dtype=bf).contiguous()
        ones = torch.ones(C, device=dev)
        zeros = torch.zeros(C, device=dev)
        lw = ln_w.detach().to(dev) if ln_w is not None else ones
        lb = ln_b.detach().to(dev) if ln_b is not None else zeros
        T.lnw16, T.lnb16 = lw.to(bf).contiguous(), lb.to(bf).contiguous()
        T.lnw32, T.lnb32 = lw.float().contiguous(), lb.float().contiguous()
    # Cache layout that fpf_transition's transition._weights returns.
    T.cache = {
        "transition_key": ("opt_core.pair_fused",),
        "wab16": T.wab16,
        "wabI16": T.wabI16,
        "wo16": T.wo16,
        "lnw16": T.lnw16,
        "lnb16": T.lnb16,
        "eps": T.eps,
    }
    T.v2_packed = None
    return T


def _check_z(z, W: TriAttnWeights, allow_fp32: bool = False, fused: bool = True, float16: bool = False):
    """Raise Unsupported unless the kernels can take z."""
    import torch

    if not (torch.is_tensor(z) and z.is_cuda):
        raise Unsupported("device")
    if z.dtype == torch.float32 and not allow_fp32:
        raise Unsupported(
            "dtype:float32",
            "fp32 z is supported only with residual=False and impl fpf or torch (the bf16 update is returned)",
        )
    if z.dtype not in ((torch.float16,) if float16 else (torch.bfloat16, torch.float32)):
        raise Unsupported("dtype:" + str(z.dtype).replace("torch.", ""))
    if z.dim() not in (3, 4) or z.shape[-2] != z.shape[-3]:
        raise Unsupported("rank", str(tuple(z.shape)))
    if z.shape[-1] != W.C:
        raise Unsupported(f"c:{z.shape[-1]}!={W.C}")
    if z.stride(-1) != 1:
        raise Unsupported("stride", "z last dim must be contiguous")
    C, HD, D = W.C, W.H * W.D, W.D
    if fused and ((C & (C - 1)) or (HD & (HD - 1)) or (D & (D - 1)) or C < 16 or D < 8):
        raise Unsupported(f"pow2:c{C}h{W.H}d{D}")  # The fused kernels need power-of-two sizes.
    if fused and (W.C_out & (W.C_out - 1)):
        raise Unsupported(f"pow2:c_out{W.C_out}")


def _key_mask(mask, z, ending: bool):
    """Convert a mask to a bool key mask of shape [B, I, 1, 1, J].

    A 5-D mask is used as given, without the transpose for `ending`.
    """
    import torch

    if mask is None:
        return None
    N = z.shape[-2]
    if mask.dim() == 5:
        if tuple(mask.shape[-4:]) != (N, 1, 1, N):
            raise Unsupported("mask-shape", str(tuple(mask.shape)))
        m = mask
    elif mask.dim() in (2, 3):
        if tuple(mask.shape[-2:]) != (N, N):
            raise Unsupported("mask-shape", str(tuple(mask.shape)))
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        if ending:
            m = m.transpose(-1, -2)
        m = m[:, :, None, None, :]
    else:
        raise Unsupported("mask-shape", str(tuple(mask.shape)))
    if m.dtype != torch.bool:
        m = m != 0
    return m


def supported_triattn(
    z,
    W: TriAttnWeights,
    mask=None,
    *,
    impl: str = "fpf",
    core: Any = DEFAULT_CORE,
    ending: bool = False,
    ln: str = "fused",
    residual: bool = False,
    variant=None,
    engage_cells: bool = False,
    float16: bool = False,
) -> Tuple[bool, str]:
    """Return (ok, reason) as `tri_attn_block` would decide, without raising."""
    try:
        _plan_triattn(
            z,
            W,
            mask,
            impl=impl,
            core=core,
            ending=ending,
            ln=ln,
            residual=residual,
            variant=variant,
            engage_cells=engage_cells,
            float16=float16,
        )
        return True, ""
    except Unsupported as e:
        return False, e.reason


def transition_plan_words(
    x,
    T: TransitionWeights,
    *,
    impl: str = "fpf",
    ln: str = "fused",
    residual: bool = False,
    variant=None,
    mask=None,
    variants=None,
    float16: bool = False,
) -> Tuple[bool, str]:
    """Return (True, selected variant) if the transition call is supported, else (False, reason).

    `v2_fold` is used only when `variants` or `variant` names it.
    """
    try:
        plan = _plan_transition(
            x, T, impl=impl, ln=ln, residual=residual, variant=variant, mask=mask, variants=variants, float16=float16
        )
        return True, str(plan["transition"].get("variant") or plan["impl"])
    except Unsupported as e:
        return False, e.reason


def supported_transition(
    x, T: TransitionWeights, *, impl: str = "fpf", ln: str = "fused", residual: bool = False, variant=None
) -> Tuple[bool, str]:
    """Return (ok, reason) as `transition` would decide, without raising.

    The fused kernel is not bit-identical to an upstream transition that chunks the hidden dim and
    accumulates in bf16.
    """
    try:
        _plan_transition(x, T, impl=impl, ln=ln, residual=residual, variant=variant)
        return True, ""
    except Unsupported as e:
        return False, e.reason


def _variant_pins(variant, pieces):
    if variant is None:
        return tuple(None for _ in pieces)
    if isinstance(variant, str):
        return tuple(variant if i == 0 else None for i in range(len(pieces)))
    if isinstance(variant, dict):
        bad = [k for k in variant if k not in pieces]
        if bad:
            raise Unsupported("variant:" + ",".join(map(str, bad)))
        return tuple(variant.get(p) for p in pieces)
    raise Unsupported("variant:" + str(variant))


def _pick(impl, piece, key, device, applicable: Sequence[str], pin: Optional[str]) -> dict:
    """Return the row for `pin` if given, else for the first usable variant in `applicable`."""
    if pin is None:
        return pick_cell(impl, piece, key, device, applicable)
    if pin not in applicable:
        raise Unsupported(f"no-cell:variant:{pin}", f"supported variants for this call: {','.join(applicable)}")
    words = None
    try:
        return find_cell(impl, piece, key, device, variant=pin)
    except Unsupported as e:
        words = e.reason
    raise Unsupported(f"no-cell:variant:{pin}", words) from None


SERVED_PIECES: Dict[str, int] = {}
_PIECE_NOTES: Dict[str, bool] = {}


def _epilogue_statements_piece(err: "Unsupported", W, device, *, pinned: bool) -> dict:
    """Fall back to the lnl epilogue when the table disables the fused one."""
    from opt_core.kernels.cell_words import is_off_word, off_why

    # Raise copies of `err`, to avoid a reference cycle that would keep the caller's tensors alive.
    if pinned or not is_off_word(err.reason):
        raise Unsupported(err.reason, err.detail) from None
    try:
        row = find_cell("lnl", "gate_transpose", (W.H * W.D,), device)
    except Unsupported:
        raise Unsupported(err.reason, err.detail) from None
    _carried("lnl_fused")
    tag = "epilogue=fpf>lnl(off:%s)@%dx%dx%d" % (off_why(err.reason) or "not-measured", W.C_out, W.H, W.D)
    SERVED_PIECES[tag] = SERVED_PIECES.get(tag, 0) + 1
    if tag not in _PIECE_NOTES:
        _PIECE_NOTES[tag] = True
        sys.stderr.write(
            "[opt_core/pair_fused] %s: the fused epilogue is disabled for this shape (%s), using "
            "the lnl epilogue instead\n" % (tag, err.reason)
        )
    return dict(row, impl="lnl")


def composition_rows():
    return list((_cells_doc().get("compositions") or {}).get("rows") or [])


def composition_for(piece: str, cc, dtype, key, ln: str):
    ccw = cc if isinstance(cc, str) else "%d.%d" % (int(cc[0]), int(cc[1]))
    dt = {"torch.bfloat16": "bf16", "torch.float32": "fp32", "torch.float16": "fp16"}.get(
        str(dtype), str(dtype).replace("torch.", "")
    )
    for r in composition_rows():
        if (
            r.get("piece") == piece
            and r.get("cc") == ccw
            and r.get("dtype") in (dt, "*")
            and [int(x) for x in r.get("key", [])] == [int(x) for x in key]
            and r.get("ln", "*") in (ln, "*")
            and r.get("applies", "default") == "default"
        ):
            return r
    return None


def _prologue_statements_piece(err: "Unsupported", W, z, *, ln: str, pinned: bool) -> dict:
    """Fall back to the torch prologue if the table selects it for this call."""
    # Raise copies of `err`, to avoid a reference cycle that would keep `z` alive.
    if pinned:
        raise Unsupported(err.reason, err.detail) from None
    import torch as _t

    if not (_t.is_tensor(z) and z.is_cuda):
        raise Unsupported(err.reason, err.detail) from None
    cc = _t.cuda.get_device_capability(z.device)
    dt = _t.get_autocast_dtype("cuda") if _t.is_autocast_enabled() else z.dtype
    row = composition_for("prologue", cc, dt, (W.C, W.H, W.D), ln)
    if row is None or row.get("impl") != "torch":
        raise Unsupported(err.reason, err.detail) from None
    tag = "prologue=fpf>torch(compose:%s)@%dx%dx%d" % (row["id"], W.C, W.H, W.D)
    SERVED_PIECES[tag] = SERVED_PIECES.get(tag, 0) + 1
    if tag not in _PIECE_NOTES:
        _PIECE_NOTES[tag] = True
        sys.stderr.write(
            "[opt_core/pair_fused] %s: no fused prologue configuration for this shape (%s), using the "
            "PyTorch prologue instead\n" % (tag, err.reason)
        )
    return {
        "id": "compose:%s" % row["id"],
        "impl": "torch",
        "variant": None,
        "cfg": {},
        "triton": "*",
        "cc": row["cc"],
        "status": "composition",
    }


def engage_rows():
    """Return the table rows that send some shapes and dtypes to the upstream block."""
    return list((_cells_doc().get("engage") or {}).get("rows") or [])


def engage(cc, dtype, head_dim, heads, keys, *, variant=None, engage_cells=False):
    """Return (False, reason) if a table row says to fall back to upstream, else (True, "")."""
    ccw = cc if isinstance(cc, str) else "%d.%d" % (int(cc[0]), int(cc[1]))
    dt = {"torch.bfloat16": "bf16", "torch.float32": "fp32", "torch.float16": "fp16"}.get(
        str(dtype), str(dtype).replace("torch.", "")
    )
    for r in engage_rows():
        if str(r.get("cc")) != ccw or str(r.get("dtype")) != dt:
            continue
        if r.get("head_dim") not in ("*", None) and int(r["head_dim"]) != int(head_dim):
            continue
        if r.get("heads") not in ("*", None) and int(r["heads"]) != int(heads):
            continue
        rv = r.get("variant", "*")
        if rv != "*" and str(rv) != str(variant or ""):
            continue
        if r.get("applies") == "opt_in" and not engage_cells:
            continue
        lo, hi = r.get("keys_min_exclusive"), r.get("keys_max_exclusive")
        k = int(keys)
        if (lo is None or k > int(lo)) and (hi is None or k < int(hi)):
            return False, "cell:%s:%s" % (r.get("id"), r.get("reason", "stock_block"))
    return True, ""


def _cells_doc():
    import json as _json

    if "_doc" not in _ENGAGE_MEMO:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pair_fused_cells.json")) as fh:
            _ENGAGE_MEMO["_doc"] = _json.load(fh)
    return _ENGAGE_MEMO["_doc"]


_ENGAGE_MEMO: Dict[str, Any] = {}


def _plan_triattn(
    z, W, mask, *, impl, core, ending, ln, residual=False, variant=None, engage_cells=False, float16=False
):
    if impl not in IMPLS:
        raise Unsupported("impl:" + str(impl))
    if not _core_ok(core):
        raise Unsupported("core:" + str(core))
    if ln not in ("fused", "stock"):
        raise Unsupported("ln:" + str(ln))
    _check_z(z, W, allow_fp32=(not residual and impl in ("fpf", "torch")), fused=(impl != "torch"), float16=float16)
    _key_mask(mask, z, ending)
    try:
        import torch as _t

        if _t.is_tensor(z) and z.is_cuda and z.dim() >= 3:
            _cc = _t.cuda.get_device_capability(z.device)
            _dt = _t.get_autocast_dtype("cuda") if _t.is_autocast_enabled() else z.dtype
            ok_, why_ = engage(_cc, _dt, W.D, W.H, int(z.shape[-2]), variant=variant, engage_cells=engage_cells)
            if not ok_:
                raise Unsupported(why_)
    except Unsupported:
        raise
    except Exception as e:  # noqa: BLE001  # Ignore errors from the check itself, except OOM.
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
    # With ln='stock', this call uses the exact construction: refused by name at the row counts the
    # card's cuBLAS order differs (exact_rows).
    if impl == "fpf" and ln == "stock":
        _exact_rows_check("prologue", z, W.C)
    plan = {"impl": impl}
    pv, ev = _variant_pins(variant, ("prologue", "epilogue"))
    if impl == "torch":
        pass
    elif impl == "fpf":
        import torch

        fp32z = z.dtype == torch.float32
        if ln == "stock":
            pro_ok = ("prologue_v4", "v3")
        elif fp32z:
            pro_ok = ("v3_fp32z",)
        else:
            pro_ok = ("mkpf_f1", "v3")
        epi_ok = ("epilogue_v3", "v2")
        if float16:
            pro_ok, epi_ok = ("v3",), ("v2",)
        try:
            plan["prologue"] = _pick("fpf", "prologue", (W.C, W.H, W.D), z.device, pro_ok, pv)
        except Unsupported as e_:
            plan["prologue"] = _prologue_statements_piece(e_, W, z, ln=ln, pinned=pv is not None)
            plan["prologue_impl"] = "torch"
        try:
            plan["epilogue"] = _pick("fpf", "epilogue", (W.C_out, W.H, W.D), z.device, epi_ok, ev)
        except Unsupported as e_:
            plan["epilogue"] = _epilogue_statements_piece(e_, W, z.device, pinned=ev is not None)
            plan["epilogue_impl"] = "lnl"
        if plan.get("prologue_impl") != "torch":
            _carried("fpf_triatt_pro", "prologue")
        if plan.get("epilogue_impl") != "lnl":
            _carried("fpf_triatt_epi", "epilogue")
        if plan["prologue"]["variant"] == "prologue_v4" or plan["epilogue"]["variant"] == "epilogue_v3":
            _carried("fpf_glue_v2", "kernels")
        if plan["prologue"]["variant"] == "mkpf_f1":
            _carried("fpf_mkpf", "kernels")
    else:
        plan["prologue"] = find_cell("lnl", "ln_linear", (W.C,), z.device)
        plan["epilogue"] = find_cell("lnl", "gate_transpose", (W.H * W.D,), z.device)
        _carried("lnl_fused")
    if float16 and (impl != "fpf" or ln != "fused" or plan["prologue"]["variant"] != "v3"):
        raise Unsupported("dtype:float16", "needs the fused prologue v3")
    if not callable(core):
        if W.D not in (16, 32, 64, 128):
            raise Unsupported(f"head_dim:{W.D}")
        # `default` and `tier:<mode>` can fall back to flash_triattn, so load it now.
        if core in ("flash_triattn", DEFAULT_CORE) or tier_core_word(core) is not None:
            _carried("flash_triattn")
        else:
            k2b = _carried("fpf_triatt_k2b")
            plan["k2b_table"] = _K2B_TABLE_ID[0]
            note = getattr(k2b.K2B, "cells_note", None)
            plan["k2b_cells_note"] = (note() if callable(note) else None) or ""
    return plan


FOLD_VARIANT = "v2_fold"


def _plan_transition(x, T, *, impl, ln, residual=False, variant=None, mask=None, variants=None, float16=False):
    import torch

    if impl not in ("fpf", "lnl"):
        raise Unsupported("impl:" + str(impl))
    if ln not in ("fused", "stock"):
        raise Unsupported("ln:" + str(ln))
    if not (torch.is_tensor(x) and x.is_cuda):
        raise Unsupported("device")
    if x.dtype == torch.float32 and not (not residual and impl == "fpf"):
        raise Unsupported(
            "dtype:float32", "fp32 x is supported only with residual=False and impl fpf (the bf16 update is returned)"
        )
    if x.dtype not in ((torch.float16,) if float16 and impl == "fpf" else (torch.bfloat16, torch.float32)):
        raise Unsupported("dtype:" + str(x.dtype).replace("torch.", ""))
    if x.dim() < 2 or x.shape[-1] != T.C:
        raise Unsupported(f"c:{x.shape[-1]}!={T.C}")
    if x.stride(-1) != 1:
        raise Unsupported("stride")
    # With ln='stock', this call uses the exact construction: refused by name at the row counts the
    # card's cuBLAS order differs (exact_rows).
    if impl == "fpf" and ln == "stock":
        _exact_rows_check("transition", x, T.C)
    if impl == "fpf":
        (pin,) = _variant_pins(variant, ("transition",))
        if ln == "stock":
            ok = ("transition_v3", "v1")
        elif x.dtype == torch.float32:
            ok = ("v1_fp32x",)
        else:
            ok = ("v1",)
            if variants is not None:
                ok = tuple(v for v in variants if v in (FOLD_VARIANT, "v1")) or ok
            elif pin == FOLD_VARIANT:
                ok = (FOLD_VARIANT,)
        if mask is not None and mask.numel() != x.numel() // T.C:
            raise Unsupported(
                "mask-rows",
                f"mask {tuple(mask.shape)} does not match {x.numel() // T.C} rows, expected one value per row of x",
            )
        row = _pick("fpf", "transition", (T.C, T.NH), x.device, ok, pin)
        if float16 and row["variant"] != FOLD_VARIANT:
            raise Unsupported("dtype:float16", f"only the {FOLD_VARIANT} kernel takes float16")
        if mask is not None and row["variant"] != FOLD_VARIANT:
            raise Unsupported(
                "mask:variant:" + str(row["variant"]),
                f"only the {FOLD_VARIANT} kernel supports a row mask, other variants require mask=None (the caller "
                "must multiply the update by the mask)",
            )
        if row["variant"] == FOLD_VARIANT:
            _carried("fpf_transition_v2", "kernel")
        else:
            _carried("fpf_transition", "transition")
        if row["variant"] == "transition_v3":
            _carried("fpf_glue_v2", "kernels")
        return {"impl": "fpf", "transition": row}
    if mask is not None:
        raise Unsupported("mask:impl:lnl")
    row = find_cell("lnl", "fused_transition", (T.C, T.NH), x.device)
    _carried("lnl_fused")
    return {"impl": "lnl", "transition": row}


class _Owner:
    """Substitute for the model module that the fpf kernels expect."""

    __slots__ = ("_fpf_cache", "__dict__")


def _owner(W: TriAttnWeights, device):
    o = _Owner()
    o._fpf_cache = W._fpf_cache
    if W._fpf_cache["triatt_pro"]["dev"] != device:
        raise Unsupported("device-mismatch", f"weights on {W._fpf_cache['triatt_pro']['dev']}, z on {device}")
    return o


def prologue(
    z,
    W: TriAttnWeights,
    *,
    ending: bool = False,
    ln: str = "fused",
    x_ln=None,
    impl: str = "fpf",
    bias_frame: str = "x",
    write_x: bool = False,
    _plan=None,
):
    """Compute q, k, v, gate and pair bias from z.

    Returns q, k, v [B, I, H, J, D] bf16, pre-sigmoid g [B, I, J, H*D] bf16, bias [B, 1, H, I, J] fp32.
    If ln is not 'fused', x_ln must be LayerNorm(z), transposed when `ending` is set.
    """
    if write_x:
        raise Unsupported("write_x", "returning the normalized x is not supported")
    import torch

    plan = (
        _plan
        if _plan is not None
        else _plan_triattn(z, W, None, impl=impl, core="flash_triattn", ending=ending, ln=ln, residual=False)
    )
    if impl == "fpf" and plan.get("prologue_impl") == "torch":
        impl = "torch"
    if bias_frame not in ("x", "z"):
        raise Unsupported("bias_frame:" + str(bias_frame))
    z4 = z if z.dim() == 4 else z.unsqueeze(0)
    B = z4.shape[0]
    if ln == "stock":
        if x_ln is None:
            raise Unsupported("ln:stock-needs-x_ln")
        x4 = x_ln if x_ln.dim() == 4 else x_ln.unsqueeze(0)
        if (
            tuple(x4.shape) != (B, z4.shape[1], z4.shape[2], W.C)
            or x4.dtype != torch.bfloat16
            or not x4[0].is_contiguous()
        ):
            raise Unsupported("x_ln-shape", str(tuple(x4.shape)))
    else:
        x4 = None
    if impl == "fpf":
        PRO = _carried("fpf_triatt_pro", "prologue")
        row = plan["prologue"]
        cfg = dict(row["cfg"])
        variant = row["variant"]
        tt = row["triton"] if row.get("triton", "*") != "*" else _stack(z.device)[1]
        owner = _owner(W, z.device)
        cch = W._fpf_cache["triatt_pro"]
        outs = []
        for b in range(B):
            zb = z4[b]
            xb = None if x4 is None else x4[b]
            if zb.dtype == torch.float32:
                if ln == "stock":
                    zb = xb.transpose(0, 1) if ending else xb  # Placeholder for z, since the kernel reads only x_ln.
                else:
                    base_cfg = {k: cfg[k] for k in ("BI", "BJ", "num_warps", "num_stages") if k in cfg}
                    outs.append(_launch_fpf_prologue_fp32z(PRO, cch, zb, ending=ending, cfg=base_cfg))
                    continue
            if variant == "mkpf_f1":
                MK = _carried("fpf_mkpf", "kernels")
                kcfg = {
                    k: cfg[k]
                    for k in ("BI", "BJ", "num_warps", "num_stages", "BN", "NUM_STAGES_W", "WS", "GROUP_I")
                    if k in cfg
                }
                outs.append(
                    MK.prologue_ln(
                        owner,
                        zb,
                        cch,
                        kcfg,
                        ending=bool(ending),
                        ln_arith=cfg.get("ln_arith", "fused"),
                    )
                )
                continue
            if variant == "prologue_v4":
                GK = _carried("fpf_glue_v2", "kernels")
                outs.append(GK.prologue_v4(owner, xb, cch, cfg))
            else:
                base_cfg = {k: cfg[k] for k in ("BI", "BJ", "num_warps", "num_stages") if k in cfg}
                outs.append(
                    run_cell(
                        "pair_fused:prologue",
                        row["cc"],
                        tt,
                        lambda c, zb=zb, xb=xb: PRO.triatt_prologue(
                            owner,
                            zb,
                            ending=ending,
                            ln_mode=("stock" if ln == "stock" else "fused"),
                            x_ln=xb,
                            write_x=False,
                            cfg=c,
                        ),
                        base_cfg,
                        dims=shape_dims("fpf", "prologue", (W.C, W.H, W.D)),
                        key=(W.C, W.H, W.D),
                    )
                )

        def _stk(i):
            return torch.stack([o[i] for o in outs]) if B > 1 else outs[0][i].unsqueeze(0)

        q, k, v, g = _stk(0), _stk(1), _stk(2), _stk(3)
        if W.bqkvg is not None:  # The fpf prologue has no bias operand, so add the gate bias here.
            g = g + W.b_g  # This bf16 add rounds differently from upstream's fp32-accumulate addmm.
        bias = _stk(4).unsqueeze(1)
        bias_in = "x"
    elif impl == "torch":
        import torch.nn.functional as Fn

        if ln == "stock":
            y16 = x4
        else:
            x4f = (z4.transpose(1, 2) if ending else z4).float()
            y16 = Fn.layer_norm(x4f, (W.C,), W.lnw32, W.lnb32, W.eps).to(torch.bfloat16)
        qkvg = Fn.linear(y16, W.wqkvg, W.bqkvg)
        HD = W.H * W.D
        q = qkvg[..., 0:HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        k = qkvg[..., HD : 2 * HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        v = qkvg[..., 2 * HD : 3 * HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        g = qkvg[..., 3 * HD : 4 * HD]
        bias = Fn.linear(y16, W.wb).permute(0, 3, 1, 2).float().unsqueeze(1)
        bias_in = "x"
    else:
        RFU = _carried("lnl_fused")
        import torch.nn.functional as Fn

        if ln == "stock":
            y16 = x4
            b16 = Fn.linear(y16, W.wb_pad)
            bias_in = "x"
        else:
            y16, b16 = RFU.ln_linear(z4, W.lnw32, W.lnb32, W.wb_pad, eps=W.eps, write_y=True, transpose=bool(ending))
            bias_in = "z"
        qkvg = Fn.linear(y16, W.wqkvg, W.bqkvg)
        HD = W.H * W.D
        q = qkvg[..., 0:HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        k = qkvg[..., HD : 2 * HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        v = qkvg[..., 2 * HD : 3 * HD].unflatten(-1, (W.H, W.D)).permute(0, 1, 3, 2, 4)
        g = qkvg[..., 3 * HD : 4 * HD]
        bias = b16[..., : W.H].permute(0, 3, 1, 2).float().unsqueeze(1)
    if ending and bias_in != bias_frame:
        bias = bias.transpose(-1, -2)  # LayerNorm is per position, so transposing z just transposes the bias.
    return q, k, v, g, bias


def _launch_fpf_prologue_fp32z(PRO, cch: dict, z, *, ending: bool, cfg: dict):
    """Launch the prologue kernel on fp32 z, with LayerNorm computed in-kernel.

    This is fpf_triatt_pro.prologue.triatt_prologue's launch statement with the same argument list.
    """
    import torch, triton

    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    if z.dim() != 3 or z.shape[-1] != C or z.stride(-1) != 1:
        raise Unsupported("z-layout", f"{tuple(z.shape)} {z.stride()}")
    if ending:
        NI, NJ, s_zi, s_zj = z.shape[1], z.shape[0], z.stride(1), z.stride(0)
    else:
        NI, NJ, s_zi, s_zj = z.shape[0], z.shape[1], z.stride(0), z.stride(1)
    HD = H * D
    BI, BJ, NW, NS = cfg["BI"], cfg["BJ"], cfg["num_warps"], cfg["num_stages"]
    BN = min(128, HD)
    if HD % BN:
        raise Unsupported(f"hd:{HD}")
    dev = z.device
    q = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    k = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    v = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    g = torch.empty((NI, NJ, HD), dtype=torch.bfloat16, device=dev)
    bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    PRO._triatt_prologue_kernel[grid](
        z, z, cch["lnw"], cch["lnb"], cch["wqkvg"], cch["wb"],
        q, k, v, g, bias, g,
        NI, NJ, s_zi, s_zj, cch["eps"],
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        LN_MODE=1,
        WRITE_X=False,
        DOT_F32=False,
        num_warps=NW,
        num_stages=NS,
    )
    return q, k, v, g, bias


def tier_core_word(core) -> Optional[str]:
    if isinstance(core, str) and core.startswith(TIER_CORE_PREFIX) and len(core) > len(TIER_CORE_PREFIX):
        return core[len(TIER_CORE_PREFIX) :]
    return None


def _core_ok(core) -> bool:
    return callable(core) or core == DEFAULT_CORE or core in CORES or tier_core_word(core) is not None


def default_core_off() -> Optional[str]:
    words = [
        w.strip()
        for w in os.environ.get("MODEL_OPT_LEVERS_OFF", "").replace(",", " ").replace(";", " ").split()
        if w.strip()
    ]
    for w in DEFAULT_CORE_OFF_WORDS:
        if w in words:
            return w
    return None


def default_core_for(cc, dtype: str, head_dim: int, heads: int, n_keys: int) -> str:
    """Return the attention core that `core="default"` picks for this GPU, dtype and shape."""
    if default_core_off():
        return "flash_triattn"
    ccw = ("%d.%d" % (int(cc[0]), int(cc[1]))) if isinstance(cc, (tuple, list)) else str(cc)
    thr = DEFAULT_CORE_TABLE.get((ccw, str(dtype), int(head_dim), int(heads)))
    return "tier:fast" if (thr is not None and int(n_keys) >= thr) else "flash_triattn"


def _tier_stack(T, word: str, cc) -> Optional[str]:
    base = str(word).split("@")[0]
    if not (base in ("fast", "big", "cuda_sm90a", "triattn_native")):
        return None
    if tuple(cc) == (9, 0):
        from opt_core.kernels.triattn import cuda_sm90a as _C

        return _C.stack_key()
    if tuple(cc) == (8, 0):
        from opt_core.kernels.triattn import triattn_native as _K

        return _K.stack_key()
    return None


def resolve_tier_core(
    word: str,
    cc,
    dtype,
    head_dim: int,
    heads: int,
    n_keys: int,
    *,
    form: str = "bias_only",
    direction: str = "fwd",
    stack: Optional[str] = None,
    exact_stack: Optional[str] = None,
):
    """Select the attention kernel for `word`, a mode or kernel name."""
    from opt_core.kernels import triattn as T

    base = str(word).split("@")[0]
    if base == "big" and "big" not in getattr(T, "TIER_WORDS", ()):
        word, base = "fast" + str(word)[len("big") :], "fast"
    st = stack if stack is not None else _tier_stack(T, word, cc)
    xst = exact_stack
    if xst is None and (base == "exact" or T.rows().get(base, {}).get("class") == "exact"):
        xst = T.exact_stack_key(cc)
    return T.select(
        cc, dtype, int(head_dim), int(heads), int(n_keys), direction, word=word, stack=st, form=form, exact_stack=xst
    )


def _call_class(q, k):
    import torch

    cc = tuple(torch.cuda.get_device_capability(q.device)) if q.is_cuda else (0, 0)
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else q.dtype
    dtype = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(dt, str(dt))
    return cc, dtype, int(q.shape[-1]), (int(q.shape[-3]) if q.dim() >= 3 else 1), int(k.shape[-2])


def _tier_note(msg: str) -> None:
    print("[opt_core/pair_fused] " + msg, file=sys.stderr, flush=True)


def _tier_core_attention(word: str, q, k, v, bias, mask5, sc, tag: str = ""):
    """Run the kernel that kernels.triattn selects, or fall back to flash_triattn."""
    import torch
    from opt_core.kernels import triattn as T

    cc, dtype, D, H, S = _call_class(q, k)
    direction = T.FWDBWD if (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)) else T.FWD
    form = "mask_bias" if mask5 is not None else "bias_only"
    key = (word, cc, dtype, D, H, S, form, direction, q.get_device())
    ent = _TIER_CORE_MEMO.get(key)
    if ent is None:
        try:
            sel = resolve_tier_core(word, cc, dtype, D, H, S, form=form, direction=direction)
            ent = ("row", sel)
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _tier_note(
                    "core tier:%s: using kernel %s (configuration %s%s, cc %d.%d %s D%d H%d keys %d %s)"
                    % (
                        word, sel.row, sel.cell, "" if sel.measured else " (nearest)", cc[0],
                        cc[1], dtype, D, H, S, form,
                    )
                )
        except T.Refusal as r:
            ent = ("refused", str(r.kind), getattr(r, "row", None), getattr(r, "fallback", None))
            _tier_note(
                "core tier:%s is not supported by kernels.triattn (%s, kernel %s), falling back to flash_triattn (cc "
                "%d.%d %s D%d H%d keys %d %s)" % (word, ent[1], ent[2], cc[0], cc[1], dtype, D, H, S, form)
            )
        _TIER_CORE_MEMO[key] = ent
    if ent[0] == "row":
        sel = ent[1]
        try:
            o = T.triangle_attention(q, k, v, bias, mask5, sc, word=word, selection=sel, form=form)
            nm = "%stier:%s=%s" % (tag, word, sel.row)
            SERVED_CORES[nm] = SERVED_CORES.get(nm, 0) + 1
            return o
        except T.Refusal as r:
            ent = ("refused", str(r.kind), sel.row, getattr(r, "fallback", None))
            _TIER_CORE_MEMO[key] = ent
            _tier_note(
                "core tier:%s: kernel %s does not support this call (%s), falling back to flash_triattn (cc "
                "%d.%d %s D%d H%d keys %d %s)" % (word, sel.row, ent[1], cc[0], cc[1], dtype, D, H, S, form)
            )
    nm = "%stier:%s=flash_triattn(refused:%s)" % (tag, word, ent[1])
    SERVED_CORES[nm] = SERVED_CORES.get(nm, 0) + 1
    with torch.cuda.device_of(q):
        return _carried("flash_triattn").flash_triangle_attention(q, k, v, bias, mask=mask5, scale=sc)


def _default_core_attention(q, k, v, bias, mask5, sc):
    cc, dtype, D, H, S = _call_class(q, k)
    if default_core_for(cc, dtype, D, H, S) == "tier:fast":
        return _tier_core_attention("fast", q, k, v, bias, mask5, sc, tag="default=")
    SERVED_CORES["default=flash_triattn"] = SERVED_CORES.get("default=flash_triattn", 0) + 1
    return _carried("flash_triattn").flash_triangle_attention(q, k, v, bias, mask=mask5, scale=sc)


def core_attention(q, k, v, bias, mask5=None, *, core: Any = DEFAULT_CORE, scale: Optional[float] = None):
    """Return softmax(scale * q @ k^T + bias) @ v, with shape [B, I, H, J, D]."""
    D = q.shape[-1]
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    if callable(core):
        SERVED_CORES["callable"] = SERVED_CORES.get("callable", 0) + 1
        return core(q, k, v, bias, mask5, sc)
    if getattr(getattr(mask5, "dtype", None), "is_floating_point", False):
        from opt_core.kernels.triattn import _boolean_mask

        mask5 = _boolean_mask(mask5)
    if core == DEFAULT_CORE:
        return _default_core_attention(q, k, v, bias, mask5, sc)
    tw = tier_core_word(core)
    if tw is not None:
        return _tier_core_attention(tw, q, k, v, bias, mask5, sc)
    if core == "flash_triattn":
        SERVED_CORES["flash_triattn"] = SERVED_CORES.get("flash_triattn", 0) + 1
        return _carried("flash_triattn").flash_triangle_attention(q, k, v, bias, mask=mask5, scale=sc)
    if core == "k2b":
        SERVED_CORES["k2b"] = SERVED_CORES.get("k2b", 0) + 1
        return _carried("fpf_triatt_k2b").attn_k2b(q, k, v, bias, mask=mask5, scale=sc)
    raise Unsupported("core:" + str(core))


def _add_update(z, u):
    """Compute z += u in place.

    PyTorch is slow to add bf16 to float16, so gate_residual handles contiguous float16 z, with the
    same result.
    """
    import torch

    if z.dtype == torch.float16 and z.is_contiguous() and z.shape == u.shape:
        from opt_core.kernels.dtk_kernels import gate_residual

        z, u, n = z.view(-1), u.reshape(-1), z.numel() // 1024 * 1024
        rows = z[:n].view(-1, 1024)
        gate_residual(u[:n].view(-1, 1024), res=rows, out=rows)
        z, u = z[n:], u[n:]
    z += u


def epilogue(
    o,
    g,
    W: TriAttnWeights,
    z=None,
    *,
    ending: bool = False,
    residual: bool = False,
    impl: str = "fpf",
    o_layout: str = "ihjd",
    out=None,
    _plan=None,
):
    """Apply the sigmoid gate and output projection, optionally adding into z.

    With residual=False and ending=True, the returned update is transposed relative to z.
    """
    import torch

    if impl == "fpf" and _plan is not None and _plan.get("epilogue_impl") == "lnl":
        impl = "lnl"
    if impl == "fpf":
        if _plan is not None:
            plan = _plan
        else:
            try:
                plan = {
                    "epilogue": pick_cell(
                        "fpf",
                        "epilogue",
                        (W.C_out, W.H, W.D),
                        o.device,
                        ("epilogue_v3", "v2") if o_layout == "ihjd" else ("v2",),
                    )
                }
            except Unsupported as e_:
                _epilogue_statements_piece(e_, W, o.device, pinned=False)
                return epilogue(o, g, W, z, ending=ending, residual=residual, impl="lnl", o_layout=o_layout, out=out)
        row = plan["epilogue"]
        cfg = dict(row["cfg"])
        variant = row["variant"]
        zz = None
        if residual:
            if z is None:
                raise Unsupported("residual-needs-z")
            zz = z if z.dim() == 4 else z.unsqueeze(0)
        if variant == "epilogue_v3" and o_layout == "ihjd":  # epilogue_v3 kernel reads the cuEq layout only
            GK = _carried("fpf_glue_v2", "kernels")
            u = GK.epilogue_v3(o, g, W.wo16, zz, ending=ending, residual=residual, out=out, cfg=cfg, woT16=W.woT16)
        else:
            EPI = _carried("fpf_triatt_epi", "epilogue")
            o = o.to(torch.bfloat16)  # Some attention kernels return float32 under float32 autocast.
            base = {k: cfg[k] for k in ("KVER", "BI", "BJ", "num_warps", "num_stages", "EXP") if k in cfg}
            tt = row["triton"] if row.get("triton", "*") != "*" else _stack(o.device)[1]
            u = run_cell(
                "pair_fused:epilogue",
                row["cc"],
                tt,
                lambda c: EPI.triatt_epilogue(
                    o, g, W.wo16, zz, ending=ending, residual=residual, out=out, cfg=c, woT16=W.woT16, o_layout=o_layout
                ),
                base,
                dims=shape_dims("fpf", "epilogue", (W.C_out, W.H, W.D)),
                key=(W.C_out, W.H, W.D),
            )
        if W.b_o is not None:
            if residual:
                zz += W.b_o
            else:
                u = u + W.b_o
        return z if residual else u
    if impl == "torch":
        import torch.nn.functional as Fn

        o5 = o if o.dim() == 5 else o.unsqueeze(0)
        o_t = o5.permute(0, 1, 3, 2, 4) if o_layout == "ihjd" else o5
        g4 = g if g.dim() == 4 else g.unsqueeze(0)
        gs = torch.sigmoid(g4.float()).to(torch.bfloat16)  # ATen sigmoid under opmath == sigmoid(float).to(bf16).
        gated = (o_t.float() * gs.unflatten(-1, (W.H, W.D)).float()).to(torch.bfloat16).flatten(-2)
        u = Fn.linear(gated, W.wo16, W.b_o)
        if residual:
            if z is None:
                raise Unsupported("residual-needs-z")
            zz = z if z.dim() == 4 else z.unsqueeze(0)
            zz += u.transpose(1, 2) if ending else u
            return z
        return u
    RFU = _carried("lnl_fused")
    import torch.nn.functional as Fn

    o5 = o if o.dim() == 5 else o.unsqueeze(0)
    if o_layout == "ijhd":
        o5 = o5.permute(0, 1, 3, 2, 4)
    o5 = o5.contiguous()
    g4 = g if g.dim() == 4 else g.unsqueeze(0)
    HD = W.H * W.D
    if g4.stride(-1) == 1 and g4.stride(-2) >= HD and g4.dim() == 4:
        base = (
            g4._base
            if (
                g4._base is not None
                and g4._base.dim() == 4
                and g4._base.is_contiguous()
                and g4._base.shape[:3] == g4.shape[:3]
            )
            else None
        )
        if base is not None:
            goff = (g4.data_ptr() - base.data_ptr()) // g4.element_size()
            y = RFU.gate_transpose(o5, base, int(goff), transpose=bool(ending))
        else:
            y = RFU.gate_transpose(o5, g4.contiguous(), 0, transpose=bool(ending))
    else:
        y = RFU.gate_transpose(o5, g4.contiguous(), 0, transpose=bool(ending))
    u = Fn.linear(y, W.wo16, W.b_o)  # For the ending node, gate_transpose has already restored z's axis order.
    if residual:
        if z is None:
            raise Unsupported("residual-needs-z")
        zz = z if z.dim() == 4 else z.unsqueeze(0)
        _add_update(zz, u)
        return z
    if ending:
        return u.transpose(1, 2)
    return u


def tri_attn_block(
    z,
    W: TriAttnWeights,
    mask=None,
    *,
    ending: bool = False,
    residual: bool = False,
    impl: str = "fpf",
    core: Any = DEFAULT_CORE,
    ln: str = "fused",
    x_ln=None,
    scale: Optional[float] = None,
    bias_frame: str = "x",
    variant=None,
    engage_cells: bool = False,
    float16: bool = False,
):
    """Run the prologue, attention core and epilogue.

    With residual=True, z is updated in place.
    """
    plan = _plan_triattn(
        z,
        W,
        mask,
        impl=impl,
        core=core,
        ending=ending,
        ln=ln,
        residual=residual,
        variant=variant,
        engage_cells=engage_cells,
        float16=float16,
    )
    _count_rows(plan)
    m5 = _key_mask(mask, z, ending)
    q, k, v, g, bias = prologue(
        z, W, ending=ending, ln=ln, x_ln=x_ln, impl=plan.get("prologue_impl", impl), bias_frame=bias_frame, _plan=plan
    )
    o = core_attention(q, k, v, bias, m5, core=core, scale=scale)
    u = epilogue(
        o, g, W, z, ending=ending, residual=residual, impl=plan.get("epilogue_impl", impl), o_layout="ihjd", _plan=plan
    )
    if residual:
        return u
    u = u if z.dim() == 4 else u[0]
    return u.transpose(-2, -3) if ending else u


def transition(
    x,
    T: TransitionWeights,
    *,
    residual: bool = False,
    ln: str = "fused",
    x_ln=None,
    impl: str = "fpf",
    variant=None,
    out=None,
    mask=None,
    binary_mask=None,
    variants=None,
    silu: str = "swiglu",
    float16: bool = False,
):
    """Compute the fused SwiGLU transition on LayerNorm(x).

    binary_mask=True requires mask values of 0 or 1. `out` may alias `x` under `v2_fold`.

    With silu='liger', rounding is as in the Liger-Kernel SiLU*b form.
    """
    import torch

    if silu not in ("swiglu", "liger"):
        raise Unsupported("silu-form-%s" % silu)
    plan = _plan_transition(
        x, T, impl=impl, ln=ln, residual=residual, variant=variant, mask=mask, variants=variants, float16=float16
    )
    if silu == "liger" and not (plan["impl"] == "fpf" and plan["transition"]["variant"] in ("v1", "v1_fp32x")):
        raise Unsupported("silu-liger-needs-v1", str(plan.get("transition", {}).get("variant")))
    _count_rows(plan)
    C = T.C
    lead = tuple(x.shape[:-1])
    # In-place output needs a view of x, not a copy.
    x2 = x.view(-1, C) if (out is not None and out is x) else x.reshape(-1, C)
    if plan["impl"] == "fpf" and plan["transition"]["variant"] == "v2_fold":
        row = plan["transition"]
        cfg = dict(row["cfg"])
        V2 = _carried("fpf_transition_v2", "kernel")
        P = T.v2_packed
        if P is None or P.wo.device != x2.device:
            P = V2.pack_weights(T.lnw32, T.lnb32, T.wa16, T.wb16, T.wo16, T.eps, x2.device)
            from opt_core.kernels.transition import _capturing

            if not _capturing():  # Weights packed during CUDA graph capture belong to that graph, so don't cache them.
                T.v2_packed = P
        out2 = out.view(-1, C) if out is not None else torch.empty(x2.shape, dtype=x2.dtype, device=x2.device)
        m1 = mask.reshape(-1) if mask is not None else None
        from opt_core.kernels import safe_settings as _ss

        try:
            V2._check(x2, P, m1, out2, x2.dtype)
            V2.launch(x2, P, m1, bool(residual), out2, cfg, binary_mask=binary_mask, numerics="exact")
        except V2.Unsupported as e:
            raise Unsupported("v2:" + e.reason) from None
        except _ss.catchable() as e:
            if not _ss.is_build_failure(e):
                raise
            raise Unsupported(
                f"no-cell:pair_fused:transition:build_failed:{type(e).__name__}",
                _ss.where_word(row["cc"], _stack(x2.device)[1]),
            ) from e
        return out2.view(lead + (C,)) if out is not None else out2.reshape(lead + (C,))
    if ln == "stock":
        if x_ln is None:
            raise Unsupported("ln:stock-needs-x_ln")
        y2 = x_ln.reshape(-1, C)
        if y2.shape != x2.shape or y2.dtype != torch.bfloat16 or y2.stride(-1) != 1:
            raise Unsupported("x_ln-shape", str(tuple(x_ln.shape)))
    if impl == "fpf":
        row = plan["transition"]
        cfg = dict(row["cfg"])
        variant = row["variant"]
        TR = _carried("fpf_transition", "transition")
        out2 = out.reshape(-1, C) if out is not None else torch.empty(x2.shape, dtype=torch.bfloat16, device=x2.device)
        res2 = x2 if residual else None
        src2 = y2 if ln == "stock" else x2
        if variant == "transition_v3" and ln == "stock":
            GK = _carried("fpf_glue_v2", "kernels")
            GK.transition_v3(src2, T.cache, out2, res2d=res2, cfg=cfg)
        else:
            run_cell(
                "pair_fused:transition",
                row["cc"],
                _stack(x2.device)[1] if row.get("triton", "*") == "*" else row["triton"],
                lambda c: _launch_fpf_transition(
                    TR,
                    src2,
                    T.cache,
                    out2,
                    res2,
                    ln_mode=(0 if ln == "stock" else 1),
                    cfg=c,
                    silu=(1 if silu == "liger" else 0),
                ),
                cfg,
                dims=shape_dims("fpf", "transition", (T.C, T.NH)),
                key=(T.C, T.NH),
            )
        return out2.reshape(lead + (C,))
    RFU = _carried("lnl_fused")
    if ln == "stock":
        raise Unsupported("ln:stock:lnl")
    y = RFU.fused_transition(x, T.lnw32, T.lnb32, T.wa16, T.wb16, T.wo16, eps=T.eps, residual=bool(residual))
    return y


def _launch_fpf_transition(TR, y2d, cache, out2d, res2d, ln_mode: int, cfg: dict, silu: int = 0):
    """Launch the same kernel as fpf_transition.transition._launch, with config `cfg`."""
    import triton

    M, C = y2d.shape
    wo16 = cache["wo16"]
    NH = wo16.shape[1]
    BM, BH, IL = cfg["BM"], cfg["BH"], cfg.get("IL", 0)
    if NH % BH != 0:
        raise Unsupported("cfg:BH", f"NH={NH} BH={BH}")
    if not (y2d.stride(1) == 1 and out2d.stride(1) == 1 and (res2d is None or res2d.stride(1) == 1)):
        raise Unsupported("stride")
    wab = cache["wabI16"] if IL == 1 else cache["wab16"]
    CP = triton.next_power_of_2(C)
    if M == 0:
        return out2d
    grid = (triton.cdiv(M, BM),)
    res = res2d if res2d is not None else out2d
    TR._fused_transition_kernel[grid](
        y2d, wab, wo16, out2d, res, cache["lnw16"], cache["lnb16"], M,
        y2d.stride(0), wab.stride(0), wo16.stride(0), out2d.stride(0), res.stride(0), cache["eps"],
        C=C,
        CP=CP,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=IL,
        HAS_RES=(res2d is not None),
        LN_MODE=ln_mode,
        SILU=silu,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out2d


def ln_linear(
    x, ln_w, ln_b, W, *, eps: float = 1e-5, write_y: bool = False, transpose: bool = False, impl: str = "lnl"
):
    """Fuse LayerNorm and a small projection.

    Returns (LN(x) if write_y else None, LN(x) @ W^T) in bf16. W is [NOUT, C] bf16 with NOUT a power
    of two >= 16.
    """
    if impl != "lnl":
        raise Unsupported("impl:" + str(impl))
    import torch

    if not x.is_cuda:
        raise Unsupported("device")
    C = x.shape[-1]
    find_cell("lnl", "ln_linear", (int(C),), x.device)
    RFU = _carried("lnl_fused")
    return RFU.ln_linear(x, ln_w, ln_b, W, eps=eps, write_y=write_y, transpose=transpose)


LEVER_NAME = "F3.pair_fused"


def _impl_string() -> str:
    """Return `<name>@<sha256 prefix>` for each bundled kernel source, joined by `+`."""
    import hashlib

    from opt_core import kernels as K

    main = {
        "fpf_triatt_pro": "prologue.py",
        "fpf_triatt_epi": "epilogue.py",
        "fpf_transition": "transition.py",
        "fpf_transition_v2": "kernel.py",
        "fpf_glue_v2": "kernels.py",
        "fpf_mkpf": "kernels.py",
        "fpf_triatt_k2b": "triatt_k2b.py",
        "lnl_fused": "lnl_fused.py",
        "flash_triattn": "flash_triattn.py",
    }
    parts = []
    for n, f in main.items():
        try:
            root = K.carried_path(n) if K.sums(n)["kind"] == "package" else K.KERNELS_DIR
            with open(os.path.join(root, f), "rb") as fh:
                parts.append(f"{n}@{hashlib.sha256(fh.read()).hexdigest()[:8]}")
        except Exception:
            parts.append(f"{n}@?")
    return "+".join(parts)


def ledger(name: str = LEVER_NAME, *, expected: Sequence[str] = (), min_tokens: int = 0, **kw):
    from opt_core.counters import Ledger

    return Ledger(name, impl=_impl_string(), origin="core", min_tokens=int(min_tokens), expected=tuple(expected), **kw)


def _evidence_head() -> dict:
    ev = {
        "cells": cells_sha256()[:8],
        "served_certified": SERVED_BY_STATUS["certified"],
        "served_candidate": SERVED_BY_STATUS["candidate"],
        "allow_candidate": int(allow_candidate()),
        "variants": ",".join(f"{k}:{v}" for k, v in sorted(SERVED_VARIANTS.items())) or "-",
        "cores": ",".join(f"{k}:{v}" for k, v in sorted(SERVED_CORES.items())) or "-",
    }
    if SERVED_PIECES:
        ev["pieces"] = ",".join(f"{k}:{v}" for k, v in sorted(SERVED_PIECES.items()))
    if _K2B_TABLE_ID[0]:
        ev["k2b_table"] = _K2B_TABLE_ID[0]
    if _K2B_NOTE[0]:
        ev["k2b_cells_note"] = _K2B_NOTE[0]
    return ev


def evidence_tail() -> dict:
    """Return the last fields of the status line: table keys, fallback settings and notes."""
    ev = {"keys": ",".join(f"{p}:{'+'.join(sorted(ks))}" for p, ks in sorted(SERVED_KEYS.items())) or "-"}
    words = [n.word() for _, n in sorted(_NETS.items()) if n.on]
    if words:
        ev["settings"] = ";".join(words)
    notes = [f"{name}:{n.note()}" for name, n in sorted(_NETS.items()) if n.note()]
    if notes:
        ev["cells_note"] = ";".join(notes)
    return ev


def evidence() -> dict:
    ev = _evidence_head()
    ev.update(evidence_tail())
    return ev


def emit_line(L, tag: str, **more) -> str:
    from opt_core.report import emit

    head, tail = _face_fields(_evidence_head(), more), _face_fields(evidence_tail(), more)
    return emit(L.line(tag, **head, **more, **tail))


def _face_fields(fields: dict, caller: dict) -> dict:
    """Return `fields` with keys that also appear in `caller` renamed to `face_<key>`."""
    out = {}
    for k, v in fields.items():
        if k in caller:
            if ("face_" + k) not in caller:
                out["face_" + k] = v
        else:
            out[k] = v
    return out


def describe() -> dict:
    from opt_core import kernels as K
    import opt_core

    out = {
        "opt_core": opt_core.__version__,
        "cells_sha256": cells_sha256(),
        "impls": list(IMPLS),
        "cores": list(CORES),
        "default_core": {
            "word": DEFAULT_CORE,
            "table": {
                "%s|%s|D%d|H%d" % k_: {"tier:fast_from_keys": v_} for k_, v_ in sorted(DEFAULT_CORE_TABLE.items())
            },
            "elsewhere": "flash_triattn",
            "off_word": default_core_off(),
        },
        "carried": {},
        **evidence(),
    }
    for n in _CARRIED:
        try:
            out["carried"][n] = {"version": K.sums(n)["version"], "files": K.sums(n)["files"]}
        except Exception as e:
            out["carried"][n] = {"error": repr(e)}
    out["compositions"] = [dict(r) for r in composition_rows()]
    return out


def _named_assertions(door: str):
    """Convert assertion errors from bundled kernels into Unsupported errors."""
    import functools

    def deco(fn):
        @functools.wraps(fn)
        def guarded(*a, **k):
            try:
                return fn(*a, **k)
            except AssertionError as e:
                raise Unsupported("assert:" + door, (str(e).strip() or "assert").replace("\n", " ")[:160]) from None

        return guarded

    return deco


prologue = _named_assertions("prologue")(prologue)
epilogue = _named_assertions("epilogue")(epilogue)
tri_attn_block = _named_assertions("tri_attn_block")(tri_attn_block)
transition = _named_assertions("transition")(transition)
ln_linear = _named_assertions("ln_linear")(ln_linear)
core_attention = _named_assertions("core_attention")(core_attention)
