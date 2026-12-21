"""Raise upstream's attention chunk size when GPU memory allows.

Upstream picks the chunk size from the token count, as in opendde/model/opendde.py:1796-1836.
`_get_dynamic_chunk_size` looks it up in a threshold table (as in
opendde/config/model_base.py:44-51), and `_bound_pairformer_chunk_size` clamps it. This module can
lift the clamp when enough memory is free. Results may differ slightly from upstream.
"""

from __future__ import annotations

import contextlib
import os
import sys

# Import opt_core lazily, since modes.resolve may run without it.

TARGET = "opendde.model.opendde"
CLASS = "OpenDDE"
RESOLVE, LOOP = "_resolve_pairformer_chunk_size", "_main_inference_loop"
TAG = "opendde-opt"
HEADS = 4  # Triangle-attention heads assumed by `need_bytes`.
SCORE_BYTES = 4
SCORE_COPIES = 2
RESERVE_FRAC = 0.15  # Headroom for tensors allocated after choosing the chunk size.
RESERVE_GIB = 1.0
GIB = float(1 << 30)
SITES = ("residue", "structural")
# For residue tokens, lift the clamp only if that disables chunking.
UNCHUNKED_ONLY = {"residue": True, "structural": False}
ABOVE_GATE = "above_gate"

STATS = {
    "installed": False,
    "armed": False,
    "calls": 0,
    "admitted": 0,
    "clamped_by_memory": 0,
    "stock": 0,
    "above_gate": 0,
    "fixed": 0,
    "no_probe": 0,
    "items": 0,
    "decisions": [],
}
_CTX = {"item": 0, "site_calls": 0, "clamp": False}


class ActivationError(RuntimeError):
    """Raised when the model class lacks the methods to wrap."""


# Token-count table, as in upstream's infer_setting.chunk_size_thresholds at the pinned version
# (config/model_base.py:44-51). -1 means no chunking.
PIN_THRESHOLDS = {"1024": -1, "1536": 512, "2048": 256, "2560": 128}


def gate_of(thresholds) -> int:
    items = thresholds.items() if hasattr(thresholds, "items") else dict(thresholds).items()
    return max([int(k) for k, v in items if int(v) == -1] or [0])


def table_chunk(n_token: int, thresholds: dict | None = None) -> int | None:
    """Return the chunk size, or None for no chunking.

    Follows upstream's threshold table verbatim (`_get_dynamic_chunk_size`).
    """
    th = thresholds if thresholds is not None else PIN_THRESHOLDS
    for t, c in sorted((int(k), v) for k, v in th.items()):
        if n_token <= t:
            return None if c == -1 else int(c)
    return 32


def stock_clamp(n_token: int, chunk: int | None, budget_elems: int = 450_000_000) -> int | None:
    """Cap the chunk size to limit attention memory.

    Follows upstream's `_bound_pairformer_chunk_size` verbatim.
    """
    requested = chunk or n_token
    b = max(1, budget_elems // max(1, n_token * n_token))
    p2 = 1 << (b.bit_length() - 1)
    bounded = min(requested, p2)
    if chunk is None and bounded >= n_token:
        return None
    return bounded


def need_bytes(n_token: int, chunk: int | None, heads: int = HEADS) -> int:
    c = n_token if chunk is None else min(int(chunk), n_token)
    return SCORE_COPIES * c * heads * n_token * n_token * SCORE_BYTES


def reserve_bytes(total_bytes: int) -> int:
    return int(RESERVE_FRAC * total_bytes + RESERVE_GIB * GIB)


def admit(
    n_token: int,
    table: int | None,
    clamp: int | None,
    free_bytes,
    total_bytes,
    *,
    unchunked_only: bool = False,
    gate: int = 0,
) -> dict:
    """Choose between the `table` and `clamp` chunk sizes based on free memory."""
    need = need_bytes(n_token, table)
    if table == clamp:
        return {"chunk": clamp, "decision": "stock", "need": need, "free": free_bytes, "reserve": None}
    if unchunked_only and table is not None:
        return {
            "chunk": clamp,
            "decision": f"{ABOVE_GATE}:{int(n_token)}/{int(gate)}",
            "need": need,
            "free": free_bytes,
            "reserve": None,
        }
    if free_bytes is None or total_bytes is None:
        return {"chunk": clamp, "decision": "no_probe", "need": need, "free": None, "reserve": None}
    reserve = reserve_bytes(total_bytes)
    ok = need <= int(free_bytes) - reserve
    return {
        "chunk": table if ok else clamp,
        "decision": "admitted" if ok else "clamped_by_memory",
        "need": need,
        "free": int(free_bytes),
        "reserve": reserve,
    }


def _word(c) -> str:
    return "none" if c is None else str(int(c))


def line(item, site: str, n_token: int, table, clamp, d: dict) -> str:
    from .report import PREFIX

    f = lambda b: "none" if b is None else f"{b / GIB:.2f}"  # noqa: E731
    return (
        f"{PREFIX} CHUNK item={item} site={site} n={int(n_token)} table={_word(table)} clamp={_word(clamp)} "
        f"chunk={_word(d['chunk'])} decision={d['decision']} need_gib={f(d['need'])} free_gib={f(d['free'])} "
        f"reserve_gib={f(d['reserve'])}"
    )


def unchunked_gate(model) -> int:
    try:
        return gate_of(getattr(model.configs.infer_setting, "chunk_size_thresholds"))
    except Exception:  # noqa: BLE001
        return 0


# Enable `chunk_lift` only when every item has at most this many residue tokens, since it is slower on larger inputs.
CEILING = gate_of(PIN_THRESHOLDS)
_PLAN = {"plan": None}


def _reset() -> None:
    _PLAN["plan"] = None


def policy(tokens) -> dict:
    if tokens is None:
        return {
            "gate": CEILING,
            "max_tokens": None,
            "n_items": 0,
            "within": False,
            "case": "unknown",
            "reason": "no query read before activation: chunk_lift disabled",
        }
    counts = [int(t["residue_tokens"]) for t in tokens.values()]
    mx, n = max(counts, default=0), len(counts)
    if n and mx <= CEILING:
        return {
            "gate": CEILING,
            "max_tokens": mx,
            "n_items": n,
            "within": True,
            "case": "within",
            "reason": (
                f"all inputs within the limit (largest has {mx} residue tokens, limit {CEILING}): chunk_lift enabled"
            ),
        }
    n_above = sum(1 for c in counts if c > CEILING)
    return {
        "gate": CEILING,
        "max_tokens": mx,
        "n_items": n,
        "within": False,
        "case": "above",
        "reason": (
            f"{n_above} of {n} inputs exceed the limit (largest has {mx} residue tokens, limit "
            f"{CEILING}): chunk_lift disabled"
        ),
    }


def plan(res, query_path) -> dict:
    line = getattr(res, "line", None)
    if line is None:
        _PLAN["plan"] = None
        return {}
    tokens = None
    if query_path:
        from . import inputs as _inputs
        from .big import count_tokens

        tokens = count_tokens(_inputs.load_query(query_path))
    pol = policy(tokens)
    pol["tokens"] = tokens
    _PLAN["plan"] = pol
    return pol


def planned():
    return dict(_PLAN["plan"]) if _PLAN["plan"] is not None else None


def word():
    pol = _PLAN["plan"]
    if pol is not None and pol.get("within"):
        return None
    mx = pol.get("max_tokens") if pol else None
    return f"{ABOVE_GATE}:{mx if mx is not None else 'unknown'}/{CEILING}"


def compose(line):
    if line is None or "chunk_lift" not in line.levers or word() is None:
        return line
    from . import modes

    return modes.line_without(line, ("chunk_lift",))


def gated_off(line) -> dict:
    from . import modes

    if line is None or "chunk_lift" in line.levers or word() is None:
        return {}
    static = modes.LINES.get(line.name)
    carries = static is not None and ("chunk_lift" in static.levers or line.name in modes.BIG_LINES)
    return {"chunk_lift": word()} if carries else {}


def probe() -> tuple:
    """Return (free_bytes, total_bytes) for the current GPU, or (None, None)."""
    try:
        from opt_core.mem import budget as _budget

        # Ignore the memory cap, since `need_bytes` overestimates and a cap would slow inputs that fit.
        free = _budget.device_free_bytes(ignore_cap=True)
        if free is None:
            return None, None
        import torch  # noqa: WPS433

        _, total = torch.cuda.mem_get_info()
        return int(free), int(total)
    except Exception:  # noqa: BLE001
        return None, None


def _item_name() -> str:
    ph = sys.modules.get("opendde_opt.phase")
    cur = getattr(ph, "CURRENT", None) if ph is not None else None
    name = (cur or {}).get("item") if isinstance(cur, dict) else None
    return str(name) if name else f"#{_CTX['item']}"


@contextlib.contextmanager
def clamped():
    """Use upstream's chunk sizes, whatever memory seems to be free."""
    _CTX["clamp"] = True
    try:
        yield
    finally:
        _CTX["clamp"] = False


def make_resolve(orig):
    """Wrap `_resolve_pairformer_chunk_size` to lift upstream's clamp when memory allows."""

    def _resolve_pairformer_chunk_size(self, n_token, chunk_size, *, dynamic_chunk_size):
        if _CTX.get("clamp"):
            return orig(self, n_token, chunk_size, dynamic_chunk_size=dynamic_chunk_size)
        STATS["calls"] += 1
        site = SITES[min(_CTX["site_calls"], len(SITES) - 1)]
        _CTX["site_calls"] += 1
        if not dynamic_chunk_size:
            STATS["fixed"] += 1
            d = {
                "chunk": chunk_size,
                "decision": "fixed",
                "need": need_bytes(int(n_token), chunk_size),
                "free": None,
                "reserve": None,
            }
            _emit(site, int(n_token), chunk_size, chunk_size, d)
            return chunk_size
        table = self._get_dynamic_chunk_size(n_token)
        clamp = type(self)._bound_pairformer_chunk_size(n_token, table)
        free, total = probe()
        d = admit(
            int(n_token), table, clamp, free, total, unchunked_only=UNCHUNKED_ONLY[site], gate=unchunked_gate(self)
        )
        STATS[d["decision"].split(":")[0]] += 1
        _emit(site, int(n_token), table, clamp, d)
        return d["chunk"]

    _resolve_pairformer_chunk_size._chunk_lift = True
    _resolve_pairformer_chunk_size.__wrapped__ = orig
    return _resolve_pairformer_chunk_size


def make_loop(orig):
    import functools

    @functools.wraps(orig)
    def _main_inference_loop(self, *a, **k):
        _CTX["item"] += 1
        _CTX["site_calls"] = 0
        STATS["items"] += 1
        return orig(self, *a, **k)

    _main_inference_loop._chunk_lift = True
    return _main_inference_loop


def _emit(site, n_token, table, clamp, d):
    rec = {"item": _item_name(), "site": site, "n": n_token, "table": table, "clamp": clamp, **d}
    STATS["decisions"] = (STATS["decisions"] + [rec])[-64:]
    if (d["decision"] == "clamped_by_memory" and STATS["clamped_by_memory"] == 1) or os.environ.get(
        "MODEL_OPT_VERBOSE"
    ) == "1":
        print(line(rec["item"], site, n_token, table, clamp, d), flush=True)


def install() -> dict:
    if STATS["installed"]:
        return dict(STATS)
    from opt_core import autoload

    try:
        p1 = autoload.patch_attr_at_import(TARGET, f"{CLASS}.{RESOLVE}", make_resolve, tag=TAG, name="chunk_lift")
        p2 = autoload.patch_attr_at_import(TARGET, f"{CLASS}.{LOOP}", make_loop, tag=TAG, name="chunk_lift.item")
    except autoload.PatchError as e:
        raise ActivationError(f"chunk_lift: {e}") from None
    STATS["patches"] = (p1, p2)
    _sync()
    return dict(STATS)


def _sync() -> None:
    ps = STATS.get("patches") or ()
    if ps:
        STATS["installed"] = all(p.state == "installed" for p in ps)
        STATS["armed"] = any(p.state == "armed" for p in ps)


def fallbacks(planned) -> list:
    if "chunk_lift" not in (planned or []):
        return []
    _sync()
    m = sys.modules.get(TARGET)
    if m is None:
        return []
    cls = getattr(m, CLASS, None)
    if cls is None or not getattr(getattr(cls, RESOLVE, None), "_chunk_lift", False):
        return ["chunk_lift: the model module is imported, but OpenDDE._resolve_pairformer_chunk_size is not patched"]
    return []


def kit_stats() -> dict:
    _sync()
    return {k: v for k, v in STATS.items() if k not in ("patches", "decisions")} | {
        "last": (STATS["decisions"][-1] if STATS["decisions"] else None)
    }
