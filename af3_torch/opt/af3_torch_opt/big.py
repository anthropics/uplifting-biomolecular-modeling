"""Settings for the `big` mode, which saves GPU memory on large inputs at some cost in speed.

Among other things, it disables CUDA graphs, frees memory early, and computes the pair conditioning
(as in DiffusionHead._pair_conditioning) in row blocks.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

BASE_SET = "fastest"
LEVER_ORDER: Tuple[str, ...] = ("graph_drop", "diff_free", "expandable_segments", "prev_free", "paircond_chunk")
PAIRCOND_CHUNK_ROWS = 256  # Token rows per pair-conditioning block.
DROP: Dict[str, Tuple[str, ...]] = {"stepgraph": ("hoist",)}
ALLOC_POLICY = "expandable"
# Disable CUDA graphs at or above this padded token count (0: always, None: never).
GRAPH_DROP_MIN_TOKENS: Optional[int] = 0


def mem_present() -> Tuple[bool, Optional[str]]:
    try:
        import opt_core.mem  # noqa: F401
        from opt_core.mem import torch_alloc  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"mode 'big' needs opt_core.mem, which could not be imported ({type(e).__name__}: {e}). Reinstall opt_core."
    return True, None


def selection() -> dict:
    """Return the memory optimizations and settings that `big` enables."""
    return {
        "levers": list(LEVER_ORDER),
        "settings": {"graph_drop_min_tokens": GRAPH_DROP_MIN_TOKENS, "paircond_rows": PAIRCOND_CHUNK_ROWS},
    }


def graph_drop_always(sel_or_settings: Optional[Mapping]) -> bool:
    st = sel_or_settings or {}
    st = st.get("settings", st) if isinstance(st, Mapping) else {}
    return st.get("graph_drop_min_tokens", GRAPH_DROP_MIN_TOKENS) == 0


def graph_dropped_for(bucket: Optional[int], min_tokens: Optional[int]) -> bool:
    return min_tokens is not None and bucket is not None and int(bucket) >= int(min_tokens)


def build_levers(base: Sequence[str], levers: Sequence[str], settings: Optional[Mapping] = None) -> Tuple[str, ...]:
    if "graph_drop" not in levers or not graph_drop_always(settings if settings is not None else selection()):
        return tuple(base)
    out: List[str] = []
    for l in base:
        if l in DROP:
            out.extend(k for k in DROP[l] if k not in out and k not in base)
        else:
            out.append(l)
    return tuple(out)


def dropped(base: Sequence[str], levers: Sequence[str], settings: Optional[Mapping] = None) -> List[str]:
    return (
        [l for l in base if l in DROP]
        if ("graph_drop" in levers and graph_drop_always(settings if settings is not None else selection()))
        else []
    )


def forward_argv(sel: Optional[dict]) -> List[str]:
    """Return the extra arguments that `big` passes to forward.py."""
    if not sel:
        return []
    argv = ["--big", ",".join(sel["levers"])]
    if "expandable_segments" in sel["levers"]:
        argv += ["--alloc", ALLOC_POLICY]
    gate = (sel.get("settings") or {}).get("graph_drop_min_tokens")
    if "graph_drop" in sel["levers"] and gate:
        argv += ["--graph-drop-tokens", str(int(gate))]
    if "paircond_chunk" in sel["levers"]:
        argv += ["--paircond-rows", str(int((sel.get("settings") or {}).get("paircond_rows") or PAIRCOND_CHUNK_ROWS))]
    return argv


def lever_state(lever: str, rep: Mapping) -> Tuple[str, Optional[str], dict]:
    """Return (state, reason, stats) for one `big` optimization from a run's records."""
    sel = rep.get("big")
    if not sel:
        return "off", "not_in_arm_lever_set", {}
    if lever not in sel.get("levers", ()):
        return "off", "not_selected", {}
    rec = rep.get("big_record") or {}
    if lever == "graph_drop":
        built = rep.get("levers_applied")
        if built is None:
            return "skipped", "no_levers_applied_record(forward.json)", {}
        gate = (sel.get("settings") or {}).get("graph_drop_min_tokens", GRAPH_DROP_MIN_TOKENS)
        if gate == 0:
            bad = [l for l in DROP if l in built]
            if bad:
                return "skipped", f"graph_levers_still_built:{','.join(bad)}", {}
            return (
                "on",
                None,
                {
                    "dropped": [l for l in DROP if l not in built],
                    "kept": [k for v in DROP.values() for k in v if k in built],
                    "gate_tokens": 0,
                },
            )
        n, items = int(rec.get("graph_drop_items") or 0), int(rec.get("items") or 0)
        if gate is None:
            return "skipped", "size_gate:none", {}
        return "on", None, {"gate_tokens": gate, "items_dropped": n, "items": items}
    if lever == "diff_free":
        n = rec.get("diff_free_calls")
        if not n:
            if rec and not rec.get("items_ok", 1):
                return "skipped", "no_item_completed_its_sampler", {}
            return "skipped", "no_release_recorded(forward.json:big.diff_free_calls)", {}
        return "on", None, {"calls": n}
    if lever == "paircond_chunk":
        if not rec.get("paircond_rows"):
            return "skipped", "no_rows_recorded(forward.json:big.paircond_rows)", {}
        return (
            "on",
            None,
            {
                "rows": rec.get("paircond_rows"),
                "items_chunked": rec.get("paircond_items", 0),
                "blocks": rec.get("paircond_blocks", 0),
                "items": rec.get("items", 0),
            },
        )
    if lever == "prev_free":
        n = rec.get("prev_free_calls")
        if not n:
            if rec and not rec.get("items_ok", 1):
                return "skipped", "no_item_completed_its_trunk", {}
            return "skipped", "no_release_recorded(forward.json:big.prev_free_calls)", {}
        return "on", None, {"calls": n}
    if lever == "expandable_segments":
        a = rec.get("alloc") or {}
        if a.get("effective") is not True:
            return (
                "skipped",
                f"alloc_record_not_expandable(effective={a.get('effective')},source={a.get('source')})",
                {},
            )
        return "on", None, {"alloc": a.get("policy"), "alloc_conf": a.get("conf"), "effective": 1}
    return "skipped", "unknown_lever", {}
