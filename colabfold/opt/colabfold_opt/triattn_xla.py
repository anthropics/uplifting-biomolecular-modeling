"""Run AlphaFold's pair-biased attention on opt_core's fused attention kernels.

`bind()` sends the attention calls to opt_core's kernel dispatcher. `enable()` lets the dispatcher
also choose the precompiled `triattn_xla` kernels. The fused kernels are not bit-identical
to upstream.
"""

from __future__ import annotations

import importlib
import sys
import threading
from contextlib import contextmanager
from typing import Any, Dict, Optional, Sequence, Tuple

NAME = "TRIATTN_XLA"
STRATEGY = "F1.flash_triatt"
MODULES = "alphafold.model.modules"
CLASS = "Attention"
MARKER = "_pallas_word"
SERVE = "opt_core.kernels.triattn_xla"
PROVIDER = "opt_core.kernels.pallas"
PROVIDER_SERVE = "opt_core.kernels.pallas.serve"
ROW = "triattn_xla"
LAYOUT = "BHSD"
N_GPU_REASON = "n_gpu>1"
CELL_RULE = "cell"
BRIDGE_MIN: Tuple[int, ...] = (1, 1, 0)  # Needs opt_core.kernels.triattn_xla 1.1.0 or newer for its vmap rule.
CORE_WORD = "triattn_xla"
# Kernel names in opt_core.kernels.triattn_xla.
CORE_ROWS: Tuple[str, ...] = ("triattn_native", "cuda_sm90a", "cuda_80", "k2b_aot")
PROVIDER_WORD = "pallas"
SITES = {
    "triangle_attention_starting_node": "triangle_start",
    "triangle_attention_ending_node": "triangle_end",
    "msa_row_attention_with_pair_bias": "msa_row",
}
KIND_BY_SITE = {"msa_row": "msarow"}

_STATE: Dict[str, Any] = {
    "enabled": False,
    "calls": 0,
    "fallbacks": 0,
    "fallback_by": "none",
    "rows": "none",
    "sites": "none",
    "shapes": "none",
    "word": None,
    "cc": None,
    "core": None,
}
_COUNTS: Dict[str, Dict] = {"fallback_by": {}, "sites": {}, "shapes": {}}
_BIND: Dict[str, Any] = {
    "bound": False,
    "word": None,
    "calls": 0,
    "served": "none",
    "sites": "none",
    "cells": "none",
    "provider": None,
}
_BCOUNTS: Dict[str, Dict] = {"served": {}, "sites": {}, "cells": {}}
_ORIG: Dict[str, Any] = {"cls": None, "modules": None, "op": None, "kit": None}
_CTX = threading.local()


class Refusal(RuntimeError):
    """Raised when the optimization cannot be enabled in this process."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind = kind
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


def _render(d: Dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) or "none"


def _bump(counts: Dict, state: Dict, key: str, val: str) -> None:
    d = counts[key]
    d[val] = d.get(val, 0) + 1
    state[key] = _render(d)


def compute_capability() -> Optional[str]:
    """Return the first GPU's compute capability, or None if there is none."""
    try:
        import jax

        for d in jax.devices():
            cc = getattr(d, "compute_capability", None)
            if cc:
                return str(cc)
    except Exception:  # noqa: BLE001
        return None
    return None


def site_of(module) -> str:
    """Return the call site's name from the Haiku module path."""
    try:
        path = str(getattr(module, "module_name", "") or "")
    except Exception:  # noqa: BLE001
        path = ""
    word = "other"
    for key, w in SITES.items():
        if key in path:
            word = w
            break
    if "template" in path:
        return "template_" + word
    if "extra_msa" in path:
        return "extra_" + word
    return word


def kind_of(site: str) -> str:
    """Return the dispatcher's attention kind for a site name."""
    base = site.split("_", 1)[1] if site.startswith(("template_", "extra_")) else site
    if site.startswith("template_"):
        return "tmpl"
    return KIND_BY_SITE.get(base, "tri")


@contextmanager
def site_context(site: str):
    prev = getattr(_CTX, "site", None)
    _CTX.site = site
    try:
        yield
    finally:
        _CTX.site = prev


def current_site() -> str:
    return getattr(_CTX, "site", None) or "other"


def rows_without_bridge() -> Tuple[str, ...]:
    """Return the kernels the dispatcher may choose while `triattn_xla` is disabled."""
    P = importlib.import_module(PROVIDER)
    return tuple(r for r in getattr(P, "ROW_NAMES", ()) if r != ROW and not str(r).startswith("proj+"))


def provider_rows() -> Tuple[str, ...]:
    try:
        return tuple(getattr(importlib.import_module(PROVIDER), "ROW_NAMES", ()))
    except Exception:  # noqa: BLE001
        return ()


def _bridge_served() -> Dict[str, int]:
    m = sys.modules.get(SERVE)
    if m is None:
        return {}
    try:
        rep = m.report()
    except Exception:  # noqa: BLE001
        return {}
    served = rep.get("served") if isinstance(rep, dict) else None
    return {str(k): int(v) for k, v in served.items()} if isinstance(served, dict) else {}


def provider_op(word: str):
    """Return an attention op that calls opt_core's dispatcher in the mode named by `word`.

    q, k, v are [B, H, S, D], bias is [H, Sq, Sk] and key_mask is [B, Sk].
    """

    def op(q, k, v, bias, key_mask, scale):
        S_ = importlib.import_module(PROVIDER_SERVE)
        site = current_site()
        kind = kind_of(site)
        B, H, S, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        prefer = None if _STATE["enabled"] else rows_without_bridge()
        before = dict(getattr(S_, "COUNTS", {}) or {})
        bridge_before = _bridge_served()
        kw = dict(word=word, kind=kind, layout=LAYOUT, direction="fwd")
        if kind == "msarow":
            kw["n_seq"] = B
        if prefer is not None:
            kw["prefer"] = prefer
        sel = None
        try:
            fam = (
                S_.family("attn", kind=kind, heads=H, head_dim=D, n_seq=(B if kind == "msarow" else None))
                if hasattr(S_, "family")
                else None
            )
            if fam is not None and hasattr(S_, "resolve"):
                sel = S_.resolve(
                    "attn", fam, q.dtype, S, word=word, direction="fwd", prefer=prefer, key_masked=key_mask is not None
                )
        except Exception:  # noqa: BLE001  # If selection fails, `attention()` selects the kernel itself.
            sel = None
        out = S_.attention(q, k, v, bias, key_mask, scale, **kw, **({"selection": sel} if sel is not None else {}))
        row = _served_row(getattr(S_, "COUNTS", {}) or {}, before, sel)
        _record(site, row, sel, B, S, H, D, bridge_before)
        return out

    op.word = word  # type: ignore[attr-defined]
    op.colabfold_opt = NAME  # type: ignore[attr-defined]
    return op


def _served_row(after: Dict, before: Dict, sel) -> str:
    for key, n in after.items():
        if str(key).startswith("served") and int(n) > int(before.get(key, 0)):
            return str(key).split(":")[-1]
    return str(getattr(sel, "arm", None) or getattr(sel, "row", None) or "unknown")


def _record(site: str, row: str, sel, B: int, S: int, H: int, D: int, bridge_before: Dict[str, int]) -> None:
    base_row = row.split("@")[0].split(":")[0]
    _BIND["calls"] += 1
    _bump(_BCOUNTS, _BIND, "served", row)
    _bump(_BCOUNTS, _BIND, "sites", f"{site}:{base_row}")
    _bump(_BCOUNTS, _BIND, "cells", str(getattr(sel, "cell_key", None) or "none"))
    shape = f"{B}x{S}x{H}x{D}"
    if base_row == ROW:
        _STATE["calls"] += 1
        _bump(_COUNTS, _STATE, "sites", site)
        _bump(_COUNTS, _STATE, "shapes", shape)
        now = _bridge_served()
        moved = [r for r, n in now.items() if n > bridge_before.get(r, 0)] or ["served"]
        d = _COUNTS.setdefault("rows", {})
        d[moved[0]] = d.get(moved[0], 0) + 1
        _STATE["rows"] = _render(d)
    elif _STATE["enabled"]:
        _STATE["fallbacks"] += 1
        cands = [str(c).split("@")[0].split(":")[0] for c in (getattr(sel, "candidates", None) or [])]
        reason = "refused" if (cands and cands[0] == ROW) else CELL_RULE
        _bump(_COUNTS, _STATE, "fallback_by", reason)


def bind_state() -> Dict[str, Any]:
    return {
        "word": _BIND["word"],
        "provider_calls": _BIND["calls"],
        "served": _BIND["served"],
        "sites": _BIND["sites"],
        "cells": _BIND["cells"],
        "provider": _BIND["provider"],
    }


def _build(wrapped_cls):
    class Attention(wrapped_cls):  # Subclass so Haiku's metaclass wraps `__call__`.
        def __call__(self, q_data, m_data, bias, nonbatched_bias=None):
            if nonbatched_bias is None:
                return super().__call__(q_data, m_data, bias, nonbatched_bias)
            with site_context(site_of(self)):
                return super().__call__(q_data, m_data, bias, nonbatched_bias)

    setattr(Attention, MARKER, True)
    Attention._pallas_word_wrapped = wrapped_cls
    Attention.__qualname__ = Attention.__name__ = CLASS
    Attention.__module__ = wrapped_cls.__module__
    return Attention


def bind(kit, word: str, modules=None) -> str:
    """Install `provider_op(word)` and an `Attention` subclass that tags call sites."""
    op = provider_op(word)
    if kit is not None and hasattr(kit, "FLASH_OP"):
        if _ORIG["op"] is None:
            _ORIG["op"] = kit.FLASH_OP[0]
        kit.FLASH_OP[0] = op
        _ORIG["kit"] = kit
    m = modules if modules is not None else importlib.import_module(MODULES)
    cur = getattr(m, CLASS)
    if not getattr(cur, MARKER, False):
        setattr(m, CLASS, _build(cur))
        _ORIG.update(cls=cur, modules=m)
    try:
        pv = getattr(importlib.import_module("opt_core"), "__version__", None)
    except Exception:  # noqa: BLE001
        pv = None
    _BIND.update(bound=True, word=word, provider=pv)
    _STATE["word"] = word
    return word


def require() -> Dict[str, Any]:
    """Check for a new enough `triattn_xla`, its launcher and a GPU backend, or raise `Refusal`."""
    try:
        TX = importlib.import_module(SERVE)
    except ImportError as e:
        raise Refusal("core_missing", f"could not import {SERVE} ({e})") from None
    have = tuple(int(x) for x in str(getattr(TX, "__version__", "0.0.0")).split(".")[:3] if x.isdigit())
    if have < BRIDGE_MIN:
        raise Refusal("core_missing", f"{SERVE} {getattr(TX, '__version__', '?')} is too old ({'.'.join(map(str, BRIDGE_MIN))} or newer is required)")
    try:
        import jax
    except ImportError as e:
        raise Refusal("no_jax", str(e)) from None
    if jax.default_backend() != "gpu":
        raise Refusal("not_gpu_backend", f"these kernels need a GPU, but JAX is using the {jax.default_backend()!r} backend")
    try:
        importlib.import_module(SERVE + "._launch").load()
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_launcher", str(e)) from None
    return {"cc": compute_capability(), "core": getattr(TX, "__version__", None), "jax": jax.__version__}


def enable(modules=None) -> Dict[str, Any]:
    """Allow the dispatcher to use `triattn_xla` at the bound sites."""
    facts = require()
    _STATE.update(cc=facts.get("cc"), core=facts.get("core"), enabled=True)
    if _BIND["word"] is not None:
        _STATE["word"] = _BIND["word"]
    return dict(_STATE)


def disable() -> None:
    _STATE["enabled"] = False


def unbind() -> None:
    m, cls = _ORIG["modules"], _ORIG["cls"]
    if m is not None and cls is not None:
        setattr(m, CLASS, cls)
    kit = _ORIG["kit"]
    if kit is not None and _ORIG["op"] is not None and hasattr(kit, "FLASH_OP"):
        kit.FLASH_OP[0] = _ORIG["op"]
    _ORIG.update(cls=None, modules=None, op=None, kit=None)
    _BIND.update(bound=False)


def marker_present(modules=None) -> Optional[bool]:
    return bool(_STATE["enabled"])


def bound(modules=None) -> Optional[bool]:
    m = modules if modules is not None else sys.modules.get(MODULES)
    if m is None:
        return None
    return bool(getattr(getattr(m, CLASS, None), MARKER, False))


def reset_for_tests() -> None:
    disable()
    unbind()
    _STATE.update(
        enabled=False,
        calls=0,
        fallbacks=0,
        fallback_by="none",
        rows="none",
        sites="none",
        shapes="none",
        word=None,
        cc=None,
        core=None,
    )
    _COUNTS.update(fallback_by={}, sites={}, shapes={})
    _COUNTS.pop("rows", None)
    _BIND.update(bound=False, word=None, calls=0, served="none", sites="none", cells="none", provider=None)
    _BCOUNTS.update(served={}, sites={}, cells={})
    _CTX.site = None
