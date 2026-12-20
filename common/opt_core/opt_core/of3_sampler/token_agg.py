"""Atom-to-token feature aggregation as one deterministic segment-reduce kernel.

Replaces upstream `aggregate_atom_feat_to_tokens(token_mask, atom_to_token_index, atom_mask,
atom_feat, atom_dim, "mean")` (core/utils/atomize_utils.py) during sampling. Results match upstream
up to summation order. Unsupported inputs fall back to upstream. Atoms not sorted by token raise an
error instead once a captured CUDA graph contains the kernel.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Dict, Optional

from . import rollout_memo as RM

PREFIX = "[opt_core/of3_sampler.token_agg]"
ENV: Optional[str] = None
VALUES = ("seg_reduce",)
KERNEL = "dtk_kernels"
M_ATOMIZE: Optional[str] = None
M_SLAA: Optional[str] = None  # Encoder module that imports `aggregate_atom_feat_to_tokens` directly.
CONFIGURABLE = ("PREFIX", "ENV", "M_ATOMIZE", "M_SLAA")


def configure(**kw) -> None:
    """Set the log prefix, environment variable and upstream module paths."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


# Whether the kernel has ever worked at each shape. If not, it isn't retried, since each try may compile it again.
_WORKS = {}
STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "impl": None,
    "served": 0,
    "fallback": {},
    "modes": {},
    "first": None,
    "sorted": {},
    "patched": [],
    "errors": {},
}
_DK = {"mod": None}


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if ("token_agg", once_key) in RM._ONCE:
            return
        RM._ONCE.add(("token_agg", once_key))
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:  # configure() hasn't set ENV yet.
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return STATE["state"] == "on"


def _refuse(reason: str) -> None:
    if STATE["state"] == "on":
        STATE["state"] = "refused"
        STATE["reason"] = reason
        _log(f"token_agg disabled ({reason}), falling back to the original aggregation")


def _make_agg(orig):
    def aggregate_atom_feat_to_tokens(
        token_mask, atom_to_token_index, atom_mask, atom_feat, atom_dim=-1, aggregate_fn="mean", eps=1e-9
    ):
        stock = lambda: orig(token_mask, atom_to_token_index, atom_mask, atom_feat, atom_dim, aggregate_fn, eps)  # noqa: E731
        if not (serving() and RM.active()):
            return stock()
        import torch

        dk = _DK["mod"]
        why = None
        nd = atom_feat.dim()
        ad = atom_dim if atom_dim >= 0 else nd + atom_dim
        n_token = int(token_mask.shape[-1])
        A = int(atom_mask.shape[-1])
        lead_b = 1
        for d_ in tuple(token_mask.shape[:-1]):
            lead_b *= int(d_)
        if ad != nd - 2:
            why = "atom_dim:%d/%d" % (atom_dim, nd)
        elif aggregate_fn not in ("mean", "sum"):
            why = "fn:%s" % aggregate_fn
        elif not atom_feat.is_cuda or atom_feat.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            why = "dtype:%s" % str(atom_feat.dtype).replace("torch.", "")
        elif lead_b != 1 or atom_to_token_index.numel() != A or atom_mask.numel() != A:
            why = "batch_gt1"
        elif int(atom_feat.shape[-2]) != A:
            why = "atom_count"
        if why is not None:
            _count(STATE["fallback"], why)
            _log(
                "unsupported call (feat=%s idx=%s), falling back to the original aggregation (fallback:%s)"
                % (tuple(atom_feat.shape), tuple(atom_to_token_index.shape), why),
                once_key=("fb", why),
            )
            return stock()
        holder = {}

        def compute():
            st, ct, mx, ok = dk.segments(atom_to_token_index, atom_mask, n_token)
            holder["ok"] = ok
            return (st, ct, mx)

        st, ct, mx = RM.memo_call(
            "segments", ("segments", RM.sig(atom_to_token_index), RM.sig(atom_mask), n_token), compute
        )
        if "ok" in holder:
            STATE["sorted"] = {"epoch": RM.epoch(), "ok": holder["ok"]}
        if STATE["sorted"].get("epoch") == RM.epoch() and not STATE["sorted"].get("ok", True):
            if RM.graphs_active() and STATE["served"] > 0:
                raise RuntimeError(
                    f"{PREFIX} atom_to_token_index is not ordered token by token in this rollout, but a captured CUDA "
                    "graph already contains the segment kernel. Run with %s unset." % ENV
                )
            _count(STATE["fallback"], "unsorted_atoms")
            _log(
                "atom_to_token_index is not ordered token by token in this rollout, falling back to "
                "the original aggregation",
                once_key="unsorted",
            )
            return stock()
        C = int(atom_feat.shape[-1])
        if _WORKS.get(atom_feat.shape) is False:
            return stock()
        try:
            f3 = atom_feat.reshape(-1, A, C)
            if f3.stride(-1) != 1:
                f3 = f3.contiguous()
                _count(STATE["modes"], "feat_copy")
            mk = atom_mask.reshape(-1)
            if mk.dtype == torch.bool:
                mk = mk.to(torch.float32)
            if mk.stride(0) != 1:
                mk = mk.contiguous()
            # Match upstream, where feat * mask promotes the dtype.
            out = dk.seg_reduce(
                f3,
                st,
                ct,
                mx,
                atom_mask=mk,
                mean=(aggregate_fn == "mean"),
                eps=eps,
                out_dtype=torch.promote_types(atom_feat.dtype, atom_mask.dtype),
            )
            _WORKS[atom_feat.shape] = True
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            # Raise rather than mix paths once a captured CUDA graph contains the kernel.
            if RM.graphs_active() and STATE["served"] > 0:
                raise RuntimeError(
                    f"{PREFIX} segment-reduce kernel failed ({type(e).__name__}: {e}) after it was captured in a CUDA "
                    "graph. Run with %s unset." % ENV
                ) from e
            why = "error:%s" % type(e).__name__
            _count(STATE["fallback"], why)
            _WORKS.setdefault(atom_feat.shape, False)
            _count(STATE["errors"], why)
            _log(
                "segment-reduce kernel failed: %r, falling back to the original aggregation (fallback:%s)"
                % (e, why),
                once_key=("fb", why),
            )
            return stock()
        STATE["served"] += 1
        _count(STATE["modes"], "%s:S=%d:%s" % (aggregate_fn, f3.shape[0], str(atom_feat.dtype).replace("torch.", "")))
        if STATE["first"] is None:
            STATE["first"] = "feat=%s:%s idx=%s n_token=%d" % (
                tuple(atom_feat.shape),
                str(atom_feat.dtype).replace("torch.", ""),
                tuple(atom_to_token_index.shape),
                n_token,
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log("first call using seg_reduce: " + STATE["first"])
        return out.reshape(*atom_feat.shape[:-2], n_token, C)

    aggregate_atom_feat_to_tokens._of3opt_token_agg = True
    aggregate_atom_feat_to_tokens.__wrapped__ = orig
    return aggregate_atom_feat_to_tokens


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=token_agg state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" impl={STATE['impl']} served={STATE['served']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'} "
        f"modes={','.join('%s:%d' % kv for kv in sorted(STATE['modes'].items())) or 'none'} "
        f"errors={','.join('%s:%d' % kv for kv in sorted(STATE['errors'].items())) or 'none'}"
        + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Patch both bindings of `aggregate_atom_feat_to_tokens` to use the segment-reduce kernel.

    Idempotent.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_ATOMIZE and M_SLAA):
        raise RuntimeError(
            f"{PREFIX} not configured for a model: the kit adapter must call "
            "configure(M_ATOMIZE=, M_SLAA=) before install"
        )
    from opt_core.kernels import route

    route(KERNEL)
    import importlib

    dk = importlib.import_module(KERNEL)
    if not (hasattr(dk, "seg_reduce") and hasattr(dk, "segments")):
        raise RuntimeError(
            f"{PREFIX} {KERNEL} at {getattr(dk, '__file__', None)} is missing seg_reduce / segments "
            "(requires opt_core >= 0.5.18.20)"
        )
    _DK["mod"] = dk
    am = importlib.import_module(M_ATOMIZE)
    slaa = importlib.import_module(M_SLAA)
    orig = am.aggregate_atom_feat_to_tokens
    repl = _make_agg(orig) if not getattr(orig, "_of3opt_token_agg", False) else orig
    am.aggregate_atom_feat_to_tokens = repl
    STATE["patched"].append(f"{M_ATOMIZE}.aggregate_atom_feat_to_tokens")
    # The `M_SLAA` module imports the function directly, so patch that binding too.
    cur = getattr(slaa, "aggregate_atom_feat_to_tokens", None)
    if cur is not None and not getattr(cur, "_of3opt_token_agg", False):
        slaa.aggregate_atom_feat_to_tokens = repl
        STATE["patched"].append(f"{M_SLAA}.aggregate_atom_feat_to_tokens")
    STATE["state"] = "on"
    STATE["impl"] = getattr(dk, "__file__", None)
    RM.register_user("token_agg", serving, _refuse)
    RM.arm_boundary()
    STATE["installed"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: {' and '.join(STATE['patched'])} use {KERNEL}.seg_reduce from {STATE['impl']} for the "
            "atom-to-token mean (segments computed once per rollout)"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
