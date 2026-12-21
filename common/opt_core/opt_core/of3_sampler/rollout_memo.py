"""Per-rollout cache of sampler values that are the same at every diffusion step.

Under CUDA graphs, cached buffers keep fixed addresses, and the first denoiser step of each rollout
runs eagerly to refresh them.
"""

from __future__ import annotations

import inspect
import os
import sys
import threading
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import of3_users_code

PREFIX = "[opt_core/rollout_memo]"
M_DIFFUSION: Optional[str] = None
SAMPLER_CLASS = "SampleDiffusion"
BOUNDARY_METHODS = ("forward", "_sample_rollout")
M_MODEL: Optional[str] = None
MODEL_CLASS: Optional[str] = None
M_GRAPHS = "of3_graphs"
GRAPHS_ENV = "OF3_CUDA_GRAPHS"
CONFIGURABLE = (
    "PREFIX", "M_DIFFUSION", "SAMPLER_CLASS", "BOUNDARY_METHODS", "M_MODEL", "MODEL_CLASS", "M_GRAPHS", "GRAPHS_ENV",
)
EPOCH_ATTR = "_of3opt_rollout_epoch"
BOUNDARY_MARK = "_of3opt_memo_boundary"
INNER_MARK = "_of3opt_memo_inner"


class AddressError(RuntimeError):
    """Raised when a stored buffer would change address or layout under CUDA graphs."""


class CaptureError(RuntimeError):
    """Raised when the cache is used during CUDA-graph capture before `arm_graphs_coop` succeeds."""


_BOUND: Dict[str, Any] = {}


def configure(**kw) -> None:
    """Set model-specific settings, such as module and class names, before install."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        if k in _BOUND and _BOUND[k] != v:
            raise ValueError(
                f"{__name__}.configure: {k} is already set to {_BOUND[k]!r}, cannot change it to {v!r} (only one "
                "model binding per process)"
            )
        _BOUND[k] = v
        globals()[k] = v


STATE: Dict[str, Any] = {
    "armed": False, "rollouts": 0, "fills": 0, "hits": 0, "bytes": 0, "bytes_peak": 0, "entries": 0, "cap_gb": 1.5,
    "cap_skips": {}, "evictions_runs": 0, "refresh_eager_steps": 0, "graphs_coop": "pending", "boundaries": [],
    "errors": {}, "first_fill": None,
}
_EPOCH = {"n": 0, "depth": 0}
_GRAPHS = {"active": False, "checked": False}
_USERS: Dict[str, dict] = {}
_LOCK = threading.RLock()
_ONCE = set()


def _log(msg: str, once_key=None) -> None:
    if once_key is not None:
        if once_key in _ONCE:
            return
        _ONCE.add(once_key)
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def register_user(
    name: str,
    on: Callable[[], bool],
    refuse: Callable[[str], None],
    on_boundary: Optional[Callable] = None,
    on_drop: Optional[Callable] = None,
) -> None:
    _USERS[name] = {"on": on, "refuse": refuse, "on_boundary": on_boundary, "on_drop": on_drop}


def users_on() -> bool:
    return any(u["on"]() for u in _USERS.values())


def refuse_all(reason: str) -> None:
    for name, u in _USERS.items():
        try:
            u["refuse"](reason)
        except Exception as e:  # noqa: BLE001
            _count(STATE["errors"], f"refuse:{name}:{type(e).__name__}")


def set_cap_gb(gb: float) -> None:
    STATE["cap_gb"] = float(gb)


def epoch() -> int:
    return _EPOCH["n"]


def inside() -> bool:
    return _EPOCH["depth"] > 0 and not of3_users_code.steered()


def active() -> bool:
    """Return True inside a rollout with gradients disabled and no user code in the sampler."""
    if not inside():
        return False
    try:
        import torch

        return not torch.is_grad_enabled()
    except Exception:  # noqa: BLE001
        return False


def _enter_rollout(sampler) -> None:
    if _EPOCH["depth"] == 0:
        _EPOCH["n"] += 1
        STATE["rollouts"] += 1
    _EPOCH["depth"] += 1
    try:
        sampler.__dict__[EPOCH_ATTR] = _EPOCH["n"]
    except Exception:  # noqa: BLE001
        pass
    for name, u in _USERS.items():
        if u["on_boundary"] is not None and u["on"]():
            try:
                u["on_boundary"](sampler)
            except Exception as e:  # noqa: BLE001
                from ..oom import is_oom

                if is_oom(e):
                    raise
                _count(STATE["errors"], f"boundary:{name}:{type(e).__name__}")


def _exit_rollout() -> None:
    _EPOCH["depth"] = max(0, _EPOCH["depth"] - 1)
    if _EPOCH["depth"] == 0 and not _GRAPHS["active"]:
        STORE.drop_all()  # Without CUDA graphs, nothing outlives a rollout.


def _same_layout(a: Tuple, b: Tuple) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device or x.stride() != y.stride():
            return False
    return True


def sig(t) -> tuple:
    return (tuple(t.shape), t.dtype, str(t.device))


class _Store:
    def __init__(self):
        self.ent: Dict[Any, dict] = {}
        self.skipped: Dict[Any, int] = {}

    def get(self, key):
        e = self.ent.get(key)
        if e is not None and e["epoch"] == _EPOCH["n"]:
            e["touched"] = _EPOCH["n"]
            return e["t"]
        return None

    def evictable(self):
        """Return the keys of entries that can be evicted.

        Under CUDA graphs, keep entries touched in the current or previous rollout, since a captured
        graph may read them.
        """
        n = _EPOCH["n"]
        if _GRAPHS["active"]:
            return [k for k, v in self.ent.items() if v["touched"] < n - 1]
        return [k for k, v in self.ent.items() if v["epoch"] != n]

    def put(self, key, tensors: Tuple, what: str):
        n = _EPOCH["n"]
        frozen = _GRAPHS["active"]
        e = self.ent.get(key)
        if e is not None:
            if _same_layout(e["t"], tensors):
                if frozen:
                    for d, s_, p0 in zip(e["t"], tensors, e["ptrs"]):
                        if d.data_ptr() != p0:
                            raise AddressError(
                                f"{PREFIX} {what}: a memoized buffer moved from {p0:#x} to {d.data_ptr():#x} while a "
                                "captured CUDA graph may still read it"
                            )
                        if d.data_ptr() != s_.data_ptr():
                            d.copy_(s_)  # Refresh in place because a captured graph reads these addresses.
                    out = e["t"]
                else:
                    e["t"] = tuple(tensors)
                    e["ptrs"] = tuple(t.data_ptr() for t in e["t"])
                    out = e["t"]
                e["epoch"] = n
                e["touched"] = n
                return out
            if frozen:
                raise AddressError(
                    f"{PREFIX} {what}: output layout changed between rollouts ({[sig(t) for t in e['t']]} to "
                    f"{[sig(t) for t in tensors]}) while a captured CUDA graph may still read the cached buffers"
                )
            STATE["bytes"] -= e["nbytes"]
            del self.ent[key]
        if frozen and key in self.skipped:  # Keep skipping this key, since the captured graph recomputes its value.
            _count(STATE["cap_skips"], what)
            return None
        nbytes = sum(t.numel() * t.element_size() for t in tensors)
        cap = STATE["cap_gb"] * 2**30
        if STATE["bytes"] + nbytes > cap:
            for k in self.evictable():
                STATE["bytes"] -= self.ent[k]["nbytes"]
                del self.ent[k]
            _count(STATE, "evictions_runs")
        if STATE["bytes"] + nbytes > cap:
            if frozen:
                self.skipped[key] = n
            _count(STATE["cap_skips"], what)
            _log(
                "memory cap of %.2f GB reached: %s (%.0f MiB) is not cached%s and is recomputed at every step"
                % (
                    STATE["cap_gb"],
                    what,
                    nbytes / 2**20,
                    " at this shape for the rest of the run" if frozen else " in this rollout",
                ),
                once_key=("cap", what),
            )
            STATE["entries"] = len(self.ent)
            return None
        t = tuple(tensors)
        self.ent[key] = {
            "epoch": n,
            "touched": n,
            "t": t,
            "ptrs": tuple(x.data_ptr() for x in t),
            "nbytes": nbytes,
            "what": what,
        }
        STATE["bytes"] += nbytes
        STATE["bytes_peak"] = max(STATE["bytes_peak"], STATE["bytes"])
        STATE["entries"] = len(self.ent)
        return t

    def drop_all(self) -> None:
        self.ent.clear()
        self.skipped.clear()
        STATE["bytes"] = 0
        STATE["entries"] = 0
        for name, u in _USERS.items():
            if u["on_drop"] is not None:
                try:
                    u["on_drop"]()
                except Exception as e:  # noqa: BLE001
                    _count(STATE["errors"], f"drop:{name}:{type(e).__name__}")


STORE = _Store()
release = STORE.drop_all


def memo_call(what: str, key, compute: Callable):
    """Return this rollout's cached tensors for `key`, else compute and store them."""
    if not _GRAPHS["active"] and _capturing():
        raise CaptureError(
            f"{PREFIX} {what}: a CUDA graph capture is in progress, but the memo cache is not set up for CUDA graphs "
            f"(graphs_coop={STATE['graphs_coop']!r})"
        )
    got = STORE.get(key)
    if got is not None:
        STATE["hits"] += 1
        return got
    out = compute()
    out = tuple(out) if isinstance(out, (tuple, list)) else (out,)
    kept = STORE.put(key, out, what)
    STATE["fills"] += 1
    if STATE["first_fill"] is None:
        STATE["first_fill"] = what
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                "first fill of the memo cache (%s) in sampling run %d, graphs_coop=%s"
                % (what, _EPOCH["n"], STATE["graphs_coop"])
            )
    return out if kept is None else kept


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def unwrap(t: Tuple, single: bool):
    return t[0] if single else t


def memo_instance_forward(m, what: str, serving: Callable[[], bool]) -> bool:
    """Cache `m.forward(x)` per rollout, patching only this instance."""
    if "forward" in m.__dict__:
        return False

    def forward(m, x, *a, **kw):
        if a or kw or not (serving() and active()):
            return type(m).forward(m, x, *a, **kw)
        out = memo_call(what, (what, id(m), sig(x)), lambda: type(m).forward(m, x))
        return out[0]

    # Bound to the instance so that a deep copy uses its own weights.
    m.__dict__["forward"] = types.MethodType(forward, m)
    return True


def _wrap_boundary(cls, name: str) -> bool:
    fn = getattr(cls, name, None)
    if fn is None or getattr(fn, BOUNDARY_MARK, False) or not of3_users_code.own(fn, set()):
        return False

    def bounded(self, *a, **kw):
        _on_first_sampler_call()
        try:
            _enter_rollout(self)
            return fn(self, *a, **kw)
        finally:
            _exit_rollout()

    setattr(bounded, BOUNDARY_MARK, True)
    bounded.__wrapped__ = fn
    bounded.__name__ = name
    for attr in ("_of3t_boundary",):
        if hasattr(fn, attr):
            setattr(bounded, attr, getattr(fn, attr))
    setattr(cls, name, bounded)
    STATE["boundaries"].append(f"{cls.__name__}.{name}")
    return True


def arm_boundary() -> None:
    """Wrap the sampler's rollout methods, and rewrap once at the first model forward."""
    with _LOCK:
        if STATE["armed"]:
            return
        STATE["armed"] = True
    if not (M_DIFFUSION and SAMPLER_CLASS):
        raise RuntimeError(
            f"{PREFIX} rollout_memo is not configured: the kit adapter must call configure(M_DIFFUSION=, "
            "SAMPLER_CLASS=, M_MODEL=, MODEL_CLASS=) before install"
        )
    dmod = sys.modules.get(M_DIFFUSION)
    if dmod is None:
        import importlib

        dmod = importlib.import_module(M_DIFFUSION)
    Sampler = getattr(dmod, SAMPLER_CLASS)
    for n in BOUNDARY_METHODS:
        _wrap_boundary(Sampler, n)
    mod = sys.modules.get(M_MODEL) if M_MODEL else None
    OF3 = getattr(mod, MODEL_CLASS, None) if (mod is not None and MODEL_CLASS) else None
    if OF3 is None:
        return
    orig = OF3.forward

    def forward(self, batch, *a, **k):
        if not getattr(OF3, "_of3opt_memo_boundaries_done", False):
            d2 = sys.modules.get(M_DIFFUSION)
            if d2 is not None and hasattr(d2, SAMPLER_CLASS):
                for n in BOUNDARY_METHODS:
                    _wrap_boundary(getattr(d2, SAMPLER_CLASS), n)
            OF3._of3opt_memo_boundaries_done = True
        return orig(self, batch, *a, **k)

    forward.__wrapped__ = orig
    for attr in dir(orig):
        if attr.startswith("_of3") and not hasattr(forward, attr):
            try:
                setattr(forward, attr, getattr(orig, attr))
            except Exception:  # noqa: BLE001
                pass
    OF3.forward = forward


def _find_graphed_call():
    G = sys.modules.get(M_GRAPHS)
    cls = getattr(G, "GraphedStep", None) if G is not None else None
    if cls is None:
        return None, "no_graphed_step", None
    if getattr(G, "MAX_GEN", 1) != 1:
        return None, "max_gen_%s" % getattr(G, "MAX_GEN", "?"), None

    def is_orig(f):
        return inspect.isfunction(f) and f.__module__ == M_GRAPHS and f.__qualname__ == "GraphedStep.__call__"

    top = cls.__call__
    if getattr(top, INNER_MARK, False):
        return "done", cls, None
    if is_orig(top):
        return "class", cls, None
    seen = set()

    def walk(f, depth):
        if depth > 6 or id(f) in seen:
            return None
        seen.add(id(f))
        for cell in getattr(f, "__closure__", None) or ():
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if getattr(v, INNER_MARK, False):
                return ("done", f, cell)
            if is_orig(v):
                return ("cell", f, cell)
            if inspect.isfunction(v):
                r = walk(v, depth + 1)
                if r is not None:
                    return r
        return None

    r = walk(top, 0)
    if r is None:
        return None, "graphed_call_not_found", None
    return r


def arm_graphs_coop() -> None:
    """Make each rollout's first graphed step run eagerly to refresh cached buffers."""
    if _GRAPHS["checked"]:
        return
    _GRAPHS["checked"] = True
    if os.environ.get(GRAPHS_ENV) != "1" or M_GRAPHS not in sys.modules:
        STATE["graphs_coop"] = "eager_route"
        return
    kind, holder, cell = _find_graphed_call()
    if kind is None:
        STATE["graphs_coop"] = "refused:%s" % holder
        refuse_all("graphs_coop:%s" % holder)
        _log(
            "With %s=1,"
            % GRAPHS_ENV
            + " the memo cache cannot be refreshed inside the CUDA graph (%s). Disabling the memo optimizations, "
            "falling back to the default denoiser step." % holder
        )
        return
    if kind == "done":
        STATE["graphs_coop"] = "inner"
        _GRAPHS["active"] = True
        return
    orig = holder.__call__ if kind == "class" else cell.cell_contents
    last = {"epoch": -1}

    def inner(gs, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, **kw):
        if users_on() and inside() and last["epoch"] != _EPOCH["n"]:
            last["epoch"] = _EPOCH["n"]
            out = gs.module(
                batch=batch,
                xl_noisy=xl_noisy,
                token_mask=batch["token_mask"],
                atom_mask=batch["atom_mask"],
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                **kw,
            )
            STATE["refresh_eager_steps"] += 1
            return out
        return orig(gs, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, **kw)

    setattr(inner, INNER_MARK, True)
    inner.__wrapped__ = orig
    inner.__qualname__ = "GraphedStep.__call__[rollout_memo]"
    if kind == "class":
        holder.__call__ = inner
        STATE["graphs_coop"] = "class"
    else:
        cell.cell_contents = inner
        STATE["graphs_coop"] = "cell:%s.%s" % (getattr(holder, "__module__", "?"), getattr(holder, "__qualname__", "?"))
    _GRAPHS["active"] = True
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "memo cache: CUDA graphs enabled (%s). The first denoiser step of each rollout runs "
            "eagerly to refresh the cache." % STATE["graphs_coop"]
        )


def graphs_active() -> bool:
    return _GRAPHS["active"]


def _on_first_sampler_call() -> None:
    if _GRAPHS["checked"] or not users_on():
        return
    try:
        arm_graphs_coop()
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        STATE["graphs_coop"] = "refused:%s" % type(e).__name__
        refuse_all("graphs_coop:%s" % type(e).__name__)
        _log(
            "CUDA graph support for the memo cache failed: %r. Disabling the memo optimizations, falling back to "
            "the default denoiser step." % (e,)
        )


def fields() -> str:
    return (
        "graphs_coop=%s rollouts=%d fills=%d hits=%d refresh_eager_steps=%d bytes_peak_mib=%d entries=%d cap_gb=%.2f "
        "cap_skips=%s sticky_skips=%d memo_errors=%s"
        % (
            STATE["graphs_coop"],
            STATE["rollouts"],
            STATE["fills"],
            STATE["hits"],
            STATE["refresh_eager_steps"],
            STATE["bytes_peak"] // 2**20,
            STATE["entries"],
            STATE["cap_gb"],
            ",".join("%s:%d" % kv for kv in sorted(STATE["cap_skips"].items())) or "none",
            len(STORE.skipped),
            ",".join("%s:%d" % kv for kv in sorted(STATE["errors"].items())) or "none",
        )
    )
