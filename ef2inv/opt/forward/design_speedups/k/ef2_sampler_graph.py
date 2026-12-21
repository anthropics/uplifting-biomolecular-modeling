"""CUDA-graph replay of the denoising network in DiffusionStructureHead.sample().

The first two steps of each sample() call run eagerly. Later steps replay a graph captured for that
call, copying in only x_noisy and t_hat.

Outputs are cloned because each replay overwrites the graph's static output buffers.
"""

from __future__ import annotations

import functools

import torch
from transformers.models.esmfold2 import modeling_esmfold2_common as C

TAG = "ef2_sampler_graph"
# Reuse one capture stream per device, as each new stream gets its own workspace.
_capture_stream = functools.lru_cache(None)(torch.cuda.Stream)
N_EAGER_WARM = 1  # Warm-up steps after the first step, which fills `inference_cache`.


# Wrapping convention shared with ef2_pairbias_attn, which may also wrap sample().
class _Wrapped:
    """Callable that replaces an instance method and keeps the previous one in `_ef2_prev`."""

    def __init__(self, fn, prev, tag, obj):
        self.fn, self._ef2_prev, self._ef2_tag, self.obj = fn, prev, tag, obj

    def __call__(self, *a, **kw):
        return self.fn(self, *a, **kw)


def _wrap_method(obj, name: str, fn, tag: str) -> None:
    setattr(obj, name, _Wrapped(fn, getattr(obj, name), tag, obj))


def _unwrap_method(obj, name: str, tag: str) -> bool:
    cur, parent = getattr(obj, name, None), None
    while cur is not None and getattr(cur, "_ef2_tag", None) != tag:
        parent, cur = cur, getattr(cur, "_ef2_prev", None)
    if cur is None:
        return False
    if parent is not None:
        parent._ef2_prev = cur._ef2_prev
    elif getattr(cur._ef2_prev, "_ef2_tag", None) is None and name in vars(obj):
        delattr(obj, name)
    else:
        setattr(obj, name, cur._ef2_prev)
    return True


class _Scope:
    __slots__ = ("graph", "sig", "held", "static_x", "static_t", "static_out", "n_warm", "failed")

    def __init__(self):
        self.graph = None
        self.sig = None
        self.held = None
        self.static_x = self.static_t = self.static_out = None
        self.n_warm = 0
        self.failed = None


OOM_ERRORS = tuple(
    t
    for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
    if isinstance(t, type)
)


class _State:
    def __init__(self):
        self.stats = dict(samples=0, captures=0, replays=0, eager=0, mismatch=0, capture_failed=0, capture_retries=0)
        self.last_failure = None


def _signature(kw: dict, cache: dict):
    """Return a key that must match the captured one for a replay."""
    x, t = kw["x_noisy"], kw["t_hat"]
    idents = tuple((k, id(v)) for k, v in kw.items() if k not in ("x_noisy", "t_hat"))
    ckeys = (
        tuple(cache.keys()),
        tuple(cache["atomencoder"].keys()) if isinstance(cache.get("atomencoder"), dict) else None,
    )
    return (
        idents, tuple(x.shape), x.dtype, x.device, tuple(t.shape), t.dtype, t.device, ckeys,
        torch.is_autocast_enabled(), torch.is_inference_mode_enabled(),
    )


def _dm_forward(w, *args, **kw):
    prev, dm = w._ef2_prev, w.obj
    st: _State = dm._sg_state
    sc: _Scope | None = dm._sg_scope
    cache = kw.get("inference_cache")
    graphable = (
        sc is not None
        and sc.failed is None
        and not args
        and not torch.is_grad_enabled()
        and isinstance(cache, dict)
        and "z" in cache
        and cache.get("atomencoder")
        and not kw.get("return_atom_repr", False)
        and torch.is_tensor(kw.get("x_noisy"))
        and kw["x_noisy"].is_cuda
        and torch.is_tensor(kw.get("t_hat"))
        and kw["t_hat"].is_cuda
    )
    if not graphable:
        st.stats["eager"] += 1
        return prev(*args, **kw)
    sig = _signature(kw, cache)
    if sc.graph is None:
        if sc.n_warm < N_EAGER_WARM:
            sc.n_warm += 1
            st.stats["eager"] += 1
            return prev(**kw)
        for attempt in (0, 1):  # Retry once after an out-of-memory capture.
            try:
                sc.static_x = kw["x_noisy"].clone()
                sc.static_t = kw["t_hat"].clone()
                sc.held = dict(kw)  # Keep captured argument objects alive for the graph.
                g = torch.cuda.CUDAGraph()
                cur = torch.cuda.current_stream()
                side = _capture_stream(cur.device)
                side.wait_stream(cur)
                cur.synchronize()
                with torch.cuda.stream(side):
                    g.capture_begin(capture_error_mode="thread_local")
                    try:
                        sc.static_out = prev(**{**kw, "x_noisy": sc.static_x, "t_hat": sc.static_t})
                    finally:
                        g.capture_end()
                cur.wait_stream(side)
                sc.graph, sc.sig = g, sig
                st.stats["captures"] += 1
                break
            except Exception as e:  # noqa: BLE001
                sc.graph = sc.static_out = sc.held = None
                g = None
                torch.cuda.synchronize()
                if attempt == 0 and isinstance(e, OOM_ERRORS):
                    st.stats["capture_retries"] += 1
                    torch.cuda.empty_cache()  # The capture's private pool cannot reuse cached free blocks.
                    continue
                sc.failed = e
                st.stats["capture_failed"] += 1
                st.last_failure = repr(e)
                return prev(**kw)
    elif sig != sc.sig:
        st.stats["mismatch"] += 1
        return prev(**kw)
    sc.static_x.copy_(kw["x_noisy"])
    sc.static_t.copy_(kw["t_hat"])
    sc.graph.replay()
    st.stats["replays"] += 1
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sc.static_out.items()}


def _scoped_sample(w, *args, **kw):
    dm = w.obj.diffusion_module
    st: _State = dm._sg_state
    outer = dm._sg_scope is None
    if outer:
        dm._sg_scope = _Scope()
        st.stats["samples"] += 1
    try:
        return w._ef2_prev(*args, **kw)
    finally:
        if outer:
            dm._sg_scope = None  # Drop the graph and its memory pool when sample() returns.


def enable(model: torch.nn.Module) -> _State:
    """Wrap sample() and diffusion_module.forward of each DiffusionStructureHead in `model`."""
    if hasattr(model, "_sg_state"):
        return model._sg_state
    heads = [m for m in model.modules() if isinstance(m, C.DiffusionStructureHead)]
    if not heads:
        raise RuntimeError('no DiffusionStructureHead in this model')
    st = _State()
    for sh in heads:
        sh._sg_state = sh.diffusion_module._sg_state = st
        sh.diffusion_module._sg_scope = None
        _wrap_method(sh.diffusion_module, "forward", _dm_forward, TAG)
        _wrap_method(sh, "sample", _scoped_sample, TAG)
    model._sg_state = st
    return st


def disable(model: torch.nn.Module) -> None:
    for sh in [m for m in model.modules() if isinstance(m, C.DiffusionStructureHead)]:
        _unwrap_method(sh, "sample", TAG)
        _unwrap_method(sh.diffusion_module, "forward", TAG)
        for o, n in ((sh, "_sg_state"), (sh.diffusion_module, "_sg_state"), (sh.diffusion_module, "_sg_scope")):
            if hasattr(o, n):
                delattr(o, n)
    if hasattr(model, "_sg_state"):
        del model._sg_state


def describe(model) -> str:
    st = getattr(model, "_sg_state", None)
    if st is None:
        return "sampler_graph=off"
    s = st.stats
    extra = f" last_failure={st.last_failure}" if st.last_failure else ""
    return (
        f"sampler_graph samples={s['samples']} captures={s['captures']} replays={s['replays']} eager={s['eager']} "
        f"mismatch={s['mismatch']} capture_failed={s['capture_failed']} capture_retries={s['capture_retries']}{extra}"
    )
