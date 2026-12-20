"""Build the kit's package namespace and its model runner."""

from __future__ import annotations

import functools
import hashlib
import json
import importlib
import glob
import os
import sys
import threading
import time
import traceback
import weakref
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import _changes, _later
from . import _pins as lane
from ._oom import is_oom

STACK_FLAG_ATTRS = (
    "crop", "bias_fold", "head", "tower", "decoder_fused", "transformer_fused", "relu_epilogue",
    "skip_fused", "decoder_fused2",
)


LEVER_COUNTER_KEYS = {  # Kernel counters that show an optimization actually ran.
    "decoder_fused": ["bn_gelu_nchw"],
    "decoder_fused2": ["up2_add", "head_gemm_softplus"],
    "skip_fused": ["bias_to_nchw"],
    "transformer_fused": ["ln_fused_add"],
    "relu_epilogue": ["relu_epilogue"],
    "ln_fused": ["ln_fused_add", "ln_fused_modules"],
    "sites": ["fused_site_nhwc", "fused_site_nchw"],
    "head": ["head_gemm_softplus"],
}
PRECAST_REQUIRED = {"transformer_fused", "relu_epilogue", "ln_fused", "decoder_fused", "decoder_fused2", "skip_fused"}
TAG_ONLY_LEVERS = {"crop", "precast"}
HEAD_TAG_ONLY_VALUES = {"baddbmm", "conv"}
COUNTER_PREFIXES = ("", "fz_", "site_", "capture_", "capture_fz_", "capture_site_")


_PROCESS_WARMED = {}
_PROCESS_RUNNERS = []


def _verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


@functools.cache
def _print_once(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def effective_flags_from(levers, counts: dict, tags: dict, now: dict) -> dict:
    """Return whether each optimization is still installed and has run.

    `crop`, `precast` and a `baddbmm` or `conv` head need only be installed. `graph` is also True if
    every call ran eagerly.
    """
    graphed = "graph" in levers

    def moved(*keys):
        return any(counts.get(p + k, 0) > 0 for k in keys for p in COUNTER_PREFIXES)

    out = {}
    for lv in levers:
        same = tags.get(lv) == now.get(lv) and tags.get(lv) is not None
        if lv == "graph":
            eager_only = (
                counts.get("graph_replays", 0) == 0
                and counts.get("eager_fused_calls", 0) > 0
                and counts.get("eager_fused_calls", 0) == counts.get("predict_calls", 0)
            )
            out[lv] = same and (counts.get("graph_replays", 0) > 0 or eager_only)
        elif lv == "stage1":
            out[lv] = same and (counts.get("capture_stage1_calls", 0) > 0 or counts.get("stage1_calls", 0) > 0)
        elif lv == "pinned":
            out[lv] = same and counts.get("leases", 0) > 0
        elif lv in TAG_ONLY_LEVERS or (lv == "head" and tags.get(lv) in HEAD_TAG_ONLY_VALUES):
            out[lv] = same
        else:
            keys = LEVER_COUNTER_KEYS.get(lv)
            out[lv] = bool(same and keys and moved(*keys))
    return out


_LAST_CALL = {}


def _one_call_at_a_time(fn):
    """Serialize calls across streams, since CUDA graphs share memory."""

    @torch.compiler.disable
    @functools.wraps(fn)
    def locked(self, *args, **kw):
        with _changes.LOCK:
            stream = torch.cuda.current_stream(torch.cuda.current_device())
            last_stream, ended = _LAST_CALL.get(stream.device, (stream, None))
            if last_stream != stream:
                ended.synchronize()
            try:
                return fn(self, *args, **kw)
            finally:
                _LAST_CALL[stream.device] = stream, stream.record_event(ended)

    return locked


def _undone_on_error(init):
    @functools.wraps(init)
    def construct(self, *args, **kw):
        try:
            init(self, *args, **kw)
        except BaseException:
            if hasattr(self, "_orig"):
                self.close()
            raise

    return construct


_RUNNERS = weakref.WeakSet()
_NO_GRAPHS = []  # Non-empty once a single-sequence call has run out of GPU memory.


def _again_without_graphs(call):
    """On GPU out-of-memory, free all CUDA graphs and retry the call."""

    @functools.wraps(call)
    def twice(self, xt, **kw):
        _RUNNERS.add(self)
        if self.paused:
            self._resume()
        try:
            return call(self, xt, **kw)
        except RuntimeError as e:
            tried = _NO_GRAPHS if len(xt) == 1 else all(getattr(r, "short_of_memory", False) for r in _RUNNERS)
            if not is_oom(e) or not self.watch.holds() or tried:
                raise
        calls = "all calls" if len(xt) == 1 else "batches of two or more sequences"
        print(
            f"[flashzoi-opt] WARNING: the GPU's memory ran out, so {calls} now run without CUDA graphs.",
            file=sys.stderr,
            flush=True,
        )
        torch.cuda.synchronize()
        for r in _RUNNERS:
            r.graphs, r.graph, r._graph_pool, r.short_of_memory = {}, None, torch.cuda.graph_pool_handle(), True
        if len(xt) == 1:
            _NO_GRAPHS.append(True)
        torch.cuda.empty_cache()
        return call(self, xt, **kw)

    return twice


def build(
    pkg: str,
    ARM: str,
    PINS: dict,
    LEVERS: tuple,
    LEVER_CLASS: dict,
    *,
    stack_kwargs: dict | None = None,
    pre_stack: tuple = (),
) -> dict:
    pkg_dir = os.path.dirname(importlib.import_module(pkg).__file__)
    ALL = frozenset(LEVERS)
    stack_kwargs = dict(stack_kwargs or {})

    def _fz():
        """Import the kernel module lazily, since it imports Triton."""
        return importlib.import_module(pkg + ".fz_exact")

    class _Counted:
        """Wrap a callable and count its calls."""

        def __init__(self, inner, counts: dict, key: str):
            self.inner, self.counts, self.key = inner, counts, key

        def __call__(self, *a, **k):
            self.counts[self.key] += 1
            return self.inner(*a, **k)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class KitRunner:
        """Upstream model with the kit's optimizations attached."""

        @_undone_on_error
        def __init__(
            self,
            model,
            levers=ALL,
            device: str = "cuda",
            batch: int = 1,
            pool_size: int | None = None,
            numerics: str = "tf32",
        ):
            """Attach the optimizations to `model`.

            Kernels are warmed up once per process, device and batch size. CUDA graphs, if enabled,
            are captured lazily per batch size.
            """
            self.levers = frozenset(levers)
            self.graphs = {}
            self.graph_keys = {}
            self.capture_refused = {}
            self.capture_s_by_batch = {}
            self._graph_pool = None
            self.upstream_served = {}
            self.numerics = route_numerics("KitRunner(model)")
            if numerics not in ("tf32",):
                raise lane.PinDrift(f"numerics={numerics!r} is not supported. Use 'tf32'.")
            self.numerics_knob = numerics
            self.route_class = (
                "exact, with PyTorch's default TF32 settings"
                if self.numerics["pinned_class"]
                else f"exact, with untested TF32 settings ({self.numerics['class']})"
            )
            self.drift = [] if self.numerics["pinned_class"] else [f"TF32 settings are not PyTorch's defaults ({self.numerics['class']})"]
            self.class_label = "exact"
            self._flags_at_entry = numerics_flags_snapshot()
            _pk0 = sys.modules.get(pkg)
            if _pk0 is not None and hasattr(_pk0, "jit_start"):
                self._jit_started_here = _pk0.jit_start("when the first model was optimized")
            self._model_dict_before = dict(model.__dict__)
            self.arm = ARM
            self._jit_cache_status = getattr(sys.modules.get(pkg), "JIT_CACHE_STATUS", "unknown")
            self._pkg = pkg
            self.model = model
            bad = self.levers - ALL
            if bad:
                raise ValueError(f"unknown optimizations: {sorted(bad)}")
            if "sites" in self.levers and "stage1" not in self.levers:
                raise ValueError("the 'sites' optimization also needs 'stage1'")
            needs_precast = self.levers & PRECAST_REQUIRED
            if needs_precast and "precast" not in self.levers:
                raise ValueError(
                    f"the optimizations {sorted(needs_precast)} use float16 weights, so they also need 'precast'"
                )
            _t_apply = time.perf_counter()
            self.device_name = (
                torch.cuda.get_device_name(0)
                if str(device).startswith("cuda") and torch.cuda.is_available()
                else str(device)
            )
            self.device_class = assert_device_class(PINS, self.device_name)
            if self.device_class.get("unpinned"):
                self.drift.append("this GPU model")
            self.route_assertion = assert_center_bins_route(model)
            self.bound_assertion = assert_batch_bound_dims(model)
            fz = self.fz = _fz()
            self.model, self.device, self.batch = model, device, batch
            self.hook_ns, self.hook_n = 0.0, 0
            self.counts = {"predict_calls": 0, "graph_replays": 0, "stage1_calls": 0, "leases": 0, "releases": 0}
            self._lock = threading.Lock()  # release() may be called from other threads.
            self.applied = {}
            self.closed, self.check_input_first = False, True
            self.paused = []
            self.differs = _changes.unusual_model(model)
            if "precast" in self.levers:
                # Keep the fp32 originals by reference, since precast assigns new tensors to `.data`.
                self._orig = {"params": {}, "layernorms": {}}
                for _n, _mod in model.named_modules():
                    if _n in ("human_head", "mouse_head"):
                        continue
                    if isinstance(_mod, (nn.Conv1d, nn.Linear)):
                        self._orig["params"][_n] = (
                            SimpleNamespace(weight=_mod.weight, bias=_mod.bias),
                            _mod.weight.data,
                            (_mod.bias.data if _mod.bias is not None else None),
                        )
                for _n, _mod in list(model.transformer.named_modules()):
                    for _cn, _child in list(_mod.named_children()):
                        if isinstance(_child, nn.LayerNorm):
                            self._orig["layernorms"][(_n, _cn)] = (_mod, _child)
                self._sums = {
                    id(t): _sums(t) for _, *tensors in self._orig["params"].values() for t in tensors if t is not None
                }
                # Use inference mode only if the weights are already inference tensors, so the cast
                # weights still work with autograd.
                with torch.inference_mode(next(model.parameters()).is_inference()):
                    # Despite its name, precast_bf16 casts to fp16.
                    self.applied["precast_modules"] = fz.precast_bf16(model)
                # Keep this backup head in fp32, since set_track_subset builds later heads from it.
                if kept := self._orig["params"].pop("human_head_bak", None):
                    kept[0].weight.data, kept[0].bias.data = kept[1:]
            self.applied["rotary"] = assert_rotary_pinned(model)
            if self.applied["rotary"].get("drift"):
                self.drift.append(self.applied["rotary"]["drift"])
            if "stage1" in self.levers:
                for step in pre_stack:
                    self.applied[step] = getattr(fz, step)(model)
                self._fused = {}
                for key, (parent, ln) in list(self._orig["layernorms"].items()) if pre_stack else ():
                    # Change the LayerNorm's class in place so that its hooks and weight edits are kept.
                    self._fused[ln] = type(ln)
                    ln.__class__, ln.calls = _layernorm_class(fz), 0
                    setattr(parent, key[1], ln)
                    del self._orig["layernorms"][key]
                self.stack = fz.FastNCHW(
                    model,
                    PINS["stage1"][0],
                    tuple(PINS["stage1"][1]),
                    crop=PINS["crop"] if "crop" in self.levers else False,
                    bias_fold="sites" in self.levers,
                    head=PINS["head"] if "head" in self.levers else "conv",
                    stage1_order=PINS["stage1_order"],
                    tower=PINS["tower"],
                    **stack_kwargs,
                )
                self.stack.st = _Counted(self.stack.st, self.counts, "stage1_calls")
                self.fn = _with_current_weights(self.stack, fz)
            else:
                self.stack = None
                self.fn = lambda xt: fz.fwd(model, xt)
            self.graph = None
            self.pool = None
            self.leased = {}
            self.want = torch.float16
            example = torch.zeros((batch, 4, lane.SEQ_LEN), dtype=torch.float32, device=device)
            example[:, 0, :] = 1.0
            self.capture = None
            self.apply_s = {
                "patch_s": time.perf_counter() - _t_apply,
                "capture_s": 0.0,
                "jit_started_here": getattr(self, "_jit_started_here", None),
            }
            _t_cap = time.perf_counter()
            with torch.inference_mode():
                self._eager_fn = self.fn
                self.apply_s["warmup_forward_s"] = 0.0
                _wkey = (str(device), int(batch))
                # Kernels and the JIT cache are process-wide, so warm up once per device and batch size.
                if _wkey in _PROCESS_WARMED:
                    self.apply_s["warmup_skipped"] = f"already done for model {_PROCESS_WARMED[_wkey]}"
                else:
                    _t_w = time.perf_counter()
                    _bw = min(int(batch), KIT_MAX_BATCH)  # forward() runs larger batches in chunks of KIT_MAX_BATCH.
                    xw = torch.zeros((_bw, 4, lane.SEQ_LEN), dtype=torch.float32, device=device)
                    xw[:, 0, :] = 1.0
                    # Borzoi caches positions from its first input, so the warm-up must neither use nor keep them.
                    tables = {
                        layer: layer.positions for layer in model.transformer.modules() if hasattr(layer, "positions")
                    }
                    try:
                        for layer in tables:
                            layer.positions = None
                        self._eager_fn(xw)
                        del xw
                    finally:
                        for layer, table in tables.items():
                            layer.positions = table
                    if str(device).startswith("cuda"):
                        torch.cuda.synchronize()
                    self.apply_s["warmup_forward_s"] = time.perf_counter() - _t_w
                    self.apply_s["warmup_batch"] = _bw
                    _PROCESS_WARMED[_wkey] = len(_PROCESS_RUNNERS) + 1
                if "graph" in self.levers:
                    self.capture = {}
                    # Graphs for all batch sizes share one memory pool.
                    self._graph_pool = torch.cuda.graph_pool_handle()
                    self.counts.setdefault("eager_fused_calls", 0)
                    self.counts.setdefault("lazy_captures", 0)
                    self.fn = _GraphDispatch(self, fz, device)
                    self.graph = self.graphs.get(self.batch)
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.synchronize()
            _blk = time.perf_counter() - _t_cap
            self.apply_s["capture_s"] = float(sum(self.capture_s_by_batch.values()))
            self.apply_s["patch_s"] += max(0.0, _blk - self.apply_s["capture_s"] - self.apply_s["warmup_forward_s"])
            self.apply_s["apply_s"] = self.apply_s["patch_s"] + self.apply_s["capture_s"]
            for k in self.counts:
                self.counts[k] = 0
            self.served_surfaces = serve_surfaces(model, runner=self)
            self._helper_route = route_documented_helper()
            if hasattr(self, "stack") and hasattr(self.stack, "counters"):
                self.stack.counters.clear()
            if hasattr(fz, "SITE_CALLS"):
                fz.SITE_CALLS.clear()
            if "pinned" in self.levers:
                n = pool_size or POOL_SLOTS_DEFAULT
                numel = 1
                for d in lane.OUTPUT_SHAPE:
                    numel *= int(d)
                self._pool_n = n
                self.pool = None
                self.apply_s["pool_s"] = 0.0
                self.apply_s["pool_lazy"] = True
                self.apply_s["pool_slots"] = n
                self.apply_s["pool_bytes_pinned"] = int(n * numel * 4)
                self.applied["pinned_slots"] = n
            assert_no_flag_residue(self._flags_at_entry, "apply()")
            self.apply_s["flags_at_rest"] = "unchanged"
            self.apply_s["captures"] = {str(b): round(s, 4) for b, s in self.capture_s_by_batch.items()}
            self.apply_s["numerics_class"] = self.numerics["class"]
            self.apply_s["numerics_knob"] = self.numerics_knob
            self.apply_s["exact"] = self.numerics_knob == "tf32"
            _PROCESS_RUNNERS.append(
                self.apply_s["patch_s"] + self.apply_s.get("warmup_forward_s", 0.0) + self.apply_s["capture_s"]
            )
            self.apply_s["runner_in_process"] = len(_PROCESS_RUNNERS)
            self.apply_s["process_paid_s"] = float(sum(_PROCESS_RUNNERS))
            self.apply_s["helper_route"] = getattr(self, "_helper_route", "not optimized")
            self.apply_s["jit_cache"] = getattr(sys.modules.get(pkg), "JIT_CACHE_STATUS", self._jit_cache_status)
            self.apply_s["jit_cache_dir"] = getattr(sys.modules.get(pkg), "JIT_CACHE_DIR", None)
            _imp = getattr(sys.modules.get(pkg), "IMPORT_WALL", None) or {}
            self.apply_s["import_s"] = float(_imp.get("import_s", 0.0) or 0.0)
            self.apply_s["apply_s"] = (
                float(self.apply_s.get("patch_s", 0.0))
                + float(self.apply_s.get("warmup_forward_s", 0.0))
                + float(self.apply_s.get("capture_s", 0.0))
            )
            self.apply_s["warmup_total_s"] = self.apply_s["apply_s"] + (
                float(self.apply_s.get("pool_s", 0.0) or 0.0) if not self.apply_s.get("pool_lazy") else 0.0
            )
            self.apply_line = compose_apply_line(self)
            if _verbose():
                print(self.apply_line, flush=True)
            elif self.drift:
                _print_once("[flashzoi-opt] NOTE: differences from the tested setup: " + "; ".join(self.drift))
            self.watch = _changes.Watch(model)
            self.shared = _shared_weights(self)
            self.attach_tags = self._tag_snapshot()
            self.attach_effective = effective_flags_from(
                self.levers, self.all_counts(), self.attach_tags, self.attach_tags
            )

        def _tag_snapshot(self) -> dict:
            st = self.stack
            snap = {
                "graph": id(self.fn) if "graph" in self.levers else None,
                "pinned": (
                    id(self.pool)
                    if getattr(self, "pool", None) is not None
                    else ("lazy" if "pinned" in self.levers else None)
                ),
                "precast": self.applied.get("precast_modules"),
                "stage1": id(st.st) if st is not None and hasattr(st, "st") else None,
            }
            if st is not None:
                snap["sites"] = (bool(getattr(st, "bias_fold", None)), getattr(st, "tower", None))
                snap["crop"] = getattr(st, "crop", None)
                snap["head"] = getattr(st, "head", None)
                for a in STACK_FLAG_ATTRS[4:]:
                    snap[a] = bool(getattr(st, a, False))
                snap["ln_fused"] = self.applied.get("swap_layernorms")
            return snap

        def effective_flags(self) -> dict:
            return effective_flags_from(self.levers, self.all_counts(), self.attach_tags, self._tag_snapshot())

        def check_effective(self, when: str = "close") -> dict:
            """Return effective_flags(), or raise KitPathRefused if any flag is False."""
            eff = self.effective_flags()
            bad = sorted(k for k, v in eff.items() if not v)
            if bad:
                raise lane.KitPathRefused(
                    f"at {when}, could not confirm that these optimizations ran: {bad} (settings at startup: "
                    f"{self.attach_tags}, now: {self._tag_snapshot()}, call counts: {self.all_counts()})"
                )
            return eff

        @property
        def hook_us(self) -> float | None:
            return (self.hook_ns / self.hook_n * 1e6) if self.hook_n else None

        def _ensure_pool(self) -> None:
            fz = self.fz
            n = self._pool_n
            _t_pool = time.perf_counter()
            template = torch.empty(lane.OUTPUT_SHAPE, dtype=torch.float32, device=self.device)
            self.pool = fz.OutputLeasePool(template, n=n)
            del template
            self.apply_s["pool_s"] = time.perf_counter() - _t_pool
            self.apply_s["pool_first_lease"] = True
            self.applied["pinned_slots"] = n
            self.attach_tags["pinned"] = id(self.pool)

        def close(self) -> dict:
            """Undo the kit's changes to the model and report what was restored."""
            model = self.model
            out = {}
            try:
                before = getattr(self, "_model_dict_before", None)
                kit_attrs = [
                    k_
                    for k_, v_ in list(model.__dict__.items())
                    if k_ in KIT_INSTANCE_ATTRS or getattr(v_, "_kit_move_wrapper", False)
                ]
                # Keep wrappers that the caller added.
                kit_attrs = [
                    k for k in kit_attrs if getattr(self, "installed", {}).get(k, vars(model)[k]) is vars(model)[k]
                ]
                # Delete only the kit's attributes, not others added since attaching.
                for k_ in kit_attrs:
                    del model.__dict__[k_]
                if before is not None:
                    for k_, v_ in before.items():
                        if k_ in KIT_INSTANCE_ATTRS and model.__dict__.get(k_, None) is not v_:
                            model.__dict__[k_] = v_
                added = [
                    k_
                    for k_, v_ in model.__dict__.items()
                    if (k_ in KIT_INSTANCE_ATTRS and (before is None or model.__dict__.get(k_) is not before.get(k_)))
                    or getattr(v_, "_kit_move_wrapper", False)
                ]
                out["forward_restored"] = (
                    "forward" not in model.__dict__
                    and getattr(model, "_flashzoi_kit_runner", None) is None
                    and not added
                )
                out["instance_attrs_added_by_kit_remaining"] = added
                o = getattr(self, "_orig", {}) or {}
                for ln, kind in getattr(self, "_fused", {}).items():
                    ln.__class__ = kind
                _changes.clone_tables(model)
                for (_n, _cn), (_mod, _child) in (o.get("layernorms") or {}).items():
                    setattr(_mod, _cn, _child)
                out["layernorms_restored"] = all(
                    isinstance(getattr(_mod, _cn), nn.LayerNorm) and getattr(_mod, _cn) is _child
                    for (_n, _cn), (_mod, _child) in (o.get("layernorms") or {}).items()
                )
                if not getattr(self, "paused", None):
                    _restore_weights(self, o.get("params") or {})

                # `.data` returns a new alias each time, so compare storage.
                def _same(a_, b_):
                    return a_.data_ptr() == b_.data_ptr() and a_.dtype == b_.dtype and a_.shape == b_.shape

                out["params_restored"] = all(
                    _same(_mod.weight.data, _wd) and (_bd is None or _same(_mod.bias.data, _bd))
                    for _n, (_mod, _wd, _bd) in (o.get("params") or {}).items()
                )
                out["params_dtype"] = sorted(
                    {str(_wd.dtype) for _n, (_mod, _wd, _bd) in (o.get("params") or {}).items()}
                )
            except Exception as e:  # noqa: BLE001
                out["FAIL"] = f"restore raised {type(e).__name__}: {str(e)[:200]}"
            self.stack = None
            self.fn = None
            self.graphs = {}
            self._graph_pool = None
            self.pool = self.graph = self._eager_fn = None
            self.leased = {}
            self._orig = {}
            self.paused = []
            self.shared = []
            self.closed = True
            if hasattr(self, "watch"):
                self.watch.held.clear()
            out["stack_graphs_pool_released"] = self.stack is None and not self.graphs and self.pool is None
            try:
                out["flags_at_rest"] = (
                    "unchanged"
                    if numerics_flags_snapshot() == self._flags_at_entry
                    else "FAIL: PyTorch's settings have changed since the model was optimized"
                )
            except Exception as e:  # noqa: BLE001
                out["flags_at_rest"] = f"FAIL: {type(e).__name__}"
            return out

        def all_counts(self) -> dict:
            d = dict(self.counts)
            if self.capture:
                d.update({f"capture_{k}": int(v) for k, v in self.capture.items()})
            st = getattr(self, "stack", None)
            if st is not None and hasattr(st, "counters"):
                d.update({f"fz_{k}": int(v) for k, v in st.counters.items()})
            if hasattr(self.fz, "SITE_CALLS"):
                d.update({f"fz_{k}": int(v) for k, v in self.fz.SITE_CALLS.items()})
            return d

        def release(self, arr: np.ndarray) -> None:
            with self._lock:
                k = self.leased.pop(id(arr), None)
                if k is not None:
                    self.pool.release(k)
                    self.counts["releases"] += 1

        def jit_after_job(self) -> dict:
            m_ = sys.modules.get(getattr(self, "_pkg", ""))
            return (
                m_.jit_after_job()
                if m_ is not None and hasattr(m_, "jit_after_job")
                else {"compile_calls": None, "verdict": "compilation was not timed"}
            )

        @_again_without_graphs
        def predict_tensor(self, xt):
            """Run forward(xt, is_human=True) and return a cloned fp32 output.

            xt must be one-hot with shape [B, 4, 524288]. The output is [B, n_tracks, 6144].
            """
            _flags_before = numerics_flags_snapshot()
            _t_hook = time.perf_counter()
            _predict_tensor_checks(self, xt)
            # Graphs hold device addresses, so check that no cached tensor was reallocated.
            assert_graph_cache_pins(self)
            self.hook_ns += time.perf_counter() - _t_hook
            self.hook_n += 1
            xt = xt.to(device=self.device, dtype=torch.float32)
            if xt.shape[0] > KIT_MAX_BATCH:
                self.counts["chunked_calls"] = self.counts.get("chunked_calls", 0) + 1
                outs = []
                for piece in torch.split(xt, KIT_MAX_BATCH, dim=0):
                    self.counts["chunks_dispatched"] = self.counts.get("chunks_dispatched", 0) + 1
                    outs.append(self.predict_tensor(piece))
                res = torch.cat(outs, dim=0)
                assert_no_flag_residue(_flags_before, "predict_tensor() [chunked]")
                return res
            self.counts["predict_calls"] += 1
            self.counts["predict_device_calls"] = self.counts.get("predict_device_calls", 0) + 1
            # model(x) holds the lock and checks its input itself.
            input_ready = None if _changes.LOCK._is_owned() else torch.cuda.current_stream().record_event()
            with torch.inference_mode():
                out = self.fn(xt)
            rows = int(self.model.human_head.weight.shape[0])
            if out.dtype != torch.float32 or tuple(out.shape[1:]) != (rows, lane.OUTPUT_SHAPE[1]):
                raise lane.PinDrift(
                    f"the output is {tuple(out.shape)} {out.dtype}, expected (N, {rows}, "
                    f"{lane.OUTPUT_SHAPE[1]}) float32"
                )
            res = out.clone()  # Clone so the caller owns a fresh tensor on each call.
            if input_ready is not None and _why_not_one_hot(xt, input_ready):
                raise ValueError(
                    "the input is not one-hot. Call the model itself, which runs the original code for such input."
                )
            assert_no_flag_residue(_flags_before, "predict_tensor()")
            return res

        @_again_without_graphs
        def _eager_call(self, xt, **kw):
            _flags_before = numerics_flags_snapshot()
            xt = xt.to(device=self.device, dtype=torch.float32)
            self.counts["predict_calls"] += 1
            self.counts["eager_fused_calls"] = self.counts.get("eager_fused_calls", 0) + 1
            with torch.inference_mode():
                out = self._eager_fn(xt, **kw)
            res = tuple(t.clone() for t in out) if isinstance(out, tuple) else out.clone()
            assert_no_flag_residue(_flags_before, "forward()")
            return res

        def _chunks(self, x, call):
            if int(x.shape[0]) <= KIT_MAX_BATCH:
                return call(x)
            self.counts["chunked_calls"] = self.counts.get("chunked_calls", 0) + 1
            outs = []
            for piece in torch.split(x, KIT_MAX_BATCH, dim=0):
                self.counts["chunks_dispatched"] = self.counts.get("chunks_dispatched", 0) + 1
                outs.append(call(piece))
            if isinstance(outs[0], tuple):
                return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(len(outs[0])))
            return torch.cat(outs, dim=0)

        def _change(self):
            try:
                assert_graph_cache_pins(self)
            except lane.PinDrift:
                return "the model's positional embeddings have changed (for example, after a longer input)"
            return None

        def _leave(self, why: str) -> str:
            with _changes.untransformed():
                self.close()
            _changes.leave(self.model, why)
            return NEEDS_ORIGINAL

        def _why_not(self, x):
            why = self.not_served(x)
            return (
                why
                if self.closed or self.watch.holds()
                else self._leave("the model's layers, hooks or weights have changed")
            )

        def _left_if_edited(self, ready=None):
            """Check the weights that the caller holds, on a second stream."""
            if self.closed or not self.shared:
                return None
            ready = ready or torch.cuda.current_stream().record_event()
            with torch.cuda.stream(_check_stream(torch.cuda.current_device())):
                ready.wait()
                same = all(torch.equal(_sums(t), self._sums[id(t)]) for t in self.shared)
            return None if same else self._leave("the model's weights have changed")

        def _replays(self, x) -> bool:
            """Return whether a captured CUDA graph can be replayed for this call.

            A replay runs none of the caller's code and reads only tensors that are kept alive, so
            most checks can run after it.
            """
            if (
                type(x) is not torch.Tensor
                or torch._C._len_torch_function_stack()
                or torch._C._len_torch_dispatch_stack()
            ):
                return False
            if (
                torch._C._are_functorch_transforms_active()
                or torch._C._is_tracing()
                or x.shape[1:] != (4, lane.SEQ_LEN)
            ):
                return False
            graph, head = self.graphs.get(len(x)), self.model._modules.get("human_head")
            if (
                graph is None
                or graph.x.device.index != torch.cuda.current_device()
                or type(head) is not nn.Conv1d
                or head.bias is None
            ):
                return False
            return self.graph_keys[len(x)] == graph_head_key(self.model)

        def _gradients(self, heads: bool = True):
            if torch.is_grad_enabled() and torch.is_autocast_enabled():
                if any(t.requires_grad for t in (self.model.parameters() if heads else self.watch.tensors)):
                    return "the call records gradients (torch.no_grad() turns that off)"
            return None

        def not_served(self, x):
            """Return why the kernels cannot handle `x`, or None if they can."""
            if not getattr(self, "closed", False) and (
                why := self.differs
                or _changes.unusual_call(self.model, x)
                or self._change()
                or getattr(x, "shape", ())[-1:] != (lane.SEQ_LEN,)
                and self._gradients(heads=False)
            ):
                self._leave(why)
            if getattr(self, "closed", False):
                return NEEDS_ORIGINAL
            if not torch.is_tensor(x) or x.ndim != 3 or tuple(x.shape[1:]) != (4, lane.SEQ_LEN):
                return f"the input's shape is {tuple(getattr(x, 'shape', ()))} rather than (N, 4, {lane.SEQ_LEN})"
            if int(x.shape[0]) < 1:
                return "the batch is empty"
            return None

        def _upstream(self, name: str, why: str):
            import types

            if why == NEEDS_ORIGINAL:
                from borzoi_pytorch import Borzoi

                # Use the model's own method unless this call came through the caller's wrapper.
                if vars(self.model).get(name) is self._model_dict_before.get(name):
                    return getattr(self.model, name)
                return types.MethodType(getattr(Borzoi, name), self.model)
            cls_fn = getattr(type(self.model), name)
            cls_fn = getattr(cls_fn, "__wrapped__", cls_fn)
            key = f"{name}: {why}"
            if key not in self.upstream_served:
                print(
                    f"[flashzoi-opt] WARNING: {name}(): {why}, so the original, slower code runs such calls.",
                    flush=True,
                )
            self.upstream_served[key] = self.upstream_served.get(key, 0) + 1
            if why == NOT_ONE_HOT:
                cls_fn = torch.no_grad()(cls_fn)  # The kit's LayerNorms have no backward pass.
            return types.MethodType(cls_fn, self.model)

        def _serve(self, name: str, run, x, **options):
            """Return run(), or upstream's result if a check fails.

            The slower checks run after the GPU has started.
            """
            if self.paused:
                self._leave(why) if (why := _changes.unusual_call(self.model, x)) else self._resume()
            replay = name == "forward" and not options and not self.check_input_first and self._replays(x)
            why = None if replay else self._why_not(x)
            if not why and self.check_input_first and not is_one_hot(x):
                why = NOT_ONE_HOT
            if not why:
                device = torch.cuda.current_device()
                input_ready = torch.cuda.current_stream(device).record_event(_input_event(device))
                try:
                    out = run()
                except Exception as e:  # noqa: BLE001
                    out = None
                    if not _is_ours(e) or is_oom(e) or torch.cuda.is_current_stream_capturing():
                        raise
                    if not (replay and self._change()):
                        if getattr(self, "strict", False):
                            raise
                        torch.cuda.synchronize()  # Raises if the GPU is in a bad state.
                        with _changes.untransformed():
                            if "FAIL" in self.close():
                                raise
                        why = self._leave(f"the optimizations failed ({type(e).__name__}: {str(e)[:160]})")
                why = why or replay and self._why_not(x) or _why_not_one_hot(x, input_ready)
                self.check_input_first = why == NOT_ONE_HOT
                why = why or self._left_if_edited(input_ready)
                if not why and (gradients := self._gradients(heads=name == "forward")):
                    if _later.possible(self, name):
                        return _later.with_gradients(self, name, x, options, out)
                    why = self._leave(gradients)
                if not why:
                    return out
                del out
            if why == NOT_ONE_HOT and (gradients := self._gradients(heads=name == "forward")):
                why = self._leave(gradients)
            return self._upstream(name, self._left_if_edited() or why)(x, **options)

        @_one_call_at_a_time
        def forward_any(self, x, is_human=True, data_parallel_training=False, return_embeddings=False):
            """Run upstream's Borzoi.forward in every argument form, through the kit.

            Inputs that the kernels do not support go to upstream's own code.
            """
            options = (
                ("is_human", is_human, True),
                ("data_parallel_training", data_parallel_training, False),
                ("return_embeddings", return_embeddings, False),
            )
            # Pass only non-default options, since a caller's own forward may not accept them.
            given = {name: value for name, value, default in options if value is not default}
            return self._serve(
                "forward", lambda: self._forward(x, is_human, data_parallel_training, return_embeddings), x, **given
            )

        def _forward(self, x, is_human, data_parallel_training, return_embeddings):
            m = self.model
            if is_human and not data_parallel_training and not return_embeddings:
                return self.predict_tensor(x)
            # Raises AttributeError, as upstream does, if the head is missing.
            head = m.human_head if is_human else m.mouse_head
            aux = (m.mouse_head if is_human else m.human_head) if data_parallel_training else None
            return self._chunks(
                x,
                lambda piece: self._eager_call(
                    piece, head_module=head, aux_head=aux, with_embeddings=bool(return_embeddings)
                ),
            )

        @_one_call_at_a_time
        def embs_after_crop(self, x):
            """Run upstream's get_embs_after_crop(x) through the kit."""
            return self._serve(
                "get_embs_after_crop", lambda: self._chunks(x, lambda piece: self._eager_call(piece, upto="crop")), x
            )

        def pause(self) -> None:
            """Give the model its float32 weights until its next call, so they can be saved or loaded."""
            with _changes.LOCK:
                if not self.paused:
                    params = self._orig["params"]
                    self.paused = [
                        (p, p.data, t)
                        for m, w, b in params.values()
                        for p, t in ((m.weight, w), (m.bias, b))
                        if t is not None
                    ]
                    _restore_weights(self, params)

        def _resume(self) -> None:
            if same := all(p.data_ptr() == t.data_ptr() and half.shape == t.shape for p, half, t in self.paused):
                paused, self.paused = self.paused, []
                for p, half, t in paused:
                    with torch.inference_mode():
                        half.copy_(t)
                    p.data, self._sums[id(t)] = half, _sums(t)
                self.shared = _shared_weights(self)
            if not (same and self.watch.holds(new_versions=True)):
                self.detach("the model was changed")

        def detach(self, reason: str) -> dict:
            """Remove the kit from this model when it is moved or cast."""
            out = self.close()
            self.detached = reason
            print(
                f"[flashzoi-opt] {reason}, so the optimizations are off for this model at least until its "
                "next forward pass on a GPU.",
                flush=True,
            )
            return out

        def predict(
            self, x: np.ndarray, device: str | None = None, autocast_dtype: str = lane.AUTOCAST_DTYPE
        ) -> tuple[list[np.ndarray], dict]:
            if autocast_dtype != lane.AUTOCAST_DTYPE:
                raise lane.PinDrift("autocast_dtype must be 'float16'")
            if x.ndim != 3 or x.shape[1:] != (4, lane.SEQ_LEN) or x.dtype != np.uint8:
                raise ValueError(f"the input is {x.shape} {x.dtype}, expected (N, 4, {lane.SEQ_LEN}) uint8")
            if x.shape[0] > KIT_MAX_BATCH:
                raise ValueError(
                    f"predict() got {x.shape[0]} sequences but takes at most {KIT_MAX_BATCH}. Use forward() or "
                    "predict_tensor() for larger batches."
                )
            if self.graph is not None and not hasattr(self, "graphs") and x.shape[0] != self.batch:
                raise ValueError(f"the batch size is {x.shape[0]}, but the CUDA graph was captured for {self.batch}")
            assert_graph_cache_pins(self)
            xt = torch.from_numpy(np.ascontiguousarray(x)).to(device=self.device, dtype=torch.float32)
            torch.cuda.synchronize()
            self.counts["predict_host_calls"] = self.counts.get("predict_host_calls", 0) + 1
            t0 = time.perf_counter()
            out = self.predict_tensor(xt)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if out.dtype != torch.float32:
                raise lane.PinDrift(f"the output is {out.dtype}, expected float32")
            outs = []
            if "pinned" in self.levers and self.pool is None:
                self._ensure_pool()
            if self.pool is not None:
                slots = [self.pool.lease(out[i]) for i in range(out.shape[0])]
                self.counts["leases"] += len(slots)
                for k in slots:
                    a = self.pool.pinned(k).numpy()
                    self.leased[id(a)] = k
                    outs.append(a)
            else:
                outs = [lane.canonical(out[i]) for i in range(out.shape[0])]
            t2 = time.perf_counter()
            for a in outs:
                if a.shape != lane.OUTPUT_SHAPE or a.dtype != np.float32 or not a.flags["C_CONTIGUOUS"]:
                    raise lane.PinDrift(
                        f"unexpected output: shape {a.shape}, dtype {a.dtype}, contiguous={a.flags['C_CONTIGUOUS']}"
                    )
            return outs, {"forward_only": t1 - t0, "in_process": t2 - t0}

    def describe(levers=ALL) -> dict:
        levers = sorted(levers)
        return {"arm": ARM, "levers": levers, "per_lever": {lv: LEVER_CLASS[lv] for lv in levers}, "pins": dict(PINS)}

    KIT_DIR = pkg_dir
    WRAPPER_FILE = (
        os.path.join(pkg_dir, "_wrap.py")
        if os.path.isfile(os.path.join(pkg_dir, "_wrap.py"))
        else os.path.abspath(__file__)
    )

    return {
        k: v
        for k, v in locals().items()
        if k
        in (
            "KitRunner", "describe", "ALL", "LEVERS", "PINS", "LEVER_CLASS",
            "ARM", "_Counted", "_fz", "KIT_DIR", "WRAPPER_FILE",
        )
    }


NEEDS_ORIGINAL = "the optimizations were removed"
NOT_ONE_HOT = "the input is not one-hot (encode N as four zeros for full speed)"


@functools.cache
def _layernorm_class(fz):
    class FusedLayerNorm(fz.FusedLayerNorm):
        def forward(self, x):  # User code may call this layer directly, and the kernel has no backward pass.
            if torch.is_grad_enabled() or x.dtype != torch.float16:
                return nn.LayerNorm.forward(self, x)
            return fz.FusedLayerNorm.forward(self, x)

    return FusedLayerNorm


def _restore_weights(runner, params: dict) -> None:
    for _mod, _wd, _bd in params.values():
        for original, now in (_wd, _mod.weight), (_bd, _mod.bias):
            if original is not None and not torch.equal(now, original.to(now)):
                # Keep edits made to the kit's copy, unless the original changed too.
                if torch.equal(sums := _sums(original), getattr(runner, "_sums", {}).get(id(original), sums)):
                    original.copy_(now.data)
        _mod.weight.data = _wd
        if _bd is not None:
            _mod.bias.data = _bd
    _changes.refuse_stale_ddp(p for held, *_ in params.values() for p in (held.weight, held.bias))


def _sums(t):
    """Return a tensor's row and column sums, to tell later whether it has changed."""
    rows = t.reshape(len(t), -1)
    return torch.cat([rows.sum(0), rows.sum(1)])


def _users(t) -> int:
    return torch._C._storage_Use_Count(t.untyped_storage()._cdata)


def _shared_weights(runner) -> list:
    """Return the float32 weights that the caller also holds, and so could edit unseen."""
    weights = [t for _, *ts in getattr(runner, "_orig", {}).get("params", {}).values() for t in ts if t is not None]
    usual = min(map(_users, weights), default=0)  # A state_dict() holds them all, and the watch sees its edits.
    shared = [t for t in weights if _users(t) > usual]
    return shared if len(shared) <= 8 else []  # Checking more would slow each call.


def is_one_hot(x) -> bool:
    return bool(((x != 0).sum(1, dtype=torch.int8) == (x == 1).any(1)).all())


@functools.cache
def _check_stream(device: int):
    return torch.cuda.Stream(device, priority=-1)


@functools.cache
def _input_event(device: int):
    return torch.cuda.Event()


def _why_not_one_hot(x, ready):
    """Check the input on a second stream, so as not to wait for the call itself."""
    if getattr(x, "_flashzoi_one_hot", False):
        return None
    with torch.cuda.stream(_check_stream(torch.cuda.current_device())):
        ready.wait()
        return None if is_one_hot(x) else NOT_ONE_HOT


def _with_current_weights(stack, fz):
    """Wrap the stack's forward to refresh its weight copies, so in-place edits take effect."""
    convs = [
        (stack.w4[name], conv)
        for name, conv in stack.m.named_modules()
        if isinstance(conv, nn.Conv1d) and name.startswith(("res_tower", "unet1"))
    ]
    norms = {name: stack.m.get_submodule(name) for name in stack.inv if name.startswith(_changes.LAYERS)}
    eps = torch.cat([torch.full_like(norm.running_var, norm.eps) for norm in norms.values()])
    inv = torch.empty_like(eps)
    stack.inv.update(zip(norms, inv.split([norm.num_features for norm in norms.values()])))
    stack.st.inner.inv = stack.inv["res_tower.0.norm"]
    first_runs = iter(range(1, 3))

    def forward(x, **kw):
        stack.st.w2[:60].copy_(stack.m.conv_dna.conv_layer.weight.permute(2, 1, 0).flatten(0, 1))
        for copy, conv in convs:
            copy.copy_(conv.weight.unsqueeze(2))
        torch.rsqrt(torch.cat([norm.running_var for norm in norms.values()]) + eps, out=inv)
        out = stack(x, **kw)
        if next(first_runs, 0):  # The warm-up or the next run makes the tables. Neither is a capture.
            _changes.clone_tables(stack.m)
        return out

    return forward


def assert_center_bins_route(model) -> dict:
    """Check that the model returns the default 6,144 center bins."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {"checked": False}
    flag = getattr(cfg, "return_center_bins_only", None)
    if not bool(flag):
        raise lane.PinDrift("the optimizations only support return_center_bins_only=True")
    bins = getattr(cfg, "bins_to_return", None)
    crop = getattr(getattr(model, "crop", None), "target_length", None)
    if bins != 6144 or (crop is not None and crop != 6144):
        raise lane.PinDrift(
            f"the optimizations only support 6144 output bins, but the model has bins_to_return={bins} and "
            f"crop.target_length={crop}"
        )
    return {"checked": True, "return_center_bins_only": True, "bins_to_return": 6144, "crop_target_length": crop}


KIT_INSTANCE_ATTRS = ("forward", "get_embs_after_crop", "_flashzoi_kit_runner")
SERVED_SURFACES = ("forward", "get_embs_after_crop")


_HELPER_STOCK = {}  # Upstream's predict_tracks and its original code, kept for restore.


def _flashzoi_helper_body(models, sequence_one_hot, slices):
    """Dispatch predict_tracks to the kit or to upstream's implementation.

    This body is swapped into upstream's `predict_tracks` function object, so it has no closure and
    uses upstream's parameter names. It runs with the upstream module's globals, not this module's.
    """
    if all(getattr(m_, "_flashzoi_kit_runner", None) is not None for m_ in models):
        # route_documented_helper() injects this name into upstream's module.
        return _flashzoi_kit_predict_tracks(models, sequence_one_hot, slices)  # noqa: F821
    # Upstream's original predict_tracks body.
    return _flashzoi_kit_stock_predict_tracks(models, sequence_one_hot, slices)  # noqa: F821


def route_documented_helper() -> str:
    """Patch predict_tracks in place so that names imported earlier also use the kit.

    This covers the documented call borzoi_pytorch.pytorch_borzoi_helpers.predict_tracks(models, x,
    slices). The function object is kept, and its __code__ is swapped for a closure-free body with
    upstream's own parameter names.
    """
    try:
        import borzoi_pytorch.pytorch_borzoi_helpers as H
    except Exception as e:  # noqa: BLE001
        return f"not optimized (could not import pytorch_borzoi_helpers: {type(e).__name__})"
    stock = H.predict_tracks
    if getattr(stock, "_flashzoi_kit_code_swapped", False):
        return (
            "borzoi_pytorch.pytorch_borzoi_helpers.predict_tracks -> helper: optimized "
            "(already applied in this process)"
        )
    import types

    orig = stock.__code__
    new_code = _flashzoi_helper_body.__code__
    assert new_code.co_freevars == () and orig.co_freevars == (), (new_code.co_freevars, orig.co_freevars)
    assert orig.co_varnames[: orig.co_argcount] == ("models", "sequence_one_hot", "slices"), orig.co_varnames[
        : orig.co_argcount
    ]
    stock_copy = types.FunctionType(
        orig, stock.__globals__, stock.__name__ + "_stock", stock.__defaults__, stock.__closure__
    )
    stock_copy.__kwdefaults__ = stock.__kwdefaults__
    _HELPER_STOCK["stock"] = stock
    _HELPER_STOCK["code"] = orig
    _HELPER_STOCK["defaults"] = (stock.__defaults__, stock.__kwdefaults__)
    _HELPER_STOCK["module"] = H
    H.__dict__["_flashzoi_kit_predict_tracks"] = predict_tracks
    H.__dict__["_flashzoi_kit_stock_predict_tracks"] = stock_copy
    stock.__code__ = new_code
    stock.__defaults__ = _flashzoi_helper_body.__defaults__
    stock.__kwdefaults__ = _flashzoi_helper_body.__kwdefaults__
    stock._flashzoi_kit_code_swapped = True
    return "borzoi_pytorch.pytorch_borzoi_helpers.predict_tracks -> helper: optimized"


def unroute_documented_helper() -> bool:
    """Restore upstream's predict_tracks code and remove the injected names."""
    st = _HELPER_STOCK.get("stock")
    if st is None or not getattr(st, "_flashzoi_kit_code_swapped", False):
        return False
    st.__code__ = _HELPER_STOCK["code"]
    st.__defaults__, st.__kwdefaults__ = _HELPER_STOCK["defaults"]
    for k in ("_flashzoi_kit_predict_tracks", "_flashzoi_kit_stock_predict_tracks"):
        _HELPER_STOCK["module"].__dict__.pop(k, None)
    st._flashzoi_kit_code_swapped = False
    return True


def serve_surfaces(model, runner) -> list:
    """Patch the model's `forward` and `get_embs_after_crop` to use the kit."""
    import types

    def _forward(self, x, is_human=True, data_parallel_training=False, return_embeddings=False):
        return runner.forward_any(
            x, is_human=is_human, data_parallel_training=data_parallel_training, return_embeddings=return_embeddings
        )

    def _get_embs_after_crop(self, x):
        return runner.embs_after_crop(x)

    model._flashzoi_kit_runner = runner
    model.forward = types.MethodType(_forward, model)
    model.get_embs_after_crop = types.MethodType(_get_embs_after_crop, model)
    runner.installed = {name: vars(model)[name] for name in SERVED_SURFACES}
    moves = serve_module_moves(model, runner)
    return list(SERVED_SURFACES) + [f"{n}() -> detach" for n in moves]


def _predict_tensor_checks(runner, xt) -> bool:
    if not hasattr(xt, "shape") or xt.ndim != 3 or tuple(xt.shape[1:]) != (4, lane.SEQ_LEN):
        raise lane.PinDrift(f"the input's shape is {getattr(xt, 'shape', None)}, expected (N, 4, {lane.SEQ_LEN})")
    if getattr(runner, "graph", None) is not None and not hasattr(runner, "graphs") and xt.shape[0] != runner.batch:
        raise lane.PinDrift(f"the batch size is {xt.shape[0]}, but the CUDA graph was captured for {runner.batch}")
    if xt.shape[0] < 1:
        raise lane.PinDrift("the batch is empty")
    route_numerics("forward() through the kit")
    return True


def _is_ours(e: Exception) -> bool:
    """Tell a failure of the optimizations from the caller's own error, such as a timeout."""
    *_, (frame, _) = traceback.walk_tb(e.__traceback__)
    return frame.f_globals.get("__name__", "").split(".")[0] in ("flashzoi_engines", "torch", "triton") and (
        isinstance(e, (RuntimeError, AssertionError)) or type(e).__module__.startswith("triton")
    )


def device_capability():
    try:
        if not torch.cuda.is_available():
            return None, None
        p = torch.cuda.get_device_properties(0)
        return (int(p.major), int(p.minor)), int(p.total_memory // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None, None


def assert_device_class(PINS: dict, device_name: str, cc=None, memory_mib=None) -> dict:
    """Look up this GPU in PINS and class_records/, without raising if it is unknown.

    On an unknown GPU, bitwise equality to upstream is not established.
    """
    pinned = tuple(PINS.get("device_names") or ())
    if not device_name.startswith("NVIDIA"):
        return {"device_name": device_name, "pinned": False, "record": None}
    if cc is None:
        cc, memory_mib = device_capability()
    from ._class_records import pinned_serves, record_serves
    from ._class_records import class_row, memory_note

    if pinned_serves(PINS, device_name, cc, memory_mib):
        note = memory_note(class_row(PINS.get("device_classes"), cc, memory_mib), memory_mib)
        return {"device_name": device_name, "pinned": True, "record": None, **({"memory_note": note} if note else {})}
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = sorted(glob.glob(os.path.join(here, "class_records", "*.json")))
    in_dir = [p for p in candidates if os.path.isfile(p)]

    def _names(p):
        try:
            rec = json.load(open(p))
        except (OSError, ValueError):
            return False
        return record_serves(rec, device_name, cc, memory_mib)

    def _served(path):
        try:
            note = memory_note(json.load(open(path)), memory_mib)
        except (OSError, ValueError):
            note = None
        return {"device_name": device_name, "pinned": False, "record": path, **({"memory_note": note} if note else {})}

    hit = next((p for p in in_dir if _names(p)), None)
    if hit:
        return _served(hit)
    why = (
        f"results on {device_name} (compute capability {cc}, {memory_mib} MiB) are not confirmed to be "
        "identical to the original's"
    )
    return {"device_name": device_name, "pinned": False, "record": None, "unpinned": why}


# Version of predict_tracks with faster host-side code. It follows helpers.predict_tracks @ v0.5.1 8a05eb15 lines 4-13.


def predict_tracks(models, sequence_one_hot, slices):
    """Return the same array as borzoi_pytorch.pytorch_borzoi_helpers.predict_tracks."""
    try:
        from flashzoi_engines.flashzoi import predict_tracks_fast as PF
    except ImportError as e:
        raise lane.PinDrift(
            "could not import flashzoi_engines.flashzoi.predict_tracks_fast. Check that the installation is complete."
        ) from e
    return PF.predict_tracks_fast(models, sequence_one_hot, slices)


# A captured CUDA graph reads fixed device addresses. Lazily allocated caches such as rotary cos/sin
# must not be reallocated after capture.
LAZY_CACHE_ATTRS = ("_cos_cached", "_sin_cached", "_cos_k_cached", "_sin_k_cached", "positions")


def graph_cache_pins(model) -> list:
    pins = []
    for name, m in model.named_modules():
        if not any(hasattr(m, a) for a in LAZY_CACHE_ATTRS):
            continue
        for a in LAZY_CACHE_ATTRS:
            t = getattr(m, a, None)
            if t is None or not hasattr(t, "data_ptr"):
                continue
            pins.append(
                {
                    "module": name,
                    "attr": a,
                    "data_ptr": int(t.data_ptr()),
                    "shape": tuple(t.shape),
                    "dtype": str(t.dtype),
                    "device": str(t.device),
                    "seq_len_cached": getattr(m, "_seq_len_cached", None),
                }
            )
    return pins


ROTARY_INV_FREQ_SHA256 = "af9890bba64c7a3f"  # Prefix of sha256 over the fp32 inv_freq bytes.


def assert_rotary_pinned(model) -> dict:
    """Check that rotary inv_freq buffers are fp32 and record their hashes."""
    shas, bad = {}, []
    for name, mod in model.named_modules():
        if mod.__class__.__name__ == "RotaryEmbedding":
            iv = getattr(mod, "inv_freq", None)
            if iv is None:
                bad.append(f"{name}: no inv_freq")
                continue
            if iv.dtype != torch.float32:
                bad.append(f"{name}: inv_freq is {iv.dtype}, expected float32")
            shas[name] = hashlib.sha256(iv.detach().float().cpu().numpy().tobytes()).hexdigest()
    if bad:
        raise lane.PinDrift("unexpected rotary embedding: " + "; ".join(bad))
    distinct = sorted(set(shas.values()))
    rec = {
        "layers": len(shas),
        "distinct_sha256": distinct,
        "dtype": "float32",
        "form": "computed by flash-attn when the model is built, and used unchanged",
    }
    # A hash mismatch is reported but does not raise.
    if shas and any(not s.startswith(ROTARY_INV_FREQ_SHA256) for s in distinct):
        rec["drift"] = (
            f"the rotary frequencies (checksums {[s[:12] for s in distinct]}) differ from those of flash-attn "
            f"2.7.0.post2 ({ROTARY_INV_FREQ_SHA256[:12]})"
        )
    return rec


POOL_SLOTS_DEFAULT = 4


def graph_pin_refs(runner) -> list:
    refs = getattr(runner, "_graph_pin_refs", None)
    if refs is not None:
        return refs
    mods = dict(runner.model.named_modules())
    refs = []
    for p in getattr(runner, "_graph_pins", None) or []:
        m = mods.get(p["module"])
        refs.append(
            (
                m,
                p["attr"],
                (p["data_ptr"], tuple(p["shape"]), p["dtype"], p["device"], p["seq_len_cached"]),
                p["module"],
            )
        )
    runner._graph_pin_refs = refs
    return refs


def assert_graph_cache_pins(runner) -> None:
    """Raise PinDrift if a cache read by the runner's graphs changed since capture."""
    if (
        not getattr(runner, "_graph_pins", None)
        or getattr(runner, "graph", None) is None
        and not getattr(runner, "graphs", None)
    ):
        return
    for m, attr, want, name in graph_pin_refs(runner):
        t = getattr(m, attr, None) if m is not None else None
        now = (
            None
            if t is None
            else (int(t.data_ptr()), tuple(t.shape), str(t.dtype), str(t.device), getattr(m, "_seq_len_cached", None))
        )
        if now != want:
            raise lane.PinDrift(
                f"{name}.{attr} changed after the CUDA graph was captured (from {want} to {now}), so "
                "the graph cannot be used"
            )


def serve_module_moves(model, runner) -> list:
    """Make the model's move, cast, copy, save and load methods detach or pause the kit first."""
    names = (
        "to", "cuda", "cpu", "half", "float", "bfloat16", "double", "type", "load_state_dict", "_load_from_state_dict",
        "_apply", "state_dict", "save_pretrained", "__reduce_ex__", "_replicate_for_data_parallel",
    )

    def _wrapped(name):
        def f(*a, **k):
            probes = (
                torch.empty(1, dtype=dtype, device=next(model.parameters()).device)
                for dtype in (torch.float16, torch.float32)
            )
            if name in ("state_dict", "save_pretrained", "load_state_dict", "_load_from_state_dict") and hasattr(
                runner, "_orig"
            ):
                runner.pause()
            # A parent's .to() often changes nothing.
            elif not (name == "_apply" and a and all(a[0](t) is t for t in probes)):
                runner.detach(f"model.{name}() was called")
            return getattr(type(model), name)(model, *a, **k)

        f._kit_move_wrapper = True
        return f

    done = []
    for n in names:
        if callable(getattr(model, n, None)):
            object.__setattr__(model, n, _wrapped(n))
            done.append(n)
    return done


def graph_head_key(model) -> tuple:
    """Return a key identifying `model.human_head`, which set_track_subset() can replace."""
    h = model.human_head
    # Include these settings in the key, since a captured graph keeps the kernels they chose.
    cudnn = torch.backends.cudnn
    return (
        id(h),
        int(h.weight.data_ptr()),
        tuple(h.weight.shape),
        getattr(h, "bias", h.weight).data_ptr(),
        cudnn.allow_tf32,
        cudnn.benchmark,
        cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
    )


@functools.cache
def _capture_stream(device: int):
    """Return this GPU's capture stream. PyTorch's default one belongs to the first GPU that used it."""
    return torch.cuda.Stream(device)


class _GraphedShared:
    """CUDA graph of `fn`, optionally in a memory pool shared with other graphs."""

    def __init__(self, fn, example, pool, warmup: int = 3):
        self.fn = fn
        self.x = example.clone()
        # Warm up on the current stream, since each new stream would hold its own cached memory.
        for _ in range(warmup):
            fn(self.x)
        self.g = torch.cuda.CUDAGraph()
        # The outer context restores the caller's stream if capture fails. Use thread-local capture
        # mode, since other threads may use CUDA meanwhile.
        with torch.cuda.stream(torch.cuda.current_stream()), torch.cuda.graph(
            self.g, pool=pool, stream=_capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"
        ):
            self.y = fn(self.x)
        self.replays = 0

    def __call__(self, x):
        assert tuple(x.shape) == tuple(self.x.shape) and x.dtype == self.x.dtype and x.device == self.x.device, (
            f"no CUDA graph for input {tuple(x.shape)}/{x.dtype} (captured {tuple(self.x.shape)}/{self.x.dtype})"
        )
        self.x.copy_(x)
        self.g.replay()
        self.replays += 1
        return self.y

    def status(self):
        d = {"graph_replays": self.replays, "graph_shape": list(self.x.shape)}
        if hasattr(self.fn, "counters"):
            d.update(self.fn.counters)
        return d


@functools.cache
def _first_graph(device: int):
    """Capture a small graph that is never freed.

    It owns the state that later graphs share.
    """
    with torch.inference_mode(False):
        x = torch.zeros(64, 64, dtype=torch.float16, device="cuda")
        return _GraphedShared(
            lambda x: (torch.cuda.current_blas_handle(), nn.functional.linear(x, x, x[0])), x, None, warmup=1
        )


def _capture_graph(runner, fz, batch: int, device: str):
    if (allocator := torch.cuda.get_allocator_backend()) != "native":
        raise RuntimeError(
            f"PyTorch's native memory allocator is required, but this process uses '{allocator}'. "
            "Check PYTORCH_CUDA_ALLOC_CONF"
        )
    example = torch.zeros((int(batch), 4, lane.SEQ_LEN), dtype=torch.float32, device=device)
    example[:, 0, :] = 1.0
    _first_graph(torch.cuda.current_device())
    g = _GraphedShared(runner._eager_fn, example, runner._graph_pool)
    del example
    return g


class _GraphDispatch:
    """The kit's plain forward by batch shape: a shape's FIRST call may capture a CUDA graph,
    replayed from that first call on.
    """

    def __init__(self, runner, fz, device):
        self.runner, self.fz, self.device = runner, fz, device

    def _capture_now(self, b: int):
        r = self.runner
        fz = self.fz
        before = dict(r.counts)
        st = getattr(r, "stack", None)
        st_before = dict(st.counters) if st is not None and hasattr(st, "counters") else {}
        site_before = dict(fz.SITE_CALLS) if hasattr(fz, "SITE_CALLS") else {}
        _t = time.perf_counter()
        with torch.inference_mode():
            g = _capture_graph(r, fz, b, self.device)
        r.capture_s_by_batch[b] = time.perf_counter() - _t
        cap = {"stage1_calls": r.counts["stage1_calls"] - before["stage1_calls"]}
        r.counts["stage1_calls"] = before["stage1_calls"]
        if st_before or st is not None and hasattr(st, "counters"):
            for k, v in list(st.counters.items()):
                d = int(v) - int(st_before.get(k, 0))
                cap[f"fz_{k}"] = d
                st.counters[k] = st_before.get(k, 0)
        if hasattr(fz, "SITE_CALLS"):
            for k, v in list(fz.SITE_CALLS.items()):
                d = int(v) - int(site_before.get(k, 0))
                cap[f"site_{k}"] = d
                fz.SITE_CALLS[k] = site_before.get(k, 0)
        if "stage1" in r.levers and cap["stage1_calls"] < 1:
            raise lane.PinDrift(
                f"the CUDA graph for batch size {b} is missing the first layer's kernel (call counts: {cap})"
            )
        for k, v in cap.items():
            r.capture[k] = r.capture.get(k, 0) + int(v)
        r.capture["captures"] = r.capture.get("captures", 0) + 1
        r.graphs[b] = g
        r.graph_keys[b] = graph_head_key(r.model)
        if r.batch == b:
            r.graph = g
        r._graph_pins = graph_cache_pins(r.model)
        r._graph_pin_refs = None
        graph_pin_refs(r)
        return g

    def _graph_for(self, b: int):
        r = self.runner
        key = graph_head_key(r.model)
        g = r.graphs.get(b)
        if g is not None and r.graph_keys.get(b) == key:
            return g
        if g is not None:  # The human head changed since capture, so drop the stale graph.
            del r.graphs[b]
            r.graph_keys.pop(b, None)
            if r.graph is g:
                r.graph = None
            del g
            # Get a fresh pool once the shared pool's last graph is gone.
            if not r.graphs and torch.cuda.is_available():
                r._graph_pool = torch.cuda.graph_pool_handle()
        # Graphs for every batch size could fill GPU memory.
        if b != 1 and (len(r.graphs.keys() - {1}) >= 2 or getattr(r, "short_of_memory", False)):
            return None
        # Graphs for several models' large batches could also fill GPU memory.
        if b != 1 and b + sum(size for other in _RUNNERS for size in other.graphs if size != 1) > 16:
            return None
        if b in r.capture_refused or _NO_GRAPHS:
            return None
        try:
            g = self._capture_now(b)
            r.counts["lazy_captures"] += 1
            return g
        except (RuntimeError, MemoryError) as e:
            # Re-raise out-of-memory errors. After other errors, run this batch size eagerly.
            if is_oom(e):
                raise
            r.capture_refused[b] = (
                f"capture failed at batch size {b} ({type(e).__name__}: {str(e)[:160]}), so the same kernels "
                "run without a CUDA graph"
            )
            _print_once(f"[flashzoi-opt] WARNING: CUDA graph {r.capture_refused[b]}.")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None

    def __call__(self, xt):
        b = int(xt.shape[0])
        r = self.runner
        g = self._graph_for(b)
        if g is None:
            r.counts["eager_fused_calls"] += 1
            return r._eager_fn(xt)
        r.counts["graph_replays"] += 1
        return g(xt)

    @property
    def replays(self):
        return sum(g.replays for g in self.runner.graphs.values())

    def status(self):
        r = self.runner
        return {
            "graph_replays": self.replays,
            "graph_shapes": {str(b): list(g.x.shape) for b, g in r.graphs.items()},
            "capture_s": {str(b): round(s_, 4) for b, s_ in r.capture_s_by_batch.items()},
            "capture_refused": dict(r.capture_refused),
        }

    def __getattr__(self, name):
        gs = self.runner.graphs
        if not gs:
            raise AttributeError(name)
        return getattr(gs.get(self.runner.batch) or next(iter(gs.values())), name)


def read_numerics_class() -> dict:
    """Read torch's TF32 and autocast settings and label the combination."""
    d = {
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "autocast": bool(torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()),
        "autocast_dtype": (
            str(torch.get_autocast_gpu_dtype())
            if torch.is_autocast_enabled()
            else (str(torch.get_autocast_cpu_dtype()) if torch.is_autocast_cpu_enabled() else None)
        ),
    }
    tf32_mm = d["matmul_allow_tf32"] or d["float32_matmul_precision"] != "highest"
    if d["cudnn_allow_tf32"] and not tf32_mm:
        cls = "torch-default"
    elif not d["cudnn_allow_tf32"] and not tf32_mm:
        cls = "tf32-off"
    else:
        cls = "tf32-on"
    if d["autocast"]:
        cls += "+autocast:" + str(d["autocast_dtype"]).replace("torch.", "")
    d["class"] = cls
    d["kit_decision"] = (
        "Results match the original with PyTorch's default TF32 settings. "
        "Other settings also run, and are reported as a difference from the tested setup."
    )
    return d


# The `exact` mode expects upstream's TF32 settings: cuDNN TF32 on, matmul TF32 off and float32
# matmul precision 'highest'.
TF32_CLASS_SERVED = "torch-default"


def route_numerics(where: str) -> dict:
    """Return the TF32 settings in effect and whether they are torch's defaults.

    Other settings are reported as drift when the kit attaches, but still run.
    Graph replays keep the setting from capture, so changing it recaptures
    the graph.
    """
    d = read_numerics_class()
    d["pinned_class"] = str(d["class"]).split("+", 1)[0] == TF32_CLASS_SERVED
    d["read_at"] = where
    return d


def kit_max_batch(
    seq_len: int = lane.SEQ_LEN, stem_channels: int = lane.STEM_CHANNELS, stock_max_batch: int = lane.STOCK_MAX_BATCH
) -> int:
    """Return the largest batch size that runs without chunking.

    It is limited by int32 offsets in the stem kernel and by upstream's own maximum.
    """
    lo = seq_len // 2
    flat_bound = max(1, (2**31) // (stem_channels * lo))
    return min(flat_bound, stock_max_batch)


def assert_batch_bound_dims(model) -> dict:
    try:
        stem = int(model.conv_dna.conv_layer.out_channels)
        tower1 = int(model.res_tower[0].conv_layer.out_channels)
    except (AttributeError, IndexError, TypeError):
        return {"checked": False}
    if (stem, tower1) != (lane.STEM_CHANNELS, lane.TOWER1_CHANNELS):
        raise lane.PinDrift(
            f"conv_dna and res_tower.0 have ({stem}, {tower1}) filters, expected ({lane.STEM_CHANNELS}, "
            f"{lane.TOWER1_CHANNELS}). The kernels, which run up to {KIT_MAX_BATCH} sequences at a time, "
            "only support those sizes."
        )
    return {"checked": True, "stem_channels": stem, "tower1_channels": tower1, "max_batch": KIT_MAX_BATCH}


KIT_MAX_BATCH = kit_max_batch()


def compose_apply_line(runner) -> str:
    a = runner.apply_s
    a["class_label"] = getattr(runner, "class_label", "exact")
    paid = float(a.get("patch_s", 0.0)) + float(a.get("warmup_forward_s", 0.0)) + float(a.get("capture_s", 0.0))
    skipped = []
    if "graph" not in runner.levers:
        skipped.append("graph: not selected")
    if a.get("warmup_skipped"):
        skipped.append("warm-up forward: " + a["warmup_skipped"])
    for b, why in sorted(runner.capture_refused.items()):
        skipped.append(f"graph for batch size {b}: {why}")
    jit = a.get("jit_cache", "unknown")
    log = list(getattr(sys.modules.get(getattr(runner, "_pkg", "")), "JIT_COMPILE_LOG", []) or [])
    jit += f" | compile(): {len(log)} calls" + (f", max {max(log) * 1000:.1f} ms" if log else "")
    dc = getattr(runner, "device_class", None) or {}
    cls_word = (
        "tested"
        if dc.get("pinned", True)
        else (
            f"listed in {os.path.basename(str(dc.get('record')))}"
            if dc.get("record")
            else f"unlisted, {dc.get('unpinned')}"
        )
    )
    if dc.get("memory_note"):
        cls_word += f"; {dc['memory_note']}"
    return (
        f"[flashzoi-opt] GPU {runner.device_name} (architecture: {cls_word}) | precision: {runner.numerics['class']} "
        f"(cudnn.allow_tf32={runner.numerics['cudnn_allow_tf32']}, "
        f"matmul.allow_tf32={runner.numerics['matmul_allow_tf32']}, fp32 matmul precision "
        f"{runner.numerics['float32_matmul_precision']}) | optimizations: {', '.join(sorted(runner.levers))} | "
        f"activations: float16 | startup {paid:.2f} s = setup {float(a.get('patch_s', 0.0)):.2f} + warm-up (batch "
        f"size {a.get('warmup_batch', '-')}) {float(a.get('warmup_forward_s', 0.0)):.2f} | CUDA graphs: batch size 1 "
        f"and up to two others | output buffers: {a.get('pool_slots')} | up to {KIT_MAX_BATCH} sequences at a time, "
        f"larger batches in chunks of {KIT_MAX_BATCH} | kernels: {jit} | PyTorch settings: "
        f"{a.get('flags_at_rest', 'not checked')} | predict_tracks: {a.get('helper_route', 'not optimized')} | "
        f"skipped: {'; '.join(skipped) if skipped else 'none'}"
        + (f" | differences from the tested setup: {'; '.join(runner.drift)}" if getattr(runner, "drift", None) else "")
    )


NUMERICS_FLAGS = (
    "cudnn_allow_tf32", "matmul_allow_tf32", "float32_matmul_precision", "cudnn_benchmark", "cudnn_deterministic",
    "deterministic_algorithms", "autocast_cuda", "autocast_cpu",
)


def numerics_flags_snapshot() -> dict:
    return {
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "autocast_cuda": bool(torch.is_autocast_enabled()),
        "autocast_cpu": bool(torch.is_autocast_cpu_enabled()),
    }


def assert_no_flag_residue(at_entry: dict, when: str) -> None:
    now = numerics_flags_snapshot()
    diff = {k: (at_entry.get(k), now.get(k)) for k in NUMERICS_FLAGS if at_entry.get(k) != now.get(k)}
    if diff:
        raise lane.PinDrift(f"PyTorch's settings changed unexpectedly during {when}: {diff}")


def remove(runners, *, quiet: bool = False) -> dict:
    """Remove the kit from `runners` and restore upstream's predict_tracks."""
    import gc

    checks = {}
    for k_, r_ in enumerate(runners if isinstance(runners, (list, tuple)) else [runners]):
        checks[f"runner{k_}"] = r_.close()
    helper_line = "predict_tracks was not changed"
    st = _HELPER_STOCK.get("stock")
    if st is not None and getattr(st, "_flashzoi_kit_code_swapped", False):
        ok = unroute_documented_helper()
        same = st.__code__ is _HELPER_STOCK.get("code")
        helper_line = f"original predict_tracks restored: {ok and same}"
        checks["helper_restored"] = bool(ok and same)
    pkg = sys.modules.get(__name__.rsplit(".", 1)[0])
    try:
        from flashzoi_engines.flashzoi import predict_tracks_fast as PF

        pools = getattr(PF, "_RESULT_POOLS", None)
        if isinstance(pools, dict):
            pools.clear()
        checks["result_pools_released"] = True
    except Exception:  # noqa: BLE001
        checks["result_pools_released"] = "n/a (predict_tracks_fast not imported)"
    if pkg is not None:
        checks["jit_hook_detached"] = pkg._unhook_triton_compile() if hasattr(pkg, "_unhook_triton_compile") else "n/a"
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    fails = [
        f"{k_}: {v_}" for k_, v_ in checks.items() if v_ is False or (isinstance(v_, str) and v_.startswith("FAIL"))
    ] + [
        f"{k_}.{kk}: {vv}"
        for k_, v_ in checks.items()
        if isinstance(v_, dict)
        for kk, vv in v_.items()
        if vv is False or (isinstance(vv, str) and vv.startswith("FAIL"))
    ]
    line = (
        "removed: "
        + ", ".join(
            f"{k_} "
            f"{'ok' if not isinstance(v_, dict) else ('ok' if not [kk for kk, vv in v_.items() if vv is False or (isinstance(vv, str) and vv.startswith('FAIL'))] else 'FAIL')}"
            for k_, v_ in checks.items()
        )
        + f"; {helper_line}"
        + (("; FAIL: " + " | ".join(fails)) if fails else "; all optimizations removed")
    )
    if not quiet and (fails or _verbose()):
        print(line, flush=True)
    return {"line": line, "checks": checks, "fail": bool(fails)}
