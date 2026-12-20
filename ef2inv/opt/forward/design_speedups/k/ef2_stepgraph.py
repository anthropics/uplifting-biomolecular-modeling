"""CUDA-graph replay of the folding trunk's forward and backward passes.

The backward graph is captured WITHOUT `retain_graph` (the make_graphed_callables recipe), as
torch.compile'd blocks require.
"""

from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

__all__ = ["GraphedGradSegment", "SegmentPool", "enable", "disable", "stats", "pool_bytes", "LEVER"]

LEVER = "trunk_graphs_v2"
_REMOVED = "removed"  # A pool's `disabled_reason` after disable().


def _sig(tensors: Sequence[Optional[Tensor]], autocast_dtype) -> tuple:
    return tuple((None if t is None else (tuple(t.shape), t.dtype, t.device.index)) for t in tensors) + (
        autocast_dtype,
    )


class GraphedGradSegment:
    """Capture `fn` as forward and backward CUDA graphs at fixed shapes.

    Returned tensors are static buffers that the next replay overwrites.
    """

    def __init__(
        self,
        fn: Callable[..., Tensor],
        example_inputs: Sequence[Optional[Tensor]],
        *,
        grad_idx: Sequence[int] = (0,),
        autocast_dtype=torch.bfloat16,
        n_warmup: int = 2,
        capture_error_mode: str = "thread_local",
    ):
        import time

        t0 = time.perf_counter()
        dev = next(t.device for t in example_inputs if t is not None)
        if dev.type != "cuda":
            raise ValueError("GraphedGradSegment needs CUDA tensors")
        self.fn, self.grad_idx, self.autocast_dtype = fn, tuple(grad_idx), autocast_dtype
        self.static_in: List[Optional[Tensor]] = [None if t is None else t.detach().clone() for t in example_inputs]
        for i in self.grad_idx:
            self.static_in[i].requires_grad_(True)
        self.sig = _sig(example_inputs, autocast_dtype)
        wrt = [self.static_in[i] for i in self.grad_idx]

        def run_fwd() -> Tensor:
            with torch.enable_grad(), torch.amp.autocast(
                "cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                return fn(*self.static_in)

        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(max(1, n_warmup)):
                out = run_fwd()
                torch.autograd.grad((out,), wrt, (torch.ones_like(out),))
                del out
        torch.cuda.current_stream(dev).wait_stream(side)
        torch.cuda.synchronize(dev)
        # Segments must not share a memory pool, or interleaved replays would corrupt activations.
        self.pool = torch.cuda.graph_pool_handle()
        self.g_fwd, self.g_bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        m0 = torch.cuda.memory_reserved(dev)
        # The `thread_local` error mode lets other threads allocate without aborting capture.
        with torch.cuda.graph(self.g_fwd, pool=self.pool, capture_error_mode=capture_error_mode):
            self.static_out = run_fwd()
        self.static_gout = torch.zeros_like(self.static_out)
        with torch.cuda.graph(self.g_bwd, pool=self.pool, capture_error_mode=capture_error_mode):
            self.static_grads: Tuple[Tensor, ...] = tuple(
                torch.autograd.grad((self.static_out,), wrt, (self.static_gout,), retain_graph=False)
            )
        torch.cuda.synchronize(dev)
        self.pool_bytes = _pool_bytes(self.pool)
        if not self.pool_bytes:
            self.pool_bytes = max(0, torch.cuda.memory_reserved(dev) - m0)
        self.capture_s = time.perf_counter() - t0

    def load(self, inputs: Sequence[Optional[Tensor]]) -> None:
        with torch.no_grad():
            for buf, t in zip(self.static_in, inputs):
                if buf is not None and t is not None and buf.data_ptr() != t.data_ptr():
                    buf.copy_(t)

    def forward(self) -> Tensor:
        self.g_fwd.replay()
        return self.static_out

    def backward(self, grad_out: Tensor) -> Tuple[Tensor, ...]:
        if grad_out.data_ptr() != self.static_gout.data_ptr():
            self.static_gout.copy_(grad_out)
        self.g_bwd.replay()
        return self.static_grads


def _pool_bytes(pool_id) -> int:
    """Return the bytes held by private pool `pool_id`, or 0 if unknown."""
    try:
        want = tuple(pool_id)
        return int(
            sum(
                seg.get("total_size", 0)
                for seg in torch.cuda.memory_snapshot()
                if tuple(seg.get("segment_pool_id", ())) == want
            )
        )
    except Exception:  # noqa: BLE001
        return 0


class _SegmentFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, seg: GraphedGradSegment, pool: "SegmentPool", *inputs):
        seg.load(inputs)
        out = seg.forward()
        ctx.seg, ctx.pool, ctx.n_in = seg, pool, len(inputs)
        ctx.pass_id = seg.pending = object()
        ctx.save_for_backward(*inputs)
        pool.stats["replays_fwd"] += 1
        return out.clone() if pool.clone_outputs else out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        seg, pool = ctx.seg, ctx.pool
        if pool.disabled_reason == _REMOVED:
            raise RuntimeError("ef2_stepgraph: call backward before changing the model or starting another design")
        # If another pass has overwritten the slot's activations, compute this pass's again.
        if seg.pending is not ctx.pass_id:
            seg.load(ctx.saved_tensors)
            seg.forward()
        seg.pending = None
        grads = seg.backward(grad_out.contiguous())
        pool.stats["replays_bwd"] += 1
        out = [None] * ctx.n_in
        for i, g in zip(seg.grad_idx, grads):
            out[i] = g.clone() if pool.clone_outputs else g
        return (None, None, *out)


class SegmentPool:
    """Cache one `GraphedGradSegment` per call of `fn` within a step.

    A segment is recaptured when input shapes, dtypes, device or autocast dtype change. Call
    `begin_step()` once per step.
    """

    def __init__(
        self,
        fn: Callable[..., Tensor],
        n_slots: int,
        *,
        grad_idx: Sequence[int] = (0,),
        n_warmup: int = 2,
        clone_outputs: bool = True,
        capture_error_mode: str = "thread_local",
        name: str = "trunk",
    ):
        self.fn, self.n_slots, self.grad_idx, self.n_warmup, self.clone_outputs, self.name = (
            fn,
            int(n_slots),
            tuple(grad_idx),
            n_warmup,
            clone_outputs,
            name,
        )
        self.capture_error_mode = capture_error_mode
        self.slots: List[Optional[GraphedGradSegment]] = [None] * self.n_slots
        self.cursor = 0
        self.stats = {
            "captures": 0,
            "recaptures": 0,
            "replays_fwd": 0,
            "replays_bwd": 0,
            "eager": 0,
            "steps": 0,
            "capture_s": 0.0,
        }
        self.disabled_reason: Optional[str] = None

    def begin_step(self) -> None:
        self.cursor = 0
        self.stats["steps"] += 1

    def release(self) -> None:
        self.slots = [None] * self.n_slots
        import gc

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def pool_bytes(self) -> int:
        return sum(s.pool_bytes for s in self.slots if s is not None)

    def __call__(self, *inputs: Optional[Tensor]) -> Tensor:
        if self.cursor >= self.n_slots:
            raise RuntimeError(
                f"ef2_stepgraph {self.name}: pass {self.cursor + 1} in one step but n_slots={self.n_slots} "
                f"(install with n_slots = trunk passes per step, and call begin_step() once per step)"
            )
        amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        sig = _sig(inputs, amp)
        i = self.cursor
        self.cursor += 1
        seg = self.slots[i]
        if seg is None or seg.sig != sig:
            self.stats["recaptures" if seg is not None else "captures"] += 1
            self.slots[i] = None
            del seg
            seg = GraphedGradSegment(
                self.fn,
                inputs,
                grad_idx=self.grad_idx,
                autocast_dtype=amp,
                n_warmup=self.n_warmup,
                capture_error_mode=self.capture_error_mode,
            )
            self.slots[i] = seg
            self.stats["capture_s"] = round(self.stats["capture_s"] + seg.capture_s, 3)
        return _SegmentFn.apply(seg, self, *inputs)


def _trunk_of(model) -> torch.nn.Module:
    t = getattr(model, "folding_trunk", None)
    if t is None:
        raise ValueError("ef2_stepgraph.enable: model has no .folding_trunk")
    return t


def enable(
    model, n_slots: int = 2, *, n_warmup: int = 2, clone_outputs: bool = True, capture_error_mode: str = "thread_local"
) -> SegmentPool:
    """Replay `model.folding_trunk` from CUDA graphs when grad is enabled.

    `n_slots` must be at least the number of trunk calls per model forward. Apply kernel and
    checkpoint patches first, since the graphs capture them. With `clone_outputs=False`, later
    replays overwrite returned outputs and grads.
    """
    trunk = _trunk_of(model)
    st = getattr(model, "_sg", None)
    if st is not None:
        if vars(trunk).get("forward") is st["wrapper"]:
            return st["pool"]
        disable(model)
    inner = trunk.forward

    def trunk_pass(pair: Tensor, mask: Optional[Tensor]) -> Tensor:
        # Graphs would read freed autocast copies of weights that aren't frozen.
        if any(p.requires_grad for p in trunk.parameters()):
            raise RuntimeError("the trunk's weights must be frozen")
        return inner(pair, pair_attention_mask=mask)

    pool = SegmentPool(
        trunk_pass,
        n_slots,
        grad_idx=(0,),
        n_warmup=n_warmup,
        clone_outputs=clone_outputs,
        capture_error_mode=capture_error_mode,
        name=f"trunk[{type(model).__name__}]",
    )

    def graphed_forward(pair: Tensor, pair_attention_mask: Optional[Tensor] = None) -> Tensor:
        if (
            pool.disabled_reason is None
            and torch.is_grad_enabled()
            and pair.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                return pool(pair, pair_attention_mask)
            except Exception as e:  # noqa: BLE001  # On capture failure, warn once and run eagerly from then on.
                pool.disabled_reason = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
                pool.release()
                warnings.warn(
                    f'ef2_stepgraph {pool.name}: CUDA graph capture failed, so the trunk runs without graphs from now '
                    f'on: {pool.disabled_reason}',
                    RuntimeWarning,  # The original code hides every UserWarning.
                )
        pool.stats["eager"] += 1
        return inner(pair, pair_attention_mask=pair_attention_mask)

    handle = model.register_forward_pre_hook(lambda m, a: pool.begin_step())
    had_instance_forward = "forward" in vars(trunk)
    trunk.forward = graphed_forward
    model._sg = {
        "pool": pool,
        "inner": inner,
        "hook": handle,
        "had_instance_forward": had_instance_forward,
        "wrapper": graphed_forward,
    }
    return pool


def disable(model) -> None:
    st = getattr(model, "_sg", None)
    if st is None:
        return
    trunk = _trunk_of(model)
    st["hook"].remove()
    if vars(trunk).get("forward") is st["wrapper"]:
        if st["had_instance_forward"]:
            trunk.forward = st["inner"]
        else:
            del trunk.forward
    st["pool"].disabled_reason = _REMOVED
    st["pool"].release()
    del model._sg


def stats(model) -> Optional[dict]:
    st = getattr(model, "_sg", None)
    if st is None:
        return None
    p = st["pool"]
    return dict(
        p.stats,
        slots=sum(s is not None for s in p.slots),
        n_slots=p.n_slots,
        disabled_reason=p.disabled_reason,
        pool_bytes=p.pool_bytes(),
        active=vars(_trunk_of(model)).get("forward") is st["wrapper"],
    )


def pool_bytes(model) -> int:
    st = getattr(model, "_sg", None)
    return 0 if st is None else st["pool"].pool_bytes()
