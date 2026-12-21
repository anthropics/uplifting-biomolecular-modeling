"""Run a diffusion rollout and confidence head one chunk of samples at a time.

By default, outputs move to the host after each chunk to bound device memory, and each sample gets
the same noise as in a batched run. Results then match if the model's kernels are batch-invariant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from .ckpt import DRAW_ORDERS, StockOrderDraws, sample_chunks
from .ckpt import run_chunks as run_chunks_stock_order
from .primitives import MemLeverRefused
from .registry import Applied, Ctx, Refusal, refuse, register

__all__ = [
    "LEVER", "REFUSE_CHUNK", "REFUSE_CROSS_SAMPLE", "REFUSE_IDENTICAL", "SampleLoopRefused", "SamplePlan",
    "SampleLoopOut", "plan", "run", "take", "run_applied", "HOOKS", "SETTINGS",
]

LEVER = "sample_loop"
REFUSE_CHUNK = "chunk_gt_samples"
REFUSE_CROSS_SAMPLE = "needs_cross_sample"
REFUSE_IDENTICAL = "identical_chunks"
HOOKS = ("n_samples", "rollout", "confidence", "device", "sample_dim")
SETTINGS = ("chunk", "draw_order")


class SampleLoopRefused(MemLeverRefused):
    def __init__(self, reason: str):
        super().__init__(LEVER, reason)


def _torch():
    import torch  # noqa: PLC0415

    return torch


@dataclass
class SamplePlan:
    n_samples: int
    chunk: int
    chunks: List[slice]
    source: str
    draw_order: str = "stock"

    @property
    def passes(self) -> int:
        return len(self.chunks)


def plan(
    n_samples: int,
    chunk: Optional[int] = None,
    *,
    default_chunk: int = 1,
    needs_cross_sample: Optional[str] = None,
    draw_order: str = "stock",
) -> SamplePlan:
    """Return the chunk plan, or raise `SampleLoopRefused` on invalid input."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise SampleLoopRefused(f"n_samples must be an int >= 1 (got {n_samples!r})")
    if needs_cross_sample:
        raise SampleLoopRefused(
            f"{REFUSE_CROSS_SAMPLE}: the confidence head of this model needs the cross-sample statistic "
            f"{needs_cross_sample!r}, so its samples cannot be scored one chunk at a time"
        )
    if draw_order not in DRAW_ORDERS:
        raise SampleLoopRefused(f"draw_order must be one of {DRAW_ORDERS} (got {draw_order!r})")
    if chunk is None:
        k, source = int(default_chunk), "default"
    else:
        if isinstance(chunk, bool) or not isinstance(chunk, int):
            raise SampleLoopRefused(f"chunk must be an int (got {chunk!r})")
        k, source = int(chunk), "given"
    if k < 1:
        raise SampleLoopRefused(f"chunk must be >= 1 (got {k})")
    if k > n_samples:
        raise SampleLoopRefused(f"{REFUSE_CHUNK}: chunk={k} must not exceed the number of samples ({n_samples})")
    if k == n_samples:
        source = "one_pass"
    return SamplePlan(
        n_samples=int(n_samples), chunk=k, chunks=sample_chunks(n_samples, k), source=source, draw_order=draw_order
    )


def take(t, chunk: slice, dim: int):
    """Return the samples in `chunk` from `t` along `dim`."""
    return t.narrow(dim, chunk.start, chunk.stop - chunk.start)


@dataclass
class SampleLoopOut:
    """Assembled outputs of the sample loop, with peak device memory recorded after each chunk."""

    value: Any
    plan: SamplePlan
    peaks: List[Optional[int]] = field(default_factory=list)
    record: dict = field(default_factory=dict)
    host: str = "device"
    peaks_kind: str = "running"

    def fields(self) -> dict:
        gb = [None if p is None else round(p / 1e9, 2) for p in self.peaks]
        known = [p for p in self.peaks if p is not None]
        return {
            "samples": self.plan.n_samples,
            "sample_chunk": self.plan.chunk,
            "sample_chunk_source": self.plan.source,
            "sample_passes": self.plan.passes,
            "draw_order": self.plan.draw_order,
            "sample_host": self.host,
            "sample_peak_gb": (round(max(known) / 1e9, 2) if known else None),
            "sample_peaks_gb": gb,
            "sample_peaks": self.peaks_kind,
        }


def _fingerprint(x):
    """Return a cheap fingerprint of a chunk's rollout output to detect duplicates."""
    torch = _torch()
    leaf = x
    while not isinstance(leaf, torch.Tensor):
        if isinstance(leaf, dict) and leaf:
            leaf = next(iter(leaf.values()))
        elif isinstance(leaf, (list, tuple)) and leaf:
            leaf = leaf[0]
        else:
            return None
    flat = leaf.detach().reshape(-1)
    head = flat[:4096].to("cpu")
    return (
        tuple(leaf.shape),
        str(leaf.dtype),
        head.numpy().tobytes() if head.dtype != torch.bfloat16 else head.float().numpy().tobytes(),
        float(flat.double().sum().item()),
    )


def run(
    plan_: SamplePlan,
    rollout: Callable[[slice, StockOrderDraws], Any],
    confidence: Optional[Callable[[Any, slice], Any]] = None,
    *,
    generator=None,
    device=None,
    sample_dim: int = 1,
    host: bool = True,
    pool=None,
    peak_device=None,
    reset_peaks: bool = False,
    guard_identical: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> SampleLoopOut:
    """Run the rollout and confidence head chunk by chunk and assemble the outputs.

    With the default `draw_order`, `rollout` must draw full-batch noise using
    `draws.draw(fn, chunk)`. Set `generator` or `device` to match the RNG that `rollout` uses.
    """
    torch = _torch()
    peaks: List[Optional[int]] = []
    prints: list = []
    pdev = (
        peak_device
        if peak_device is not None
        else (device if (device is not None and str(device).startswith("cuda")) else None)
    )
    stats_all = {"pinned": 0, "unpinned": 0}

    def body(chunk: slice, draws: StockOrderDraws):
        if pdev is not None and torch.cuda.is_available() and reset_peaks:
            torch.cuda.synchronize(pdev)
            torch.cuda.reset_peak_memory_stats(pdev)
        x = rollout(chunk, draws)
        if guard_identical:
            prints.append(_fingerprint(x))
        y = confidence(x, chunk) if confidence is not None else x
        del x
        if host:
            from ..host.outputs import to_host  # noqa: PLC0415

            st: dict = {}
            y_host = to_host(y, pool=pool, stats=st)
            stats_all["pinned"] += int(st.get("pinned", 0))
            stats_all["unpinned"] += int(st.get("unpinned", 0))
            del y
            y = y_host
        if pdev is not None and torch.cuda.is_available():
            torch.cuda.synchronize(pdev)
            peaks.append(int(torch.cuda.max_memory_allocated(pdev)))
        else:
            peaks.append(None)
        if log is not None:
            pk = peaks[-1]
            log(
                f"[{LEVER}] samples {chunk.start}:{chunk.stop} of {plan_.n_samples} done"
                + (f"; chunk peak {pk / 1e9:.2f} GB" if pk is not None else "")
            )
        return y

    record: dict = {}
    value = run_chunks_stock_order(
        plan_.n_samples,
        plan_.chunk,
        body,
        generator=generator,
        device=device,
        draw_order=plan_.draw_order,
        sample_dim=int(sample_dim),
        record=record,
    )
    if guard_identical and len(prints) > 1:
        seen = {}
        for i, fp in enumerate(prints):
            if fp is None:
                continue
            if fp in seen:
                a, b = plan_.chunks[seen[fp]], plan_.chunks[i]
                raise SampleLoopRefused(
                    f"{REFUSE_IDENTICAL}: samples {a.start}:{a.stop} and {b.start}:{b.stop} produced "
                    "identical outputs, so the sampling code makes chunk-shaped random draws or does not use "
                    "the generator passed to run(). Pass every batch-shaped random draw through "
                    "draws.draw(<all-samples draw>, chunk)"
                )
            seen[fp] = i
    host_word = (
        "device"
        if not host
        else (
            "pinned"
            if stats_all["pinned"] and not stats_all["unpinned"]
            else ("pageable" if stats_all["unpinned"] or stats_all["pinned"] == 0 else "pinned")
        )
    )
    return SampleLoopOut(
        value=value,
        plan=plan_,
        peaks=peaks,
        record=record,
        host=host_word,
        peaks_kind=("per_chunk" if reset_peaks else "running"),
    )


def _applies(ctx: Ctx) -> Optional[Refusal]:
    h = ctx.require(LEVER, "n_samples", "rollout")
    n = h["n_samples"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return refuse(LEVER, "hooks.n_samples", f"n_samples must be an int >= 1 (got {n!r})")
    if not callable(h["rollout"]):
        return refuse(LEVER, "hooks.rollout", "rollout must be a callable rollout(chunk, draws)")
    conf = ctx.hook(LEVER, "confidence")
    if conf is not None and not callable(conf):
        return refuse(LEVER, "hooks.confidence", "confidence must be a callable confidence(x, chunk) or None")
    chunk = ctx.setting(LEVER, "chunk", None, cast=int)
    order = ctx.setting(LEVER, "draw_order", "stock")
    try:
        plan(int(n), chunk, needs_cross_sample=ctx.hook(LEVER, "needs_cross_sample"), draw_order=order)
    except SampleLoopRefused as e:
        return refuse(LEVER, "plan", e.reason)
    return None


@register(
    LEVER,
    family="chunk",
    exact="measured",
    exact_reason=(
        "sampling and the confidence head run on `chunk` samples per pass with each sample's noise unchanged "
        "(draw_order=stock), so results match the batched run where the model's kernels are batch-invariant"
    ),
    applies=_applies,
    description=(
        "diffusion sampling and confidence head run one sample chunk at a time, with outputs assembled on the host"
    ),
    preconditions=("hooks.n_samples", "hooks.rollout", "hooks.confidence", "chunk", "draw_order", "plan"),
    settings=SETTINGS,
)
def sample_loop(ctx: Ctx) -> Applied:
    n = int(ctx.hook(LEVER, "n_samples"))
    chunk = ctx.setting(LEVER, "chunk", None, cast=int)
    order = ctx.setting(LEVER, "draw_order", "stock")
    p = plan(n, chunk, draw_order=order)
    return Applied(
        lever=LEVER,
        exact="measured",
        exact_reason=(
            f"draw_order={order}: per-sample noise matches the original, but results may differ where the model's "
            f"kernels depend on batch size ({p.chunk} of {n} samples per pass)"
        ),
        settings={"chunk": p.chunk, "chunk_source": p.source, "draw_order": order, "passes": p.passes},
        sites=("hooks.rollout",) + (("hooks.confidence",) if ctx.hook(LEVER, "confidence") is not None else ()),
    )


def run_applied(ctx: Ctx, **kw) -> SampleLoopOut:
    """Run the sample loop in chunks if the optimization is applied, otherwise in one pass."""
    rec = getattr(ctx, "record", None)
    applied = None
    if rec is not None:
        for a in rec.applied:
            if a.lever == LEVER:
                applied = a
    n = int(ctx.hook(LEVER, "n_samples"))
    if applied is None:
        p = plan(n, n)
    else:
        p = plan(n, int(applied.settings["chunk"]), draw_order=str(applied.settings["draw_order"]))
    kw.setdefault("device", ctx.hook(LEVER, "device"))
    kw.setdefault("sample_dim", int(ctx.hook(LEVER, "sample_dim", 1)))
    out = run(p, ctx.hook(LEVER, "rollout"), ctx.hook(LEVER, "confidence"), **kw)
    if rec is not None:
        rec.mark(LEVER, detail=f"n={n} chunk={p.chunk} passes={p.passes} draw_order={p.draw_order}")
        if applied is not None:
            applied.settings["last_pass"] = out.fields()
    return out
