"""Compute a range of rows of a random CUDA tensor `[1, L, L, C]`.

Covers `nn.init.trunc_normal_` and fused `F.dropout`. For `trunc_normal_`, only torch's `normal_`
rejection sampler (acceptance mass above 0.3) is reproduced, not the inverse-CDF form. The output is
bit-identical to the whole-tensor call, and the generator ends where that call leaves it. Every rank
must start with the same generator state. The launch geometry repeats PyTorch's
(`aten/src/ATen/native/cuda/DistributionTemplates.h`, `CUDAGeneratorImpl.cpp`, `TensorIterator.cpp`,
`torch/nn/init.py`, `native/cuda/Dropout.cu`).

`Tensor.normal_` on a contiguous CUDA tensor runs `distribution_nullary_kernel`. Each block has 256
threads, and `unroll` is 4 for fp32:

    grid = min(ceil(N / 256), multiProcessorCount * (maxThreadsPerMultiProcessor // 256))
    counter_offset = ((N - 1) // (256 * grid * unroll) + 1) * 4

The generator advances by `counter_offset` before the check for 32-bit indexing. A 1-D iterator that
fails the check is split recursively at `floor(n / 2)`. The pieces launch in address order, each
with its own `philox_cuda_state` and grid. The whole-tensor state is then unused, but its increment
still counts. `launch_plan` computes exactly these launches.

Nothing is emulated. PyTorch's own kernels run with the same launch geometry and generator offset as
in the whole-tensor call, and the requested rows are copied out.

Inside one launch the value at linear index `i` is a pure function of (seed, philox offset, grid, i)
(`curand_init(seed, idx, offset)` + `curand_normal4`).

`F.dropout(x, p, training=True)` on a contiguous fp32 CUDA tensor with `N % 4 == 0` runs the fused
`native_dropout` kernel (`fused_dropout_kernel_vec<VEC=4>`). It has the same block size and grid
formula, with one Philox state and no 32-bit splitting. The k-th `curand_uniform4` of thread `idx`
covers four elements starting at `idx * 4 + k * period`, where `period` is `4 * 256 * grid`. Once
the grid is saturated (`N >= (grid_max - 1) * 256 + 1`), this mapping is independent of the launch
size. Running `native_dropout` on flat elements `[F0, F0 + n)` then reproduces the output and mask
bit for bit, if `F0` is a multiple of `period` and the generator offset is
`base + 4 * (F0 / period)`. The whole-tensor call advances the generator by `counter_offset(N)`.
"""

from __future__ import annotations

import inspect
import math
from typing import Dict, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch

__all__ = [
    "LaunchPlan", "launch_plan", "stock_round_increment", "draw_normal_flat", "trunc_normal_algorithm",
    "trunc_normal_rows", "agree_rounds", "finish_generator", "trunc_normal_shard", "cuda_default_generator",
    "get_offset", "set_offset", "DropoutPlan", "dropout_plan", "dropout_rows", "selfcheck", "INT32_MAX", "BLOCK_SIZE",
]

LEVER = "rowpair.rng"
INT32_MAX = 2**31 - 1
BLOCK_SIZE = 256  # Matches `block_size_bound` of the distribution kernels.
CURAND4_ENGINE_CALLS = 4  # generator offsets consumed per curand_*4 call
UNROLL_FP32 = 4


def _refuse(msg: str) -> RowpairRefused:
    return RowpairRefused(msg, LEVER)


def cuda_default_generator(device):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise _refuse(
            f"cuda_default_generator: device {dev} is not a CUDA device (CPU generators have no Philox offset)"
        )
    torch.cuda.init()  # Default generators do not exist before CUDA's lazy init.
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.default_generators[idx]


def get_offset(gen) -> int:
    try:
        if hasattr(gen, "get_offset"):
            return int(gen.get_offset())
        st = gen.get_state()
        return int(st[8:16].clone().view(torch.int64).item())
    except RuntimeError as exc:
        raise _refuse(f"get_offset: {exc} (a CUDA generator is required)") from None


def set_offset(gen, offset: int) -> None:
    """Set the Philox offset of a CUDA generator to a non-negative multiple of 4."""
    offset = int(offset)
    if offset < 0 or offset % 4:
        raise _refuse(f"set_offset: offset {offset} must be a non-negative multiple of 4")
    try:
        if hasattr(gen, "set_offset"):
            gen.set_offset(offset)
            return
        st = gen.get_state().clone()
        st[8:16] = torch.tensor([offset], dtype=torch.int64).view(torch.uint8)
        gen.set_state(st)
    except RuntimeError as exc:
        raise _refuse(f"set_offset: {exc} (a CUDA generator is required)") from None


_PROPS_CACHE: Dict[tuple, Tuple[int, int]] = {}


def _mp_props(device) -> Tuple[int, int]:
    """Return the GPU's SM count and maximum threads per SM."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise _refuse(f"launch geometry: device {dev} is not CUDA")
    key = (dev.type, dev.index if dev.index is not None else torch.cuda.current_device())
    if key not in _PROPS_CACHE:
        p = torch.cuda.get_device_properties(dev)
        mtp = getattr(p, "max_threads_per_multi_processor", None)
        if mtp is None:
            raise _refuse(
                "torch.cuda.get_device_properties is missing max_threads_per_multi_processor, which is required "
                "to compute the kernel grid"
            )
        _PROPS_CACHE[key] = (int(p.multi_processor_count), int(mtp))
    return _PROPS_CACHE[key]


def _grid(numel: int, sm: int, mtp: int) -> int:
    return min((int(numel) + BLOCK_SIZE - 1) // BLOCK_SIZE, int(sm) * (int(mtp) // BLOCK_SIZE))


def _counter_offset(numel: int, sm: int, mtp: int, unroll: int = UNROLL_FP32) -> int:
    g = _grid(numel, sm, mtp)
    return ((int(numel) - 1) // (BLOCK_SIZE * g * int(unroll)) + 1) * CURAND4_ENGINE_CALLS


def _fits_32bit(n: int, itemsize: int) -> bool:
    """Match `TensorIteratorBase::can_use_32bit_indexing` for a 1-D single-operand iterator."""
    return int(n) <= INT32_MAX and (1 + (int(n) - 1) * int(itemsize)) <= INT32_MAX


def _split_until_32bit(numel: int, itemsize: int) -> list:
    """Split `[0, numel)` as torch does until each piece fits 32-bit indexing."""
    vec: list = [[0, int(numel)], None]

    def advance():
        vec.pop()
        while vec and not _fits_32bit(vec[-1][1], itemsize):
            s, n = vec[-1]
            copy = n // 2
            this = n - copy
            vec[-1] = [s + copy, this]
            vec.append([s, copy])

    advance()
    out = []
    while vec:
        out.append((vec[-1][0], vec[-1][1]))
        advance()
    return out


class LaunchPlan(object):
    """Kernel launches of one `normal_` or `uniform_` call.

    Each launch is `(start, numel, relative Philox offset)`.
    """

    __slots__ = ("numel", "itemsize", "launches", "round_increment", "sm_count", "max_threads_per_sm")

    def __init__(
        self, numel: int, itemsize: int, launches: tuple, round_increment: int, sm_count: int, max_threads_per_sm: int
    ):
        self.numel, self.itemsize, self.launches = int(numel), int(itemsize), tuple(launches)
        self.round_increment, self.sm_count, self.max_threads_per_sm = (
            int(round_increment),
            int(sm_count),
            int(max_threads_per_sm),
        )

    def describe(self) -> str:
        ns = [l[1] for l in self.launches[:4]]
        return (
            f"LaunchPlan(numel={self.numel}, launches={len(self.launches)} x "
            f"n={ns}{'...' if len(self.launches) > 4 else ''}, round_increment={self.round_increment}, "
            f"sm={self.sm_count}, mtp={self.max_threads_per_sm})"
        )


def _launch_plan_for(numel: int, itemsize: int, sm: int, mtp: int) -> LaunchPlan:
    unroll = 4 if int(itemsize) <= 4 else 2
    first = _counter_offset(numel, sm, mtp, unroll)
    if _fits_32bit(numel, itemsize):
        return LaunchPlan(numel, itemsize, ((0, int(numel), 0),), first, sm, mtp)
    launches = []
    rel = first  # torch advances the offset for the whole tensor before splitting it.
    for s, n in _split_until_32bit(numel, itemsize):
        launches.append((s, n, rel))
        rel += _counter_offset(n, sm, mtp, unroll)
    return LaunchPlan(numel, itemsize, tuple(launches), rel, sm, mtp)


def launch_plan(numel: int, device, itemsize: int = 4) -> LaunchPlan:
    """Return the launch plan of one `normal_` or `uniform_` on a contiguous CUDA tensor."""
    sm, mtp = _mp_props(device)
    return _launch_plan_for(int(numel), int(itemsize), sm, mtp)


def stock_round_increment(numel: int, device, itemsize: int = 4) -> int:
    return launch_plan(numel, device, itemsize).round_increment


def draw_normal_flat(
    plan: LaunchPlan, f0: int, f1: int, *, round_base_offset: int, mean: float, std: float, gen, device, out=None
):
    """Return flat elements `[f0, f1)` of one whole-tensor `normal_` draw at a given offset.

    The generator is left at an unspecified offset.
    """
    f0, f1 = int(f0), int(f1)
    if not (0 <= f0 < f1 <= plan.numel):
        raise _refuse(f"draw_normal_flat: [{f0}, {f1}) outside [0, {plan.numel})")
    if out is None:
        out = torch.empty(f1 - f0, dtype=torch.float32, device=device)
    for s, n, rel in plan.launches:
        a = max(f0, s)
        b = min(f1, s + n)
        if a >= b:
            continue
        set_offset(gen, int(round_base_offset) + rel)
        buf = torch.empty(n, dtype=torch.float32, device=device)
        buf.normal_(mean, std, generator=gen)  # Draw all `n` elements so the grid and offsets match upstream.
        out[a - f0 : b - f0].copy_(buf[a - s : b - s])
        del buf
    return out


_TN_ALGO: Optional[str] = None


def trunc_normal_algorithm() -> str:
    """Return the algorithm that the installed `nn.init.trunc_normal_` uses."""
    global _TN_ALGO
    if _TN_ALGO is None:
        try:
            src = inspect.getsource(torch.nn.init._no_grad_trunc_normal_)
        except (OSError, TypeError, AttributeError):
            src = ""
        if "erfinv_" in src:
            _TN_ALGO = "inverse_cdf"
        elif ".normal_(" in src and "torch.where(" in src and "mask.any()" in src:
            _TN_ALGO = "rejection"
        else:
            _TN_ALGO = "unknown"
    return _TN_ALGO


def _norm_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def trunc_normal_rows(
    L: int,
    C: int,
    g0: int,
    g1: int,
    *,
    std: float,
    mean: float = 0.0,
    a: Optional[float] = None,
    b: Optional[float] = None,
    device="cuda",
    generator=None,
    base_offset: Optional[int] = None,
    out_dtype=None,
    elems_budget: int = 1 << 28,
    B: int = 1,
):
    """Return rows `[g0, g1)` of `trunc_normal_` on `[1, L, L, C]`, bit-identical to upstream.

    To leave the generator where upstream does, pass `info["rounds"]` to :func:`agree_rounds`, then
    call :func:`finish_generator`.
    """
    if int(B) != 1:
        raise _refuse("trunc_normal_rows: only a leading batch size of 1 is supported")
    algo = trunc_normal_algorithm()
    if algo != "rejection":
        raise _refuse(
            f"trunc_normal_rows: torch {torch.__version__} implements nn.init.trunc_normal_ with the {algo!r} method. "
            "Only the rejection method is supported"
        )
    a = -2.0 if a is None else float(a)
    b = 2.0 if b is None else float(b)
    std, mean = float(std), float(mean)
    p = _norm_cdf((b - mean) / std) - _norm_cdf((a - mean) / std)
    if not (p > 0.3):
        raise _refuse(f"trunc_normal_rows: acceptance mass p={p:.4f} <= 0.3 is not supported")
    device = torch.device(device)
    gen = generator if generator is not None else cuda_default_generator(device)
    lo = torch.tensor(a, dtype=torch.float32).item()  # Round the bounds to fp32, as `trunc_normal_` does.
    hi = torch.tensor(b, dtype=torch.float32).item()
    L, C, g0, g1 = int(L), int(C), int(g0), int(g1)
    if not (0 <= g0 < g1 <= L):
        raise _refuse(f"trunc_normal_rows: rows [{g0}, {g1}) outside [0, {L})")
    N = L * L * C
    plan = launch_plan(N, device, 4)
    base = get_offset(gen) if base_offset is None else int(base_offset)
    out_dtype = torch.float32 if out_dtype is None else out_dtype
    R = g1 - g0
    out = torch.empty((1, R, L, C), dtype=out_dtype, device=device)
    row_elems = L * C
    rows_per = max(1, min(R, int(elems_budget) // row_elems))
    max_rounds = 0
    n_super = 0
    for s in range(g0, g1, rows_per):
        e = min(s + rows_per, g1)
        f0, f1 = s * row_elems, e * row_elems
        res = draw_normal_flat(plan, f0, f1, round_base_offset=base, mean=mean, std=std, gen=gen, device=device)
        r = 0
        while True:
            # Resample using trunc_normal_'s own statements to keep results bit-identical.
            mask = (res < lo) | (res > hi)
            if not bool(mask.any()):
                break
            r += 1
            cand = draw_normal_flat(
                plan,
                f0,
                f1,
                round_base_offset=base + r * plan.round_increment,
                mean=mean,
                std=std,
                gen=gen,
                device=device,
            )
            res = torch.where(mask, cand, res)
            del cand
        del mask
        max_rounds = max(max_rounds, r)
        blk = res.view(1, e - s, L, C)
        out[:, s - g0 : e - g0].copy_(blk if out_dtype == torch.float32 else blk.to(dtype=out_dtype))
        del res, blk
        n_super += 1
    info = dict(
        rounds=max_rounds,
        base_offset=base,
        round_increment=plan.round_increment,
        launches_per_draw=len(plan.launches),
        superblocks=n_super,
        plan=plan.describe(),
        lo=lo,
        hi=hi,
    )
    return out, info


def agree_rounds(rounds: int, device=None) -> int:
    """Return the max of `rounds` over ranks, or `rounds` without a process group.

    Every rank of a sharded draw must call it.
    """
    from .dist import allreduce_, is_dist

    if not is_dist():
        return int(rounds)
    dev = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )
    t = torch.tensor([int(rounds)], dtype=torch.int64, device=dev)
    allreduce_(t, "max")
    return int(t.item())


def finish_generator(gen, base_offset: int, round_increment: int, global_rounds: int) -> int:
    """Advance `gen` to where a whole-tensor `trunc_normal_` leaves it and return the offset."""
    final = int(base_offset) + (1 + int(global_rounds)) * int(round_increment)
    set_offset(gen, final)
    return final


def trunc_normal_shard(
    layout,
    C: int,
    *,
    std: float,
    mean: float = 0.0,
    a: Optional[float] = None,
    b: Optional[float] = None,
    device="cuda",
    generator=None,
    out_dtype=None,
    elems_budget: int = 1 << 28,
):
    """Return this rank's `[1, R, L, C]` rows of `trunc_normal_` and advance the generator."""
    from .dist import require_sharded

    require_sharded(layout, "trunc_normal_shard", LEVER)
    device = torch.device(device)
    gen = generator if generator is not None else cuda_default_generator(device)
    base = get_offset(gen)
    rows, info = trunc_normal_rows(
        layout.N,
        int(C),
        layout.r0,
        layout.r1,
        std=std,
        mean=mean,
        a=a,
        b=b,
        device=device,
        generator=gen,
        base_offset=base,
        out_dtype=out_dtype,
        elems_budget=elems_budget,
    )
    info["global_rounds"] = agree_rounds(info["rounds"], device)
    info["final_offset"] = finish_generator(gen, base, info["round_increment"], info["global_rounds"])
    return rows, info


class DropoutPlan(object):
    """Launch plan for a fused dropout call.

    It describes PyTorch's single launch on `numel` fp32 elements. One `curand_uniform4` per thread
    covers `period` elements in total. The call advances the generator by `round_increment`.
    `min_saturating` is the smallest `numel` with this `grid`.
    """

    __slots__ = ("numel", "grid", "period", "round_increment", "min_saturating")

    def __init__(self, numel: int, grid: int, period: int, round_increment: int, min_saturating: int):
        self.numel, self.grid, self.period, self.round_increment, self.min_saturating = (
            numel,
            grid,
            period,
            round_increment,
            min_saturating,
        )

    def describe(self) -> str:
        return f"DropoutPlan(numel={self.numel}, grid={self.grid}, period={self.period}, incr={self.round_increment})"


def _dropout_plan_for(numel: int, sm: int, mtp: int) -> DropoutPlan:
    g = _grid(numel, sm, mtp)
    gmax = int(sm) * (int(mtp) // BLOCK_SIZE)
    if g < gmax:
        raise _refuse(
            f"dropout_rows: numel={numel} is too small to saturate the grid ({g} < {gmax}). Run F.dropout on "
            "the whole tensor instead"
        )
    incr = ((int(numel) - 1) // (BLOCK_SIZE * g * 4) + 1) * 4
    return DropoutPlan(int(numel), g, 4 * BLOCK_SIZE * g, incr, (gmax - 1) * BLOCK_SIZE + 1)


def dropout_plan(numel: int, device) -> DropoutPlan:
    """Return the fused-dropout launch plan, rejecting sizes that do not saturate the grid."""
    sm, mtp = _mp_props(device)
    return _dropout_plan_for(int(numel), sm, mtp)


def dropout_rows(
    x_rows,
    L: int,
    C: int,
    g0: int,
    g1: int,
    *,
    p: float,
    generator=None,
    base_offset: Optional[int] = None,
    device="cuda",
    return_mask: bool = True,
    finish: bool = True,
    elems_budget: int = 1 << 28,
    B: int = 1,
):
    """Return rows `[g0, g1)` of `F.dropout(x, p, training=True)`, bit-identical to upstream.

    To process `x` in chunks, pass the same `base_offset` each time. With `finish=False`, call
    `set_offset(gen, info["final_offset"])` afterward.
    """
    if int(B) != 1:
        raise _refuse("dropout_rows: only a leading batch size of 1 is supported")
    device = torch.device(device)
    gen = generator if generator is not None else cuda_default_generator(device)
    L, C, g0, g1 = int(L), int(C), int(g0), int(g1)
    N = L * L * C
    if N % 4:
        raise _refuse(f"dropout_rows: numel {N} must be a multiple of 4")
    plan = dropout_plan(N, device)
    base = get_offset(gen) if base_offset is None else int(base_offset)
    if not (0 <= g0 < g1 <= L):
        raise _refuse(f"dropout_rows: rows [{g0}, {g1}) outside [0, {L})")
    R = g1 - g0
    row_elems = L * C
    if x_rows is not None and (x_rows.dtype != torch.float32 or tuple(x_rows.shape) != (1, R, L, C)):
        raise _refuse(f"dropout_rows: x_rows must be fp32 [1, {R}, {L}, {C}], got {x_rows.dtype} {tuple(x_rows.shape)}")
    out = torch.empty((1, R, L, C), dtype=torch.float32, device=device)
    mask = torch.empty((1, R, L, C), dtype=torch.bool, device=device) if return_mask else None
    rows_per = max(1, min(R, int(elems_budget) // row_elems))
    n_launch = 0
    for s in range(g0, g1, rows_per):
        e = min(s + rows_per, g1)
        f0, f1 = s * row_elems, e * row_elems
        F0 = (f0 // plan.period) * plan.period
        n = max(f1 - F0, plan.min_saturating)
        n = -(-n // 4) * 4
        padded = x_rows is None or (f0 - F0) > 0 or n > (f1 - F0)
        buf = (
            torch.zeros(n, dtype=torch.float32, device=device)
            if padded
            else torch.empty(n, dtype=torch.float32, device=device)
        )
        if x_rows is None:
            buf[f0 - F0 : f1 - F0].fill_(1.0)
        else:
            buf[f0 - F0 : f1 - F0].copy_(x_rows[:, s - g0 : e - g0].reshape(-1))
        if buf.data_ptr() % 16:
            raise _refuse("dropout_rows: the staging buffer must be 16-byte aligned")
        set_offset(gen, base + 4 * (F0 // plan.period))
        o, m = torch.native_dropout(buf, float(p), True)
        out[:, s - g0 : e - g0].copy_(o[f0 - F0 : f1 - F0].view(1, e - s, L, C))
        if return_mask:
            mask[:, s - g0 : e - g0].copy_(m[f0 - F0 : f1 - F0].view(1, e - s, L, C))
        del buf, o, m
        n_launch += 1
    final = base + plan.round_increment
    if finish:
        set_offset(gen, final)
    info = dict(
        base_offset=base,
        round_increment=plan.round_increment,
        final_offset=final,
        launches=n_launch,
        plan=plan.describe(),
    )
    return out, mask, info


def selfcheck(
    device="cuda", which: Sequence[str] = ("trunc_normal", "dropout"), *, L: int = 40, C: int = 8, p: float = 0.25
) -> Dict[str, object]:
    """Compare the row-wise functions bit for bit with whole-tensor calls.

    A mismatch does not raise, so callers must check the nested `equal` and `offset_equal` flags in
    the result. The generator offset is restored afterward.
    """
    device = torch.device(device)
    gen = cuda_default_generator(device)
    base0 = get_offset(gen)
    rep: Dict[str, object] = {
        "device": str(device),
        "torch": torch.__version__,
        "trunc_normal_algorithm": trunc_normal_algorithm(),
    }
    try:
        if "trunc_normal" in which:
            std = math.sqrt(2.0 / (5.0 * C))
            try:
                set_offset(gen, base0)
                t = torch.empty((1, L, L, C), dtype=torch.float32, device=device)
                torch.nn.init.trunc_normal_(t, mean=0.0, std=std, a=-2 * std, b=2 * std)
                off_stock = get_offset(gen)
                parts = [(0, L // 3), (L // 3, L - 1), (L - 1, L)]
                eq, rounds, incr = True, 0, None
                for g0, g1 in parts:
                    rows, info = trunc_normal_rows(
                        L,
                        C,
                        g0,
                        g1,
                        std=std,
                        mean=0.0,
                        a=-2 * std,
                        b=2 * std,
                        device=device,
                        generator=gen,
                        base_offset=base0,
                    )
                    eq = eq and bool(torch.equal(rows, t[:, g0:g1]))
                    rounds, incr = max(rounds, info["rounds"]), info["round_increment"]
                final = finish_generator(gen, base0, incr, rounds)
                rep["trunc_normal"] = {
                    "equal": eq,
                    "offset_equal": final == off_stock,
                    "rounds": rounds,
                    "stock_offset_advance": off_stock - base0,
                }
            except RowpairRefused as r:
                rep["trunc_normal"] = {"refused": r.reason}
        if "dropout" in which:
            try:
                sm, mtp = _mp_props(device)
                period = 4 * BLOCK_SIZE * sm * (mtp // BLOCK_SIZE)
                # Span more than two periods to test the per-period generator offsets.
                Ld = max(L, int(math.ceil(math.sqrt(2.2 * period / C))) + 1)
                g = torch.Generator(device=device)
                g.manual_seed(11)
                x = torch.randn((1, Ld, Ld, C), generator=g, device=device)
                set_offset(gen, base0)
                o = torch.nn.functional.dropout(x, p=p, training=True)
                off_stock = get_offset(gen)
                parts = [(0, 1), (1, Ld // 2), (Ld // 2, Ld)]
                eq, final = True, None
                for g0, g1 in parts:
                    orow, _mrow, info = dropout_rows(
                        x[:, g0:g1].contiguous(),
                        Ld,
                        C,
                        g0,
                        g1,
                        p=p,
                        generator=gen,
                        base_offset=base0,
                        device=device,
                        finish=False,
                        elems_budget=max(Ld * C, period // 2),
                    )
                    eq = eq and bool(torch.equal(orow, o[:, g0:g1]))
                    final = info["final_offset"]
                rep["dropout"] = {
                    "equal": eq,
                    "offset_equal": final == off_stock,
                    "L": Ld,
                    "stock_offset_advance": off_stock - base0,
                }
            except RowpairRefused as r:
                rep["dropout"] = {"refused": r.reason}
    finally:
        set_offset(gen, base0)
    return rep
