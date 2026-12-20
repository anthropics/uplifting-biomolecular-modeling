"""Diffusion module with the pair tensor sharded by rows across ranks.

The diffusion transformer uses local rows as queries and all tokens as keys, and all-gathers the
updated rows after each block. Atom attention reads its pair input from a diagonal band of the pair
tensor plus a few full rows.
"""

from __future__ import annotations

import os
from collections import namedtuple
from typing import Callable, List, Optional, Sequence, Tuple

from ..budget import within_cap  # noqa: F401  (for kits that decide on the bias cache)
from . import RowpairRefused
from ._torch import torch
from .dist import Layout, agreed_free_bytes, env_int, is_dist, require_sharded
from .evidence import record_schedule


def census_token(text) -> str:
    """Format `text` as a whitespace-free value for `record_schedule`."""
    from .trunk import census_token as _census_token

    return _census_token(text)


from .shard import choose_block_rows, iter_row_blocks, produce_rows_, unshard_rows
from .transition import apb_local_queries

__all__ = [
    "ENV_COND_ROWS", "ENV_BIAS_ROWS", "ENV_Q_ROWS", "ENV_BAND_ROWS", "ENV_BIAS_CACHE", "ENV_BAND_W",
    "ENV_BAND_EXTRA_MAX", "ENV_NOISE_SYNC", "ENV_WORK_GB", "ENV_BIAS_CACHE_GB", "WORK_GB_DEFAULT",
    "BIAS_CACHE_GB_DEFAULT", "WORK_FRAC", "BIAS_CACHE_FRAC", "INT32_MAX", "BAND_EXTRA_MAX_DEFAULT", "DiffusionSchedule",
    "pair_cond_rows", "pair_bias_rows", "PairBiasCache", "DiTBlockFns", "dit_block_sharded",
    "diffusion_transformer_sharded", "BandPlan", "band_plan", "gather_band_rows", "pair_band_rows", "band_lookup",
    "sync_replicated", "NOISE_SYNC_MODES", "ENV_DIFF_BIAS", "DIFF_BIAS_WORDS", "dit_bias_word", "DitBias",
    "pair_bias_rows_into", "dit_bias_census", "ATTN_CORE_WORDS", "DitKV", "dit_rows_core", "dit_attention_rows",
    "dit_rows_census", "cast16",
]

INT32_MAX = 2**31 - 1
WORK_GB_DEFAULT = 8.0  # Per-rank budget in GB for row-block temporaries.
BIAS_CACHE_GB_DEFAULT = 24.0  # Per-rank budget in GB for the pair-bias cache.
# Fraction of a given `budget_bytes`, or of free memory when ROWPAIR_DIFF_WORK_GB is `auto`, for row-block temporaries.
WORK_FRAC = 0.10
# Fraction of a given `budget_bytes`, or of free memory when ROWPAIR_DIFF_BIAS_CACHE_GB is `auto`,
# for the pair-bias cache.
BIAS_CACHE_FRAC = 0.30
ROW_MULTIPLE = 4
ENV_WORK_GB = "ROWPAIR_DIFF_WORK_GB"
ENV_BIAS_CACHE_GB = "ROWPAIR_DIFF_BIAS_CACHE_GB"
ENV_COND_ROWS = "ROWPAIR_DIFF_COND_ROWS"  # Row block for the pair conditioning.
ENV_BIAS_ROWS = "ROWPAIR_DIFF_BIAS_ROWS"  # Row block for the pair-bias projection.
ENV_Q_ROWS = "ROWPAIR_DIFF_Q_ROWS"  # Query rows per attention call, or 0 for all local rows.
ENV_BAND_ROWS = "ROWPAIR_DIFF_BAND_ROWS"  # Row block for the band projection.
ENV_BIAS_CACHE = "ROWPAIR_DIFF_BIAS_CACHE"  # 0, 1 or `auto`, which caches if the biases fit the cache budget.
ENV_BAND_W = "ROWPAIR_DIFF_BAND_W"  # Used by adapters for `band_plan(max_w=)`. Not read here.
ENV_BAND_EXTRA_MAX = "ROWPAIR_DIFF_BAND_EXTRA_MAX"
BAND_EXTRA_MAX_DEFAULT = 256  # Default limit on full pair rows needed outside the band.
ENV_NOISE_SYNC = "ROWPAIR_DIFF_NOISE_SYNC"
NOISE_SYNC_MODES = ("guard", "bcast", "off")
ENV_DIFF_BIAS = "ROWPAIR_DIFF_BIAS"  # Pair-bias implementation used when a block's `bias_into` is a `DitBias`.
# `ln_proj` uses a bf16 matmul, so fp32 inputs get only bf16 accuracy. `ln_proj_fp32` is an fp32
# reference and slower than `engine`.
DIFF_BIAS_WORDS = ("engine", "ln_proj", "ln_proj_fp32")
ATTN_CORE_WORDS = ("kernel",)


def _env_rows(env: Optional[str]) -> Optional[int]:
    if not env or not os.environ.get(env, "").strip() or os.environ.get(env, "").strip().lower() == "auto":
        return None
    try:
        v = env_int(env, 0)
    except ValueError as e:
        raise RowpairRefused(f"diffusion: {e}") from None
    if v < 0:
        raise RowpairRefused(f"diffusion: {env}={v}: a non-negative row count is required (0 = all local rows)")
    return v


def _env_gb(env: str, default: float) -> Optional[float]:
    """Return the GB budget in `env`, `default` if unset, or None for `auto`."""
    v = os.environ.get(env, "").strip().lower()
    if not v:
        return float(default)
    if v == "auto":
        return None
    try:
        f = float(v)
    except ValueError:
        raise RowpairRefused(f"diffusion: {env}={v!r}: a number of GB or 'auto' is required") from None
    if f < 0:
        raise RowpairRefused(f"diffusion: {env}={v!r}: a non-negative number of GB is required")
    return f


def _choose_rows(bytes_per_row: int, elems_per_row: int, Rmax: int, *, rows: Optional[int], env: Optional[str],
                 budget_bytes: Optional[int]) -> Tuple[int, str]:
    """Return (rows, source) from an argument, an environment variable or the memory budget."""
    pinned = None if rows is not None else _env_rows(env)
    given = rows if rows is not None else pinned
    if given is not None:
        if int(given) < 0:
            raise RowpairRefused(f"diffusion: rows={given}: a non-negative row count is required (0 = all local rows)")
        given = int(given) or int(Rmax)
    r, source = choose_block_rows(
        rows=given,
        budget_bytes=None if given is not None else budget_bytes,
        bytes_per_row=int(bytes_per_row),
        elems_per_row=int(elems_per_row),
        cap_elems=INT32_MAX,
        align=1 if given is not None else ROW_MULTIPLE,
        n_max=int(Rmax),
        env=None,
    )
    if rows is None and pinned is not None:
        source = f"env:{env}" + source[len("given") :]
    return r, source


class DiffusionSchedule(object):
    """Row block sizes for one roll-out, identical on every rank."""

    __slots__ = (
        "cond_rows", "bias_rows", "q_rows", "band_rows", "bias_cache", "sources", "budget_bytes", "bias_cache_bytes",
        "attn_core", "q_rows_stock",
    )

    def __init__(
        self,
        cond_rows: int,
        bias_rows: int,
        q_rows: int,
        band_rows: int,
        bias_cache: bool,
        sources: dict,
        budget_bytes: Optional[int] = None,
        bias_cache_bytes: int = 0,
        attn_core: Optional[str] = None,
        q_rows_stock: Optional[int] = None,
    ):
        self.cond_rows, self.bias_rows, self.q_rows, self.band_rows = (
            int(cond_rows),
            int(bias_rows),
            int(q_rows),
            int(band_rows),
        )
        self.bias_cache = bool(bias_cache)
        self.sources = dict(sources)
        self.budget_bytes = budget_bytes
        self.bias_cache_bytes = int(bias_cache_bytes)
        self.attn_core = attn_core
        # Query rows per call when falling back to upstream attention.
        self.q_rows_stock = int(q_rows_stock) if q_rows_stock is not None else self.q_rows

    @classmethod
    def decide(
        cls,
        layout: Layout,
        *,
        c_z: int,
        c_in: int,
        c_cond: int,
        H: int,
        S: int,
        n_blocks: int,
        c_pair: int = 0,
        elt: int = 4,
        cond_rows: Optional[int] = None,
        bias_rows: Optional[int] = None,
        q_rows: Optional[int] = None,
        band_rows: Optional[int] = None,
        bias_cache: Optional[bool] = None,
        budget_bytes: Optional[int] = None,
        record: bool = True,
        attn_core: Optional[str] = None,
    ) -> "DiffusionSchedule":
        """Choose the row block sizes once per roll-out.

        Every rank must call this, since it may run a collective.
        """
        N, Rmax = layout.N, layout.Rmax
        mode = os.environ.get(ENV_BIAS_CACHE, "auto").strip().lower() or "auto"
        if mode not in ("0", "1", "auto", "on", "off"):
            raise RowpairRefused(
                f"DiffusionSchedule: invalid {ENV_BIAS_CACHE} value {mode!r}, expected one of 0, 1, auto"
            )
        if attn_core is not None and attn_core not in ATTN_CORE_WORDS:
            raise RowpairRefused(
                f"DiffusionSchedule: invalid attn_core {attn_core!r}, expected one of {ATTN_CORE_WORDS} or None"
            )
        rows_open = any(
            v is None and _env_rows(e) is None
            for v, e in (
                (cond_rows, ENV_COND_ROWS),
                (bias_rows, ENV_BIAS_ROWS),
                (q_rows, ENV_Q_ROWS),
                (band_rows, ENV_BAND_ROWS),
            )
        )
        cache_open = bias_cache is None and mode == "auto"
        work_gb, cache_gb = _env_gb(ENV_WORK_GB, WORK_GB_DEFAULT), _env_gb(ENV_BIAS_CACHE_GB, BIAS_CACHE_GB_DEFAULT)
        need_free = budget_bytes is None and ((rows_open and work_gb is None) or (cache_open and cache_gb is None))
        free = agreed_free_bytes() if need_free else None  # Collective call, which returns None if no rank has CUDA.
        srcs = {}
        if budget_bytes is not None:
            work, srcs["work"] = max(0, int(int(budget_bytes) * WORK_FRAC)), "given"
        elif work_gb is not None:
            work, srcs["work"] = int(work_gb * 1e9), ("env" if os.environ.get(ENV_WORK_GB, "").strip() else "default")
        else:
            work, srcs["work"] = (
                (None if free is None else max(0, int(int(free) * WORK_FRAC))),
                ("all" if free is None else "budget"),
            )
        if budget_bytes is not None:
            cache_budget, srcs["cache_budget"] = int(int(budget_bytes) * BIAS_CACHE_FRAC), "given"
        elif cache_gb is not None:
            cache_budget, srcs["cache_budget"] = (
                int(cache_gb * 1e9),
                ("env" if os.environ.get(ENV_BIAS_CACHE_GB, "").strip() else "default"),
            )
        else:
            cache_budget, srcs["cache_budget"] = (
                (None if free is None else int(int(free) * BIAS_CACHE_FRAC)),
                ("all" if free is None else "budget"),
            )
        c_rel = max(0, int(c_in) - int(c_z))
        cr, srcs["cond"] = _choose_rows(
            N * elt * max(2 * c_in + 3 * c_rel + c_cond, 9 * c_cond),
            N * max(c_in, 2 * c_cond),
            Rmax,
            rows=cond_rows,
            env=ENV_COND_ROWS,
            budget_bytes=work,
        )
        br, srcs["bias"] = _choose_rows(
            N * elt * (c_cond + 2 * H), N * max(c_cond, H), Rmax, rows=bias_rows, env=ENV_BIAS_ROWS, budget_bytes=work
        )
        qr, srcs["q"] = _choose_rows(
            N * elt * 4 * max(1, S) * H, N * max(1, S) * H, Rmax, rows=q_rows, env=ENV_Q_ROWS, budget_bytes=work
        )
        qr_stock = qr
        if attn_core == "kernel" and q_rows is None and _env_rows(ENV_Q_ROWS) is None:
            qr, srcs["q"] = Rmax, "kernel"  # The fused kernel doesn't store logits, so use all local query rows.
        dr, srcs["band"] = _choose_rows(
            N * elt * (c_cond + 2 * max(1, c_pair)),
            N * max(c_cond, 1),
            Rmax,
            rows=band_rows,
            env=ENV_BAND_ROWS,
            budget_bytes=work,
        )
        cache_bytes = int(n_blocks) * int(H) * Rmax * N * elt
        if bias_cache is not None:
            on, srcs["bias_cache"] = bool(bias_cache), "given"
        elif mode in ("1", "on"):
            on, srcs["bias_cache"] = True, "env"
        elif mode in ("0", "off"):
            on, srcs["bias_cache"] = False, "env"
        elif cache_budget is None:
            on, srcs["bias_cache"] = True, "all"
        else:
            on, srcs["bias_cache"] = cache_bytes <= int(cache_budget), srcs["cache_budget"]
        if attn_core is None:
            sch = cls(cr, br, qr, dr, on, srcs, budget_bytes=work, bias_cache_bytes=cache_bytes if on else 0)
        else:
            sch = cls(
                cr,
                br,
                qr,
                dr,
                on,
                srcs,
                budget_bytes=work,
                bias_cache_bytes=cache_bytes if on else 0,
                attn_core=attn_core,
                q_rows_stock=qr_stock,
            )
        if record:
            record_schedule(**dict(sch.fields()))
        return sch

    def fields(self) -> List[Tuple[str, object]]:
        src = ",".join(
            f"{k}:{self.sources[k]}" for k in ("work", "cond", "bias", "q", "band", "bias_cache") if k in self.sources
        )
        out = [
            ("diff_cond_rows", self.cond_rows),
            ("diff_bias_rows", self.bias_rows),
            ("diff_q_rows", self.q_rows),
            ("diff_band_rows", self.band_rows),
            ("diff_bias_cache", "on" if self.bias_cache else "off"),
            ("diff_rows_source", src),
            ("diff_work_bytes", self.budget_bytes if self.budget_bytes is not None else "none"),
            ("diff_replicated", "s,a,atoms,atom_attention"),
        ]
        if self.attn_core is not None:
            out.append(("diff_attn_core", f"{self.attn_core}:q_stock={self.q_rows_stock}"))
        return out

    def __repr__(self) -> str:
        return "DiffusionSchedule(" + ", ".join(f"{k}={v}" for k, v in self.fields()) + ")"


def _check_shard(z_shard, layout: Layout, what: str) -> Tuple[int, int]:
    if len(tuple(z_shard.shape)) < 3 or int(z_shard.shape[-3]) != layout.R or int(z_shard.shape[-2]) != layout.N:
        raise RowpairRefused(
            f"{what}: z shard shape {tuple(z_shard.shape)} does not match the layout R={layout.R} N={layout.N} "
            "(expected rows on dim -3, columns on dim -2)"
        )
    return layout.R, layout.N


def _all_rows(layout: Layout, rows: Optional[int]) -> int:
    """Return `rows` clipped to the shard, or the whole shard if `rows` is None or 0."""
    R = max(1, int(layout.R))
    return R if not rows or int(rows) <= 0 else min(R, int(rows))


def pair_cond_rows(embed_fn: Callable[[object, int, int], object], z_shard, layout: Layout, *, c_out: int, rows: Optional[int] = None,
                   transitions: Sequence[Callable[[object, int, int], object]] = (), out=None):
    """Compute this rank's conditioned pair rows [*, R, N, c_out] block by block.

    Each callable receives a block and its global row range. Transition outputs are added in place.
    """
    require_sharded(layout, "pair_cond_rows")
    R, N = _check_shard(z_shard, layout, "pair_cond_rows")
    lead = tuple(int(s) for s in z_shard.shape[:-3])
    r0 = layout.r0
    if out is None:
        out = torch.empty(lead + (R, N, int(c_out)), dtype=z_shard.dtype, device=z_shard.device)
    elif tuple(int(s) for s in out.shape) != lead + (R, N, int(c_out)):
        raise RowpairRefused(f"pair_cond_rows: expected out shape {lead + (R, N, int(c_out))}, got {tuple(out.shape)}")
    rows = _all_rows(layout, rows)
    blk = (
        (lambda g0, g1: z_shard.zrows(g0 - r0, g1 - r0))
        if hasattr(z_shard, "zrows")
        else (lambda g0, g1: z_shard[..., g0 - r0 : g1 - r0, :, :])
    )
    produce_rows_(out, layout, lambda g0, g1: embed_fn(blk(g0, g1), g0, g1), op="set", block_rows=rows)
    for t in transitions:
        produce_rows_(
            out, layout, lambda g0, g1, t=t: t(out[..., g0 - r0 : g1 - r0, :, :], g0, g1), op="add", block_rows=rows
        )
    return out


def pair_bias_rows(bias_fn: Callable[[object], object], z_shard, layout: Layout, *, rows: Optional[int] = None, out=None):
    """Compute the pair bias for local rows as [*, H, R, N]."""
    require_sharded(layout, "pair_bias_rows")
    R, N = _check_shard(z_shard, layout, "pair_bias_rows")
    lead = tuple(int(s) for s in z_shard.shape[:-3])
    for b0, b1, g0, g1 in iter_row_blocks(layout, _all_rows(layout, rows)):
        y = bias_fn(z_shard[..., b0:b1, :, :])
        if tuple(int(s) for s in y.shape[:-1]) != lead + (b1 - b0, N):
            raise RowpairRefused(
                f"pair_bias_rows: bias_fn returned {tuple(y.shape)} for rows [{g0}, {g1}) (expected "
                f"{lead + (b1 - b0, N)} + (H,))"
            )
        H = int(y.shape[-1])
        if out is None:
            out = y.new_empty(lead + (H, R, N))
        out[..., :, b0:b1, :].copy_(y.movedim(-1, -3))  # Write heads-first per block to avoid a full permute copy.
        del y
    return out


def dit_bias_word(word: Optional[str] = None) -> str:
    """Return the pair-bias implementation named by `word` or ROWPAIR_DIFF_BIAS (default `engine`)."""
    w = (word if word is not None else os.environ.get(ENV_DIFF_BIAS, "")).strip().lower() or "engine"
    if w not in DIFF_BIAS_WORDS:
        raise RowpairRefused(f"invalid {ENV_DIFF_BIAS} value {w!r}, expected one of {DIFF_BIAS_WORDS}")
    return w


_DIT_BIAS_CENSUS = {}  # Row blocks written per pair-bias implementation.


def dit_bias_census(reset: bool = False) -> str:
    if reset:
        _DIT_BIAS_CENSUS.clear()
    return ",".join(f"{k}:{v}" for k, v in _DIT_BIAS_CENSUS.items()) or "none"


def _count_bias(word: str, n: int = 1) -> None:
    _DIT_BIAS_CENSUS[word] = _DIT_BIAS_CENSUS.get(word, 0) + int(n)
    record_schedule(dit_bias=dit_bias_census())


class DitBias(object):
    """Pair-bias projection of one transformer block, as a callable plus its weights.

    The `engine` callable is the fallback when the ln_proj kernel can't run.
    """

    __slots__ = ("engine", "ln_weight", "ln_bias", "weight", "linear_bias", "eps", "_packed", "_off")

    def __init__(
        self,
        engine: Callable[[object], object],
        ln_weight=None,
        ln_bias=None,
        weight=None,
        linear_bias=None,
        eps: float = 1e-5,
    ):
        self.engine = engine
        self.ln_weight, self.ln_bias, self.weight, self.linear_bias, self.eps = (
            ln_weight,
            ln_bias,
            weight,
            linear_bias,
            float(eps),
        )
        self._packed = {}  # Maps (device, dot_fp32) to (module, packed weights).
        self._off = None

    def engine_into(self, z_rows, out_slice) -> None:
        y = self.engine(z_rows)
        if tuple(int(s) for s in y.shape[:-1]) != tuple(int(s) for s in out_slice.shape[:-3]) + (
            int(out_slice.shape[-2]),
            int(out_slice.shape[-1]),
        ):
            raise RowpairRefused(
                f"pair_bias_rows_into: bias function returned shape {tuple(y.shape)} for an output slice of shape "
                f"{tuple(out_slice.shape)}, expected [*, rows, N, H]"
            )
        out_slice.copy_(y.movedim(-1, -3))

    def _ln_proj(self, device, dot_fp32: bool = False):
        got = self._packed.get((device, bool(dot_fp32)))
        if got is None:
            if self.weight is None:
                raise _IntoRefused("no_weight")
            if self.linear_bias is not None:
                raise _IntoRefused("linear_bias")  # ln_proj.pair_bias doesn't support a Linear bias.
            try:
                from ...kernels.apb import carried_module, Refusal

                try:
                    LP = carried_module("ln_proj")
                except Refusal as r:
                    raise _IntoRefused("import") from r
                pack = getattr(LP, "pack_pair_bias_weights_rows", None) or LP.pack_pair_bias_weights
                packed = pack(
                    None if self.ln_weight is None else self.ln_weight.detach(),
                    None if self.ln_bias is None else self.ln_bias.detach(),
                    self.weight.detach(),
                    self.eps,
                    device,
                    dot_fp32=bool(dot_fp32),
                )
            except _IntoRefused:
                raise
            except ImportError as e:
                raise _IntoRefused("import") from e
            except Exception as e:  # noqa: BLE001  # Re-raise OOM, and fall back to `engine` on other errors.
                from ...oom import is_oom

                if is_oom(e):
                    raise  # noqa: E701
                raise _IntoRefused(getattr(e, "reason", type(e).__name__)) from e
            got = (LP, packed)
            self._packed[(device, bool(dot_fp32))] = got
        return got

    def ln_proj_into(self, z_rows, out_slice, dot_fp32: bool = False) -> None:
        """Write Linear(LN(z_rows)) head-major into `out_slice` with the ln_proj kernel."""
        if self._off is not None:
            raise _IntoRefused(self._off)
        z, o = z_rows, out_slice
        while z.dim() > 4 and int(z.shape[0]) == 1:
            z = z[0]
        while o.dim() > z.dim() and int(o.shape[0]) == 1:
            o = o[0]
        if z.dim() == 4 and int(z.shape[0]) == 1 and o.dim() == 4:
            z, o = z[0], o[0]
        if z.dim() not in (3, 4) or o.dim() != z.dim():
            raise _IntoRefused("lead_dims")
        LP, packed = self._ln_proj(z.device, dot_fp32=bool(dot_fp32))
        try:
            LP.pair_bias(z, packed, out_layout="bhij", out_dtype=o.dtype, out=o)
        except Exception as e:  # noqa: BLE001
            from ...oom import is_oom

            if is_oom(e):
                raise  # noqa: E701
            reason = getattr(e, "reason", None) or ("launch:" + type(e).__name__)
            if reason in (
                "not_cuda",
                "dtype",
                "width",
                "heads",
                "out_dtype",
                "device",
                "packed_kind",
            ) or reason.startswith("launch:"):
                self._off = reason  # Don't retry the kernel for this transformer block.
            raise _IntoRefused(reason) from e


class _IntoRefused(Exception):
    """Raised when the ln_proj kernel cannot compute the pair bias for a row block."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)


def pair_bias_rows_into(spec, z_shard, layout: Layout, *, rows: Optional[int] = None, out=None, heads: Optional[int] = None, dtype=None,
                        probe_fn: Optional[Callable[[object], object]] = None, word: Optional[str] = None):
    """Write the pair bias [*, H, R, N] for local rows directly into slices of `out`.

    If `out` is None, pass `heads` and `dtype`, or a `probe_fn` or `DitBias` to infer them.
    """
    require_sharded(layout, "pair_bias_rows_into")
    R, N = _check_shard(z_shard, layout, "pair_bias_rows_into")
    lead = tuple(int(s) for s in z_shard.shape[:-3])
    is_spec = isinstance(spec, DitBias)
    if not is_spec and not callable(spec):
        raise RowpairRefused(
            "pair_bias_rows_into: spec must be a DitBias or a callable into_fn(z_rows, out_slice), "
            f"got {type(spec).__name__}"
        )
    if out is None:
        if heads is None or dtype is None:
            probe = probe_fn if probe_fn is not None else (spec.engine if is_spec else None)
            if probe is None:
                raise RowpairRefused(
                    "pair_bias_rows_into: heads= and dtype= are required when out= is not given (or "
                    "pass probe_fn= or a DitBias)"
                )
            y = probe(z_shard[..., :1, :1, :])
            heads = int(y.shape[-1]) if heads is None else heads
            dtype = y.dtype if dtype is None else dtype
            del y
        out = torch.empty(lead + (int(heads), R, N), dtype=dtype, device=z_shard.device)
    elif tuple(int(s) for s in out.shape[:-3]) != lead or int(out.shape[-2]) != R or int(out.shape[-1]) != N:
        raise RowpairRefused(
            f"pair_bias_rows_into: out has shape {tuple(out.shape)}, expected [*={lead}, H, R={R}, N={N}]"
        )
    w = dit_bias_word(word) if is_spec else "adapter"
    for b0, b1, g0, g1 in iter_row_blocks(layout, _all_rows(layout, rows)):
        z_rows, sl = z_shard[..., b0:b1, :, :], out[..., :, b0:b1, :]
        if not is_spec:
            spec(z_rows, sl)
            _count_bias("adapter")
        elif w in ("ln_proj", "ln_proj_fp32"):
            try:
                spec.ln_proj_into(z_rows, sl, dot_fp32=(w == "ln_proj_fp32"))
                _count_bias(w)
            except _IntoRefused as r:
                spec.engine_into(z_rows, sl)
                _count_bias("engine:" + census_token(r.reason))
        else:
            spec.engine_into(z_rows, sl)
            _count_bias("engine")
        del z_rows, sl
    return out


class PairBiasCache(object):
    """Cache each transformer block's pair bias across denoising steps.

    Use one cache per roll-out, or call `clear()` before reusing it.
    """

    __slots__ = ("enabled", "store", "hits", "misses")

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.store = {}
        self.hits = 0
        self.misses = 0

    def get(self, i: int, compute: Callable[[], object]):
        if not self.enabled:
            self.misses += 1
            return compute()
        if i not in self.store:
            self.misses += 1
            self.store[i] = compute()
        else:
            self.hits += 1
        return self.store[i]

    def clear(self) -> None:
        self.store.clear()

    @property
    def nbytes(self) -> int:
        return int(sum(int(t.numel()) * int(t.element_size()) for t in self.store.values()))


DiTBlockFns = namedtuple("DiTBlockFns", ["norm", "kv", "attn", "update", "bias", "bias_into"], defaults=(None,))
DiTBlockFns.__doc__ = """The callables of one diffusion-transformer block (an adapter builds one per block from the model's module):
    norm(a, s) -> x                         pre-attention normalization of the replicated activation (AdaLN(a, s) or LN(a)), all rows
    kv(x) -> kv                             everything the attention derives from all rows once per block (key and value projections, the mask
                                            bias), passed to ``attn`` as an opaque object. ``lambda x: x`` for a monolithic attention
    attn(x_q, kv, bias_q, (g0, g1)) -> o    attention output for global query rows [g0, g1): query projection and scaling of ``x_q``
                                            ``[*, q, c]``, logits against ``kv`` plus ``bias_q [*, H, q, N]`` (and the model's mask bias), softmax over all
                                            N keys, PV, gating with ``x_q`` and output projection, returning ``[*, q, c]``
    update(a, o_rows, s, (r0, r1)) -> a'    the rest of the block on this rank's rows: ``a[..., r0:r1, :]`` (plus the AdaLN-zero output gate from
                                            ``s`` rows) + ``o_rows``, then the conditioned transition residual, returning ``[*, R, c]``
    bias(z_rows) -> [*, rows, N, H]         the block's pair-bias projection of conditioned pair rows (``linear(LN(z_rows))``)
    bias_into                               optional. None (default) computes ``bias`` through :func:`pair_bias_rows`. Otherwise a :class:`DitBias`
                                            (the same projection given as weights, :func:`pair_bias_rows_into` selects the implementation from ``ROWPAIR_DIFF_BIAS``)
                                            or an in-place ``into_fn(z_rows, out_slice [*, H, rows, N])``"""


def dit_block_sharded(fns: DiTBlockFns, a, s, bias, layout: Layout, *, q_rows: Optional[int] = None, gather: bool = True):
    """Run one transformer block with this rank's query rows."""
    require_sharded(layout, "dit_block_sharded")
    R, r0 = layout.R, layout.r0
    if int(a.shape[-2]) != layout.N:
        raise RowpairRefused(
            f"dit_block_sharded: a has shape {tuple(a.shape)}, expected layout.N={layout.N} token rows on dim -2"
        )
    if bias.dim() < 3 or int(bias.shape[-2]) != R or int(bias.shape[-1]) != layout.N:
        raise RowpairRefused(
            f"dit_block_sharded: bias {tuple(bias.shape)} must be this rank's [*, H, R={R}, N={layout.N}]"
        )
    x = fns.norm(a, s)

    def attn_rows(x_q, x_all, bias_loc):
        kv = fns.kv(x_all)
        out = None
        # Split queries into sub-blocks to bound the size of the [S, H, q, N] logits.
        for b0, b1, g0, g1 in iter_row_blocks(layout, _all_rows(layout, q_rows)):
            o = fns.attn(x_q[..., b0:b1, :], kv, bias_loc[..., :, b0:b1, :], (g0, g1))
            if int(o.shape[-2]) != b1 - b0:
                raise RowpairRefused(
                    f"dit_block_sharded: attn returned {tuple(o.shape)} for query rows [{g0}, {g1}) (rows on dim -2)"
                )
            if out is None:
                out = o.new_empty(tuple(int(v) for v in o.shape[:-2]) + (R, int(o.shape[-1])))
            out[..., b0:b1, :].copy_(o)
            del o
        del kv
        return out

    o_rows = apb_local_queries(attn_rows, x, bias, layout, gather=False)
    del x
    a_rows = fns.update(a, o_rows, s, (r0, layout.r1))
    del o_rows
    if int(a_rows.shape[-2]) != R:
        raise RowpairRefused(
            f"dit_block_sharded: update returned shape {tuple(a_rows.shape)}, expected this rank's R={R} rows on dim -2"
        )
    if not gather:
        return a_rows
    return unshard_rows(a_rows.contiguous(), layout, dim=-2)


def diffusion_transformer_sharded(blocks: Sequence[DiTBlockFns], a, s, z_cond_shard, layout: Layout, *,
                                  schedule: Optional[DiffusionSchedule] = None, q_rows: Optional[int] = None,
                                  bias_rows: Optional[int] = None, bias_cache: Optional[PairBiasCache] = None):
    """Run the diffusion transformer over a row-sharded conditioned pair tensor."""
    require_sharded(layout, "diffusion_transformer_sharded")
    _check_shard(z_cond_shard, layout, "diffusion_transformer_sharded")
    if schedule is not None:
        q_rows = schedule.q_rows if q_rows is None else q_rows
        bias_rows = schedule.bias_rows if bias_rows is None else bias_rows
    cache = bias_cache if bias_cache is not None else PairBiasCache(enabled=False)
    for i, fns in enumerate(blocks):
        into = getattr(fns, "bias_into", None)
        if into is None:
            bias = cache.get(i, lambda fns=fns: pair_bias_rows(fns.bias, z_cond_shard, layout, rows=bias_rows))
        else:
            bias = cache.get(
                i,
                lambda fns=fns, into=into: pair_bias_rows_into(
                    into, z_cond_shard, layout, rows=bias_rows, probe_fn=fns.bias
                ),
            )
        a = dit_block_sharded(fns, a, s, bias, layout, q_rows=q_rows, gather=True)
        del bias
    return a


DitKV = namedtuple("DitKV", ["k", "v", "key_mask", "stock"])
DitKV.__doc__ = """Return value of an adapter's ``kv(x)`` when its ``attn`` is :func:`dit_attention_rows`. ``k`` and ``v`` are ``[.., S, H, N, D]`` (leading
singleton dims allowed): the model's projections of all rows, cast once per block to the 16-bit compute dtype with :func:`cast16` when sampling
runs in fp32 and the core option is ``big`` or ``fast``. ``key_mask`` ``[.., N]`` is a keep-mask (nonzero = attend, the same for every
sample, or ``[S, N]``, None = no mask). ``stock`` is the ``kv`` argument of the model's original attention function, passed unchanged
when the original attention is used instead of the kernel."""

_DIT_ROWS_CENSUS = {}


def dit_rows_census(reset: bool = False) -> str:
    if reset:
        _DIT_ROWS_CENSUS.clear()
    return ",".join(f"{k}:{v}" for k, v in _DIT_ROWS_CENSUS.items()) or "none"


def _count_rows(word: str, n: int = 1) -> None:
    _DIT_ROWS_CENSUS[word] = _DIT_ROWS_CENSUS.get(word, 0) + int(n)
    record_schedule(dit_rows=dit_rows_census())


def cast16(t, dtype=None):
    """Cast fp32 tensors to `dtype` (default bfloat16) and leave others unchanged."""
    if t is None or t.dtype != torch.float32:
        return t
    return t.to(dtype if dtype is not None else torch.bfloat16)


def _lead_strip(t, nd: int):
    while t.dim() > nd and int(t.shape[0]) == 1:
        t = t[0]
    if t.dim() != nd:
        raise RowpairRefused(
            f"dit_attention_rows: operand {tuple(t.shape)} does not reduce to {nd} dims (only leading "
            "singleton dims are stripped)"
        )
    return t


def dit_rows_core(core_word: Optional[str], *, dtype, heads: int, head_dim: int, samples: int = 1, kind: str = "dit", device=None,
                  record: bool = True):
    """Pick the query-row attention kernel and return (attn_core, selection, reason)."""
    w = (core_word or "").strip().lower()
    if w in ("", "engine", "off", "none", "stock"):
        if record:
            record_schedule(dit_rows_core="engine")
        return None, None, "engine"
    from ...kernels import apb as APB

    dt = (
        str(dtype)
        .replace("torch.", "")
        .replace("bfloat16", "bf16")
        .replace("float16", "fp16")
        .replace("float32", "fp32")
    )
    try:
        sel = APB.select_rows(
            None,
            dt,
            kind,
            None,
            None,
            word=w,
            samples=int(samples),
            heads=int(heads),
            head_dim=int(head_dim),
            device=device,
        )
    except APB.Refusal as r:
        if record:
            record_schedule(dit_rows_core=census_token(f"refused:{r.kind}->engine"))
        return None, None, f"refused:{r.kind}"
    if record:
        record_schedule(dit_rows_core=rows_core_token(sel))
    core = (
        "kernel"
        if sel.row in ("apb_attn", "sba") or (sel.row == "sdpa" and (sel.variant or "auto") != "math")
        else None
    )
    return core, sel, sel.reason


def rows_core_token(sel) -> str:
    arm = str(sel.row) + ((":" + str(sel.variant)) if getattr(sel, "variant", None) else "")
    cell = str(sel.cell) if getattr(sel, "cell", None) else "-"
    if getattr(sel, "cell", None) and not getattr(sel, "size_measured", False):
        cell += ".nearest"
    return census_token("%s@%s:cell=%s:%s" % (arm, sel.word, cell, sel.reason or "-"))


def dit_attention_rows(*, q_fn: Callable[[object], object], out_fn: Callable[[object, object], object], stock_fn: Callable, num_heads: int,
                       core_word: str = "big", scale: Optional[float] = None, inf: float = 1e9, stock_q_rows: Optional[int] = None,
                       kind: str = "dit", selection=None, sticky: bool = True):
    """Return an `attn` callable that runs query-row attention via `pair_bias_attention_rows`.

    Falls back to `stock_fn` if the kernel can't run. `scale` defaults to 1/sqrt(head_dim), so pass
    1.0 if `q_fn` already scales q.
    """
    from ...kernels import apb as APB

    state = {"sel": selection, "off": None}
    H = int(num_heads)

    def _stock(x_q, kv, bias_q, rows, kind_word):
        g0, g1 = rows
        qn = int(x_q.shape[-2])
        step = int(stock_q_rows) if stock_q_rows and int(stock_q_rows) > 0 else qn
        stock_kv = kv.stock if isinstance(kv, DitKV) else kv
        outs = []
        for c0 in range(0, qn, step):
            c1 = min(qn, c0 + step)
            outs.append(stock_fn(x_q[..., c0:c1, :], stock_kv, bias_q[..., :, c0:c1, :], (g0 + c0, g0 + c1)))
            _count_rows("stock:" + census_token(kind_word))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-2)

    def attn(x_q, kv, bias_q, rows):
        if state["off"] is not None:
            return _stock(x_q, kv, bias_q, rows, state["off"])
        if not isinstance(kv, DitKV):
            raise RowpairRefused(
                "dit_attention_rows: kv(x) must return a DitKV(k, v, key_mask, stock) when attn is dit_attention_rows"
            )
        try:
            q = q_fn(x_q)
            q4, k4, v4 = _lead_strip(q, 4), _lead_strip(kv.k, 4), _lead_strip(kv.v, 4)
            qdt = q4.dtype
            if q4.dtype != k4.dtype:
                q4 = q4.to(k4.dtype)
            b = bias_q
            while b.dim() > 3 and int(b.shape[0]) == 1:
                b = b[0]
            km = kv.key_mask
            if km is not None:
                while km.dim() > 2 and int(km.shape[0]) == 1:
                    km = km[0]
            o, sel = APB.pair_bias_attention_rows(
                q4, k4, v4, b, km, word=core_word, scale=scale, inf=inf, selection=state["sel"], kind=kind
            )
        except APB.Refusal as r:
            if sticky:
                state["off"] = r.kind
            return _stock(x_q, kv, bias_q, rows, r.kind)
        state["sel"] = sel
        _count_rows(census_token(sel.row + ((":" + sel.variant) if sel.variant else "")))
        S_, qn = int(q4.shape[0]), int(q4.shape[2])
        del q4
        o = o.reshape(tuple(int(d) for d in q.shape[:-4]) + (S_, qn, H * int(q.shape[-1])))
        del q
        if o.dtype != qdt:
            o = o.to(qdt)
        return out_fn(o, x_q)

    attn.core_word = core_word
    attn.state = state
    return attn


class BandPlan(object):
    """Index plan for reading the atom-attention pair input from a band."""

    __slots__ = ("W", "w_need", "extra_rows", "slot", "d_idx", "in_band", "q_idx", "k_idx", "N")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw[k])

    def facts(self) -> dict:
        return {"diff_band_W": self.W, "diff_band_w_need": self.w_need, "diff_band_extra_rows": len(self.extra_rows)}


def band_plan(q_idx, k_idx, pair_valid, N: int, *, max_w: Optional[int] = None, max_extra_rows: Optional[int] = None,
              record: bool = True) -> BandPlan:
    """Compute the band width and extra full rows for the atom-pair lookup."""
    if q_idx.dim() != 3 or k_idx.dim() != 3 or tuple(pair_valid.shape) != tuple(q_idx.shape) + (int(k_idx.shape[-1]),):
        raise RowpairRefused(
            f"band_plan: q_idx {tuple(q_idx.shape)} k_idx {tuple(k_idx.shape)} pair_valid {tuple(pair_valid.shape)}: "
            "expected [F, nb, nq], [F, nb, nk], [F, nb, nq, nk]"
        )
    d = k_idx.long().unsqueeze(-2) - q_idx.long().unsqueeze(-1)
    valid = pair_valid.bool()
    w_need = int(d.abs()[valid].max().item()) if bool(valid.any()) else 0
    W = w_need if max_w is None else min(w_need, max(0, int(max_w)))
    in_band = d.abs() <= W
    oob = (~in_band) & valid
    extra_rows = sorted(set(q_idx.long().unsqueeze(-1).expand_as(d)[oob].tolist())) if bool(oob.any()) else []
    emax = BAND_EXTRA_MAX_DEFAULT if max_extra_rows is None else int(max_extra_rows)
    if len(extra_rows) > int(emax):
        raise RowpairRefused(
            f"band_plan: {len(extra_rows)} pair rows outside the |k-q|<={W} band exceed "
            f"max_extra_rows={emax}. Pass a larger max_w or max_extra_rows (set with {ENV_BAND_W} and "
            f"{ENV_BAND_EXTRA_MAX}), or use a different sharding."
        )
    slot = torch.full((int(N),), -1, dtype=torch.long, device=q_idx.device)
    for e, r in enumerate(extra_rows):
        slot[r] = e
    plan = BandPlan(
        W=int(W),
        w_need=w_need,
        extra_rows=extra_rows,
        slot=slot,
        d_idx=(d + W).clamp_(0, 2 * W),
        in_band=in_band,
        q_idx=q_idx.long(),
        k_idx=k_idx.long(),
        N=int(N),
    )
    if record:
        record_schedule(**plan.facts())
    return plan


def _band_block(x_rows, g0: int, W: int, N: int, tt):
    lead = tuple(int(s) for s in x_rows.shape[:-3])
    rb, C = int(x_rows.shape[-3]), int(x_rows.shape[-1])
    cols = torch.arange(g0, g0 + rb, device=x_rows.device)[:, None] + tt[None, :] - W
    valid = ((cols >= 0) & (cols < N)).view((1,) * len(lead) + (rb, 2 * W + 1, 1))
    idx = cols.clamp(0, N - 1).view((1,) * len(lead) + (rb, 2 * W + 1, 1)).expand(lead + (rb, 2 * W + 1, C))
    g = torch.gather(x_rows, -2, idx)
    return torch.where(valid, g, torch.zeros((), dtype=g.dtype, device=g.device))


def _bcast_extra_rows(mine: dict, extra_rows: Sequence[int], layout: Layout, like, N: int, C: int):
    """Broadcast each extra row from its owner into [*, E, N, C]."""
    from .bcast import broadcast_tensordict

    lead = tuple(int(s) for s in like.shape[:-3])
    extras = like.new_empty(lead + (len(extra_rows), N, C))
    for e, i in enumerate(extra_rows):
        src = layout.owner(int(i))
        if src == layout.rank and mine.get(int(i)) is None:
            raise RowpairRefused(f"band extras: rank {layout.rank} owns row {i} but did not produce it")
        got = broadcast_tensordict(mine[int(i)] if src == layout.rank else None, src=src)
        extras[..., e, :, :].copy_(got.to(like.device))
        del got
    return extras


def gather_band_rows(x_loc, layout: Layout, W: int, extra_rows: Optional[Sequence[int]] = None, *, rows: Optional[int] = None):
    """Gather the diagonal band of half-width `W` and the full rows in `extra_rows`.

    `W` and `extra_rows` must be identical on every rank.
    """
    require_sharded(layout, "gather_band_rows")
    R, N = _check_shard(x_loc, layout, "gather_band_rows")
    W = int(W)
    if W < 0:
        raise RowpairRefused(f"gather_band_rows: W={W} must be >= 0")
    lead = tuple(int(s) for s in x_loc.shape[:-3])
    C = int(x_loc.shape[-1])
    tt = torch.arange(2 * W + 1, device=x_loc.device)
    band_loc = x_loc.new_empty(lead + (R, 2 * W + 1, C))
    for b0, b1, g0, g1 in iter_row_blocks(layout, _all_rows(layout, rows)):
        band_loc[..., b0:b1, :, :] = _band_block(x_loc[..., b0:b1, :, :], g0, W, N, tt)
    band = unshard_rows(band_loc, layout, dim=-3)
    del band_loc
    extra_rows = [int(i) for i in (extra_rows or [])]
    if not extra_rows:
        return band, None
    mine = {i: x_loc[..., i - layout.r0, :, :].contiguous() for i in extra_rows if layout.r0 <= i < layout.r1}
    return band, _bcast_extra_rows(mine, extra_rows, layout, band, N, C)


def pair_band_rows(proj_fn: Callable[[object], object], z_shard, layout: Layout, plan: "BandPlan", *, rows: Optional[int] = None):
    require_sharded(layout, "pair_band_rows")
    R, N = _check_shard(z_shard, layout, "pair_band_rows")
    if plan.N != N:
        raise RowpairRefused(f"pair_band_rows: plan.N={plan.N} does not match layout.N={N}")
    W = plan.W
    lead = tuple(int(s) for s in z_shard.shape[:-3])
    tt = torch.arange(2 * W + 1, device=z_shard.device)
    mine = {int(i): None for i in plan.extra_rows if layout.r0 <= int(i) < layout.r1}
    band_loc, C = None, None
    for b0, b1, g0, g1 in iter_row_blocks(layout, _all_rows(layout, rows)):
        zp = proj_fn(z_shard[..., b0:b1, :, :])
        if tuple(int(s) for s in zp.shape[:-1]) != lead + (b1 - b0, N):
            raise RowpairRefused(f"pair_band_rows: proj_fn returned {tuple(zp.shape)} for rows [{g0}, {g1})")
        C = int(zp.shape[-1])
        if band_loc is None:
            band_loc = zp.new_empty(lead + (R, 2 * W + 1, C))
        band_loc[..., b0:b1, :, :] = _band_block(zp, g0, W, N, tt)
        for i in mine:
            if g0 <= i < g1:
                mine[i] = zp[..., i - g0, :, :].contiguous()
        del zp
    band = unshard_rows(band_loc, layout, dim=-3)
    del band_loc
    if not plan.extra_rows:
        return band, None
    return band, _bcast_extra_rows(mine, plan.extra_rows, layout, band, N, C)


def band_lookup(band, extras, plan: BandPlan):
    """Gather pair features [F, nb, nq, nk, C] from the band and extra rows.

    Entries for invalid pairs hold unspecified values, so callers must mask them.
    """
    F_ = int(plan.q_idx.shape[0])
    band_f = band.reshape((F_,) + tuple(int(s) for s in band.shape[-3:]))
    bidx = torch.arange(F_, device=band.device, dtype=torch.long).view(-1, 1, 1, 1)
    out = band_f[bidx, plan.q_idx.unsqueeze(-1), plan.d_idx]
    if extras is not None:
        ex_f = extras.reshape((F_,) + tuple(int(s) for s in extras.shape[-3:]))
        sl = plan.slot[plan.q_idx].clamp(min=0)
        e = ex_f[bidx, sl.unsqueeze(-1), plan.k_idx.unsqueeze(-2)]
        out = torch.where(plan.in_band.unsqueeze(-1), out, e)
        del e
    elif bool(((~plan.in_band) & (plan.slot[plan.q_idx].unsqueeze(-1) >= 0)).any()):
        raise RowpairRefused("band_lookup: the plan has extra rows but extras is None")
    return out


_SYNC_COUNTS = {"guard": 0, "bcast": 0, "off": 0}


def sync_replicated(t, name: str = "diffusion_noise", *, mode: Optional[str] = None):
    """Check or enforce that a tensor is identical on all ranks."""
    m = (mode or os.environ.get(ENV_NOISE_SYNC, "guard")).strip().lower() or "guard"
    if m not in NOISE_SYNC_MODES:
        raise RowpairRefused(
            f"sync_replicated({name}): invalid {ENV_NOISE_SYNC} mode {m!r}, expected one of {NOISE_SYNC_MODES}"
        )
    _SYNC_COUNTS[m] += 1
    record_schedule(diff_noise_sync=m, diff_noise_sync_calls=",".join(f"{k}:{v}" for k, v in _SYNC_COUNTS.items() if v))
    if not is_dist():
        return t
    if m == "off":
        return t
    if m == "bcast":
        from .bcast import broadcast_tensordict

        got = broadcast_tensordict(t.contiguous(), src=0)
        if got is not t:
            t = got.to(t.device) if got.device != t.device else got
    from .trunk import guard_replicated

    guard_replicated(t, name)
    return t
