"""Optimizations for recycling, sampling, seed batching and CUDA graphs in `big` mode.

A model adapter supplies the hook points listed in `HOOKS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from . import allocator, graph_gate
from .registry import Applied, Ctx, Refusal, off_ref, refuse, register, setting_ref

PARKS = ("host", "device")
DRAW_ORDERS = ("stock", "chunked")
GRAPH_POLICIES = ("off", "budget")

HOOKS: dict = {
    "recycle_carry": ("device", "carried"),
    "samples_per_pass": ("n_samples", "run", "generator", "device", "sample_dim"),
    "seed_batch": ("seeds", "capable"),
    "graph_capture": ("switch", "on_event"),
    "hoist_off": ("disable",),
}


class CkptError(RuntimeError):
    """Raised when a constraint is violated at run time."""


def _torch():
    import torch  # noqa: PLC0415  # Imported lazily so the module loads with only the standard library.

    return torch


def _is_cuda_device(device) -> bool:
    return device is not None and str(device).startswith("cuda")


def _applied(ctx: Optional[Ctx], lever: str) -> Optional[Applied]:
    """Return the optimization's `Applied` entry on the ctx record, or None if not applied."""
    rec = getattr(ctx, "record", None)
    if rec is None:
        return None
    for a in rec.applied:
        if a.lever == lever:
            return a
    return None


def _mark(ctx: Optional[Ctx], lever: str, detail: str) -> None:
    rec = getattr(ctx, "record", None)
    if rec is not None:
        rec.mark(lever, detail=detail)


def parse_bool(v: str) -> bool:
    s = str(v).strip().lower()
    if s in ("1", "true", "on", "yes"):
        return True
    if s in ("0", "false", "off", "no"):
        return False
    raise ValueError("expected 0 or 1")


class RecycleCarry:
    """Hold recycling state between iterations, optionally in pinned host memory.

    Delete unneeded tensors before calling `seam()`. It does not run garbage collection, so avoid
    reference cycles.
    """

    def __init__(
        self,
        ctx: Optional[Ctx],
        device,
        carried: Sequence[str],
        *,
        park: str,
        flush: bool = True,
        pin_max_gb: Optional[float] = None,
        tag: str = "recycle_carry",
    ):
        if park not in PARKS:
            raise CkptError(f"recycle_carry: park must be one of {PARKS} (got {park!r})")
        if flush and _cache_release_policy(ctx) != "per_stage":
            raise CkptError(
                "recycle_carry: flush=1 requires the cache_release optimization with policy per_stage, applied "
                "first. Set flush=0 to skip the cache release."
            )
        if isinstance(carried, str) or not carried:
            raise CkptError(f"recycle_carry: carried must be a non-empty sequence of tensor names, got {carried!r}")
        self.ctx, self.device, self.park, self.flush = ctx, device, park, bool(flush)
        self.carried = tuple(str(c) for c in carried)
        self._held: dict = {}
        self._park = None
        self.record: dict = {"park": park, "flush": self.flush, "carried": list(self.carried), "seams": [], "held": {}}
        if park == "host":
            from . import offload  # noqa: PLC0415

            if pin_max_gb is None:
                raise CkptError("recycle_carry: park=host requires pin_max_gb (the pinned memory budget in GiB)")
            dev = "cpu" if str(device) == "cpu" else str(device)
            self._park = offload.HostPark(
                offload.Settings(pin_max_gb=float(pin_max_gb), min_tokens=0, cols="rowloop", device=dev), tag=tag
            )
            self._park.check()
            self.record["pin_max_gb"] = float(pin_max_gb)

    def hold(self, **tensors) -> None:
        torch = _torch()
        for name, t in tensors.items():
            if name not in self.carried:
                raise CkptError(f"recycle_carry: {name!r} is not one of the carried tensors: {', '.join(self.carried)}")
            if not isinstance(t, torch.Tensor):
                raise CkptError(f"recycle_carry: carried {name!r} is not a tensor ({type(t).__name__})")
            t = t.detach()
            nbytes = t.numel() * t.element_size()
            if self._park is not None:
                t = t.contiguous()
                if name in self._park.tensors:
                    ht = self._park.tensors[name]
                    if tuple(t.shape) == ht.shape and t.dtype == ht.dtype:
                        st = self._park.streams
                        ht.put(t)  # Copy into the existing pinned buffer.
                        st.sync(st.compute())  # Wait for the copy so the caller can free `t`.
                    else:
                        self._park.release(name)
                        self._park.park(name, t)
                else:
                    self._park.park(name, t)
                self._held[name] = True
                self.record["held"][name] = {
                    "where": "host",
                    "bytes": nbytes,
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                }
            else:
                self._held[name] = t
                self.record["held"][name] = {
                    "where": str(t.device),
                    "bytes": nbytes,
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                }

    def get(self, name: str):
        if name not in self._held:
            raise CkptError(
                f"recycle_carry: {name!r} was never stored with hold() (stored: {sorted(self._held) or 'none'})"
            )
        if self._park is not None:
            return self._park.get(name).to_device()  # Copied on the compute stream, so ordered before later kernels.
        return self._held[name]

    def names(self) -> list:
        return sorted(self._held)

    def seam(self, cycle: int) -> dict:
        """Mark a recycle boundary, releasing the allocator cache if `flush` is set."""
        cuda = _is_cuda_device(self.device)
        before = allocator.counters(self.device) if cuda else None
        released = bool(allocator.release(self.ctx, "stage")) if self.flush else False
        after = allocator.counters(self.device) if cuda else None
        entry = {"cycle": int(cycle), "released": released, "before": before, "after": after, "held": self.names()}
        self.record["seams"].append(entry)
        _mark(self.ctx, "recycle_carry", f"seam cycle={cycle} released={released}")
        return entry

    def release(self) -> None:
        if self._park is not None:
            self._park.close()
            self.record["host_park"] = self._park.record()
        self._held.clear()
        self.record["released"] = True


def _cache_release_policy(ctx: Optional[Ctx]) -> Optional[str]:
    a = _applied(ctx, "cache_release")
    return None if a is None else a.settings.get("policy")


def _recycle_carry_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "recycle_carry"
    h = ctx.require(lever, "device", "carried")
    carried = h["carried"]
    if (
        isinstance(carried, str)
        or not isinstance(carried, (list, tuple))
        or not carried
        or not all(isinstance(c, str) for c in carried)
    ):
        return refuse(lever, "hooks.carried", f"carried must be a non-empty sequence of tensor names, got {carried!r}")
    dev = str(h["device"])
    if not (dev == "cpu" or _is_cuda_device(dev)):
        return refuse(lever, "hooks.device", f"device must be 'cpu', 'cuda' or 'cuda:<i>' (got {h['device']!r})")
    park = ctx.setting(lever, "park", None)
    if park is None:
        return refuse(
            lever,
            "park",
            f"park is not set: set {setting_ref(lever, 'park')} to host (saves memory) or device (cache "
            "release only, for diagnostics)",
        )
    if park not in PARKS:
        return refuse(lever, "park", f"park must be one of {PARKS} (got {park!r})")
    flush = ctx.setting(lever, "flush", True, cast=parse_bool)
    pin_max_gb = ctx.setting(lever, "pin_max_gb", None, cast=float)
    if park == "host":
        if pin_max_gb is None or isinstance(pin_max_gb, bool) or not float(pin_max_gb) > 0:
            return refuse(
                lever,
                "pin_max_gb",
                f"park=host requires {setting_ref(lever, 'pin_max_gb')} > 0 (the pinned memory budget in GiB)",
            )
        if _is_cuda_device(dev) and not _torch().cuda.is_available():
            return refuse(lever, "pin", "pinned host memory requires CUDA (torch.cuda.is_available() is False)")
        from . import offload  # noqa: PLC0415

        try:
            offload.HostPark(
                offload.Settings(pin_max_gb=float(pin_max_gb), min_tokens=0, cols="rowloop", device=dev), tag=lever
            ).check()
        except offload.OffloadRefusal as r:
            return refuse(
                lever,
                f"host_park.{r.name}",
                r.reason,
                **{k: v for k, v in r.details.items() if isinstance(v, (str, int, float, bool))},
            )
    if flush:
        if not _is_cuda_device(dev):
            return refuse(
                lever,
                "flush",
                f"flush=1 requires a CUDA device, got {dev!r} (set flush=0 to disable the cache release)",
            )
        policy = _cache_release_policy(ctx)
        if policy != "per_stage":
            return refuse(
                lever,
                "flush",
                "flush=1 requires the cache_release optimization with policy per_stage, applied first (found: "
                f"{policy or 'not applied'}). Set {setting_ref('cache_release', 'policy')} = per_stage, or set flush=0",
            )
    return None


@register(
    "recycle_carry",
    family="ckpt",
    exact="bitwise",
    exact_reason="the carried tensors are copied, not recomputed, and the cache release frees only cached blocks",
    applies=_recycle_carry_applies,
    description=(
        "keeps only the state carried between recycling iterations, optionally in pinned host memory (park=host), "
        "and frees the allocator cache between them"
    ),
    preconditions=("hooks.device", "hooks.carried", "park", "pin_max_gb", "pin", "host_park", "flush"),
    settings=("park", "pin_max_gb", "flush"),
)
def recycle_carry(ctx: Ctx) -> Applied:
    h = ctx.require("recycle_carry", "device", "carried")
    park = ctx.setting("recycle_carry", "park", None)
    flush = ctx.setting("recycle_carry", "flush", True, cast=parse_bool)
    pin_max_gb = ctx.setting("recycle_carry", "pin_max_gb", None, cast=float)
    carry = RecycleCarry(ctx, h["device"], h["carried"], park=park, flush=flush, pin_max_gb=pin_max_gb)
    ctx.hooks.setdefault("recycle_carry", {})["carry"] = carry  # Handle used by the adapter's recycle loop.
    notes = []
    if park == "device":
        notes.append(
            "park=device only releases the cache between recycling iterations and does not lower peak memory. Use "
            "park=host to save memory."
        )
    return Applied(
        lever="recycle_carry",
        settings={
            "carried": list(h["carried"]),
            "park": park,
            "flush": flush,
            "pin_max_gb": pin_max_gb if park == "host" else None,
            "stock": False,
            "seams": carry.record["seams"],
        },
        sites=("hooks.carry",),
        notes=notes,
        undo=carry.release,
    )


def carry_of(ctx: Ctx) -> RecycleCarry:
    """Return the installed `RecycleCarry`, or raise `CkptError` if there is none."""
    c = ctx.hook("recycle_carry", "carry")
    if not isinstance(c, RecycleCarry):
        raise CkptError("recycle_carry is not applied on this ctx (no carry installed)")
    return c


def sample_chunks(n_samples: int, k: int) -> list:
    """Split `n_samples` into consecutive slices of at most `k`."""
    n, k = int(n_samples), int(k)
    if n < 1 or k < 1:
        raise CkptError(f"samples_per_pass: n_samples and k must be >= 1 (got {n}, {k})")
    return [slice(i, min(i + k, n)) for i in range(0, n, k)]


class StockOrderDraws:
    """Reproduce the unchunked RNG stream when diffusion samples run in chunks.

    Each draw is made at the full batch shape and sliced to the chunk along `sample_dim`.
    """

    def __init__(self, generator=None, device=None, sample_dim: int = 0):
        torch = _torch()
        self.generator = generator
        self.device = (
            device if device is not None else (generator.device if generator is not None else torch.device("cpu"))
        )
        self.sample_dim = int(sample_dim)
        self._state = self._get_state()
        self.census: list = []
        self.end_states: list = []
        self._current: Optional[list] = None

    def _get_state(self):
        torch = _torch()
        if self.generator is not None:
            return self.generator.get_state()
        if str(self.device).startswith("cuda"):
            return torch.cuda.get_rng_state(self.device)
        return torch.get_rng_state()

    def _set_state(self, state) -> None:
        torch = _torch()
        if self.generator is not None:
            self.generator.set_state(state)
        elif str(self.device).startswith("cuda"):
            torch.cuda.set_rng_state(state, self.device)
        else:
            torch.set_rng_state(state)

    def rewind(self) -> None:
        self._set_state(self._state)
        self.open_chunk()

    def open_chunk(self) -> None:
        self._current = []
        self.census.append(self._current)

    def close_chunk(self) -> None:
        self.end_states.append(self._get_state())

    def draw(self, fn: Callable[[], Any], chunk: slice):
        if self._current is None:
            raise CkptError("samples_per_pass: draw() called before rewind() or open_chunk()")
        full = fn()
        self._current.append((tuple(full.shape), str(full.dtype)))
        return full.narrow(self.sample_dim, chunk.start, chunk.stop - chunk.start)

    def census_consistent(self) -> bool:
        return all(c == self.census[0] for c in self.census[1:]) if self.census else True

    def end_states_equal(self) -> bool:
        torch = _torch()
        return all(torch.equal(s, self.end_states[0]) for s in self.end_states[1:]) if self.end_states else True


def _cat_outputs(outs: Sequence, dim: int):
    torch = _torch()
    first = outs[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(list(outs), dim=dim)
    if isinstance(first, Mapping):
        keys = list(first)
        for o in outs[1:]:
            if list(o) != keys:
                raise CkptError(f"samples_per_pass: chunk outputs differ in keys: {keys} vs {list(o)}")
        return {k: _cat_outputs([o[k] for o in outs], dim) for k in keys}
    if isinstance(first, (tuple, list)):
        n = len(first)
        for o in outs[1:]:
            if len(o) != n:
                raise CkptError(f"samples_per_pass: chunk outputs differ in length: {n} vs {len(o)}")
        return type(first)(_cat_outputs([o[i] for o in outs], dim) for i in range(n))
    raise CkptError(f"samples_per_pass: cannot concatenate chunk outputs of type {type(first).__name__}")


def run_chunks(
    n_samples: int,
    k: int,
    run: Callable[[slice, StockOrderDraws], Any],
    *,
    generator=None,
    device=None,
    draw_order: str = "stock",
    sample_dim: int = 0,
    record: Optional[dict] = None,
):
    """Run `run(chunk, draws)` over sample chunks and concatenate outputs along `sample_dim`."""
    if draw_order not in DRAW_ORDERS:
        raise CkptError(f"samples_per_pass: draw_order must be one of {DRAW_ORDERS} (got {draw_order!r})")
    chunks = sample_chunks(n_samples, k)
    draws = StockOrderDraws(generator=generator, device=device, sample_dim=sample_dim)
    outs = []
    for chunk in chunks:
        if draw_order == "stock":
            draws.rewind()
        else:
            draws.open_chunk()
        outs.append(run(chunk, draws))
        draws.close_chunk()
        if draw_order == "stock":
            if not draws.census_consistent():
                raise CkptError(
                    f"samples_per_pass: random draws differ at chunk {chunk}: {draws.census[-1]} vs {draws.census[0]}. "
                    "Every chunk must make the same full-size draws in the same order."
                )
            if not draws.end_states_equal():
                raise CkptError(
                    f"samples_per_pass: RNG end state differs at chunk {chunk}, so a random draw was made outside "
                    "draws.draw. Route every batch-shaped draw through draws.draw."
                )
    if record is not None:
        census = (
            {
                "draws_per_chunk": [len(c) for c in draws.census],
                "consistent": draws.census_consistent(),
                "end_states_equal": draws.end_states_equal(),
            }
            if draw_order == "stock"
            else None
        )
        record.update({"chunks": [[c.start, c.stop] for c in chunks], "draw_order": draw_order, "census": census})
    return _cat_outputs(outs, sample_dim)


_run_chunks = run_chunks


def run_sample_chunks(
    ctx: Ctx,
    run: Optional[Callable[[slice, StockOrderDraws], Any]] = None,
    *,
    n_samples: Optional[int] = None,
    generator=None,
    device=None,
    sample_dim: Optional[int] = None,
):
    """Run the diffusion sampler in chunks if `samples_per_pass` is applied, else in one pass."""
    a = _applied(ctx, "samples_per_pass")
    run = ctx.hook("samples_per_pass", "run") if run is None else run
    n = ctx.hook("samples_per_pass", "n_samples") if n_samples is None else n_samples
    generator = ctx.hook("samples_per_pass", "generator") if generator is None else generator
    device = ctx.hook("samples_per_pass", "device") if device is None else device
    sample_dim = ctx.hook("samples_per_pass", "sample_dim", 0) if sample_dim is None else sample_dim
    if run is None or n is None:
        raise CkptError("samples_per_pass: run_sample_chunks needs run and n_samples (hooks or arguments)")
    if a is None:
        return run_chunks(
            int(n), int(n), run, generator=generator, device=device, draw_order="stock", sample_dim=int(sample_dim)
        )
    rec: dict = {}
    k, order = int(a.settings["k"]), str(a.settings["draw_order"])
    out = run_chunks(
        int(n), k, run, generator=generator, device=device, draw_order=order, sample_dim=int(sample_dim), record=rec
    )
    a.settings["last_pass"] = rec
    _mark(ctx, "samples_per_pass", f"n={n} k={k} chunks={len(rec['chunks'])} draw_order={order}")
    return out


def _samples_per_pass_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "samples_per_pass"
    h = ctx.require(lever, "n_samples", "run")
    n = h["n_samples"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        return refuse(lever, "hooks.n_samples", f"n_samples must be an int >= 1 (got {n!r})")
    if not callable(h["run"]):
        return refuse(
            lever,
            "hooks.run",
            "run must be a callable run(chunk, draws) that runs the model's sampler on one chunk of samples",
        )
    k = ctx.setting(lever, "k", None, cast=int)
    if k is None:
        return refuse(lever, "k", f"k is not set: set {setting_ref(lever, 'k')} to the number of samples per pass")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        return refuse(lever, "k", f"k must be an int >= 1 (got {k!r})")
    if k >= n:
        return refuse(
            lever,
            "k",
            f"k={k} >= N={n} runs all samples in one pass, like the original code. Disable the optimization "
            f"({off_ref(lever)}) or set k < N",
        )
    order = ctx.setting(lever, "draw_order", "stock")
    if order not in DRAW_ORDERS:
        return refuse(lever, "draw_order", f"draw_order must be one of {DRAW_ORDERS} (got {order!r})")
    sample_dim = ctx.hook(lever, "sample_dim", 0)
    if isinstance(sample_dim, bool) or not isinstance(sample_dim, int):
        return refuse(lever, "hooks.sample_dim", f"sample_dim must be an int (got {sample_dim!r})")
    return None


@register(
    "samples_per_pass",
    family="chunk",
    exact="measured",
    exact_reason=(
        "with draw_order=stock, kernel selection on the smaller batch may change results slightly, and with "
        "draw_order=chunked the random stream is reordered, so results differ within seed-to-seed variation"
    ),
    applies=_samples_per_pass_applies,
    description=(
        "runs the diffusion head on k < N samples at a time, keeping the original random draw order "
        "unless draw_order=chunked"
    ),
    preconditions=("hooks.n_samples", "hooks.run", "k", "draw_order", "hooks.sample_dim"),
    settings=("k", "draw_order"),
)
def samples_per_pass(ctx: Ctx) -> Applied:
    n = int(ctx.hook("samples_per_pass", "n_samples"))
    k = int(ctx.setting("samples_per_pass", "k", None, cast=int))
    order = ctx.setting("samples_per_pass", "draw_order", "stock")
    if order == "stock":
        why = (
            "draw_order=stock: the random draws match the original code, but kernel selection on the smaller batch "
            "may change results slightly"
        )
    else:
        why = (
            "draw_order=chunked: chunk-shaped draws reorder the random stream, so results differ from the original "
            "code within seed-to-seed variation"
        )
    notes = ["with draw_order=stock, the order of random draws is checked after every chunk"]
    return Applied(
        lever="samples_per_pass",
        settings={
            "n_samples": n,
            "k": k,
            "draw_order": order,
            "sample_dim": int(ctx.hook("samples_per_pass", "sample_dim", 0)),
            "stock": False,
        },
        sites=("hooks.run",),
        exact_reason=why,
        notes=notes,
    )


def seed_batches(seeds: Sequence[int], k: int) -> list:
    """Split `seeds` into consecutive batches of at most `k`, keeping their order."""
    seeds = list(seeds)
    k = int(k)
    if k < 1:
        raise CkptError(f"seed_batch: k must be >= 1 (got {k})")
    return [seeds[i : i + k] for i in range(0, len(seeds), k)]


def seed_batch_plan(ctx: Ctx, seeds: Optional[Sequence[int]] = None) -> list:
    """Return the seed batches, with one seed per batch if `seed_batch` is off."""
    seeds = list(ctx.hook("seed_batch", "seeds") if seeds is None else seeds)
    a = _applied(ctx, "seed_batch")
    if a is None:
        return seed_batches(seeds, 1)
    plan = seed_batches(seeds, int(a.settings["k"]))
    _mark(ctx, "seed_batch", f"seeds={len(seeds)} k={a.settings['k']} batches={len(plan)}")
    return plan


def _seed_batch_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "seed_batch"
    h = ctx.require(lever, "seeds", "capable")
    seeds = h["seeds"]
    if isinstance(seeds, (str, bytes)) or not isinstance(seeds, (list, tuple)) or not seeds:
        return refuse(lever, "hooks.seeds", f"seeds must be a non-empty sequence (got {seeds!r})")
    k = ctx.setting(lever, "k", None, cast=int)
    if k is None:
        return refuse(
            lever, "k", f"k is required: set {setting_ref(lever, 'k')} to the number of seeds per pass (>= 2)"
        )
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        return refuse(lever, "k", f"k must be an int >= 2 (got {k!r})")
    if k == 1:
        return refuse(
            lever,
            "k",
            f"k=1 runs one seed per pass, like the original code. Disable the optimization ({off_ref(lever)}) or "
            "set k >= 2",
        )
    if not h["capable"]:
        return refuse(
            lever,
            "hooks.capable",
            "k >= 2 requires a model runner that batches seeds on independent RNG streams, but capable is False",
        )
    return None


@register(
    "seed_batch",
    family="ckpt",
    exact="measured",
    exact_reason=(
        "expected to be bitwise identical (each seed has its own random stream) but not yet verified, since batching "
        "may select different kernels. The batched stage uses k times as much memory"
    ),
    applies=_seed_batch_applies,
    description="k >= 2 seeds per pass, in the original order (off by default)",
    preconditions=("hooks.seeds", "hooks.capable", "k"),
    settings=("k",),
)
def seed_batch(ctx: Ctx) -> Applied:
    seeds = list(ctx.hook("seed_batch", "seeds"))
    k = int(ctx.setting("seed_batch", "k", None, cast=int))
    return Applied(
        lever="seed_batch",
        settings={"k": k, "n_seeds": len(seeds), "batches": seed_batches(seeds, k), "stock": False},
        sites=("hooks.seeds",),
    )


@dataclass
class GraphPolicy:
    """Decide whether a site may capture a CUDA graph for a given token count.

    `on` captures everything, `off` captures nothing, and `budget` captures inputs of at most
    `budget` tokens.
    """

    policy: str = "on"
    budget: Optional[int] = None
    on_event: Optional[Callable[[str, int], None]] = None
    ctx: Optional[Ctx] = None
    events: dict = field(default_factory=dict)
    _seen: set = field(default_factory=set)

    def __post_init__(self):
        if self.policy not in ("on",) + GRAPH_POLICIES:
            raise CkptError(f"graph_capture: policy must be one of {('on',) + GRAPH_POLICIES} (got {self.policy!r})")
        if self.policy == "budget" and (
            isinstance(self.budget, bool) or not isinstance(self.budget, int) or self.budget < 1
        ):
            raise CkptError(
                f"graph_capture: policy budget requires budget to be an int >= 1 (tokens), got {self.budget!r}"
            )

    @property
    def cap(self) -> Optional[int]:
        """Return the token cap for `graph_gate`: None for no cap, 0 to disable capture."""
        return None if self.policy == "on" else (int(self.budget) if self.policy == "budget" else 0)

    def decision(self, site: str, tokens: int) -> "graph_gate.GateDecision":
        return graph_gate.decide(int(tokens), self.cap, name="graph")

    def admit(self, site: str, tokens: int) -> bool:
        ok = self.decision(site, tokens).capture
        if not ok:
            self.events[site] = self.events.get(site, 0) + 1
            if (site, int(tokens)) not in self._seen:
                self._seen.add((site, int(tokens)))
                if self.on_event is not None:
                    self.on_event(site, int(tokens))
        _mark(self.ctx, "graph_capture", f"{site}:{tokens} {'captured' if ok else 'eager'}")
        return ok

    def describe(self) -> str:
        return self.policy if self.policy != "budget" else f"budget:{self.budget}"


def _graph_capture_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "graph_capture"
    h = ctx.require(lever, "switch")
    if not callable(h["switch"]):
        return refuse(
            lever,
            "hooks.switch",
            "switch must be a callable switch(policy) that applies the GraphPolicy to the kit's CUDA graph capture",
        )
    policy = ctx.setting(lever, "policy", "off")
    if policy not in GRAPH_POLICIES:
        return refuse(
            lever,
            "policy",
            f"policy must be one of {GRAPH_POLICIES}, got {policy!r} (to keep the original capture policy, disable "
            f"the optimization: {off_ref(lever)})",
        )
    budget = ctx.setting(lever, "budget", None, cast=int)
    if policy == "budget" and (budget is None or isinstance(budget, bool) or budget < 1):
        return refuse(
            lever, "budget", f"policy budget requires {setting_ref(lever, 'budget')} = <tokens >= 1>, got {budget!r}"
        )
    on_event = ctx.hook(lever, "on_event")
    if on_event is not None and not callable(on_event):
        return refuse(lever, "hooks.on_event", "on_event must be a callable on_event(site, tokens) or not set")
    return None


@register(
    "graph_capture",
    family="setting",
    exact="measured",
    exact_reason="expected to be bitwise identical (the eager path runs the same kernels), not yet verified",
    applies=_graph_capture_applies,
    description=(
        "sets the CUDA graph capture policy (off, or budget:<tokens> to capture only inputs up to that size) and "
        "counts skipped captures per site"
    ),
    preconditions=("hooks.switch", "policy", "budget", "hooks.on_event"),
    settings=("policy", "budget"),
    scope="process",
)
def graph_capture(ctx: Ctx) -> Applied:
    policy = ctx.setting("graph_capture", "policy", "off")
    budget = ctx.setting("graph_capture", "budget", None, cast=int)
    pol = GraphPolicy(
        policy=policy,
        budget=budget if policy == "budget" else None,
        on_event=ctx.hook("graph_capture", "on_event"),
        ctx=ctx,
    )
    switch = ctx.hook("graph_capture", "switch")
    switch(pol)
    ctx.hooks.setdefault("graph_capture", {})["policy_object"] = pol

    def undo():
        switch(GraphPolicy(policy="on", ctx=ctx))

    return Applied(
        lever="graph_capture",
        settings={"policy": policy, "budget": pol.budget, "stock": False, "graphs": False},
        sites=("hooks.switch",),
        undo=undo,
    )


def _hoist_off_applies(ctx: Ctx) -> Optional[Refusal]:
    h = ctx.require("hoist_off", "disable")
    if not callable(h["disable"]):
        return refuse(
            "hoist_off",
            "hooks.disable",
            "disable must be a callable disable() that turns off the sampler's hoist cache and returns a restore "
            "callable or None",
        )
    return None


@register(
    "hoist_off",
    family="setting",
    exact="measured",
    exact_reason=(
        "expected to be bitwise identical (the same values are recomputed each step with the same "
        "kernels), not yet verified"
    ),
    applies=_hoist_off_applies,
    description="turns off the sampler's cache of step-invariant (hoisted) values through the adapter's disable()",
    preconditions=("hooks.disable",),
    settings=(),
    scope="process",
)
def hoist_off(ctx: Ctx) -> Applied:
    restore = ctx.hook("hoist_off", "disable")()
    return Applied(
        lever="hoist_off",
        settings={"hoist": "off", "stock": False},
        sites=("hooks.disable",),
        undo=restore if callable(restore) else None,
        notes=["hoist cache disabled"],
    )
