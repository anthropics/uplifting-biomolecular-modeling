"""Helpers that reproduce upstream's random numbers under CUDA-graph capture and batched sampling.

To position per-item streams, `philox_increment` runs one upstream draw on a fresh probe generator
and reads the offset it consumed.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, asdict
from typing import Any, Callable, Iterable, List, Optional, Sequence

RNG_NONE, RNG_OUTSIDE, RNG_INSIDE = "rng-none", "rng-outside", "rng-inside"
CONTRACTS = (RNG_NONE, RNG_OUTSIDE, RNG_INSIDE)


class RngContractUnsupported(RuntimeError):
    """Raised when PyTorch or the device lacks a required RNG feature."""


@dataclass
class RngLedger:
    checkpoints: int = 0
    restores: int = 0
    registered: int = 0
    registered_default_auto: int = 0
    forks: int = 0
    repositions: int = 0
    cursor_swaps: int = 0
    increments_measured: int = 0
    refusals: int = 0

    def evidence_fields(self) -> dict:
        return asdict(self)


_LEDGER = RngLedger()


def ledger() -> RngLedger:
    return _LEDGER


def default_generator(device: Any = None):
    import torch

    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise RngContractUnsupported(
                f"default_generator: device {dev} is not a CUDA device (the CPU default generator is "
                "torch.default_generator)"
            )
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.default_generators[idx]


def _resolve(generators: Iterable, device: Any = None) -> list:
    out = []
    for g in generators:
        out.append(default_generator(device) if g is None else g)
    return out


@contextlib.contextmanager
def generator_checkpoint(generators: Iterable, device: Any = None, ledger: Optional[RngLedger] = None):
    """Restore the listed generators to their entry state on exit.

    A `None` entry means the device's default generator.
    """
    led = ledger or _LEDGER
    gens = _resolve(generators, device)
    states = [g.get_state() for g in gens]
    led.checkpoints += 1
    try:
        yield gens
    finally:
        for g, st in zip(gens, states):
            g.set_state(st)
        led.restores += 1


def register_generators(
    graph: Any, generators: Iterable, device: Any = None, ledger: Optional[RngLedger] = None
) -> list:
    """Register generators with `graph` before capture so replays advance them as eager calls do.

    If `graph` has no `register_generator_state`, default generators are accepted because PyTorch
    registers them itself when capture begins.
    """
    led = ledger or _LEDGER
    raw = list(generators)
    gens = _resolve(raw, device)
    reg = getattr(graph, "register_generator_state", None)
    if reg is None:
        explicit = [g for given, g in zip(raw, gens) if given is not None and not _is_default_generator(g)]
        if explicit:
            led.refusals += 1
            raise RngContractUnsupported(
                "this PyTorch version's CUDAGraph is missing register_generator_state, so capture with "
                f"{len(explicit)} explicit generator(s) is not supported"
            )
        led.registered_default_auto += len(gens)
        return gens
    for g in gens:
        reg(g)
        led.registered += 1
    return gens


def _is_default_generator(g) -> bool:
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return any(g is d for d in torch.cuda.default_generators)
    except Exception:  # noqa: BLE001
        return False


def train_mode_modules(modules: Iterable, limit: Optional[int] = None) -> List[str]:
    """Return names of modules in training mode."""
    out: List[str] = []
    for m in modules:
        walker = getattr(m, "named_modules", None)
        items = walker() if callable(walker) else [(getattr(m, "__class__", type(m)).__name__, m)]
        for name, sub in items:
            if getattr(sub, "training", False):
                out.append(name or sub.__class__.__name__)
                if limit is not None and len(out) >= limit:
                    return out
    return out


def capture_contract_gate(
    contract: str, modules: Iterable = (), name: str = "capture_contract", ledger: Optional[RngLedger] = None
):
    """Reject training-mode modules in a capture unless the contract is `RNG_INSIDE`."""
    from opt_core.gates import Gate

    led = ledger or _LEDGER
    if contract not in CONTRACTS:
        led.refusals += 1
        return Gate(
            name=name, ok=False, reason=f"invalid capture contract {contract!r}, expected one of {', '.join(CONTRACTS)}"
        )
    training = train_mode_modules(modules, limit=64)
    details = {"contract": contract, "train_mode_modules": training[:8], "n_train_mode_modules": len(training)}
    if training and contract != RNG_INSIDE:
        led.refusals += 1
        shown = ", ".join(training[:5]) + ("…" if len(training) > 5 else "")
        return Gate(
            name=name,
            ok=False,
            details=details,
            reason=(
                f"capture region has {len(training)} module(s) in training mode ({shown}) under contract "
                f"{contract}, so random draws may differ from eager mode. Use {RNG_INSIDE} and register the "
                "generators, or call eval()"
            ),
        )
    return Gate(name=name, ok=True, details=details)


def offsets_moved(generators: Iterable, fn: Callable[[], Any], device: Any = None):
    """Run `fn()` and report which generators it advanced."""
    gens = _resolve(generators, device)
    before = [_position(g) for g in gens]
    result = fn()
    after = [_position(g) for g in gens]
    moved = [(i, b, a) for i, (b, a) in enumerate(zip(before, after)) if not _same_position(b, a)]
    return result, moved


def _position(g):
    get_offset = getattr(g, "get_offset", None)
    if callable(get_offset):
        try:
            return ("offset", int(get_offset()))
        except Exception:  # noqa: BLE001 — CPU generators raise on get_offset
            pass
    return ("state", _state_bytes(g.get_state()))


def _state_bytes(s) -> bytes:
    if hasattr(s, "numpy"):
        t = s.cpu() if hasattr(s, "cpu") else s
        return t.numpy().tobytes()
    if isinstance(s, (bytes, bytearray)):
        return bytes(s)
    return repr(s).encode("utf-8")


def _same_position(a, b) -> bool:
    return a == b


def positioned_generator(device: Any, seed: int, offset: int = 0):
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    if offset:
        if not callable(getattr(g, "set_offset", None)):
            raise RngContractUnsupported(
                f"positioned_generator: generator on {device} does not support Philox offsets (set_offset), "
                f"cannot set offset {offset}"
            )
        g.set_offset(int(offset))
    return g


def philox_increment(draw: Callable[[Any], Any], device: Any, seed: int = 0, ledger: Optional[RngLedger] = None) -> int:
    """Return the Philox offset consumed by one call of `draw` on a fresh generator.

    `draw` must use the same random ops, shapes and dtypes as the real call, since offsets depend on them.
    """
    led = ledger or _LEDGER
    g = positioned_generator(device, seed, 0)
    if not callable(getattr(g, "get_offset", None)):
        led.refusals += 1
        raise RngContractUnsupported(
            f"philox_increment: generator on {device} is missing get_offset, so Philox offsets cannot "
            "be measured on this device"
        )
    draw(g)
    led.increments_measured += 1
    return int(g.get_offset())


def fork_at_offsets(seed: int, offsets: Sequence[int], device: Any, ledger: Optional[RngLedger] = None) -> list:
    """Create generators seeded with `seed`, one at each Philox offset in `offsets`."""
    led = ledger or _LEDGER
    gens = [positioned_generator(device, seed, int(off)) for off in offsets]
    led.forks += len(gens)
    return gens


def reposition(
    generator: Any, base_offset: int, n_calls: int, increment: int, ledger: Optional[RngLedger] = None
) -> int:
    led = ledger or _LEDGER
    if not callable(getattr(generator, "set_offset", None)):
        led.refusals += 1
        raise RngContractUnsupported("reposition: generator has no set_offset (not a CUDA Philox generator)")
    target = int(base_offset) + int(n_calls) * int(increment)
    generator.set_offset(target)
    led.repositions += 1
    return target


class StreamCursors:
    """Keep one RNG state per item and swap it into a shared generator.

    Initial states should differ, or all items produce the same random stream.
    """

    def __init__(
        self, generator: Any, initial_states: Sequence[Any], device: Any = None, ledger: Optional[RngLedger] = None
    ):
        if not len(initial_states):
            raise ValueError("StreamCursors needs one initial state per item")
        self._gen = default_generator(device) if generator is None else generator
        self._led = ledger or _LEDGER
        self._states = [_clone_state(st) for st in initial_states]

    def __len__(self) -> int:
        return len(self._states)

    @contextlib.contextmanager
    def item(self, i: int):
        outer = self._gen.get_state()
        self._gen.set_state(self._states[i])
        self._led.cursor_swaps += 1
        try:
            yield self._gen
        finally:
            self._states[i] = _clone_state(self._gen.get_state())
            self._gen.set_state(outer)

    def states(self) -> list:
        return [_clone_state(st) for st in self._states]


def _clone_state(s):
    clone = getattr(s, "clone", None)
    return clone() if callable(clone) else s
