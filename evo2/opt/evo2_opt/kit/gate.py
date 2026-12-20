"""Send model forward passes to optimized or upstream code, and free per-shape buffers."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading

from evo2_opt import is_verbose

PREFIX = "[evo2-kit]"


def decide_route(B: int, L: int, inference_params_dict, padding_mask) -> tuple[str, str | None]:
    """Return (route, reason), sending cached generation and padded forwards to upstream code."""
    if inference_params_dict is not None:
        return "stock", "inference_params|this call uses a generation cache"
    if padding_mask is not None:
        return "stock", "padding_mask|a padding mask was given"
    return "kit", None


class Gate:
    def __init__(self, counter):
        self.counter = counter
        self._local = threading.local()
        self.announced: set = set()
        self.log = sys.stderr
        self.default, self.objection = "kit", None  # Default code path, and the reason to force upstream code, if any.

    @property
    def mode(self) -> str:
        return getattr(self._local, "mode", self.default)

    @contextlib.contextmanager
    def passthrough(self, reason: str):
        tag = reason.split("|", 1)[0]
        self.counter["gate_passthrough"] += 1
        self.counter[f"passthrough:{tag}"] += 1
        if tag not in self.announced:
            self.announced.add(tag)
            # Unless verbose, skip this message for cached generation, which has its own optimizations.
            if is_verbose() or tag != "inference_params":
                level = "" if tag in ("inference_params", "padding_mask", "hooks", "failed") else "WARNING: "
                print(
                    f"{PREFIX} {level}Using the original forward pass: {reason.partition('|')[2]}.",
                    file=self.log,
                    flush=True,
                )
        prev = self.mode
        self._local.mode = "stock"
        try:
            yield
        finally:
            self._local.mode = prev

    @contextlib.contextmanager
    def using(self, mode: str):
        prev = self.mode
        self._local.mode = mode
        try:
            yield
        finally:
            self._local.mode = prev

    def kit(self):
        self.counter["gate_kit"] += 1
        return self.using("kit")


def gated(gate: Gate, kit_fn, stock_fn, name: str):
    """Return a wrapper that calls `stock_fn` in passthrough mode, else `kit_fn`."""

    @functools.wraps(kit_fn)
    def wrapper(*args, **kwargs):
        if gate.mode == "stock":
            return stock_fn(*args, **kwargs)
        return kit_fn(*args, **kwargs)

    wrapper.__kit_fn__ = kit_fn
    wrapper.__stock_fn__ = stock_fn
    wrapper.__gated_name__ = name
    wrapper.__wrapped_stock__ = stock_fn
    return wrapper


class ShapeManager:
    """Free buffers tied to the input shape (B, L) when it changes.

    Empties the CUDA cache on `devices` after a release so the next shape can use that memory.
    """

    def __init__(self, stores: dict, counter, devices=(), empty_cache=None, model_stores: dict | None = None):
        self.stores = dict(stores)
        self.model_stores = dict(model_stores or {})
        self.counter = counter
        self.devices = list(devices)
        self.empty_cache = empty_cache
        self.shape: tuple[int, int] | None = None
        self.live = False
        self.releases = 0
        self.full_releases = 0

    def ensure(self, B: int, L: int) -> bool:
        """If the shape changed from a previous one, free the buffers and return True."""
        new = (int(B), int(L))
        if self.shape == new:
            return False
        released = self.shape is not None
        if released:
            self.release()
        self.shape = new
        self.live = True
        return released

    def release(self, full: bool = False) -> None:
        for name, rel in self.stores.items():
            rel()
        self.releases += 1
        self.counter["shape_release"] += 1
        if full:
            for name, rel in self.model_stores.items():
                rel()
            self.full_releases += 1
            self.counter["full_release"] += 1
            self.live = False
        if self.devices:
            import torch

            empty = self.empty_cache or torch.cuda.empty_cache
            for d in self.devices:
                with torch.cuda.device(d) if torch.cuda.is_available() else contextlib.nullcontext():
                    empty()

    def reset(self) -> None:
        self.shape = None


def route_forward(orig_forward, gate: Gate, manager: ShapeManager, decide):
    """Wrap StripedHyena.forward to pick optimized or upstream code per call.

    Buffers are freed before an upstream call to leave it the GPU memory.
    """

    @functools.wraps(orig_forward)
    def forward(self, x, inference_params_dict=None, padding_mask=None, *args, **kwargs):
        B, L = int(x.shape[0]), int(x.shape[1])
        route, reason = (
            ("stock", gate.objection) if gate.objection else decide(self, B, L, inference_params_dict, padding_mask)
        )
        if route == "kit":
            manager.ensure(B, L)
            with gate.kit():
                return orig_forward(self, x, inference_params_dict, padding_mask, *args, **kwargs)
        if manager.shape is not None or manager.live:
            manager.release(full=True)
            manager.reset()
        with gate.passthrough(reason):
            return orig_forward(self, x, inference_params_dict, padding_mask, *args, **kwargs)

    forward.gate, forward.manager = gate, manager
    forward.__wrapped_stock__ = orig_forward
    forward.__gated_name__ = "StripedHyena.forward"
    return forward


def forward_gate(orig_forward, gate: Gate, manager: ShapeManager):
    """Wrap `orig_forward` so `decide_route` picks optimized or upstream code per call."""
    return route_forward(orig_forward, gate, manager, lambda model, B, L, ip, pm: decide_route(B, L, ip, pm))
