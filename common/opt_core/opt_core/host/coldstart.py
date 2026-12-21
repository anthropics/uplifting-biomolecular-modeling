"""Build models without redundant weight initialization and load checkpoints via mmap."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import importlib.util
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, List, Mapping, Optional

from .events import HostEvent, HostRefused, require

LEVER = "host.coldstart"

_INIT_NAMES = (
    "uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_", "dirac_", "xavier_uniform_",
    "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_", "sparse_",
)


@dataclass
class ColdstartReport:
    form: str
    skipped_inits: int = 0
    keys: int = 0
    missing: List[str] = field(default_factory=list)
    unexpected: List[str] = field(default_factory=list)
    load_s: float = 0.0

    def evidence(self) -> dict:
        return {
            "lever": LEVER,
            "form": self.form,
            "skipped_inits": self.skipped_inits,
            "keys": self.keys,
            "missing": len(self.missing),
            "unexpected": len(self.unexpected),
            "load_s": round(self.load_s, 2),
        }

    def active_line(self, tag: str, name: str = "F6.weights_residency_init", origin: str = "core") -> str:
        ev = self.evidence()
        return HostEvent(LEVER, "ACTIVE", "", {k: v for k, v in ev.items() if k != "lever"}).lever_line(
            tag, name, origin
        )


class _Counter:
    def __init__(self) -> None:
        self.n = 0


@contextlib.contextmanager
def no_init() -> Iterator[_Counter]:
    """Replace `torch.nn.init` functions with no-ops and count the skipped calls.

    The patch is global, so do not build models from concurrent threads.
    """
    torch = require(LEVER, "torch")
    init = torch.nn.init
    counter = _Counter()
    saved = {}

    def make_noop(name):
        def noop(tensor, *args, **kwargs):
            counter.n += 1
            return tensor

        noop.__name__ = name
        return noop

    for name in _INIT_NAMES:
        if hasattr(init, name):
            saved[name] = getattr(init, name)
            setattr(init, name, make_noop(name))
    try:
        yield counter
    finally:
        for name, fn in saved.items():
            setattr(init, name, fn)


@contextlib.contextmanager
def meta_init() -> Iterator[None]:
    torch = require(LEVER, "torch", "2.0")
    with torch.device("meta"):
        yield


def _left_on_meta(module) -> List[str]:
    out = [n for n, p in module.named_parameters() if p.device.type == "meta"]
    out += [n for n, b in module.named_buffers() if b is not None and b.device.type == "meta"]
    return out


def materialize(module, state_dict: Mapping[str, Any], *, strict_unexpected: bool = False) -> ColdstartReport:
    """Load weights into a meta-device module, raising on missing keys or leftover meta tensors."""
    require(LEVER, "torch", "2.1")
    t0 = time.perf_counter()
    result = module.load_state_dict(state_dict, strict=False, assign=True)
    missing, unexpected = sorted(result.missing_keys), sorted(result.unexpected_keys)
    rep = ColdstartReport("meta", 0, len(state_dict) - len(unexpected), missing, unexpected, time.perf_counter() - t0)
    _refuse_if_partial(rep, strict_unexpected)
    left = _left_on_meta(module)
    if left:
        raise HostRefused(
            LEVER,
            "left_on_meta",
            n=len(left),
            first=left[0],
            hint="construct under no_init() instead: these tensors are not in the checkpoint",
        )
    return rep


def load_total(
    module,
    state_dict: Mapping[str, Any],
    *,
    form: str = "no_init",
    skipped_inits: int = 0,
    strict_unexpected: bool = False,
) -> ColdstartReport:
    """Load a state dict, raising HostRefused if any key is missing.

    Under `no_init`, a missing key would leave its tensor uninitialized.
    """
    require(LEVER, "torch")
    t0 = time.perf_counter()
    result = module.load_state_dict(state_dict, strict=False)
    missing, unexpected = sorted(result.missing_keys), sorted(result.unexpected_keys)
    rep = ColdstartReport(
        form, skipped_inits, len(state_dict) - len(unexpected), missing, unexpected, time.perf_counter() - t0
    )
    _refuse_if_partial(rep, strict_unexpected)
    return rep


def _refuse_if_partial(rep: ColdstartReport, strict_unexpected: bool) -> None:
    if rep.missing:
        raise HostRefused(LEVER, "missing_keys", form=rep.form, n=len(rep.missing), first=rep.missing[0])
    if strict_unexpected and rep.unexpected:
        raise HostRefused(LEVER, "unexpected_keys", form=rep.form, n=len(rep.unexpected), first=rep.unexpected[0])


def mmap_state_dict(path: str, *, weights_only: bool = True) -> Mapping[str, Any]:
    """Memory-map a zipfile-format checkpoint onto the CPU."""
    torch = require(LEVER, "torch", "2.1")
    import zipfile

    if not zipfile.is_zipfile(path):
        raise HostRefused(LEVER, "not_zipfile", path=path)
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=weights_only)
    except TypeError as exc:
        raise HostRefused(
            LEVER, "too_old:torch", found=getattr(torch, "__version__", "0"), need="2.1", error=type(exc).__name__
        )


def state_digest(module, *, include_buffers: bool = True) -> str:
    """Return a SHA-256 hash of the parameters and, by default, buffers."""
    torch = require(LEVER, "torch")
    h = hashlib.sha256()
    items = list(module.named_parameters())
    if include_buffers:
        items += [(n, b) for n, b in module.named_buffers() if b is not None]
    for name, t in sorted(items, key=lambda kv: kv[0]):
        ten = t.detach()
        if ten.device.type == "meta":
            raise HostRefused(LEVER, "left_on_meta", first=name)
        ten = ten.cpu().contiguous()
        h.update(name.encode())
        h.update((str(ten.dtype) + "|" + ",".join(map(str, ten.shape))).encode())
        raw = ten.reshape(-1).view(torch.uint8) if ten.numel() else ten.new_empty((0,), dtype=torch.uint8)
        h.update(raw.numpy().tobytes())
    return h.hexdigest()


def lazy_import(name: str):
    """Return module `name`, deferring its import until first attribute access."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        raise ImportError(f"no module named {name!r}")
    loader = importlib.util.LazyLoader(spec.loader)
    spec.loader = loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def fast_exit(code: int = 0, *, synced: Iterable[str] = ()) -> None:
    """Fsync `synced` paths, run atexit hooks, flush stdio, then exit without interpreter teardown.

    Call only after all outputs are written.
    """
    for path in synced:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    try:
        atexit._run_exitfuncs()
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
    os._exit(int(code))
