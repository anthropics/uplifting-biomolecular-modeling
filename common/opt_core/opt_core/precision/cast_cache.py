"""Cached low-precision parameter copies and in-place casting of Linear layers.

The copies match what autocast would produce.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from . import PrecisionError, require_torch

_DTYPE_WORDS = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "fp32": "float32",
    "float32": "float32",
}


class PrecastMisuse(PrecisionError):
    """Raised when a pre-cast Linear gets a float input of another dtype outside autocast."""

    event = "precast_misuse"


def dtype_of(word, torch=None):
    torch = require_torch(torch)
    if isinstance(word, str):
        if word not in _DTYPE_WORDS:
            raise ValueError("dtype must be one of %s, got %r" % (sorted(_DTYPE_WORDS), word))
        return getattr(torch, _DTYPE_WORDS[word])
    return word


class CastCache:
    """Cache low-precision copies of long-lived tensors."""

    def __init__(self, name: str = "cast_cache", torch=None):
        self.name = name
        self._torch = torch
        self._entries: dict = {}
        self.hits = 0
        self.misses = 0
        self.refreshes = 0
        self.uncached = 0
        self.unsized = 0

    @staticmethod
    def _stamp(p):
        return (p.data_ptr(), p._version, p.dtype, tuple(p.shape), str(p.device))

    def get(self, p, dtype, transform: Optional[Callable] = None, pin: bool = False, key_extra=None):
        """Return `transform(p.detach().to(dtype))`, cached for Parameters and `pin`-marked tensors.

        Entries are keyed by the transform's code object, so pass `key_extra` when closures differ.
        """
        torch = require_torch(self._torch)
        dtype = dtype_of(dtype, torch)
        cacheable = pin or isinstance(p, torch.nn.Parameter) or getattr(p, "_opt_core_pinned", False)
        if not cacheable:
            self.uncached += 1
            t = p.detach().to(dtype)
            return transform(t) if transform is not None else t
        # Entries keep `p` alive so its id is not reused.
        key = (id(p), dtype, key_extra, getattr(transform, "__code__", transform))
        ent = self._entries.get(key)
        stamp = self._stamp(p)
        if ent is not None:
            holder, old_stamp, out = ent
            if holder is p and old_stamp == stamp:
                self.hits += 1
                return out
            self.refreshes += 1
        else:
            self.misses += 1
        t = p.detach().to(dtype)
        out = transform(t) if transform is not None else t
        self._entries[key] = (p, stamp, out)
        return out

    def clear(self) -> int:
        n = len(self._entries)
        self._entries.clear()
        return n

    def census(self) -> dict:
        nbytes = 0
        unsized = 0
        for _, _, out in self._entries.values():
            try:
                nbytes += out.numel() * out.element_size()
            except (AttributeError, TypeError):
                unsized += 1
        self.unsized = unsized
        return {
            "cache": self.name,
            "entries": len(self._entries),
            "bytes": nbytes,
            "hits": self.hits,
            "misses": self.misses,
            "refreshes": self.refreshes,
            "uncached": self.uncached,
            "unsized": unsized,
        }


def verify_identical(p, dtype, cache: Optional[CastCache] = None, torch=None) -> bool:
    """Return whether the cached copy is bit-identical to a fresh cast."""
    torch = require_torch(torch)
    dtype = dtype_of(dtype, torch)
    cached = (cache or CastCache("probe", torch)).get(p, dtype, pin=True)
    return bool(torch.equal(cached, p.detach().to(dtype)))


def _guard_hook(dtype, torch):
    def hook(module, args):
        if not args:
            return None
        x = args[0]
        if not hasattr(x, "dtype") or not x.is_floating_point() or x.dtype == dtype:
            return None
        dev = x.device.type
        try:
            on = torch.is_autocast_enabled(dev)
        except TypeError:  # Older torch has no device argument, so use the per-device functions.
            on = torch.is_autocast_enabled() if dev == "cuda" else torch.is_autocast_cpu_enabled()
        if on:
            return None
        raise PrecastMisuse(
            "pre-cast %s(%s) called outside autocast with a %s input. Exclude this module using the predicate "
            "argument, or run it under the same autocast context as the original code."
            % (type(module).__name__, dtype, x.dtype),
            module=type(module).__name__,
            weight_dtype=str(dtype),
            input_dtype=str(x.dtype),
        )

    return hook


def precast_linear_(
    root,
    dtype="bf16",
    predicate: Optional[Callable[[str, object], bool]] = None,
    types: Optional[Iterable] = None,
    guard: bool = True,
    torch=None,
) -> dict:
    """Convert selected Linear weights and biases to `dtype` in place, for inference only."""
    torch = require_torch(torch)
    dt = dtype_of(dtype, torch)
    kinds = tuple(types) if types is not None else (torch.nn.Linear,)
    try:
        from torch.nn.utils.parametrize import is_parametrized  # noqa: PLC0415
    except ImportError:

        def is_parametrized(module, tensor_name=None):
            return False

    n_mod = n_par = skipped = skipped_parametrized = 0
    b_before = b_after = 0
    converted = {}  # Keeps tied weights tied.
    for name, m in root.named_modules():
        if not isinstance(m, kinds):
            continue
        if predicate is not None and not predicate(name, m):
            skipped += 1
            continue
        touched = False
        for pname in ("weight", "bias"):
            p = getattr(m, pname, None)
            if p is None or not torch.is_floating_point(p) or p.dtype == dt:
                continue
            if is_parametrized(m, pname):
                skipped_parametrized += 1
                continue
            prev = converted.get(id(p))
            if prev is None or prev[0] is not p:
                b_before += p.numel() * p.element_size()
                with torch.no_grad():
                    q = torch.nn.Parameter(p.detach().to(dt), requires_grad=False)
                converted[id(p)] = (p, q)
                b_after += q.numel() * q.element_size()
                n_par += 1
            else:
                q = prev[1]
            setattr(m, pname, q)
            touched = True
        if touched:
            n_mod += 1
            if guard and not getattr(m, "_opt_core_precast_guard", False):
                m.register_forward_pre_hook(_guard_hook(dt, torch))
                m._opt_core_precast_guard = True
    return {
        "precast": str(dt).replace("torch.", ""),
        "modules": n_mod,
        "params": n_par,
        "bytes_before": b_before,
        "bytes_after": b_after,
        "guard": "on" if guard else "off",
        "skipped": skipped,
        "skipped_parametrized": skipped_parametrized,
    }


def pin(t):
    """Mark a long-lived non-Parameter tensor as cacheable."""
    t._opt_core_pinned = True
    return t
