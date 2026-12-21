"""Cache positional and rotary tables, and detect reallocated caches.

A CUDA graph records addresses, so it reads freed memory if a cache is reallocated after capture.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

from ..report import kv


class PinDrift(RuntimeError):
    """Raised when a table has been reallocated or was not built in advance."""


def fingerprint(value: Any) -> Tuple:
    if hasattr(value, "data_ptr") and hasattr(value, "shape"):
        return (
            "tensor",
            int(value.data_ptr()),
            tuple(int(s) for s in value.shape),
            str(getattr(value, "dtype", None)),
            str(getattr(value, "device", None)),
        )
    if isinstance(value, (tuple, list)):
        return ("seq",) + tuple(fingerprint(v) for v in value)
    if isinstance(value, dict):
        return ("map",) + tuple((k, fingerprint(v)) for k, v in sorted(value.items(), key=lambda kv_: repr(kv_[0])))
    return ("object", id(value))


def default_key(*args, **kwargs) -> Hashable:
    """Return a call's cache key, keying tensors by shape, dtype and device."""

    def one(a):
        if hasattr(a, "shape") and hasattr(a, "dtype"):
            return ("tensor", tuple(int(s) for s in a.shape), str(a.dtype), str(getattr(a, "device", None)))
        return a

    return tuple(one(a) for a in args) + tuple(sorted((k, one(v)) for k, v in kwargs.items()))


class ResidentTables:
    """Cache the tables that `builder` returns, building each key once."""

    def __init__(
        self, builder: Callable[..., Any], key_fn: Optional[Callable[..., Hashable]] = None, name: str = "tables"
    ):
        self.builder = builder
        self.key_fn = key_fn or default_key
        self.name = str(name)
        self._tables = {}
        self._pins = {}
        self.frozen = False
        self.counters = {"built": 0, "hits": 0, "refused": 0}

    def get(self, *args, **kwargs) -> Any:
        key = self.key_fn(*args, **kwargs)
        if key in self._tables:
            self.counters["hits"] += 1
            return self._tables[key]
        if self.frozen:
            self.counters["refused"] += 1
            raise PinDrift(
                f"{self.name}: cannot build a table for {key!r} after freeze() (already built: "
                f"{sorted(repr(k) for k in self._tables)}). Build it before CUDA graph capture."
            )
        value = self.builder(*args, **kwargs)
        self._tables[key] = value
        self._pins[key] = fingerprint(value)
        self.counters["built"] += 1
        return value

    def keys(self) -> List[Hashable]:
        return list(self._tables)

    def freeze(self) -> dict:
        """Stop building new tables. Call before the first graph capture."""
        self.frozen = True
        return self.census()

    def assert_pinned(self) -> None:
        for key, want in self._pins.items():
            now = fingerprint(self._tables[key])
            if now != want:
                raise PinDrift(f"{self.name}: table {key!r} changed after it was built: expected {want}, got {now}")

    def clear(self) -> None:
        self._tables.clear()
        self._pins.clear()
        self.frozen = False

    def census(self) -> dict:
        return {
            "name": self.name,
            "built": self.counters["built"],
            "hits": self.counters["hits"],
            "refused": self.counters["refused"],
            "frozen": self.frozen,
            "keys": [repr(k) for k in self._tables],
        }

    def line_fields(self) -> Dict[str, str]:
        return {
            "tables": f"{self.name}:{self.counters['built']}built/{self.counters['hits']}hits",
            "frozen": str(int(self.frozen)),
        }

    def line(self) -> str:
        return kv(*self.line_fields().items())


def find_modules(model: Any, attrs: Sequence[str]) -> List[Tuple[str, Any]]:
    attrs = tuple(attrs)
    if not attrs:
        raise ValueError("find_modules: attrs must list at least one cache attribute")
    return [(n, m) for n, m in model.named_modules() if any(hasattr(m, a) for a in attrs)]


class LazyCachePins:
    """Detect reallocation of a model's lazily built caches after `pin()`."""

    def __init__(
        self,
        modules: Iterable[Tuple[str, Any]],
        attrs: Sequence[str],
        extra: Sequence[str] = (),
        name: str = "lazy_caches",
    ):
        self.modules = list(modules)
        self.attrs = tuple(attrs)
        self.extra = tuple(extra)
        self.name = str(name)
        if not self.modules:
            raise ValueError(f"{self.name}: no modules found with any of the attributes {self.attrs}")
        if not self.attrs:
            raise ValueError(f"{self.name}: attrs must list at least one cache attribute")
        self.pinned = None
        self.checks = 0

    def snapshot(self) -> List[Dict[str, Any]]:
        out = []
        for path, m in self.modules:
            extra = {e: getattr(m, e, None) for e in self.extra}
            for a in self.attrs:
                t = getattr(m, a, None)
                if t is None or not hasattr(t, "data_ptr"):
                    continue
                rec = {
                    "module": path,
                    "attr": a,
                    "data_ptr": int(t.data_ptr()),
                    "shape": tuple(int(s) for s in t.shape),
                    "dtype": str(getattr(t, "dtype", None)),
                    "device": str(getattr(t, "device", None)),
                }
                rec.update(extra)
                out.append(rec)
        return out

    def pin(
        self,
        prebuild: Optional[Callable[[], Any]] = None,
        min_len: Optional[int] = None,
        len_attr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if prebuild is not None:
            prebuild()
        snap = self.snapshot()
        if not snap:
            raise PinDrift(f"{self.name}: no tensors found in attributes {self.attrs} of {len(self.modules)} modules")
        if min_len is not None:
            if not len_attr or len_attr not in self.extra:
                raise ValueError(f"{self.name}: min_len requires len_attr to be one of extra={self.extra}")
            short = sorted({r["module"] for r in snap if r.get(len_attr) is None or int(r[len_attr]) < int(min_len)})
            if short:
                raise PinDrift(f"{self.name}: caches were not built to the minimum length {min_len} in modules {short}")
        self.pinned = snap
        return snap

    def assert_pinned(self) -> None:
        """Raise `PinDrift` if a watched cache was reallocated. Call before every graph replay."""
        if self.pinned is None:
            raise PinDrift(f"{self.name}: assert_pinned() called before pin()")
        self.checks += 1
        now = self.snapshot()
        if len(now) != len(self.pinned):
            raise PinDrift(f"{self.name}: found {len(now)} cache tensors, expected {len(self.pinned)}")
        for w, n in zip(self.pinned, now):
            for k in w:
                if n.get(k) != w[k]:
                    raise PinDrift(
                        f"{self.name}: {k} of {w['module']}.{w['attr']} changed from {w[k]!r} to {n.get(k)!r} after "
                        "pin(). Possible causes: a longer input, .to() or a dtype change."
                    )

    def census(self) -> dict:
        return {
            "name": self.name,
            "modules": len(self.modules),
            "pins": len(self.pinned or []),
            "checks": self.checks,
            "pinned": self.pinned is not None,
        }

    def line_fields(self) -> Dict[str, str]:
        return {"pins": f"{self.name}:{len(self.pinned or [])}", "checks": str(self.checks)}

    def line(self) -> str:
        return kv(*self.line_fields().items())
