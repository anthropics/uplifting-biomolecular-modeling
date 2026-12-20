"""Count a class's live instances, to detect models built before optimizations are enabled.

Wraps `cls.__new__`, or hooks the module's import if it is not loaded yet. The wrapper copies
`__init__`'s signature so `inspect.signature(cls)` stays unchanged.
"""

from __future__ import annotations

import functools
import inspect
import sys
import weakref
from typing import Optional

_COUNTERS: dict = {}


def _entry(module_name: str, class_name: str) -> dict:
    return _COUNTERS.setdefault((module_name, class_name), {"state": None, "finder": None})


def _class(module_name: str, class_name: str) -> Optional[type]:
    m = sys.modules.get(module_name)
    if m is None:
        return None
    cls = getattr(m, class_name, None)
    return cls if isinstance(cls, type) else None


def _is_instance_of(o, cls: type) -> bool:
    """Return `isinstance(o, cls)`, treating dead weak proxies as non-instances."""
    try:
        return isinstance(o, cls)
    except ReferenceError:
        return False


def _count_instances_of(entry: dict, cls: type, seed_from_gc: bool = False) -> bool:
    """Wrap `cls.__new__` to count new instances.

    Return False if it can't be wrapped.
    """
    st = entry["state"]
    if st is not None and st["cls"] is cls:
        return st["wrapped"]
    live: "weakref.WeakSet" = weakref.WeakSet()
    state = {"cls": cls, "wrapped": False, "live": live, "built": 0, "weakref": True, "gc_seeded": None}
    entry["state"] = state
    orig_new = cls.__new__

    @functools.wraps(orig_new)
    def __new__(klass, *args, **kwargs):
        obj = orig_new(klass) if orig_new is object.__new__ else orig_new(klass, *args, **kwargs)
        state["built"] += 1
        try:
            live.add(obj)
        except TypeError:
            state["weakref"] = False
        return obj

    if "__new__" not in cls.__dict__:
        try:
            __new__.__signature__ = inspect.signature(cls.__init__)
        except (TypeError, ValueError):
            pass
    try:
        cls.__new__ = staticmethod(__new__)
    except (TypeError, AttributeError):
        state["live"] = None
        return False
    if seed_from_gc:
        import gc

        n = 0
        for o in gc.get_objects():
            if _is_instance_of(o, cls):
                n += 1
                try:
                    live.add(o)
                except TypeError:
                    state["weakref"] = False
        state["gc_seeded"] = n
    state["wrapped"] = True
    return True


class _ClassFinder:
    """Meta-path finder that wraps the class once its module has been executed."""

    def __init__(self, module_name: str, class_name: str):
        self.module_name = module_name
        self.class_name = class_name
        self.armed = True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != self.module_name:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        self.armed = False
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            self.remove()
            cls = getattr(module, self.class_name, None)
            if isinstance(cls, type):
                _count_instances_of(_entry(self.module_name, self.class_name), cls)

        spec.loader.exec_module = exec_module
        return spec

    def remove(self) -> None:
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


def register_instance_counter(module_name: str, class_name: str) -> dict:
    """Start counting instances of `module_name.class_name` and return `instance_check()`."""
    entry = _entry(module_name, class_name)
    cls = _class(module_name, class_name)
    if cls is not None:
        _count_instances_of(entry, cls, seed_from_gc=True)
    elif entry["finder"] is None or entry["finder"] not in sys.meta_path:
        f = _ClassFinder(module_name, class_name)
        sys.meta_path.insert(0, f)
        entry["finder"] = f
    return instance_check(module_name, class_name)


def instance_check(module_name: str, class_name: str) -> dict:
    """Return instance counts and how the live count was obtained."""
    cls = _class(module_name, class_name)
    if cls is None:
        return {"n": 0, "method": "none", "built": 0}
    st = _entry(module_name, class_name)["state"]
    same = st is not None and st["cls"] is cls
    if same and st["wrapped"] and st["weakref"]:
        return {"n": len(st["live"]), "method": "counted", "built": st["built"]}
    import gc

    return {
        "n": sum(1 for o in gc.get_objects() if _is_instance_of(o, cls)),
        "method": "gc",
        "built": st["built"] if same else 0,
    }


def counter_note(module_name: str, class_name: str) -> Optional[str]:
    """Return why instances are counted by a gc scan, or None."""
    st = _entry(module_name, class_name)["state"]
    if st is None:
        return None
    if not st["wrapped"]:
        return f"{class_name} instances are counted by a gc scan: the class could not be wrapped"
    if not st["weakref"]:
        return f"{class_name} instances are counted by a gc scan: the class does not support weak references"
    return None
