"""Run imports and other one-off work in a large stack chunk.

CPython 3.11 and 3.12 allocate frames in chunks, and calls across chunk boundaries can be slow.
"""

import sys
import time

PAD_SLOTS = 35000  # Enough dummy locals to force a large chunk.
_TRAMPOLINE = {}


def _trampoline(nslots=PAD_SLOTS):
    f = _TRAMPOLINE.get(nslots)
    if f is None:
        src = (
            "def _padded(fn, args, kwargs):\n    if 0:\n"
            + "".join("        _p%d = 0\n" % i for i in range(int(nslots)))
            + "    return fn(*args, **kwargs)\n"
        )
        ns = {}
        exec(compile(src, "<opt_core._pystack:trampoline>", "exec"), ns)  # noqa: S102
        f = _TRAMPOLINE[nslots] = ns["_padded"]
    return f


def padded_call(fn, *args, **kwargs):
    """Call `fn` from the padded trampoline frame when available, else directly."""
    if sys.version_info < (3, 11):
        return fn(*args, **kwargs)
    try:
        t = _trampoline()
    except Exception:  # pragma: no cover
        return fn(*args, **kwargs)
    return t(fn, args, kwargs)


def call_cost_here(n=2000):
    def leaf():
        return None

    best = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _i in range(n):
            leaf()
        best.append((time.perf_counter() - t0) / n * 1e6)
    best.sort()
    return best[1]


def import_padded(name):
    m = sys.modules.get(name)
    if m is not None:
        return m
    import importlib

    # Import torch first so CUDA extensions can find its libraries.
    if name.split(".")[0] != "torch" and "torch" not in sys.modules:
        import importlib.util

        try:
            has_torch = importlib.util.find_spec("torch") is not None
        except (ImportError, ValueError):
            has_torch = False
        if has_torch:
            guarded_import("torch")
    return guarded_import(name)


def forget(keys):
    """Unload `keys` unless any is a compiled module, since some abort on reinitialization."""
    import importlib.machinery

    # object.__getattribute__ avoids loading a lazy module.
    tables = [
        object.__getattribute__(m, "__dict__") for m in map(sys.modules.get, keys) if issubclass(type(m), type(sys))
    ]
    if any(isinstance(table.get("__loader__"), importlib.machinery.ExtensionFileLoader) for table in tables):
        return []
    for k in keys:
        sys.modules.pop(k, None)
    return keys


def sweep_orphans(name):
    """Remove submodules of `name` left behind by an earlier failed import of `name`.

    Those leftover submodules can break the next import attempt.
    """
    if name in sys.modules:
        return []
    return forget([k for k in list(sys.modules) if k.startswith(name + ".")])


def guarded_import(name):
    """Import `name` via `padded_call`, dropping `sys.modules` entries from a failed attempt.

    Nothing is dropped if any of those entries is a compiled module.
    """
    import importlib

    m = sys.modules.get(name)
    if m is not None:
        return m
    sweep_orphans(name)
    before = set(sys.modules)
    try:
        return padded_call(importlib.import_module, name)
    except BaseException:
        forget([k for k in list(sys.modules) if k not in before])
        importlib.invalidate_caches()
        raise
