"""Faster encoder for OpenFold3's confidence JSON files that produces identical text.

With `indent` set, `json.dumps` uses the pure-Python encoder. The fast encoder renders 1-D and 2-D
numeric arrays row by row and encodes other values with a line-by-line port of `_make_iterencode`.
"""

import atexit
import os
import sys
import threading
import time
from json.encoder import INFINITY, encode_basestring, encode_basestring_ascii
from typing import Any, Dict, Optional

CONFIGURABLE = ("PREFIX", "ENV", "ENV_ROUTE", "M_WRITER", "ENCODER_ATTR")
PREFIX = "[of3-opt/fastjson]"
ENV = ""
ENV_ROUTE = ""
M_WRITER = ""
ENCODER_ATTR = "NumpyEncoder"
VALUES = ("1",)
ROUTES = ("fast", "stock")
MARK = "_of3opt_fastjson"


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False, "state": "off", "reason": "", "route": "fast", "patched": 0, "served": 0, "stock": 0,
    "fallback": 0, "fallback_by": {}, "arrays": 0, "bytes": 0, "seconds": 0.0, "selftest": "-",
}
_LOCK = threading.Lock()
_ATEXIT = {"registered": False}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k: str, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    import os

    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def route(environ=None) -> str:
    import os

    environ = os.environ if environ is None else environ
    v = ((environ.get(ENV_ROUTE) if ENV_ROUTE else "") or "").strip() or "fast"
    if v not in ROUTES:
        raise ValueError(f"{ENV_ROUTE}={v!r} is not one of {'|'.join(ROUTES)}")
    return v


def serving() -> bool:
    return bool(STATE["installed"]) and STATE["state"] == "on"


def census_line() -> str:
    fb = ",".join("%s:%d" % kv for kv in sorted(STATE["fallback_by"].items()))
    return (
        f"{PREFIX} LEVER name=fastjson state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" route={STATE['route']} patched={STATE['patched']} served={STATE['served']} "
        f"fallback={STATE['fallback']} stock={STATE['stock']} arrays={STATE['arrays']} bytes={STATE['bytes']} "
        f"s={STATE['seconds']:.2f}" + (f" fallback_by={fb}" if fb else "")
    )


class _Generic(Exception):
    """Raised when the fast path cannot handle an input."""


def encode_like(enc, o, stats: Optional[dict] = None) -> str:
    """Return the same text as the base encoder's `encode` with `indent` set.

    Uses a port of `json.encoder._make_iterencode` (CPython 3.9–3.13) with 1-D and 2-D numeric
    arrays rendered row by row. Raises `_Generic` or another exception for unsupported input.
    """
    indent = enc.indent
    if indent is None:
        raise _Generic("indent_none")
    if not isinstance(indent, str):
        indent = " " * indent
    markers: Optional[dict] = {} if enc.check_circular else None
    _encoder = encode_basestring_ascii if enc.ensure_ascii else encode_basestring
    item_sep, key_sep = enc.item_separator, enc.key_separator
    if not isinstance(item_sep, str) or not isinstance(key_sep, str):
        raise _Generic("separators")
    sort_keys, skipkeys, allow_nan, default = enc.sort_keys, enc.skipkeys, enc.allow_nan, enc.default
    _frepr, _irepr = float.__repr__, int.__repr__
    np = sys.modules.get("numpy")
    ndarray = np.ndarray if np is not None else None
    chunks = []
    emit = chunks.append

    def floatstr(x):
        if x != x:
            text = "NaN"
        elif x == INFINITY:
            text = "Infinity"
        elif x == -INFINITY:
            text = "-Infinity"
        else:
            return _frepr(x)
        if not allow_nan:
            raise _Generic("allow_nan")
        return text

    def array_text(a, level):
        kind = a.dtype.kind
        if a.ndim not in (1, 2) or a.size == 0 or kind not in "fiu":
            raise _Generic("shape_or_kind")
        bad = None
        if kind == "f":
            fin = np.isfinite(a)
            if not bool(fin.all()):
                bad = (~fin) if a.ndim == 1 else (~fin.all(axis=1))
        lst = default(a)  # Upstream's list conversion, which may round.
        if not isinstance(lst, list) or len(lst) != a.shape[0]:
            return None, lst
        rep = _frepr if kind == "f" else _irepr
        nl1 = "\n" + indent * (level + 1)
        try:
            if a.ndim == 1:
                body = (item_sep + nl1).join(
                    map(floatstr, lst) if bad is not None and bool(bad.any()) else map(rep, lst)
                )
                return "[" + nl1 + body + "\n" + indent * level + "]", lst
            nl2 = "\n" + indent * (level + 2)
            sep_e = item_sep + nl2
            rows = []
            for i, row in enumerate(lst):
                if not isinstance(row, list) or len(row) != a.shape[1]:
                    return None, lst
                rows.append(
                    "["
                    + nl2
                    + (
                        sep_e.join(map(floatstr, row))
                        if bad is not None and bool(bad[i])
                        else sep_e.join(map(rep, row))
                    )
                    + nl1
                    + "]"
                )
            return "[" + nl1 + (item_sep + nl1).join(rows) + "\n" + indent * level + "]", lst
        except TypeError:  # Elements are not plain Python numbers, so use the generic path.
            return None, lst

    def enc_list(lst, level):
        if not lst:
            emit("[]")
            return
        if markers is not None:
            mid = id(lst)
            if mid in markers:
                raise _Generic("circular")
            markers[mid] = lst
        if indent is not None:
            level += 1
            nl = "\n" + indent * level
            sep = item_sep + nl
            emit("[" + nl)
        else:
            nl = None
            sep = item_sep
            emit("[")
        first = True
        for v in lst:
            if first:
                first = False
            else:
                emit(sep)
            enc_value(v, level)
        if nl is not None:
            level -= 1
            emit("\n" + indent * level)
        emit("]")
        if markers is not None:
            del markers[mid]

    def enc_dict(dct, level):
        if not dct:
            emit("{}")
            return
        if markers is not None:
            mid = id(dct)
            if mid in markers:
                raise _Generic("circular")
            markers[mid] = dct
        emit("{")
        if indent is not None:
            level += 1
            nl = "\n" + indent * level
            isep = item_sep + nl
            emit(nl)
        else:
            nl = None
            isep = item_sep
        first = True
        items = sorted(dct.items()) if sort_keys else dct.items()
        for key, value in items:
            if isinstance(key, str):
                pass
            elif isinstance(key, float):
                key = floatstr(key)
            elif key is True:
                key = "true"
            elif key is False:
                key = "false"
            elif key is None:
                key = "null"
            elif isinstance(key, int):
                key = _irepr(key)
            elif skipkeys:
                continue
            else:
                raise _Generic("key_type")
            if first:
                first = False
            else:
                emit(isep)
            emit(_encoder(key))
            emit(key_sep)
            enc_value(value, level)
        if nl is not None:
            level -= 1
            emit("\n" + indent * level)
        emit("}")
        if markers is not None:
            del markers[mid]

    def enc_value(o, level):
        if isinstance(o, str):
            emit(_encoder(o))
        elif o is None:
            emit("null")
        elif o is True:
            emit("true")
        elif o is False:
            emit("false")
        elif isinstance(o, int):
            emit(_irepr(o))
        elif isinstance(o, float):
            emit(floatstr(o))
        elif isinstance(o, (list, tuple)):
            enc_list(o, level)
        elif isinstance(o, dict):
            enc_dict(o, level)
        else:
            if markers is not None:
                mid = id(o)
                if mid in markers:
                    raise _Generic("circular")
                markers[mid] = o
            if ndarray is not None and isinstance(o, ndarray):
                try:
                    text, converted = array_text(o, level)
                except _Generic:
                    text, converted = None, default(o)
                if text is not None:
                    emit(text)
                    if stats is not None:
                        _count(stats, "arrays")
                else:
                    enc_value(converted, level)
            else:
                enc_value(default(o), level)
            if markers is not None:
                del markers[mid]

    enc_value(o, 0)
    return "".join(chunks)


def make_encoder_class(base):
    """Return a subclass of `base` whose `encode` has a fast path for indented output."""

    class FastJSONEncoder(base):
        def encode(self, o):
            if isinstance(o, str) or self.indent is None:
                return base.encode(self, o)
            if STATE["route"] != "fast":
                with _LOCK:
                    STATE["stock"] += 1
                return base.encode(self, o)
            t0 = time.perf_counter()
            stats: Dict[str, int] = {}
            try:
                text = encode_like(self, o, stats)
                key = None
            except Exception as e:  # noqa: BLE001  # Fall back to the base encoder, which raises its own errors.
                key = (str(e) or "generic") if isinstance(e, _Generic) else type(e).__name__
                text = base.encode(self, o)
            dt = time.perf_counter() - t0
            with _LOCK:
                if key is None:
                    STATE["served"] += 1
                else:
                    STATE["fallback"] += 1
                    _count(STATE["fallback_by"], key)
                STATE["arrays"] += stats.get("arrays", 0)
                STATE["bytes"] += len(text)
                STATE["seconds"] += dt
            return text

    FastJSONEncoder.__name__ = FastJSONEncoder.__qualname__ = f"{base.__name__}_fastjson"
    setattr(FastJSONEncoder, MARK, base)
    return FastJSONEncoder


def selftest(patched, base) -> Optional[str]:
    """Return None if `patched` matches `base` on a probe without falling back, else a reason."""
    import json

    np = sys.modules.get("numpy")
    if np is None:
        try:
            import numpy as np  # noqa: F811
        except Exception:  # noqa: BLE001
            return "numpy_absent"
    f32 = np.arange(12, dtype=np.float32).reshape(3, 4) / np.float32(7.0)
    f32[1, 2] = np.nan
    f32[2, 0] = np.inf
    f32[2, 3] = -np.inf
    probe = {
        "avg_plddt": np.float32(87.125),
        "gpde": np.float64(0.4567891234),
        "ptm": np.array(0.83, dtype=np.float32),
        "iptm": 0.1,
        "chain_ptm": {"A": np.float32(0.5), "B": np.float32(1e-8)},
        "chain_pair_iptm": {"A": {"B": np.float32(1e16)}, "B": {"A": np.float32(-0.0)}},
        "plddt": (np.arange(5, dtype=np.float32) * np.float32(10.03)),
        "pde": f32,
        "pae": f32.astype(np.float64) * 1e-7,
        "ints": np.arange(6, dtype=np.int64).reshape(2, 3) - 3,
        "u8": np.arange(3, dtype=np.uint8),
        "flags": np.array([True, False]),
        "half": np.array([0.1, 65504.0], dtype=np.float16),
        "empty_rows": np.zeros((2, 0), dtype=np.float32),
        "empty": [],
        "none": None,
        "t": True,
        "f": False,
        "big": -123456789012345678901234567890,
        "s": "ch\u00e2in \u2192 \"q\"\n\t\\",
        "nested": [[1, 2.5, [None, "x"]], (), {}],
        "d3": np.zeros((1, 2, 2), dtype=np.float32),
        7: "int key",
        2.5: "float key",
        None: "none key",
        True: "bool key",
    }
    keep = {
        k: (dict(STATE[k]) if isinstance(STATE[k], dict) else STATE[k])
        for k in ("served", "stock", "fallback", "fallback_by", "arrays", "bytes", "seconds", "route")
    }
    STATE["route"] = "fast"
    try:
        for kw in (
            {"indent": 4},
            {"indent": 2, "sort_keys": False, "ensure_ascii": False},
            {"indent": "\t"},
            {"indent": 4, "separators": (", ", ":  ")},
        ):
            want = json.dumps(probe, cls=base, **kw)
            got = json.dumps(probe, cls=patched, **kw)
            if want != got:
                return "selftest_mismatch"
        if STATE["fallback"] != keep["fallback"] or STATE["served"] != keep["served"] + 4:
            return "selftest_fallback"
        sortable = {"b": 1, "a": {"d": f32, "c": 2}}
        if json.dumps(sortable, cls=base, indent=4, sort_keys=True) != json.dumps(
            sortable, cls=patched, indent=4, sort_keys=True
        ):
            return "selftest_mismatch_sorted"
    except Exception as e:  # noqa: BLE001
        return f"selftest_error:{type(e).__name__}"
    finally:
        with _LOCK:  # Keep self-test calls out of the run statistics.
            STATE.update(keep)
    return None


def patch_writer_module(mod) -> bool:
    """Replace the writer's encoder with the fast subclass if it passes the self-test.

    Returns True if the module is patched, now or already.
    """
    base = getattr(mod, ENCODER_ATTR, None)
    if base is None:
        STATE.update(state="refused", reason=f"no_encoder:{M_WRITER}.{ENCODER_ATTR}")
        _log(f"{M_WRITER}.{ENCODER_ATTR} not found. Falling back to the original JSON writer.")
        return False
    if getattr(base, MARK, None) is not None:
        STATE.update(patched=1, state="on", reason="")
        return True
    patched = make_encoder_class(base)
    why = selftest(patched, base)
    STATE["selftest"] = "ok" if why is None else why
    if why is not None:
        STATE.update(state="refused", reason=why)
        _log(
            f"The fast encoder output differs from {M_WRITER}.{ENCODER_ATTR} on the self-test input ({why}). Falling "
            "back to the original JSON writer."
        )
        return False
    setattr(mod, ENCODER_ATTR, patched)
    STATE.update(patched=1, state="on", reason="")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"installed: {M_WRITER}.{ENCODER_ATTR} replaced by {patched.__name__} (route={STATE['route']})")
    return True


class _WriterFinder:
    """Import hook that patches the writer module right after it executes."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != M_WRITER:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self or type(finder).__name__ == type(self).__name__:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            try:
                patch_writer_module(module)
            except Exception as e:  # noqa: BLE001
                STATE.update(state="refused", reason=f"patch_error:{type(e).__name__}")
                _log(
                    f"Patching {M_WRITER} failed with {type(e).__name__}: {e}. Falling back to "
                    "the original JSON writer."
                )

        spec.loader.exec_module = exec_module
        return spec


FINDER = _WriterFinder()


def install(environ=None) -> dict:
    """Patch the writer now, or when it is imported, if the environment enables it."""
    import os

    environ = os.environ if environ is None else environ
    if STATE["installed"]:
        return STATE
    try:
        if not requested(environ):
            return STATE
        if not M_WRITER:
            raise RuntimeError(
                f"{PREFIX} is not configured for a model: the kit adapter must call configure(M_WRITER=) before install"
            )
        STATE["route"] = route(environ)
    except ValueError as e:
        STATE.update(installed=True, state="refused", reason="bad_word:" + str(e).split("=", 1)[0])
        _log(f"{e}. Falling back to the original JSON writer.")
        if not _ATEXIT["registered"]:
            atexit.register(
                lambda: (STATE["fallback"] or os.environ.get("MODEL_OPT_VERBOSE") == "1")
                and sys.stderr.write(census_line() + "\n")
            )
            _ATEXIT["registered"] = True
        return STATE
    STATE.update(installed=True, state="armed", reason="")
    mod = sys.modules.get(M_WRITER)
    if mod is not None:
        patch_writer_module(mod)
    else:
        sys.meta_path[:] = [f for f in sys.meta_path if f is FINDER or type(f).__name__ != type(FINDER).__name__]
        if FINDER not in sys.meta_path:
            sys.meta_path.insert(0, FINDER)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(f"armed: {M_WRITER}.{ENCODER_ATTR} will be patched when the model imports it (route={STATE['route']})")
    if not _ATEXIT["registered"]:
        atexit.register(
            lambda: (STATE["fallback"] or os.environ.get("MODEL_OPT_VERBOSE") == "1")
            and sys.stderr.write(census_line() + "\n")
        )
        _ATEXIT["registered"] = True
    return STATE


def uninstall() -> None:
    """Remove the import hook and restore the original encoder class."""
    try:
        sys.meta_path.remove(FINDER)
    except ValueError:
        pass
    mod = sys.modules.get(M_WRITER)
    cur = getattr(mod, ENCODER_ATTR, None) if mod is not None else None
    base = getattr(cur, MARK, None) if cur is not None else None
    if base is not None:
        setattr(mod, ENCODER_ATTR, base)
    STATE.update(installed=False, state="off", reason="", patched=0)
