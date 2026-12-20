"""Package entry point: dispatch triangle attention calls and load the CUDA extensions."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import sysconfig
import threading
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_COMMIT = "HEAD"
PREBUILT_DIR = os.path.join(HERE, "prebuilt")

# CUDA extensions, keyed by kernel name. `slot` is the attribute of `module` that holds the
# loaded extension.
# Each `ext` must match its .so file name and PyInit symbol.
CUDA_SEATS = {
    "cuda": {
        "dir": "cuda",
        "module": "triattn_cuda",
        "ext": "triattn_sm90_ext",
        "slot": "_EXT",
        "arch": "sm_90a",
        "needs_cutlass": True,
    },
    # 3x4 must match DEFAULT_GEOM in triattn_mw.py.
    "cuda_c": {
        "dir": "cuda_c",
        "module": "triattn_mw",
        "ext": "triattn_mw_ext_g3x4",
        "slot": "_EXTS[3x4]",
        "arch": "sm_90a",
        "needs_cutlass": False,
    },
    "cuda_b": {
        "dir": "cuda_b",
        "module": "triattn_m1",
        "ext": "triattn_m1_ext",
        "slot": "_EXT",
        "arch": "sm_90a",
        "needs_cutlass": True,
    },
    "cuda_80": {
        "dir": "cuda_80",
        "module": "triattn_sm80",
        "ext": "triattn_sm80_ext",
        "slot": "_EXT",
        "arch": "sm_80",
        "needs_cutlass": False,
    },
}

_LOCK = threading.Lock()
_ROUTER = None
_SEAT_STATE = {}


def stack_tag() -> str:
    """Return the prebuilt directory key for this torch version and Python ABI."""
    import torch

    return "torch%s-%s" % (torch.__version__, sysconfig.get_config_var("SOABI"))


def _router():
    global _ROUTER
    if _ROUTER is None:
        with _LOCK:
            if _ROUTER is None:
                name = "triattn_pkg_router"
                spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "dispatch", "candidate.py"))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
                _ROUTER = mod
    return _ROUTER


def __getattr__(name):
    if name == "Unsupported":
        return _router().Unsupported
    raise AttributeError(name)


def _read_pins():
    ns = {}
    with open(os.path.join(HERE, "dispatch", "pins.py")) as fh:
        exec(compile(fh.read(), "pins.py", "exec"), ns)
    return ns["PINS"]


PINS = _read_pins()


def _has_toolkit(entry) -> bool:
    try:
        from torch.utils import cpp_extension
    except Exception:  # noqa: BLE001
        return False
    if not cpp_extension.CUDA_HOME or not os.path.isfile(os.path.join(cpp_extension.CUDA_HOME, "bin", "nvcc")):
        return False
    if shutil.which("ninja") is None:
        try:
            import ninja  # noqa: F401
        except Exception:  # noqa: BLE001
            return False
    if CUDA_SEATS[entry]["needs_cutlass"]:
        inc = os.path.join(os.environ.get("CUTLASS_PATH", "/opt/cutlass"), "include", "cute", "tensor.hpp")
        if not os.path.isfile(inc):
            return False
    return True


def _load_so(ext_name, path):
    import torch  # noqa: F401  # Import torch first so the extension can resolve libtorch, libc10 and libcudart.

    loader = importlib.machinery.ExtensionFileLoader(ext_name, path)
    spec = importlib.util.spec_from_file_location(ext_name, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[ext_name] = mod
    return mod


def _inject(seat_module, slot, ext):
    if slot == "_EXT":
        seat_module._EXT = ext
    elif slot.startswith("_EXTS["):
        seat_module._EXTS[slot[len("_EXTS[") : -1]] = ext
    else:
        raise AssertionError(slot)


def _resolve(name):
    """Load the prebuilt extension for `name`, or check that it can be JIT-compiled."""
    st = _SEAT_STATE.get(name)
    if st is not None:
        return st
    with _LOCK:
        st = _SEAT_STATE.get(name)
        if st is not None:
            return st
        entry = CUDA_SEATS[name]
        policy = os.environ.get("TRIATTN_PKG_PREBUILT", "auto")
        _router()  # Importing the router puts the kernel directories on sys.path.
        try:
            M = importlib.import_module(entry["module"])
        except ImportError as e:
            raise _router().Unsupported(
                "%s: module %s not importable from %s (%s)"
                % (name, entry["module"], os.path.join(HERE, entry["dir"]), e)
            )
        so = os.path.join(PREBUILT_DIR, stack_tag(), entry["ext"] + ".so")
        rec_path = so[:-3] + ".json"
        if policy != "never" and os.path.isfile(so):
            record = json.loads(Path(rec_path).read_text()) if os.path.isfile(rec_path) else None
            if record and record.get("stack_tag") not in (None, stack_tag()):
                raise _router().Unsupported(
                    "%s: prebuilt %s was built for %s, this process is %s"
                    % (name, so, record.get("stack_tag"), stack_tag())
                )
            _inject(M, entry["slot"], _load_so(entry["ext"], so))
            st = {"binary": "prebuilt:" + so, "record": record}
        elif policy == "always":
            raise _router().Unsupported(
                "%s: no prebuilt binary for stack %s under %s (TRIATTN_PKG_PREBUILT=always forbids the JIT build)"
                % (name, stack_tag(), PREBUILT_DIR)
            )
        elif _has_toolkit(name):
            st = {"binary": "jit", "record": None}
        else:
            raise _router().Unsupported(
                "%s: no prebuilt binary for stack %s under %s and no CUDA toolkit to build one (needs nvcc + ninja%s); "
                "build it with build_prebuilt.py for this stack or run on a listed stack (prebuilt/INDEX.json)"
                % (
                    name,
                    stack_tag(),
                    PREBUILT_DIR,
                    " + CUTLASS headers at $CUTLASS_PATH" if entry["needs_cutlass"] else "",
                )
            )
        _SEAT_STATE[name] = st
        return st


def route(q, k, v, bias, mask=None) -> str:
    """Return the name of the kernel that `triangle_attention` would use."""
    return _router().route(q, k, v, bias, mask)


def triangle_attention(q, k, v, bias, mask=None, scale=None):
    R = _router()
    name = R.route(q, k, v, bias, mask)
    if name in CUDA_SEATS:
        _resolve(name)
    return R.best(q, k, v, bias, mask=mask, scale=scale)


def prebuilt_status() -> dict:
    """Return the loading status of the CUDA extensions and the prebuilt index."""
    idx_path = os.path.join(PREBUILT_DIR, "INDEX.json")
    idx = json.loads(Path(idx_path).read_text()) if os.path.isfile(idx_path) else None
    try:
        tag = stack_tag()
    except Exception as e:  # noqa: BLE001
        tag = "unavailable: %s" % e
    return {
        "stack_tag": tag,
        "resolved": dict(_SEAT_STATE),
        "index": idx,
        "policy": os.environ.get("TRIATTN_PKG_PREBUILT", "auto"),
    }
