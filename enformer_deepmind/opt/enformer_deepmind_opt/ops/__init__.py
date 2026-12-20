"""Load and verify the kit's custom TensorFlow GPU ops in edm_ops.so.

The ops use TensorFlow 2.17.1's own float32 arithmetic. Running this file prints check() as JSON.
"""

import hashlib
import json
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
SO_PATH = os.path.join(HERE, "edm_ops.so")
BUILD_JSON = os.path.join(HERE, "BUILD.json")
SUMS = "SHA256SUMS"
SUMS_PATH = os.path.join(HERE, SUMS)
TAG = "[enformer-deepmind-opt] ops:"

_lib = None
_lock = threading.Lock()
_PACKAGE_DIR = os.path.dirname(HERE)
_VERDICTS = {}  # Cached checksum results by path: None if verified, else the reason.
HELD = []

__all__ = ["load", "check", "build_info", "serves", "sums_refusal", "SO_PATH", "BUILD_JSON", "SUMS_PATH"]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sums_line(sums_path, name):
    """Return the checksum listed for `name` in `sums_path`, or None."""
    want = None
    with open(sums_path, encoding="utf-8") as f:
        for ln in f:
            parts = ln.split(None, 1) if ln.strip() and not ln.startswith("#") else []
            if len(parts) == 2 and parts[1].strip() == name:
                want = parts[0].lower()
    return want


def sums_refusal(path, data=None):
    """Return None if `path` matches its SHA256SUMS entry, else the reason."""
    p = os.path.abspath(path)
    if p in _VERDICTS:
        return _VERDICTS[p]
    inside = p.startswith(_PACKAGE_DIR + os.sep)
    rel = os.path.relpath(p, _PACKAGE_DIR).replace(os.sep, "/") if inside else p
    sums_path = os.path.join(os.path.dirname(p), SUMS)
    srel = os.path.relpath(sums_path, _PACKAGE_DIR).replace(os.sep, "/") if inside else sums_path
    reason = digest = None
    if not os.path.isfile(sums_path):
        reason = f"no {SUMS} file in its directory"
    else:
        try:
            want = _sums_line(sums_path, os.path.basename(p))
        except (OSError, ValueError):
            want = None
        if want is None:
            reason = f"not listed in {srel}"
        else:
            try:
                digest = hashlib.sha256(data).hexdigest() if data is not None else _sha256(p)
            except OSError as e:
                reason = f"the file cannot be read ({type(e).__name__})"
            else:
                if digest != want:
                    reason = f"checksum {digest[:16]} does not match {srel}, which lists {want[:16]}"
    _VERDICTS[p] = reason
    if reason is None:
        HELD.append((rel, digest[:16]))
    else:
        import sys  # noqa: PLC0415

        print(f"[enformer-deepmind-opt] {SUMS} check failed for {rel}: {reason}", file=sys.stderr, flush=True)
    return reason


def build_info():
    if not os.path.isfile(BUILD_JSON):
        raise FileNotFoundError(
            f"{TAG} {BUILD_JSON} is missing. To build it, run: bash {os.path.join(HERE, 'build.sh')}"
        )
    with open(BUILD_JSON) as f:
        return json.load(f)


def _preload_cuda_runtime():
    """Preload libcudart.so.12, which edm_ops.so links against."""
    import ctypes
    import importlib.util

    mode = getattr(os, "RTLD_GLOBAL", 0) | getattr(os, "RTLD_NOW", 2)
    try:
        spec = importlib.util.find_spec("nvidia.cuda_runtime")
    except (ImportError, ValueError):
        spec = None
    for d in list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []:
        cand = os.path.join(d, "lib", "libcudart.so.12")
        if os.path.isfile(cand):
            ctypes.CDLL(cand, mode=mode)
            return cand
    try:
        ctypes.CDLL("libcudart.so.12", mode=mode)
        return "libcudart.so.12"
    except OSError:
        return None


def load():
    """Verify and load edm_ops.so once per process, returning the op module."""
    global _lib
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is not None:
            return _lib
        import tensorflow as tf

        if not os.path.isfile(SO_PATH):
            raise FileNotFoundError(
                f"{TAG} {SO_PATH} is missing. To build it, run: bash {os.path.join(HERE, 'build.sh')}"
            )
        why = sums_refusal(SO_PATH)
        if why is not None:
            raise FileNotFoundError(
                f"{TAG} {SO_PATH} could not be verified ({why}). Restore it, or rebuild it with: "
                f"bash {os.path.join(HERE, 'build.sh')}"
            )
        want = build_info().get("tensorflow")
        if want and tf.__version__ != want:
            raise RuntimeError(
                f"{TAG} edm_ops.so was built for TensorFlow {want}, but this is {tf.__version__}. "
                f"Rebuild it with: bash {os.path.join(HERE, 'build.sh')}"
            )
        _preload_cuda_runtime()
        _lib = tf.load_op_library(SO_PATH)
        return _lib


def check():
    """Verify the library, TensorFlow version and GPU kernels against BUILD.json."""
    build = build_info()
    if not os.path.isfile(SO_PATH):
        raise FileNotFoundError(f"{TAG} {SO_PATH} is missing. To build it, run: bash {os.path.join(HERE, 'build.sh')}")
    digest = _sha256(SO_PATH)
    want = (build.get("object") or {}).get("sha256")
    if digest != want:
        raise RuntimeError(
            f"{TAG} edm_ops.so has checksum {digest}, but BUILD.json lists {want}. "
            f"Restore it, or rebuild it with: bash {os.path.join(HERE, 'build.sh')}"
        )
    lib = load()
    import tensorflow as tf
    from tensorflow.python.framework import kernels as _kernels
    from tensorflow.python.framework import op_def_registry as _op_defs

    names = list(build.get("ops") or [])
    for name in names:
        if _op_defs.get(name) is None:
            raise RuntimeError(f"{TAG} could not load the op {name} from {SO_PATH}")
        wrapper = "".join("_" + ch.lower() if ch.isupper() else ch for ch in name).lstrip("_")
        if not hasattr(lib, wrapper):
            raise RuntimeError(f"{TAG} the op {name} was loaded, but its Python function {wrapper}() is missing")
        devices = {k.device_type for k in _kernels.get_registered_kernels_for_op(name).kernel}
        if "GPU" not in devices:
            raise RuntimeError(f"{TAG} the op {name} has no GPU kernel (found: {sorted(devices) or 'none'})")
    return {
        "so_path": SO_PATH,
        "sha256": digest,
        "ops": names,
        "tensorflow": build.get("tensorflow"),
        "archs": [list(a) for a in build.get("archs") or []],
        "ptx": [list(p) for p in build.get("ptx") or []],
        "build": build.get("build") or "+".join("sm_%d%d" % tuple(a) for a in build.get("archs") or []),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=1))


def serves(sm):
    """Describe which native or PTX build runs on compute capability `sm`."""
    info = check()
    sm = (int(sm[0]), int(sm[1]))
    archs = [tuple(a) for a in info["archs"]]
    ptx = [tuple(p) for p in info["ptx"]]
    if sm in archs:
        return f"sm_{sm[0]}{sm[1]}"
    same_major = [a for a in archs if a[0] == sm[0] and a[1] <= sm[1]]
    if same_major:
        a = max(same_major)
        return f"sm_{a[0]}{a[1]} (sm_{sm[0]}{sm[1]} runs the sm_{a[0]}{a[1]} build)"
    newer = [p for p in ptx if sm >= p]
    if newer:
        p = max(newer)
        return f"compute_{p[0]}{p[1]} PTX (compiled for sm_{sm[0]}{sm[1]} by the driver at load)"
    raise RuntimeError(
        f"{TAG} edm_ops.so does not support GPUs with compute capability {sm[0]}.{sm[1]} (built for "
        f"{info['build']} and PTX {ptx})"
    )
