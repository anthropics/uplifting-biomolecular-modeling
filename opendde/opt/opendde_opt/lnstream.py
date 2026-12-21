"""Rebuild upstream's fused LayerNorm so its kernels launch on the current CUDA stream.

Upstream launches on the legacy default stream, so CUDA graph captures miss the LayerNorms. Only
host-side launch configurations change, so outputs are bit-identical.

Unless it can load a bundled build of the same source, it JIT-builds upstream's own four kernel
files. The only change, made in a copy of the .cu file, is to append `, 0,
at::cuda::getCurrentCUDAStream().stream()` to the 25 launch configurations without a stream.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

from opt_core import autoload
from opt_core.oom import is_oom

TAG = "opendde-opt"
LEVER = "lnstream"
TARGET = "opendde.model.layer_norm.layer_norm"
LOADER = "_load_fast_layer_norm_cuda_v2"
GLOBAL = "fast_layer_norm_cuda_v2"
EXT_LEGACY = "fast_layer_norm_cuda_v2"
EXT_CS = "fast_layer_norm_cuda_v2_cs"
PREBUILT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "forward",
    "fast_inference",
    "levers",
    "LNSTREAM",
    "prebuilt",
)
PREBUILT_ENV = "ODDE_LNSTREAM_PREBUILT"  # Set to "0" to JIT-build instead of loading the bundled binary.
MANIFEST = "manifest.json"
SUMS = "SHA256SUMS"
KERNEL_FILES = ("layer_norm_cuda.cpp", "layer_norm_cuda_kernel.cu", "compat.h", "type_shim.h")
CU = "layer_norm_cuda_kernel.cu"
COUNT_WINDOW = 64

# sha256 of the kernel sources in the pinned opendde 1.1.1 wheel.
PINS = {
    "layer_norm_cuda_kernel.cu": "ad75251f6fabbf59bbc83637a9600204c62a20c6ac563a742694bbfc8c0c180a",
    "layer_norm_cuda.cpp": "b03d995042fede126b1e36a8e9c9e73433a598f523ad914789d7aeaeb8ac842d",
    "compat.h": "24da65d5e0a58c6483abd60e7a6d6fca7e4abc9303f08c902975c77bdeacbc08",
    "type_shim.h": "824a0dfdb5bfb1316187b3a3f7c10c9b41496b97259ddf84c882152ccec66a7a",
}
EXPECTED_SITES = {"total": 28, "streamless_2": 25, "streamless_3": 0, "with_stream_4": 3}
CURRENT_STREAM = "at::cuda::getCurrentCUDAStream().stream()"
_LAUNCH = re.compile(r"<<<(.*?)>>>", re.S)

STATS = {
    "installed": False,
    "armed": False,
    "state": "off",
    "reason": None,
    "calls": 0,
    "loader": None,
    "jit_s": None,
    "module": None,
    "build": None,
    "prebuilt": None,
    "source": None,
    "sites_patched": None,
    "fingerprint_equal": None,
    "patch": None,
}
_ST = {"ext": None, "orig_loader": None, "tried": False}


class ActivationError(RuntimeError):
    """Raised when the loader module has no `_load_fast_layer_norm_cuda_v2` to wrap."""


class LnstreamRefused(RuntimeError):
    """Raised when the current-stream build cannot be used and upstream's loader takes over."""


def _split_args(cfg: str) -> list:
    parts, depth, cur = [], 0, []
    for ch in cfg:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts]


def to_current_stream(src: str):
    """Add the current stream to each kernel launch that lacks one.

    Return (text, launch-site counts).
    """
    census = {"total": 0, "streamless_2": 0, "streamless_3": 0, "with_stream_4": 0, "other": 0}

    def repl(m):
        args = _split_args(m.group(1))
        census["total"] += 1
        if len(args) == 2:
            census["streamless_2"] += 1
            return f"<<<{m.group(1)}, 0, {CURRENT_STREAM}>>>"
        if len(args) == 3:
            census["streamless_3"] += 1
            return f"<<<{m.group(1)}, {CURRENT_STREAM}>>>"
        if len(args) == 4:
            census["with_stream_4"] += 1
            return m.group(0)
        census["other"] += 1
        return m.group(0)

    out = _LAUNCH.sub(repl, src)
    got = {k: census[k] for k in EXPECTED_SITES}
    if got != EXPECTED_SITES or census["other"]:
        raise LnstreamRefused(f"launch_sites_differ:{census}")
    return out, census


def device_fingerprint(src: str) -> str:
    return hashlib.sha256(_LAUNCH.sub("<<<>>>", src).encode()).hexdigest()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_source(kdir: str) -> dict:
    """Check the kernel sources against PINS and return their hashes."""
    seen = {}
    for f in KERNEL_FILES:
        p = os.path.join(kdir, f)
        if not os.path.isfile(p):
            raise LnstreamRefused(f"source_missing:{f}")
        seen[f] = _sha256_file(p)
        if seen[f] != PINS[f]:
            raise LnstreamRefused(f"source_not_pinned:{f}:{seen[f][:16]}")
    return seen


def source_dir() -> str:
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not root:
        import torch.utils.cpp_extension as ce

        root = (
            ce._get_build_directory("", False).rstrip(os.sep)
            if hasattr(ce, "_get_build_directory")
            else os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions")
        )
    return os.path.join(root, EXT_CS + "_src")


def write_source(kdir: str) -> tuple:
    """Write the patched .cu if changed and return (path, site_counts, fingerprint_equal)."""
    with open(os.path.join(kdir, CU)) as fh:
        src = fh.read()
    text, census = to_current_stream(src)
    fp_equal = device_fingerprint(src) == device_fingerprint(text)
    if not fp_equal:
        raise LnstreamRefused("device_text_changed_by_transform")
    d = os.path.join(source_dir(), hashlib.sha256(text.encode()).hexdigest()[:16])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, CU)
    cur = None
    if os.path.isfile(path):
        with open(path) as fh:
            cur = fh.read()
    if cur != text:
        tmp = path + f".tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    return path, census, fp_equal


def stack_key() -> str:
    import torch

    abi = int(bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)))
    return (
        f"torch{torch.__version__.split('+')[0]}-cu{(torch.version.cuda or 'none').replace('.', '')}-cp"
        f"{sys.version_info[0]}{sys.version_info[1]}-cxx11abi{abi}"
    )


def source_digest(kdir: str, cu_path: str) -> str:
    h = hashlib.sha256()
    for f in (
        cu_path,
        os.path.join(kdir, "layer_norm_cuda.cpp"),
        os.path.join(kdir, "compat.h"),
        os.path.join(kdir, "type_shim.h"),
    ):
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sums_refusal(so: str):
    """Return why `so` fails checksum verification, or None.

    A missing SHA256SUMS file counts as a failure.
    """
    from opt_core.gates import BINARY_SUMS, binary_refusal, binary_sums_for

    if binary_sums_for(so) is None:
        reason = f"no {BINARY_SUMS} file next to it"
        print(f"[opt_core] {BINARY_SUMS}: not loading {os.path.abspath(so)}: {reason}", file=sys.stderr, flush=True)
        return reason
    return binary_refusal(so)


def find_prebuilt(digest: str, cc: str, root: str = None, key: str = None):
    """Return (path, "used") for a verified bundled binary, else (None, reason)."""
    if os.environ.get(PREBUILT_ENV, "1").strip() in ("0", "off", "no"):
        return None, "prebuilt_off"
    root = root or PREBUILT_DIR
    key = key or stack_key()
    d = os.path.join(root, key)
    so, man = os.path.join(d, EXT_CS + ".so"), os.path.join(d, MANIFEST)
    if not (os.path.isfile(so) and os.path.isfile(man)):
        return None, f"prebuilt_missing:{key}"
    try:
        with open(man) as fh:
            m = json.load(fh)
    except Exception:  # noqa: BLE001
        return None, "prebuilt_manifest_unreadable"
    if m.get("source_sha16") != digest:
        return None, "prebuilt_stale_source"
    if f"sm_{cc}" not in (m.get("archs") or []):
        return None, f"prebuilt_arch_missing:sm_{cc}"
    if m.get("so_sha256") != _file_sha256(so):
        return None, "prebuilt_digest_mismatch"
    if sums_refusal(so) is not None:
        return None, "prebuilt_unlisted"
    return so, "used"


def load_prebuilt(path: str):
    import importlib.machinery, importlib.util

    why = sums_refusal(path)  # Never load a binary that fails its SHA256SUMS check.
    if why is not None:
        raise LnstreamRefused(f"prebuilt_unlisted:{why}")
    loader = importlib.machinery.ExtensionFileLoader(EXT_CS, path)
    spec = importlib.util.spec_from_file_location(EXT_CS, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[EXT_CS] = mod
    return mod


def prebuild(archs: str = "8.0;9.0", root: str = None, loader_module=None) -> str:
    """Build the extension for `archs` and save it with a manifest under `root`."""
    import tempfile, shutil, torch

    lm = loader_module or sys.modules.get(TARGET) or __import__(TARGET, fromlist=["_"])
    kdir = os.path.join(os.path.dirname(os.path.abspath(lm.__file__)), "kernel")
    check_source(kdir)
    cu_path, census, _fp = write_source(kdir)
    from opendde.model.layer_norm import torch_ext_compile as tec

    os.environ["TORCH_CUDA_ARCH_LIST"] = archs
    tmp = tempfile.mkdtemp(prefix="lnstream_prebuild_")
    tec.compile(
        name=EXT_CS,
        sources=[os.path.join(kdir, "layer_norm_cuda.cpp"), cu_path],
        extra_include_paths=[kdir],
        build_directory=tmp,
    )
    built = os.path.join(tmp, EXT_CS + ".so")
    d = os.path.join(root or PREBUILT_DIR, stack_key())
    os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, EXT_CS + ".so")
    shutil.copy2(built, dst)
    man = {
        "name": EXT_CS,
        "stack": stack_key(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "archs": [f"sm_{a.replace('.', '')}" for a in archs.split(";")],
        "source_sha16": source_digest(kdir, cu_path),
        "sites_patched": census["streamless_2"] + census["streamless_3"],
        "so_sha256": _file_sha256(dst),
        "so_bytes": os.path.getsize(dst),
    }
    with open(os.path.join(d, MANIFEST), "w") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
        fh.write("\n")
    shutil.rmtree(tmp, ignore_errors=True)
    return dst


def build(loader_module=None):
    """Load or build the current-stream extension and validate it."""
    lm = loader_module or sys.modules.get(TARGET) or __import__(TARGET, fromlist=["_"])
    kdir = os.path.join(os.path.dirname(os.path.abspath(lm.__file__)), "kernel")
    STATS["source"] = kdir
    check_source(kdir)
    cu_path, census, fp_equal = write_source(kdir)
    STATS["sites_patched"] = census["streamless_2"] + census["streamless_3"]
    STATS["fingerprint_equal"] = fp_equal
    validate = getattr(lm, "_validate_fast_layer_norm_extension", None)
    try:
        import torch

        cc = "%d%d" % torch.cuda.get_device_capability() if torch.cuda.is_available() else "none"
        so, word = find_prebuilt(source_digest(kdir, cu_path), cc)
    except Exception as e:  # noqa: BLE001
        so, word = None, f"prebuilt_check_failed:{type(e).__name__}"
    if so:
        t0 = time.time()
        try:
            ext = load_prebuilt(so)
            if callable(validate):
                validate(ext)
            STATS["jit_s"] = round(time.time() - t0, 2)
            STATS["build"] = "prebuilt"
            STATS["prebuilt"] = "used"
            STATS["module"] = so
            return ext
        except Exception as e:  # noqa: BLE001
            word = f"prebuilt_load_failed:{type(e).__name__}"
    STATS["prebuilt"] = word
    STATS["build"] = "jit"
    try:
        # Use upstream's compile helper so compiler flags match and outputs stay bit-identical.
        from opendde.model.layer_norm import torch_ext_compile as tec
    except Exception as e:  # noqa: BLE001
        raise LnstreamRefused(f"compile_helper_missing:{type(e).__name__}") from None
    t0 = time.time()
    try:
        ext = tec.compile(
            name=EXT_CS, sources=[os.path.join(kdir, "layer_norm_cuda.cpp"), cu_path], extra_include_paths=[kdir]
        )
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        raise LnstreamRefused(
            f"build_failed:{type(e).__name__}:{str(e).strip().splitlines()[-1][:120] if str(e).strip() else ''}"
        ) from None
    STATS["jit_s"] = round(time.time() - t0, 2)
    if callable(validate):
        try:
            validate(ext)
        except Exception as e:  # noqa: BLE001
            raise LnstreamRefused(f"validation_failed:{str(e)[:160]}") from None
    STATS["module"] = getattr(ext, "__file__", None)
    return ext


def _bind(lm, ext) -> None:
    setattr(lm, GLOBAL, ext)
    if hasattr(lm, "_fast_layer_norm_load_attempted"):
        setattr(lm, "_fast_layer_norm_load_attempted", True)


def make_loader(orig):
    """Wrap upstream's loader to build and bind the current-stream extension on first call."""
    _ST["orig_loader"] = orig

    def _load_fast_layer_norm_cuda_v2():
        st = STATS["state"]
        if st == "serving":
            STATS["calls"] += 1
            lm_ = sys.modules.get(TARGET)
            if STATS["calls"] >= COUNT_WINDOW and lm_ is not None and getattr(lm_, GLOBAL, None) is not None:
                # Restore upstream's loader, which now returns the current-stream build, to avoid per-call overhead.
                setattr(lm_, LOADER, orig)
                STATS["loader"] = f"upstream(after {STATS['calls']} counted calls)"
            return getattr(lm_, GLOBAL, None) or _ST["ext"]
        if st == "fallback":
            return orig()
        if _ST["tried"]:
            return orig()
        _ST["tried"] = True
        lm = sys.modules.get(TARGET)
        try:
            ext = build(lm)
            _ST["ext"] = ext
            _bind(lm, ext)
        except LnstreamRefused as e:
            STATS["state"], STATS["reason"] = "fallback", str(e)
            sys.stderr.write(
                f"[{TAG}] LEVER {LEVER} FELL BACK: {e}. Using the original fused LayerNorm extension ({EXT_LEGACY}).\n"
            )
            sys.stderr.flush()
            return orig()
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            STATS["state"], STATS["reason"] = "fallback", f"error:{type(e).__name__}:{str(e)[:120]}"
            sys.stderr.write(
                f"[{TAG}] LEVER {LEVER} FELL BACK: {STATS['reason']}. Using the original fused LayerNorm extension.\n"
            )
            sys.stderr.flush()
            return orig()
        STATS["state"] = "serving"
        STATS["loader"] = "lnstream(counting)"
        STATS["calls"] += 1
        return getattr(lm, GLOBAL, None) if lm is not None else ext

    _load_fast_layer_norm_cuda_v2._orig = orig
    _load_fast_layer_norm_cuda_v2._lnstream = True
    return _load_fast_layer_norm_cuda_v2


_STATS0 = dict(STATS)


def _reset() -> None:
    STATS.clear()
    STATS.update(_STATS0)
    _ST.update(ext=None, legacy=None, orig_loader=None, tried=False, cells={})


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"
        if STATS["state"] == "off" and p.state in ("installed", "armed"):
            STATS["state"] = "armed"


def install() -> None:
    """Patch upstream's loader now, or when its module is imported. Idempotent."""
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    try:
        STATS["patch"] = autoload.patch_attr_at_import(TARGET, LOADER, make_loader, tag=TAG, name=LEVER)
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def bound() -> bool:
    lm = sys.modules.get(TARGET)
    g = getattr(lm, GLOBAL, None) if lm is not None else None
    return g is not None and g is _ST["ext"]


def serving() -> bool:
    """Return True if LayerNorms run on the current-stream build.

    Check this before capturing a CUDA graph.
    """
    return STATS["state"] == "serving" and bound()


def ensure_loaded() -> bool:
    lm = sys.modules.get(TARGET)
    if lm is None:
        try:
            lm = __import__(TARGET, fromlist=["_"])
        except Exception:  # noqa: BLE001
            return False
    f = getattr(lm, LOADER, None)
    if callable(f):
        f()
    return serving()


def fallbacks(planned) -> list:
    if LEVER not in planned:
        return []
    _sync()
    out = []
    lm = sys.modules.get(TARGET)
    if (
        STATS["patch"] is not None
        and lm is not None
        and STATS["state"] in ("off", "armed")
        and not getattr(getattr(lm, LOADER, None), "_lnstream", False)
    ):
        out.append(
            f"{LEVER}: the OpenDDE layer_norm module is imported but its loader is not patched (the patch did not run)"
        )
    if STATS["state"] == "fallback":
        out.append(f"{LEVER}:{STATS['reason']}")
    if STATS["state"] == "serving" and not bound():
        out.append(f"{LEVER}:unbound_after_bind")
    return out


def kit_stats() -> dict:
    _sync()
    d = {k: v for k, v in STATS.items() if k != "patch"}
    d["bound"] = bound() if STATS["state"] == "serving" else None
    return d


if __name__ == "__main__":  # Usage: python -m opendde_opt.lnstream prebuild [--archs "8.0;9.0"] [--root DIR]
    import argparse

    ap = argparse.ArgumentParser(prog="python -m opendde_opt.lnstream")
    sp = ap.add_subparsers(dest="cmd", required=True)
    pb = sp.add_parser("prebuild")
    pb.add_argument("--archs", default="8.0;9.0")
    pb.add_argument("--root", default=None)
    a = ap.parse_args()
    print(prebuild(archs=a.archs, root=a.root))
