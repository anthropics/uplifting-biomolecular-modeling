"""Choose the forward path, precision and options from the detected GPU and mode.

Do not import TensorFlow or torch at module level.
"""

import contextlib, os, sys
import json, subprocess, importlib.util, importlib.metadata

# Load the sibling _oom.py by path, since this module is also loaded by path.
_oom_spec = importlib.util.spec_from_file_location(
    "chrombpnet_fastkit_oom", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_oom.py")
)
_oom = importlib.util.module_from_spec(_oom_spec)
_oom_spec.loader.exec_module(_oom)
is_oom = _oom.is_oom

__all__ = [
    "detect_gpu", "resolve", "arch_tc_tile", "K1_CLASS_TABLE", "CC_DEFAULT_CLASS", "class_route", "route_mode",
    "NATIVE_DILATION_CLASS_TABLE", "NATIVE_DILATION_CLAUSE", "NATIVE_DILATION_BATCH_PIN", "TAIL_CLASS_TABLE",
    "NATIVE_DILATION_STOCK_ROUTE",
]

# Default last-batch handling per GPU: `padded` keeps the full batch shape, `stock` uses upstream's remainder shape.
TAIL_CLASS_TABLE = {
    "H100": ("padded", "padding the last batch does not change the results on this GPU"),
    "H200": ("padded", "padding the last batch does not change the results on this GPU"),
    "B200": ("stock", "the last batch is not padded on this GPU"),
    "A100": ("stock", "the last batch is not padded on this GPU"),
    "L40S": ("stock", "the last batch is not padded on this GPU"),
}

# Whether the K1 Triton forward is the default on each GPU, per mode. On A100 there is no bitwise
# Triton route under the deterministic recipe.
#
# The conv arithmetic follows the mode on every K1 class: tensor-core TF32 dots at shipped numerics
# (stock's own precision class), fp32 FFMA chains in stock's order under the deterministic recipe
# (bitwise)  -  resolve()["precision"].
K1_CLASS_TABLE = {
    "H100": "default (the custom kernels are faster, and match the original exactly in deterministic runs)",
    "H200": "default (the custom kernels are faster, and match the original exactly in deterministic runs)",
    "L40S": {
        "k1": False,
        "k1_by_mode": {"prod": False, "det": True},
        "short": (
            "per mode: shipped numerics -> stock's own graph (faster on this card; files bitwise equal to stock's "
            "default run); deterministic recipe -> K1 (bitwise equal to the L40S stock's own deterministic run)"
        ),
        "basis_prod": "TensorFlow is faster on this GPU and gives the same output as the original",
        "basis_det": (
            "deterministic recipe -> K1: bitwise equal to the L40S stock's own deterministic run on every output "
            "file (h5, bigWig, metrics, preds.bed), at -bs 64"
        ),
    },
    "A100": {
        "k1": True,
        "k1_by_mode": {"prod": True, "det": False},
        "short": (
            "per mode: shipped numerics -> K1 with tensor-core convolutions (about x4 stock's own forward on "
            "this card); deterministic recipe -> no bitwise Triton route (the sm_80 counts-head summation order "
            "varies with the rows per call)"
        ),
        "basis_prod": "the custom tensor-core (TF32) kernels are faster, at the same precision as the original",
        "basis_det": (
            "deterministic recipe -> no K1: the fp32 kernels match the A100 stock's profile logits bit for bit at "
            "every batch shape but its log-counts only at some (the sm_80 counts-head summation order changes with "
            "the rows per call), so this class has no bitwise Triton route"
        ),
    },
    "B200": "the required torch version does not support this GPU",
}


def _row_k1(v, mode):
    """Return whether a K1_CLASS_TABLE entry makes K1 the default in `mode`."""
    if isinstance(v, str):
        return v.startswith("default")
    if isinstance(v, dict):
        bm = v.get("k1_by_mode")
        return bool(bm.get(mode)) if isinstance(bm, dict) else bool(v.get("k1"))
    return False


def _row_text(v, mode):
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return v.get("basis_" + mode) or v.get("short") or v.get("why") or str(v)
    return str(v)


def class_route(cls, cap, mode="prod", has_cm=True):
    """Return (k1_default, reason) for a GPU with no arch_tiles.json entry."""
    row = K1_CLASS_TABLE.get(cls)
    if row is not None:
        return _row_k1(row, mode), _row_text(row, mode)
    if has_cm and str(cap) == "7.5":
        return False, "the Triton kernels need TF32 or more shared memory than this GPU has"
    if has_cm and str(cap).replace(".", "", 1).isdigit() and float(cap) >= 10:
        return False, "the required torch and Triton versions do not support this GPU"
    if cap:
        return (
            True,
            (
                f"the custom kernels compile on first use and have not been tested on this GPU ({cls!r}, "
                f"compute capability {cap})"
            ),
        )
    return False, "no GPU was found, so they cannot run"


# Disable native dilated convolutions on GPUs where they are known to change the output.
NATIVE_DILATION_CLASS_TABLE = {"H100": True, "H200": True, "B200": True, "A100": False, "L40S": False}
NATIVE_DILATION_STOCK_ROUTE = {"A100", "L40S"}
NATIVE_DILATION_CLAUSE = {
    "H100": "same output as the original at every batch size",
    "H200": "same output as the original at every batch size",
    "B200": "same output as the original at every batch size",
    "A100": (
        "same output as the original in fp32, and within its run-to-run variation in TF32; slower above batch size 256"
    ),
    "L40S": "same output as the original in fp32, and within its run-to-run variation in TF32",
}
NATIVE_DILATION_BATCH_PIN = {"A100": 256}  # Batch size limit on the TF path with native dilation.
_REASON_OFF = {"A100": "it would change the rounding on the A100", "L40S": "it would change the rounding on the L40S"}

_ASK_CUDA = """
import ctypes
cuda, major, minor = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_int()
if not (cuda.cuInit(0) or cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, 0) or cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0)):
    print(f"{major.value}.{minor.value}")
"""


def _ask_cuda():
    """Return the compute capability of CUDA's first GPU without starting CUDA in this process."""
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        return subprocess.run(
            [sys.executable, "-I", "-S", "-c", _ASK_CUDA], capture_output=True, text=True, timeout=20
        ).stdout.strip()


def _row_in_use(rows):
    """Return an nvidia-smi row with the same compute capability as the GPU in use."""
    capabilities = [row.split(",")[-1].strip() for row in rows]
    if len(set(capabilities)) > 1 and (said := _ask_cuda()) and said in capabilities:
        return rows[capabilities.index(said)]
    return rows[0]


_NVSMI = {}


def nvsmi_query():
    if "q" in _NVSMI:
        return _NVSMI["q"]
    try:
        out = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            .stdout.strip()
            .split("\n")
        )
        parts = [x.strip() for x in _row_in_use(out).split(",")]
        _NVSMI["q"] = {
            "name": parts[0],
            "driver": parts[1] if len(parts) > 1 else None,
            "cc": parts[2] if len(parts) > 2 else None,
        }
    except Exception as e:
        if is_oom(e):
            raise
        _NVSMI["q"] = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
    if not _NVSMI["q"].get("cc") and (said := _ask_cuda()):  # CUDA may work without nvidia-smi.
        _NVSMI["q"] = {"name": "NVIDIA GPU", "driver": None, "cc": said}
    return _NVSMI["q"]


_CLASS_CC = {"H100": "9.0", "H200": "9.0", "A100": "8.0", "L40S": "8.9", "B200": "10.0"}
# GPU model whose settings are used for unlisted GPUs with the same compute capability.
CC_DEFAULT_CLASS = {"9.0": "H100", "8.0": "A100", "8.9": "L40S", "10.0": "B200"}


def detect_gpu():
    """Return (class, name, compute_cap) from nvidia-smi without importing a framework.

    CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE sets the class for tests.
    """
    _ov = os.environ.get("CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE", "").strip()
    if _ov:
        return _ov, f"{_ov} (set by CHROMBPNET_FASTKIT_GPU_CLASS_OVERRIDE)", _CLASS_CC.get(_ov)
    try:
        q = nvsmi_query()
        if "error" in q:
            raise RuntimeError(q["error"])
        name, cap = q["name"], q["cc"]
    except Exception as e:
        if is_oom(e):
            raise
        return "unknown", f"nvidia-smi unavailable ({type(e).__name__})", None
    cls = next((c for c in ("H200", "H100", "A100", "L40S", "B200") if c in name), None)
    if cls is None:
        cls = CC_DEFAULT_CLASS.get(str(cap), "unknown")
        if cls != "unknown":
            name = f"{name} (treated as {cls}, compute capability {cap})"
    return cls, name, cap


IMAGE_TORCH_TREES = ("/opt/torch",)  # torch may be installed here, off the default sys.path.

K1_INSTALL_LINE = (
    "They need torch 2.4.1+cu124 and triton 3.0.0, either in /opt/torch or from: pip install torch==2.4.1 triton==3.0.0"
)


def swap_typing_extensions(vendor_dir=None, kit_root=None):
    """Run the K1 package's guard that installs its vendored typing_extensions if needed.

    The guard is loaded by path so that it runs before torch is imported.
    """
    import sys, importlib.util

    _root = kit_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(_root, "torch", "chrombpnet_k1", "_te_guard.py")
    try:
        if not os.path.isfile(path):
            return {"swap_failed": "%s is missing" % path, "by": "chrombpnet_k1._te_guard (by path)"}
        spec = importlib.util.spec_from_file_location("_kit_te_guard", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rec = dict(mod.ensure_typing_extensions())
        rec["by"] = "chrombpnet_k1._te_guard (loaded by path)"
        return rec
    except Exception as e:
        if is_oom(e):
            raise
        return {"swap_failed": repr(e)[:160], "by": "chrombpnet_k1._te_guard (by path)"}


def _torch_stack(kit_root=None):
    """Check that torch, triton and the vendored bpnet-lite / tangermeme can be imported.

    Returns (ok, details).
    """
    import sys

    K1_PREREQ = ("torch", "triton", "bpnetlite", "tangermeme")

    def _missing():
        return [m for m in K1_PREREQ if importlib.util.find_spec(m) is None]

    def _swap_typing_extensions(vendor_dir):
        return swap_typing_extensions(vendor_dir, kit_root=_root)

    def _real_import():
        try:
            import torch, triton, bpnetlite  # noqa

            return None
        except BaseException as e:
            # Report import failures, but re-raise OOM errors, SystemExit and KeyboardInterrupt.
            if is_oom(e) or isinstance(e, (SystemExit, KeyboardInterrupt)):
                raise
            return "%s: %s" % (type(e).__name__, str(e)[:160])

    def _ok():
        return not _missing()

    _root = kit_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    vendor = os.path.join(_root, "torch", "vendor")
    vendored = {}
    if os.path.isdir(vendor):
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
            importlib.invalidate_caches()
        for d in sorted(os.listdir(vendor)):
            if d.endswith(".dist-info") and "-" in d:
                vendored[d.split("-")[0]] = d[: -len(".dist-info")].split("-", 1)[1]
    source = "default sys.path"
    ok = _ok()
    if not ok:
        for tree in IMAGE_TORCH_TREES:
            if os.path.isdir(tree) and tree not in sys.path:
                sys.path.insert(0, tree)
                importlib.invalidate_caches()
                if _ok():
                    source = f"{tree} (added to sys.path)"
                    ok = True
                    break
                sys.path.remove(tree)
    swapped = _swap_typing_extensions(vendor) if ok else None
    err = _real_import() if ok else None
    if err:
        ok = False
    v = {
        "source": source if ok else None,
        "missing": _missing(),
        "vendor_dir": vendor if os.path.isdir(vendor) else None,
        "vendored": vendored,
        "install_line": K1_INSTALL_LINE,
        "import_error": err,
        "typing_extensions_swapped": swapped,
    }
    for m in ("torch", "triton"):
        try:
            v[m] = importlib.metadata.version(m)
        except Exception:
            v[m] = None
    return ok, v


def _tf_version():
    try:
        return importlib.metadata.version("tensorflow")
    except Exception:
        return None


CLASS_ARCH = {"H100": "cuda-90", "H200": "cuda-90", "A100": "cuda-80", "L40S": "cuda-89", "B200": "cuda-100"}


def arch_key(cap, cls=None):
    try:
        if cap:
            m, n = str(cap).strip().split(".")
            return f"cuda-{int(m)}{int(n)}"
    except Exception as e:
        if is_oom(e):
            raise
    return CLASS_ARCH.get(cls or "", None)


def route_mode():
    """Return 'det' if any deterministic-mode environment variable is set to 1, else 'prod'."""
    return (
        "det"
        if any(
            os.environ.get(k) == "1"
            for k in ("TF_DETERMINISTIC_OPS", "TF_USE_DEFAULT_CONV_ALGO", "CHROMBPNET_DET_SUBPROCESS")
        )
        else "prod"
    )


def arch_tc_tile(kit_root, arch):
    if not kit_root or not arch:
        return None
    try:
        with open(os.path.join(kit_root, "torch", "chrombpnet_k1", "arch_tiles.json")) as f:
            return (json.load(f).get("entries", {}).get(arch) or {}).get("tc_tile")
    except (OSError, ValueError, TypeError):
        return None


def arch_default_route(kit_root, arch, mode=None):
    """Return the default forward path, reason and source from arch_tiles.json, or None."""
    if not kit_root or not arch:
        return None
    p = os.path.join(kit_root, "torch", "chrombpnet_k1", "arch_tiles.json")
    try:
        m = json.load(open(p))
        e = (m.get("entries") or {}).get(arch)
        if not e:
            return None
        r = e.get("default_route")
        if not r:
            return None
        mode = mode or route_mode()
        if "route" not in r:
            r = r.get(mode) or {"route": "stock", "basis": f"there are no {mode} settings for {arch}"}
        return (
            r.get("route"),
            f"[{arch}/{mode}] {r.get('basis')}",
            "arch_tiles.json entries[%s].default_route[%s]" % (arch, mode),
        )
    except Exception as ex:
        if is_oom(ex):
            raise
        return None


def resolve(kit_root=None, has_cm=True):
    """Decide the forward path and options for the detected GPU and mode."""
    import time as _time

    _t0 = _time.time()
    cls, name, cap = detect_gpu()
    _t_det = _time.time() - _t0
    tfv = _tf_version() or ""
    skipped = []
    _mode = route_mode()
    _ar = arch_default_route(kit_root, arch_key(cap, cls), _mode)
    _table = "the GPU table"
    if _ar is not None:
        _route, _basis, _table = _ar
        _k1_default = _route == "k1"
    else:
        _k1_default, _basis = class_route(cls, cap, _mode, has_cm)
        _table = "the GPU table"
    # Skip the slow torch import unless K1 is the default.
    _need_probe = _k1_default and has_cm
    _t1 = _time.time()
    if _need_probe:
        torch_ok, tv = _torch_stack(kit_root)
    else:
        torch_ok, tv = False, {"probe": "skipped: torch is not needed", "skipped": True}
    _t_probe = _time.time() - _t1
    if _k1_default and not has_cm:
        fwd, why = "k1", f"[{cls}/{_mode}] from {_table}: {_basis}"
    elif torch_ok and _k1_default and kit_root and os.path.isdir(os.path.join(kit_root, "torch", "chrombpnet_k1")):
        fwd, why = (
            "k1",
            f"[{cls}/{_mode}] from {_table}: {_basis}; torch {tv.get('torch')} / triton {tv.get('triton')} present",
        )
    else:
        fwd = "tf_function"
        if _k1_default and not torch_ok:
            _miss = ", ".join(tv.get("missing") or ["torch/triton"])
            if tv.get("import_error"):
                why = f"[{cls}/{_mode}] the custom kernels cannot start: an import failed ({tv['import_error']})"
            else:
                why = f"[{cls}/{_mode}] the custom kernels cannot start: {_miss} not found"
            skipped.append(
                (f"the custom kernels cannot start: could not import {_miss}. {K1_INSTALL_LINE}")
                if not tv.get("import_error")
                else (
                    f"the custom kernels cannot start: an import failed ({tv.get('import_error')}). {K1_INSTALL_LINE}"
                )
            )
        elif not _k1_default:
            _det_env = (
                os.environ.get("CHROMBPNET_DET_SUBPROCESS") == "1" or os.environ.get("TF_DETERMINISTIC_OPS") == "1"
            )
            if _det_env:
                why = f"[{cls}/{_mode}] from {_table}: the original model runs in a tf.function: {_basis}"
            else:
                fwd = "keras_predict_fileorder"
                why = f"[{cls}/{_mode}] from {_table}: the original model runs with Keras predict(): {_basis}"
            skipped.append(f"the custom kernels are not used: {class_route(cls, cap, _mode)[1]}")
            why += " (torch is not imported)"
        else:
            why = f"[{cls}/{_mode}] the custom kernels cannot start: torch/chrombpnet_k1 is missing"
            skipped.append("the custom kernels cannot start: torch/chrombpnet_k1 is missing")
    _route_table = _table
    if fwd == "k1":
        nd, nd_why = False, "n/a (not used by the custom kernels)"
    elif tfv.startswith("2.15"):
        nd, nd_why = False, "off: it would change the rounding with TensorFlow 2.15"
        skipped.append("the faster dilated convolution is off: it would change the rounding with TensorFlow 2.15")
    elif cls in NATIVE_DILATION_CLASS_TABLE and NATIVE_DILATION_CLASS_TABLE[cls]:
        nd, nd_why = True, f"on: {NATIVE_DILATION_CLAUSE.get(cls, cls + ' gives the same output as the original')}"
    elif cls in NATIVE_DILATION_STOCK_ROUTE:
        nd, nd_why = False, f"off, to match the original exactly (if on: {NATIVE_DILATION_CLAUSE.get(cls, cls)})"
        skipped.append("the faster dilated convolution is off: it would change the rounding on this GPU")
    elif cap:
        nd, nd_why = False, "off: not tested on this GPU"
    elif cls in _REASON_OFF:
        nd, nd_why = False, "off: " + _REASON_OFF[cls]
        skipped.append("the faster dilated convolution is off: " + _REASON_OFF[cls])
    else:
        nd, nd_why = True, f"on, but not compared with the original on this device ({cls!r})"
    # Disable native dilation in deterministic mode, where it is slower.
    _det_env = [
        k
        for k in ("TF_USE_DEFAULT_CONV_ALGO", "TF_DETERMINISTIC_OPS", "CHROMBPNET_DET_SUBPROCESS")
        if os.environ.get(k) == "1"
    ]
    if nd and _det_env:
        _was = "it is otherwise on for this GPU"
        nd = False
        nd_why = f"off in deterministic runs ({'/'.join(_det_env)}=1), where it is slower; {_was}"
        skipped.append("the faster dilated convolution is off in deterministic runs")
    wu = True
    tail, tail_why = TAIL_CLASS_TABLE.get(
        cls, ("stock", f"the last batch is not padded on this GPU ({cls!r}), as padding can change the rounding")
    )
    if tail == "padded" and _mode == "det" and not tfv.startswith("2.8."):
        tail, tail_why = "stock", "padding can change the rounding with this TensorFlow version"
    if torch_ok and fwd == "k1":
        why = (
            f"the custom kernels are on: torch {tv.get('torch')} from {tv.get('source')}; "
            + (
                (
                    f"bpnet-lite {tv['vendored'].get('bpnet_lite')} + tangermeme {tv['vendored'].get('tangermeme')} "
                    f"bundled ({tv['vendor_dir']}, MIT)"
                )
                if tv.get("vendored")
                else "bpnet-lite/tangermeme from the environment"
            )
            + f" | {why}"
        )
    elif torch_ok and tv.get("source") and tv["source"] != "default sys.path":
        skipped.append(f"torch was imported from {tv['source']}")
    _pin = NATIVE_DILATION_BATCH_PIN.get(cls) if (nd and fwd != "k1") else None
    # the K1 conv arithmetic follows the mode: tensor-core TF32 at shipped numerics (stock's own precision class), fp32 FFMA chains in stock's order under the recipe (bitwise)
    _prec = ("tf32" if _mode == "prod" else "ieee") if fwd == "k1" else None
    if fwd == "k1":
        why += (
            "; TF32 convolutions on the tensor cores"
            if _prec == "tf32"
            else "; convs fp32 in stock's deterministic order (bitwise)"
        )
    return {
        "gpu_class": cls,
        "gpu_name": name,
        "compute_cap": cap,
        "mode": _mode,
        "forward": fwd,
        "forward_reason": why,
        "precision": _prec,
        "tc_tile": arch_tc_tile(kit_root, arch_key(cap, cls)) if _prec == "tf32" else None,
        "k1_wanted": bool(_k1_default),
        "native_dilation": nd,
        "native_dilation_reason": nd_why,
        "batch_pin": _pin,
        "warmup": wu,
        "tail": tail,
        "tail_reason": tail_why,
        "skipped": skipped,
        "torch_stack": {"present": torch_ok, **tv},
        "tensorflow": tfv or None,
        "kit_version": KIT_LINE_VERSION[1:],
        "fixed_cost_s": {"class_detection": round(_t_det, 3), "k1_stack_import_and_probe": round(_t_probe, 3)},
    }


def k1_first_process_terms(bias_h5, nobias_h5):
    """Run K1's one-time startup steps, such as CUDA initialization, and return their timings."""
    import time as _t

    out = {}
    try:
        t = _t.time()
        import torch

        torch.cuda.init()
        _x = torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        out["cuda_context_init"] = round(_t.time() - t, 3)
    except Exception as e:
        out["cuda_context_init"] = f"n/a ({type(e).__name__}: {str(e)[:60]})"
    try:
        t = _t.time()
        nb = 0
        for h in (bias_h5, nobias_h5):
            if h and os.path.isfile(h):
                with open(h, "rb") as fh:
                    while True:
                        b = fh.read(1 << 24)
                        if not b:
                            break
                        nb += len(b)
        out["weights_pagein"] = round(_t.time() - t, 3) if nb else "n/a (no weight files given)"
        out["weights_bytes"] = nb
    except Exception as e:
        out["weights_pagein"] = f"n/a ({type(e).__name__})"
    try:
        t = _t.time()
        from triton.compiler.compiler import triton_key

        triton_key()
        out["triton_key"] = round(_t.time() - t, 3)
    except Exception as e:
        out["triton_key"] = f"n/a ({type(e).__name__}: {str(e)[:60]})"
    try:
        t = _t.time()
        import triton
        from triton.runtime.driver import driver as _drv

        _target = _drv.active.get_current_target()
        from triton.backends import backends as _bk

        _be = _bk["nvidia"].compiler(_target)
        _be.hash()
        out["backend_hash"] = round(_t.time() - t, 3)
    except Exception as e:
        out["backend_hash"] = f"n/a ({type(e).__name__}: {str(e)[:60]})"
    return out


KIT_LINE_VERSION = "v0.12.73"
