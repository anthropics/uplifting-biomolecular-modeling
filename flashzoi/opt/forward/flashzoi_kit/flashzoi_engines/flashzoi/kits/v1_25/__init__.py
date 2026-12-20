"""Flashzoi kit v1.25: `KitRunner(model)` attaches the `exact` optimizations to a Borzoi model."""

from __future__ import annotations

import os
import threading
import time

_T_IMPORT0 = time.perf_counter()

JIT_COMPILE_LOG = []  # Durations of Triton compile() calls in this process.


_HOOK_BOUND = []


def _unhook_triton_compile() -> bool:
    """Restore the original Triton compile functions."""
    ok = True
    while _HOOK_BOUND:
        mod, name, orig = _HOOK_BOUND.pop()
        setattr(mod, name, orig)
        ok = ok and getattr(mod, name) is orig
    return ok


def _hook_triton_compile() -> str:
    """Wrap Triton's compile() to log call durations."""
    try:
        import triton.compiler as _tcm, triton.compiler.compiler as _tcc
        import triton.runtime.jit as _tj
    except Exception as e:  # noqa: BLE001  # The kit still runs without the hook.
        return f"not timing compilation ({type(e).__name__})"
    orig = _tcc.compile

    def _timed(*a, **k):
        _t = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            JIT_COMPILE_LOG.append(time.perf_counter() - _t)

    bound = []
    for mod, name in ((_tcc, "compile"), (_tcm, "compile"), (_tj, "compile")):
        if getattr(mod, name, None) is orig:
            setattr(mod, name, _timed)
            bound.append(mod.__name__)
            _HOOK_BOUND.append((mod, name, orig))
    return "timing compilation in " + ", ".join(bound) if bound else "not timing compilation"


def triton_cache_dir() -> str:
    """Return the Triton cache directory in effect for this process."""
    return os.environ.get("TRITON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".triton", "cache")


JIT_CACHE_DIR = None


def jit_after_job() -> dict:
    """Return Triton compile statistics for this process.

    Call after the last forward pass. A compile() that takes under 1 s counts as a cache hit.
    """
    log = list(JIT_COMPILE_LOG)
    real = [d for d in log if d >= 1.0]
    return {
        "compile_calls": len(log),
        "max_ms": round(max(log) * 1000, 1) if log else 0.0,
        "real_compiles": len(real),
        "cache_dir": JIT_CACHE_DIR,
        "verdict": (
            "no kernel took a second or more to compile or load"
            if not real
            else f"{len(real)} kernel(s) compiled (the first took {[round(d, 2) for d in real][:6]} s)"
        ),
    }


ARM = "v1.25"
IMPORT_WALL = {"import_s": 0.0, "jit_started_at": None, "jit_started_after_import_s": None}
_JIT = {"started": False, "lock": threading.Lock()}
JIT_CACHE_STATUS = "not started"


def jit_start(reason: str) -> bool:
    """Attach the compile hook once per process and return True on the first call."""
    global JIT_CACHE_DIR, JIT_CACHE_STATUS
    with _JIT["lock"]:
        if _JIT["started"]:
            return False
        _JIT["started"] = True
        IMPORT_WALL["jit_started_at"] = reason
        IMPORT_WALL["jit_started_after_import_s"] = time.perf_counter() - _T_IMPORT0
        hook = _hook_triton_compile()
        JIT_CACHE_DIR = triton_cache_dir()
        try:
            n = sum(len(files) for _, _, files in os.walk(JIT_CACHE_DIR))
        except OSError:
            n = 0
        JIT_CACHE_STATUS = f"Triton cache {JIT_CACHE_DIR} ({n} files at startup); {hook}"
        return True


LEVERS = (
    "stage1", "sites", "crop", "head", "precast", "graph", "pinned", "ln_fused", "decoder_fused", "transformer_fused",
    "relu_epilogue", "skip_fused", "decoder_fused2",
)
ALL = frozenset(LEVERS)
PINS = {
    "device_names": ["NVIDIA H100 80GB HBM3", "NVIDIA H200"],
    "device_classes": [
        {"class": "h100", "sm": [9, 0], "memory_mib": 81559},
        {"class": "h200", "sm": [9, 0], "memory_mib": 143771},
    ],
    "act_dtype": "float16",
    "stage1": ["mma", [64, 128, 8]],
    "stage1_order": 0,
    "crop": "aligned",
    "bias_fold": True,
    "head": "baddbmm",
    "stack": "nchw",
    "tower": "nhwc",
    "precast": "fp16 (fz_exact.precast_bf16 casts to ACT_DTYPE)",
    "graph": True,
    "pinned_lease_pool": True,
    "stack_kwargs": {
        "decoder_fused": True,
        "transformer_fused": True,
        "relu_epilogue": True,
        "skip_fused": True,
        "decoder_fused2": True,
    },
    "pre_stack": ["swap_layernorms"],
}
LEVER_CLASS = {
    "stage1": "exact on the pinned stack (Triton stage-1 kernel; the class is per image/GPU)",
    "sites": (
        "exact on the pinned stack (PyTorch's own invstd; hybrid NHWC tower on cuDNN 9.1 fp16) — the channels_last "
        "conv is NOT bitwise on cuDNN 9.10 (fz_exact.py:590-593, res_tower.0.conv_layer): the class holds per image"
    ),
    "crop": (
        "exact on the pinned stack at batch 1 with the 8-aligned windows (the unaligned crop is NOT bitwise on cuDNN "
        "9.1); the class holds per batch shape"
    ),
    "head": "exact on the pinned stack (the original's convolution, then its bias and softplus in one kernel)",
    "precast": "always exact (casts the weights to float16 once, where autocast does so in every call)",
    "graph": "always exact (replays the same kernels from a CUDA graph)",
    "pinned": "always exact (only changes how results are copied to the CPU)",
    "ln_fused": "exact with the tested versions (a replica of PyTorch's LayerNorm with float16 input and output)",
    "decoder_fused": "exact with the tested versions (the decoder's BatchNorm and GELU in one kernel)",
    "transformer_fused": "exact with the tested versions (each residual addition and the next LayerNorm in one kernel)",
    "relu_epilogue": (
        "exact with the tested versions (the first feed-forward layer's bias and ReLU in its matrix multiplication)"
    ),
    "skip_fused": "exact with the tested versions (the skip connections' bias and transpose in one kernel)",
    "decoder_fused2": (
        "exact with the tested versions (one kernel each for upsampling and addition, BatchNorm and GELU, and the "
        "head's bias and softplus)"
    ),
}


from . import _wrap

globals().update(
    _wrap.build(
        __name__, ARM, PINS, LEVERS, LEVER_CLASS, stack_kwargs=PINS["stack_kwargs"], pre_stack=tuple(PINS["pre_stack"])
    )
)
remove = _wrap.remove
IMPORT_WALL["import_s"] = time.perf_counter() - _T_IMPORT0
