"""Custom CUDA mma.sync triangle attention kernels for sm_80 and sm_90.

Kernels are compiled with nvcc and launched on torch's current stream, so CUDA graph capture works.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import threading

import torch

try:
    from .. import Refused
except Exception:  # pragma: no cover

    class Refused(RuntimeError):
        def __init__(self, reason, cell=None):
            self.reason = reason
            self.cell = cell or {}
            super().__init__(f"triattn_exact refused: {reason} cell={self.cell}")


from .. import _paths

_HERE = os.path.dirname(os.path.abspath(__file__))


class _LaunchArgsV1(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("bias", ctypes.c_void_p),
        ("bias_bf16", ctypes.c_int),
        ("mask", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("B", ctypes.c_int),
        ("N", ctypes.c_int),
        ("H", ctypes.c_int),
        ("S", ctypes.c_int),
        ("sqB", ctypes.c_longlong),
        ("sqN", ctypes.c_longlong),
        ("sqH", ctypes.c_longlong),
        ("sqS", ctypes.c_longlong),
        ("skB", ctypes.c_longlong),
        ("skN", ctypes.c_longlong),
        ("skH", ctypes.c_longlong),
        ("skS", ctypes.c_longlong),
        ("svB", ctypes.c_longlong),
        ("svN", ctypes.c_longlong),
        ("svH", ctypes.c_longlong),
        ("svS", ctypes.c_longlong),
        ("sbB", ctypes.c_longlong),
        ("sbH", ctypes.c_longlong),
        ("sbQ", ctypes.c_longlong),
        ("sbK", ctypes.c_longlong),
        ("smB", ctypes.c_longlong),
        ("smN", ctypes.c_longlong),
        ("scale", ctypes.c_float),
        ("G", ctypes.c_int),
        ("nwarps", ctypes.c_int),
        ("bias_fast", ctypes.c_int),
        ("stream", ctypes.c_void_p),
    ]


_lock = threading.Lock()


def _nvcc():
    for c in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        p = os.path.join(c, "bin", "nvcc")
        if c and os.path.exists(p):
            return p
    return "nvcc"


_SRC_V3 = _paths.csrc_dir("cuda_mma", "triattn_v3.cu")
_libs = {}


def build(which="v3", verbose=False, extra_flags=()):
    """Compile (or reuse) the shared library for kernel `which`; returns its path."""
    path = _paths.kernel_source("cuda_mma", os.path.basename({"v3": _SRC_V3}[which]))
    with open(path, "rb") as f:
        src = f.read()
    try:
        ver = subprocess.run([_nvcc(), "--version"], capture_output=True, text=True).stdout
    except Exception as e:
        raise Refused(f"nvcc not available: {e}")
    archs = os.environ.get("TRIATTN_EXACT_ARCHS", "80;90").split(";")
    # every FMA in the kernels is explicit
    flags = ["-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC", "-lineinfo", "--fmad=false"]
    for a_ in archs:
        flags += ["-gencode", f"arch=compute_{a_},code=sm_{a_}"]
    flags += list(extra_flags)
    key = hashlib.sha1(src + ver.encode() + " ".join(flags).encode()).hexdigest()[:16]
    cache = _cache_dir()
    so = os.path.join(cache, f"cuda_mma_{which}_{key}.so")
    if not os.path.exists(so):
        tmp = so + f".{os.getpid()}.tmp"
        cmd = [_nvcc(), *flags, "-o", tmp, path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("nvcc failed:\n" + r.stdout + r.stderr)
        if verbose:
            print(r.stdout, r.stderr)
        os.replace(tmp, so)
    return so


def _load(which="v3"):
    with _lock:
        lib = _libs.get(which)
        if lib is None:
            so = build(which)
            lib = ctypes.CDLL(so)
            if which == "v3":
                lib.triattn_v3_launch.argtypes = [ctypes.POINTER(_LaunchArgsV2)]
                lib.triattn_v3_launch.restype = ctypes.c_int
                lib.triattn_v3_vscan.argtypes = [ctypes.POINTER(_LaunchArgsV2), ctypes.c_void_p]
                lib.triattn_v3_vscan.restype = ctypes.c_int
                assert lib.triattn_v3_sizeof_launchargs() == ctypes.sizeof(_LaunchArgsV2), (
                    lib.triattn_v3_sizeof_launchargs(),
                    ctypes.sizeof(_LaunchArgsV2),
                )
            _libs[which] = lib
        return lib


def _as5d(t, name):
    if t.dim() == 4:
        return t.unsqueeze(0)
    if t.dim() != 5:
        raise Refused(f"{name} must be 4-D or 5-D, got {t.dim()}-D")
    return t


def default_scale(D):
    return 1.0 / math.sqrt(D)


def _check_inputs(q, k, v, bias, mask):
    q = _as5d(q, "q")
    k = _as5d(k, "k")
    v = _as5d(v, "v")
    bias = _as5d(bias, "bias")
    B, N, H, S, D = q.shape
    if D != 32:
        raise Refused(f"head_dim {D} not served (D=32 only)")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise Refused(f"dtype {q.dtype}/{k.dtype}/{v.dtype} not served (bf16 only)")
    if tuple(k.shape) != (B, N, H, S, D) or tuple(v.shape) != (B, N, H, S, D):
        raise Refused(f"k/v shape {tuple(k.shape)}/{tuple(v.shape)} != q shape {tuple(q.shape)} (Q==K required)")
    if not q.is_cuda:
        raise Refused(f"q on {q.device}: CUDA tensors only")
    for name, t in (("k", k), ("v", v), ("bias", bias), ("mask", mask)):  # A host pointer would fault in the kernel.
        if t is not None and t.device != q.device:
            raise Refused(f"{name} is on {t.device} but q is on {q.device}: all inputs must be on the same CUDA device")
    if S < 1 or N < 1 or B < 1:
        raise Refused(f"empty problem B={B} N={N} S={S}")
    # The base address and rows must be 16-byte aligned.
    for name, t, align in (("q", q, 16), ("k", k, 16), ("v", v, 16)):
        if t.stride(-1) != 1:
            raise Refused(f"{name} last-dim stride {t.stride(-1)} != 1 (need contiguous head_dim)")
        if t.data_ptr() % align:
            raise Refused(f"{name} base address not {align}-byte aligned")
        need = align // 2
        for i, s_ in enumerate(t.stride()[:-1]):
            if t.shape[i] > 1 and s_ % need:
                raise Refused(f"{name} stride[{i}]={s_} not a multiple of {need} elements ({align}B rows needed)")
    if bias.dtype not in (torch.float32, torch.bfloat16):
        raise Refused(f"bias dtype {bias.dtype} not served (fp32 or bf16)")
    if (
        bias.dim() != 5
        or bias.shape[1] != 1
        or bias.shape[2] != H
        or bias.shape[3] != S
        or bias.shape[4] != S
        or bias.shape[0] != B
    ):
        raise Refused(
            f"bias shape {tuple(bias.shape)} not [B,1,H,S,S] with B={B} (the library rejects other batch dims)"
        )
    if bias.data_ptr() % bias.element_size():
        raise Refused("bias base address misaligned")
    if mask is not None:
        mask = _as5d(mask, "mask")
        if mask.dtype != torch.bool:
            mask = mask != 0
        if tuple(mask.shape) != (B, N, 1, 1, S):
            raise Refused(f"mask shape {tuple(mask.shape)} not [B,N,1,1,S]")
        if mask.stride(-1) != 1 and S > 1:
            mask = mask.contiguous()
    return q, k, v, bias, mask


def fallback_threshold():
    """Under the default environment the library serves S_q <= T (T=100) with a torch fallback whose bits differ
    from the kernel's; CUEQ_TRIATTN_FALLBACK_THRESHOLD moves T."""
    v = os.environ.get("CUEQ_TRIATTN_FALLBACK_THRESHOLD")
    try:
        return int(float(v)) if v is not None and v != "" else 100
    except ValueError:
        return 100


DEFAULT_IMPL = "v3"


def _bias_fast(b5):
    es = b5.element_size()
    if b5.stride(-1) != 1 and b5.shape[-1] > 1:
        return 0
    for d in (0, 2, 3):
        if b5.shape[d] > 1 and (b5.stride(d) * es) % 16 != 0:
            return 0
    return 1 if b5.data_ptr() % 16 == 0 else 0


class _LaunchArgsV2(ctypes.Structure):
    _fields_ = list(_LaunchArgsV1._fields_) + [("cfg", ctypes.c_int), ("pad_", ctypes.c_int), ("vbad", ctypes.c_void_p)]


# Minimum query blocks for running a separate NaN/Inf pre-pass over V.
VSCAN_MIN_QBLOCKS = int(os.environ.get("TRIATTN_EXACT_VSCAN_QBLOCKS", "4"))


# cfg id -> (G pair rows per CTA, BM query rows per CTA, threads, stages).
V2_CFG = {
    0: (4, 64, 256, 2),
    1: (2, 64, 256, 2),
    2: (2, 64, 128, 2),
    3: (1, 64, 128, 2),
    4: (2, 128, 256, 2),
    5: (2, 128, 256, 3),
    6: (4, 128, 512, 2),
    7: (4, 128, 512, 3),
    8: (4, 64, 256, 3),
    9: (4, 16, 128, 2),
    10: (4, 32, 256, 2),
}  # Configs 9 and 10 use a small BM for tail rows.
# Run leftover S % BM query rows as a second, small-BM launch.
TAIL_SPLIT = os.environ.get("TRIATTN_EXACT_TAIL_SPLIT", "1") == "1"


def plan_rows(S, BM):
    """Return (main_rows, tail_rows, tail_cfg), possibly splitting off a partial last block."""
    rem = S % BM
    # The extra launch does not pay off on short inputs.
    if not TAIL_SPLIT or rem == 0 or S - rem < 256 or rem > (3 * BM) // 4:
        return S, 0, None
    tail_cfg = 9 if rem <= 16 else (10 if rem <= 32 else (0 if rem <= 64 else None))
    if tail_cfg is None:
        return S, 0, None
    return S - rem, rem, tail_cfg


V2_DEFAULT_ORDER = [4, 0, 2, 3]  # Candidate configs for automatic selection.


_CFG_RELCOST = {4: 1.00, 0: 1.09, 2: 1.20, 3: 1.35}  # Relative cost per padded element for each config.


def pick_cfg_id(B, N, H, S):
    """Return the cheapest config that fills the GPU, else the smallest CTA shape."""
    best, best_cost = 3, None
    for cfg in V2_DEFAULT_ORDER:
        G, BM, thr, nst = V2_CFG[cfg]
        qblk, ngrp = (S + BM - 1) // BM, (N + G - 1) // G
        ctas = qblk * H * B * ngrp
        if ctas < 2 * 132 and cfg != 3:
            continue
        main_rows, tail_rows, tail_cfg = plan_rows(S, BM)
        # 24 extra rows approximate the cost of the tail launch.
        rows = qblk * BM if not tail_rows else main_rows + V2_CFG[tail_cfg][1] + 24
        cost = rows * ngrp * G * _CFG_RELCOST.get(cfg, 1.5)
        if best_cost is None or cost < best_cost:
            best, best_cost = cfg, cost
    return best


_CFG_BY_SHAPE = {(4, 8): 0, (2, 8): 1, (2, 4): 2, (1, 4): 3}


def _stage_bias(b5):
    """Copy the bias to a 16-byte aligned buffer if cp.async cannot stream it in place."""
    if _bias_fast(b5) or os.environ.get("TRIATTN_EXACT_BIAS_INPLACE") == "1":
        return b5
    Bb, _, H, S, _ = b5.shape
    per16 = 16 // b5.element_size()
    Sp = (S + per16 - 1) // per16 * per16
    buf = torch.empty((Bb, 1, H, S, Sp), dtype=b5.dtype, device=b5.device)
    st = buf[..., :S]
    st.copy_(b5)
    return st


def _cache_dir():
    return _paths.cache_dir()


def _fill_launch_args(a, q5, k5, v5, b5, m5, out, scale):
    B, N, H, S, D = q5.shape
    a.q, a.k, a.v, a.bias = q5.data_ptr(), k5.data_ptr(), v5.data_ptr(), b5.data_ptr()
    a.bias_bf16 = 1 if b5.dtype == torch.bfloat16 else 0
    a.mask = m5.data_ptr() if m5 is not None else None
    a.out = out.data_ptr()
    a.B, a.N, a.H, a.S = B, N, H, S
    a.sqB, a.sqN, a.sqH, a.sqS = [q5.stride(i) for i in range(4)]
    a.skB, a.skN, a.skH, a.skS = [k5.stride(i) for i in range(4)]
    a.svB, a.svN, a.svH, a.svS = [v5.stride(i) for i in range(4)]
    a.sbB = b5.stride(0) if b5.shape[0] == B else 0
    a.sbH, a.sbQ, a.sbK = b5.stride(2), b5.stride(3), b5.stride(4)
    if m5 is not None:
        a.smB = m5.stride(0) if m5.shape[0] == B else 0
        a.smN = m5.stride(1)
    else:
        a.smB = a.smN = 0
    a.scale = float(default_scale(D) if scale is None else scale)
    a.bias_fast = _bias_fast(b5)
    a.stream = torch.cuda.current_stream(q5.device).cuda_stream


def _attention_v1(q5, k5, v5, b5, m5, scale, G=None, nwarps=None, impl="v3", cfg=None, cx=None):
    B, N, H, S, D = q5.shape
    if impl == "v3":
        if cfg is None:
            cfg = _CFG_BY_SHAPE.get((G, nwarps)) if (G and nwarps) else pick_cfg_id(B, N, H, S)
            if cfg is None:
                raise ValueError(f"no v2 config for G={G} nwarps={nwarps}")
        G = V2_CFG[cfg][0]
    nwarps = int(nwarps or 4)
    if B * ((N + G - 1) // G) > 65535:
        raise Refused(f"B*ceil(N/G)={B * ((N + G - 1) // G)} > 65535 grid limit", cell=dict(B=B, N=N))
    lib = _load(impl)
    if impl == "v3":
        b5 = _stage_bias(b5)
    out = torch.empty((B, N, H, S, D), dtype=torch.bfloat16, device=q5.device)
    a = _LaunchArgsV2()
    tail_rows, tail_cfg = 0, None
    if impl == "v3":
        a.cfg = int(cfg)
    vb = None
    if impl == "v3":
        main_rows, tail_rows, tail_cfg = plan_rows(S, V2_CFG[int(cfg)][1])
        a.pad_ = int(tail_rows)  # A positive pad_ limits this main launch to rows [0, S - tail_rows).
        nqblk = (S + V2_CFG[int(cfg)][1] - 1) // V2_CFG[int(cfg)][1] + (1 if tail_rows else 0)
        if m5 is not None and nqblk >= VSCAN_MIN_QBLOCKS:
            # exactness guard for masked-tile skipping (0*NaN must propagate): one pre-pass over the masked part of V marks
            # (b,n,h,tile) tiles holding NaN/Inf; cheaper than every q-block CTA re-scanning them (the in-kernel fallback)
            vb = torch.empty(B * N * H * ((S + 63) // 64), dtype=torch.uint8, device=q5.device)
    _fill_launch_args(a, q5, k5, v5, b5, m5, out, scale)
    a.G, a.nwarps = G, nwarps
    with torch.cuda.device(q5.device):
        if vb is not None:
            rc = lib.triattn_v3_vscan(ctypes.byref(a), ctypes.c_void_p(vb.data_ptr()))
            if rc != 0:
                raise RuntimeError(f"triattn_v3_vscan failed rc={rc}")
            a.vbad = vb.data_ptr()
        rc = lib.triattn_v3_launch(ctypes.byref(a))
        if rc == 0 and tail_rows:  # Launch the leftover S % BM rows with a small-BM config.
            a.cfg = int(tail_cfg)
            a.G = V2_CFG[int(tail_cfg)][0]
            a.nwarps = V2_CFG[int(tail_cfg)][2] // 32
            a.pad_ = -int(tail_rows)
            rc = lib.triattn_v3_launch(ctypes.byref(a))
    if rc != 0:
        raise RuntimeError(f"triattn_{impl}_launch failed rc={rc} (G={G}, nwarps={nwarps})")
    return out


def attention(
    q,
    k,
    v,
    bias,
    mask=None,
    scale=None,
    return_aux=False,
    *,
    sw=None,
    block_n=None,
    nwarps=None,
    debug_aux=False,
    force_kernel=False,
    impl=None,
    G=None,
    cfg=None,
    cx=None,
    **unexpected,
):
    """Compute forward triangle attention with cuequivariance_torch semantics.

    `force_kernel` runs the kernel even when S is at or below the fallback threshold.
    """
    if return_aux:
        raise Refused(
            "return_aux=True is not served by the cuda_mma route (library lse/max side outputs not reproduced here)"
        )
    if unexpected:
        raise Refused(f"unsupported keyword arguments {sorted(unexpected)} (e.g. kv_lengths)")
    q5, k5, v5, b5, m5 = _check_inputs(q, k, v, bias, mask)
    B, N, H, S, D = q5.shape
    if not force_kernel and S <= fallback_threshold():
        raise Refused(
            f"S={S} <= CUEQ_TRIATTN_FALLBACK_THRESHOLD={fallback_threshold()}: the library takes its torch fallback "
            "path here (different arithmetic); kernel path only",
            cell=dict(S=S),
        )
    if B * N > 65535:
        raise Refused(f"B*N={B * N} > 65535 grid limit of this launcher", cell=dict(B=B, N=N))
    if impl is None:
        impl = None if (sw or block_n or debug_aux) else DEFAULT_IMPL
    if impl == "v3":
        return _attention_v1(q5, k5, v5, b5, m5, scale, G=G, nwarps=nwarps, impl=impl, cfg=cfg, cx=cx)
    raise Refused("only impl='v3' is served, without sw, block_n or debug_aux")


DEVICE_CLASSES_SERVED = ("H100_SXM", "H100_PCIe", "H100_NVL", "H200", "A100_SXM_80GB", "A100_PCIe_80GB")
LIB_VERSIONS_SERVED = ("0.11.1", "0.10.0")
CAPABILITY = (
    "bf16 q/k/v, D=32, any B/N/H, S > CUEQ_TRIATTN_FALLBACK_THRESHOLD (default 100; kernel path only), bias "
    "fp32|bf16 [B,1,H,S,S] (any strides), mask None|bool-like [B,N,1,1,S], q/k/v last-dim contiguous with "
    "16-B aligned base and rows (strided ENGINE views served in place), all tensors on one CUDA device, "
    "sm_80+ (built for 8.0;9.0)"
)


def device_class(device):
    """Map a device or name to a DEVICE_CLASSES_SERVED entry, else return the name."""
    if isinstance(device, str) and device in DEVICE_CLASSES_SERVED:
        return device
    try:
        name = torch.cuda.get_device_name(device) if not isinstance(device, str) else device
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001
        name = str(device)
    n = name.upper().replace("-", " ")
    if "H200" in n:
        return "H200"
    if "H100" in n:
        if "PCIE" in n:
            return "H100_PCIe"
        if "NVL" in n:
            return "H100_NVL"
        return "H100_SXM"
    if "A100" in n:
        return "A100_PCIe_80GB" if "PCIE" in n else "A100_SXM_80GB"
    return name


_device_class = device_class


def supports(q, k, v, bias, mask, scale, lib_version, device):
    """Return (ok, reason) for whether this build can run the call.

    It checks capability only, not that outputs match the library's.
    """
    try:
        q5, k5, v5, b5, m5 = _check_inputs(q, k, v, bias, mask)
    except Refused as e:
        return False, e.reason
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as e:
        return False, f"input check failed: {type(e).__name__}: {e}"
    if str(lib_version) not in LIB_VERSIONS_SERVED:
        return (
            False,
            f"cuequivariance_torch=={lib_version} not characterised by this route (serves {LIB_VERSIONS_SERVED})",
        )
    dc = device_class(device)
    if dc not in DEVICE_CLASSES_SERVED:
        return False, f"device class {dc!r} not served (sm_80/sm_90 build: {DEVICE_CLASSES_SERVED})"
    S = q5.shape[-2]
    if S <= fallback_threshold():
        return False, (
            f"S={S} <= CUEQ_TRIATTN_FALLBACK_THRESHOLD={fallback_threshold()}: the library takes its torch fallback "
            "path here (different arithmetic); kernel path only"
        )
    if scale is not None:
        try:
            float(scale)
        except Exception:
            return False, f"scale {scale!r} is not a number"
    return True, f"cuda_mma v3 kernel path: bf16 D=32 S={S} on {dc}, cuequivariance_torch=={lib_version}"
