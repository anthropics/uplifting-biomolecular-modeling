"""Load the prebuilt ProGen2 kernel library through ctypes and wrap its launchers.

The library must pass its SHA256SUMS check and match torch's CUDA major version. Kernels launch on
the current CUDA stream.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BINARY = "libew_progen2.so"
SOURCE = "kernels.cu"
SUMS = "SHA256SUMS"
_lib = None
_record = None
_SUMS_VERDICTS: dict = {}
BINARIES_HELD: dict = {}


class KitRefused(RuntimeError):
    """Raised when a kit check or precondition fails."""


def _cudart_preload():
    """Load torch's libcudart globally so the library binds to the same runtime."""
    import glob

    cands = []
    try:
        import nvidia.cuda_runtime as nvrt

        cands += glob.glob(os.path.join(os.path.dirname(nvrt.__file__), "lib", "libcudart.so.12*"))
    except Exception:  # noqa: BLE001
        pass
    cands += [m.split()[-1] for m in open("/proc/self/maps").read().splitlines() if "libcudart.so" in m]
    for c in cands:
        if os.path.exists(c):
            return ctypes.CDLL(c, mode=ctypes.RTLD_GLOBAL)
    return None


REBUILD = "to rebuild it, run 'python -m progen2_engines.progen2.kits.fused_ops.build' in opt/forward"


def _read_sums(path: str) -> dict:
    out: dict = {}
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise ValueError(f"{path}: expected '<sha256>  <name>', got {ln!r}")
            out[parts[1].strip()] = parts[0].lower()
    return out


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sums_refusal(path: str):
    """Return why the library fails its SHA256SUMS check, or None if it passes.

    Libraries outside this directory with no SHA256SUMS are not checked.
    """
    p = os.path.abspath(path)
    if p in _SUMS_VERDICTS:
        return _SUMS_VERDICTS[p]
    shipped = os.path.dirname(p) == HERE
    name = os.path.basename(p) if shipped else p
    sums = os.path.join(os.path.dirname(p), SUMS)
    reason = digest = None
    if not os.path.isfile(sums):
        if shipped:
            reason = f"no {SUMS} file next to it"
    else:
        try:
            want = _read_sums(sums).get(os.path.basename(p))
        except (OSError, ValueError):
            want = None
        if want is None:
            reason = f"not listed in {SUMS}"
        else:
            try:
                digest = _sha256_file(p)
            except OSError as e:
                reason = f"unreadable ({type(e).__name__})"
            else:
                if digest != want:
                    reason = f"sha256 is {digest[:16]}, but {SUMS} lists {want[:16]}"
    _SUMS_VERDICTS[p] = reason
    if reason is None:
        if digest is not None:
            BINARIES_HELD[p] = digest
    else:
        print(f"[progen2-opt] cannot verify {name}: {reason}", file=sys.stderr, flush=True)
    return reason


def cuda_major_of_build(build: dict):
    """Return the CUDA major version the library was built for, or None."""
    import re

    for line in build.get("nvcc") or []:
        m = re.search(r"release (\d+)\.", str(line))
        if m:
            return int(m.group(1))
    m = re.search(r"\+cu(\d{2,3})", str(build.get("torch") or ""))
    return int(m.group(1)[:2]) if m else None


def cuda_major_of_torch():
    v = getattr(torch.version, "cuda", None)
    return int(str(v).split(".")[0]) if v else None


def build_record(path: str | None = None) -> dict:
    p = os.path.join(os.path.dirname(path or os.path.join(HERE, BINARY)), "BUILD.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def kernel_image(build: dict, cc: tuple) -> tuple:
    """Pick the SASS or PTX image that runs on compute capability `cc`.

    Returns (kind, arch), ("unknown", None) if the build lists no gencode, or (None, reason) if no
    image is compatible.
    """
    import re

    sass, ptx = [], []
    for g in build.get("gencode") or []:
        m = re.search(r"arch=compute_(\d+)\w*,code=(sm|compute)_(\d+)", str(g))
        if m:
            n = int(m.group(3))
            (sass if m.group(2) == "sm" else ptx).append((n // 10, n % 10))
    if not sass and not ptx:
        return "unknown", None
    cc = (int(cc[0]), int(cc[1]))
    real = [a for a in sass if a[0] == cc[0] and a[1] <= cc[1]]
    if real:
        return "sass", max(real)
    virtual = [a for a in ptx if a <= cc]
    if virtual:
        return "ptx", max(virtual)
    return None, (
        f"{BINARY} does not support this GPU (sm_{cc[0]}{cc[1]}); it was built for "
        f"{', '.join('sm_%d%d' % a for a in sorted(sass)) or 'none'}, with PTX for "
        f"{', '.join('compute_%d%d' % a for a in sorted(ptx)) or 'none'}"
    )


def load(path: str | None = None, check_stack: bool = True):
    """Load and bind the library once, after the checksum and CUDA version checks."""
    global _lib, _record
    if _lib is not None:
        return _lib
    path = path or os.path.join(HERE, BINARY)
    if not os.path.exists(path):
        raise KitRefused(f"{path} is missing; {REBUILD}")
    why = sums_refusal(path)
    if why is not None:
        raise KitRefused(f"{BINARY} at {path} failed verification ({why}); {REBUILD}")
    build = build_record(path)
    if check_stack:
        built, running = cuda_major_of_build(build), cuda_major_of_torch()
        if built is not None and running != built:
            raise KitRefused(
                f"{BINARY} needs CUDA {built} (built with {(build.get('nvcc') or ['nvcc'])[0]} and torch "
                f"{build.get('torch')}), but torch {torch.__version__} uses CUDA "
                f"{getattr(torch.version, 'cuda', None)}; {REBUILD}"
            )
    _cudart_preload()
    lib = ctypes.CDLL(path)
    lib.ew_version.restype = ctypes.c_int
    lib.ew_gelu_new.restype = ctypes.c_int
    lib.ew_gelu_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.ew_gelu_new_autocast.restype = ctypes.c_int
    lib.ew_gelu_new_autocast.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.ew_rotary_split_qkv.restype = ctypes.c_int
    lib.ew_rotary_split_qkv.argtypes = (
        [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
        + [ctypes.c_int] * 7
        + [ctypes.c_void_p, ctypes.c_void_p]
        + [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64] * 3
        + [ctypes.c_void_p]
    )
    lib.ew_residual_add2.restype = ctypes.c_int
    lib.ew_residual_add2.argtypes = [ctypes.c_void_p] * 4 + [
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ew_attn_glue.restype = ctypes.c_int
    lib.ew_attn_glue.argtypes = (
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        + [ctypes.c_int] * 5
        + [
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
    )
    if lib.ew_version() != 1:
        raise KitRefused(f"{BINARY} has interface version {lib.ew_version()}, expected 1; {REBUILD}")
    _lib = lib
    _record = {"path": path, "sha256": BINARIES_HELD.get(os.path.abspath(path)), "build": build}
    return lib


def record() -> dict:
    if _record is None:
        raise KitRefused("the kernel library is not loaded")
    return dict(_record)


def _stream(t: torch.Tensor):
    return ctypes.c_void_p(torch.cuda.current_stream(t.device).cuda_stream)


def _check(rc: int, what: str):
    if rc != 0:
        raise KitRefused(f"the {what} kernel failed with code {rc} ({'CUDA error' if rc > 0 else 'invalid argument'})")


def _is_half(t: torch.Tensor) -> int:
    if t.dtype == torch.float16:
        return 1
    if t.dtype == torch.float32:
        return 0
    raise KitRefused(f"the custom kernels need float16 or float32 (got {t.dtype})")


def gelu_new(x: torch.Tensor, c0: float, c1: float) -> torch.Tensor:
    """Compute gelu_new in one kernel.

    `c0` and `c1` are the gelu_new constants in fp32.
    """
    if not x.is_contiguous():
        x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        _check(
            load().ew_gelu_new(x.data_ptr(), y.data_ptr(), n, _is_half(x), float(c0), float(c1), _stream(x)), "gelu_new"
        )
    return y


def gelu_new_autocast(x: torch.Tensor, c0: float, c1: float, out_half: bool) -> torch.Tensor:
    """Compute gelu_new as autocast does on fp16 `x`, returning fp16 or fp32."""
    if x.dtype != torch.float16:
        raise KitRefused(f"the GELU kernel needs float16 input under autocast (got {x.dtype})")
    if not x.is_contiguous():
        x = x.contiguous()
    y = torch.empty(x.shape, dtype=torch.float16 if out_half else torch.float32, device=x.device)
    n = x.numel()
    if n:
        _check(
            load().ew_gelu_new_autocast(
                x.data_ptr(), y.data_ptr(), n, 1 if out_half else 0, float(c0), float(c1), _stream(x)
            ),
            "gelu_new_autocast",
        )
    return y


def rotary_split_qkv(
    qkv: torch.Tensor,
    H: int,
    hd: int,
    rd: int,
    offset: int,
    costab: torch.Tensor,
    sintab: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    """Split qkv into q, k and v and apply rotary embeddings.

    qkv is [B, L, 3E]. The output buffers are [B, L, H, hd], with q_out and k_out in fp32.
    """
    B, L, E3 = qkv.shape
    E = E3 // 3
    assert E * 3 == E3 and H * hd == E and H % 8 == 0 and hd % 2 == 0 and rd % 2 == 0 and 0 < rd <= hd, (
        qkv.shape,
        H,
        hd,
        rd,
    )
    assert qkv.stride(2) == 1, qkv.stride()
    assert (
        costab.dtype == torch.float32
        and sintab.dtype == torch.float32
        and costab.is_contiguous()
        and sintab.is_contiguous()
    )
    assert costab.shape == sintab.shape and costab.shape[1] == rd // 2 and offset + L <= costab.shape[0], (
        costab.shape,
        offset,
        L,
    )
    for t, dt in ((q_out, torch.float32), (k_out, torch.float32), (v_out, qkv.dtype)):
        assert t.dtype == dt and t.shape == (B, L, H, hd) and t.stride(3) == 1 and t.device == qkv.device, (
            t.dtype,
            t.shape,
            t.stride(),
        )
    _check(
        load().ew_rotary_split_qkv(
            qkv.data_ptr(), qkv.stride(0), qkv.stride(1), _is_half(qkv), B, L, H, hd, rd, E, int(offset),
            costab.data_ptr(), sintab.data_ptr(),
            q_out.data_ptr(), q_out.stride(0), q_out.stride(1), q_out.stride(2),
            k_out.data_ptr(), k_out.stride(0), k_out.stride(1), k_out.stride(2),
            v_out.data_ptr(), v_out.stride(0), v_out.stride(1), v_out.stride(2), _stream(qkv),
        ),
        "rotary_split_qkv",
    )


def residual_add2(a: torch.Tensor, f: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Compute (a + f) + r with upstream's rounding and dtype promotion."""
    assert a.shape == f.shape == r.shape and a.dtype == f.dtype, (a.shape, f.shape, r.shape, a.dtype, f.dtype)
    a = a.contiguous()
    f = f.contiguous()
    r = r.contiguous()
    out_dtype = torch.promote_types(a.dtype, r.dtype)
    out = torch.empty(a.shape, dtype=out_dtype, device=a.device)
    n = a.numel()
    if n:
        _check(
            load().ew_residual_add2(
                a.data_ptr(), f.data_ptr(), r.data_ptr(), out.data_ptr(), n, _is_half(a), _is_half(r),
                _is_half(out), _stream(a),
            ),
            "residual_add2",
        )
    return out


def attn_glue(
    w: torch.Tensor, key_length: int, inv_scale: float, masked_value: float, amask: torch.Tensor | None
) -> torch.Tensor:
    """Scale the scores, apply the causal mask, and add the attention mask.

    w is [B, H, Lq, Lk]. amask is [B or 1, 1, 1, Lk] or None.
    """
    assert w.dim() == 4 and w.is_contiguous(), (w.shape, w.stride())
    B, H, Lq, Lk = w.shape
    out = torch.empty_like(w)
    if amask is not None:
        assert amask.shape == (B, 1, 1, Lk) or amask.shape == (1, 1, 1, Lk), amask.shape
        am_ptr, am_half, am_sb, am_sk = (
            amask.data_ptr(),
            _is_half(amask),
            (amask.stride(0) if amask.shape[0] == B else 0),
            amask.stride(3),
        )
    else:
        am_ptr, am_half, am_sb, am_sk = None, 0, 0, 0
    _check(
        load().ew_attn_glue(
            w.data_ptr(), out.data_ptr(), _is_half(w), B, H, Lq, Lk, int(key_length), float(inv_scale),
            float(masked_value), am_ptr, am_half, am_sb, am_sk, _stream(w),
        ),
        "attn_glue",
    )
    return out
