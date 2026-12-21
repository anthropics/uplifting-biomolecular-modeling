"""Run the cuda_mma triangle attention kernel from prebuilt cubins via the CUDA driver API.

Input checks, bias staging and config selection are shared with `triattn_exact.cuda_mma`, so the two
modules give bit-identical outputs. Nothing is compiled here.
"""

from __future__ import annotations

import ctypes
import os
import struct
import threading

import torch

from .. import cuda_mma as cm
from . import Refused, cubin_bytes, select_build, source_fingerprint
from . import driver as drv

ROUTE = "cuda_mma"
_OOM = getattr(torch.cuda, "OutOfMemoryError", MemoryError)

# Kernel parameter structs, passed by value, keyed by ABI.
_PV3 = {
    "cuda_mma.v3.2": struct.Struct("@6P6i18qf"),
    "cuda_mma.v3.3": struct.Struct("@6P8iP18qf"),
}
_VSCAN = struct.Struct("@P4qP2q3iP")
_VSCAN_OFFS = []
_o = 0
for _c in "PqqqqPqqiiiP":
    _al = 8 if _c in "Pq" else 4
    _o = (_o + _al - 1) // _al * _al
    _VSCAN_OFFS.append(_o)
    _o += _al
assert _VSCAN_OFFS[-1] + 8 == _VSCAN.size, (_VSCAN_OFFS, _VSCAN.size)


def _smem_bytes(abi, G, BM, NST, bias_bf16, has_mask, S):
    ntiles = (S + 63) // 64
    stage = G * 2 * 4096 + BM * 72 * (2 if bias_bf16 else 4)
    smem = NST * stage  # The prebuilt kernels keep Q in registers, not shared memory.
    if has_mask:
        smem += G * ntiles * 8 + (ntiles * 8 if abi == "cuda_mma.v3.3" else ntiles * 4)
    return smem


class _Tls(threading.local):
    def __init__(self):
        self.pbuf = ctypes.create_string_buffer(256)
        self.pargs = (ctypes.c_void_p * 1)(ctypes.addressof(self.pbuf))
        self.vbuf = ctypes.create_string_buffer(_VSCAN.size + 8)
        base = ctypes.addressof(self.vbuf)
        self.vargs = (ctypes.c_void_p * len(_VSCAN_OFFS))(*[base + o for o in _VSCAN_OFFS])


_tls = _Tls()
_state_lock = threading.Lock()
_loaded = {}  # (device index, selection key) -> (build, module)
_tree_fp = None
_certified_shas = None


def bind_certified(shas):
    """Set the default allowlist of cubin SHA-256 hashes."""
    global _certified_shas
    new = frozenset(shas)
    if _certified_shas != new:
        with _state_lock:
            _certified_shas = new
            _loaded.clear()


def tree_fingerprint():
    """Return the source fingerprint that builds must match when no SHA allowlist is given."""
    global _tree_fp
    if _tree_fp is None:
        _tree_fp = source_fingerprint(ROUTE) or ""
    return _tree_fp or None


def _stream_of(dev_index):
    try:
        return torch._C._cuda_getCurrentRawStream(dev_index)
    except (AttributeError, RuntimeError, TypeError):
        return torch.cuda.current_stream(dev_index).cuda_stream


def _torch_cuda_major():
    try:
        return int(str(torch.version.cuda).split(".")[0])
    except (TypeError, ValueError):
        return None


def resolve(device, toolkit=None, allowed_shas=None):
    """Return (build, module) for `device`, loading the cubin on first use.

    Raises `Refused` if no allowed build applies or the driver cannot load it.
    """
    idx = device.index if device.index is not None else torch.cuda.current_device()
    be = drv.backend()
    dev = drv.Device.get(idx)
    if allowed_shas is None and _certified_shas is not None:
        allowed_shas = _certified_shas
    key_env = (
        toolkit,
        tuple(sorted(allowed_shas)) if allowed_shas is not None else None,
        os.environ.get("TRIATTN_EXACT_PREBUILT_TOOLKIT"),
        os.environ.get("TRIATTN_EXACT_PREBUILT_SOURCE"),
    )
    ck = (idx, key_env)
    hit = _loaded.get(ck)
    if hit is not None:
        return hit
    with _state_lock:
        hit = _loaded.get(ck)
        if hit is not None:
            return hit
        build, why = select_build(
            ROUTE,
            dev.cc,
            be.driver_version(),
            tree_fingerprint=tree_fingerprint(),
            allowed_shas=allowed_shas,
            prefer_major=_torch_cuda_major(),
            toolkit=toolkit,
        )
        if build is None:
            raise Refused(f"prebuilt cuda_mma: {why}", {"route": ROUTE, "cc": dev.cc})
        if build.get("abi") not in _PV3:
            raise Refused(f"prebuilt cuda_mma: unknown kernel ABI {build.get('abi')} in manifest", {"route": ROUTE})
        try:
            entries = [k["entry"] for k in build["kernels"].values()]
        except (KeyError, TypeError, AttributeError) as e:
            raise Refused(f"prebuilt cuda_mma: manifest entry malformed ({type(e).__name__})", {"route": ROUTE})
        mod = drv.load_module(idx, build["cubin_sha256"], lambda: cubin_bytes(build), entries)
        hit = (build, mod)
        _loaded[ck] = hit
        return hit


def _launch_main(be, mod, build, kinfo, abi, q5, k5, v5, b5, m5, out, scale, bias_fast, q0, q_rows, vbad_ptr, stream):
    B, N, H, S, D = q5.shape
    G, BM, NST = kinfo["G"], kinfo["BM"], kinfo["nst"]
    n_groups = (N + G - 1) // G
    if B * n_groups > 65535:
        raise Refused(f"B*ceil(N/G)={B * n_groups} > 65535 grid limit", cell=dict(B=B, N=N))
    entry = kinfo["entry"]
    smem = _smem_bytes(abi, G, BM, NST, b5.dtype == torch.bfloat16, m5 is not None, S)
    if smem > mod.max_dyn_smem[entry]:
        raise Refused(
            f"S={S}: dynamic shared memory {smem} B exceeds the device limit "
            f"{mod.max_dyn_smem[entry]} B for this config",
            cell=dict(S=S),
        )
    sbB = b5.stride(0) if b5.shape[0] == B else 0
    smB = (m5.stride(0) if m5.shape[0] == B else 0) if m5 is not None else 0
    smN = m5.stride(1) if m5 is not None else 0
    mptr = m5.data_ptr() if m5 is not None else 0
    t = _tls
    if abi == "cuda_mma.v3.3":
        _PV3[abi].pack_into(
            t.pbuf, 0, q5.data_ptr(), k5.data_ptr(), v5.data_ptr(), b5.data_ptr(), mptr, out.data_ptr(), B, N, H, S,
            n_groups, bias_fast, q0, q_rows, vbad_ptr, q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            k5.stride(0), k5.stride(1), k5.stride(2), k5.stride(3), v5.stride(0), v5.stride(1), v5.stride(2),
            v5.stride(3), sbB, b5.stride(2), b5.stride(3), b5.stride(4), smB, smN, scale,
        )
        grid = ((q_rows + BM - 1) // BM, H, B * n_groups)
    else:
        _PV3[abi].pack_into(
            t.pbuf, 0, q5.data_ptr(), k5.data_ptr(), v5.data_ptr(), b5.data_ptr(), mptr, out.data_ptr(), B, N, H, S,
            n_groups, bias_fast, q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3), k5.stride(0), k5.stride(1),
            k5.stride(2), k5.stride(3), v5.stride(0), v5.stride(1), v5.stride(2), v5.stride(3), sbB, b5.stride(2),
            b5.stride(3), b5.stride(4), smB, smN, scale,
        )
        grid = ((S + BM - 1) // BM, H, B * n_groups)
    be.launch(mod.funcs[entry], grid, (kinfo["threads"], 1, 1), smem, stream, t.pargs)


def _launch_vscan(be, mod, build, v5, m5, vb, stream):
    B, N, H, S, D = v5.shape
    smB = m5.stride(0) if m5.shape[0] == B else 0
    t = _tls
    _VSCAN.pack_into(
        t.vbuf, 0, v5.data_ptr(), v5.stride(0), v5.stride(1), v5.stride(2), v5.stride(3), m5.data_ptr(), smB,
        m5.stride(1), N, H, S, vb.data_ptr(),
    )
    be.launch(mod.funcs[build["kernels"]["vscan"]["entry"]], (B * N, H, 1), (128, 1, 1), 0, stream, t.vargs)


def _kinfo(build, cfg, has_mask, bias_bf16):
    try:
        nwr, nsplit, gw, nst = build["cfg_table"][str(cfg)]
    except KeyError:
        raise Refused(
            f"cfg {cfg} is not compiled into prebuilt build {build['blob']} (has "
            f"{sorted(int(c) for c in build['cfg_table'])})",
            {"route": ROUTE},
        )
    return build["kernels"][f"nwr{nwr}_ns{nsplit}_gw{gw}_nst{nst}_m{int(has_mask)}_b{int(bias_bf16)}"]


def _no_dynamo(fn):
    """Exclude `fn` from torch.compile tracing so `Refused` propagates unchanged."""
    dis = getattr(getattr(torch, "compiler", None), "disable", None) or getattr(
        getattr(torch, "_dynamo", None), "disable", None
    )
    return dis(fn) if dis is not None else fn


@_no_dynamo
def attention(
    q,
    k,
    v,
    bias,
    mask=None,
    scale=None,
    return_aux=False,
    *,
    kv_lengths=None,
    force_kernel=False,
    cfg=None,
    toolkit=None,
    allowed_shas=None,
    tail_split=None,
    **unexpected,
):
    """Run forward triangle attention with the prebuilt cubin.

    Unsupported calls raise `Refused`. CUDA out-of-memory errors propagate unchanged.
    """
    try:
        if kv_lengths is not None:
            raise Refused(
                "kv_lengths is not served by the cuda_mma route directly (the face lowers kv_lengths "
                "to a key mask); pass mask=",
                {"route": ROUTE},
            )
        return _attention(
            q, k, v, bias, mask, scale, return_aux, force_kernel, cfg, toolkit, allowed_shas, tail_split, unexpected
        )
    except Refused:
        raise
    except _OOM:
        raise
    except (struct.error, KeyError, TypeError, ValueError, AttributeError, OSError, OverflowError) as e:
        raise Refused(f"prebuilt cuda_mma: internal {type(e).__name__}: {e}", {"route": ROUTE})


def _attention(
    q, k, v, bias, mask, scale, return_aux, force_kernel, cfg, toolkit, allowed_shas, tail_split, unexpected
):
    if return_aux:
        raise Refused("return_aux=True is not served by the cuda_mma route (lse/max side outputs are not reproduced)")
    if unexpected:
        raise Refused(f"unsupported keyword arguments {sorted(unexpected)}")
    q5, k5, v5, b5, m5 = cm._check_inputs(q, k, v, bias, mask)
    B, N, H, S, D = q5.shape
    if not force_kernel and S <= cm.fallback_threshold():
        raise Refused(
            f"S={S} <= CUEQ_TRIATTN_FALLBACK_THRESHOLD={cm.fallback_threshold()}: the library takes its torch "
            "fallback path here (different arithmetic); kernel path only",
            cell=dict(S=S),
        )
    if B * N > 65535:
        raise Refused(f"B*N={B * N} > 65535 grid limit of this launcher", cell=dict(B=B, N=N))
    build, mod = resolve(q5.device, toolkit=toolkit, allowed_shas=allowed_shas)
    abi = build["abi"]
    if cfg is None:
        cfg = cm.pick_cfg_id(B, N, H, S)
    kmain = _kinfo(build, cfg, m5 is not None, b5.dtype == torch.bfloat16)
    BM = kmain["BM"]
    # With the v3.3 ABI, the last query rows may get a separate launch and config.
    tail_rows, tail_cfg = 0, None
    if abi == "cuda_mma.v3.3" and hasattr(cm, "plan_rows") and (tail_split is None or tail_split):
        _, tail_rows, tail_cfg = cm.plan_rows(S, BM)
    b5 = cm._stage_bias(b5)
    bias_fast = cm._bias_fast(b5)
    out = torch.empty((B, N, H, S, D), dtype=torch.bfloat16, device=q5.device)
    scale_f = float(cm.default_scale(D) if scale is None else scale)
    idx = q5.device.index if q5.device.index is not None else torch.cuda.current_device()
    be = drv.backend()
    dev = mod.device
    with torch.cuda.device(idx):
        stream = _stream_of(idx)
        prev = be.ctx_get_current()
        if prev != dev.ctx:
            be.ctx_set_current(dev.ctx)
        try:
            vbad_ptr = 0
            if abi == "cuda_mma.v3.3" and m5 is not None:
                nqblk = (S + BM - 1) // BM + (1 if tail_rows else 0)
                if nqblk >= getattr(cm, "VSCAN_MIN_QBLOCKS", 4):
                    vb = torch.empty(B * N * H * ((S + 63) // 64), dtype=torch.uint8, device=q5.device)
                    _launch_vscan(be, mod, build, v5, m5, vb, stream)
                    vbad_ptr = vb.data_ptr()
            _launch_main(
                be, mod, build, kmain, abi, q5, k5, v5, b5, m5, out, scale_f, bias_fast, 0,
                S - tail_rows, vbad_ptr, stream,
            )
            if tail_rows:
                ktail = _kinfo(build, tail_cfg, m5 is not None, b5.dtype == torch.bfloat16)
                _launch_main(
                    be, mod, build, ktail, abi, q5, k5, v5, b5, m5, out, scale_f, bias_fast, S - tail_rows,
                    tail_rows, vbad_ptr, stream,
                )
        finally:
            if prev != dev.ctx and prev:
                be.ctx_set_current(prev)
    return out


LIB_VERSIONS_SERVED = cm.LIB_VERSIONS_SERVED
DEVICE_CLASSES_SERVED = cm.DEVICE_CLASSES_SERVED
CAPABILITY = (
    "prebuilt cubin of the cuda_mma route (" + cm.CAPABILITY + "); needs only libcuda (driver >= the cubin's toolkit)"
)


def supports(q, k, v, bias, mask, scale, lib_version, device):
    ok, reason = cm.supports(q, k, v, bias, mask, scale, lib_version, device)
    if not ok:
        return ok, reason
    try:
        dev = (
            q.device if isinstance(q, torch.Tensor) and q.is_cuda else torch.device("cuda", torch.cuda.current_device())
        )
        build, _ = resolve(dev)
    except Refused as e:
        return False, e.reason
    except _OOM:
        raise
    except Exception as e:  # noqa: BLE001  # Report loader failures as a reason rather than raising.
        return False, f"prebuilt loader error: {type(e).__name__}: {e}"
    return (
        True,
        (
            f"{reason} [prebuilt {build['arch']} cuda{build['toolkit']['cuda']} cubin {build['cubin_sha256'][:12]} "
            f"src {build['source_fingerprint'][:12]}]"
        ),
    )


def loaded_build(device=None):
    """Return the manifest entry of the build used on `device`, loading it if needed."""
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    return resolve(dev)[0]


__all__ = ["attention", "supports", "resolve", "loaded_build", "CAPABILITY"]
