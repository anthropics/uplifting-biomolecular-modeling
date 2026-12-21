"""3x3 SVD for weighted_rigid_align that matches torch bitwise without a torch host sync.

It reproduces torch.linalg.svd(driver="gesvd") as called at boltz 2.2.1's loss/diffusionv2.py:51.
`align_pre` and `align_post` are a verbatim copy of upstream's weighted_rigid_align, split at the
SVD, except that the two print-only checks are returned as bool tensors on the device. Both
functions can be captured in a CUDA graph.

To match bitwise, this module repeats torch 2.12's exact cuSOLVER call (apply_svd_cusolver_gesvd in
ATen's BatchLinearAlgebraLib.cpp). Like torch, it calls cusolverDnSgesvd once per matrix on a
column-major copy of the input, then copies VT from a workspace into Vh. The parameters, stream and
output strides are the same as torch's. The call goes through ctypes to the libcusolver that
torch loaded.

The following limitations were measured. cusolverDnSgesvd is a hybrid host/device routine. It blocks
the calling host thread until the stream has drained, and it is not allowed during stream capture
(cudaErrorStreamCaptureInvalidated). Never call torch.linalg.svd during capture in a worker. No
other routine returns the same bits. gesvdj and gesvdjBatched use the Jacobi method, whose numerics
differ, so `exact` mode cannot use them.
"""

from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional

import torch

PIN_TORCH = "2.12"  # torch major.minor whose ATen gesvd wrapper (per-matrix cusolverDnSgesvd, jobu=jobvt='A', column-major clone, VT workspace copy) was matched
PIN_CUSOLVER = 12004  # cusolverGetVersion() of the pinned stack's libcusolver (nvidia cu13 wheel)

_S: Dict[str, object] = {
    "L": None,
    "h": None,
    "lib": None,
    "lwork": None,
    "WORK": None,
    "RWORK": None,
    "INFO": None,
    "VT": None,
    "Bm": 0,
    "device": None,
    "calls": 0,
}


def _load() -> None:
    if _S["L"] is not None:
        return
    torch.linalg.svd(torch.eye(3, device="cuda"))  # Make torch load its libcusolver so we bind the same library.
    libs = sorted({l.split()[-1] for l in open(f"/proc/{os.getpid()}/maps").read().splitlines() if "libcusolver" in l})
    if not libs:
        raise RuntimeError("[aligncap] libcusolver not found in the process after calling torch.linalg.svd")
    L = ctypes.CDLL(libs[0])
    L.cusolverDnCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    L.cusolverDnSetStream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    L.cusolverDnSgesvd_bufferSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    L.cusolverDnSgesvd.argtypes = [
        ctypes.c_void_p, ctypes.c_byte, ctypes.c_byte, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    # Reject versions other than those checked for bitwise equality.
    L.cusolverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    ver = ctypes.c_int(0)
    L.cusolverGetVersion(ctypes.byref(ver))
    tv = torch.__version__.split("+")[0]
    if not tv.startswith(PIN_TORCH) or ver.value != PIN_CUSOLVER:
        raise RuntimeError(
            f"[aligncap] NOT ACTIVE: reason=pin_mismatch torch={tv} (expected {PIN_TORCH}.x) libcusolver={ver.value} "
            f"(expected {PIN_CUSOLVER}). This optimization supports only these library versions."
        )
    h = ctypes.c_void_p()
    st = L.cusolverDnCreate(ctypes.byref(h))
    if st != 0:
        raise RuntimeError(f"[aligncap] cusolverDnCreate status {st}")
    lw = ctypes.c_int(0)
    st = L.cusolverDnSgesvd_bufferSize(h, 3, 3, ctypes.byref(lw))
    if st != 0 or lw.value < 0:
        raise RuntimeError(f"[aligncap] cusolverDnSgesvd_bufferSize status {st} lwork {lw.value}")
    _S.update(L=L, h=h, lib=libs[0], lwork=lw.value, cusolver_version=ver.value)


def init(Bm: int, device="cuda") -> None:
    _load()
    dev = torch.device(device)
    if _S["WORK"] is not None and _S["Bm"] >= Bm and _S["device"] == dev:
        return
    _S["WORK"] = torch.empty(max(int(_S["lwork"]), 1), dtype=torch.float32, device=dev)
    _S["RWORK"] = torch.empty(3, dtype=torch.float32, device=dev)
    _S["INFO"] = torch.zeros(2, max(Bm, 1), dtype=torch.int32, device=dev)
    _S["VT"] = torch.empty(3, 3, dtype=torch.float32, device=dev)
    _S["Bm"] = Bm
    _S["device"] = dev


def new_U(Bm: int, device="cuda") -> torch.Tensor:
    """Allocate a column-major U buffer, as torch.linalg.svd does."""
    return torch.empty(Bm, 3, 3, dtype=torch.float32, device=device).mT


def new_S(Bm: int, device="cuda") -> torch.Tensor:
    return torch.empty(Bm, 3, dtype=torch.float32, device=device)


def new_Vh(Bm: int, device="cuda") -> torch.Tensor:
    return torch.empty(Bm, 3, 3, dtype=torch.float32, device=device)


def aligncap(cov32: torch.Tensor, U_out: torch.Tensor, S_out: torch.Tensor, Vh_out: torch.Tensor) -> None:
    """Compute the SVD of each cov32[i], matching torch's gesvd bitwise.

    NOTE: the cuSOLVER routine itself blocks the host until the current stream drains and is not
    stream-capturable (see module doc).
    """
    # the routine is hybrid host/device — never inside a capture (it invalidates the capture)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "[aligncap] cusolverDnSgesvd cannot run during CUDA stream capture. Call the SVD between captured segments."
        )
    Bm = cov32.shape[0]
    if cov32.dtype != torch.float32 or cov32.shape[1:] != (3, 3) or not cov32.is_contiguous() or not cov32.is_cuda:
        raise ValueError(
            f"[aligncap] cov32 must be a contiguous CUDA fp32 [Bm,3,3] tensor, got {cov32.dtype} {tuple(cov32.shape)} "
            f"contiguous={cov32.is_contiguous()}"
        )
    if (
        U_out.shape != (Bm, 3, 3)
        or U_out.stride() != (9, 1, 3)
        or S_out.shape != (Bm, 3)
        or not S_out.is_contiguous()
        or Vh_out.shape != (Bm, 3, 3)
        or not Vh_out.is_contiguous()
    ):
        raise ValueError(
            "[aligncap] invalid output buffers, expected U_out [Bm,3,3] with strides (9,1,3) (use new_U), contiguous "
            "S_out [Bm,3] and contiguous Vh_out [Bm,3,3]"
        )
    if _S["WORK"] is None or _S["Bm"] < Bm or _S["device"] != cov32.device:
        init(Bm, cov32.device)
    L, h = _S["L"], _S["h"]
    # per matrix: row-major A^T == column-major A (ATen: cloneBatchedColumnMajor); gesvd overwrites it
    Af = cov32.mT.contiguous()
    VT, WORK, RWORK, (INFO, FAILED) = _S["VT"], _S["WORK"], _S["RWORK"], _S["INFO"]
    L.cusolverDnSetStream(h, ctypes.c_void_p(torch.cuda.current_stream(cov32.device).cuda_stream))
    for i in range(Bm):  # ATen loops the batch with one gesvd per matrix and a shared VT workspace; so do we
        st = L.cusolverDnSgesvd(
            h, 65, 65, 3, 3, ctypes.c_void_p(Af[i].data_ptr()), 3, ctypes.c_void_p(S_out[i].data_ptr()),
            ctypes.c_void_p(U_out[i].data_ptr()), 3, ctypes.c_void_p(VT.data_ptr()), 3,
            ctypes.c_void_p(WORK.data_ptr()), int(_S["lwork"]), ctypes.c_void_p(RWORK.data_ptr()),
            ctypes.c_void_p(INFO[i : i + 1].data_ptr()),
        )
        if st != 0:
            raise RuntimeError(f"[aligncap] cusolverDnSgesvd status {st}")
        # gesvd wrote VT column-major into VT's storage; torch's Vh[i] (C-contig) == that storage read transposed
        Vh_out[i].copy_(VT.mT)
    FAILED |= INFO  # Keep failures sticky because the next call overwrites INFO.
    _S["calls"] = int(_S["calls"]) + Bm


def svd(cov32: torch.Tensor):
    Bm = cov32.shape[0]
    U, S, Vh = new_U(Bm, cov32.device), new_S(Bm, cov32.device), new_Vh(Bm, cov32.device)
    aligncap(cov32, U, S, Vh)
    return U, S, Vh


def flags() -> Dict[str, object]:
    """Report the gesvd call count and any failures (nonzero devInfo) since the last reset.

    Unlike torch, `aligncap` doesn't raise on these failures.
    """
    if _S["INFO"] is None:
        return {"gesvd_info_nonzero": False, "calls": 0}
    return {"gesvd_info_nonzero": bool((_S["INFO"] != 0).any().item()), "calls": int(_S["calls"])}


def reset_flags() -> None:
    if _S["INFO"] is not None:
        _S["INFO"].zero_()
    _S["calls"] = 0


# Upstream weighted_rigid_align, split at the SVD.
def align_pre(true_coords, pred_coords, weights, mask):
    """Compute the covariance for the SVD.

    Copies weighted_rigid_align (boltz 2.2.1, loss/diffusionv2.py) verbatim, up to the SVD. The
    check for too few points is returned as a bool tensor.
    """
    from einops import einsum

    out_shape = torch.broadcast_shapes(true_coords.shape, pred_coords.shape)
    *batch_size, num_points, dim = out_shape
    weights = (mask * weights).unsqueeze(-1)
    true_centroid = (true_coords * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
    pred_centroid = (pred_coords * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
    true_coords_centered = true_coords - true_centroid
    pred_coords_centered = pred_coords - pred_centroid
    guard_small_cloud = torch.any(mask.sum(dim=-1) < (dim + 1))
    cov_matrix = einsum(weights * pred_coords_centered, true_coords_centered, "... n i, ... n j -> ... i j")
    original_dtype = cov_matrix.dtype
    cov_matrix_32 = cov_matrix.to(dtype=torch.float32)
    return {
        "cov32": cov_matrix_32,
        "true_centered": true_coords_centered,
        "pred_centroid": pred_centroid,
        "batch_size": batch_size,
        "num_points": num_points,
        "dim": dim,
        "original_dtype": original_dtype,
        "device": cov_matrix.device,
        "guard_small_cloud": guard_small_cloud,
    }


def align_post(pre: dict, U, S, V):
    """Run the part of weighted_rigid_align after the SVD, copied verbatim.

    V is the Vh returned by the SVD. Returns (aligned_coords, guard_low_rank).
    """
    from einops import einsum

    batch_size, num_points, dim = pre["batch_size"], pre["num_points"], pre["dim"]
    V = V.mH
    guard_low_rank = (S.abs() <= 1e-15).any() & (not (num_points < (dim + 1)))
    rot_matrix = torch.einsum("... i j, ... k j -> ... i k", U, V).to(dtype=torch.float32)
    F = torch.eye(dim, dtype=pre["cov32"].dtype, device=pre["device"])[None].repeat(*batch_size, 1, 1)
    F[..., -1, -1] = torch.det(rot_matrix)
    rot_matrix = einsum(U, F, V, "... i j, ... j k, ... l k -> ... i l")
    rot_matrix = rot_matrix.to(dtype=pre["original_dtype"])
    aligned_coords = einsum(pre["true_centered"], rot_matrix, "... n i, ... j i -> ... n j") + pre["pred_centroid"]
    aligned_coords.detach_()
    return aligned_coords, guard_low_rank


def weighted_rigid_align_nosync(true_coords, pred_coords, weights, mask, guards: Optional[torch.Tensor] = None):
    """Run weighted_rigid_align, bit-identical to upstream, without torch-level host syncs.

    `guards` is an optional bool[2] device tensor that accumulates flags for too few points and low rank.
    """
    pre = align_pre(true_coords, pred_coords, weights, mask)
    cov = pre["cov32"]
    shp = cov.shape
    U, S_, Vh = svd(cov.reshape(-1, 3, 3).contiguous())
    if U.dim() != len(shp):
        U = U.reshape(shp)
        S_ = S_.reshape(shp[:-1])
        Vh = Vh.reshape(shp)
    out, g2 = align_post(pre, U, S_, Vh)
    if guards is not None:
        guards[0] |= pre["guard_small_cloud"]
        guards[1] |= g2
    return out
