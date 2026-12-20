"""Keep large input features, such as the raw MSA, in host memory.

Only the selected rows are moved to the GPU. In `rank0` mode only rank 0 keeps host copies, and the
other ranks receive the selected rows by broadcast. Row selection indices must be identical on
all ranks.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from . import RowpairRefused
from ._torch import torch
from .dist import broadcast_obj, is_dist, world
from .evidence import record_schedule

__all__ = [
    "ENV_MSA_HOST", "ENV_BCAST_CHUNK_GB", "BCAST_CHUNK_GB_DEFAULT", "host_mode", "to_host", "HostTensor",
    "host_placeholder", "host_placeholder_of", "place_skipped", "park_features", "is_parked", "is_pinned", "where",
    "parked_rows", "bcast_chunked_", "rows_to_device", "sync_host_features_", "residency_rows", "residency_text",
]

ENV_MSA_HOST = "ROWPAIR_MSA_HOST"  # Host placement mode: off, `all` or `rank0`.
ENV_BCAST_CHUNK_GB = "ROWPAIR_BCAST_CHUNK_GB"  # Chunk size in GiB for device broadcasts.
BCAST_CHUNK_GB_DEFAULT = 2.0
_MODES = {
    "": None,
    "0": None,
    "false": None,
    "off": None,
    "1": "all",
    "all": "all",
    "true": "all",
    "on": "all",
    "rank0": "rank0",
}
_HOST_ATTR = "_rowpair_host"
_PIN_FAILED_ATTR = "_rowpair_pin_failed"
_PLACEHOLDER_ATTR = "_rowpair_placeholder"  # Set on zero-row placeholders held by ranks > 0 in `rank0` mode.
_ROWS_ATTR = "_rowpair_parked_rows"  # Row count of the tensor that a placeholder replaces.
_FACTS = {"pinned_bytes": 0, "pageable_bytes": 0, "tensors": 0}


def _log(msg: str) -> None:
    from ...report import emit

    emit(f"[rowpair] msa_host: {msg}")


def _comm():
    from . import dist as _D

    factory = getattr(_D, "comm", None)
    if factory is None:
        raise RowpairRefused(
            "msa_host: opt_core.mem.rowpair.dist.comm() not found. It is required for device broadcasts."
        )
    return factory()


def host_mode(value: Optional[str] = None) -> Optional[str]:
    """Return the placement mode: None, "all" or "rank0"."""
    v = (os.environ.get(ENV_MSA_HOST, "") if value is None else str(value)).strip().lower()
    if v not in _MODES:
        raise RowpairRefused(f"host_mode: invalid {ENV_MSA_HOST} value {v!r}, expected one of 0 | 1 | all | rank0")
    return _MODES[v]


def _chunk_gb(chunk_gb: Optional[float]) -> float:
    if chunk_gb is not None:
        return float(chunk_gb)
    v = os.environ.get(ENV_BCAST_CHUNK_GB, "").strip()
    if not v:
        return BCAST_CHUNK_GB_DEFAULT
    try:
        return float(v)
    except ValueError:
        raise RowpairRefused(f"{ENV_BCAST_CHUNK_GB} must be a number of GiB, got {v!r}") from None


def is_pinned(t) -> bool:
    try:
        return bool(t.is_pinned())
    except Exception:  # noqa: BLE001
        return False


_is_pinned = is_pinned


def where(t) -> str:
    """Return a feature's placement label, such as `host_pinned` or `placeholder`."""
    if not torch.is_tensor(t):
        return "n/a"
    if t.is_cuda:
        return "device"
    if is_pinned(t):
        return "host_pinned"
    if getattr(t, _PIN_FAILED_ATTR, False):
        return "host_pageable:pin_alloc_failed"
    if getattr(t, _PLACEHOLDER_ATTR, False):
        return "placeholder"
    return "host"


def is_parked(t) -> bool:
    return bool(torch.is_tensor(t) and (not t.is_cuda) and (getattr(t, _HOST_ATTR, False) or _is_pinned(t)))


def to_host(t, name: str = "tensor", pin: bool = True, log: bool = True):
    """Move a tensor to host memory, pinned when possible, and record its size."""
    if not torch.is_tensor(t):
        return t
    src = t.detach()
    nbytes = int(src.numel()) * int(src.element_size())
    out = None
    pinned = False
    pin_failed = False
    if pin and torch.cuda.is_available():
        try:
            out = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
            out.copy_(src)
            pinned = True
        except RuntimeError as e:
            if log:
                _log(
                    f"pinning {nbytes / 2**30:.2f} GiB for {name!r} failed ({str(e)[:60]}), falling "
                    "back to pageable host memory"
                )
            out = None
            pin_failed = True
    if out is None:
        out = src.cpu() if src.is_cuda else src.contiguous()
    try:
        setattr(out, _HOST_ATTR, True)
        if pin_failed:
            setattr(out, _PIN_FAILED_ATTR, True)
    except Exception:  # noqa: BLE001
        pass
    _FACTS["tensors"] += 1
    _FACTS["pinned_bytes" if pinned else "pageable_bytes"] += nbytes
    record_schedule(
        msa_host_pinned_gib=round(_FACTS["pinned_bytes"] / 2**30, 2),
        msa_host_pageable_gib=round(_FACTS["pageable_bytes"] / 2**30, 2),
    )
    if log:
        _log(
            f"{name!r} {tuple(src.shape)} {str(src.dtype).replace('torch.', '')}, {nbytes / 2**30:.2f} GiB, stored in "
            f"{'PINNED' if pinned else 'pageable'} host memory"
        )
    return out


def host_placeholder(t, row_dim: int):
    """Return a zero-row host placeholder with the dtype and other dims of `t`."""
    return host_placeholder_of(tuple(t.shape), t.dtype, row_dim)


def host_placeholder_of(shape: Sequence[int], dtype, row_dim: int):
    shp = [int(x) for x in shape]
    rd = row_dim % len(shp)
    n_rows = int(shp[rd])
    shp[rd] = 0
    ph = torch.empty(shp, dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype)
    setattr(ph, _PLACEHOLDER_ATTR, True)
    setattr(ph, _ROWS_ATTR, n_rows)
    return ph


def place_skipped(
    feats: Dict[str, object], skipped: Mapping[str, Mapping], *, row_dims: Union[int, Mapping[str, int]] = 0
) -> dict:
    """Set placeholders for keys skipped by the feature broadcast in `rank0` mode."""
    facts = {"placeholders": [], "where": {}, "rows": {}}
    for k, m in skipped.items():
        rd = row_dims if isinstance(row_dims, int) else int(dict(row_dims).get(k, 0))
        feats[k] = host_placeholder_of(m["shape"], m["dtype"], rd)
        facts["placeholders"].append(k)
        facts["where"][k] = "placeholder"
        facts["rows"][k] = parked_rows(feats[k], rd)
    if facts["placeholders"]:
        record_schedule(
            msa_host_mode="rank0", msa_host_where=",".join(f"{k}:placeholder" for k in facts["placeholders"])
        )
    return facts


def parked_rows(t, row_dim: int = 0) -> int:
    """Return a feature's row count, using the original count for placeholders."""
    n = getattr(t, _ROWS_ATTR, None)
    return int(n) if n is not None else int(t.shape[row_dim % t.dim()])


class HostTensor(object):
    """A feature kept in host memory whose selected rows can be moved to a device."""

    def __init__(self, t, name: str = "tensor", row_dim: int = 0, pin: bool = True, log: bool = True):
        if not torch.is_tensor(t):
            raise RowpairRefused(f"HostTensor({name}): a tensor is required (got {type(t).__name__})")
        self.name = str(name)
        self.row_dim = int(row_dim) % t.dim()
        self.host = t if is_parked(t) else to_host(t, name=name, pin=pin, log=log)
        self.pinned = _is_pinned(self.host)

    @property
    def shape(self):
        return tuple(self.host.shape)

    @property
    def dtype(self):
        return self.host.dtype

    @property
    def nbytes(self) -> int:
        return int(self.host.numel()) * int(self.host.element_size())

    def n_rows(self) -> int:
        return int(self.host.shape[self.row_dim])

    def select(self, index):
        """Gather rows on the host. `index` may be on any device."""
        idx = (
            index.to(device=self.host.device, dtype=torch.int64)
            if torch.is_tensor(index)
            else torch.as_tensor(index, dtype=torch.int64)
        )
        return self.host.index_select(self.row_dim, idx)

    def rows_to(self, index, device, dtype=None, non_blocking: bool = False):
        """Return the selected rows on `device`, cast to `dtype` if given."""
        rows = self.select(index)
        out = rows.to(device=device, non_blocking=bool(non_blocking and self.pinned))
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out.contiguous()

    def to(self, device, non_blocking: bool = False):
        return self.host.to(device=device, non_blocking=bool(non_blocking and self.pinned))

    def placeholder(self):
        return host_placeholder(self.host, self.row_dim)

    def facts(self) -> dict:
        return {
            "name": self.name,
            "shape": self.shape,
            "dtype": str(self.dtype).replace("torch.", ""),
            "gib": round(self.nbytes / 2**30, 3),
            "where": where(self.host),
            "row_dim": self.row_dim,
        }

    def __repr__(self) -> str:
        return (
            f"HostTensor({self.name!r}, shape={self.shape}, dtype={self.facts()['dtype']}, "
            f"{'pinned' if self.pinned else 'pageable'}, row_dim={self.row_dim})"
        )


def park_features(
    feats: Dict[str, object],
    keys: Iterable[str],
    *,
    mode: Optional[str] = None,
    row_dims: Union[int, Mapping[str, int]] = 0,
    pin: bool = True,
    log: bool = True,
) -> dict:
    """Move features to host memory in place.

    In `rank0` mode, ranks > 0 keep only placeholders.
    """
    md = host_mode() if mode is None else host_mode(mode)
    facts = {"mode": md, "parked": [], "placeholders": [], "where": {}, "rows": {}}
    if md is None:
        return facts
    P, r = world() if is_dist() else (1, 0)
    for k in keys:
        v = feats.get(k)
        if not torch.is_tensor(v) or v.numel() == 0:
            continue
        rd = row_dims if isinstance(row_dims, int) else int(dict(row_dims).get(k, 0))
        if md == "rank0" and P > 1 and r != 0:
            feats[k] = host_placeholder(v, rd)
            facts["placeholders"].append(k)
            facts["where"][k] = "placeholder"
            facts["rows"][k] = parked_rows(feats[k], rd)
            continue
        if v.is_cuda or not is_parked(v):
            feats[k] = to_host(v, name=k, pin=pin, log=log)
        facts["parked"].append(k)
        facts["where"][k] = where(feats[k])
        facts["rows"][k] = parked_rows(feats[k], rd)
    record_schedule(msa_host_mode=md, msa_host_where=",".join(f"{k}:{w}" for k, w in facts["where"].items()) or "none")
    return facts


def bcast_chunked_(t, src: int = 0, chunk_gb: Optional[float] = None):
    """Broadcast a contiguous device tensor in place from `src`, in chunks of `chunk_gb` GiB."""
    if not is_dist():
        return t
    if not t.is_contiguous():
        raise RowpairRefused(
            f"bcast_chunked_: a contiguous tensor is required (shape {tuple(t.shape)}, strides {t.stride()})"
        )
    comm = _comm()
    flat = t.view(-1)
    if flat.dtype == torch.bool:
        flat = flat.view(torch.uint8)
    n = int(flat.numel())
    step = max(1, int(_chunk_gb(chunk_gb) * 2**30) // max(1, int(flat.element_size())))
    for s in range(0, n, step):
        comm.bcast_(flat[s : min(n, s + step)], src)
    return t


def rows_to_device(
    build_fn: Callable[[], object],
    *,
    shape: Sequence[int],
    dtype,
    device,
    mode: Optional[str] = None,
    chunk_gb: Optional[float] = None,
    name: str = "msa_rows",
):
    """Return the selected feature rows on `device` on every rank.

    `build_fn` must return a tensor of `shape` and `dtype` on `device`. In `rank0` mode only rank 0
    calls it.
    """
    md = host_mode() if mode is None else host_mode(mode)
    t0 = time.time()
    shape = tuple(int(s) for s in shape)
    from_rank0 = (md == "rank0") and is_dist()
    P, r = world() if is_dist() else (1, 0)
    if not from_rank0 or r == 0:
        out = build_fn()
        if not torch.is_tensor(out) or tuple(int(s) for s in out.shape) != shape or out.dtype != dtype:
            raise RowpairRefused(
                f"rows_to_device({name}): build_fn returned "
                f"{tuple(out.shape) if torch.is_tensor(out) else type(out).__name__} {getattr(out, 'dtype', None)}, "
                f"expected {shape} {dtype}. Every rank must use the same row shape."
            )
        if torch.device(device).type != out.device.type:
            raise RowpairRefused(
                f"rows_to_device({name}): build_fn returned a tensor on {out.device}, expected device {device}"
            )
        out = out.contiguous()
    else:
        out = torch.empty(shape, dtype=dtype, device=device)
    if from_rank0:
        bcast_chunked_(out, 0, chunk_gb)
    record_schedule(
        msa_host_rows=(
            f"{md or 'device'}:{'x'.join(str(s) for s in shape)}:"
            f"{out.numel() * out.element_size() / 2**30:.2f}GiB:{time.time() - t0:.2f}s"
        )
    )
    return out


_DTYPE_NAMES = ("float32", "float64", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool")


def sync_host_features_(
    feats: Dict[str, object],
    keys: Iterable[str],
    device,
    src: int = 0,
    chunk_gb: Optional[float] = None,
    mode: Optional[str] = None,
) -> Dict[str, object]:
    """In `all` mode, broadcast the host copies of `keys` from rank `src` to all ranks."""
    md = host_mode() if mode is None else host_mode(mode)
    if not is_dist() or md != "all":
        return feats
    keys = list(keys)
    comm = _comm()
    P, r = world()
    meta = None
    if r == src:
        meta = {}
        for k in keys:
            v = feats.get(k)
            if not torch.is_tensor(v):
                raise RowpairRefused(f"sync_host_features_: rank {src} has no tensor {k!r} to broadcast")
            meta[k] = (tuple(int(s) for s in v.shape), str(v.dtype).replace("torch.", ""))
    meta = broadcast_obj(meta, src=src)
    step_bytes = max(1, int(_chunk_gb(chunk_gb) * 2**30))
    for k in keys:
        shp, dt_name = meta[k]
        if dt_name not in _DTYPE_NAMES:
            raise RowpairRefused(
                f"sync_host_features_: dtype {dt_name} of {k!r} not supported, expected one of {_DTYPE_NAMES}"
            )
        dt = getattr(torch, dt_name)
        have = feats.get(k)
        if r != src and not (
            torch.is_tensor(have)
            and tuple(int(s) for s in have.shape) == tuple(shp)
            and have.dtype == dt
            and not have.is_cuda
        ):
            feats[k] = torch.empty(tuple(shp), dtype=dt)
            try:
                setattr(feats[k], _HOST_ATTR, True)
            except Exception:  # noqa: BLE001
                pass
        h = feats[k]
        if not h.is_contiguous():
            if r == src:
                h = h.contiguous()
                feats[k] = h
            else:
                raise RowpairRefused(f"sync_host_features_: {k!r} on rank {r} is not contiguous")
        flat = h.view(-1)
        as_u8 = flat.dtype == torch.bool
        if as_u8:
            flat = flat.view(torch.uint8)
        n = int(flat.numel())
        step = max(1, step_bytes // max(1, int(flat.element_size())))
        buf = torch.empty(min(n, step), dtype=flat.dtype, device=device)
        for s in range(0, n, step):
            e = min(n, s + step)
            if r == src:
                buf[: e - s].copy_(flat[s:e])
            comm.bcast_(buf[: e - s], src)
            if r != src:
                flat[s:e].copy_(buf[: e - s])
        del buf
    return feats


def residency_rows(feats: Mapping[str, object]) -> List[Tuple[int, str, tuple, str, str]]:
    """Return (bytes, key, shape, dtype, where) for each tensor, largest first."""
    rows: List[Tuple[int, str, tuple, str, str]] = []

    def visit(k, v):
        if torch.is_tensor(v):
            rows.append(
                (
                    int(v.numel()) * int(v.element_size()),
                    str(k),
                    tuple(int(s) for s in v.shape),
                    str(v.dtype).replace("torch.", ""),
                    "cuda" if v.is_cuda else ("pinned" if _is_pinned(v) else "host"),
                )
            )
        elif isinstance(v, Mapping):
            for kk, vv in v.items():
                visit(f"{k}.{kk}", vv)
        elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(x) for x in v):
            for i, vv in enumerate(v):
                visit(f"{k}[{i}]", vv)

    for k, v in feats.items():
        visit(k, v)
    rows.sort(reverse=True)
    return rows


def residency_text(feats: Mapping[str, object], tag: str, top: int = 24) -> str:
    """Format device and host totals and the largest feature tensors as text."""
    rows = residency_rows(feats)
    dev_total = sum(b for b, _, _, _, w in rows if w == "cuda")
    host_total = sum(b for b, _, _, _, w in rows if w != "cuda")
    head = (
        f"[residency] {tag}: feature tensors on device {dev_total / 2**30:.2f} GiB, on host "
        f"{host_total / 2**30:.2f} GiB"
    )
    if torch.cuda.is_available():
        head += (
            f"; torch.cuda.memory_allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, peak "
            f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        )
    lines = [head]
    for b, k, shp, dt, where in rows[:top]:
        if b < 2**20 and len(lines) > 8:
            break
        lines.append(f"[residency]   {b / 2**30:9.3f} GiB  {where:6s}  {k:36s} {dt:8s} {shp}")
    return "\n".join(lines)
