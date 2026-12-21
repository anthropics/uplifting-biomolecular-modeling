"""Broadcast featurized inputs from rank 0 and check that ranks agree.

Featurizing once on rank 0 avoids repeated host work and keeps randomly sampled features identical
across ranks.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Sequence

from . import RowpairRefused
from ._torch import torch
from .dist import broadcast_obj, checksum, comm, is_dist

__all__ = [
    "broadcast_tensordict",
    "sync_tensordict_from_rank0",
    "tensordict_checksum",
    "assert_replicated",
    "comm_device",
    "SYNC_DTYPES",
]

# Dtypes supported by `sync_tensordict_from_rank0`.
SYNC_DTYPES = ("float32", "float64", "float16", "bfloat16", "int64", "int32", "int16", "int8", "uint8", "bool")
_MAXDIM = 8


def _leaves(d: Any, prefix: str = ""):
    if torch.is_tensor(d):
        yield prefix or "tensor", d
    elif isinstance(d, dict):
        for k in sorted(d, key=str):
            for item in _leaves(d[k], f"{prefix}.{k}" if prefix else str(k)):
                yield item
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            for item in _leaves(v, f"{prefix}[{i}]"):
                yield item


def tensordict_checksum(d: Any, prefix: str = "") -> Dict[str, tuple]:
    """Return `{leaf path: checksum}` for each tensor leaf."""
    return {k: checksum(t) for k, t in _leaves(d, prefix)}


def assert_replicated(d: Any, name: str = "tensordict") -> Dict[str, tuple]:
    """Raise `RowpairRefused` if any tensor leaf of `d` differs across ranks."""
    local = tensordict_checksum(d)
    if not is_dist():
        return local
    allv = comm().allgather_obj(local)
    for k in local:
        vals = [v.get(k) for v in allv]
        if not all(v == vals[0] for v in vals):
            raise RowpairRefused(f"{name}: leaf {k!r} differs across ranks: {vals}")
    return local


_TKEY = "__rowpair_tensor__"


def _flatten(obj, tensors, path=""):
    if isinstance(obj, torch.Tensor):
        idx = len(tensors)
        tensors.append(obj)
        return {
            _TKEY: idx,
            "shape": tuple(obj.shape),
            "dtype": str(obj.dtype).replace("torch.", ""),
            "dev": obj.device.type,
            "path": path,
        }
    if isinstance(obj, dict):
        return {k: _flatten(v, tensors, f"{path}/{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_flatten(v, tensors, f"{path}/{i}") for i, v in enumerate(obj)]
        return seq if isinstance(obj, list) else ("__tuple__", seq)
    return obj


def _unflatten(meta, tensors):
    if isinstance(meta, dict):
        if _TKEY in meta:
            return tensors[meta[_TKEY]]
        return {k: _unflatten(v, tensors) for k, v in meta.items()}
    if isinstance(meta, tuple) and len(meta) == 2 and meta[0] == "__tuple__":
        return tuple(_unflatten(v, tensors) for v in meta[1])
    if isinstance(meta, list):
        return [_unflatten(v, tensors) for v in meta]
    return meta


def _iter_placeholders(meta):
    if isinstance(meta, dict):
        if _TKEY in meta:
            yield meta
        else:
            for v in meta.values():
                yield from _iter_placeholders(v)
    elif isinstance(meta, tuple) and len(meta) == 2 and meta[0] == "__tuple__":
        for v in meta[1]:
            yield from _iter_placeholders(v)
    elif isinstance(meta, list):
        for v in meta:
            yield from _iter_placeholders(v)


def comm_device():
    """Return the device that collective payloads must live on."""
    return comm().device


def broadcast_tensordict(
    d: Any = None, src: int = 0, device=None, keep_device: bool = True, coalesce_bytes: int = 64 << 20
) -> Any:
    """Broadcast a nested container of tensors from `src` to all ranks.

    Small tensors are coalesced into byte buffers.
    """
    if not is_dist():
        return d
    cm = comm()
    rank = cm.rank
    device = device or cm.device
    tensors: list = []
    meta = _flatten(d, tensors) if rank == src else None
    meta = broadcast_obj(meta, src=src)
    phs = sorted(_iter_placeholders(meta), key=lambda p: p[_TKEY])
    out_tensors: list = [None] * len(phs)
    small, small_bytes = [], 0

    def flush_small():
        nonlocal small, small_bytes
        if not small:
            return
        if rank == src:
            buf = torch.cat(
                [
                    tensors[p[_TKEY]].detach().contiguous().reshape(-1).view(torch.uint8).to(device)
                    if tensors[p[_TKEY]].numel()
                    else torch.empty(0, dtype=torch.uint8, device=device)
                    for p in small
                ]
            )
        else:
            total = sum(_nbytes(p) for p in small)
            buf = torch.empty(total, dtype=torch.uint8, device=device)
        if buf.numel():
            cm.bcast_(buf, src=src)
        off = 0
        for p in small:
            nb = _nbytes(p)
            if rank == src:
                out_tensors[p[_TKEY]] = tensors[p[_TKEY]]
            else:
                t = (
                    buf[off : off + nb].clone().view(_dtype(p["dtype"])).reshape(p["shape"])
                    if nb
                    else torch.empty(p["shape"], dtype=_dtype(p["dtype"]), device=device)
                )
                out_tensors[p[_TKEY]] = _place(t, p, device, keep_device)
            off += nb
        small, small_bytes = [], 0

    for p in phs:
        nb = _nbytes(p)
        if nb >= coalesce_bytes:
            flush_small()
            if rank == src:
                t = tensors[p[_TKEY]].detach().contiguous().to(device)
            else:
                t = torch.empty(p["shape"], dtype=_dtype(p["dtype"]), device=device)
            if p["dtype"] == "bool":
                cm.bcast_(t.view(torch.uint8), src=src)
            else:
                cm.bcast_(t, src=src)
            out_tensors[p[_TKEY]] = tensors[p[_TKEY]] if rank == src else _place(t, p, device, keep_device)
        else:
            small.append(p)
            small_bytes += nb
            if small_bytes >= coalesce_bytes:
                flush_small()
    flush_small()
    if rank == src:
        return d
    return _unflatten(meta, out_tensors)


def _dtype(name: str):
    return getattr(torch, name)


def _nbytes(p) -> int:
    n = 1
    for s in p["shape"]:
        n *= int(s)
    return n * torch.empty(0, dtype=_dtype(p["dtype"])).element_size()


def _place(t, p, device, keep_device: bool):
    if keep_device:
        return t
    if p["dev"] == "cpu" and t.device.type != "cpu":
        return t.cpu()
    return t


def _slots(obj, prefix: str = ""):
    """Yield `(path, parent, key)` for each leaf, with dict keys sorted."""
    if isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            yield from _slot(obj, k, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i in range(len(obj)):
            yield from _slot(obj, i, f"{prefix}[{i}]")
    elif isinstance(obj, tuple):
        for i in range(len(obj)):
            v = obj[i]
            if isinstance(v, (dict, list, tuple)):
                yield from _slots(v, f"{prefix}[{i}]")
            else:
                yield f"{prefix}[{i}]", None, i


def _slot(parent, key, path):
    v = parent[key]
    if isinstance(v, (dict, list, tuple)):
        yield from _slots(v, path)
    else:
        yield path, parent, key


def _chunked_moments(v, max_bytes: int = 256 * 2**20):
    """Compute float64 `[sum, sum_sq]` of `v` slice by slice to limit temporary memory."""
    flat = v.reshape(-1) if v.is_contiguous() else v.contiguous().view(-1)
    n = flat.numel()
    step = max(1, max_bytes // 16)
    acc = torch.zeros(2, dtype=torch.float64, device=v.device)
    for i in range(0, n, step):
        x = flat[i : i + step].to(torch.float64)
        acc[0] += x.sum()
        acc[1] += (x * x).sum()
    return acc


def sync_tensordict_from_rank0(
    batch: Any, *, skip_keys: Sequence[str] = (), strict: bool = True, tag: str = "batch", verify: bool = True
) -> dict:
    """Overwrite tensors in `batch` on every rank with rank 0's values.

    Tensors in `skip_keys`, directly inside tuples, or not on the communicator's device are not synced.
    """
    cm = comm()
    census = {"tag": tag, "synced": 0, "realloc": 0, "checked": 0, "skipped": [], "meta_mismatch": []}
    if cm.world <= 1:
        return census
    dev = cm.device
    skip = set(str(k) for k in skip_keys)
    synced_paths = []
    for path, parent, key in list(_slots(batch)):
        v = parent[key] if parent is not None else None
        if parent is None:
            census["skipped"].append(path)
            continue
        if isinstance(v, torch.Tensor):
            if str(key) in skip or v.device.type != dev.type:
                census["skipped"].append(path)
                continue
            hdr = torch.zeros(2 + _MAXDIM, dtype=torch.int64, device=dev)
            if cm.rank == 0:
                if v.dim() > _MAXDIM:
                    raise RowpairRefused(f"sync_tensordict_from_rank0[{tag}]: {path}: ndim {v.dim()} > {_MAXDIM}")
                name = str(v.dtype).replace("torch.", "")
                hdr[0] = SYNC_DTYPES.index(name) if name in SYNC_DTYPES else -1
                hdr[1] = v.dim()
                for i, s in enumerate(v.shape):
                    hdr[2 + i] = int(s)
            cm.bcast_(hdr, 0)
            code, ndim = int(hdr[0].item()), int(hdr[1].item())
            if code < 0:
                raise RowpairRefused(f"sync_tensordict_from_rank0[{tag}]: unsupported dtype at {path}: {v.dtype}")
            shape = tuple(int(hdr[2 + i].item()) for i in range(ndim))
            dtype = _dtype(SYNC_DTYPES[code])
            if cm.rank != 0 and (tuple(v.shape) != shape or v.dtype != dtype):
                v = torch.empty(shape, dtype=dtype, device=v.device)
                census["realloc"] += 1
            src = (
                v.contiguous()
                if cm.rank == 0
                else (v if v.is_contiguous() else torch.empty(shape, dtype=dtype, device=v.device))
            )
            if dtype == torch.bool:  # NCCL has no bool dtype, so send as uint8.
                tmp = src.to(torch.uint8) if cm.rank == 0 else torch.empty(shape, dtype=torch.uint8, device=src.device)
                cm.bcast_(tmp, 0)
                if cm.rank != 0:
                    src = tmp.to(torch.bool)
            else:
                cm.bcast_(src, 0)
            if cm.rank != 0:
                parent[key] = src
            elif src.data_ptr() != parent[key].data_ptr():
                pass
            census["synced"] += 1
            synced_paths.append((path, parent, key))
        elif isinstance(v, (str, int, float, bool)) or v is None:
            h = int(hashlib.sha256(repr(v).encode()).hexdigest()[:15], 16)
            t = torch.tensor([h, -h], dtype=torch.int64, device=dev)
            cm.allreduce_(t, op="max")  # Gives `[max(h), -min(h)]`. All ranks agree if max == min.
            if int(t[0].item()) != -int(t[1].item()):
                census["meta_mismatch"].append(path)
    if census["meta_mismatch"]:
        msg = (
            f"sync_tensordict_from_rank0[{tag}]: non-tensor entries differ across ranks: {census['meta_mismatch'][:8]}"
        )
        if strict:
            raise RowpairRefused(msg)
        cm.log(msg + " (strict=False: continuing)")
    if verify:
        bad = []
        for path, parent, key in synced_paths:
            v = parent[key]
            if v.numel() == 0:
                continue
            s = _chunked_moments(v)
            t = torch.cat([s, -s])
            cm.allreduce_(t, op="max")
            if not torch.equal(t[:2], -t[2:]):
                bad.append(path)
            census["checked"] += 1
        if bad:
            raise RowpairRefused(
                f"sync_tensordict_from_rank0[{tag}]: tensors still differ across ranks after broadcast: {bad[:8]}"
            )
    cm.log(
        f"[bcast] {tag}: {census['synced']} tensors broadcast from rank 0 ({census['realloc']} re-allocated here), "
        f"{census['checked']} verified identical across {cm.world} ranks, skipped: {census['skipped']}"
    )
    return census
