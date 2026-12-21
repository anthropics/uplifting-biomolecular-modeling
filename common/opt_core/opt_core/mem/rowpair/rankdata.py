"""Make all ranks of a distributed run produce identical features.

Ranks share one PYTHONHASHSEED because CPython randomizes str hashing per process, which can change
set iteration order and thus the features. Ranks then compare a SHA-256 hash of their features, or
rank 0 featurizes alone and broadcasts the result.
"""

from __future__ import annotations

import os
import hashlib
import json
import sys
from typing import Callable, Iterable, List, Mapping, NamedTuple, Optional, Tuple

__all__ = [
    "HASHSEED_ENV", "HASHSEED_DEFAULT", "HASHSEED_MAX", "SOURCES", "DIGEST_HEX", "MODES", "hash_seed", "invalid_parent",
    "hashseed_word", "hashseed_fields", "ranks_env", "rankenv_line", "FeatureDigest", "digest_features",
    "feature_digest", "is_atom_array", "ranks_agree", "gather_digests", "agree_word", "differ_refusal",
    "assert_ranks_agree", "DATA_FORMS", "FEATS_WAIT_S", "ENV_FEATS_WAIT", "FeatureBroadcast", "status_word",
    "data_form_word", "check_data_form", "broadcast_features",
]

HASHSEED_ENV = "PYTHONHASHSEED"
HASHSEED_DEFAULT = "0"  # Any fixed value works if all ranks share it.
HASHSEED_MAX = 4294967295
SOURCES = ("default", "inherited")
DIGEST_HEX = 16
MODES = ("refuse", "census")
DATA_FORMS = ("rank0_bcast", "per_rank")  # Rank 0 featurizes and broadcasts, or every rank featurizes.
# How long other ranks wait for rank 0's featurization status.
# They wait on the torch.distributed store, so collective timeouts do not apply.
FEATS_WAIT_S = 6 * 3600.0
ENV_FEATS_WAIT = "ROWPAIR_FEATS_WAIT_S"
STATUS_MAX = 200  # Maximum message length in a failure status.


# Hash seed helpers for the launcher (standard library only).
def _parent_raw(parent_env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if parent_env is None else parent_env
    return str(env.get(HASHSEED_ENV, "") or "").strip()


def hash_seed(parent_env: Optional[Mapping[str, str]] = None) -> Tuple[str, str]:
    """Return (seed, source), using the parent's PYTHONHASHSEED if valid, else HASHSEED_DEFAULT."""
    raw = _parent_raw(parent_env)
    if raw.isascii() and raw.isdigit() and int(raw) <= HASHSEED_MAX:
        return str(int(raw)), "inherited"
    return HASHSEED_DEFAULT, "default"


def invalid_parent(parent_env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Return the launcher's seed if present but invalid, else None."""
    raw = _parent_raw(parent_env)
    return raw if raw and hash_seed(parent_env)[1] == "default" else None


def hashseed_word(parent_env: Optional[Mapping[str, str]], n_ranks: int) -> str:
    seed, source = hash_seed(parent_env)
    bad = invalid_parent(parent_env)
    return (
        f"hashseed={seed} source={source}"
        + (f" parent={bad[:16]!r}" if bad is not None else "")
        + f" ranks={int(n_ranks)}"
    )


def hashseed_fields(parent_env: Optional[Mapping[str, str]] = None) -> dict:
    seed, source = hash_seed(parent_env)
    out = {"hashseed": seed, "hashseed_source": source}
    bad = invalid_parent(parent_env)
    if bad is not None:
        out["hashseed_parent"] = bad[:16]
    return out


def ranks_env(parent_env: Optional[Mapping[str, str]], n_ranks: int) -> Tuple[dict, str]:
    """Return (env, log_line) with the hash seed exported.

    CPython reads the seed at startup, so it must be in each rank's initial environment.
    """
    base = os.environ if parent_env is None else parent_env
    seed, _source = hash_seed(base)
    env = dict(base)
    env[HASHSEED_ENV] = seed
    return env, hashseed_word(base, n_ranks)


def rankenv_line(tag: str, parent_env: Optional[Mapping[str, str]], n_ranks: int) -> str:
    return f"[{tag}] RANKENV {hashseed_word(parent_env, n_ranks)}"


class FeatureDigest(NamedTuple):
    digest: str
    tensor_leaves: int
    nontensor_leaves: Tuple[str, ...]
    unhashed: Tuple[str, ...]  # Leaves that could not be hashed, as `<path>:<type>`.

    def words(self) -> str:
        named = f"{len(self.nontensor_leaves)}" + (
            ":" + ",".join(self.nontensor_leaves) if self.nontensor_leaves else ""
        )
        return (
            f"tensor_leaves={self.tensor_leaves} nontensor_leaves={named} "
            f"nontensor_unhashed={','.join(self.unhashed) or 'none'}"
        )


def is_atom_array(o) -> bool:
    """Duck-type check for a biotite AtomArray or AtomArrayStack."""
    return all(hasattr(o, a) for a in ("get_annotation_categories", "get_annotation", "coord")) and not isinstance(
        o, type
    )


def _np():
    try:
        import numpy as np  # noqa: PLC0415

        return np
    except ModuleNotFoundError:
        return None


JSON_SCALARS = (str, bool, int, float, type(None))


def _json(o) -> Optional[str]:
    try:
        return json.dumps(o, sort_keys=True)
    except (TypeError, ValueError, OverflowError):
        return None


def _hash_ndarray(h, path: str, arr) -> Optional[str]:
    np = _np()
    a = np.asarray(arr)
    if a.dtype == object:
        flat = a.reshape(-1).tolist()
        js = _json(flat) if all(isinstance(x, JSON_SCALARS) for x in flat) else None
        if js is None:
            return "ndarray[object]"
        h.update(f"{path}|{a.dtype}|{tuple(a.shape)}|".encode())
        h.update(js.encode())
        return None
    try:
        mv = memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B") if a.size else None
    except (TypeError, ValueError):
        return f"ndarray[{a.dtype}]"
    h.update(f"{path}|{a.dtype}|{tuple(a.shape)}|".encode())
    if mv is not None:
        h.update(mv)
    return None


def _hash_atom_array(h, path: str, a, unhashed: List[str]) -> None:
    """Hash an atom array's annotations, coordinates and box, but not its bonds."""
    cats = sorted(str(c) for c in a.get_annotation_categories())
    h.update(f"{path}|atom_array|categories={','.join(cats)}|".encode())
    for c in cats:
        bad = _hash_ndarray(h, f"{path}.{c}", a.get_annotation(c))
        if bad:
            unhashed.append(f"{path}.{c}:{bad}")
    for name in ("coord", "box"):
        arr = getattr(a, name, None)
        if arr is not None:
            bad = _hash_ndarray(h, f"{path}.{name}", arr)
            if bad:
                unhashed.append(f"{path}.{name}:{bad}")


def digest_features(feats, exclude: Iterable[str] = ()) -> FeatureDigest:
    """Hash `feats` with SHA-256, leaving out the top-level keys in `exclude`."""
    from ._torch import torch
    from .ckpt import hash_tensor_leaf

    drop = set(exclude)
    if isinstance(feats, Mapping):
        view = {k: v for k, v in feats.items() if k not in drop}
    elif drop:
        raise TypeError(
            f"digest_features: exclude={sorted(drop)} given for a {type(feats).__name__} (only a mapping's "
            "top-level keys can be excluded)"
        )
    else:
        view = feats
    np = _np()
    h = hashlib.sha256()
    n_tensor = 0
    nontensor: List[str] = []
    unhashed: List[str] = []

    def rec(o, path: str) -> None:
        nonlocal n_tensor
        if isinstance(o, torch.Tensor):
            hash_tensor_leaf(h, path, o)
            n_tensor += 1
        elif np is not None and isinstance(o, np.ndarray):
            bad = _hash_ndarray(h, path, o)
            if bad:
                unhashed.append(f"{path}:{bad}")
            else:
                n_tensor += 1
        elif isinstance(o, Mapping):
            if path:
                h.update(f"{path}|map|{len(o)}|".encode())
            for k in sorted(o.keys(), key=str):
                rec(o[k], f"{path}/{k}")
        elif isinstance(o, (list, tuple)):
            h.update(f"{path}|seq|{len(o)}|".encode())
            for i, v in enumerate(o):
                rec(v, f"{path}/{i}")
        elif is_atom_array(o):
            _hash_atom_array(h, path, o, unhashed)
            nontensor.append(f"{path}:atom_array")
        elif isinstance(o, (bytes, bytearray)):
            h.update(f"{path}|bytes|{len(o)}|".encode())
            h.update(bytes(o))
            nontensor.append(path)
        elif isinstance(o, JSON_SCALARS) or (np is not None and isinstance(o, np.generic)):
            val = o.item() if (np is not None and isinstance(o, np.generic)) else o
            js = _json(val) if isinstance(val, JSON_SCALARS) else None
            if js is None:
                unhashed.append(f"{path}:{type(o).__name__}")
            else:
                tag = f"json:{o.dtype}" if (np is not None and isinstance(o, np.generic)) else "json"
                h.update(f"{path}|{tag}|{js}".encode())
                nontensor.append(path)
        else:
            unhashed.append(f"{path}:{type(o).__name__}")

    rec(view, "")
    return FeatureDigest(h.hexdigest(), n_tensor, tuple(nontensor), tuple(unhashed))


def feature_digest(feats, exclude: Iterable[str] = ()) -> str:
    return digest_features(feats, exclude).digest


def _comm(comm=None):
    if comm is not None:
        return comm
    from .dist import comm as _current

    return _current()


def ranks_agree(digest: str, comm=None) -> Optional[bool]:
    """Return whether all ranks share rank 0's hash prefix, or None if not distributed.

    Every rank must call this. All ranks get the same result.
    """
    c = _comm(comm)
    if not getattr(c, "active", False) or int(getattr(c, "P", 1)) <= 1:
        return None
    from ._torch import torch

    head = str(digest)[:DIGEST_HEX]
    if len(head) != DIGEST_HEX:
        raise ValueError(f"ranks_agree: digest {digest!r} has fewer than {DIGEST_HEX} hex digits")
    mine = torch.tensor(list(bytes.fromhex(head)), dtype=torch.int64, device=c.device)
    ref = mine.clone()
    c.bcast_(ref, 0)
    differ = (mine != ref).any().to(torch.int64).reshape(1)
    c.allreduce_(differ, "max")
    return int(differ.item()) == 0


def gather_digests(digest: str, comm=None) -> Optional[List[str]]:
    c = _comm(comm)
    if not getattr(c, "active", False) or int(getattr(c, "P", 1)) <= 1:
        return None
    return [str(d) for d in c.allgather_obj(str(digest)[:DIGEST_HEX])]


def agree_word(what: str, identical: Optional[bool]) -> str:
    return f"{what}_ranks_equal={'n/a' if identical is None else ('yes' if identical else 'no')}"


def differ_refusal(what: str, rank: int, digest: str):
    from . import RowpairRefused

    return RowpairRefused(
        f"refused: {what}_ranks_differ: input features differ across ranks (rank {int(rank)} has checksum "
        f"{str(digest)[:DIGEST_HEX]})",
        lever="n_gpu",
    )


def assert_ranks_agree(
    digest: str, what: str = "feats", mode: str = "refuse", comm=None, log: Optional[Callable[[str], None]] = None
) -> Optional[bool]:
    """Compare digests across ranks, raising or logging depending on `mode`.

    In `refuse` mode a mismatch raises on every rank, so none is left waiting in a collective.
    """
    if mode not in MODES:
        raise ValueError(f"assert_ranks_agree: invalid mode={mode!r}, expected one of {MODES}")
    c = _comm(comm)
    rank = int(getattr(c, "rank", 0))
    if mode == "refuse":
        identical = ranks_agree(digest, c)
        if identical is False:
            raise differ_refusal(what, rank, digest)
        return identical
    heads = gather_digests(digest, c)
    identical = None if heads is None else len(set(heads)) == 1
    line = (
        f"[{what}] rank {rank} digest {str(digest)[:DIGEST_HEX]} {agree_word(what, identical)} "
        f"ranks={len(heads) if heads else 1}" + (f" digests={','.join(heads)}" if heads else "")
    )
    emit = log if log is not None else getattr(c, "log", None)
    if callable(emit):
        emit(line)
    else:
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    return identical


class FeatureBroadcast(NamedTuple):
    feats: Optional[object]
    status: str
    skipped: dict
    host: Tuple[str, ...]
    n_tensors: int
    nbytes: int
    wait_s: float
    bcast_s: float
    rng: str

    def words(self) -> str:
        gib = self.nbytes / 2**30
        return (
            f"feats_status={self.status.split()[0]} tensors={self.n_tensors} gib={gib:.2f} "
            f"skipped={','.join(sorted(self.skipped)) or 'none'} host_keys={','.join(self.host) or 'none'} "
            f"rng={self.rng} wait_s={self.wait_s:.1f} bcast_s={self.bcast_s:.1f}"
        )


def status_word(exc: Optional[BaseException] = None, extra: str = "") -> str:
    """Return `ok [extra]`, or `failed:<Type>:<msg>` for an exception."""
    if exc is None:
        return "ok" + (f" {extra}" if extra else "")
    msg = " ".join(str(exc).split())[:STATUS_MAX]
    return f"failed:{type(exc).__name__}:{msg}"


def data_form_word(form: str) -> str:
    return f"data_form={check_data_form(form)}"


def check_data_form(form) -> str:
    f = str(form or "").strip()
    if f not in DATA_FORMS:
        from . import RowpairRefused

        raise RowpairRefused(f"data_form={f!r} is not supported, expected one of {'|'.join(DATA_FORMS)}", lever="n_gpu")
    return f


def _wait_timeout(wait_timeout_s: Optional[float]) -> float:
    if wait_timeout_s is not None:
        return float(wait_timeout_s)
    raw = (os.environ.get(ENV_FEATS_WAIT) or "").strip()
    return float(raw) if raw else FEATS_WAIT_S


def _rank0_failed(what: str, word: str):
    from . import RowpairRefused

    _tag, _, rest = word.partition(":")
    etype, _, msg = rest.partition(":")
    return RowpairRefused(f"refused: {what}_rank0_failed: {etype or 'Error'}: {msg}", lever="n_gpu")


def _malformed(what: str, key: str, why: str):
    from . import RowpairRefused

    return RowpairRefused(
        f"refused: {what}_bcast_malformed: invalid broadcast features at key {key} ({why})", lever="n_gpu"
    )


def _tensor_meta(t) -> dict:
    return {"shape": tuple(int(x) for x in t.shape), "dtype": str(t.dtype).replace("torch.", ""), "dev": t.device.type}


def check_received(feats, meta: dict, device=None, what: str = "feats") -> None:
    from ._torch import torch

    if not isinstance(feats, Mapping):
        raise _malformed(
            what, "<tree>", f"expected a mapping with keys {list(meta.get('keys', []))[:6]}, got {type(feats).__name__}"
        )
    skip, host, tens = meta.get("skip", {}), set(meta.get("host", ())), meta.get("tensors", {})
    dev_type = torch.device(device).type if device is not None else None
    for k in meta.get("keys", []):
        if k in skip:
            continue
        if k not in feats:
            raise _malformed(what, str(k), "sent by the source rank but not found on this rank")
        if k in tens:
            v, m = feats[k], tens[k]
            if not isinstance(v, torch.Tensor):
                raise _malformed(
                    what, str(k), f"expected a {m['dtype']}{list(m['shape'])} tensor, got {type(v).__name__}"
                )
            if str(v.dtype).replace("torch.", "") != m["dtype"] or tuple(v.shape) != tuple(m["shape"]):
                raise _malformed(
                    what,
                    str(k),
                    f"expected {m['dtype']}{list(m['shape'])}, got {str(v.dtype).replace('torch.', '')}{list(v.shape)}",
                )
            want = "cpu" if (k in host or m["dev"] == "cpu") else (dev_type or v.device.type)
            if v.device.type != want:
                raise _malformed(what, str(k), f"expected on device {want}, got {v.device.type}")


def broadcast_features(
    feats=None,
    *,
    comm=None,
    src: int = 0,
    key: str = "feats/0",
    status: Optional[str] = None,
    skip_keys: Iterable[str] = (),
    host_keys: Iterable[str] = (),
    device=None,
    carry_rng: bool = True,
    wait_timeout_s: Optional[float] = None,
    what: str = "feats",
    pin_host: bool = True,
) -> FeatureBroadcast:
    """Broadcast rank `src`'s features, except the tensors named in `skip_keys`.

    The source first signals its status under `key`, and a failure status raises on every rank.
    `key` must be unique per call within a run.
    """
    import time

    c = _comm(comm)
    P = int(getattr(c, "P", 1))
    rank = int(getattr(c, "rank", 0))
    word = (
        status
        if status is not None
        else (
            "ok"
            if (feats is not None or rank != src)
            else status_word(RuntimeError("the source rank produced no features"))
        )
    )
    if not getattr(c, "active", False) or P <= 1:
        if word.startswith("failed:"):
            raise _rank0_failed(what, word)
        return FeatureBroadcast(feats, word, {}, (), 0, 0, 0.0, 0.0, "off")
    from ._torch import torch
    from . import bcast as B, ckpt as CK
    from .evidence import record_schedule

    skip = [str(k) for k in skip_keys]
    hostk = [str(k) for k in host_keys]
    t0 = time.time()
    if rank == src:
        # Validate `feats` before signaling, so receivers raise instead of hanging in the metadata broadcast.
        if (word.split() or [""])[0] == "ok" and not isinstance(feats, Mapping):
            word = status_word(TypeError(f"rank {src} must pass a mapping of features (got {type(feats).__name__})"))
        c.host_signal(key, word)
    else:
        word = str(c.host_wait(key, timeout_s=_wait_timeout(wait_timeout_s)))
    wait_s = time.time() - t0
    if word.startswith("failed:"):
        raise _rank0_failed(what, word)
    if (word.split() or [""])[0] != "ok":  # Any other status skips the broadcast and is returned on every rank.
        return FeatureBroadcast(feats if rank == src else None, word, {}, (), 0, 0, wait_s, 0.0, "off")
    t1 = time.time()
    dev = torch.device(device) if device is not None else c.device
    if rank == src:
        skipped = {k: _tensor_meta(feats[k]) for k in skip if k in feats and isinstance(feats[k], torch.Tensor)}
        present_host = tuple(k for k in hostk if k in feats)
        rng = CK.rng_state() if carry_rng else None
        meta = {
            "keys": sorted((str(k) for k in feats.keys()), key=str),
            "skip": skipped,
            "host": list(present_host),
            "tensors": {
                str(k): _tensor_meta(v) for k, v in feats.items() if isinstance(v, torch.Tensor) and k not in skipped
            },
            "rng": rng is not None,
        }
        c.broadcast_obj({"meta": meta, "rng": rng}, src)
        payload = {k: v for k, v in feats.items() if k not in skipped}
    else:
        box = c.broadcast_obj(None, src)
        meta, rng = box["meta"], box["rng"]
        skipped, present_host = dict(meta["skip"]), tuple(meta["host"])
        payload = None
    got = B.broadcast_tensordict(payload, src=src, device=dev, keep_device=False)
    n_t, n_b = 0, 0
    for _p, v in _tensor_leaves(got):
        n_t += 1
        n_b += int(v.numel()) * int(v.element_size())
    rng_word = "off" if not carry_rng else ("carried" if rng is not None else "none")
    if rank != src:
        for k in present_host:
            v = got.get(k) if isinstance(got, Mapping) else None
            if isinstance(v, torch.Tensor):
                if v.device.type != "cpu":
                    v = v.to("cpu")
                if pin_host and torch.cuda.is_available() and not v.is_pinned():
                    try:
                        v = v.pin_memory()
                    except RuntimeError:  # Pinning is optional, so fall back to pageable memory.
                        pass
                got[k] = v
        check_received(got, meta, dev, what)
        if carry_rng and rng is not None:
            CK.set_rng_state(rng)
        out = got
    else:
        out = feats
    bcast_s = time.time() - t1
    fb = FeatureBroadcast(out, word, skipped, present_host, n_t, n_b, wait_s, bcast_s, rng_word)
    record_schedule(
        feats_src=src,
        feats_status=word.split()[0],
        feats_bcast_tensors=n_t,
        feats_bcast_gib=round(n_b / 2**30, 3),
        feats_skipped=",".join(sorted(skipped)) or "none",
        feats_host_keys=",".join(present_host) or "none",
        feats_rng=rng_word,
        feats_wait_s=round(wait_s, 1),
        feats_bcast_s=round(bcast_s, 1),
    )
    return fb


def _tensor_leaves(o, path=""):
    from ._torch import torch

    if isinstance(o, torch.Tensor):
        yield path, o
    elif isinstance(o, Mapping):
        for k in o:
            yield from _tensor_leaves(o[k], f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _tensor_leaves(v, f"{path}/{i}")
