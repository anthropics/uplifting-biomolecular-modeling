"""Build and write `opt_manifest.json`, a record of each `pred` or `warm` run."""

from __future__ import annotations

import json
import os
import platform
import sys
import time

from opt_core import manifest as _core_manifest
from opt_core.mem.rowpair import launch as _launch

from . import digest_memo

SCHEMA = "opendde_opt.manifest/1"
NAME = "opt_manifest.json"


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version(), "executable": sys.executable}
    for name in (
        "opendde", "torch", "triton", "numpy", "scipy", "gemmi", "cuequivariance", "cuequivariance-torch",
        "cuequivariance-ops-torch-cu12", "cuequivariance-ops-cu12", "rdkit", "biotite", "biopython", "pandas",
    ):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    t = sys.modules.get("torch")
    if t is not None:
        out["torch_full"] = getattr(t, "__version__", None)
        out["cuda"] = getattr(getattr(t, "version", None), "cuda", None)
        try:
            out["cudnn"] = t.backends.cudnn.version()
        except Exception:  # noqa: BLE001
            pass
    return out


def pinned_checkpoint(tree: str | None) -> dict:
    """Return the checkpoint size and sha256 pinned in stock/PINS.json, or {}."""
    if not tree:
        return {}
    try:
        with open(os.path.join(tree, "stock", "PINS.json")) as fh:
            c = json.load(fh).get("checkpoint") or {}
        return {"bytes": int(c["bytes"]), "sha256": str(c["sha256"])} if "bytes" in c and "sha256" in c else {}
    except (OSError, ValueError, KeyError):
        return {}


DIGEST_DIR_ENV = "MODEL_OPT_WEIGHTS_DIGEST_DIR"  # Directory that caches the checkpoint's SHA-256.
DIGEST_RELAY_ENV = "MODEL_OPT_WEIGHTS_SHA256"  # Passes the checkpoint's SHA-256 from the launcher to rank processes.


def digest_memo_dir() -> str:
    """Return the weights hash cache directory from the environment, or a default."""
    d = os.environ.get(DIGEST_DIR_ENV)
    if d:
        return d
    tc = os.environ.get("TRITON_CACHE_DIR")
    if tc:
        return os.path.join(tc, "weights_digest")
    return os.path.join(os.path.expanduser("~"), ".cache", "opendde_opt", "weights_digest")


def _checkpoint_digest(ck: str, refresh: bool) -> dict:
    """Compute the checkpoint's SHA-256, or read it from the cache."""
    memo_dir = digest_memo_dir()
    out = {
        "digest_memo": os.path.join(memo_dir, digest_memo.MEMO_NAME),
        "digest_cached_utc": None,
        "digest_memo_error": None,
    }
    # Rank processes reuse the launcher's SHA-256 rather than rehashing.
    if os.environ.get(_launch.ENV_RANK) is not None:
        try:
            out["checkpoint_sha256"], out["digest_cached_utc"] = digest_memo.rank_digest(ck, memo_dir)
            out["digest_source"] = "rank:launcher_memo"
        except RuntimeError:  # No cached entry, so use the launcher's SHA-256 from the environment.
            relay = (os.environ.get(DIGEST_RELAY_ENV) or "").split("\t")
            if len(relay) != 3 or relay[0] != digest_memo.stat_key(ck) or len(relay[1]) != 64:
                raise
            out["checkpoint_sha256"], out["digest_cached_utc"] = relay[1], (None if relay[2] == "fresh" else relay[2])
            out["digest_source"] = "rank:launcher_env"
        return out
    try:
        out["checkpoint_sha256"], out["digest_cached_utc"] = digest_memo.digest(ck, memo_dir, refresh=refresh)
        out["digest_source"] = "hashed" if out["digest_cached_utc"] is None else "memo"
    except OSError as e:
        out["checkpoint_sha256"] = digest_memo.sha256_file(digest_memo.real_path(ck))
        out["digest_source"] = "hashed:memo_unwritable"
        out["digest_memo_error"] = f"{type(e).__name__}: {e}"[:200]
    # Inherited by rank processes that this process launches.
    os.environ[DIGEST_RELAY_ENV] = "\t".join(
        (digest_memo.stat_key(ck), out["checkpoint_sha256"], out["digest_cached_utc"] or "fresh")
    )
    return out


_LOADED = [None]  # Checkpoint path given by `--load_checkpoint_path`, or None for the default.


def set_loaded(path: str | None) -> None:
    _LOADED[0] = path


def weights(root: str | None, tree: str | None = None, refresh: bool = False) -> dict:
    """Return weights info and whether the checkpoint's sha256 matches the pinned one."""
    root = root or os.environ.get("OPENDDE_ROOT_DIR")
    ck = _LOADED[0] or (os.path.join(root, "checkpoint", "opendde.pt") if root else None)
    present = bool(ck and os.path.isfile(ck))
    w = {
        "root": root,
        "checkpoint": ck,
        "checkpoint_present": present,
        "checkpoint_bytes": os.path.getsize(ck) if present else None,
        "checkpoint_sha256": None,
        "files_hashed": [_LOADED[0] or "checkpoint/opendde.pt"] if present else [],
        "digest_memo": None,
        "digest_cached_utc": None,
        "digest_source": None,
        "digest_memo_error": None,
    }
    if present:
        w.update(_checkpoint_digest(ck, refresh))
    common = os.path.join(root, "common") if root else None
    w["common_present"] = bool(common and os.path.isdir(common))
    rec = pinned_checkpoint(tree)
    w["pinned"] = rec or None
    if not present:
        w["checkpoint_match"] = "absent"
    elif not rec:
        w["checkpoint_match"] = "unchecked"
    elif w["checkpoint_sha256"] == rec["sha256"]:
        w["checkpoint_match"] = "pinned"
    else:
        w["checkpoint_match"] = "unknown"
    return w


def weights_line(w: dict, prefix: str = "[opendde-opt]") -> str:
    """Format the one-line weights summary for the log."""
    d = str(w.get("checkpoint_sha256") or "")[:12]
    ident = w.get("checkpoint_match")
    cached = w.get("digest_cached_utc")
    tail = f" checkpoint={w.get('checkpoint')} bytes={w.get('checkpoint_bytes')} memo={w.get('digest_memo')}"
    if w.get("digest_memo_error"):
        tail += f" (cannot write checksum cache, checksum recomputed: {w['digest_memo_error']})"
    if ident == "pinned":
        return f"{prefix} WEIGHTS sha256={d} {digest_memo.word('(pinned)', cached)}{tail}"
    if ident == "unknown":
        rec = w.get("pinned") or {}
        return (
            f"{prefix} WEIGHTS sha256={d} {digest_memo.word('UNKNOWN', cached)}: checkpoint does not match the "
            f"expected one (sha256 {str(rec.get('sha256'))[:12]}, {rec.get('bytes')} bytes), continuing. "
            "Fast and big modes can be less accurate with other weights, so compare a few results with "
            f"--mode off.{tail}"
        )
    if ident == "absent" and _LOADED[0]:
        return f"{prefix} WEIGHTS checkpoint {_LOADED[0]} not found"
    if ident == "absent":
        return f"{prefix} WEIGHTS checkpoint not found under root={w.get('root')} (pred fails without a checkpoint)"
    return (
        f"{prefix} WEIGHTS sha256={d} {digest_memo.word('unchecked', cached)} (no expected checksum available "
        f"to compare against){tail}"
    )


def build(
    *,
    command: str,
    mode: str | None,
    line: str | None,
    activation: dict,
    tree: str,
    stock_flags: dict | None,
    det: dict | None,
    inputs: dict | None,
    outputs: dict | None,
    gpu: dict | None,
    stack_key: str | None,
    root: str | None,
    extra: dict | None = None,
    started: float | None = None,
    exit_code: int | None = None,
) -> dict:
    now = time.time()
    m = {
        "schema": SCHEMA,
        "model": "opendde",
        "command": command,
        "mode": mode,
        "line": line,
        "activation": activation,
        "stock_flags": stock_flags,
        "det": det,
        "inputs": inputs,
        "outputs": outputs,
        "versions": versions(),
        "gpu": gpu,
        "stack_key": stack_key,
        "core": _core_manifest.core_block(),
        "weights": weights(root, tree=tree),
        "tree": tree,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started or now)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "wall_s": round(now - started, 3) if started else None,
        "exit_code": exit_code,
        "pid": os.getpid(),
        "argv": list(sys.argv),
    }
    if extra:
        m.update(extra)
    return m


def write(out_dir: str, m: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, NAME)
    with open(p, "w") as fh:
        json.dump(m, fh, indent=1, default=str)
        fh.write("\n")
    return p
