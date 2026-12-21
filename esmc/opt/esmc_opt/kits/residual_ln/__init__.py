"""Fused CUDA kernels for the residual add and residual + LayerNorm.

The residual kernel computes x + y / sf, as aten div-by-scalar + add does, in one launch:

    t = bf16_rn(float(y) * inv_b), r = bf16_rn(float(x) + float(t))

Here inv_b = 1 / sf in fp32, following ATen's opmath form.

The fused LayerNorm entry point computes the following, where TE is Transformer Engine:

    'residual_ln_qkv'(x, y, sf, mod) -> (x_new, qkv) = the residual above (x_new, the same bytes as 'residual') + TE's ln_fwd_general numerics mirrored (mode 2) on it + te.Linear(mod.weight) on the LN output = the module's own qkv
"""

import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import tempfile
import time
import weakref

from ...report import verbose

KIT = "residual_ln"
KIT_DIR = os.path.dirname(os.path.abspath(__file__))
TESTED = {"residual": True, "residual_ln_qkv": True}
CACHE_HOME = os.path.join("~", ".cache", "esmc_sdkfused")
SERVED_SM = ("80", "90")
BUILT_FILE = "built.json"
_state = {"ext": None, "ext_load": None, "lin": weakref.WeakKeyDictionary(), "inv_b": {}}


class KitRefused(RuntimeError):
    pass


def runtime_key() -> dict:
    from . import build as _build

    return _build.runtime_key()


def cache_dir(key: dict, tag: str) -> str:
    from . import build as _build

    return os.path.join(os.path.expanduser(CACHE_HOME), f"{_build.key_dir(key)}__{tag[:12]}")


def build_line(key: dict, wall_s: float, cdir: str) -> str:
    from . import build as _build

    return f"[{KIT}] Built the CUDA extension for {_build.key_dir(key)} in {wall_s:.1f}s (cached at {cdir})"


def cache_line(key: dict, wall_s: float, cdir: str) -> str:
    from . import build as _build

    return f"[{KIT}] Loaded the CUDA extension for {_build.key_dir(key)} from {cdir} in {wall_s:.2f}s"


def _import_so(path: str):
    """Import the module by the binary's stem, since torch may name a rebuilt extension `<extension>_v<n>`."""
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext


def _sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _cache_refusal(cdir: str, *files: str):
    """Return why the cached build in `cdir` must not be imported, or None.

    Reject group- or world-writable paths unless `cdir` is private. For non-root users, also reject
    paths not owned by the user or root.
    """
    uid, closed = os.geteuid(), os.stat(cdir).st_mode & 0o077 == 0
    for p in (cdir,) + tuple(sorted({os.path.dirname(f) for f in files} - {cdir})) + files:
        st = os.stat(p)
        if st.st_mode & 0o022 and not (closed and p != cdir):
            return f"{p} is writable by other users (mode {st.st_mode & 0o7777:04o}). To fix this, run `chmod go-w {p}`"
        if uid != 0 and st.st_uid not in (uid, 0):
            return (
                f"{p} belongs to uid {st.st_uid}, not to you (uid {uid}) or root. Change its owner, or "
                f"delete {cdir} to rebuild it"
            )
    return None


def _cached_build(cdir: str):
    """Return (so_path, record) of a verified cached build in `cdir`, or None."""
    meta = os.path.join(cdir, BUILT_FILE)
    if not os.path.isfile(meta):
        return None
    try:
        with open(meta) as f:
            rec = json.load(f)
        so = os.path.join(cdir, rec["so_rel"])
        why = _cache_refusal(cdir, meta, so) if os.path.isfile(so) else None
        if why is not None:
            import sys

            print(
                f"[{KIT}] REFUSED cached build {cdir}: {why}. Rebuilding the CUDA extension in a temporary directory.",
                file=sys.stderr,
                flush=True,
            )
            _state["refused"] = cdir
            return None
        if os.path.isfile(so) and os.path.getsize(so) == int(rec["size"]) and _sha256_file(so) == rec["so_sha256"]:
            return so, rec
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _writable_cache_dir(cdir: str) -> str:
    try:
        if _state.get("refused") == cdir:
            raise OSError("refused")
        # Private to the user so that `_cache_refusal` accepts the files inside, whatever their modes.
        os.makedirs(cdir, mode=0o700, exist_ok=True)
        probe = os.path.join(cdir, f".w{os.getpid()}")
        with open(probe, "w") as f:
            f.write("")
        os.remove(probe)
        return cdir
    except OSError:
        import tempfile

        from .. import temporary_root

        return tempfile.mkdtemp(prefix="esmc_sdkfused_", dir=temporary_root(10**8, executable=True))


def _build_in_place(key: dict, cdir: str):
    from . import build as _build

    tc = _build.toolchain()
    if tc["missing"]:
        raise KitRefused(
            f"cannot build the CUDA extension for {_build.key_dir(key)}. Install {', '.join(tc['missing'])}, "
            "then run `run.sh install`"
        )
    cdir = _writable_cache_dir(cdir)
    try:
        os.mkdir(build_dir := os.path.join(cdir, "build"))
    except FileExistsError:
        # A fresh directory avoids stale locks and damaged earlier binaries.
        build_dir = tempfile.mkdtemp(prefix="build_", dir=cdir)
    try:
        rec = _build.build(build_dir, key["sm"], kit_dir=KIT_DIR, verbose=False)
    except Exception as e:  # noqa: BLE001
        log = os.path.join(cdir, "build_error.txt")
        try:
            with open(log, "w") as f:
                f.write(f"{type(e).__name__}: {e}\n")
        except OSError:
            log = "could not be saved"
        raise KitRefused(
            f"could not build the CUDA extension for {_build.key_dir(key)}: {type(e).__name__}: "
            f"{str(e).strip().splitlines()[0][:240] if str(e).strip() else ''} (full output: {log})"
        ) from e
    built = {
        "key": key,
        "key_dir": _build.key_dir(key),
        "so_rel": os.path.relpath(rec["so_path"], cdir),
        "size": rec["size"],
        "so_sha256": rec["so_sha256"],
        "cu_sha256": _build.source_sha256(KIT_DIR),
        "arch": rec["arch"],
        "nvcc": rec["nvcc"],
        "recipe": rec["recipe"],
        "wall_s": rec["wall_s"],
        "build_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = os.path.join(cdir, f".{BUILT_FILE}.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(built, f, indent=1)
    os.replace(tmp, os.path.join(cdir, BUILT_FILE))
    return rec["module"], built, cdir


def _build_or_wait(key: dict, cdir: str):
    cdir = _writable_cache_dir(cdir)
    with open(os.path.join(cdir, "lock"), "a") as lock:
        # Without flock support, processes build separately.
        with contextlib.suppress(OSError):
            fcntl.flock(lock, fcntl.LOCK_EX)
        hit = _cached_build(cdir)
        return (_import_so(hit[0]), hit[1], cdir) if hit else _build_in_place(key, cdir)


def load_ext():
    """Load or build the extension for this runtime, once per process."""
    if _state["ext"] is not None:
        return _state["ext"]
    from . import build as _build

    t0 = time.time()
    key = runtime_key()
    cdir = cache_dir(key, _build.cache_tag(KIT_DIR))
    hit = _cached_build(cdir)
    if hit is not None:
        so, rec = hit
        ext = _import_so(so)
        wall = round(time.time() - t0, 4)
        if verbose():
            print(cache_line(key, wall, cdir), flush=True)
        _state["ext"] = ext
        _state["ext_load"] = {
            "source": "cache",
            "path": so,
            "key": key,
            "key_dir": _build.key_dir(key),
            "wall_s": wall,
            "cache_dir": cdir,
            "built": rec,
        }
        return ext
    ext, rec, cdir = _build_or_wait(key, cdir)
    wall = round(time.time() - t0, 4)
    print(build_line(key, rec["wall_s"], cdir), flush=True)
    _state["ext"] = ext
    _state["ext_load"] = {
        "source": "built",
        "path": os.path.join(cdir, rec["so_rel"]),
        "key": key,
        "key_dir": _build.key_dir(key),
        "wall_s": wall,
        "cache_dir": cdir,
        "built": rec,
    }
    return ext


def build_cache(sms=None) -> list:
    from . import build as _build

    key0 = runtime_key()
    sms = [str(x) for x in (sms or ([key0["sm"]] if key0["sm"] != "?" else SERVED_SM))]
    out = []
    for sm in sms:
        key = dict(key0, sm=sm)
        cdir = cache_dir(key, _build.cache_tag(KIT_DIR))
        hit = _cached_build(cdir)
        if hit is not None:
            print(f"[{KIT}] The CUDA extension for {_build.key_dir(key)} is already built at {cdir}", flush=True)
            out.append({"key": key, "cache_dir": cdir, "built": hit[1], "source": "cache"})
            continue
        _, rec, cdir = _build_in_place(key, cdir)
        print(build_line(key, rec["wall_s"], cdir), flush=True)
        out.append({"key": key, "cache_dir": cdir, "built": rec, "source": "built"})
    return out


def ext_load() -> dict | None:
    return _state["ext_load"]


def inv_b_r1_form(sf: float) -> float:
    """Compute 1 / sf in fp32, as in ATen's div-by-scalar."""
    import torch

    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(sf), dtype=torch.float32))


def inv_b_of(sf: float) -> float:
    """Return 1 / sf in fp32, cached per sf value."""
    key = float(sf)
    v = _state["inv_b"].get(key)
    if v is None:
        v = inv_b_r1_form(key)
        _state["inv_b"][key] = v
    return v


def residual(x, y, sf):
    """Compute x + y / sf on bf16 [T, D] in one launch."""
    return load_ext().residual_bf16(x, y, inv_b_of(sf))


def _te_linear_for(mod):
    """A te.Linear sharing mod.weight (no bias), built once per module: the same cublasLt GEMM as LayerNormLinear's internal one
    (GEMM equality test: te.Linear on the module's ln_out == the module's out, 0 differing on every site)."""
    lin = _state["lin"].get(mod)
    if lin is None:
        import transformer_engine.pytorch as te

        # Use the meta device, since on a GPU this would draw random numbers.
        lin = te.Linear(mod.in_features, mod.out_features, bias=False, params_dtype=mod.weight.dtype, device="meta")
        _state["lin"][mod] = lin
    lin._parameters["weight"] = mod.weight
    return lin


def residual_ln_qkv(x, y, sf, mod):
    """_OPS['residual_ln_qkv'] — (x_new, qkv): x_new = the residual (bitwise 'residual'), qkv = te.Linear(mod.weight)(Z) with Z = TE's
    ln_fwd_general<8192,1,4,16> numerics mirrored on x_new (mode 2). Present in ops() only when TESTED."""
    ext = load_ext()
    x_new, z = ext.residual_ln_te(x, y, inv_b_of(sf), mod.layer_norm_weight, mod.layer_norm_bias, float(mod.eps), 2)
    linear = _te_linear_for(mod)
    qkv = linear(z)
    del linear._parameters["weight"]  # Don't let the cached layer keep the module's weight alive on the GPU.
    return x_new, qkv


# residual_ln_te mirrors TE's general registrations lower_bound(cols) picks for 512 < N <= 8192: <1024|2048,4,1,16> and <8192,1,4,16>
LN_SERVES_HIDDEN = (513, 8192)


def _hidden_of(model):
    cfg = getattr(model, "config", None)
    h = getattr(cfg, "hidden_size", None)
    if h is None and model is not None:
        try:
            h = int(model.esmc.embed.weight.shape[-1])
        except Exception:  # noqa: BLE001
            h = None
    return h


def ops(model=None) -> dict:
    """The seam entries, TESTED ONLY (an untested kernel never appears): ``residual`` at any hidden size (elementwise); ``residual_ln_qkv``
    only where the LN kernel mirrors the TE config of the model's width (LN_SERVES_HIDDEN: 512 < N <= 8192) — outside it TE runs another registration and the seam
    is left to the stock LayerNormLinear (named on the fused kit's line)."""
    load_ext()
    d = {}
    if TESTED["residual"]:
        d["residual"] = residual
    h = _hidden_of(model)
    if TESTED["residual_ln_qkv"] and (h is None or LN_SERVES_HIDDEN[0] <= int(h) <= LN_SERVES_HIDDEN[1]):
        d["residual_ln_qkv"] = residual_ln_qkv
    return d
