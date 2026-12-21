"""Run ChromBPNet on the K1 Triton kernels and install the bundled Triton cache."""

import contextlib, fcntl, os, time, hashlib, json, shutil, tempfile
import numpy as np, pandas as pd, torch
from . import overflow
from .kernels import K1BPNetV3, logsumexp_tf
from ._te_guard import TE_GUARD
from ._oom import is_oom

NARROWPEAK = ["chr", "start", "end", "name", "score", "strand", "signalValue", "pValue", "qValue", "summit"]
INPUT_LEN = 2114
OUTPUT_LEN = 1000
# The kernels use int32 indices, so predict() splits batches larger than K1_MAX_BATCH.
K1_MAX_BATCH = 1024
_INT32_ELEMENTS = 2**31
_CAP_PRINTED = [False]
# the conv stack's arithmetic: "ieee" = fp32 FFMA chains in stock's deterministic summation order (kernels.py); "tf32" = tensor-core dots (kernels_tc.py), the precision class stock runs in by default
PRECISIONS = ("ieee", "tf32")


def _tc():
    from . import kernels_tc

    return kernels_tc


def check_batch_bound(x):
    """Raise ValueError if x [N, C, L] exceeds the kernels' int32 index bound."""
    n, c, l = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if n * 512 * l >= _INT32_ELEMENTS or n * c * l >= _INT32_ELEMENTS:
        raise ValueError(
            f"[chrombpnet_k1] A batch of {n} sequences of length {l} is too large for the custom kernels (limit "
            f"{_INT32_ELEMENTS // (512 * l)}). Use predict(), which splits it into batches of {K1_MAX_BATCH}."
        )


class K1ChromBPNet(torch.nn.Module):
    """Combine the bias and accessibility models on the K1 kernels.

    Logcounts use a logsumexp that follows TF's reduce_logsumexp.
    """

    def __init__(
        self,
        chrombpnet_port,
        counts_mode="exact",
        tile=None,
        head="serial",
        tile_selected_by=None,
        counts_form=None,
        precision="ieee",
    ):
        super().__init__()
        if precision not in PRECISIONS:
            raise ValueError(f"[chrombpnet_k1] Unknown precision {precision!r}. Must be one of {PRECISIONS}")
        self.precision = precision
        # A model built directly gets the same counts-head summation order that apply() would pass.
        if counts_form is None:
            counts_form, self.counts_line = select_counts_form()
        self.counts_form = counts_form  # the per-arch dense summation order of the counts head (None = the H100 order)
        if tile is None:
            tile, self.tile_selected_by = select_tile(None)
        else:
            self.tile_selected_by = tile_selected_by or "explicit"
        bm, bn, bk, nw, ns = (int(v) for v in tile.split("x"))
        os.environ.update(
            {
                "K1_BLOCK_M": str(bm),
                "K1_BLOCK_N": str(bn),
                "K1_BLOCK_K": str(bk),
                "K1_NUM_WARPS": str(nw),
                "K1_NUM_STAGES": str(ns),
            }
        )
        from . import kernels

        kernels._BM, kernels._BN, kernels._BK, kernels._NW, kernels._NS = bm, bn, bk, nw, ns
        self.may_overflow = overflow.is_possible(chrombpnet_port.accessibility) or overflow.is_possible(
            chrombpnet_port.bias
        )
        Sub = overflow.SubModel if self.may_overflow else K1BPNetV3 if precision == "ieee" else _tc().K1BPNetV3TC
        self.acc = Sub(chrombpnet_port.accessibility, counts_mode=counts_mode, head=head, counts_form=counts_form)
        self.bias = Sub(chrombpnet_port.bias, counts_mode=counts_mode, head=head, counts_form=counts_form)
        self.tile = tile
        self.counts_mode = counts_mode
        self.head = head
        # All tiles share one per-output FMA order, so choosing the tile by batch size does not change outputs.
        self.by_batch = [] if self.tile_selected_by == "explicit" else batch_regime_tiles()
        self.tile_calls = {}
        self._regime_printed = False
        self.regime_policy = (
            "explicit tile"
            if self.tile_selected_by == "explicit"
            else (
                (
                    "tile by batch: "
                    + ", ".join(f"B<={r['max_B']} {r['tile']}" for r in self.by_batch)
                    + f", else {tile}"
                )
                if self.by_batch
                else f"one tile for all batch sizes ({tile})"
            )
        )
        st = os.environ.get("CHROMBPNET_K1_STREAMS", "1")  # "1" runs the bias model on a second CUDA stream.
        if st not in ("0", "1"):
            raise RuntimeError(f"[chrombpnet_k1] CHROMBPNET_K1_STREAMS must be '0' or '1', got {st!r}")
        self.streams = st == "1"
        self._s2 = torch.cuda.Stream() if self.streams else None

    def _set_tile(self, t):
        bm, bn, bk, nw, ns = (int(v) for v in t.split("x"))
        from . import kernels

        kernels._BM, kernels._BN, kernels._BK, kernels._NW, kernels._NS = bm, bn, bk, nw, ns

    def forward(self, x):  # x: [N, 4, 2114] float32 one-hot.
        check_batch_bound(x)
        t_ = regime_tile(int(x.shape[0]), self.tile, self.by_batch)
        self.tile_calls[t_] = self.tile_calls.get(t_, 0) + 1
        if t_ != getattr(self, "_tile_now", None):
            self._set_tile(t_)
            self._tile_now = t_
        if not self._regime_printed and os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(f"[chrombpnet_k1] {self.regime_policy} | this call B={int(x.shape[0])} -> {t_}", flush=True)
            self._regime_printed = True
        if self.streams:  # Overlap the bias model with the accessibility model on a second stream.
            cur = torch.cuda.current_stream()  # The record_stream calls below keep pb and cb valid on this stream.
            ev0 = torch.cuda.Event()
            ev0.record(cur)
            with torch.cuda.stream(self._s2):
                self._s2.wait_event(ev0)
                pb, cb = self.bias(x)
                ev1 = torch.cuda.Event()
                ev1.record(self._s2)
            pa, ca = self.acc(x)
            cur.wait_event(ev1)
            pb.record_stream(cur)
            cb.record_stream(cur)
        else:
            pa, ca = self.acc(x)
            pb, cb = self.bias(x)
        w = (pb.shape[1] - pa.shape[1]) // 2
        if w > 0:
            pb = pb[:, w:-w]
        return pa + pb, (overflow.logsumexp if self.may_overflow else logsumexp_tf)(ca, cb)


def featurize(df, fasta, width=INPUT_LEN):
    """Return one-hot [N, width, 4] int8 windows centered on start+summit.

    Non-ACGT bases are all zeros, as in upstream's featurizer.
    """
    fai = pd.read_csv(
        fasta + ".fai",
        sep="\t",
        header=None,
        names=["name", "length", "offset", "linebases", "linewidth"],
        usecols=[0, 1, 2, 3, 4],
    ).set_index("name")
    mm = np.memmap(fasta, dtype=np.uint8, mode="r")
    lut = np.full(256, 4, dtype=np.uint8)
    for ch, v in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
        lut[ord(ch)] = v
        lut[ord(ch.lower())] = v
    eye = np.identity(5, dtype=np.int8)[:, :4]
    centers = (df["start"].values + df["summit"].values).astype(np.int64)
    starts = centers - width // 2
    chroms = df["chr"].values
    X = np.empty((len(df), width, 4), dtype=np.int8)
    ar = np.arange(width, dtype=np.int64)
    for chrom in pd.unique(chroms):
        sel = np.where(chroms == chrom)[0]
        off, lb, lw = (int(fai.loc[chrom, c]) for c in ("offset", "linebases", "linewidth"))
        if starts[sel].min() < 0 or starts[sel].max() + width > int(fai.loc[chrom, "length"]):
            raise ValueError(f"A window extends past an end of {chrom}.")
        pos = starts[sel][:, None] + ar[None, :]
        X[sel] = eye[lut[mm[off + (pos // lb) * lw + (pos % lb)]]]
    return X


_DEV_PRINTED = [False]


def _resident(model, X):
    if not torch.is_tensor(X):
        return False
    if X.is_cuda:
        return True
    try:
        return X.device == next(model.parameters()).device
    except Exception as e:
        if is_oom(e):
            raise
        return False


def predict(model, X, batch_size=64, pad_to_batch=True, pinned=False, stamp_md5=False):
    """Run the model in fixed-size batches and return (logits, logcounts, stamp).

    logits is [N, 1000], logcounts is [N, 1], and stamp is a dict of run metadata.
    """
    N = len(X)
    calls = 0
    padded = 0
    batch_requested = batch_size
    batch_cap = None
    resident = _resident(model, X)
    layout = None
    if resident:
        if X.dim() != 3 or (X.shape[2] != 4 and X.shape[1] != 4):
            raise ValueError(
                "[chrombpnet_k1.predict] The input tensor must be one-hot with shape (N, L, 4) or (N, 4, "
                f"L), got {tuple(X.shape)}"
            )
        layout = "NL4" if X.shape[2] == 4 else "N4L"
        pinned = False
        if not _DEV_PRINTED[0] and os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[chrombpnet_k1.predict] Reading the input in place on {X.device} "
                f"({str(X.dtype).replace('torch.', '')}, shape {tuple(X.shape)}, layout {layout}). It must be one-hot.",
                flush=True,
            )
            _DEV_PRINTED[0] = True
    if batch_size > K1_MAX_BATCH:
        batch_size = K1_MAX_BATCH
        batch_cap = f"Batch size {batch_requested} is too large for the custom kernels. Using {K1_MAX_BATCH}."
        if not _CAP_PRINTED[0]:
            print("[chrombpnet_k1.predict] " + batch_cap, flush=True)
            _CAP_PRINTED[0] = True
    if pinned:
        lt = torch.empty((N, OUTPUT_LEN), dtype=torch.float32, pin_memory=True)
        ct = torch.empty((N, 1), dtype=torch.float32, pin_memory=True)
        logits = lt.numpy()
        logcts = ct.numpy()
        xin = torch.empty(
            (batch_size,) + tuple(X.shape[1:]),
            dtype=(X.dtype if torch.is_tensor(X) else torch.from_numpy(X[:1]).dtype),
            pin_memory=True,
        )
    else:
        logits = np.empty((N, OUTPUT_LEN), dtype=np.float32)
        logcts = np.empty((N, 1), dtype=np.float32)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            xb = X[b0 : b0 + batch_size]
            nb = len(xb)
            if pad_to_batch and nb < batch_size:
                if torch.is_tensor(xb):
                    xb = torch.cat(
                        [xb, torch.zeros((batch_size - nb,) + tuple(xb.shape[1:]), dtype=xb.dtype, device=xb.device)]
                    )
                else:
                    xb = np.concatenate([xb, np.zeros((batch_size - nb,) + xb.shape[1:], dtype=xb.dtype)])
                padded += batch_size - nb
            if resident:
                x = (xb.permute(0, 2, 1) if layout == "NL4" else xb).float().contiguous()
            elif pinned:
                # The previous batch's copy from xin must finish before xin is overwritten.
                torch.cuda.current_stream().synchronize()
                xin[: len(xb)].copy_(xb if torch.is_tensor(xb) else torch.from_numpy(xb))
                x = xin[: len(xb)].cuda(non_blocking=True).permute(0, 2, 1).float().contiguous()
            else:
                x = (xb if torch.is_tensor(xb) else torch.from_numpy(xb)).cuda().permute(0, 2, 1).float().contiguous()
            p, c = model(x)
            calls += 1
            if pinned:
                lt[b0 : b0 + nb].copy_(p[:nb], non_blocking=True)
                ct[b0 : b0 + nb].copy_(c[:nb], non_blocking=True)
            else:
                logits[b0 : b0 + nb] = p[:nb].cpu().numpy()
                logcts[b0 : b0 + nb] = c[:nb].cpu().numpy()
    torch.cuda.synchronize()
    dt = time.time() - t0
    # Wall time of the first predict(), including any JIT compile.
    if _FIRST_FORWARD.get('wall_s') is None:
        _FIRST_FORWARD.update(wall_s=round(dt, 3), n=int(N), batch=int(batch_size))
    md5 = (lambda a: hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()) if stamp_md5 else (lambda a: None)
    stamp = {
        "kit": "chrombpnet_k1",
        "units_in": N,
        "units_forwarded": N,
        "forward_calls": calls,
        "padded_rows": padded,
        "batch_size": batch_size,
        "batch_size_requested": batch_requested,
        "batch_cap": batch_cap,
        "pad_to_batch": pad_to_batch,
        "input": {
            "kind": (
                "device-resident tensor (in place)"
                if resident
                else ("host tensor" if torch.is_tensor(X) else "host array")
            ),
            "layout": (layout or "NL4"),
            "dtype": str(getattr(X, "dtype", None)),
        },
        "tile": model.tile,
        "tile_calls": dict(getattr(model, "tile_calls", {})),
        "regime_policy": getattr(model, "regime_policy", None),
        "head": model.head,
        "counts_mode": model.counts_mode,
        "counts_form": (getattr(model, "counts_form", None) or {"form": "h100_lanes"}),
        "streams": bool(getattr(model, "streams", False)),
        "forward_s": dt,
        "ms_per_unit": dt / N * 1e3,
        "md5_logits": md5(logits),
        "md5_logcts": md5(logcts),
        "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "device": torch.cuda.get_device_name(0),
        "triton": _triton_version(),
        "md5_semantics": (
            "md5 of np.ascontiguousarray(arr).tobytes(): logits float32 C-order (N, L), logcts float32 C-order (N, 1)"
        ),
        "triton_cache": "not read per call",
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "pinned_host_buffers": bool(pinned),
        "stamp_md5": bool(stamp_md5),
    }
    return logits, logcts, stamp


def _triton_version():
    try:
        import triton

        return triton.__version__
    except Exception as e:
        return f"unavailable: {e!r}"


def triton_cache_record(cache_dir):
    if not cache_dir or not os.path.isdir(cache_dir):
        return None
    rec = []
    for key in sorted(os.listdir(cache_dir)):
        d = os.path.join(cache_dir, key)
        if not os.path.isdir(d):
            continue
        files = {}
        for f in sorted(os.listdir(d)):
            fp = os.path.join(d, f)
            if os.path.isfile(fp):
                files[f] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        rec.append({"key": key, "files": files})
    return rec


KERNELS_SHA256_16 = None


def _triton_identity():
    """Return what Triton keys its cache on besides the kernel source.

    Initializes Triton's driver, so call it only after installing the bundled cache.
    """
    try:
        import triton
        from triton.compiler.compiler import triton_key, make_backend

        target = triton.runtime.driver.active.get_current_target()
        be = make_backend(target)
        return {
            "triton_key": triton_key(),
            "backend_hash": be.hash(),
            "target": f"{target.backend}-{target.arch}-{target.warp_size}",
            "triton_env": {k: v for k, v in os.environ.items() if k.startswith("TRITON_") and k != "TRITON_CACHE_DIR"},
        }
    except Exception as e:
        if is_oom(e):
            raise
        return {"triton_identity_error": f"{type(e).__name__}: {str(e)[:100]}"}


KERNELS_JIT_SHA256_16 = None


def _kernels_jit_sha():
    global KERNELS_JIT_SHA256_16
    if KERNELS_JIT_SHA256_16 is None:
        from .cache_identity import kernels_jit_sha256_16

        KERNELS_JIT_SHA256_16 = kernels_jit_sha256_16(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.py")
        )
    return KERNELS_JIT_SHA256_16


def _kernels_sha():
    global KERNELS_SHA256_16
    if KERNELS_SHA256_16 is None:
        KERNELS_SHA256_16 = hashlib.sha256(
            open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.py"), "rb").read()
        ).hexdigest()[:16]
    return KERNELS_SHA256_16


def _cache_entries(cache_dir):
    if not cache_dir or not os.path.isdir(cache_dir):
        return {}
    out = {}
    for key in sorted(os.listdir(cache_dir)):
        d = os.path.join(cache_dir, key)
        if os.path.isdir(d):
            out[key] = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
    return out


_COMPILES = {"make_ttir": 0, "make_cubin": 0}
_JIT_RUNS = {"calls": [], "installed": False, "n0": 0}
_FIRST_FORWARD = {'wall_s': None, 'n': None, 'batch': None}
_COMPILES["bound_on"] = None


def _install_compile_counter():
    """Count make_ttir and make_cubin calls on the backend class that compile() uses.

    In Triton 3.0, importing CUDABackend directly gives a different class object.
    """
    try:
        from triton.backends import backends as _bk

        obj = _bk["nvidia"].compiler
        CUDABackend = obj if isinstance(obj, type) else obj.CUDABackend
        import sys as _sys

        mod = _sys.modules.get(CUDABackend.__module__) or type(
            "m", (), {"__name__": CUDABackend.__module__, "__file__": "?"}
        )
    except Exception as e:
        _COMPILES["bound_on"] = f"UNBOUND ({type(e).__name__})"
        return False
    if getattr(CUDABackend, "_k1_counted", False):
        return True
    for name in ("make_ttir", "make_cubin"):
        raw = CUDABackend.__dict__.get(name)
        orig = getattr(CUDABackend, name)
        if isinstance(raw, staticmethod):
            fn = raw.__func__

            def wrap(*a, _fn=fn, _name=name, **k):
                _COMPILES[_name] += 1
                return _fn(*a, **k)

            setattr(CUDABackend, name, staticmethod(wrap))
        else:

            def wrap(self, *a, _fn=orig, _name=name, **k):
                _COMPILES[_name] += 1
                return _fn(self, *a, **k)

            setattr(CUDABackend, name, wrap)
    CUDABackend._k1_counted = True
    _COMPILES["bound_on"] = (
        f"{getattr(mod, '__name__', '?')} ({getattr(mod, '__file__', '?')}) via "
        "triton.backends.backends['nvidia'].compiler.CUDABackend"
    )
    return True


def _install_jit_meter():
    """Record Triton JITFunction.run calls of 5 ms or more."""
    if _JIT_RUNS["installed"]:
        return True
    try:
        import triton.runtime.jit as tj
    except Exception:
        return False
    orig = tj.JITFunction.run

    def run(self, *a, **k):
        t = time.time()
        r = orig(self, *a, **k)
        dt = time.time() - t
        if dt >= 0.005:
            _JIT_RUNS["calls"].append((getattr(self, "__name__", "?"), round(dt, 4)))
        return r

    tj.JITFunction.run = run
    _JIT_RUNS["installed"] = True
    return True


def jit_meter_since(n0):
    calls = _JIT_RUNS["calls"][n0:]
    slow = [c for c in calls if c[1] >= 0.15]
    return {
        "calls_over_5ms": len(calls),
        "compile_class_calls_over_150ms": len(slow),
        "slow": slow[:24],
        "loads_5_150ms": [c for c in calls if c[1] < 0.15][:24],
        "threshold_s": 0.15,
    }


def own_keys_of(rec):
    """Return the cache keys this kit may install from a cache record, or None."""
    if not isinstance(rec, dict):
        return None
    ents = rec.get("entries")
    if isinstance(ents, list):
        return set(e["key"] if isinstance(e, dict) else str(e) for e in ents)
    if isinstance(ents, dict):
        return set(ents.keys())
    return None


SUMS_PREFIX = "[chrombpnet-opt]"
CACHE_RECORD_FILES = ("JIT_IDENTITY.json", "SHA256SUMS")


def shipped_cache_sums_refusal(cache_dir):
    """Return None if every installable file matches SHA256SUMS, else the reason."""
    import sys

    name = os.path.basename(os.path.normpath(cache_dir))
    sums_path = os.path.join(cache_dir, "SHA256SUMS")

    def refuse(rel, reason):
        print(f"{SUMS_PREFIX} Could not verify {name}/{rel}: {reason}", file=sys.stderr, flush=True)
        return f"{name}/{rel}: {reason}"

    if not os.path.isfile(sums_path):
        return refuse("SHA256SUMS", "the file is missing")
    listed = {}
    with open(sums_path, encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.split(None, 1) if ln.strip() and not ln.startswith("#") else []
            if len(parts) == 2:
                r = parts[1].strip().lstrip("*")
                listed[r[2:] if r.startswith("./") else r] = parts[0].lower()
    for root, dirs, fs in os.walk(cache_dir):
        dirs.sort()
        rel_dir = os.path.relpath(root, cache_dir)
        for f in sorted(fs):
            if rel_dir == "." and f in CACHE_RECORD_FILES:
                continue
            rel = f if rel_dir == "." else os.path.join(rel_dir, f).replace(os.sep, "/")
            want = listed.get(rel)
            if want is None:
                return refuse(rel, "not listed in its SHA256SUMS")
            try:
                with open(os.path.join(root, f), "rb") as fh:
                    have = hashlib.sha256(fh.read()).hexdigest()
            except OSError as e:
                return refuse(rel, f"unreadable ({type(e).__name__})")
            if have != want:
                return refuse(rel, f"its sha256 is {have[:16]}, expected {want[:16]}")
    return None


def hold_shipped_cache(cache_dir):
    why = shipped_cache_sums_refusal(cache_dir)
    if why is None:
        return cache_dir, None
    return (
        None,
        f"The precompiled kernels failed their checksum test ({why}). Compiling them instead, which slows startup.",
    )


def _install_entries(src, dst, own_keys=None, existing_policy="refuse"):
    """Copy bundled cache entries from src to dst and return the number of files copied.

    Existing files in dst are never overwritten.
    """
    n = 0
    own_seen = set()
    kept = set()
    kept_files = 0
    copied_entries = set()
    top = [e for e in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, e))]
    for e in top:
        if own_keys is not None and e not in own_keys:
            raise RuntimeError(
                f"[chrombpnet_k1.apply] The kernel cache {src} has an entry that is not listed in its "
                f"JIT_IDENTITY.json: {e[:16]}"
            )
        own_seen.add(e)
    for root, _, fs in os.walk(src):
        rel = os.path.relpath(root, src)
        d = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(d, exist_ok=True)
        for f in fs:
            if rel == "." and f in CACHE_RECORD_FILES:
                continue
            a = os.path.join(root, f)
            b = os.path.join(d, f)
            if os.path.exists(b):
                if existing_policy == "keep":
                    kept.add(rel.split(os.sep)[0])
                    kept_files += 1
                    continue

                if open(a, "rb").read() != open(b, "rb").read():
                    raise RuntimeError(
                        f"[chrombpnet_k1.apply] Cannot install the precompiled kernels: {os.path.join(rel, f)} "
                        f"already exists in {dst} with different contents."
                    )
                continue
            shutil.copy2(a, b)
            n += 1
            if rel != ".":
                copied_entries.add(rel.split(os.sep)[0])
    _install_entries.last = {
        "files": n,
        "own_installed": len(own_seen),
        "own_total": (len(own_keys) if own_keys is not None else len(own_seen)),
        "kept_existing_entries": len(kept),
        "kept_existing_files": kept_files,
        "copied_entries": sorted(copied_entries),
    }
    return n


@contextlib.contextmanager
def _install_lock(cache_dir):
    """Lock cache_dir while installing into it, or go on unlocked if flock is unsupported."""
    with contextlib.ExitStack() as held:
        with contextlib.suppress(OSError):
            fcntl.flock(held.enter_context(open(os.path.join(cache_dir, ".k1_install_lock"), "a")), fcntl.LOCK_EX)
        yield


def cache_snapshot(cache_dir):
    """Map each file under cache_dir to (sha256[:16], mtime_ns, size)."""
    snap = {}
    if not cache_dir or not os.path.isdir(cache_dir):
        return snap
    for root, _, fs in os.walk(cache_dir):
        for f in fs:
            with contextlib.suppress(OSError):  # Files may vanish during the walk.
                q = os.path.join(root, f)
                st = os.stat(q)
                snap[os.path.relpath(q, cache_dir)] = (
                    hashlib.sha256(open(q, "rb").read()).hexdigest()[:16],
                    st.st_mtime_ns,
                    st.st_size,
                )
    return snap


def relocate_cache_groups(cache_dir, only_entries=None):
    """Rewrite the absolute paths in Triton's __grp__ files to point into cache_dir.

    Otherwise Triton 3.0 silently recompiles the kernels in a copied cache.
    """
    n = 0
    cache_dir = os.path.abspath(cache_dir)
    for entry in sorted(os.listdir(cache_dir)):
        d = os.path.join(cache_dir, entry)
        if not os.path.isdir(d):
            continue
        # Skip entries this install did not copy, so the user's own cache files stay untouched.
        if only_entries is not None and entry not in only_entries:
            continue
        for f in sorted(os.listdir(d)):
            if f.startswith("__grp__") and f.endswith(".json"):
                q = os.path.join(d, f)
                g = json.load(open(q))
                cps = g.get("child_paths")
                if cps is None:
                    raise RuntimeError(
                        f"[chrombpnet_k1.apply] The kernel cache entry {entry} is damaged: {f} has no child_paths."
                    )
                items = list(cps.items()) if isinstance(cps, dict) else [(os.path.basename(c), c) for c in cps]
                new = {}
                for name, c in items:
                    m = os.path.join(d, os.path.basename(c))
                    if not os.path.isfile(m):
                        raise RuntimeError(
                            f"[chrombpnet_k1.apply] The kernel cache entry {entry} is incomplete: "
                            f"{os.path.basename(c)} is missing."
                        )
                    new[name] = m
                g["child_paths"] = new
                json.dump(g, open(q, "w"))
                n += 1
    return n


def cache_witness(cache_dir, snapshot_at_apply, compiles_at_apply=None, jit_meter_n0=0):
    """Report whether all kernels launched since apply() were loaded from the Triton cache."""
    before = snapshot_at_apply or {}
    if before and not isinstance(next(iter(before.values())), (tuple, list)):
        now = _cache_entries(cache_dir)
        new = [k for k in now if k not in before or now[k] != before[k]]
        return {
            "cache_dir": cache_dir,
            "entries_at_apply": len(before),
            "entries_now": len(now),
            "new_or_modified": len(new),
            "witness": "file names only (does not detect recompiled kernels)",
            "verdict": (
                "by file names: " + ("no new entries" if not new else f"{len(new)} entries written after apply")
            ),
        }
    now = cache_snapshot(cache_dir)
    changed = sorted(k for k in now if k in before and tuple(now[k]) != tuple(before[k]))
    added = sorted(k for k in now if k not in before)
    meter = jit_meter_since(jit_meter_n0)
    c0 = compiles_at_apply or {}
    stage = {k: _COMPILES[k] - (c0.get(k, 0) or 0) for k in ("make_ttir", "make_cubin")}
    stage["bound_on"] = _COMPILES.get("bound_on")
    stage["admissible"] = bool(stage["bound_on"] and "triton.backends.backends" in str(stage["bound_on"]))
    hit = not changed and not added and meter["compile_class_calls_over_150ms"] == 0
    applied = bool(cache_dir) and bool(before)
    if not applied:
        served = os.environ.get("TRITON_CACHE_DIR") or os.path.expanduser("~/.triton/cache")
        return {
            "cache_dir": cache_dir,
            "applied": False,
            "files_at_apply": len(before),
            "files_now": len(now),
            "jit_meter": meter,
            "stage_counter": stage,
            "first_forward": dict(_FIRST_FORWARD),
            "witness": "the precompiled kernels were not used",
            "verdict": (
                f"used the local Triton cache ({served}); precompiled kernels not used "
                f"({_CACHE_SKIP.get('note') or 'no cache dir given'}); likely compilations: "
                f"{meter['compile_class_calls_over_150ms']}"
                + (" (compiled in this process)" if meter["compile_class_calls_over_150ms"] else " (already cached)")
                + f"; first forward {_FIRST_FORWARD.get('wall_s')} s at n={_FIRST_FORWARD.get('n')} "
                f"b={_FIRST_FORWARD.get('batch')}"
            ),
        }
    return {
        "cache_dir": cache_dir,
        "applied": True,
        "files_at_apply": len(before),
        "files_now": len(now),
        "n_changed": len(changed),
        "changed": changed[:12],
        "n_added": len(added),
        "added": added[:12],
        "jit_meter": meter,
        "stage_counter": stage,
        "witness": "file contents and launch times (a launch of 0.15 s or more counts as a compilation)",
        "first_forward": dict(_FIRST_FORWARD),
        "verdict": (
            (
                f"HIT (every kernel was precompiled; first forward {_FIRST_FORWARD.get('wall_s')} s at "
                f"n={_FIRST_FORWARD.get('n')} b={_FIRST_FORWARD.get('batch')} in this process)"
            )
            if hit
            else (
                f"MISS/PARTIAL ({len(changed)} changed, {len(added)} new, {meter['compile_class_calls_over_150ms']} "
                f"likely compilations; first forward {_FIRST_FORWARD.get('wall_s')} s in this process)"
            )
        ),
    }


CACHE_OF_RECORD_LIST = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "triton_cache_of_record.json"
)


def resolve_cache_of_record(list_path=None):
    """Return (dir, note) for this GPU's shipped Triton cache, or (None, reason)."""
    list_path = list_path or CACHE_OF_RECORD_LIST
    if not os.path.isfile(list_path):
        return None, f"{list_path} is missing, so the kernels will be compiled"
    lst = json.load(open(list_path))
    cap = torch.cuda.get_device_capability(0)
    arch = f"cuda-{cap[0]}{cap[1]}-32"
    name = torch.cuda.get_device_name(0)
    stack = {"triton": _triton_version(), "torch": torch.__version__}
    cands = [
        e
        for e in lst.get("entries", [])
        if e.get("arch") == arch and not any(e.get("stack", {}).get(k) not in (None, v) for k, v in stack.items())
    ]
    named = [e for e in cands if e.get("device_match") and e["device_match"] in name]
    generic = [e for e in cands if not e.get("device_match")]
    for e in named + generic:
        d = os.path.join(os.path.dirname(list_path), e["dir"])
        sums = os.path.join(d, "SHA256SUMS")
        if not os.path.isfile(sums):
            return None, f"{e['dir']} for {arch} has no SHA256SUMS, so the kernels will be compiled"
        h = hashlib.sha256(open(sums, "rb").read()).hexdigest()[:16]
        if h != e.get("sha256sums_sha256_16"):
            return (
                None,
                (
                    f"{e['dir']} for {arch}: SHA256SUMS has checksum {h}, expected {e.get('sha256sums_sha256_16')}, "
                    "so the kernels will be compiled"
                ),
            )
        note = f"precompiled kernels for {arch} ({name}; {stack}): {e['dir']} (checksum {h})"
        for cls, txt in (e.get("served_classes_note") or {}).items():
            if cls in name:
                note += f"; {txt}"
        return d, note
    return None, f"no precompiled kernels for {arch} ({name}; {stack}), so they will be compiled"


def _effective_triton_cache_dir():
    """Return the process's Triton cache dir and how it was chosen."""
    d = os.environ.get("TRITON_CACHE_DIR")
    if d:
        return os.path.abspath(d), "TRITON_CACHE_DIR (set by the user)"
    try:
        from triton.runtime.cache import default_cache_dir

        return os.path.abspath(default_cache_dir()), "Triton's default cache dir"
    except Exception as e:
        if is_oom(e):
            raise
        return os.path.join(os.path.expanduser("~"), ".triton", "cache"), "~/.triton/cache (Triton's default path)"


ARCH_TILES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arch_tiles.json")


def batch_regime_tiles():
    """Return this GPU's per-batch-size tiles from arch_tiles.json, sorted by max_B."""
    try:
        cap = torch.cuda.get_device_capability(0)
        arch = f"cuda-{cap[0]}{cap[1]}"
        e = (json.load(open(ARCH_TILES_PATH)).get("entries") or {}).get(arch) or {}
        return sorted((e.get("by_batch") or []), key=lambda r: int(r["max_B"]))
    except Exception as e:
        if is_oom(e):
            raise
        return []


def regime_tile(B, default_tile, by_batch):
    for r in by_batch:
        if B <= int(r["max_B"]):
            return r["tile"]
    return default_tile


def recipe_mode(mode=None):
    """Return 'det' if TF_DETERMINISTIC_OPS=1, else 'prod', unless mode is given."""
    if mode is None:
        mode = "det" if os.environ.get("TF_DETERMINISTIC_OPS", "0") == "1" else "prod"
    if mode not in ("prod", "det"):
        raise ValueError(f"[chrombpnet_k1] mode {mode!r}: 'prod' or 'det' only")
    return mode


def default_route(arch=None, mode=None):
    """Return the default code path for this arch and mode, and the reason."""
    mode = recipe_mode(mode)  # Validate first so a bad mode raises rather than falling back.
    try:
        if arch is None:
            cap = torch.cuda.get_device_capability(0)
            arch = f"cuda-{cap[0]}{cap[1]}"
        m = json.load(open(ARCH_TILES_PATH))
        e = (m.get("entries") or {}).get(arch)
        if not e:
            return (
                "unlisted",
                (
                    f"arch {arch} is not in arch_tiles.json (listed: {sorted((m.get('entries') or {}).keys())}), so "
                    "the default settings apply"
                ),
            )
        r = e.get("default_route") or {"route": "k1", "basis": "no default_route is listed"}
        if "route" not in r:
            r = r.get(mode) or {"route": "stock", "basis": f"there are no {mode} settings for {arch}"}
        return r["route"], f"{arch}/{mode}: {r['basis']}"
    except Exception as ex:
        if is_oom(ex):
            raise
        return "stock", f"could not read default_route ({ex!r}), so the original model is used"


def select_counts_form(arch=None):
    """The counts head's dense summation ORDER for this GPU arch from arch_tiles.json entries[arch].counts_form -> ({"form", "group"}, line).
    The form names an accumulation order implemented by kernels.exact_counts (e.g. "groups_prod_bfly_seq" with group 128 on cuda-89) that
    reproduces the order stock's own dense layer accumulates in on that arch, so logcounts stay bitwise equal to stock there. An arch without
    an entry returns (None, line) = the H100 order (dense_exact lanes)."""
    if arch is None:
        cap = torch.cuda.get_device_capability(0)
        arch = f"cuda-{cap[0]}{cap[1]}"
    m = json.load(open(ARCH_TILES_PATH))
    e = (m.get("entries") or {}).get(arch) or {}
    cf = e.get("counts_form")
    if not cf:
        return (
            None,
            (
                f"counts head: the H100 order (dense_exact lanes; arch {arch} has no counts_form entry) — "
                "bitwise with the H100 lock DET"
            ),
        )
    return (
        {"form": cf["form"], "group": int(cf.get("group", 128))},
        (
            f"counts head: {cf['form']} (group {cf.get('group', 128)}) = the {arch} stock's OWN dense order — basis: "
            f"{str(cf.get('basis'))[:160]}"
        ),
    )


def select_tile(tile=None):
    """Return the given tile or this GPU's default, and how it was chosen."""
    if tile:
        return tile, "explicit"
    cap = torch.cuda.get_device_capability(0)
    arch = f"cuda-{cap[0]}{cap[1]}"
    m = json.load(open(ARCH_TILES_PATH))
    e = (m.get("entries") or {}).get(arch)
    if not e:
        # A tile too big for the device's shared memory fails at launch with OutOfResources.
        try:
            smem = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 0) or 0)
        except Exception as e:
            if is_oom(e):
                raise
            smem = 0
        tile = "64x512x16x16x3" if smem >= 133120 else "64x256x16x8x3"
        return (
            tile,
            (
                f"arch {arch} ({torch.cuda.get_device_name(0)}) is not in arch_tiles.json (listed: "
                f"{sorted((m.get('entries') or {}).keys())}): tile {tile} chosen for {smem} bytes of shared memory"
            ),
        )
    return e[
        "tile"
    ], f"arch_tiles.json[{arch}] ({torch.cuda.get_device_name(0)}; {e.get('shared_B')} bytes of shared memory)"


def apply(
    bias_h5,
    nobias_h5,
    cache_dir=None,
    require_device=None,
    counts_mode="exact",
    tile=None,
    head="serial",
    install_form="effective",
    precision="ieee",
    tc_tile=None,
):
    """Build the K1 model from upstream's .h5 files and install the bundled Triton cache.

    Returns (model, info). If the cache does not match this environment, kernels JIT-compile on
    first launch.
    """
    _install_compile_counter()
    _install_jit_meter()
    n_groups = 0
    n_files = 0
    cache_note = "override (cache_dir given)"
    if cache_dir is None or cache_dir == "auto":
        cache_dir, cache_note = resolve_cache_of_record()
        if not cache_dir and "SHA256SUMS" in cache_note:
            print(f"[chrombpnet_k1.apply] {cache_note}", flush=True)
    elif cache_dir in ("cold", "none"):
        cache_dir, cache_note = None, "precompiled kernels turned off by cache_dir"
    import shutil, tempfile, json

    t0 = time.time()
    rec = None
    inst = None
    if cache_dir:
        rec_path = os.path.join(cache_dir, "JIT_IDENTITY.json")
        if not os.path.isfile(rec_path):
            raise RuntimeError(
                f"[chrombpnet_k1.apply] The kernel cache {cache_dir} is incomplete: JIT_IDENTITY.json is missing."
            )
        rec = json.load(open(rec_path))
        mine = {"triton": _triton_version(), "torch": torch.__version__}
        if "triton_key" in rec:
            from triton.compiler.compiler import triton_key as _tk

            mine["triton_key"] = _tk()
        bad = {k: (rec.get(k), v) for k, v in mine.items() if rec.get(k) != v}
        if bad:
            # On a version mismatch, fall back to JIT compilation instead of raising.
            cache_note = (
                f"The precompiled kernels were built for other versions (built for, installed: {bad}). Compiling them "
                "instead, which slows startup."
            )
            print(f"[chrombpnet_k1.apply] {cache_note}", flush=True)
            _CACHE_SKIP["note"] = cache_note
            cache_dir = None
            rec = None
    if cache_dir:
        # Install nothing unless every file matches the cache's SHA256SUMS.
        cache_dir, held_note = hold_shipped_cache(cache_dir)
        if held_note:
            cache_note = held_note
            print(f"[chrombpnet_k1.apply] {cache_note}", flush=True)
            _CACHE_SKIP["note"] = cache_note
            rec = None
    if cache_dir:
        own = own_keys_of(rec)
        if own is None:
            cache_note = (
                "The kernel cache lists no precompiled ChromBPNet kernels. Compiling them instead, which slows startup."
            )
            print(f"[chrombpnet_k1.apply] {cache_note}", flush=True)
            _CACHE_SKIP["note"] = cache_note
            cache_dir = None
            rec = None
            own = []
    if cache_dir:
        form_used = None
        if install_form == "effective":
            eff, eff_why = _effective_triton_cache_dir()
            try:
                os.makedirs(eff, exist_ok=True)
                probe = os.path.join(eff, ".k1_write_probe_%d" % os.getpid())
                open(probe, "w").close()
                os.remove(probe)
                writable = True
            except Exception as e:
                if is_oom(e):
                    raise
                writable = False
                eff_err = repr(e)[:80]
            if writable:
                with _install_lock(eff):
                    n_files = _install_entries(cache_dir, eff, own_keys=own, existing_policy="keep")
                    inst = dict(_install_entries.last)
                    n_groups = relocate_cache_groups(eff, only_entries=set(inst["copied_entries"]))
                    work = eff
                form_used = f"added to {eff} [{eff_why}]; kept {inst['kept_existing_entries']} existing entries"
                if inst["kept_existing_entries"]:
                    cmpk = cache_identity_compare(cache_dir, eff)
                    inst["kept_identity"] = cmpk
                    form_used += (
                        f"; kept entries: identical IR/PTX ({cmpk['n_ir_compared']} files)"
                        if cmpk["identity_equal"]
                        else f"; kept entries: IR/PTX differ in {len(cmpk['ir_differing'])} files"
                    ) + (
                        (
                            f", different SASS/.so in {len(cmpk['artefacts_differing'])} of "
                            f"{cmpk['n_artefacts_compared']} compiled files"
                        )
                        if cmpk["artefacts_differing"]
                        else ", identical SASS/.so"
                    )
            else:
                form_used = (
                    f"fallback: {eff} is not writable ({eff_err}), so TRITON_CACHE_DIR is set to a temporary folder"
                )
        if form_used is None or form_used.startswith("fallback"):
            work = tempfile.mkdtemp(prefix="triton_cache_k1_")
            n_files = _install_entries(cache_dir, work, own_keys=own)
            inst = dict(_install_entries.last)
            n_groups = relocate_cache_groups(work)
            os.environ["TRITON_CACHE_DIR"] = work
            if form_used is None:
                form_used = "process: TRITON_CACHE_DIR is set to a temporary folder"
        cache_dir = work
        inst["install_form"] = form_used
        inst["env_var_set"] = os.environ.get("TRITON_CACHE_DIR") == work
        inst["source"] = "the bundled kernel cache"
        missing = sorted(k[:16] for k in own if not os.path.isdir(os.path.join(work, k)))
        if missing:
            inst["missing_own_entries"] = missing
            print(
                f"[chrombpnet_k1.apply] {len(missing)} precompiled kernels are missing ({missing[:4]}). Compiling "
                "them instead, which slows startup.",
                flush=True,
            )
        ti = _triton_identity()
        mine2 = {k: v for k, v in ti.items() if k in rec and k in ("backend_hash", "target")}
        bad = {k: (rec.get(k), v) for k, v in mine2.items() if rec.get(k) != v}
        ident = None
        if not bad and rec.get("identity_key"):
            try:
                ident = cache_identity_key(work, rec, only_entries=set(own))
                bad2 = (
                    {}
                    if ident["identity_key"] == rec["identity_key"]
                    else {"identity_key": (rec["identity_key"], ident["identity_key"])}
                )
            except Exception as e:
                if is_oom(e):
                    raise
                bad2 = {"identity_key": ("computed", f"error {type(e).__name__}: {str(e)[:60]}")}
            bad.update(bad2)
        dev_datum = (
            f"built on {rec.get('device')} (cudnn {rec.get('cudnn')}), running on {torch.cuda.get_device_name(0)} "
            f"(cudnn {torch.backends.cudnn.version()}): {'cache matches' if not bad else 'cache differs'}"
        )
        inst["device_datum"] = dev_datum
        inst["identity_after_install"] = {
            "target": ti.get("target"),
            "backend_hash": ti.get("backend_hash"),
            "identity_key": (ident or {}).get("identity_key"),
            "record_identity_key": rec.get("identity_key"),
            "equal": not bad,
        }
        if bad:
            cache_note = (
                f"The precompiled kernels do not match this machine ({bad}; {dev_datum}). Compiling them "
                "instead, which slows startup."
            )
            print(f"[chrombpnet_k1.apply] {cache_note}", flush=True)
            _CACHE_SKIP["note"] = cache_note
        _JIT_RUNS["n0"] = len(_JIT_RUNS["calls"])
    else:
        cache_dir = os.environ.get("TRITON_CACHE_DIR")
    if require_device and require_device not in torch.cuda.get_device_name(0):
        print(
            f"[chrombpnet_k1.apply] Running on {torch.cuda.get_device_name(0)}, but expected {require_device}.",
            flush=True,
        )
        _CACHE_SKIP["device_expectation"] = f"expected {require_device}, running on {torch.cuda.get_device_name(0)}"
    from bpnetlite.chrombpnet import ChromBPNet

    tile, tile_how = select_tile(tile)
    counts_form, counts_line = select_counts_form()
    if precision == "tf32" and tc_tile:
        _tc().set_tile(tc_tile)
    port = ChromBPNet.from_chrombpnet(bias_h5, nobias_h5).cuda().eval()
    model = K1ChromBPNet(
        port,
        counts_mode=counts_mode,
        tile=tile,
        head=head,
        tile_selected_by=tile_how,
        counts_form=counts_form,
        precision=precision,
    )
    model.port = port
    model.counts_line = counts_line
    torch.cuda.synchronize()
    return model, {
        "apply_s": round(time.time() - t0, 3),
        "pins": {
            "triton": _triton_version(),
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0),
        },
        "cache_dir": cache_dir,
        "cache_identity_record": rec,
        "cache_entries_at_apply": _cache_entries(cache_dir),
        "cache_snapshot_at_apply": cache_snapshot(cache_dir) if cache_dir else {},
        "compiles_at_apply": {k: _COMPILES[k] for k in ("make_ttir", "make_cubin")},
        "cache_groups_relocated": n_groups,
        "cache_files_installed": n_files,
        "jit_meter_n0": _JIT_RUNS.get("n0", 0),
        "install_order": "check Triton, install the cache, check the GPU",
        "cache_of_record": cache_note,
        "forwards_in_apply": 0,
        "subprocesses_in_apply": 0,
        "cache_install": (
            inst if rec else {"files": 0, "own_installed": 0, "own_total": 0, "source": "no precompiled kernels"}
        ),
        "install_form": (inst.get("install_form") if rec else "no precompiled kernels; using the local Triton cache"),
        "tile": tile,
        "tile_selected_by": tile_how,
        "precision": precision,
        "tc_tile": (_tc()._TILE if precision == "tf32" and not tc_tile else tc_tile),
        "default_route": dict(zip(("route", "basis"), default_route())),
        "cache_identity": (
            {
                "identity_key": rec.get("identity_key"),
                "identity_form": rec.get("identity_form"),
                "build_artefacts_recorded": len(rec.get("build_artefacts") or {}),
            }
            if rec
            else None
        ),
        "batch_bound": f"predict() runs at most {K1_MAX_BATCH} regions per batch",
        "typing_extensions_guard": dict(TE_GUARD),
        "summary": (
            f"typing_extensions {TE_GUARD.get('action')}; batch size at most {K1_MAX_BATCH}; "
            + (
                (
                    f"installed {inst['own_installed']}/{inst['own_total']} cache entries (from "
                    f"{inst['source']}); {inst['install_form']};"
                )
                if rec
                else f"precompiled kernels not used ({_CACHE_SKIP.get('note')});"
            )
            + f" cache key {rec.get('identity_key', 'n/a')}; {inst.get('device_datum', '')}; default for this GPU: "
            f"{default_route()[0]} ({default_route()[1][:160]})"
            if rec
            else (
                "installed no cache entries (no precompiled "
                f"kernels{'; ' + _CACHE_SKIP['note'] if _CACHE_SKIP.get('note') else ''})"
            )
        )
        + (f"; {_CACHE_SKIP['device_expectation']}" if _CACHE_SKIP.get("device_expectation") else ""),
        "not_applicable": _CACHE_SKIP.get("note"),
        "device_expectation": _CACHE_SKIP.get("device_expectation"),
    }


def build_cache_record(cache_dir, out=None):
    """Write JIT_IDENTITY.json for a populated cache dir, for apply() to check.

    Run it in the environment that populated the cache.
    """
    import json

    rec = {
        "triton": _triton_version(),
        "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(0),
        "kernels_sha256_16": _kernels_sha(),
        "kernels_jit_sha256_16": _kernels_jit_sha(),
        **_triton_identity(),
        "build_dir": os.path.abspath(cache_dir),
        "populate_path": os.path.abspath(__import__("chrombpnet_k1.kernels", fromlist=["x"]).__file__),
        "canonical_populate_path": "/opt/cbp_build/chrombpnet_k1/kernels.py",
        "record_version": 2,
        "entries": triton_cache_record(cache_dir),
    }
    rec.update(cache_identity_key(cache_dir, rec))
    json.dump(rec, open(out or os.path.join(cache_dir, "JIT_IDENTITY.json"), "w"), indent=1)
    return rec


IR_SUFFIXES = (".ttir", ".ttgir", ".llir", ".ptx", ".json")  # Files that enter the cache identity key.
BUILD_ARTEFACT_SUFFIXES = (".cubin", ".so")  # Can differ between machines, so excluded from the key.
_CACHE_SKIP = {}  # Why the shipped cache was not applied.


def cache_identity_key(cache_dir, ident=None, only_entries=None):
    """Hash the cache's IR/PTX files together with the Triton build and GPU target."""
    import json as _json

    ident = ident or _triton_identity()
    ir = {}
    art = {}
    for entry in sorted(os.listdir(cache_dir)):
        d = os.path.join(cache_dir, entry)
        if not os.path.isdir(d):
            continue
        if only_entries is not None and entry not in only_entries:
            continue
        for f in sorted(os.listdir(d)):
            q = os.path.join(d, f)
            if not os.path.isfile(q) or f.startswith("__grp__"):
                continue
            h = hashlib.sha256(open(q, "rb").read()).hexdigest()[:16]
            if f.endswith(IR_SUFFIXES):
                ir[f"{entry[:16]}/{f}"] = h
            elif f.endswith(BUILD_ARTEFACT_SUFFIXES):
                art[f"{entry[:16]}/{f}"] = h
    basis = _json.dumps(
        {
            "ir": ir,
            "triton_key": ident.get("triton_key"),
            "backend_hash": ident.get("backend_hash"),
            "target": ident.get("target"),
        },
        sort_keys=True,
    )
    return {
        "identity_key": hashlib.sha256(basis.encode()).hexdigest()[:16],
        "identity_form": (
            "sha256-16 over {IR/PTX/json shas per entry (ttir/ttgir/llir/ptx/json; __grp__ excluded) + triton_key + "
            "backend_hash + target}; cubin/.so excluded"
        ),
        "ir_files": len(ir),
        "build_artefacts": art,
        "build_artefact_note": "cubin and .so files can differ between machines, so they are not part of the key",
    }


def cache_identity_compare(shipped_dir, other_dir):
    """Compare the files that two Triton cache dirs have in common."""

    def files(d):
        out = {}
        # Compare only shipped entries, since another process may be writing the rest.
        for entry in sorted(os.listdir(shipped_dir)):
            e = os.path.join(d, entry)
            if not os.path.isdir(e):
                continue
            for f in sorted(os.listdir(e)):
                q = os.path.join(e, f)
                if os.path.isfile(q) and not f.startswith("__grp__"):
                    out[f"{entry}/{f}"] = hashlib.sha256(open(q, "rb").read()).hexdigest()[:16]
        return out

    a, b = files(shipped_dir), files(other_dir)
    common = sorted(set(a) & set(b))
    ir_diff = [k for k in common if k.endswith(IR_SUFFIXES) and a[k] != b[k]]
    art_diff = [k for k in common if k.endswith(BUILD_ARTEFACT_SUFFIXES) and a[k] != b[k]]
    return {
        "identity_equal": not ir_diff,
        "ir_differing": ir_diff[:8],
        "n_ir_compared": sum(k.endswith(IR_SUFFIXES) for k in common),
        "artefacts_differing": art_diff[:8],
        "n_artefacts_compared": sum(k.endswith(BUILD_ARTEFACT_SUFFIXES) for k in common),
        "n_common_files": len(common),
    }
