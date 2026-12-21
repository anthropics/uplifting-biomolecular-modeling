"""Record a process's peak allocator memory.

Under JAX's default preallocation, nvidia-smi shows the preallocated pool rather than a peak.
Allocator statistics are sampled while the process runs because JAX reports zero once its backend is
torn down at exit.

Usage:
    probe = peak.start(path); ...; peak.stop()
    python -m opt_core.mem.peak hook <hook_dir>
    python -m opt_core.mem.peak install <hook_dir> <python>...
    python -m opt_core.mem.peak reduce <out_dir>

Put the hook directory last on PYTHONPATH so that it doesn't shadow another sitecustomize.

Standard library only, so the copy written by `hook` runs on its own.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import List, Mapping, Optional, Sequence, Tuple

SCHEMA = "opt_core.mem.peak/1"
GB = 1e9
HZ_FLOOR = 2.0  # Minimum sampling rate, in samples per second.
ENV_PATH, ENV_HZ, ENV_FLUSH, ENV_PER_PROCESS, ENV_SERIES = (
    "OPT_PEAK_MEM_PATH",
    "OPT_PEAK_MEM_HZ",
    "OPT_PEAK_MEM_FLUSH_S",
    "OPT_PEAK_MEM_PER_PROCESS",
    "OPT_PEAK_MEM_SERIES",
)
# Any other XLA_* or JAX_* variable is also recorded.
XLA_NAMES = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_FLAGS",
    "TF_FORCE_UNIFIED_MEMORY",
    "JAX_PLATFORMS",
)
XLA_PREFIXES = ("XLA_", "JAX_")
TORCH_NAMES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING")
# Documented JAX client defaults.
JAX_DEFAULT_PREALLOCATE, JAX_DEFAULT_MEM_FRACTION, JAX_DEFAULT_ALLOCATOR = True, 0.75, "default"
SITECUSTOMIZE = (
    "# Written by `python -m opt_core.mem.peak hook`.\n"
    "# Starts the peak memory probe if the caller has set an output path.\n"
    "import peak\n"
    "peak.boot('sitecustomize')\n"
)
_PTH_BODY = (
    "try:\n"
    " import peak; peak.boot('pth')\n"
    "except Exception as e: sys.stderr.write('[peak] REFUSED: pth loader: %r; no record\\n' % (e,))"
)
# The .pth loader catches errors because `import peak` fails under `python -I`, which ignores PYTHONPATH.
PTH = "import sys; exec(%r)\n" % _PTH_BODY
PTH_NAME = "peakhook.pth"


class PeakRefusal(RuntimeError):
    """Error for a conflicting allocator env, a missing output path or no records."""


def xla_env(environ: Optional[Mapping[str, str]] = None) -> dict:
    """Return the XLA and JAX client variables set in this process."""
    e = os.environ if environ is None else environ
    return {k: e[k] for k in sorted(e) if k in XLA_NAMES or k.startswith(XLA_PREFIXES)}


def torch_env(environ: Optional[Mapping[str, str]] = None) -> dict:
    e = os.environ if environ is None else environ
    return {k: e[k] for k in TORCH_NAMES if k in e}


# Precedence follows jaxlib/xla_client.py (jaxlib 0.10.2, the JAX pinned stack). If both are set,
# jaxlib fails CUDA plugin initialization and jax silently falls back to CPU.
MEM_FRACTION_PRECEDENCE = ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION")
POOL_ALLOCATORS = ("default", "bfc")  # BFC allocators that preallocate a pool, as in jaxlib/xla_client.py:126-142.


NO_JAX_EFFECTIVE = {
    "applies": False,
    "pool": False,
    "preallocate": None,
    "mem_fraction": None,
    "allocator": None,
    "conflict": False,
    "source": {},
    "note": "no JAX backend in this process: the device high-water tracks the peak",
}


def xla_effective(env: Mapping[str, str], jax_backend: bool = True) -> dict:
    """Resolve the JAX client's preallocation, memory fraction and allocator from the env."""
    if not jax_backend:
        return dict(NO_JAX_EFFECTIVE)
    src = {}
    pre = env.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    if pre is None:
        preallocate, src["preallocate"] = JAX_DEFAULT_PREALLOCATE, "default"
    else:
        preallocate, src["preallocate"] = pre.strip().lower() not in ("false", "0", "no", "off"), "env"
    frac_name = next((n for n in MEM_FRACTION_PRECEDENCE if n in env), None)
    conflict = all(n in env for n in MEM_FRACTION_PRECEDENCE)
    if frac_name is None:
        fraction, src["mem_fraction"] = JAX_DEFAULT_MEM_FRACTION, "default"
    else:
        try:
            fraction = float(env[frac_name])
        except ValueError:
            fraction = None
        src["mem_fraction"] = frac_name
    alloc = env.get("XLA_PYTHON_CLIENT_ALLOCATOR")
    allocator, src["allocator"] = (
        (JAX_DEFAULT_ALLOCATOR, "default") if alloc is None else (alloc.strip().lower(), "env")
    )
    pool = bool(preallocate) and allocator in POOL_ALLOCATORS and not conflict
    if conflict:
        note = (
            "XLA_CLIENT_MEM_FRACTION and XLA_PYTHON_CLIENT_MEM_FRACTION are both set, so JAX runs on the CPU and no "
            "GPU peak is recorded. Unset one of them"
        )
    elif pool:
        note = (
            "the GPU memory high-water of this process is the preallocated JAX pool, not the peak. The peak is "
            "jax_peak_bytes_in_use_gb"
        )
    else:
        note = "no preallocated pool: the device high-water tracks the peak"
    return {
        "applies": True,
        "preallocate": preallocate,
        "mem_fraction": fraction,
        "allocator": allocator,
        "pool": pool,
        "conflict": conflict,
        "source": src,
        "note": note,
    }


def check_xla_env(expected: Mapping[str, str], environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return a mismatch line for each expected variable that differs in the process env."""
    e = os.environ if environ is None else environ
    return [f"{k}: process={e.get(k)!r} expected={v!r}" for k, v in sorted(expected.items()) if e.get(k) != v]


def _write_atomic(path: str, doc) -> str:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{os.path.basename(path)}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def _gb(b) -> Optional[float]:
    return None if b is None else round(b / GB, 3)


def instrument() -> dict:
    """Return this file's path and SHA-256."""
    p = os.path.abspath(__file__)
    try:
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError:
        sha = None
    return {"file": p, "sha256": sha}


def per_process_path(path: str, pid: Optional[int] = None, t_start: Optional[float] = None) -> str:
    """Return the per-process path, keyed by pid and start time so reused pids don't collide."""
    stem, ext = os.path.splitext(path)
    return (
        f"{stem}.{os.getpid() if pid is None else pid}-"
        f"{int((time.time() if t_start is None else t_start) * 1000)}{ext or '.json'}"
    )


def _jax_backend_ready() -> bool:
    """Return whether JAX has initialized a backend, without initializing one."""
    xb = sys.modules.get("jax._src.xla_bridge")
    if xb is None:
        return False
    f = getattr(xb, "backends_are_initialized", None)
    if callable(f):
        try:
            return bool(f())
        except Exception:
            return False
    return any(getattr(xb, name, None) for name in ("_backends", "_backend_lock_initialized"))


def _torch_cuda_ready():
    """Return torch if its CUDA context exists, else None, without creating one."""
    t = sys.modules.get("torch")
    cu = getattr(t, "cuda", None) if t is not None else None
    try:
        return t if cu is not None and cu.is_initialized() else None
    except Exception:
        return None


class Probe:
    """Sample peak allocator memory on a daemon thread and periodically write a JSON record."""

    def __init__(self, path: str, hz: float = HZ_FLOOR, flush_s: float = 5.0, series: int = 0, loader: str = "api"):
        # `stem_path` is the path before the per-process suffix, used to name forked children's records.
        self.path = path
        self.loader = loader
        self.forked_from = None
        self.stem_path = None
        self.hz = max(float(hz), HZ_FLOOR)
        self.flush_s = float(flush_s)
        self.series_n = int(series)
        self.t0 = time.time()
        self.t1 = self.t0
        self.samples = 0
        self.n_errors = 0
        self.error = None
        self.stopped = False
        # Per-device maxima, keyed like "cuda:0".
        self.torch_dev = {}
        self.jax_dev = {}
        self.torch_cuda_ready_at = None
        self.jax_backend_ready_at = None
        self.series: List[Tuple[float, Optional[int], Optional[int]]] = []
        self.xla_env_at_start = xla_env()
        self.torch_env_at_start = torch_env()
        self.instrument = instrument()
        # Env snapshot taken when a backend first becomes ready.
        self.xla_env_ready = None
        self.torch_env_ready = None
        self.env_ready_at = None
        self.t_first_sample = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._last_write = 0.0

    def _snapshot_env_at_ready(self, now: float) -> None:
        if self.env_ready_at is None:
            self.xla_env_ready = xla_env()
            self.torch_env_ready = torch_env()
            self.env_ready_at = now

    def tick(self) -> None:
        now = time.time()
        t_alloc = j_in_use = None
        try:
            t = _torch_cuda_ready()
            if t is not None:
                # Write soon after a backend appears so short-lived workers leave a record.
                if self.torch_cuda_ready_at is None:
                    self.torch_cuda_ready_at = now
                    self._last_write = 0.0
                self._snapshot_env_at_ready(now)
                for i in range(t.cuda.device_count()):
                    k = f"cuda:{i}"
                    d = self.torch_dev.setdefault(
                        k,
                        {
                            "device": k,
                            "kind": "torch",
                            "name": None,
                            "max_allocated_bytes": 0,
                            "max_reserved_bytes": 0,
                            "samples": 0,
                        },
                    )
                    if d["name"] is None:
                        try:
                            d["name"] = t.cuda.get_device_name(i)
                        except Exception:
                            d["name"] = "?"
                    a = int(t.cuda.max_memory_allocated(i))
                    r = int(t.cuda.max_memory_reserved(i))
                    d["max_allocated_bytes"] = max(d["max_allocated_bytes"], a)
                    d["max_reserved_bytes"] = max(d["max_reserved_bytes"], r)
                    d["samples"] += 1
                    t_alloc = a if t_alloc is None else max(t_alloc, a)
            if "jax" in sys.modules and _jax_backend_ready():
                if self.jax_backend_ready_at is None:
                    self.jax_backend_ready_at = now
                    self._last_write = 0.0
                self._snapshot_env_at_ready(now)
                jax = sys.modules["jax"]
                for dev in jax.local_devices():
                    st = dev.memory_stats() or {}
                    k = str(dev)
                    d = self.jax_dev.setdefault(
                        k,
                        {
                            "device": k,
                            "kind": "jax",
                            "name": getattr(dev, "device_kind", None),
                            "peak_bytes_in_use": 0,
                            "bytes_in_use_max": 0,
                            "bytes_limit": None,
                            "samples": 0,
                        },
                    )
                    d["peak_bytes_in_use"] = max(d["peak_bytes_in_use"], int(st.get("peak_bytes_in_use") or 0))
                    b = int(st.get("bytes_in_use") or 0)
                    d["bytes_in_use_max"] = max(d["bytes_in_use_max"], b)
                    if st.get("bytes_limit") is not None:
                        d["bytes_limit"] = int(st["bytes_limit"])
                    d["samples"] += 1
                    j_in_use = b if j_in_use is None else max(j_in_use, b)
        except Exception as e:  # Never raise into the host process.
            self.n_errors += 1
            self.error = repr(e)[:400]
        with self._lock:
            self.samples += 1
            self.t1 = now
            if self.t_first_sample is None:
                self.t_first_sample = now
            if self.series_n > 0:
                self.series.append((round(now, 3), j_in_use, t_alloc))
                if len(self.series) > self.series_n:
                    del self.series[: len(self.series) - self.series_n]

    def _loop(self) -> None:
        period = 1.0 / self.hz
        while not self._stop.wait(period):
            self.tick()
            if time.time() - self._last_write >= self.flush_s:
                try:
                    self.write()
                except Exception as e:  # A failed periodic write is recorded and sampling continues.
                    self.n_errors += 1
                    self.error = f"write: {e!r}"[:400]
                    self._last_write = time.time()

    def record(self) -> dict:
        with self._lock:
            tdev = [dict(d) for d in self.torch_dev.values()]
            jdev = [dict(d) for d in self.jax_dev.values()]
            t1, samples, t_first = self.t1, self.samples, self.t_first_sample
        t_alloc = max((d["max_allocated_bytes"] for d in tdev), default=None)
        t_res = max((d["max_reserved_bytes"] for d in tdev), default=None)
        j_peak = max((d["peak_bytes_in_use"] for d in jdev), default=None)
        j_use = max((d["bytes_in_use_max"] for d in jdev), default=None)
        j_lim = max((d["bytes_limit"] for d in jdev if d["bytes_limit"] is not None), default=None)
        cands = [(t_alloc, "torch_max_allocated", tdev), (j_peak, "jax_peak_bytes_in_use", jdev)]
        best = max((c for c in cands if c[0] is not None), key=lambda c: c[0], default=None)
        if best is None:
            device = device_name = kind = None
            peak = None
        else:
            peak, kind, devs = best
            key = "max_allocated_bytes" if kind == "torch_max_allocated" else "peak_bytes_in_use"
            top = max(devs, key=lambda d: d[key])
            device, device_name = top["device"], top["name"]
        env_ready = self.xla_env_ready is not None
        xenv = self.xla_env_ready if env_ready else self.xla_env_at_start
        tenv = self.torch_env_ready if env_ready else self.torch_env_at_start
        span = (t1 - t_first) if (t_first is not None and samples > 1) else None
        return {
            "schema": SCHEMA,
            "device": device,
            "device_name": device_name,
            "peak_alloc_gb": _gb(peak),
            "peak_alloc_kind": kind,
            "torch_max_allocated_gb": _gb(t_alloc),
            "torch_max_allocated_bytes": t_alloc,
            "torch_max_reserved_gb": _gb(t_res),
            "torch_max_reserved_bytes": t_res,
            "jax_peak_bytes_in_use_gb": _gb(j_peak),
            "jax_peak_bytes_in_use": j_peak,
            "jax_bytes_in_use_max_gb": _gb(j_use),
            "jax_bytes_in_use_max": j_use,
            "jax_bytes_limit_gb": _gb(j_lim),
            "jax_bytes_limit": j_lim,
            "xla_env": dict(xenv),
            "xla_effective": xla_effective(xenv, jax_backend=self.jax_backend_ready_at is not None),
            "torch_env": dict(tenv),
            "xla_env_at_start": dict(self.xla_env_at_start),
            "torch_env_at_start": dict(self.torch_env_at_start),
            "env_source": "backend_ready" if env_ready else "start",
            "env_ready_at": self.env_ready_at,
            "env_changed_before_backend": (
                env_ready and (xenv != self.xla_env_at_start or tenv != self.torch_env_at_start)
            ),
            "window": [round(self.t0, 3), round(t1, 3)],
            "devices": tdev + jdev,
            "samples": samples,
            "hz": self.hz,
            "hz_effective": (round((samples - 1) / span, 3) if span and span > 0 else None),
            "loader": self.loader,
            "backend": {
                "torch_loaded": "torch" in sys.modules,
                "torch_cuda_ready_at": self.torch_cuda_ready_at,
                "jax_loaded": "jax" in sys.modules,
                "jax_backend_ready_at": self.jax_backend_ready_at,
            },
            "pid": os.getpid(),
            "argv": [a[:160] for a in sys.argv[:12]],
            "executable": sys.executable,
            "prefix": sys.prefix,
            "forked_from": self.forked_from,
            "instrument": dict(self.instrument),
            "error": self.error,
            "n_errors": self.n_errors,
            "stopped": self.stopped,
        }

    def write(self) -> str:
        self._last_write = time.time()
        _write_atomic(self.path, self.record())
        if self.series_n > 0:
            with self._lock:
                rows = list(self.series)
            stem, _ = os.path.splitext(self.path)
            tmp = f"{stem}.samples.csv.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("epoch,jax_bytes_in_use,torch_allocated_bytes\n")
                for t, j, a in rows:
                    fh.write(f"{t:.3f},{'' if j is None else j},{'' if a is None else a}\n")
            os.replace(tmp, f"{stem}.samples.csv")
        return self.path

    def start(self) -> "Probe":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="opt_core.mem.peak", daemon=True)
            self._thread.start()
        return self

    def stop(self, final_tick: bool = True) -> dict:
        """Stop sampling, take a final sample if `final_tick`, then write and return the record."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, 3.0 / self.hz))
        if final_tick:
            self.tick()
        self.stopped = True
        self.write()
        return self.record()


_PROBE: Optional[Probe] = None


def start(
    path: Optional[str] = None,
    *,
    hz: Optional[float] = None,
    flush_s: Optional[float] = None,
    per_process: Optional[bool] = None,
    series: Optional[int] = None,
    xla_env_expected: Optional[Mapping[str, str]] = None,
    loader: str = "api",
) -> Probe:
    """Start this process's probe, or return the existing one.

    `path` defaults to OPT_PEAK_MEM_PATH. `xla_env_expected` is checked, not applied, and a mismatch
    raises PeakRefusal.
    """
    global _PROBE
    if _PROBE is not None:
        return _PROBE
    if xla_env_expected:
        conflicts = check_xla_env(xla_env_expected)
        if conflicts:
            raise PeakRefusal("allocator environment does not match the expected values: " + "; ".join(conflicts))
    env_path = os.environ.get(ENV_PATH)
    if path is None and not env_path:
        raise PeakRefusal(f"no output path: pass `path` or set {ENV_PATH}")
    out = path or env_path
    if per_process is None:
        pp = os.environ.get(ENV_PER_PROCESS)
        per_process = (pp not in ("0", "false", "no", "")) if pp is not None else (path is None)
    stem = out
    if per_process:
        out = per_process_path(out)
    hz = float(os.environ.get(ENV_HZ, HZ_FLOOR)) if hz is None else hz
    flush_s = float(os.environ.get(ENV_FLUSH, 5.0)) if flush_s is None else flush_s
    series = int(os.environ.get(ENV_SERIES, 0) or 0) if series is None else series
    _PROBE = Probe(out, hz=hz, flush_s=flush_s, series=series, loader=loader)
    _PROBE.stem_path = stem if per_process else None
    _PROBE.write()  # Write at once so an aborted process still leaves a record.
    atexit.register(_at_exit)
    _register_at_fork()
    return _PROBE.start()


def boot(loader: str) -> Optional[Probe]:
    """Start the probe if OPT_PEAK_MEM_PATH is set, without raising.

    Skip it if peak.sha256 exists and doesn't match this file.
    """
    try:
        if not os.environ.get(ENV_PATH):
            return None
        sha_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "peak.sha256")
        if os.path.exists(sha_file):
            want = open(sha_file, encoding="utf-8").read().split()[0]
            got = instrument()["sha256"]
            if want != got:
                sys.stderr.write(
                    f"[peak] Checksum of {__file__} ({got}) does not match peak.sha256 ({want}). Falling back to "
                    "running without a memory record.\n"
                )
                return None
        return start(loader=loader)
    except Exception as e:
        try:
            sys.stderr.write(
                f"[peak] Failed to start memory sampling: {e!r}. Falling back to running without a memory record.\n"
            )
        except Exception:
            pass
        return None


def probe() -> Optional[Probe]:
    return _PROBE


def stop() -> Optional[dict]:
    """Stop this process's probe and return its record, or None if no probe was started."""
    return None if _PROBE is None else (_PROBE.record() if _PROBE.stopped else _PROBE.stop())


def _at_exit() -> None:
    try:
        if _PROBE is not None and not _PROBE.stopped:
            _PROBE.stop(final_tick=True)
    except Exception as e:
        try:
            sys.stderr.write(
                f"[peak] Failed to write {getattr(_PROBE, 'path', '?')} at exit in pid {os.getpid()}: {e!r}. "
                "Falling back to the last periodically saved record.\n"
            )
        except Exception:
            pass


_FORK_HOOKED = False


def _after_fork_in_child() -> None:
    """Restart sampling in a forked child, which writes its own record.

    Children that exit through os._exit() skip atexit, so they miss the final write.
    """
    global _PROBE
    try:
        p = _PROBE
        if p is None or p.stopped:
            return
        base = p.stem_path if p.stem_path else os.path.splitext(p.path)[0] + ".fork.json"
        q = Probe(per_process_path(base), hz=p.hz, flush_s=p.flush_s, series=p.series_n, loader=p.loader)
        q.stem_path = base
        q.forked_from = os.getppid()
        q.xla_env_at_start = dict(p.xla_env_at_start)
        q.torch_env_at_start = dict(p.torch_env_at_start)
        _PROBE = q
        q.write()
        q.start()
    except Exception as e:
        try:
            sys.stderr.write(
                f"[peak] Failed to restart memory sampling in forked pid {os.getpid()} (parent {os.getppid()}): "
                f"{e!r}. Falling back to running this child process without a memory record.\n"
            )
        except Exception:
            pass


def _register_at_fork() -> None:
    global _FORK_HOOKED
    if not _FORK_HOOKED and hasattr(os, "register_at_fork"):
        try:
            os.register_at_fork(after_in_child=_after_fork_in_child)
            _FORK_HOOKED = True
        except Exception as e:
            try:
                sys.stderr.write(
                    f"[peak] os.register_at_fork failed: {e!r}. Falling back to running forked children of pid "
                    f"{os.getpid()} without a memory record.\n"
                )
            except Exception:
                pass


def read(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def reduce(records: Sequence[Mapping]) -> dict:
    """Combine per-process records into one record.

    Each peak is the maximum over all records. Differing XLA envs are listed in `xla_env_conflict`.
    """
    recs = [dict(r) for r in records]
    if not recs:
        raise PeakRefusal("no probe records to reduce")

    def mx(key):
        v = [r.get(key) for r in recs if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
        return max(v) if v else None

    t0 = min(r["window"][0] for r in recs)
    t1 = max(r["window"][1] for r in recs)
    brecs = [
        r
        for r in recs
        if (r.get("backend") or {}).get("torch_cuda_ready_at") is not None
        or (r.get("backend") or {}).get("jax_backend_ready_at") is not None
    ]
    t_alloc, t_res, j_peak, j_use, j_lim = (
        mx(k)
        for k in (
            "torch_max_allocated_bytes",
            "torch_max_reserved_bytes",
            "jax_peak_bytes_in_use",
            "jax_bytes_in_use_max",
            "jax_bytes_limit",
        )
    )
    cands = [(t_alloc, "torch_max_allocated"), (j_peak, "jax_peak_bytes_in_use")]
    best = max((c for c in cands if c[0] is not None), key=lambda c: c[0], default=(None, None))
    key = {"torch_max_allocated": "torch_max_allocated_bytes", "jax_peak_bytes_in_use": "jax_peak_bytes_in_use"}.get(
        best[1]
    )
    top = max(recs, key=lambda r: r.get(key) or 0) if key else recs[0]
    # Processes that created a JAX backend.
    jrecs = [
        r
        for r in recs
        if isinstance(r.get("jax_peak_bytes_in_use"), int) or (r.get("backend") or {}).get("jax_backend_ready_at")
    ]
    # XLA fields come from the record with the JAX peak.
    jtop = max(jrecs, key=lambda r: r.get("jax_peak_bytes_in_use") or 0) if jrecs else None
    envs = [json.dumps(r.get("xla_env") or {}, sort_keys=True) for r in recs]
    devices = [dict(d, pid=r.get("pid")) for r in recs for d in (r.get("devices") or [])]
    return {
        "schema": SCHEMA,
        "device": top.get("device"),
        "device_name": top.get("device_name"),
        "peak_alloc_gb": _gb(best[0]),
        "peak_alloc_kind": best[1],
        "torch_max_allocated_gb": _gb(t_alloc),
        "torch_max_allocated_bytes": t_alloc,
        "torch_max_reserved_gb": _gb(t_res),
        "torch_max_reserved_bytes": t_res,
        "jax_peak_bytes_in_use_gb": _gb(j_peak),
        "jax_peak_bytes_in_use": j_peak,
        "jax_bytes_in_use_max_gb": _gb(j_use),
        "jax_bytes_in_use_max": j_use,
        "jax_bytes_limit_gb": _gb(j_lim),
        "jax_bytes_limit": j_lim,
        "xla_env": dict((jtop or top).get("xla_env") or {}),
        "xla_effective": xla_effective((jtop or {}).get("xla_env") or {}, jax_backend=jtop is not None),
        "xla_env_conflict": sorted(set(envs)) if len(set(envs)) > 1 else None,
        "jax_records": len(jrecs),
        "torch_env": dict(top.get("torch_env") or {}),
        "window": [t0, t1],
        "devices": devices,
        "samples": sum(int(r.get("samples") or 0) for r in recs),
        "hz": min((r.get("hz") for r in recs if r.get("hz")), default=None),
        "records": len(recs),
        "pids": [r.get("pid") for r in recs],
        "instrument": top.get("instrument"),
        "instruments": sorted({(r.get("instrument") or {}).get("sha256") or "?" for r in recs}),
        "loaders": sorted({r.get("loader") or "?" for r in recs}),
        "env_source": top.get("env_source"),
        "env_changed_before_backend": top.get("env_changed_before_backend"),
        "hz_effective": min((r.get("hz_effective") for r in recs if r.get("hz_effective")), default=None),
        "errors": [r.get("error") for r in recs if r.get("error")],
        "n_errors": sum(int(r.get("n_errors") or 0) for r in recs),
        "backend_records": len(brecs),
        "executables": sorted({r.get("executable") or "?" for r in recs}),
        "error": (
            None
            if brecs
            else "no recorded process loaded torch or jax. The probe ran in "
            + ", ".join(sorted({os.path.basename((r.get("argv") or ["?"])[0]) for r in recs}))[:200]
            + " under "
            + ", ".join(sorted({r.get("executable") or "?" for r in recs}))[:200]
            + " (the model process ran without a loader). Install the .pth loader into the model's interpreter "
            "with `peak.py install <hook> <model python>`, or put the hook directory on its PYTHONPATH for "
            "the sitecustomize loader"
        ),
        "unstopped": [
            r.get("pid") if r.get("pid") is not None else (r.get("file") or "?") for r in recs if not r.get("stopped")
        ],
    }


def per_process_files(out_dir: str, stem: str = "peak_mem") -> List[str]:
    """List the per-process record files in `out_dir`, excluding the combined record."""
    return sorted(
        f
        for f in os.listdir(out_dir)
        if f.startswith(stem + ".")
        and f.endswith(".json")
        and f != stem + ".json"
        and ".samples" not in f
        and ".records" not in f
    )


def reduce_dir(out_dir: str, *, out: Optional[str] = None, stem: str = "peak_mem") -> Tuple[str, dict]:
    """Reduce the per-process records in `out_dir` into one combined record and write it."""
    files = per_process_files(out_dir, stem)
    if not files:
        raise PeakRefusal(f"{out_dir}: no {stem}.<pid>-<start>.json files found")
    recs, unreadable, malformed = [], [], []
    for f in files:
        try:
            r = read(os.path.join(out_dir, f))
        except (OSError, ValueError) as e:
            unreadable.append({"file": f, "error": repr(e)[:200]})
            continue
        w = r.get("window") if isinstance(r, dict) else None
        if not (isinstance(w, (list, tuple)) and len(w) == 2 and all(isinstance(x, (int, float)) for x in w)):
            malformed.append({"file": f, "error": "no numeric window [t0, t1]"})
            continue
        recs.append(dict(r, file=f))
    if not recs:
        raise PeakRefusal(
            f"{out_dir}: found {len(files)} {stem}.<pid>-<start>.json files, but none could be read: "
            + "; ".join(f"{u['file']}: {u['error']}" for u in unreadable + malformed)[:600]
        )
    doc = reduce(recs)
    doc["files"] = files
    doc["unreadable"] = unreadable
    doc["malformed"] = malformed
    return _write_atomic(out or os.path.join(out_dir, stem + ".json"), doc), doc


def write_hook(hook_dir: str) -> dict:
    """Write this file, its SHA-256, sitecustomize.py and peakhook.pth into `hook_dir`."""
    os.makedirs(hook_dir, exist_ok=True)
    src = os.path.abspath(__file__)
    dst = os.path.join(hook_dir, "peak.py")
    shutil.copyfile(src, dst)
    ins = instrument()
    with open(os.path.join(hook_dir, "peak.sha256"), "w", encoding="utf-8") as fh:
        fh.write(f"{ins['sha256']}  peak.py\n")
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w", encoding="utf-8") as fh:
        fh.write(SITECUSTOMIZE)
    with open(os.path.join(hook_dir, PTH_NAME), "w", encoding="utf-8") as fh:
        fh.write(PTH)
    return {
        "dir": hook_dir,
        "peak_py": dst,
        "sha256": ins["sha256"],
        "sitecustomize": os.path.join(hook_dir, "sitecustomize.py"),
        "pth": os.path.join(hook_dir, PTH_NAME),
    }


def install_pth(hook_dir: str, pythons: Sequence[str], prove: bool = True) -> List[dict]:
    """Copy the .pth loader into each interpreter's site-packages and optionally test it.

    A .pth runs only in the interpreter whose site-packages holds it. The hook dir must also be last
    on that process's PYTHONPATH.
    """
    out = []
    pth_src = os.path.join(hook_dir, PTH_NAME)
    for py in pythons:
        e = {
            "python": py,
            "purelib": None,
            "pth": None,
            "proved": None,
            "executable": None,
            "loader": None,
            "error": None,
        }
        try:
            r = subprocess.run(
                [py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if r.returncode != 0:
                e["error"] = f"failed to query purelib (exit code {r.returncode}): {r.stderr.strip()[:200]}"
                out.append(e)
                continue
            e["purelib"] = r.stdout.strip()
            e["pth"] = os.path.join(e["purelib"], PTH_NAME)
            shutil.copyfile(pth_src, e["pth"])
            if prove:
                with tempfile.TemporaryDirectory() as td:
                    env = dict(os.environ)
                    env["PYTHONPATH"] = (
                        env["PYTHONPATH"] + os.pathsep if env.get("PYTHONPATH") else ""
                    ) + os.path.abspath(hook_dir)
                    env[ENV_PATH] = os.path.join(td, "peak_mem.json")
                    env[ENV_PER_PROCESS] = "1"
                    r2 = subprocess.run(
                        [py, "-c", "import sys, time; time.sleep(0.1); print(sys.executable)"],
                        capture_output=True,
                        text=True,
                        timeout=120,
                        env=env,
                    )
                    recs = [read(os.path.join(td, f)) for f in per_process_files(td)]
                    e["proved"] = bool(recs) and r2.returncode == 0
                    if recs:
                        e["executable"] = recs[0].get("executable")
                        e["loader"] = recs[0].get("loader")
                    else:
                        e["error"] = (
                            f"the loader wrote no record under {py} (exit code {r2.returncode}, stderr: "
                            f"{r2.stderr.strip()[-200:]})"
                        )
        except Exception as ex:
            e["error"] = repr(ex)[:300]
        out.append(e)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="opt_core.mem.peak", description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="verb", required=True)
    r = sub.add_parser("reduce", help="Combine the per-process records of a run into peak_mem.json.")
    r.add_argument("out_dir")
    r.add_argument("--out", default=None)
    h = sub.add_parser(
        "hook",
        help=(
            "Write a copy of peak.py, its checksum and its two loaders (sitecustomize.py and "
            "peakhook.pth) into a directory."
        ),
    )
    h.add_argument("hook_dir")
    i = sub.add_parser(
        "install",
        help=(
            "Copy <hook_dir>/peakhook.pth into the site-packages of each given Python interpreter and check "
            "that the loader runs there."
        ),
    )
    i.add_argument("hook_dir")
    i.add_argument("pythons", nargs="+")
    i.add_argument("--no-prove", action="store_true", help="Copy the loader without checking that it runs.")
    a = ap.parse_args(argv)
    if a.verb == "reduce":
        try:
            p, doc = reduce_dir(a.out_dir, out=a.out)
        except PeakRefusal as e:
            sys.stderr.write(f"[peak] ERROR: {e}\n")
            return 2
        sys.stdout.write(
            f"[peak] {p}: peak_alloc_gb={doc['peak_alloc_gb']} ({doc['peak_alloc_kind']}) "
            f"records={doc['records']} window={doc['window']}"
            + (f" unreadable={[u['file'] for u in doc['unreadable']]}" if doc.get("unreadable") else "")
            + (f" malformed={[m['file'] for m in doc['malformed']]}" if doc.get("malformed") else "")
            + "\n"
        )
        if doc.get("error"):  # No recorded process initialized torch CUDA or JAX. The combined record is still written.
            sys.stderr.write(f"[peak] ERROR: {p}: {doc['error']}\n")
            return 3
        return 0
    if a.verb == "hook":
        d = write_hook(a.hook_dir)
        sys.stdout.write(f"[peak] hook {d['dir']}: peak.py sha256 {d['sha256']}\n")
        return 0
    if a.verb == "install":
        rows = install_pth(a.hook_dir, a.pythons, prove=not a.no_prove)
        bad = 0
        for e in rows:
            ok = e["error"] is None and (e["proved"] is not False)
            bad += 0 if ok else 1
            sys.stdout.write(
                f"[peak] install {e['python']}: pth={e['pth']} proved={e['proved']} loader={e['loader']} "
                f"executable={e['executable']}" + (f" ERROR: {e['error']}" if e["error"] else "") + "\n"
            )
        return 0 if not bad else 3


if __name__ == "__main__":
    sys.exit(main())
