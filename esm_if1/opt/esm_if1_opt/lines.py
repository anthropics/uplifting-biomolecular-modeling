"""Timing, memory and version log lines for ESM-IF1 runs.

Lines go to stderr with an `[esm_if1-opt]` prefix.

Do not import opt_core or sibling modules here. The `--mode off` child process uses this module and
must not load optimization code.
"""

import contextlib
import functools
import hashlib
import json
import os
import sys
import time

TAG = "esm_if1-opt"
PREFIX = "[" + TAG + "]"
ROUTES = ("stock", "kit")  # Upstream code (`off`) or the batched driver (`fast`).
UNITS = ("batch",)
TIMING_ENV = "ESM_IF1_TIMING_JSONL"
# Upstream facebookresearch/esm commit, kept equal to `stack.UPSTREAM_COMMIT`.
UPSTREAM_COMMIT = "2b369911bb5b4b0dda914521b9475cad1656b2ac"

PREPASS_FMT = PREFIX + " PREPASS route=%s pid=%d t_start=%.3f t_end=%.3f wall_s=%.3f n=%d"
OUTPUTS_WRITTEN_FMT = PREFIX + " OUTPUTS_WRITTEN route=%s pid=%d t=%.3f n_files=%d n_records=%d"
STARTUP_FMT = PREFIX + " STARTUP route=%s pid=%d done_ts=%.3f load_s=%.3f esm=%s torch=%s device=%s"
CALL_FMT = PREFIX + " CALL route=%s pid=%d name=%s i=%d t_start=%.3f t_end=%.3f wall_s=%.3f"
ITEM_FMT = (
    PREFIX
    + " ITEM route=%s pid=%d unit=%s name=%s n_backbones=%d n_seq=%d length=%d t_start=%.3f t_end=%.3f wall_s=%.3f"
    " model_s=%.3f call_s=%s alloc_gib=%.3f reserved_gib=%.3f"
)
PEAK_FMT = PREFIX + " PEAK route=%s pid=%d item=%s alloc_gib=%.3f reserved_gib=%.3f device=%s"
KERNELS_FMT = (
    PREFIX + " KERNELS route=%s pid=%d esm=%s esm_tree=%s upstream=%s torch=%s cuda=%s cudnn=%s python=%s pyg=%s "
    "torch_scatter=%s device=%s cc=%s batch=%d tf32_matmul=%s inference_mode=%s verdict=report"
)


def _torch():
    """Return torch if already imported, else None."""
    return sys.modules.get("torch")


def cuda_sync():
    t = _torch()
    if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
        t.cuda.synchronize()


def mem_gib():
    """Return peak (allocated, reserved) GiB on the current device."""
    t = _torch()
    if t is None or not t.cuda.is_available() or not t.cuda.is_initialized():
        return 0.0, 0.0
    return t.cuda.max_memory_allocated() / 2**30, t.cuda.max_memory_reserved() / 2**30


def device_label():
    """Return device 0's name with spaces as underscores, or `none`."""
    t = _torch()
    if t is None or not t.cuda.is_available():
        return "none"
    return "_".join(str(t.cuda.get_device_name(0)).split()) or "none"


def device_cc():
    """Return device 0's compute capability as `smNN`, or `none`."""
    t = _torch()
    if t is None or not t.cuda.is_available():
        return "none"
    major, minor = t.cuda.get_device_capability(0)
    return "sm%d%d" % (major, minor)


def tree_digest(pkg_dir):
    """Return (sha256 hex, n_files) over a package's .py sources."""
    entries = []
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 20), b""):
                        h.update(b)
                entries.append((os.path.relpath(p, pkg_dir).replace(os.sep, "/"), h.hexdigest()))
    entries.sort()
    top = hashlib.sha256()
    for rel, digest in entries:
        top.update(rel.encode() + b"\0" + digest.encode() + b"\n")
    return top.hexdigest(), len(entries)


def esm_facts():
    """Return the version and source hash of the imported esm package."""
    esm = sys.modules.get("esm")
    if esm is None or not getattr(esm, "__file__", None):
        return {"esm": "none", "esm_dir": None, "esm_tree": "none", "esm_tree_files": 0}
    d = os.path.dirname(os.path.abspath(esm.__file__))
    version = getattr(sys.modules.get("esm.version"), "version", None) or getattr(esm, "__version__", "unknown")
    digest, n = tree_digest(d)
    return {"esm": str(version), "esm_dir": d, "esm_tree": digest, "esm_tree_files": n}


def _dist_version(name):
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "absent"


def _cudnn_version(torch):
    try:
        return str(torch.backends.cudnn.version())
    except RuntimeError:  # Torch rejects the installed cuDNN, which ESM-IF1 does not use.
        return "incompatible"


def scatter_label():
    try:
        import importlib

        m = importlib.import_module("torch_scatter")
        return "importable@" + str(getattr(m, "__version__", _dist_version("torch_scatter")))
    except Exception:
        return "absent"


def emit(text, always=False):
    """Print `text` to stderr if `always` or MODEL_OPT_VERBOSE=1."""
    if always or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(text + "\n")
        sys.stderr.flush()
    return text


@functools.cache
def warn_once(text):
    # The log's disk may be full. Bypass sys.stderr, where a failed write would change the exit code.
    with contextlib.suppress(OSError):
        os.write(2, os.fsencode(f"{PREFIX} WARNING: {text}\n"))


def _record(kind, fields):
    path = os.environ.get(TIMING_ENV)
    if not path:
        return
    rec = dict(kind=kind, **fields)
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    except OSError as error:  # Writing may fail if another user's run has replaced the file.
        warn_once(f"could not write to the timing log ({error})")


class Clocks:
    """Per-process timing state behind the log lines."""

    def __init__(self, route):
        if route not in ROUTES:
            raise ValueError("route %r is not one of %s" % (route, ROUTES))
        self.route = route
        self.pid = os.getpid()
        self.load_t0 = None
        self.unit_t_start = None
        self.model_s = 0.0
        self._m0 = None
        self._m0_wall = None
        self.n_calls = 0
        self.call_s = []
        self.length = 0
        self.name = None
        self.prepass_t0 = None
        self.reduced = []

    def prepass_begin(self):
        self.prepass_t0 = time.time()

    def prepass_done(self, n):
        """Print the PREPASS line for `n` parsed structures."""
        t_end = time.time()
        t_start = self.prepass_t0 if self.prepass_t0 is not None else t_end
        _record(
            "PREPASS",
            dict(
                route=self.route,
                pid=self.pid,
                t_start=round(t_start, 3),
                t_end=round(t_end, 3),
                wall_s=round(t_end - t_start, 3),
                n=int(n),
            ),
        )
        self.prepass_t0 = None
        return emit(PREPASS_FMT % (self.route, self.pid, t_start, t_end, t_end - t_start, int(n)))

    def load_begin(self):
        self.load_t0 = time.time()

    def load_done(self, device):
        now = time.time()
        load_s = now - self.load_t0 if self.load_t0 is not None else 0.0
        t = _torch()
        f = esm_facts()
        fields = dict(
            route=self.route,
            pid=self.pid,
            done_ts=round(now, 3),
            load_s=round(load_s, 3),
            esm=f["esm"],
            torch=(t.__version__ if t is not None else "none"),
            device=device,
        )
        _record("STARTUP", fields)
        # Always printed on CPU so CPU-only runs are noticed.
        return emit(
            STARTUP_FMT % (self.route, self.pid, now, load_s, fields["esm"], fields["torch"], device),
            always=device == "cpu",
        )

    def begin_unit(self, name, length):
        """Reset the timers for a new batch."""
        self.name, self.length, self.model_s, self._m0, self.n_calls, self.call_s = (
            str(name).replace(" ", "_"),
            int(length),
            0.0,
            None,
            0,
            [],
        )
        self.unit_t_start = None

    def model_begin(self):
        """Synchronize CUDA, then start timing a model call."""
        cuda_sync()
        self._m0, self._m0_wall = time.perf_counter(), time.time()
        if self.unit_t_start is None:
            self.unit_t_start = self._m0_wall

    def model_end(self):
        """Stop timing the model call and print its CALL line."""
        cuda_sync()
        if self._m0 is not None:
            span = time.perf_counter() - self._m0
            self.model_s += span
            self.call_s.append(span)
            t_end = time.time()
            self.n_calls += 1
            fields = dict(
                route=self.route,
                pid=self.pid,
                name=str(self.name),
                i=self.n_calls,
                t_start=round(self._m0_wall, 3),
                t_end=round(t_end, 3),
                wall_s=round(t_end - self._m0_wall, 3),
            )
            _record("CALL", fields)
            emit(
                CALL_FMT
                % (self.route, self.pid, str(self.name), self.n_calls, self._m0_wall, t_end, t_end - self._m0_wall)
            )
            self._m0 = self._m0_wall = None

    def item_done(self, unit, n_backbones, n_seq, name=None):
        """Print the ITEM line for the finished batch."""
        if unit not in UNITS:
            raise ValueError("unit %r is not one of %s" % (unit, UNITS))
        t_end = time.time()
        t_start = self.unit_t_start if self.unit_t_start is not None else t_end
        alloc, reserved = mem_gib()
        nm = str(name if name is not None else self.name).replace(" ", "_")
        call_s = ",".join("%.3f" % c for c in self.call_s) or "none"
        fields = dict(
            route=self.route,
            pid=self.pid,
            unit=unit,
            name=nm,
            n_backbones=int(n_backbones),
            n_seq=int(n_seq),
            length=int(self.length),
            t_start=round(t_start, 3),
            t_end=round(t_end, 3),
            wall_s=round(t_end - t_start, 3),
            model_s=round(self.model_s, 3),
            call_s=[round(c, 3) for c in self.call_s],
            alloc_gib=round(alloc, 3),
            reserved_gib=round(reserved, 3),
        )
        _record("ITEM", fields)
        line = emit(
            ITEM_FMT
            % (
                self.route, self.pid, unit, nm, int(n_backbones), int(n_seq), int(self.length), t_start, t_end,
                t_end - t_start, self.model_s, call_s, alloc, reserved,
            ),
            always=True,
        )
        self.unit_t_start, self.model_s, self._m0, self.n_calls, self.call_s = None, 0.0, None, 0, []
        return line

    def batch_reduced(self, batch):
        """Record a smaller batch size, with the command's process ID, since concurrent runs can share the file."""
        self.reduced.append(batch)
        _record("REDUCED", dict(route=self.route, pid=self.pid, parent=os.getppid(), batch=batch))

    def outputs_written(self, n_files, n_records):
        """Print the OUTPUTS_WRITTEN line after the last FASTA is closed."""
        t = time.time()
        _record(
            "OUTPUTS_WRITTEN",
            dict(route=self.route, pid=self.pid, t=round(t, 3), n_files=int(n_files), n_records=int(n_records)),
        )
        return emit(OUTPUTS_WRITTEN_FMT % (self.route, self.pid, t, int(n_files), int(n_records)))

    def finish(self, batch, inference_mode):
        """Print the final PEAK and KERNELS lines."""
        alloc, reserved = mem_gib()
        dev = device_label()
        item = "pass"
        _record(
            "PEAK",
            dict(
                route=self.route,
                pid=self.pid,
                item=item,
                alloc_gib=round(alloc, 3),
                reserved_gib=round(reserved, 3),
                device=dev,
            ),
        )
        emit(PEAK_FMT % (self.route, self.pid, item, alloc, reserved, dev))
        t = _torch()
        f = esm_facts()
        fields = dict(
            route=self.route,
            pid=self.pid,
            esm=f["esm"],
            esm_tree=(f["esm_tree"][:16] if f["esm_tree"] != "none" else "none"),
            esm_tree_sha256=f["esm_tree"],
            esm_tree_files=f["esm_tree_files"],
            esm_dir=f["esm_dir"],
            upstream=UPSTREAM_COMMIT[:8],
            torch=(t.__version__ if t is not None else "none"),
            cuda=(str(t.version.cuda) if t is not None else "none"),
            cudnn=(_cudnn_version(t) if t is not None else "none"),
            python=sys.version.split()[0],
            pyg=_dist_version("torch_geometric"),
            torch_scatter=scatter_label(),
            device=dev,
            cc=device_cc(),
            batch=int(batch),
            tf32_matmul=(bool(t.backends.cuda.matmul.allow_tf32) if t is not None else False),
            inference_mode=bool(inference_mode),
        )
        if self.reduced:
            fields["reduced_to"] = min(self.reduced)
        _record("KERNELS", fields)
        return emit(
            KERNELS_FMT
            % (
                self.route, self.pid, fields["esm"], fields["esm_tree"], fields["upstream"], fields["torch"],
                fields["cuda"], fields["cudnn"], fields["python"], fields["pyg"], fields["torch_scatter"], dev,
                fields["cc"], int(batch), fields["tf32_matmul"], fields["inference_mode"],
            )
            + (f" reduced_to={min(self.reduced)}" if self.reduced else "")
        )
