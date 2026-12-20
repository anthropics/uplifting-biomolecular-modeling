"""Launch a multi-GPU `big` run as one `pred` process per GPU in an NCCL group."""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

from . import modes

NGPU_MISMATCH = "n_gpu_mismatch"  # Reason used when fewer ranks than requested joined the group.
MSA_CACHE_DIR = "msas"
RANK_DIR = "_tp"  # Output subfolder for all rank logs and for outputs of ranks > 0.
PINNED_YAML = "tp_predict.yml"
# (max polymer residues, chunk) for an 80 GB GPU.
CHUNK_PLAN: Tuple[Tuple[int, int], ...] = ((2500, 128), (4000, 64), (6500, 32), (10**9, 16))
from .tp_rowpair import floor as FLOOR
from .tp_rowpair import FEATS_TAG, FEATS_IDENTICAL

CHUNK_FLOOR = FLOOR.BLOCK_UNIT
ENV_CHUNK = "OF3TP_CHUNK"
MODE_S, BACKEND = "S", "nccl"
TUNER_OFF_PATHS = (
    ("template", "template_pair_stack"),
    ("msa", "msa_module"),
    ("pairformer",),
    ("diffusion_module", "diffusion_conditioning"),
    ("heads", "pairformer_embedding", "pairformer"),
)
# Host offload of these trunk modules does not apply under row sharding.
OFFLOAD_OFF = ("msa_module", "template_module")
KERNEL_FLAGS_OFF = (
    "use_triton_triangle_kernels",
    "use_deepspeed_evo_attention",
    "use_cueq_triangle_kernels",
    "use_lma",
)
TRIMUL_TAG = "[tp_rowpair] TRIMUL "
TRIATT_TAG = "[tp_rowpair] TRIATT "
# Expected reasons for a kernel to fall back to PyTorch.
KERNEL_GATES = {"triatt": ("unsupported:dtype_float32",), "trimul": ("below_gate", "c=64/64", "layout")}
KERNEL_OPT_OUTS = ("kernel_torch", "env_torch")  # Fallback reasons logged when the user forces PyTorch.
REFUSAL_RE = re.compile(r"\b(\w*Refused): (.+)$")
POLL_S = 2.0
# File suffixes of upstream's prediction outputs.
PRED_PATTERNS = ("_model.cif", "_confidences.json", "_confidences_aggregated.json", ".npz")


def log(msg: str) -> None:
    sys.stderr.write(f"[openfold3_ob0-opt tp] {msg}\n")
    sys.stderr.flush()


def polymer_residues(query_json: str) -> int:
    """Return the polymer residue count of a query file, excluding ligands."""
    with open(query_json, encoding="utf-8") as fh:
        q = json.load(fh)
    n = 0
    for query in (q.get("queries") or {}).values():
        for ch in query.get("chains") or []:
            seq = ch.get("sequence")
            if isinstance(seq, str):
                ids = ch.get("chain_ids")
                n += len(seq) * (len(ids) if isinstance(ids, list) and ids else 1)
    return n


def chunk_for(n_residues: int) -> int:
    for bound, chunk in CHUNK_PLAN:
        if n_residues <= bound:
            return chunk
    return CHUNK_PLAN[-1][1]


MIN_CARD_BYTES = 79 * 10**9  # CHUNK_PLAN assumes an 80 GB GPU.


def card_note(mem: Optional[int], environ=None) -> Optional[str]:
    """Return a warning if the GPU is smaller than CHUNK_PLAN assumes and OF3TP_CHUNK is unset."""
    environ = os.environ if environ is None else environ
    if mem is None or mem >= MIN_CARD_BYTES or (environ.get(ENV_CHUNK) or "").strip():
        return None
    return (
        f"NOTE GPU 0 has {mem / 1e9:.1f} GB, but the chunk plan (CHUNK_PLAN) assumes at least "
        f"{MIN_CARD_BYTES // 10**9} GB, so this run may OOM. Set {ENV_CHUNK}=<chunk> to choose the chunk size."
    )


def card_memory(index: int = 0) -> Optional[int]:
    try:
        from opt_core import arch

        got = arch.device_memory(index)
    except Exception:  # noqa: BLE001
        return None
    total = (got or {}).get("total_bytes") if isinstance(got, dict) else getattr(got, "total_bytes", None)
    return int(total) if total else None


def chunk_of_run(query_json: str, environ=None, world: int = 1) -> Tuple[int, str]:
    """Return the chunk size and its source, either OF3TP_CHUNK or CHUNK_PLAN.

    The planned size is halved, down to CHUNK_FLOOR, until every rank gets enough rows.
    """
    environ = os.environ if environ is None else environ
    preset = (environ.get(ENV_CHUNK) or "").strip()
    if preset:
        try:
            c = int(preset)
        except ValueError:
            raise ValueError(f"{ENV_CHUNK}={preset!r} is not an integer")
        if c <= 0:
            raise ValueError(f"{ENV_CHUNK}={preset!r} must be positive")
        return c, f"set by {ENV_CHUNK}"
    from .tp_rowpair import floor as _floor

    n = polymer_residues(query_json)
    c0 = c = chunk_for(n)
    while int(world) > 1 and c > CHUNK_FLOOR and not _floor.verdict(max(n, 1), int(world), c)["ok"]:
        c //= 2
    if c != c0:
        return (
            c,
            (
                f"plan {c0} for {n} polymer residues (CHUNK_PLAN) reduced to {c}: {-(-max(n, 1) // c)} row "
                f"chunks for {int(world)} ranks"
            ),
        )
    return c, f"plan for {n} polymer residues (CHUNK_PLAN)"


def pins_overlay(chunk: int) -> dict:
    """Return the runner-yaml overrides that row-sharded runs require."""
    ev = {
        "chunk_size": int(chunk),
        "tune_chunk_size": False,
        **{flag: False for flag in KERNEL_FLAGS_OFF},
        "offload_inference": {k: False for k in OFFLOAD_OFF},
    }
    arch: dict = {}
    for path in TUNER_OFF_PATHS:
        node = arch
        for k in path:
            node = node.setdefault(k, {})
        node["tune_chunk_size"] = False
    return {"model_update": {"custom": {"settings": {"memory": {"eval": ev}}, "architecture": arch}}}


def pinned_yaml(base_yaml: str, chunk: int, out_path: str) -> dict:
    """Write `base_yaml` plus the required keys to `out_path`, and return the applied settings."""
    import yaml
    from .cli import deep_overlay

    with open(base_yaml, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    doc, overrides = deep_overlay(doc, pins_overlay(chunk), "")
    presets = [p for p in ((doc.get("model_update") or {}).get("presets") or []) if p != "predict"]
    if (
        presets
        or any(".eval.chunk_size " not in o for o in overrides)
        or not str(base_yaml).endswith(modes.BIG_BF16_C16_YAML)
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        log(
            f"note: runner yaml {base_yaml} combined with the settings that tp mode requires (chunk_size "
            f"{int(chunk)}, chunk tuners off, fused pair kernels off, msa/template host offload off), written to "
            f"{out_path}; keys overridden by tp mode: {'; '.join(overrides) if overrides else 'none'}"
            + (
                f"; applied on top of the presets {','.join(map(str, presets))} (custom keys apply after presets)"
                if presets
                else ""
            )
        )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False)
    return {
        "base_yaml": os.path.abspath(base_yaml),
        "chunk_size": int(chunk),
        "tune_chunk_size": False,
        "tuners": ["/".join(p) for p in TUNER_OFF_PATHS],
        **{flag: False for flag in KERNEL_FLAGS_OFF},
        "offload_inference": {**{k: False for k in OFFLOAD_OFF}, "confidence_heads": "as_yaml"},
        "per_sample_cutoffs": "as_yaml",
        "overrides": overrides,
        "presets_laid_over": presets,
    }


def launch_cc(index: Optional[str] = None):
    """Return the compute capability of the run's first GPU, or None."""
    gpus = gpu_census()
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except Exception:  # noqa: BLE001
        return None
    want = str(index if index is not None else (gpus[0] if gpus else "0")).strip()
    first = None
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3 or "." not in parts[2]:
            continue
        cc = tuple(int(x) for x in parts[2].split(".")[:2])
        first = first or cc
        if want in (parts[0], parts[1]) or parts[1].startswith(want):
            return cc
    return first


def gpu_census() -> List[str]:
    preset = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if preset:
        return [x.strip() for x in preset.split(",") if x.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [str(i) for i, l in enumerate(out.splitlines()) if l.startswith("GPU ")]


def mixed_gpus(world: int) -> bool:
    """Return whether only some of the run's GPUs have compute capability 8.0 or 9.0."""
    from opt_core import gates

    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    # Only CUDA knows which GPUs the run gets, but asking it is slow.
    models = {*re.findall(r"GPU \d+: (.*) \(UUID", out)}
    return len(models) > 1 and len({float(row.split(",")[-2]) in (8, 9) for row in gates._cuda_gpus()[:world]}) > 1


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MemorySampler:
    """Poll nvidia-smi for each GPU's peak memory use, every second by default."""

    def __init__(self, period_s: float = 1.0):
        self.period_s, self.peak, self.gpus, self.samples, self._stop = period_s, {}, {}, 0, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,uuid,pci.bus_id,name,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                ).stdout
                for l in out.splitlines():
                    idx, used, uuid, bus, name, total = [x.strip() for x in l.split(",")[:6]]
                    self.peak[idx] = max(self.peak.get(idx, 0), int(float(used)))
                    self.gpus[idx] = {"uuid": uuid, "bus_id": bus, "name": name, "memory_total_mib": int(float(total))}
                self.samples += 1
            except Exception:
                pass
            self._stop.wait(self.period_s)

    def start(self):
        self.thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self.thread.join(timeout=30)
        return {
            "period_s": self.period_s,
            "samples": self.samples,
            "peak_mib": dict(sorted(self.peak.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])),
            "gpus": dict(sorted(self.gpus.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])),
        }


class HostSampler:
    """Sample peak resident host memory of each rank's process tree.

    Uses Pss from smaps_rollup if available. Otherwise reports the rank's own VmRSS, since summing
    VmRSS counts shared pages more than once.
    """

    def __init__(self, pids: dict, period_s: Optional[float] = None):
        self.pids, self.peak, self.nproc, self.samples, self._stop = (
            dict(pids),
            {str(r): 0 for r in pids},
            {str(r): 0 for r in pids},
            0,
            threading.Event(),
        )
        self.own = {str(r): 0 for r in pids}
        self.method = "pss" if os.path.isfile(f"/proc/{os.getpid()}/smaps_rollup") else "rss_own"
        self.period_s = float(period_s) if period_s is not None else (5.0 if self.method == "pss" else 1.0)
        self.tree = "children" if os.path.isfile(f"/proc/{os.getpid()}/task/{os.getpid()}/children") else "ppid_scan"
        self.used_peak = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _tree(self, pid: int, children: Optional[Dict[int, List[int]]] = None) -> List[int]:
        out, todo = [], [int(pid)]
        while todo:
            p = todo.pop()
            out.append(p)
            if children is not None:
                todo.extend(children.get(p, ()))
                continue
            try:
                with open(f"/proc/{p}/task/{p}/children") as fh:
                    todo.extend(int(x) for x in fh.read().split())
            except OSError:
                pass
        return out

    @staticmethod
    def _ppid_map() -> Dict[int, List[int]]:
        children: Dict[int, List[int]] = {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/status") as fh:
                    for ln in fh:
                        if ln.startswith("PPid:"):
                            children.setdefault(int(ln.split()[1]), []).append(int(d))
                            break
            except (OSError, ValueError):
                pass
        return children

    def _kib(self, pid: int) -> int:
        path, key = (f"/proc/{pid}/smaps_rollup", "Pss:") if self.method == "pss" else (f"/proc/{pid}/status", "VmRSS:")
        try:
            with open(path) as fh:
                for ln in fh:
                    if ln.startswith(key):
                        return int(ln.split()[1])
        except (OSError, ValueError):
            pass
        return 0

    @staticmethod
    def _used_kib() -> int:
        total = avail = None
        try:
            with open("/proc/meminfo") as fh:
                for ln in fh:
                    if ln.startswith("MemTotal:"):
                        total = int(ln.split()[1])
                    elif ln.startswith("MemAvailable:"):
                        avail = int(ln.split()[1])
        except (OSError, ValueError):
            pass
        return (total - avail) if (total is not None and avail is not None) else 0

    def _run(self):
        while not self._stop.is_set():
            self.round()
            self._stop.wait(self.period_s)

    def round(self) -> None:
        children = self._ppid_map() if self.tree == "ppid_scan" else None
        for r, pid in self.pids.items():
            tree = self._tree(pid, children)
            kibs = [self._kib(p) for p in tree]
            self.own[str(r)] = max(self.own[str(r)], (kibs[0] if kibs else 0) >> 10)
            self.peak[str(r)] = max(self.peak[str(r)], sum(kibs) >> 10)
            self.nproc[str(r)] = max(self.nproc[str(r)], len(tree))
        self.used_peak = max(self.used_peak, self._used_kib() >> 10)
        self.samples += 1

    def report(self) -> dict:
        of_record = self.peak if self.method == "pss" else self.own
        return {
            "period_s": self.period_s,
            "samples": self.samples,
            "method": self.method,
            "tree": self.tree,
            "nproc_peak": dict(self.nproc),
            "host_rss_peak_mib": dict(of_record),
            "host_tree_peak_mib": dict(self.peak),
            "host_used_peak_mib": self.used_peak,
        }

    def start(self):
        self.thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self.thread.join(timeout=30)
        return self.report()


def launch_env(records: str, world: int, environ: Optional[dict] = None) -> dict:
    """Return the base environment for all ranks, including the records directory.

    A shared PYTHONHASHSEED keeps upstream's hash-ordered featurization steps identical across ranks.
    """
    from .manifest import RECORDS_ENV
    from opt_core.mem.rowpair.rankdata import ranks_env

    env, _word = ranks_env(os.environ if environ is None else environ, world)
    # Accept this variable's earlier name too.
    old = {"OF3TP_FRAME_BUDGET_MB": v for k, v in env.items() if re.fullmatch(r"OF3\w+_FRAME_BUDGET_MB", k)}
    return {**old, **env, RECORDS_ENV: records}


RANK_KNOBS = (
    "OPENFOLD3_OB0_OPT_CONF_DTYPE",
    "OPENFOLD3_OB0_OPT_CONF_DTYPE_SOURCE",
    "OPENFOLD3_OB0_OPT_Z_DTYPE",
    "OPENFOLD3_OB0_OPT_Z_DTYPE_SOURCE",
)


def rank_env(base: dict, rank: int, world: int, gpu: str, port: int, chunk: int, addr: str = "127.0.0.1") -> dict:
    """Return the environment for one rank, with its own GPU and TMPDIR."""
    from .manifest import RECORDS_ENV

    env = {
        k: v
        for k, v in base.items()
        if not (k.startswith("OPENFOLD3_OB0_OPT") and k not in ("OPENFOLD3_OB0_OPT_HOME", RECORDS_ENV, *RANK_KNOBS))
    }
    env.update(
        {
            "OF3TP_WORLD": str(world),
            "OF3TP_RANK": str(rank),
            "OF3TP_ADDR": addr,
            "OF3TP_PORT": str(port),
            ENV_CHUNK: str(chunk),
            "CUDA_VISIBLE_DEVICES": gpu,
        }
    )
    env.setdefault("ROWPAIR_CONF_REDUCER", "fast")
    from .tp_rowpair import core as _core

    env.update(_core.fn("dist", "rank_thread_env")(env.get("ROWPAIR_RANK_THREADS", "auto"), world))
    if base.get(RECORDS_ENV):
        env["TMPDIR"] = rank_tmpdir(base[RECORDS_ENV], rank)
    return env


def rank_tmpdir(records: str, rank: int) -> str:
    return os.path.join(records, f"rank{rank}", "tmp")


def records_dir() -> str:
    """Create a private records directory for the ranks.

    Uses /tmp when TMPDIR is long, because the ranks' Unix socket paths are limited to 107 bytes.
    """
    return tempfile.mkdtemp(prefix="of3_tp_", dir="/tmp" if len(tempfile.gettempdirb()) > 45 else None)


_CLAIMED = {}


def claim_ranks_dir(out_dir: str) -> None:
    _CLAIMED.clear(), os.makedirs(folder := os.path.join(out_dir, RANK_DIR), exist_ok=True)
    # A link here could lead to files that we must not overwrite or delete, so use a new subfolder.
    if os.path.islink(folder) or any([entry.is_symlink() for entry in os.scandir(folder)]):
        os.mkdir(folder := os.path.join(folder, "call_" + os.urandom(4).hex()))
    held = open(os.path.join(folder, ".lock"), "a")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.mkdir(folder := os.path.join(folder, "call_" + os.urandom(4).hex()))
    except OSError:  # Proceed without the lock on file systems that do not support flock.
        pass
    _CLAIMED[out_dir] = folder, held


def ranks_dir(out_dir: str) -> str:
    return _CLAIMED.get(out_dir, [os.path.join(out_dir, RANK_DIR)])[0]


def rank_dir(out_dir: str, rank: int) -> str:
    return out_dir if rank == 0 else os.path.join(ranks_dir(out_dir), f"rank{rank}")


def rank_log(out_dir: str, rank: int) -> str:
    return os.path.join(ranks_dir(out_dir), f"rank{rank}.log")


SHOWN_FOR_ANY_RANK = re.compile(
    b"out of memory|WARNING.* (couldn't use|kernels failed)|^NAMED_FALLBACK:|falling back to the flash"
)


def _tee(pipe, sink, mirror) -> None:
    from contextlib import suppress
    from opt_core.mem.rowpair.launch import is_shown

    for line in iter(pipe.readline, b""):
        with suppress(OSError):  # Keep draining, or the rank blocks once the pipe fills.
            sink.write(line)
            sink.flush()
        if (mirror is not None and is_shown(line.decode("utf-8", "replace"))) or SHOWN_FOR_ANY_RANK.search(line):
            with suppress(OSError):
                print(line.decode("utf-8", "replace"), end="", file=mirror or sys.stderr, flush=True)
    pipe.close()


def spawn_ranks(
    argv_of_rank, out_dir: str, world: int, gpus: List[str], port: int, chunk: int, base_env: Optional[dict] = None
) -> List[dict]:
    """Start one process per rank and mirror rank 0's log to stderr."""
    base_env = os.environ if base_env is None else base_env
    from opt_core.mem.rowpair.launch import ENV_STORE, new_store_path

    base_env = {**base_env, ENV_STORE: new_store_path()}
    atexit.register(shutil.rmtree, os.path.dirname(base_env[ENV_STORE]), ignore_errors=True)
    claim_ranks_dir(out_dir)
    from opt_core.process import sigterm_on_parent_exit

    procs = []
    for r in range(world):
        od = rank_dir(out_dir, r)
        os.makedirs(od, exist_ok=True)
        env = rank_env(base_env, r, world, gpus[r], port, chunk)
        if env.get("TMPDIR") and env.get("TMPDIR") != base_env.get("TMPDIR"):
            # The rank's TMPDIR must exist before its interpreter starts.
            os.makedirs(env["TMPDIR"], exist_ok=True)
        sink = open(rank_log(out_dir, r), "wb")
        # Kill ranks if the launcher dies. A rank blocked on a peer ignores SIGINT.
        with_parent = sigterm_on_parent_exit(signal.SIGKILL)
        p = subprocess.Popen(
            argv_of_rank(r, od), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=with_parent
        )
        t = threading.Thread(target=_tee, args=(p.stdout, sink, sys.stderr if r == 0 else None), daemon=True)
        t.start()
        procs.append(
            {
                "rank": r,
                "gpu": gpus[r],
                "proc": p,
                "sink": sink,
                "tee": t,
                "dir": od,
                "log": rank_log(out_dir, r),
                "rc": None,
                "started": time.time(),
            }
        )
    return procs


def wait_ranks(procs: List[dict], poll_s: float = POLL_S) -> Optional[int]:
    """Wait for all ranks and return the first failed rank, or None.

    On a failure the others are terminated, since they would block in NCCL until its timeout.
    """
    failed = None
    while any(p["rc"] is None for p in procs):
        for p in procs:
            if p["rc"] is None:
                rc = p["proc"].poll()
                if rc is not None:
                    p["rc"], p["ended"] = rc, time.time()
                    if rc != 0 or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        log(f"rank {p['rank']} exited rc={rc} after {p['ended'] - p['started']:.0f}s")
                    if rc != 0 and failed is None:
                        failed = p["rank"]
                        for q in procs:
                            if q["rc"] is None:
                                log(f"rank {p['rank']} failed: terminating rank {q['rank']}")
                                q["proc"].terminate()
        if failed is not None:
            deadline = time.time() + 30
            from opt_core.process import stop

            stop([q["proc"] for q in procs if q["rc"] is None], 25)
            for q in procs:
                if q["rc"] is None:
                    try:
                        q["rc"] = q["proc"].wait(timeout=max(0.1, deadline - time.time()))
                    except subprocess.TimeoutExpired:
                        q["proc"].kill()
                        q["rc"] = q["proc"].wait()
                    q["ended"] = time.time()
            break
        time.sleep(poll_s)
    for p in procs:
        p["tee"].join(timeout=10)
        p["sink"].close()
    return failed


ALLOC_TAG = "allocator peak:"


def allocator_peak_line() -> str:
    try:
        import torch

        if not torch.cuda.is_available():
            return f"{ALLOC_TAG} no cuda"
        return (
            f"{ALLOC_TAG} max_allocated_mib={torch.cuda.max_memory_allocated() // (1024 * 1024)} "
            f"max_reserved_mib={torch.cuda.max_memory_reserved() // (1024 * 1024)}"
        )
    except Exception as e:  # noqa: BLE001
        return f"{ALLOC_TAG} unavailable ({type(e).__name__})"


FALLBACK_TAG = "] FALLBACK "
_LAST_CENSUS: dict = {}


POCKET_KEY = "pocket_constraint"


def pocket_constrained(query_json: str) -> List[str]:
    try:
        with open(query_json, encoding="utf-8") as fh:
            q = json.load(fh)
    except (OSError, ValueError):
        return []
    queries = q.get("queries") if isinstance(q, dict) else None
    return (
        [n for n, qq in (queries or {}).items() if isinstance(qq, dict) and qq.get(POCKET_KEY)]
        if isinstance(queries, dict)
        else []
    )


def serve_unsharded(a, home: str, ckpt: str, ckpt_info: dict, det_level: int, world: int, reason: str, why: str) -> int:
    """Fall back to an unsharded upstream run on one GPU."""
    import argparse
    from .cli import resolve_upstream_fix, run_stock_subprocess

    global _LAST_CENSUS
    t0 = time.time()
    stock_call = argparse.Namespace(**dict(vars(a), mode="off"))
    log(
        f"{FALLBACK_TAG.strip('] ')} {reason}=1: {why}. Running unsharded on one GPU with the original code, as `pred "
        "--mode off` with "
        f"{'the runner yaml ' + str(a.runner_yaml) if getattr(a, 'runner_yaml', None) else 'the default configuration'} "
        f"(n_gpu={world} requested)."
    )
    _LAST_CENSUS = {"world": world, "ranks_alive_at_exit": 0, "unsharded": reason, "fallbacks": {reason: 1}}
    fix_ids = resolve_upstream_fix(a, home, "pred") if getattr(a, "upstream_fix", None) else None
    log(
        "WARNING the original code does not include most of this mode's fixes to OpenFold3. To get "
        "them, leave out --n_gpu."
    )
    rc = run_stock_subprocess(
        stock_call, home, ckpt, a.query_json, mode_env="big", ckpt_info=ckpt_info, det=det_level, upstream_fix=fix_ids
    )
    log(
        f"census world={world} ranks_alive=0/{world} unsharded={reason} "
        f"fallbacks={fallbacks_word(_LAST_CENSUS['fallbacks'])} wall={time.time() - t0:.1f}s -> exit {rc}"
    )
    log(
        f"exit mode=big line={getattr(a, 'line', None) or 'tp'} n_gpu={world} served=unsharded "
        f"fallbacks={fallbacks_word(_LAST_CENSUS['fallbacks'])} -> {rc}"
    )
    return rc


def fallbacks() -> dict:
    return dict((_LAST_CENSUS.get("fallbacks") or {}) if _LAST_CENSUS else {})


def fallbacks_word(fb: dict) -> str:
    return ",".join(f"tp:{k}={v}" for k, v in sorted((fb or {}).items())) or "none"


def parse_rank_log(path: str) -> dict:
    """Extract the status lines that one rank wrote to its log."""
    rec = {
        "armed": None,
        "group": None,
        "rows": None,
        "N": None,
        "alloc": None,
        "fallbacks": {},
        "triatt": None,
        "trimul": None,
        "refusal": None,
        "feats": None,
    }
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if FALLBACK_TAG in line:
                    tok = line.split(FALLBACK_TAG, 1)[1].split()[:1]
                    if tok and "=" in tok[0]:
                        key = tok[0].rstrip(":")
                        rec["fallbacks"][key] = rec["fallbacks"].get(key, 0) + 1
                # Report DiT kernel failures.
                for name, error in re.findall(
                    r"\b(dit_bias|dit_rows)=\S*?:(launch:\w+|import|\w+Error)", line
                ):
                    from opt_core import lost

                    lost.go_on("[openfold3_ob0-opt]", "big", {name: f"its kernel failed ({error})"})
                if "process group ready:" in line and rec["group"] is None:
                    kv = dict(
                        tok.split("=", 1) for tok in line.split("process group ready:", 1)[1].split() if "=" in tok
                    )
                    rec["group"] = {k: kv[k] for k in ("backend", "world", "mode", "nccl") if k in kv}
                elif "[tp_rowpair hook r" in line and "armed:" in line and rec["armed"] is None:
                    rec["armed"] = line.split("armed:", 1)[1].strip()
                elif TRIATT_TAG in line or TRIMUL_TAG in line:
                    tag, key = (TRIATT_TAG, "triatt") if TRIATT_TAG in line else (TRIMUL_TAG, "trimul")
                    kv = dict(tok.split("=", 1) for tok in line.split(tag, 1)[1].split() if "=" in tok)
                    rec[key] = {k: (int(v) if v.isdigit() else v) for k, v in kv.items()}
                elif "Refused: " in line and rec["refusal"] is None:
                    m = REFUSAL_RE.search(line)
                    if m:
                        rec["refusal"] = f"{m.group(1)}: {m.group(2).strip()}"
                elif FEATS_TAG in line and f"{FEATS_IDENTICAL}=" in line:
                    word = line.split(f"{FEATS_IDENTICAL}=", 1)[1].split(";", 1)[0].split(")", 1)[0].strip()
                    verdict = {"True": True, "False": False}.get(word)
                    toks = line.split(FEATS_TAG, 1)[1].split()
                    prev = rec["feats"] or {"gates": 0, "ranks_identical": None, "shared": None}
                    seen = (prev["ranks_identical"], verdict)
                    rec["feats"] = {
                        "gates": prev["gates"] + 1,
                        "ranks_identical": False if False in seen else (True if True in seen else None),
                        "shared": toks[2] if len(toks) > 2 and toks[1] == "shared" else prev["shared"],
                    }
                elif ALLOC_TAG in line and rec["alloc"] is None:
                    kv = dict(tok.split("=", 1) for tok in line.split(ALLOC_TAG, 1)[1].split() if "=" in tok)
                    rec["alloc"] = {k: int(v) for k, v in kv.items() if v.isdigit()} or {
                        "unavailable": line.split(ALLOC_TAG, 1)[1].strip()
                    }
                elif "trunk done N=" in line and rec["rows"] is None:
                    kv = dict(tok.split("=", 1) for tok in line.split("trunk done", 1)[1].split() if "=" in tok)
                    toks = line.split("trunk done", 1)[1].split()
                    if "rows" in toks:
                        a, b = toks[toks.index("rows") + 1].split(":")
                        rec["rows"] = [int(a), int(b)]
                    rec["N"] = int(kv["N"]) if "N" in kv else None
    except OSError:
        pass
    return rec


def other_files(d: str) -> List[str]:
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x != RANK_DIR]
        for f in files:
            if not f.endswith(PRED_PATTERNS):
                out.append(os.path.relpath(os.path.join(root, f), d))
    return sorted(out)


def prediction_files(d: str) -> Dict[str, str]:
    from opt_core.gates import sha256_file

    out = {}
    for root, dirs, files in os.walk(d):
        # Skip rank folders and upstream's per-process MSA cache.
        dirs[:] = [x for x in dirs if x != RANK_DIR and not (root == d and x == MSA_CACHE_DIR)]
        for f in files:
            if f.endswith(PRED_PATTERNS):
                p = os.path.join(root, f)
                out[os.path.relpath(p, d).replace(os.sep, "/")] = sha256_file(p)
    return out


def census(
    out_dir: str,
    procs: List[dict],
    world: int,
    mode: str,
    backend: str,
    chunk: int,
    chunk_how: str,
    port: int,
    pins: dict,
    memory: dict,
    kernels: Optional[dict] = None,
) -> dict:
    """Check the ranks' logs and outputs and return a summary of the run."""
    kernels = {
        "triatt": "torch",
        "trimul": "torch",
        **{k: (v or "torch").strip().lower() for k, v in (kernels or {}).items()},
    }
    ranks, reasons = [], []
    rank0 = prediction_files(rank_dir(out_dir, 0))
    groups = set()
    for p in procs:
        rec = parse_rank_log(p["log"])
        smi = memory["peak_mib"].get(str(p["gpu"]))
        alloc = rec["alloc"] or {}
        entry = {
            "rank": p["rank"],
            "gpu": p["gpu"],
            "gpu_uuid": (memory.get("gpus") or {}).get(str(p["gpu"]), {}).get("uuid"),
            "rc": p["rc"],
            "wall_s": round((p.get("ended") or time.time()) - p["started"], 1),
            "fallbacks": rec.get("fallbacks") or {},
            "peak_mib": smi,
            "host_rss_peak_mib": ((memory.get("host") or {}).get("host_rss_peak_mib") or {}).get(str(p["rank"])),
            "host_tree_peak_mib": ((memory.get("host") or {}).get("host_tree_peak_mib") or {}).get(str(p["rank"])),
            "allocator_mib": {
                "max_allocated": alloc.get("max_allocated_mib"),
                "max_reserved": alloc.get("max_reserved_mib"),
            },
            "peak_of_record_mib": max(x for x in (smi, alloc.get("max_reserved_mib")) if x is not None)
            if (smi is not None or alloc.get("max_reserved_mib") is not None)
            else None,
            "armed": rec["armed"],
            "group": rec["group"],
            "rows": rec["rows"],
            "N": rec["N"],
            "triatt": rec["triatt"],
            "trimul": rec["trimul"],
            "feats": rec["feats"],
            "log": os.path.relpath(p["log"], out_dir),
        }
        for key, tag, word in (("triatt", TRIATT_TAG, kernels["triatt"]), ("trimul", TRIMUL_TAG, kernels["trimul"])):
            if word == "torch":
                continue
            t = rec[key]
            lever = "tp_triatt" if key == "triatt" else "tp_trimul"
            if t is None:
                reasons.append(
                    f"rank {p['rank']}: optimization {lever} ({word}) is enabled, but its log has no `{tag.strip()}` "
                    "line (kernel statistics were not written)"
                )
                continue
            bound = str(t.get("kernel" if key == "triatt" else "kernels"))
            fb = (
                {}
                if str(t.get("fallback_by") or "none") == "none"
                else dict(x.rsplit(":", 1) for x in str(t["fallback_by"]).split(","))
            )
            undeclared = sorted(
                r
                for r in fb
                if not (r in KERNEL_OPT_OUTS or any(r == g or r.startswith(g + ":") for g in KERNEL_GATES[key]))
            )
            if bound != word:
                reasons.append(
                    f"rank {p['rank']}: optimization {lever} expected kernel {word}, but the rank used {bound}"
                )
            elif undeclared and all(
                r.startswith(("unsupported", "layout", "dtype", "kernel_unavailable")) for r in undeclared
            ):
                from opt_core import lost

                lost.go_on(
                    "[openfold3_ob0-opt]",
                    "big",
                    {lever: f"its kernel couldn't run some calls ({', '.join(undeclared)})"},
                )
            elif undeclared:  # Fail if the kernel fell back for any other unexpected reason.
                reasons.append(
                    f"rank {p['rank']}: optimization {lever} ({word}) skipped calls for unexpected reasons: "
                    f"{','.join(f'{r}:{fb[r]}' for r in undeclared)} (expected: "
                    f"{', '.join(KERNEL_GATES[key]) or 'none'}); to disable it, set "
                    f"{'ROWPAIR_TRIATT_CORE' if key == 'triatt' else 'ROWPAIR_TRIMUL_KERNELS'}=torch or use --mode off"
                )
        if rec["alloc"] is None:
            reasons.append(
                f"rank {p['rank']}: no `{ALLOC_TAG}` line in its log (the GPU allocator peak was not recorded)"
            )
        if p["rc"] != 0:
            reasons.append(f"rank {p['rank']} exited rc={p['rc']}" + (f" — {rec['refusal']}" if rec["refusal"] else ""))
        if rec["armed"] is None:
            reasons.append(
                f"rank {p['rank']}: no `[tp_rowpair hook r{p['rank']}] armed:` line in its log "
                "(the hook was not enabled)"
            )
        if rec["group"] is None:
            reasons.append(
                f"rank {p['rank']}: no `process group ready` line in its log (the rank did not join the process group)"
            )
        else:
            groups.add((rec["group"].get("backend"), rec["group"].get("world"), rec["group"].get("mode")))
            if (
                rec["group"].get("world") != str(world)
                or rec["group"].get("mode") != mode
                or rec["group"].get("backend") != backend
            ):
                reasons.append(
                    f"rank {p['rank']}: group {rec['group']} does not match the launch (backend={backend} "
                    f"world={world} mode={mode})"
                )
        if rec["rows"] is None:
            reasons.append(
                f"rank {p['rank']}: no `trunk done … rows a:b` line in its log (the sharded trunk did not report)"
            )
        if rec["feats"] is None:
            # With more than one rank, a missing line means the rank never reached the check that
            # all ranks have identical inputs.
            if world > 1:
                reasons.append(
                    f"rank {p['rank']}: no `{FEATS_TAG}{p['rank']} … {FEATS_IDENTICAL}=` line in its log (the "
                    "cross-rank input checksum check did not report)"
                )
        elif rec["feats"]["ranks_identical"] is False:
            reasons.append(
                f"rank {p['rank']}: its input checksum check reported {FEATS_IDENTICAL}=False (the ranks featurized "
                "the query differently: feats_ranks_differ)"
            )
        if p["rank"] > 0:  # Rank 0 writes the prediction. If another rank also wrote one, it must match.
            mine = prediction_files(p["dir"])
            if mine and mine != rank0:
                diff = sorted(set(mine) ^ set(rank0)) + sorted(k for k in mine if k in rank0 and mine[k] != rank0[k])
                reasons.append(f"rank {p['rank']}: its outputs differ from rank 0's ({', '.join(diff[:6])})")
            entry["outputs"] = {
                "prediction_files": len(mine),
                "identical_to_rank0": (mine == rank0) if mine else None,
                "other_files": other_files(p["dir"]),
            }
        ranks.append(entry)
    rows = sorted((r["rows"] for r in ranks if r["rows"]), key=lambda ab: ab[0])
    n_tok = next((r["N"] for r in ranks if r["N"]), None)
    covered = (
        bool(rows)
        and rows[0][0] == 0
        and all(rows[i][1] == rows[i + 1][0] for i in range(len(rows) - 1))
        and (n_tok is None or rows[-1][1] == n_tok)
    )
    if rows and not covered:
        reasons.append(f"the row ranges {rows} reported by the ranks do not exactly cover 0:{n_tok}")
    verdicts = [r["feats"]["ranks_identical"] if r["feats"] else None for r in ranks]
    ranks_identical = False if False in verdicts else (True if ranks and all(v is True for v in verdicts) else None)
    active = sum(
        1
        for r in ranks
        if r["armed"] is not None and r["group"] is not None and str(r["group"].get("world")) == str(world)
    )
    if active != world:  # Fail unless exactly `world` ranks enabled the hook and joined the group.
        reasons.insert(0, f"{NGPU_MISMATCH} requested={world} active={active}")
    return {
        "world": world,
        "mode": mode,
        "backend": backend,
        "port": port,
        "chunk": chunk,
        "chunk_how": chunk_how,
        "pins": pins,
        "n_tokens": n_tok,
        "n_gpu_active": active,
        "shard_map": {str(r["rank"]): r["rows"] for r in ranks},
        "shard_map_covers_N": covered,
        "groups_reported": sorted(map(list, groups)),
        "ranks": ranks,
        "ranks_alive_at_exit": sum(1 for r in ranks if r["rc"] == 0),
        "ranks_identical": ranks_identical,
        "outputs_identical": (
            None
            if not any(r.get("outputs", {}).get("identical_to_rank0") is not None for r in ranks)
            else all(r.get("outputs", {}).get("identical_to_rank0") is not False for r in ranks)
        ),
        "rank0_files": len(rank0),
        "memory": memory,
        "peak_mib_per_rank": {str(r["rank"]): r["peak_mib"] for r in ranks},
        "peak_mib_sum": sum(r["peak_mib"] or 0 for r in ranks),
        "peak_mib_max": max((r["peak_mib"] or 0) for r in ranks) if ranks else None,
        "host_rss_method": (memory.get("host") or {}).get("method"),
        "host_used_peak_mib": (memory.get("host") or {}).get("host_used_peak_mib"),
        "host_rss_tree": (memory.get("host") or {}).get("tree"),
        "host_nproc_peak_per_rank": (memory.get("host") or {}).get("nproc_peak"),
        "host_rss_peak_mib_per_rank": {str(r["rank"]): r["host_rss_peak_mib"] for r in ranks},
        "host_rss_peak_mib_sum": sum(r["host_rss_peak_mib"] or 0 for r in ranks),
        "host_rss_peak_mib_max": max((r["host_rss_peak_mib"] or 0) for r in ranks) if ranks else None,
        "host_tree_peak_mib_per_rank": {str(r["rank"]): r["host_tree_peak_mib"] for r in ranks},
        "peak_of_record_mib_per_rank": {str(r["rank"]): r["peak_of_record_mib"] for r in ranks},
        "peak_of_record_mib_max": max((r["peak_of_record_mib"] or 0) for r in ranks) if ranks else None,
        "peak_of_record_mib_sum": sum(r["peak_of_record_mib"] or 0 for r in ranks),
        "triatt_kernel": kernels["triatt"],
        "trimul_kernels": kernels["trimul"],
        "triatt": {str(r["rank"]): r["triatt"] for r in ranks},
        "trimul": {str(r["rank"]): r["trimul"] for r in ranks},
        "fallbacks": _sum_fallbacks(ranks),
        "reasons": reasons,
        "rank_copies": "removed after the identity check (rank logs and manifests kept)",
    }


def _sum_fallbacks(ranks) -> dict:
    out: dict = {}
    for r in ranks:
        for k, v in (r.get("fallbacks") or {}).items():
            out[k] = out.get(k, 0) + int(v)
    return out


def remove_rank_copies(out_dir: str, world: int) -> None:
    for r in range(1, world):
        d = rank_dir(out_dir, r)
        for name in os.listdir(d) if os.path.isdir(d) and not os.path.islink(d) else []:
            p = os.path.join(d, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


def judge_templates(
    a, man: dict, code: int, reason: str, block: dict, ok_codes: Tuple[int, ...] = (0,)
) -> Tuple[int, str, dict]:
    """Check rank 0's featurized inputs for dropped templates.

    Returns (code, reason, guard), where `guard` holds the check's results.
    """
    from .cli import EXIT_TEMPLATES_DROPPED, templates_guard

    feats = dict(((man.get("templates") or {}).get("featurised")) or {})
    guard = templates_guard(code if code in ok_codes else 1, {"templates_featurised": feats})
    dropped = len(guard.get("dropped") or [])
    if dropped:
        block.setdefault("fallbacks", {})["templates_dropped"] = dropped
        allow = bool(getattr(a, "allow_template_drop", False))
        if code in ok_codes and not allow:
            code, reason = (
                EXIT_TEMPLATES_DROPPED,
                (
                    f"TEMPLATES DROPPED: {dropped} templated quer{'y' if dropped == 1 else 'ies'} reached the model "
                    "without the templates declared for a chain (fallbacks=templates_dropped). Use "
                    "--allow-template-drop to accept this."
                ),
            )
        elif code in ok_codes:
            reason = (
                f"{reason}; dropped templates accepted because of --allow-template-drop ({dropped} "
                f"quer{'y' if dropped == 1 else 'ies'})"
            )
    return code, reason, guard


def kept_incomplete(a) -> bool:
    """Return whether skip_existing kept a query with incomplete scores."""
    due = getattr(a, "due", None)
    return bool(due and {path for query in due.finished for path in due.paths[query]} - {*due.written()})


def launch(
    a, home: str, ckpt: str, ckpt_info: dict, det_level: int, world: int, exit_codes: Tuple[int, int, int, int]
) -> int:
    """Spawn the ranks, check their logs and outputs, and return the exit code."""
    from . import manifest as _manifest
    from .cli import row_yaml
    from .tp_rowpair.env import KERNEL_WORDS, triatt_word

    EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_NOT_ACTIVE = exit_codes
    pocket = pocket_constrained(a.query_json)
    if pocket:  # Pocket-conditioned sampling does not match upstream when sharded.
        return serve_unsharded(
            a,
            home,
            ckpt,
            ckpt_info,
            det_level,
            world,
            "pocket_unsharded",
            f"quer{'y' if len(pocket) == 1 else 'ies'} {','.join(pocket)} "
            f"carr{'ies' if len(pocket) == 1 else 'y'} `{POCKET_KEY}`, and pocket-conditioned sampling cannot be "
            "sharded with results identical to the original OpenFold3",
        )
    try:
        chunk, chunk_how = chunk_of_run(a.query_json, world=world)
        n_res = polymer_residues(a.query_json)
    except ValueError as e:
        log(f"NOT ACTIVE: {e}")
        return EXIT_NOT_ACTIVE
    except OSError:
        chunk, chunk_how, n_res = None, None, None
    if n_res is not None:
        v = FLOOR.verdict(n_res, world, chunk)  # Check that the query is large enough to shard.
        if not v["ok"]:
            return serve_unsharded(
                a,
                home,
                ckpt,
                ckpt_info,
                det_level,
                world,
                FLOOR.REASON,
                f"the query's {FLOOR.words(v, 'polymer residues')} (polymer residues are a lower bound on the token "
                f"count; chunk plan: {chunk_how})",
            )
    line = getattr(a, "line", None) or "tp"
    ln = modes.LINES[("big", line)]
    mode_s, backend = MODE_S, BACKEND
    from opt_core.mem import ngpu

    gpus = gpu_census()
    try:
        ngpu.refuse_unless_visible(world, len(gpus))
    except ngpu.NGpuRefused as e:
        log(
            f"NOT ACTIVE: {e.reason} (visible GPUs from CUDA_VISIBLE_DEVICES or nvidia-smi -L: "
            f"{', '.join(gpus) or 'none'})"
        )
        return EXIT_NOT_ACTIVE
    gpus = gpus[:world]
    mem = card_memory()
    note = card_note(mem)
    if note:
        log(note)
    if chunk is None:
        try:
            chunk, chunk_how = chunk_of_run(a.query_json, world=world)
        except (ValueError, OSError) as e:
            log(f"NOT ACTIVE: {e}")
            return EXIT_NOT_ACTIVE
    os.makedirs(a.output_dir, exist_ok=True)
    # Another launch may share the output directory.
    yml = os.path.join(tempfile.mkdtemp(prefix=f"{__package__}_yaml_"), PINNED_YAML)
    atexit.register(shutil.rmtree, os.path.dirname(yml), ignore_errors=True)
    pins = pinned_yaml(a.runner_yaml or row_yaml(home, ln, mode="big"), chunk, yml)
    shutil.copyfile(yml, os.path.join(a.output_dir, PINNED_YAML))
    from opt_core.of3_outputs import Due
    from .cli import openfold_cache_default
    from .env import openfold_cache

    defaults = openfold_cache({"OPENFOLD_CACHE": openfold_cache_default(ckpt)})["user_runner_yml"]
    # Skip finished queries here, because ranks other than rank 0 cannot see the finished outputs.
    if (due := Due(a.output_dir, a.query_json, [defaults, yml], a.num_model_seeds, a.num_diffusion_samples)).skips:
        from . import templ_census

        sound = lambda query, paths: _manifest.count_structures(os.path.join(a.output_dir, query), paths) == len(paths)
        done, a.query_json = due.skip_ahead(a.query_json, yml, sound)
        a.due = due
        # Clear rejected and uncounted structures, since their queries will be predicted again.
        _manifest.rejected_structures.clear(), _manifest.uncounted_structures.clear()
        templ_census.leave_out(done)
        log(f"skip_existing: {len(due.paths) - len(done)} of {len(due.paths)} queries left to predict")
        if not a.query_json:
            return EXIT_OK
    if re.search(r"(?i)expandable_segments\s*:\s*false", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")):
        log("WARNING: PYTORCH_CUDA_ALLOC_CONF turns expandable segments off, so large inputs can need more GPU memory.")
    port = free_port()
    from opt_core.mem.rowpair import rankdata
    from .tp_rowpair import model as TPM

    try:
        form = TPM.data_form(os.environ)
    except Exception as e:  # noqa: BLE001
        log(f"NOT ACTIVE: {getattr(e, 'reason', e)}")
        return EXIT_NOT_ACTIVE
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(
            f"launch {ngpu.active_fields(world, 'rowpair')} mode={mode_s} backend={backend} gpus={','.join(gpus)} "
            f"card_bytes={mem if mem is not None else 'unknown'} chunk={chunk} ({chunk_how}) port={port} "
            f"{rankdata.hashseed_word(os.environ, world)} {rankdata.data_form_word(form)} yaml={yml}"
        )

    def argv_of_rank(r: int, od: str) -> List[str]:
        sub = [
            sys.executable, "-m", "openfold3_ob0_opt", "pred", "--mode", "big", "--n_gpu", str(world),
            "--query-json", a.query_json, "--output-dir", od, "--det", str(a.det),
            *(["--ckpt", ckpt] if ckpt else ["--inference-ckpt-name", a.inference_ckpt_name]), "--runner-yaml", yml,
        ]
        for k, v in (
            ("--num-model-seeds", a.num_model_seeds),
            ("--num-diffusion-samples", a.num_diffusion_samples),
            ("--use-templates", a.use_templates),
            ("--use-msa-server", a.use_msa_server),
            ("--use_tf32", getattr(a, "use_tf32", None)),
        ):
            if v is not None:
                sub += [k, str(v)]
        if getattr(a, "upstream_fix", None):
            sub += ["--upstream-fix", a.upstream_fix]
        return sub

    from opt_core.mem.rowpair import restart
    from opt_core.of3_servers import OWN_SERVER, names_own_server

    words = [x for word in getattr(a, "_argv", ()) for x in (word, word.partition("=")[2])]
    # Settings can also come from a yaml in the kit's directory, or from the user's default runner.yml.
    named = [x for x in (*words, *(os.path.join(home, word) for word in words), defaults) if x and os.path.isfile(x)]
    # The ranks read the settings again, so keep them off the public MSA server if the user's yamls name another.
    own = {OWN_SERVER: "1"} if names_own_server([yml], [x for x in named if x.endswith((".yml", ".yaml"))]) else {}
    as_read = restart.stamps(named)

    before = restart.stamps(due.before)
    from .stack import gpu_probe

    if plain := gpu_probe().get("supported") is False:
        log("WARNING: these GPUs are too old for the kit's triangle kernels, so this run is slower.")
    elif plain := mixed_gpus(world):  # All ranks must use the same kernels.
        log("WARNING: the kit's triangle kernels don't support this mix of GPUs, so this run is slower.")
    for switches in [{}] * (not plain) + [restart.WITHOUT_KERNELS]:
        records = records_dir()  # Directory for the ranks' run records.
        mem = MemorySampler().start()
        t0 = time.time()
        procs = spawn_ranks(
            argv_of_rank, a.output_dir, world, gpus, port, chunk, base_env=launch_env(records, world) | switches | own
        )
        log(
            f"ranks started: pids {','.join(str(p['proc'].pid) for p in procs)}. Logs: "
            f"{ranks_dir(a.output_dir)}/rank<r>.log, temporary files: {records}/rank<r>/tmp"
        )
        hostmem = HostSampler({p["rank"]: p["proc"].pid for p in procs if getattr(p["proc"], "pid", None)}).start()
        from opt_core.process import wait_or_stop

        # If the launcher is interrupted, kill the ranks. A rank blocked on its peers can't respond
        # to signals and would keep its GPU.
        failed = wait_or_stop(lambda: wait_ranks(procs), [p["proc"] for p in procs])
        memory = mem.stop()
        memory["host"] = hostmem.stop()
        # Retry at most once, and never after a signal or when rank 0 rejected the run.
        if (
            switches
            or failed is None
            or procs[failed]["rc"] < 0
            or procs[0]["rc"] in (EXIT_NOT_ACTIVE, FLOOR.EXIT_BELOW_FLOOR)
        ):
            break
        if not restart.wanted(
            "[openfold3_ob0-opt]", records, predicted=not before or restart.stamps(due.before) != before
        ):
            break
        shutil.rmtree(records, ignore_errors=True)
    below = [p["rank"] for p in procs if p["rc"] == FLOOR.EXIT_BELOW_FLOOR]
    if below:  # The featurized token count leaves a rank with too few rows.
        log(
            f"rank{'s' if len(below) > 1 else ''} {','.join(map(str, below))} exited with code "
            f"{FLOOR.EXIT_BELOW_FLOOR}: the featurized query is too small to shard. Running it "
            "unsharded."
        )
        shutil.rmtree(records, ignore_errors=True)
        from .cli import item_gate_groups, run_item_groups

        # With several queries, the large ones still run sharded across ranks.
        if groups := item_gate_groups(a, "big", line, below_floor=True):
            return run_item_groups(a, groups)
        return serve_unsharded(
            a, home, ckpt, ckpt_info, det_level, world, FLOOR.REASON,
            f"the featurized query has too few tokens to shard at chunk size {chunk}",
        )
    # The expected triangle attention kernel depends on compute capability and must match the ranks' own choice.
    block = census(
        a.output_dir, procs, world, mode_s, backend, chunk, chunk_how, port, pins, memory,
        kernels=dict(KERNEL_WORDS, triatt="torch" if plain else triatt_word(launch_cc())),
    )
    block.update(rankdata.hashseed_fields(os.environ))
    block["data_form"] = form
    block["wall_s"] = round(time.time() - t0, 1)
    rec0 = os.path.join(records, "rank0.json")  # Absent if rank 0 died before writing its record.
    lost_queries = set()
    if failed is not None and procs[failed]["rc"] > 0 and not os.path.isfile(rec0):  # Ended early, and not by a signal.
        with contextlib.suppress(OSError), open(os.path.join(records, "failed"), encoding="utf-8") as file:
            lost_queries = {*file.read().splitlines()} & due.paths.keys()
    man = (
        json.load(open(rec0, encoding="utf-8"))
        if os.path.isfile(rec0)
        else _manifest.build(
            None, command="pred", out_dir=a.output_dir, checkpoint=ckpt_info, runner_yaml=yml, det=det_level
        )
    )

    for note in man.get("notes") or []:
        log(f"NOTE {note}")
    shutil.rmtree(records, ignore_errors=True)
    rc0 = procs[0]["rc"]
    if block["reasons"] and block["reasons"][0].startswith(NGPU_MISMATCH):
        code, reason = EXIT_NOT_ACTIVE, "; ".join(block["reasons"])
        log(
            f"NOT ACTIVE: reason={block['reasons'][0]} (not all {world} ranks enabled sharding and joined the process "
            "group; running on fewer GPUs than requested is not supported)"
        )
    elif block["reasons"]:
        code, reason = (EXIT_FAIL if rc0 is None or rc0 <= 0 else rc0), "; ".join(block["reasons"])
    else:
        code, reason = (
            (rc0 if rc0 is not None else EXIT_FAIL),
            man.get("exit_rule", {}).get("reason", "exit code of rank 0"),
        )
    code, reason, man["templates"] = judge_templates(a, man, code, reason, block, (EXIT_OK,))
    block["exit_code"], block["reason"] = code, reason
    man["tp"] = block
    man["exit_code"] = code
    global _LAST_CENSUS
    _LAST_CENSUS = block
    if not block["reasons"]:
        remove_rank_copies(a.output_dir, world)
    peak = ", ".join(f"gpu{r['gpu']}={r['peak_mib']}" for r in block["ranks"])
    hostpeak = ", ".join(f"r{r['rank']}={r['host_rss_peak_mib']}" for r in block["ranks"])
    treepeak = ", ".join(f"r{r['rank']}={r['host_tree_peak_mib']}" for r in block["ranks"])
    if code or block["reasons"] or block["fallbacks"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(
            f"census world={world} ranks_alive={block['ranks_alive_at_exit']}/{world} "
            f"group={block['groups_reported']} shard_map={block['shard_map']} covers_N={block['shard_map_covers_N']} "
            f"ranks_identical={block['ranks_identical']} outputs_identical={block['outputs_identical']} "
            f"smi_peak_mib[{peak}] smi_max={block['peak_mib_max']} smi_sum={block['peak_mib_sum']} "
            f"host_rss_peak_mib[{hostpeak}] host_max={block['host_rss_peak_mib_max']} "
            f"host_sum={block['host_rss_peak_mib_sum']} host_method={block['host_rss_method']} "
            f"host_tree_peak_mib[{treepeak}] host_used_peak_mib={block['host_used_peak_mib']} "
            f"data_form={block.get('data_form')} peak_of_record_max={block['peak_of_record_mib_max']} "
            f"peak_of_record_sum={block['peak_of_record_mib_sum']} triatt_kernel={block['triatt_kernel']} "
            f"trimul_kernels={block['trimul_kernels']} fallbacks={fallbacks_word(block['fallbacks'])} "
            f"wall={block['wall_s']}s -> exit {code} ({reason})"
        )
    else:
        log(f"Results are in {a.output_dir}")
    if block["reasons"]:
        log("FAILED: " + " | ".join(block["reasons"]))
    if lost_queries and restart.stamps(named) != as_read:  # New sequences must not be sent to the MSA server.
        log("WARNING: the input files changed during the run, so its other queries were not tried.")
    elif lost_queries:
        from .cli import run_the_rest

        run_the_rest(a, due, lost_queries)
        log(f"FAILED: some queries failed, including {', '.join(sorted(lost_queries))}. See the errors above.")
    return code
