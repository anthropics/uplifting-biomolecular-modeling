"""Launch one worker process per GPU for multi-GPU runs in mode `big`."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import socket
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from . import MEMORY_MODE, RowpairRefused, SHARDING, check_n_gpu, refuse_unless_big, refuse_unless_visible
from .rankdata import HASHSEED_ENV, hash_seed, rankenv_line, ranks_env


def _tag(env=None) -> str:
    return (os.environ if env is None else env).get(ENV_TAG) or "rowpair"


def rankexit_line(tag: str, rank: int, exitcode: int, grace_s: Optional[float]) -> str:
    g = "none" if grace_s is None else f"{float(grace_s):g}"
    return f"[{tag}] RANKEXIT rank={int(rank)} exitcode={int(exitcode)} grace_s={g}"


__all__ = [
    "ENV_RANK", "ENV_WORLD", "ENV_LOCAL_RANK", "ENV_ADDR", "ENV_PORT", "ENV_LOG_DIR", "KILL_GRACE_S", "FAIL_GRACE_S",
    "RankFailed", "free_port", "rank_env", "new_store_path", "rank", "world_size", "local_rank", "rendezvous",
    "init_method", "is_output_rank", "device_census", "last_run", "run_sharded", "is_shown", "run_rank_processes",
    "rankexit_line", "ENV_NCCL_TIMEOUT", "ENV_STORE",
]

ENV_RANK = "ROWPAIR_RANK"
ENV_WORLD = "ROWPAIR_WORLD"
ENV_LOCAL_RANK = "ROWPAIR_LOCAL_RANK"
ENV_ADDR = "ROWPAIR_ADDR"
ENV_PORT = "ROWPAIR_PORT"
ENV_LOG_DIR = "ROWPAIR_LOG_DIR"
ENV_TAG = "ROWPAIR_TAG"
ENV_NCCL_TIMEOUT = "ROWPAIR_NCCL_TIMEOUT_S"
# Path of this run's file:// rendezvous store.
# A file store on one node avoids racing other processes for a free TCP port.
ENV_STORE = "ROWPAIR_STORE"
TORCHRUN_NAMES = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
KILL_GRACE_S = 10.0  # Seconds between SIGTERM and SIGKILL when tearing down ranks.
FAIL_GRACE_S = 60.0  # Seconds that `run_rank_processes` waits for the other ranks after one exits with an error code.
POLL_S = 0.5
MIXED_MEM_TOL = 0.10  # Maximum relative difference in total memory between the GPUs in a run.


class RankFailed(RuntimeError):
    """Raised when a rank fails or times out, after all ranks have stopped."""

    def __init__(self, event: str, rank: int, exitcode: Optional[int], detail: str = "", log: Optional[str] = None):
        self.event, self.rank, self.exitcode, self.detail, self.log = (
            str(event),
            int(rank),
            exitcode,
            str(detail or ""),
            log,
        )
        super().__init__(
            f"rowpair {self.event}: rank={self.rank} exitcode={self.exitcode}"
            + (f" log={self.log}" if log else "")
            + (f"\n{self.detail}" if self.detail else "")
        )


def _env_first(names, default: int) -> int:
    for name in names:
        v = os.environ.get(name, "")
        if v.strip():
            return int(v)
    return int(default)


def rank() -> int:
    """Return this process's rank from `ROWPAIR_RANK`, ignoring torchrun's `RANK`."""
    return _env_first((ENV_RANK,), 0)


def world_size() -> int:
    return _env_first((ENV_WORLD,), 1)


def local_rank() -> int:
    return _env_first((ENV_LOCAL_RANK,), rank())


def rendezvous() -> tuple:
    addr = os.environ.get(ENV_ADDR) or "127.0.0.1"
    port = _env_first((ENV_PORT,), 29500)
    return addr, port


def init_method() -> str:
    store = os.environ.get(ENV_STORE, "").strip()
    if store:
        return "file://" + os.path.abspath(store)
    addr, port = rendezvous()
    return f"tcp://{addr}:{int(port)}"


def is_output_rank() -> bool:
    return rank() == 0


def new_store_path() -> str:
    """Return a fresh node-local path for the file:// rendezvous store.

    The log directory is avoided because it may be a network mount with unreliable file locking.
    """
    d = tempfile.mkdtemp(prefix="rowpair_store_")
    return os.path.abspath(os.path.join(d, "c10d_store"))


def free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def rank_env(
    r: int,
    world: int,
    port: int,
    *,
    addr: str = "127.0.0.1",
    log_dir: Optional[str] = None,
    base: Optional[Mapping[str, str]] = None,
    isolate_device: Optional[int] = None,
    local: Optional[int] = None,
    torchrun_names: bool = False,
    store: Optional[str] = None,
    cpu_threads=None,
) -> Dict[str, str]:
    """Return the environment for rank `r`.

    torchrun's variables such as `RANK` are set only if `torchrun_names=True`, because they make
    frameworks like PyTorch Lightning split the inputs across ranks.
    """
    env, _hashseed_word = ranks_env(os.environ if base is None else base, world)
    loc = int(r if local is None else local)
    if isolate_device is not None:
        vis = [
            d
            for d in env.get("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "")).split(",")
            if d.strip()
        ]
        env["CUDA_VISIBLE_DEVICES"] = vis[int(isolate_device)] if vis else str(int(isolate_device))
        loc = 0
    env.update(
        {ENV_RANK: str(r), ENV_WORLD: str(world), ENV_LOCAL_RANK: str(loc), ENV_ADDR: str(addr), ENV_PORT: str(port)}
    )
    if store:
        env[ENV_STORE] = str(store)
    if torchrun_names:
        env.update(
            {
                "RANK": str(r),
                "WORLD_SIZE": str(world),
                "LOCAL_RANK": str(loc),
                "LOCAL_WORLD_SIZE": str(world),
                "MASTER_ADDR": str(addr),
                "MASTER_PORT": str(port),
            }
        )
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    if log_dir:
        env[ENV_LOG_DIR] = str(log_dir)
    from .dist import ENV_RANK_THREADS, rank_thread_env

    spec = cpu_threads
    if spec is None:
        spec = (os.environ if base is None else base).get(ENV_RANK_THREADS, os.environ.get(ENV_RANK_THREADS))
    delta = rank_thread_env(spec, world)
    if delta:
        env.update(delta)
    elif cpu_threads is not None and ENV_RANK_THREADS in env:
        env[ENV_RANK_THREADS] = "inherit"
    return env


def device_census(devices: Sequence[int], allow_mixed: bool = False) -> List[dict]:
    """Return the properties of `devices`, rejecting mixed GPUs unless `allow_mixed`."""
    from ._torch import torch

    out = []
    for i in devices:
        p = torch.cuda.get_device_properties(int(i))
        out.append(
            {
                "index": int(i),
                "name": str(p.name),
                "capability": f"sm{p.major}{p.minor}",
                "total_gib": round(p.total_memory / 2**30, 1),
            }
        )
    if out and not allow_mixed:
        caps = {d["capability"] for d in out}
        mems = [d["total_gib"] for d in out]
        if len(caps) > 1 or (max(mems) - min(mems)) > MIXED_MEM_TOL * max(mems):
            desc = ",".join(
                f"{d['index']}:{d['name'].replace(' ', '_')}:{d['capability']}:{d['total_gib']}GiB" for d in out
            )
            raise RowpairRefused(
                f"all GPUs of an n_gpu run must have the same compute capability and similar memory size, got {desc}"
            )
    return out


def _log_dir(log_dir: Optional[str]) -> str:
    d = log_dir or os.environ.get(ENV_LOG_DIR) or tempfile.mkdtemp(prefix="rowpair_ranks_")
    os.makedirs(d, exist_ok=True)
    return d


def _tail(path: Optional[str], lines: int = 40) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-lines:])
    except OSError:
        return ""


def _exit_with_parent(ppid: int, poll_s: float = 1.0) -> None:
    """Start a thread that exits this worker when its parent dies."""
    import threading

    def watch():
        while True:
            if os.getppid() != ppid:
                os._exit(70)
            time.sleep(poll_s)

    threading.Thread(target=watch, name="rowpair-parent-watch", daemon=True).start()


def _pdeathsig():
    """On Linux, send SIGTERM to the rank subprocess when the launcher dies."""
    try:
        import ctypes
        import signal

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
    except Exception:  # noqa: BLE001
        pass


class _TensorBytes:
    __slots__ = ("b",)

    def __init__(self, b: bytes):
        self.b = b


def _hostify(obj, lever: str = "rowpair"):
    """Serialize tensors to bytes so the result outlives the worker process."""
    from ._torch import real_torch

    torch = real_torch()
    if isinstance(obj, torch.Tensor):
        import io

        buf = io.BytesIO()
        torch.save(obj.detach().cpu().contiguous(), buf)
        return _TensorBytes(buf.getvalue())
    if isinstance(obj, dict):
        return {k: _hostify(v, lever) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_hostify(v, lever) for v in obj)
    return obj


def _unhostify(obj):
    if isinstance(obj, _TensorBytes):
        import io
        from ._torch import real_torch

        return real_torch().load(io.BytesIO(obj.b), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        return {k: _unhostify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unhostify(v) for v in obj)
    return obj


def _worker(
    r: int,
    world: int,
    env: Dict[str, str],
    entry: Callable,
    args: tuple,
    kwargs: dict,
    backend: Optional[str],
    nccl_timeout_s: float,
    device_index: int,
    result_q,
    log_dir: str,
) -> None:
    """Run rank `r` of `run_sharded` in a freshly spawned interpreter."""
    os.environ.update(env)
    _exit_with_parent(os.getppid())
    from .dist import ENV_RANK_THREADS

    if str(env.get(ENV_RANK_THREADS, "")).strip():
        from .dist import apply_rank_threads

        apply_rank_threads(env[ENV_RANK_THREADS], local_world=world)
    log_path = os.path.join(log_dir, f"rank{r}.log")
    if r != 0:  # Ranks > 0 send all output, including C-level fds 1 and 2, to their log.
        fh = open(log_path, "a", buffering=1, encoding="utf-8")
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(fh.fileno(), 1)
        os.dup2(fh.fileno(), 2)
        sys.stdout = fh
        sys.stderr = fh
    import threading
    from ...host.coldstart import fast_exit
    from .dist import destroy, exit_code, init_from_env

    t0 = time.monotonic()
    try:
        init_from_env(backend=backend, timeout_s=nccl_timeout_s, device_index=device_index)
        out = entry(*args, **kwargs)
        from .evidence import memstats_line, schedule_line

        print(schedule_line(_tag(), r, world), flush=True)
        ms = memstats_line(_tag(), r, world)
        if ms:
            print(ms, flush=True)
        if r == 0:
            result_q.put(("result", 0, (_hostify(out), round(time.monotonic() - t0, 3))))
        else:
            result_q.put(("done", r, round(time.monotonic() - t0, 3)))
        exit_code(0)  # Record success so that `destroy()` waits without a timeout.
    except BaseException as exc:  # noqa: BLE001
        exit_code(1)
        tb = traceback.format_exc()
        try:
            result_q.put(("error", r, f"{type(exc).__name__}: {exc}\n{tb}"))
        except Exception:  # noqa: BLE001
            pass
        sys.stderr.write(tb)
        sys.stderr.flush()
        raise
    finally:
        try:
            destroy()
        except Exception:  # noqa: BLE001
            pass
    # Skip Python finalization, which can abort and make a successful rank look failed.
    threading._shutdown()  # Join non-daemon threads and executors, which `fast_exit` would skip.
    fast_exit(0)


_LAST_RUN: List[dict] = []


def last_run() -> List[dict]:
    return [dict(r) for r in _LAST_RUN]


def run_sharded(
    n_gpu,
    entry: Callable[..., Any],
    *args,
    mode: Optional[str] = MEMORY_MODE,
    backend: Optional[str] = None,
    nccl_timeout_s: float = 1800.0,
    run_timeout_s: Optional[float] = None,
    finish_grace_s: Optional[float] = 600.0,
    devices: Optional[Sequence[int]] = None,
    log_dir: Optional[str] = None,
    visible: Optional[int] = None,
    cpu_ok: bool = False,
    allow_mixed: bool = False,
    torchrun_names: bool = False,
    return_records: bool = False,
    **kwargs,
) -> Any:
    """Run `entry(*args, **kwargs)` on `n_gpu` ranks and return rank 0's value.

    `entry` must be a module-level function, as `spawn` requires. With several GPUs, tensors in the
    result are moved to CPU.
    """
    P = refuse_unless_big(n_gpu, mode)
    if P == 1:
        del _LAST_RUN[:]
        out = entry(*args, **kwargs)
        return (out, []) if return_records else out
    if not cpu_ok:
        refuse_unless_visible(P, visible)
    if devices is not None:
        devices = [int(d) for d in devices]
        if len(devices) != P:
            raise RowpairRefused(f"devices={devices}: {P} entries required for n_gpu={P}")
    else:
        devices = list(range(P))
    if not cpu_ok:
        device_census(devices, allow_mixed=allow_mixed)
    from ._torch import torch

    mp = torch.multiprocessing.get_context("spawn")
    sys.stderr.write(rankenv_line(_tag(), os.environ, P) + "\n")
    sys.stderr.flush()
    seed, had_seed = hash_seed(os.environ)[0], os.environ.get(HASHSEED_ENV)
    # Spawned workers read the hash seed from this environment at startup. All ranks share one seed,
    # since featurization can depend on hash order.
    os.environ[HASHSEED_ENV] = seed
    port = free_port()
    store = new_store_path()
    ldir = _log_dir(log_dir)
    result_q = mp.SimpleQueue()
    procs = []
    t0 = time.monotonic()
    try:
        for r in range(P):
            env = rank_env(
                r,
                P,
                port,
                log_dir=ldir,
                base={HASHSEED_ENV: seed},
                local=devices[r],
                torchrun_names=torchrun_names,
                store=store,
            )
            p = mp.Process(
                target=_worker,
                args=(
                    r, P, env, entry, tuple(args), dict(kwargs), backend, float(nccl_timeout_s), devices[r],
                    result_q, ldir,
                ),
                daemon=False,
                name=f"rowpair-rank{r}",
            )
            p.start()
            procs.append(p)
    finally:
        if had_seed is None:
            os.environ.pop(HASHSEED_ENV, None)
        else:
            os.environ[HASHSEED_ENV] = had_seed
    result = None
    have_result = False
    first_error = None
    walls: Dict[int, float] = {}
    first_done_t = None

    def drain():
        nonlocal result, have_result, first_error, first_done_t
        while not result_q.empty():
            kind, r, payload = result_q.get()
            if kind == "result":
                (result, walls[0]), have_result = (_unhostify(payload[0]), payload[1]), True
            elif kind == "done":
                walls[int(r)] = payload
            elif kind == "error" and first_error is None:
                first_error = RankFailed("rank_failed", int(r), None, payload, os.path.join(ldir, f"rank{r}.log"))
            if kind in ("result", "done") and first_done_t is None:
                first_done_t = time.monotonic()

    try:
        while True:
            drain()
            for r, p in enumerate(procs):
                if p.exitcode not in (None, 0) and first_error is None:
                    first_error = RankFailed(
                        "rank_failed",
                        r,
                        p.exitcode,
                        _tail(os.path.join(ldir, f"rank{r}.log")),
                        os.path.join(ldir, f"rank{r}.log"),
                    )
            if first_error is not None:
                break
            if all(p.exitcode is not None for p in procs):
                break
            now = time.monotonic()
            live = [r for r, p in enumerate(procs) if p.exitcode is None]
            if run_timeout_s is not None and now - t0 > float(run_timeout_s):
                first_error = RankFailed(
                    "rank_timeout",
                    live[0] if live else 0,
                    None,
                    f"run_timeout_s={float(run_timeout_s):g} exceeded",
                    os.path.join(ldir, f"rank{live[0] if live else 0}.log"),
                )
                break
            if finish_grace_s is not None and first_done_t is not None and now - first_done_t > float(finish_grace_s):
                lag = [r for r in live if r not in walls] or live
                first_error = RankFailed(
                    "rank_timeout",
                    lag[0] if lag else 0,
                    None,
                    f"finish_grace_s={float(finish_grace_s):g} exceeded after the first rank finished",
                    os.path.join(ldir, f"rank{lag[0] if lag else 0}.log"),
                )
                break
            time.sleep(POLL_S)
    finally:
        _teardown(procs)
    drain()  # Collect a result that rank 0 posted just before it exited.
    wall = round(time.monotonic() - t0, 3)
    records = []
    for r, p in enumerate(procs):
        rec = {
            "rank": r,
            "ok": p.exitcode == 0 and (r in walls),
            "exitcode": p.exitcode,
            "wall_s": walls.get(r, wall),
            "log": os.path.join(ldir, f"rank{r}.log"),
            "error": None,
        }
        if first_error is not None and first_error.rank == r:
            rec["error"] = first_error.event
        elif p.exitcode != 0:
            rec["error"] = "rank_failed" if p.exitcode not in (None, -signal.SIGTERM, -signal.SIGKILL) else "torn_down"
        records.append(rec)
    _LAST_RUN[:] = records
    if first_error is not None:
        raise first_error
    bad = [(r, p.exitcode) for r, p in enumerate(procs) if p.exitcode != 0]
    if bad:
        r, code = bad[0]
        raise RankFailed(
            "rank_failed", r, code, _tail(os.path.join(ldir, f"rank{r}.log")), os.path.join(ldir, f"rank{r}.log")
        )
    if not have_result:
        raise RankFailed(
            "rank_failed",
            0,
            procs[0].exitcode,
            "rank 0 exited without returning a result",
            os.path.join(ldir, "rank0.log"),
        )
    return (result, records) if return_records else result


def _teardown(procs) -> None:
    live = [p for p in procs if p.is_alive()]
    for p in live:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    t0 = time.monotonic()
    for p in procs:
        rem = max(0.0, KILL_GRACE_S - (time.monotonic() - t0))
        p.join(rem)
    for p in procs:
        if p.is_alive():
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass
            p.join(KILL_GRACE_S)


_STATUS_LINE = re.compile(
    r"(\[[^]]*\] )?\[(residency|live|park|pool|templ|conf|diffusion|ln_guard|data|sample_loop|writer)\] (?!statistics .*(stock:|engine:\D)|.*bias cache off)"
    r"|(\[[^]]*\] )?\[feats\] (batch sync|.*(feats_status=ok|ranks_identical=True|ranks_equal=yes))"
    r"|\[rowpair r0\] (checksum.*=True|process group ready|trunk done|\[confidence\] (N=|done)"
    r"|\[model\] (data_form=|installed|sampling start|roll-out entry|sampler exit))"
    r"|\[rowpair\] msa_host|\[opt_core.rowpair\] trimul_rows SERVE|\[tp_rowpair"
    r"|(\[[^]]*\] )+((SCHEDULE|MEMSTATS|STRUCT|TRIATT|TRIMUL|LEVER|PHASE-NOTE) |noise_sync=|allocator peak:"
    r"|TP-DIFF (?!.*(stock:|engine:\D|fit:off))|ROWPAIR event=(feats .* digest=|msa_host_hold|trunk_cycle|zres_)"
    r"|rowpair (rank:|fold N=|feats: .*feats_status=ok))"
)
_PROBLEM = re.compile(r"(?i)failed|falling back|fell back|warning|error:")


def is_shown(line: str) -> bool:
    """Return whether to print a rank 0 log line, hiding routine status lines unless verbose."""
    from ... import report

    return report.is_shown(line) or not _STATUS_LINE.match(line) or bool(_PROBLEM.search(line))


def run_rank_processes(
    n_gpu,
    argv: Optional[Sequence[str]] = None,
    *,
    argv_of: Optional[Callable[[int], Sequence[str]]] = None,
    mode: Optional[str] = MEMORY_MODE,
    env: Optional[Mapping[str, str]] = None,
    log_dir: Optional[str] = None,
    isolate_devices: bool = False,
    devices: Optional[Sequence[int]] = None,
    run_timeout_s: Optional[float] = None,
    finish_grace_s: Optional[float] = 600.0,
    fail_grace_s: Optional[float] = FAIL_GRACE_S,
    nccl_timeout_s: Optional[float] = None,
    on_line: Optional[Callable[[str], None]] = None,
    visible: Optional[int] = None,
    cpu_ok: bool = False,
    allow_mixed: bool = False,
    torchrun_names: bool = False,
    what: str = "rowpair rank",
) -> List[dict]:
    """Run one command line per rank and return the per-rank records.

    Raises `RankFailed` if any rank fails or times out.
    """
    import signal
    import subprocess
    import threading

    P = refuse_unless_big(n_gpu, mode)
    if argv is None and argv_of is None:
        raise ValueError("run_rank_processes: argv or argv_of is required")
    base = os.environ if env is None else env
    ldir = _log_dir(log_dir)
    if P == 1:
        from ...process import run_logged

        cmd = list(argv if argv is not None else argv_of(0))
        log = os.path.join(ldir, "rank0.log")
        r = run_logged(cmd, timeout_s=run_timeout_s, on_line=on_line, log_path=log, what=what, env=dict(base))
        rec = {"rank": 0, "argv": cmd, "rc": r.rc, "wall_s": round(r.wall_s, 3), "log": log, "ok": r.ok}
        if r.error:
            rec.update(error=r.error, reason=r.reason)
        del _LAST_RUN[:]
        if not r.ok:
            raise RankFailed("rank_timeout" if r.timed_out else "rank_failed", 0, r.rc, _tail(log), log)
        return [rec]
    if not cpu_ok:
        refuse_unless_visible(P, visible)
    devs = [int(d) for d in devices] if devices is not None else list(range(P))
    if len(devs) != P:
        raise RowpairRefused(f"devices={devs}: {P} entries required for n_gpu={P}")
    if not cpu_ok:
        device_census(devs, allow_mixed=allow_mixed)
    if not (base.get(HASHSEED_ENV) or "0").strip().isdigit() or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(rankenv_line(_tag(base), base, P) + "\n")
    sys.stderr.flush()
    port = free_port()
    store = new_store_path()
    procs, logs, fhs = [], [], []
    t0 = time.monotonic()
    for r in range(P):
        cmd = list(argv if argv is not None else argv_of(r))
        renv = rank_env(
            r,
            P,
            port,
            log_dir=ldir,
            base=base,
            isolate_device=(devs[r] if isolate_devices else None),
            local=(None if isolate_devices else devs[r]),
            torchrun_names=torchrun_names,
            store=store,
        )
        if nccl_timeout_s is not None:
            renv[ENV_NCCL_TIMEOUT] = str(float(nccl_timeout_s))
        log = os.path.join(ldir, f"rank{r}.log")
        fh = open(log, "w", encoding="utf-8")
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE if r == 0 else fh,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            start_new_session=True,
            env=renv,
            preexec_fn=_pdeathsig,
        )
        procs.append((r, cmd, p))
        logs.append(log)
        fhs.append(fh)

    def pump():
        r0 = procs[0][2]
        for ln in r0.stdout:
            with contextlib.suppress(OSError):  # Keep draining, or rank 0 blocks on a full pipe.
                fhs[0].write(ln)
                fhs[0].flush()
            with contextlib.suppress(OSError):
                if on_line is not None:
                    on_line(ln)

    reader = threading.Thread(target=pump, name="rowpair-rank0-transcript", daemon=True)
    reader.start()
    first = None
    failed = None  # First rank that exited non-zero without being killed: (event, rank, exitcode).
    failed_at = None
    finished: Dict[int, float] = {}
    try:
        while True:
            codes = [p.poll() for _, _, p in procs]
            now = time.monotonic()
            for (r, _, _), c in zip(procs, codes):
                if c is not None and r not in finished:
                    finished[r] = now
            exited = sorted((finished[r], r, c) for (r, _, _), c in zip(procs, codes) if c is not None and 0 < c <= 128)
            if exited and failed is None:
                failed_at, r, c = exited[0]
                failed = ("rank_failed", r, c)
                grace = fail_grace_s if fail_grace_s is not None else finish_grace_s
                sys.stderr.write(rankexit_line(_tag(base), r, c, grace) + "\n")
                sys.stderr.flush()
            killed = [(r, c) for (r, _, _), c in zip(procs, codes) if c is not None and (c < 0 or c > 128)]
            if killed and first is None:
                first = failed or ("rank_failed",) + killed[0]
            if first is not None or all(c is not None for c in codes):
                break
            live = [r for (r, _, _), c in zip(procs, codes) if c is None]
            if run_timeout_s is not None and now - t0 > float(run_timeout_s):
                first = failed or ("rank_timeout", live[0] if live else 0, None)
                break
            if failed is not None:
                grace = fail_grace_s if fail_grace_s is not None else finish_grace_s
                if grace is not None and now - failed_at > float(grace):
                    first = failed
                    break
            elif finish_grace_s is not None and finished and now - min(finished.values()) > float(finish_grace_s):
                first = ("rank_timeout", live[0] if live else 0, None)
                break
            time.sleep(POLL_S)
        if first is None and failed is not None:
            first = failed
    finally:
        for _, _, p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass
        t1 = time.monotonic()
        for _, _, p in procs:
            try:
                p.wait(max(0.0, KILL_GRACE_S - (time.monotonic() - t1)))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                p.wait()
        reader.join(KILL_GRACE_S)
        for fh in fhs:
            with contextlib.suppress(OSError):
                fh.close()
    wall = round(time.monotonic() - t0, 3)
    recs = [
        {
            "rank": r,
            "argv": cmd,
            "rc": p.returncode,
            "wall_s": round(finished.get(r, time.monotonic()) - t0, 3),
            "log": logs[r],
            "ok": p.returncode == 0,
            "error": None,
        }
        for r, cmd, p in procs
    ]
    for rec in recs:
        if first is not None and rec["rank"] == first[1]:
            rec["error"] = first[0]
        elif rec["rc"] != 0:
            rec["error"] = "rank_failed" if rec["rc"] not in (None, -signal.SIGTERM, -signal.SIGKILL) else "torn_down"
    _LAST_RUN[:] = [{k: v for k, v in rec.items() if k != "argv"} for rec in recs]
    if first is not None:
        ev, r, c = first
        raise RankFailed(ev, r, c, _tail(logs[r]), logs[r])
    bad = [rec for rec in recs if not rec["ok"]]
    if bad:
        raise RankFailed("rank_failed", bad[0]["rank"], bad[0]["rc"], _tail(bad[0]["log"]), bad[0]["log"])
    return recs
