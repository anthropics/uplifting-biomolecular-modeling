"""Write prediction files in a worker while the next item runs.

The writer callback `openfold3.core.runners.writer.OF3OutputWriter.on_predict_batch_end` writes
outputs on the main thread between items. This module re-states `on_predict_batch_end` so that items
are copied to host memory and written in order by one worker process or thread. It keeps upstream's
bookkeeping code verbatim. Files are still written by upstream's `write_all_outputs`, so output
bytes are unchanged. `timing.json` no longer includes the write time of items that the
worker writes.
"""

from __future__ import annotations

import atexit
import hashlib
import inspect
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

from opt_core.of3_scripts import in_a_script
from opt_core.of3_users_code import all_own

CONFIGURABLE = ("PREFIX", "ENV", "ENV_ROUTE", "M_WRITER", "WRITER_CLASS", "QUEUE_MAX", "DIGESTS", "CHILD_CENSUS")
PREFIX = "[of3-opt/writer_overlap]"
ENV = ""
ENV_ROUTE = ""
M_WRITER = ""
WRITER_CLASS = "OF3OutputWriter"
QUEUE_MAX = 2
DIGESTS: Dict[str, Tuple[str, ...]] = {}  # Accepted sha256[:16] of the upstream method source. Empty skips the check.
CHILD_CENSUS: List[Tuple[str, Any, Any]] = []
VALUES = ("1",)
ROUTES = ("process", "thread", "sync")
MARK = "_of3opt_writer_overlap"

STATE: Dict[str, Any] = {
    "installed": False, "state": "off", "reason": "", "route": "process", "patched": 0, "items": 0,
    "overlapped": 0, "inline": {}, "host_copy_s": 0.0, "wait_s": 0.0, "drain_s": 0.0, "write_s": 0.0,
    "failed": 0, "worker": "-", "digest": {},
}
ORIG: Dict[str, Any] = {}
_WORKER: Dict[str, Any] = {"obj": None, "writer": None, "seq": 0}
_LOCK = threading.Lock()
_ATEXIT = {"registered": False}


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def route(environ=None) -> str:
    environ = os.environ if environ is None else environ
    v = ((environ.get(ENV_ROUTE) if ENV_ROUTE else "") or "").strip() or "process"
    if v not in ROUTES:
        raise ValueError(f"{ENV_ROUTE}={v!r} is not one of {'|'.join(ROUTES)}")
    return v


def serving() -> bool:
    return bool(STATE["installed"]) and STATE["state"] == "on"


def census_line() -> str:
    inl = ",".join("%s:%d" % kv for kv in sorted(STATE["inline"].items())) or "none"
    return (
        f"{PREFIX} LEVER name=writer_overlap state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" route={STATE['route']} items={STATE['items']} overlapped={STATE['overlapped']} inline={inl} "
        f"host_copy_s={STATE['host_copy_s']:.2f} wait_s={STATE['wait_s']:.2f} drain_s={STATE['drain_s']:.2f} "
        f"write_s={STATE['write_s']:.2f} write_exc={STATE['failed']} worker={STATE['worker']}"
    )


def digest(fn) -> str:
    # inspect.getsource follows `__wrapped__`, so a wrapped method would hash as its original source.
    if hasattr(fn, "__wrapped__"):
        return "wrapped"
    import textwrap

    try:
        return hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode()).hexdigest()[:16]
    except (OSError, TypeError):
        return "unreadable"


class _T:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a


def _host(t):
    """Copy a tensor to host numpy, casting rank >= 2 tensors to float as the writer does."""
    h = t.detach().cpu()
    if len(h.shape) > 1:
        h = h.float()
    return _T((h if h.is_contiguous() else h.contiguous()).numpy())


def to_host(x):
    import torch

    if isinstance(x, torch.Tensor):
        return _host(x)
    if isinstance(x, dict):
        return {k: to_host(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_host(v) for v in x)
    return x


def from_host(x):
    if isinstance(x, _T):
        import torch

        return torch.from_numpy(x.a)
    if isinstance(x, dict):
        return {k: from_host(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(from_host(v) for v in x)
    return x


# Batch fields that `write_all_outputs` reads when `write_features` is off.
BATCH_KEYS = ("atom_array", "seed", "query_id")


def make_job(seq: int, batch: dict, outputs: dict, confidence_scores: dict):
    b = {k: to_host(batch[k]) for k in BATCH_KEYS if k in batch}
    o = {"atom_positions_predicted": to_host(outputs["atom_positions_predicted"])}
    c = to_host(confidence_scores)
    return (seq, b, o, c)


def run_job(writer, job) -> tuple:
    seq, b, o, c = job
    t = time.perf_counter()
    qids = list(b.get("query_id") or [])
    try:
        writer.write_all_outputs(batch=from_host(b), outputs=from_host(o), confidence_scores=from_host(c))
        ok, err = True, None
    except Exception:  # noqa: BLE001
        # Repeats OpenFold3's catch-all around this call. Upstream logs the exception and records the failure.
        ok, err = False, traceback.format_exc()
    return (seq, ok, qids, err, time.perf_counter() - t)


def _delta(before: dict, after: dict) -> dict:
    out = {}
    for k, v in after.items():
        b = before.get(k)
        if isinstance(v, (int, float)) and isinstance(b, (int, float)):
            if v != b:
                out[k] = v - b
        elif isinstance(v, dict):
            d = {
                kk: vv - (b or {}).get(kk, 0)
                for kk, vv in v.items()
                if isinstance(vv, (int, float)) and vv != (b or {}).get(kk, 0)
            }
            if d:
                out[k] = d
    return out


class WorkerDied(RuntimeError):
    pass


class ThreadWorker:
    kind = "thread"

    def __init__(self, writer):
        import queue

        self.writer = writer
        self.q = queue.Queue()
        self.results: list = []
        self.inflight = 0
        self.cv = threading.Condition()
        self.t = threading.Thread(target=self._loop, name="of3opt-writer", daemon=True)
        self.t.start()

    def _loop(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            res = run_job(self.writer, job) + ({},)
            with self.cv:
                self.results.append(res)
                self.inflight -= 1
                self.cv.notify_all()

    def submit(self, job) -> None:
        with self.cv:
            while self.inflight >= QUEUE_MAX:
                if not self.t.is_alive():
                    raise WorkerDied("writer thread is not alive")
                self.cv.wait(timeout=1.0)
            self.inflight += 1
        self.q.put(job)

    def collect(self) -> list:
        with self.cv:
            r, self.results = self.results, []
        return r

    def drain(self) -> list:
        with self.cv:
            while self.inflight > 0:
                if not self.t.is_alive():
                    raise WorkerDied("writer thread is not alive")
                self.cv.wait(timeout=1.0)
        return self.collect()

    def unacknowledged(self) -> list:
        return []

    def close(self) -> None:
        self.q.put(None)
        self.t.join(timeout=60)

    def ident(self) -> str:
        return "thread"


CLOSE_JOIN_S = 30.0
TERM_JOIN_S = 10.0


def _child_main(jobq, resq, snapshots) -> None:  # Writer loop for the forked child, which does not use the GPU.
    import signal

    for name in ("SIGTERM", "SIGHUP"):  # Restore default handlers so that the parent's terminate() ends this child.
        try:
            signal.signal(getattr(signal, name), signal.SIG_DFL)
        except (AttributeError, OSError, ValueError):
            pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        import torch

        torch.set_num_threads(1)  # Keep torch single-threaded so that this forked child starts no OpenMP threads.
    except Exception:  # noqa: BLE001
        pass
    writer = _WORKER["writer"]
    jobq._writer.close()  # Close the write end so reads fail if the parent dies.
    while True:
        try:
            job = jobq.get()
        except (EOFError, OSError):
            break
        if job is None:
            break
        before = {n: f() for n, f in snapshots}
        res = run_job(writer, job)
        delta = {}
        for n, f in snapshots:
            try:
                d = _delta(before[n], f())
            except Exception:  # noqa: BLE001
                d = {}
            if d:
                delta[n] = d
        resq.put(res + (delta,))
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


class ProcessWorker:
    kind = "process"

    def __init__(self, writer):
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        _WORKER["writer"] = writer
        self.jobq = ctx.SimpleQueue()
        self.resq = ctx.SimpleQueue()
        self.inflight: Dict[int, tuple] = {}
        self.results: list = []
        snaps = [(n, s) for (n, s, _m) in CHILD_CENSUS]
        self.p = ctx.Process(target=_child_main, args=(self.jobq, self.resq, snaps), name="of3opt-writer", daemon=True)
        self.p.start()
        self.jobq._reader.close()  # Close the read end so sends fail if the child dies.

    def _pump(self, block: bool) -> None:
        got = False
        while True:
            ready = self.resq._reader.poll(1.0 if (block and not got) else 0)
            if ready:
                res = self.resq.get()
                self.inflight.pop(res[0], None)
                self.results.append(res)
                got = True
                continue
            if not block or got:
                return
            if not self.p.is_alive():
                raise WorkerDied(f"writer process {self.p.pid} exited with {self.p.exitcode}")

    def submit(self, job) -> None:
        self._pump(block=False)
        while len(self.inflight) >= QUEUE_MAX:
            self._pump(block=True)
        if not self.p.is_alive():
            raise WorkerDied(f"writer process {self.p.pid} exited with {self.p.exitcode}")
        self.inflight[job[0]] = job
        try:
            self.jobq.put(job)
        except BaseException:
            self.inflight.pop(job[0], None)  # Drop the unqueued job, since the caller writes it inline.
            raise

    def collect(self) -> list:
        self._pump(block=False)
        r, self.results = self.results, []
        return r

    def drain(self) -> list:
        while self.inflight:
            self._pump(block=True)
        return self.collect()

    def unacknowledged(self) -> list:
        jobs = [self.inflight[k] for k in sorted(self.inflight)]
        self.inflight.clear()
        return jobs

    def close(self) -> None:
        try:
            self.jobq.put(None)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.p.join(timeout=CLOSE_JOIN_S)
            if self.p.is_alive():
                self.p.terminate()
                self.p.join(timeout=TERM_JOIN_S)
            if self.p.is_alive():
                self.p.kill()
                self.p.join(timeout=TERM_JOIN_S)
        except Exception:  # noqa: BLE001
            pass

    def ident(self) -> str:
        return str(self.p.pid)


def _apply_results(writer, results: list) -> None:
    """Record results acknowledged by the writer worker.

    Restates the bookkeeping of OpenFold3's on_predict_batch_end for each item: success_count,
    failed_count, failed_queries and the logged failure.
    """
    import logging

    logger = logging.getLogger(M_WRITER)
    merges = {n: m for (n, _s, m) in CHILD_CENSUS}
    for seq, ok, qids, err, secs, delta in sorted(results, key=lambda r: r[0]):
        if ok:
            writer.success_count += 1
        else:
            writer.failed_count += 1
            writer.failed_queries.extend(qids)
            STATE["failed"] += 1
            logger.error(f"Failed to write predictions for query_id(s) {', '.join(qids)}:\n{err}")
        STATE["write_s"] += secs
        for n, d in (delta or {}).items():
            try:
                merges[n](d)
            except Exception:  # noqa: BLE001
                pass


def _users_code(writer, trainer) -> bool:
    if not all(
        type(x).__module__.startswith(("openfold3", "pytorch_lightning."))
        for x in (writer, *getattr(trainer, "callbacks", ()))
    ):
        return True
    # Skip `log` and `log_dict`, which come from Lightning.
    return not all_own(
        [
            x
            for owner in (writer, type(writer), sys.modules[M_WRITER])
            for name, x in vars(owner).items()
            if name not in ("log", "log_dict")
        ],
        set(),
    )


def _inline(writer, batch, outputs, confidence_scores, reason: str) -> None:
    """Write one item synchronously and record the reason.

    Restates OpenFold3's code, with its try/except and bookkeeping verbatim.
    """
    import logging

    logger = logging.getLogger(M_WRITER)
    _count(STATE["inline"], reason)
    t = time.perf_counter()
    try:
        writer.write_all_outputs(batch=batch, outputs=outputs, confidence_scores=confidence_scores)
        writer.success_count += 1
    except Exception as e:  # noqa: BLE001
        writer.failed_count += 1
        writer.failed_queries.extend(batch["query_id"])
        logger.exception(f"Failed to write predictions for query_id(s) {', '.join(batch['query_id'])}: {e}")
    STATE["write_s"] += time.perf_counter() - t


def _rerun_inline(writer, jobs: list, reason: str) -> None:
    for job in jobs:
        seq, b, o, c = job
        _inline(writer, from_host(b), from_host(o), from_host(c), reason)


def _demote(why: str) -> None:
    if STATE["route"] != "sync":
        _log(
            f"Cannot use the background writer ({why}). Falling back to writing the remaining outputs, including "
            "those in flight, in the main process (route=sync)."
        )
        STATE["route"] = "sync"
        STATE["reason"] = ("demoted:" + why.split(":")[0].replace(" ", "_"))[:60]


def _worker_for(writer):
    w = _WORKER["obj"]
    if w is not None and _WORKER["writer"] is writer:
        return w
    if w is not None:
        drain(_WORKER["writer"])
        w.close()
    _WORKER["writer"] = writer
    _WORKER["obj"] = ProcessWorker(writer) if STATE["route"] == "process" else ThreadWorker(writer)
    STATE["worker"] = _WORKER["obj"].ident()
    # Exit handlers run in reverse order, so this one runs before multiprocessing stops the child.
    atexit.register(_atexit)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"worker started: route={STATE['route']} worker={STATE['worker']} queue_max={QUEUE_MAX}")
    return _WORKER["obj"]


def drain(writer=None) -> None:
    """Wait for all submitted items and record them, rerunning inline if the worker died."""
    w = _WORKER["obj"]
    writer = writer or _WORKER["writer"]
    if w is None or writer is None:
        return
    t = time.perf_counter()
    try:
        res = w.drain()
    except WorkerDied as e:
        res = w.collect()
        _apply_results(writer, res)
        res = []
        _rerun_inline(writer, w.unacknowledged(), "worker_died")
        _demote(str(e))
    _apply_results(writer, res)
    STATE["drain_s"] += time.perf_counter() - t


def _is_last_item(trainer, batch_idx, dataloader_idx=0) -> bool:
    try:
        nb = getattr(trainer, "num_predict_batches", None)
        if nb is None:
            return False
        n = nb[dataloader_idx] if isinstance(nb, (list, tuple)) else nb
        n = float(n)
        return n != float("inf") and int(batch_idx) >= int(n) - 1
    except Exception:  # noqa: BLE001
        return False


def make_on_predict_batch_end(orig):
    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # The lines up to `confidence_scores` are OpenFold3's bookkeeping code, unchanged.
        if batch.get("repeated_sample"):
            return
        self.total_count += 1
        if outputs is None:
            self.failed_count += 1
            self.failed_queries.extend(batch["query_id"])
            return
        batch, outputs = outputs
        confidence_scores = outputs["confidence_scores"]
        STATE["items"] += 1
        w = _WORKER["obj"]
        if w is not None:
            _apply_results(self, w.collect())
        reason = None
        if STATE["route"] == "sync":
            reason = "route_sync" if not STATE["reason"] else "demoted"
        elif getattr(self, "write_features", False) or getattr(self, "write_latent_outputs", False):
            reason = "features_or_latent"
        elif int(getattr(trainer, "world_size", 1) or 1) > 1:
            reason = "world_size"
        elif in_a_script() and _users_code(self, trainer):
            reason = "script"
        elif _is_last_item(trainer, batch_idx, dataloader_idx):
            # Write the last item inline, since nothing runs after it.
            reason = "last_item"
        if reason is not None:
            _inline(self, batch, outputs, confidence_scores, reason)
            del batch, outputs
            return
        t0 = time.perf_counter()
        try:
            from pathlib import Path

            _WORKER["seq"] += 1
            job = make_job(_WORKER["seq"], batch, outputs, confidence_scores)
            # Create output dirs now, since PredictTimer writes timing.json into them next.
            for b in range(len(batch["atom_array"])):
                (Path(self.output_dir) / batch["query_id"][b] / f"seed_{batch['seed'][b]}").mkdir(
                    parents=True, exist_ok=True
                )
        except Exception as e:  # noqa: BLE001
            STATE["host_copy_s"] += time.perf_counter() - t0
            _inline(self, batch, outputs, confidence_scores, "host_copy:" + type(e).__name__)
            del batch, outputs
            return
        t1 = time.perf_counter()
        STATE["host_copy_s"] += t1 - t0
        try:
            _worker_for(self).submit(job)
            STATE["overlapped"] += 1
        except WorkerDied as e:
            w = _WORKER["obj"]
            _apply_results(self, w.collect() if w is not None else [])
            _rerun_inline(self, (w.unacknowledged() if w is not None else []), "worker_died")
            _demote(str(e))
            _rerun_inline(self, [job], "worker_died")
        except Exception as e:  # noqa: BLE001
            _demote(f"{type(e).__name__}: {e}")
            _rerun_inline(self, [job], "submit_error")
        STATE["wait_s"] += time.perf_counter() - t1
        del batch, outputs

    on_predict_batch_end.__wrapped__ = orig
    setattr(on_predict_batch_end, MARK, True)
    return on_predict_batch_end


def _retire() -> None:
    """Stop the writer worker after the caller has drained its items."""
    w = _WORKER["obj"]
    if w is not None:
        try:
            w.close()
        finally:
            _WORKER.update(obj=None, writer=None)


def make_on_predict_end(orig):
    def on_predict_end(self, trainer, pl_module):
        drain(self)  # Write and count all items before upstream composes its summary.
        _retire()
        return orig(self, trainer, pl_module)

    on_predict_end.__wrapped__ = orig
    setattr(on_predict_end, MARK, True)
    return on_predict_end


def _atexit() -> None:
    if _ATEXIT.get("ran"):
        return
    _ATEXIT["ran"] = True
    try:
        drain()
        _retire()
    except Exception:  # noqa: BLE001
        pass
    if (
        STATE["failed"]
        or STATE["reason"]
        or any(k.startswith(("host_copy:", "worker_died", "submit_error")) for k in STATE["inline"])
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        sys.stderr.write(census_line() + "\n")


def patch_writer_module(mod) -> bool:
    cls = getattr(mod, WRITER_CLASS, None)
    if cls is None or not hasattr(cls, "on_predict_batch_end") or not hasattr(cls, "write_all_outputs"):
        STATE.update(state="refused", reason=f"no_writer:{M_WRITER}.{WRITER_CLASS}")
        _log(
            f"{M_WRITER}.{WRITER_CLASS}.on_predict_batch_end or write_all_outputs not found. Falling "
            "back to the original writer."
        )
        return False
    if getattr(cls.on_predict_batch_end, MARK, None):
        STATE.update(patched=1, state="on", reason="")
        return True
    d = digest(cls.on_predict_batch_end)
    STATE["digest"] = {"on_predict_batch_end": d}
    want = DIGESTS.get("on_predict_batch_end") or ()
    if want and d not in want:
        STATE.update(state="refused", reason=f"digest:on_predict_batch_end={d}")
        _log(
            f"{M_WRITER}.{WRITER_CLASS}.on_predict_batch_end does not match the expected source (checksum "
            f"{d}, expected {'|'.join(want)}). Falling back to the original writer."
        )
        return False
    ORIG["on_predict_batch_end"], ORIG["on_predict_end"] = cls.on_predict_batch_end, cls.on_predict_end
    cls.on_predict_batch_end = make_on_predict_batch_end(cls.on_predict_batch_end)
    cls.on_predict_end = make_on_predict_end(cls.on_predict_end)
    STATE.update(patched=1, state="on", reason="")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: {M_WRITER}.{WRITER_CLASS}.on_predict_batch_end writes output files in a background worker "
            f"while the next input runs (route={STATE['route']}, queue_max={QUEUE_MAX})"
        )
    return True


class _WriterOverlapFinder:
    """Meta-path finder that patches the writer module right after it executes.

    The `_busy` set stops infinite recursion when another finder for this module delegates back here.
    """

    def __init__(self):
        self._busy = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname != M_WRITER or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self or type(finder).__name__ == type(self).__name__:
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception:  # noqa: BLE001
                    spec = None
                if spec is not None:
                    break
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            try:
                patch_writer_module(module)
            except Exception as e:  # noqa: BLE001
                STATE.update(state="refused", reason=f"patch_error:{type(e).__name__}")
                _log(
                    f"Patching {M_WRITER} failed with {type(e).__name__}: {e}. Falling back to "
                    "the original JSON writer."
                )

        spec.loader.exec_module = exec_module
        return spec


FINDER = _WriterOverlapFinder()


def install(environ=None) -> dict:
    """If enabled, patch the writer class now or when it is imported, and drain at exit.

    Idempotent.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"]:
        return STATE
    try:
        if not requested(environ):
            return STATE
        if not M_WRITER:
            raise RuntimeError(
                f"{PREFIX} is not configured for a model: the kit adapter must call configure(M_WRITER=) before install"
            )
        STATE["route"] = route(environ)
    except ValueError as e:
        STATE.update(installed=True, state="refused", reason="bad_word:" + str(e).split("=", 1)[0])
        _log(f"{e}. Falling back to the original JSON writer.")
        if not _ATEXIT["registered"]:
            atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
            _ATEXIT["registered"] = True
        return STATE
    STATE.update(installed=True, state="armed", reason="")
    mod = sys.modules.get(M_WRITER)
    if mod is not None:
        patch_writer_module(mod)
    else:
        sys.meta_path[:] = [f for f in sys.meta_path if f is FINDER or type(f).__name__ != type(FINDER).__name__]
        if FINDER not in sys.meta_path:
            sys.meta_path.insert(0, FINDER)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(f"armed: {M_WRITER}.{WRITER_CLASS} will be patched when the model imports it (route={STATE['route']})")
    if not _ATEXIT["registered"]:
        atexit.register(_atexit)
        _ATEXIT["registered"] = True
    return STATE


def uninstall() -> None:
    try:
        drain()
        w = _WORKER["obj"]
        if w is not None:
            w.close()
    except Exception:  # noqa: BLE001
        pass
    _WORKER.update(obj=None, writer=None)
    try:
        sys.meta_path.remove(FINDER)
    except ValueError:
        pass
    mod = sys.modules.get(M_WRITER)
    cls = getattr(mod, WRITER_CLASS, None) if mod is not None else None
    if cls is not None and ORIG:
        for k, v in ORIG.items():
            setattr(cls, k, v)
    ORIG.clear()
    _ATEXIT["ran"] = False
    STATE.update(installed=False, state="off", reason="", patched=0)
