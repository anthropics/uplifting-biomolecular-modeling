# Host-side optimizations for BoltzGen's design step.
#
# With HL_ASYNC_WRITER=1, upstream's DesignWriter.write_on_batch_end can run on host copies of the
# batch in forked worker processes, as in the DataLoader-worker pattern.
import atexit, json, os, sys, threading, time
from pathlib import PurePath
from opt_core import report as core_report
from opt_core.host.outputs import AsyncWriter, to_host
from opt_core.lost import interruptible
from boltzgen_opt import print_if_shown as print
from boltzgen_opt.reuse import set_mark

TAG = "hl_levers"
STRATEGY = "F6.output_overlap"
MODE, WORKERS, PENDING = "fork", 4, 5  # Start method, worker count, and maximum pending batches.
STATS = {
    "writer_enabled": False,
    "writer_site": None,
    "mode": None,
    "workers": None,
    "max_pending": None,
    "batches": 0,
    "designs": 0,
    "to_host_s": 0.0,
    "submit_wait_s": 0.0,
    "drain_s": 0.0,
    "drains": 0,
    "to_host_leaves": 0,
    "to_host_bytes": 0,
    "gate_problems": [],
    "batches_failed_upstream": 0,
    "view_dropped": [],
}
WRITER = None
_INSTALLED = False
_LOCK = threading.Lock()


def _log(msg):
    print(f"[{TAG}] {msg}", file=sys.stderr, flush=True)


class _Cfg:
    """Hold `multiplicity`, the one trainer attribute that the writer reads."""

    def __init__(self, multiplicity):
        self.multiplicity = multiplicity


class _TrainerView:
    def __init__(self, multiplicity):
        self.datamodule = _Cfg.__new__(_Cfg)
        self.datamodule.cfg = _Cfg(multiplicity)


_WORKER_READY = False
_REPORTED = False
_STOCK_WOBE = None


_PLAIN = (str, bytes, int, float, bool, type(None), PurePath)


def _view_of(writer):
    """Return a picklable snapshot of the writer, plus the names of omitted attributes."""
    keep, dropped = {}, []
    for k, v in vars(writer).items():
        if isinstance(v, _PLAIN) or (
            isinstance(v, (set, frozenset, list, tuple)) and all(isinstance(x, _PLAIN) for x in v)
        ):
            # Resolve relative paths now, since workers keep the directory they were forked in.
            keep[k] = os.getcwd() / v if isinstance(v, PurePath) and not v.is_absolute() else v
        else:
            dropped.append(k)
    cls = type(writer)
    return {"cls": (cls.__module__, cls.__qualname__), "attrs": keep}, dropped


def _from_view(view):
    if not isinstance(view, dict) or "cls" not in view:
        return view
    import importlib

    modname, qual = view["cls"]
    cls = getattr(importlib.import_module(modname), qual)
    obj = cls.__new__(cls)
    obj.__dict__.update(view["attrs"])
    return obj


def _write_item(item):
    """Run upstream's write_on_batch_end on host tensors."""
    global _WORKER_READY
    view, args = item
    writer_self = _from_view(view)
    if not _WORKER_READY:
        _WORKER_READY = True
        import multiprocessing

        # Keep writer processes from slowing the design process.
        if multiprocessing.current_process().name != "MainProcess":
            try:
                os.nice(10)
            except Exception:
                pass
            try:
                import torch

                torch.set_num_threads(1)
            except Exception:
                pass
    body = _STOCK_WOBE
    if body is None:
        body = type(writer_self).write_on_batch_end
        if getattr(body, "_hl_levers", False):
            raise RuntimeError(
                f"{TAG}: async_writer worker cannot find the original write_on_batch_end (install() "
                "may have run in a worker)"
            )
    return body(writer_self, *args)


def _no_worker(trainer):
    """Return True if a batch should be written in-process.

    Daemon processes cannot start workers, and nothing waits for background writes outside the
    predict loop.
    """
    import multiprocessing

    return getattr(trainer, "predicting", None) is not True or multiprocessing.current_process().daemon


def install():
    """Patch DesignWriter to write designs in the background."""
    global _INSTALLED, WRITER
    if _INSTALLED:
        return
    if os.environ.get("HL_ASYNC_WRITER", "0") != "1":
        _INSTALLED = True
        return
    global _STOCK_WOBE
    import boltzgen.task.predict.writer as W

    cls = W.DesignWriter
    stock = cls.write_on_batch_end
    if getattr(stock, "_hl_levers", False):
        _INSTALLED = True
        return
    _STOCK_WOBE = stock
    for name in ("write_on_batch_end", "init_outdir"):
        if name not in cls.__dict__:
            raise AttributeError(
                f"{TAG}: async_writer: DesignWriter does not define {name}. This BoltzGen version is not supported."
            )
    mode, workers, pending = MODE, WORKERS, PENDING
    # Workers unpickle `_write_item` by module name, so this directory must be importable.
    here = os.path.dirname(os.path.abspath(__file__))
    pp = os.environ.get("PYTHONPATH", "")
    if here not in pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = here + (os.pathsep + pp if pp else "")
    WRITER = AsyncWriter(_write_item, workers=workers, max_pending=pending, name="design_writer", mode=mode)
    atexit.register(WRITER.close)
    STATS.update(
        writer_enabled=True,
        writer_site="task.predict.writer.DesignWriter.write_on_batch_end",
        mode=mode,
        workers=workers,
        max_pending=pending,
    )

    def write_on_batch_end(
        self,
        trainer=None,
        pl_module=None,
        prediction=None,
        batch_indices=None,
        batch=None,
        batch_idx=None,
        dataloader_idx=0,
        sample_id=None,
    ):
        # Upstream's first check, run in this process so that `self.failed` stays correct.
        if prediction is not None and prediction.get("exception"):
            self.failed += 1
            with _LOCK:
                STATS["batches_failed_upstream"] += 1
            return
        saves_frames = getattr(self, "save_traj", False) or getattr(self, "save_x0_traj", False)
        if _no_worker(trainer) or saves_frames and sys.modules["boltzgen_opt"].status()["mode"] == "exact":
            # Move trajectory frames back to the GPU, where upstream aligns them, so that rounding matches.
            frames = {
                k: [x.to(prediction["coords"].device) for x in prediction[k]]
                for k in ("coords_traj", "x0_coords_traj")
                if k in prediction
            }
            return stock(
                self, trainer, pl_module, prediction | frames, batch_indices, batch, batch_idx,
                dataloader_idx, sample_id,
            )
        t0 = time.perf_counter()
        st = {}
        pred_h = to_host(prediction, stats=st)
        batch_h = to_host(batch, stats=st)
        t1 = time.perf_counter()
        try:
            n = int(prediction["coords"].shape[0]) if prediction is not None and "coords" in prediction else 0
        except Exception:
            n = 0
        if mode in ("fork", "spawn"):
            tv = _TrainerView(getattr(getattr(getattr(trainer, "datamodule", None), "cfg", None), "multiplicity", 1))
            view, dropped = _view_of(self)
            if dropped:
                with _LOCK:
                    STATS["view_dropped"] = sorted(set(STATS["view_dropped"]) | set(dropped))
            WRITER.submit((view, (tv, None, pred_h, batch_indices, batch_h, batch_idx, dataloader_idx, sample_id)))
        else:
            WRITER.submit(
                (self, (trainer, pl_module, pred_h, batch_indices, batch_h, batch_idx, dataloader_idx, sample_id))
            )
        t2 = time.perf_counter()
        with _LOCK:
            STATS["batches"] += 1
            STATS["designs"] += n
            STATS["to_host_s"] += t1 - t0
            STATS["submit_wait_s"] += t2 - t1
            STATS["to_host_leaves"] += int(st.get("leaves", 0) or 0)
            STATS["to_host_bytes"] += int(st.get("bytes", 0) or 0)

    write_on_batch_end._hl_levers = True
    cls.write_on_batch_end = write_on_batch_end

    def on_predict_start(self, trainer, pl_module):
        set_mark(self.outdir, trainer, True)
        super(cls, self).on_predict_start(trainer, pl_module)

    cls.on_predict_start = cls.__dict__.get("on_predict_start", on_predict_start)
    prev_end = cls.__dict__.get("on_predict_end")

    def on_predict_end(self, trainer, pl_module):
        t0 = time.perf_counter()
        try:
            interruptible(WRITER.drain)()
            set_mark(self.outdir, trainer, False)
        except Exception:
            with _LOCK:
                STATS["drain_s"] += time.perf_counter() - t0
                STATS["drains"] += 1
            report_lines()  # Report now, since opt_core may end the process before atexit handlers run.
            raise
        with _LOCK:
            STATS["drain_s"] += time.perf_counter() - t0
            STATS["drains"] += 1
        if prev_end is not None:
            return prev_end(self, trainer, pl_module)
        up = getattr(super(cls, self), "on_predict_end", None)
        return up(trainer, pl_module) if up is not None else None

    on_predict_end._hl_levers = True
    cls.on_predict_end = on_predict_end
    _INSTALLED = True
    print(
        f"[{TAG}] async_writer installed core=opt_core.host.outputs strategy={STRATEGY} class=exact mode={mode} "
        f"workers={workers} max_pending={pending} site=DesignWriter.write_on_batch_end drain=on_predict_end",
        flush=True,
    )
    print(WRITER.active_line(TAG), flush=True)


def report() -> dict:
    out = dict(STATS)
    out["writer"] = WRITER.tally() if WRITER is not None else None
    return out


def gate() -> list:
    problems = []
    if WRITER is not None:
        t = WRITER.tally()
        sub, wr, fl = int(t.get("submitted", 0)), int(t.get("written", 0)), int(t.get("failed", 0))
        if fl:
            problems.append(f"async_writer: {fl} write(s) failed")
        if sub != wr + fl:
            problems.append(f"async_writer: some writes are still pending (submitted={sub} written={wr} failed={fl})")
        if STATS["batches"] != sub:
            problems.append(
                f"async_writer: batch counts do not add up: batches seen={STATS['batches']} submitted={sub}"
            )
    return problems


def evidence_line() -> str:
    t = WRITER.tally() if WRITER is not None else {}
    pairs = [
        ("site", "DesignWriter.write_on_batch_end"),
        ("mode", STATS["mode"]),
        ("workers", STATS["workers"]),
        ("batches", STATS["batches"]),
        ("designs", STATS["designs"]),
        ("submitted", t.get("submitted", 0)),
        ("written", t.get("written", 0)),
        ("failed", t.get("failed", 0)),
    ]
    return core_report.lever_line(
        TAG,
        f"{TAG}.async_writer",
        "on",
        *pairs,
        impl="opt_core.host.outputs:AsyncWriter",
        origin="core",
        strategy=STRATEGY,
    )


def report_lines():
    global _REPORTED
    if not STATS["writer_enabled"] or _REPORTED:
        return
    _REPORTED = True
    try:
        if WRITER is not None and WRITER.pending():  # Drain here if the loop ended without on_predict_end.
            t0 = time.perf_counter()
            try:
                WRITER.drain()
            except Exception as e:
                _log(
                    f"async_writer: failed to finish pending writes at exit: {type(e).__name__}: "
                    f"{str(e).splitlines()[0][:200]}"
                )
            STATS["drain_s"] += time.perf_counter() - t0
            STATS["drains"] += 1
        print(evidence_line(), flush=True)
        if WRITER is not None:
            print(WRITER.tally_line(TAG), flush=True)
            t = WRITER.tally()
            print(
                f"[{TAG}] CENSUS "
                f"async_writer[W={STATS['workers']},mode={STATS['mode']},submitted={t.get('submitted', 0)}"
                f",written={t.get('written', 0)},failed={t.get('failed', 0)}]",
                flush=True,
            )
        probs = gate()
        STATS["gate_problems"] = probs
        rep = report()
        print(
            f"[{TAG}] async_writer stats: "
            f"{json.dumps({k: rep[k] for k in ('mode', 'workers', 'batches', 'designs', 'batches_failed_upstream', 'view_dropped', 'to_host_s', 'submit_wait_s', 'drain_s', 'drains', 'to_host_leaves', 'to_host_bytes', 'max_pending', 'writer')}, sort_keys=True, default=str)}",
            flush=True,
        )
        if probs:
            print(f"[{TAG}] async_writer GATE-FAIL {' | '.join(probs)}", flush=True)
    except Exception as e:
        _log(f"report_lines failed: {type(e).__name__}: {e}")


install()
atexit.register(report_lines)
