"""Write RF3 output files in a background process while the next item is folded.

The writer runs upstream's dump functions on pickled copies of the outputs. Each item's ranking file
is written last. run() waits for all writes before returning, and a failed write is retried in the
main process.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import sidecar as _sc
from .scripts import COMMAND, as_stock, holds_a_scripts_code, pinned, warn_once
from .swaps import alone

NAME = "awrite"
ENGINE_MODULE = "rf3.inference_engines.rf3"
ENGINE_CLASS = "RF3InferenceEngine"
OUTPUT_CLASS = "RF3Output"
CONSTRUCT = "_construct_pipeline"
# Module-level writers in ENGINE_MODULE. RF3Output.dump is patched too.
WRITERS = ("dump_ranking_scores", "dump_top_ranked_outputs")
PREFIX = "[rosettafold3-opt]"
FLUSH_TIMEOUT_S = 3600.0
MOST_WAITING = 4  # Max items with pending writes before the main process blocks.

STATE: Dict[str, Any] = {
    "armed": False,
    "installed": False,
    "on": False,
    "reason": None,
    "off_reason": None,
    "conflict": None,
    "n_gpu": 1,
    "writer_pid": None,
    "forked_before_cuda": None,
    "nice": _sc.NICE,
}
CENSUS: Counter = Counter()
ITEMS: List[dict] = []
_ORIG: Dict[str, Any] = {}
# Writer process handle, in-flight calls and the current item's outputs.
_W: Dict[str, Any] = {"car": None, "pending": {}, "item": None, "outs": None, "n_call": 0}


class AwriteRefused(RuntimeError):
    """Raised when upstream lacks the functions this optimization replaces."""


def _say(line: str) -> None:
    print(f"{PREFIX} AWRITE {line}", file=sys.stderr, flush=True)


def _status(line: str, problem: bool = False) -> None:
    if problem or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _say(line)


def _serve(rx, tx, originals: dict) -> None:
    """Handle write requests in the writer process using the current item's cached outputs."""
    cache: Dict[str, list] = {}

    def handle(msg):
        kind = msg[0]
        if kind == "item":
            cache.clear()
            cache[msg[1]] = msg[2]
            return None
        if kind == "call":
            _, call_id, fn, ex, args, kwargs = msg
            t0 = time.perf_counter()
            try:
                outs = cache.get(ex)
                if outs is None:
                    raise LookupError(f"no cached outputs for item {ex!r}")
                if fn == "dump":
                    originals["dump"](outs[int(args[0])], *args[1:], **kwargs)
                else:
                    originals[fn](outs, *args, **kwargs)
                return ("done", call_id, fn, time.perf_counter() - t0)
            except Exception:  # noqa: BLE001
                cache.clear()  # Fail this item's later calls so the main process reruns them in order.
                return ("error", call_id, fn, traceback.format_exc())
        return ("error", -1, "?", f"unknown message {kind!r}")

    # A reader thread drains the pipe so sends don't block during a write.
    _sc.serve_loop(rx, tx, handle, threaded=True)


def finite_word(outputs) -> str:
    """Return `ok` if coordinates and summary confidences are finite, else an error label."""
    import math
    import numpy as np

    try:
        for o in outputs:
            c = getattr(getattr(o, "atom_array", None), "coord", None)
            if c is not None and not np.isfinite(np.asarray(c, dtype=np.float64)).all():
                return f"NONFINITE:coord:sample{getattr(o, 'sample_idx', '?')}"
            for k, v in (getattr(o, "summary_confidences", None) or {}).items():
                vals = v if isinstance(v, list) else [v]
                flat = []
                for x in vals:
                    flat.extend(x if isinstance(x, list) else [x])
                for x in flat:
                    if isinstance(x, float) and not math.isfinite(x):
                        return f"NONFINITE:{k}:sample{getattr(o, 'sample_idx', '?')}"
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"unchecked:{type(e).__name__}"


def _drain(block: bool = False, until: Optional[int] = None) -> None:
    car = _W["car"]
    while _W["pending"] and car is not None:
        if not block and not car.poll():
            return
        try:
            reply, _n = car.recv(timeout=FLUSH_TIMEOUT_S)
        except _sc.SidecarError as e:
            _writer_gone(str(e))
            return
        kind, call_id, fn = reply[0], reply[1], reply[2]
        rec = _W["pending"].pop(call_id, None)
        if rec is None:
            continue
        if kind == "done":
            CENSUS["files_done"] += rec["files"]
            CENSUS["calls_done"] += 1
            rec["itemrec"]["write_s"] = round(rec["itemrec"].get("write_s", 0.0) + float(reply[3]), 3)
            rec["itemrec"]["done"] += 1
            if rec["itemrec"]["done"] == rec["itemrec"]["calls"]:
                rec["itemrec"]["t_ack"] = time.perf_counter()
                if rec["itemrec"].get("closed"):
                    _item_line(rec["itemrec"])
        else:
            CENSUS["errors"] += 1
            _say(f"writer failed {fn} for item={rec['ex']}, running it in the main process instead:\n{reply[3]}")
            _run_here(rec)
        if until is not None and call_id == until:
            return


def _item_line(ir: dict) -> None:
    if ir.get("printed"):
        return
    ir["printed"] = True
    lag = (ir.get("t_ack") or time.perf_counter()) - ir["t0"]
    ir["lag_s"] = round(lag, 3)
    _status(
        f"done item={ir['item']} calls={ir['calls']} files={ir['files']} write_s={ir.get('write_s', 0.0):.3f} "
        f"here_s={ir.get('here_s', 0.0):.3f} ack_lag_s={lag:.3f}"
    )


def _run_here(rec: dict) -> None:
    """Run one write call in the main process instead of the writer."""
    fn, args, kwargs, outs = rec["fn"], rec["args"], rec["kwargs"], rec["outs"]
    # Once an in-process write fails, skip that item's remaining writes, including its ranking file.
    if rec["itemrec"].get("failed"):
        return
    t0, rec["itemrec"]["failed"] = time.perf_counter(), True
    if fn == "dump":
        _ORIG["dump"](outs[int(args[0])], *args[1:], **kwargs)
    else:
        _ORIG[fn](outs, *args, **kwargs)
    del rec["itemrec"]["failed"]
    CENSUS["files_here"] += rec["files"]
    CENSUS["calls_here"] += 1
    rec["itemrec"]["done"] += 1
    rec["itemrec"]["here_s"] = round(rec["itemrec"].get("here_s", 0.0) + time.perf_counter() - t0, 3)


def _writer_gone(why: str) -> None:
    if STATE["off_reason"] is None:
        STATE["off_reason"] = f"writer_gone:{why}"
        _say(f"background writer unavailable ({why}). Writing the remaining files in the main process.")
    pend = list(_W["pending"].values())
    _W["pending"].clear()
    for rec in pend:
        _run_here(rec)


_FILES = {"dump_ranking_scores": 1, "dump_top_ranked_outputs": 3, "dump": 3}


def _submit(fn: str, ex: str, outs: list, args: tuple, kwargs: dict) -> None:
    car = _W["car"]
    ir = _W["item"]
    # First call for this item: send its outputs to the writer once.
    if ir is None or ir["item"] != ex or _W["outs"] is not outs:
        if ir is not None:
            ir["closed"] = True
            if ir["done"] == ir["calls"]:
                _item_line(ir)
        while len({id(rec["itemrec"]) for rec in _W["pending"].values()}) >= MOST_WAITING:
            _drain(block=True, until=next(iter(_W["pending"])))
        ir = {
            "item": ex,
            "t0": time.perf_counter(),
            "calls": 0,
            "files": 0,
            "done": 0,
            "handoff_s": 0.0,
            "mib": 0.0,
            "finite": finite_word(outs),
        }
        _W["item"] = ir
        _W["outs"] = outs
        ITEMS.append(ir)
        del ITEMS[:-64]
        CENSUS["items"] += 1
        if ir["finite"] != "ok":
            CENSUS["nonfinite"] += 1
        t0 = time.perf_counter()
        n = 0
        if car is not None and car.alive() and not STATE["off_reason"]:
            try:
                n = car.send(("item", ex, outs))
            except _sc.SidecarError as e:
                _writer_gone(str(e))
            except Exception as e:  # noqa: BLE001  # If pickling fails, write all remaining files in-process.
                _writer_gone(f"unpicklable:{type(e).__name__}: {e}")
        ir["handoff_s"] += time.perf_counter() - t0
        ir["mib"] += n / 2**20
        _status(
            f"item={ex} handoff_s={ir['handoff_s']:.3f} pickled_mib={ir['mib']:.1f} "
            f"finite={ir['finite']} samples={len(outs)}"
            + ("" if n else f" here={(STATE['off_reason'] or 'writer_gone').split(':')[0]}"),
            ir["finite"] != "ok",
        )
    rec = {"fn": fn, "ex": ex, "args": args, "kwargs": kwargs, "outs": outs, "files": _FILES.get(fn, 1), "itemrec": ir}
    ir["calls"] += 1
    ir["files"] += rec["files"]
    CENSUS["calls"] += 1
    if STATE["off_reason"] or car is None or not car.alive():
        if STATE["off_reason"] is None:
            _writer_gone("not alive")
        CENSUS[f"here:{(STATE['off_reason'] or 'writer_gone').split(':')[0]}"] += 1
        _run_here(rec)
        return
    _W["n_call"] += 1
    cid = _W["n_call"]
    t0 = time.perf_counter()
    try:
        car.send(("call", cid, fn, ex, args, kwargs))
    except _sc.SidecarError as e:
        _writer_gone(str(e))
        _run_here(rec)
        return
    ir["handoff_s"] += time.perf_counter() - t0
    _W["pending"][cid] = rec
    _drain(block=False)


def hooked() -> bool:
    names = (
        "RF3Output compile_af3_style_confidence_outputs annotate_atom_array_b_factor_with_plddt dump_ranking_scores "
        "dump_top_ranked_outputs to_cif_file dump_json_compact_arrays"
    )
    return not COMMAND and holds_a_scripts_code(
        [getattr(sys.modules.get(ENGINE_MODULE), name, len) for name in names.split()],
        used=("rf3.utils.predicted_error", "rf3.metrics."),
    )


def _write(fn: str, outputs, out_dir, example_id, *args, **kwargs) -> None:
    """Submit a writer call with an absolute out_dir, since the writer has its own cwd."""
    if _W.get("thread") == threading.get_ident():
        _submit(fn, str(example_id), outputs, (Path(out_dir).absolute(), example_id, *args), kwargs)
    else:  # Write synchronously, since nothing flushes pending writes outside run().
        _ORIG[fn](outputs, out_dir, example_id, *args, **kwargs)


def _shim_ranking(outputs, out_dir, example_id, *args, **kwargs):
    """Write the ranking file last, since `skip_existing` takes it to mean the item is done."""
    if _W.get("thread") != threading.get_ident():
        if _W.get("aside"):
            warn_once(
                "your code takes part in scoring or writing results, so the original code writes them. That can be "
                "slower, and lets skip_existing=true skip an input that was only partly written."
            )
        return _ORIG["dump_ranking_scores"](outputs, out_dir, example_id, *args, **kwargs)
    _write_held_ranking()
    # Remove a stale ranking file.
    if os.access(stale := Path(out_dir, f"{example_id}_ranking_scores.csv"), os.W_OK):
        stale.unlink(missing_ok=True)
    _W["ranking"] = functools.partial(
        _submit,
        "dump_ranking_scores",
        str(example_id),
        outputs,
        (Path(out_dir).absolute(), example_id) + tuple(args),
        kwargs,
    )


def _write_held_ranking() -> None:
    if write := _W.pop("ranking", None):
        write()


def _shim_top(outputs, out_dir, example_id, *args, **kwargs):
    _write("dump_top_ranked_outputs", outputs, out_dir, example_id, *args, **kwargs)
    if _W.get("thread") == threading.get_ident() and not _W["samples"]:
        _write_held_ranking()
    # Match upstream's return value.
    return max(outputs, key=lambda o: o.summary_confidences.get("ranking_score", float("-inf")))


def _shim_dump(self, out_dir, *args, **kwargs):
    ir, outs = _W["item"], _W["outs"]
    idx = None
    if ir is not None and outs is not None and ir["item"] == getattr(self, "example_id", None):
        idx = next((i for i, o in enumerate(outs) if o is self), None)
    if idx is None:
        CENSUS["here:no_cache"] += 1
        CENSUS["calls_here"] += 1
        CENSUS["files_here"] += _FILES["dump"]
        return _ORIG["dump"](self, out_dir, *args, **kwargs)
    _submit("dump", ir["item"], outs, (idx, Path(out_dir).absolute(), *args), kwargs)
    if self is outs[-1]:
        _write_held_ranking()


def _flush_on_all_gpus(engine) -> None:
    fabric, failed = getattr(getattr(engine, "trainer", None), "fabric", None), 1
    try:
        flush()
        failed = 0
    finally:
        if getattr(fabric, "world_size", 1) > 1 and fabric.all_reduce(failed, reduce_op="sum") and not failed:
            raise RuntimeError(
                "the process on another GPU failed to write its output files. Its error is in the same log."
            )


def _wrap_run(orig):
    @alone  # Serialize run() calls, since they share one writer process.
    def run(self, *args, **kwargs):
        _W["thread"], _W["samples"] = (
            None if hooked() else threading.get_ident(),
            kwargs.get("dump_predictions", *args[2:3] or [True]),
        )
        _W["aside"], ended = _W["thread"] is None, False
        try:
            made = orig(self, *args, **kwargs)
            _write_held_ranking()
            ended = True
            return made
        finally:
            _W["thread"], _W["ranking"], _W["aside"] = None, None, False
            _flush_on_all_gpus(self) if ended else flush()

    run.__wrapped__ = orig
    run.__name__ = "run"  # A pickled bound method is found again by this name.
    return run


def flush() -> None:
    """Block until every submitted call is acknowledged."""
    if _W["car"] is None:
        return
    n = len(_W["pending"])
    t0 = time.perf_counter()
    try:
        _drain(block=True)
    except TimeoutError:  # Finish writing before a script's time limit ends the run.
        _drain(block=True)
        raise
    ir = _W["item"]
    if ir is not None:
        ir["closed"] = True
        _item_line(ir)
    _W["outs"] = None
    dt = time.perf_counter() - t0
    CENSUS["flush_wait_ms"] += int(dt * 1000)
    _status(
        f"flush pending={n} wait_s={dt:.3f} calls={CENSUS.get('calls', 0)} done={CENSUS.get('calls_done', 0)} "
        f"here={CENSUS.get('calls_here', 0)} errors={CENSUS.get('errors', 0)}"
    )


def _release(pid: int) -> None:
    """Stop the writer once no engine is left, except in forked children."""
    _W["engines"] -= 1
    if pid == os.getpid() and _W["car"] and not (_W["engines"] or _W["pending"]):
        car, _W["car"] = _W["car"], None
        car.stop()
        car.proc = None  # Close its last file descriptors.


def _wrap_construct(orig):
    def _construct_pipeline(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            if not COMMAND:
                _W["engines"] = _W.get("engines", 0) + 1
                _sc.when_done(self, _release)
            start_writer()
        except Exception as e:  # noqa: BLE001
            STATE.update(
                {"on": False, "off_reason": f"start_failed:{type(e).__name__}", "reason": f"{type(e).__name__}: {e}"}
            )
            _say(f"writer not started ({type(e).__name__}: {e}), writing files in the main process")
        return out

    _construct_pipeline.__wrapped__ = orig
    _construct_pipeline.__name__ = "_construct_pipeline_awrite"
    return _construct_pipeline


def start_writer() -> Optional[_sc.Sidecar]:
    if _W["car"] is not None or STATE["off_reason"] == "as_stock":
        return _W["car"]
    if int(STATE.get("n_gpu") or 1) > 1:
        STATE["off_reason"] = "n_gpu>1"
        _status("not forked: n_gpu>1 (with several GPUs, the original code writes the files)")
        return None
    try:
        car = _sc.Sidecar(NAME, _serve, (dict(_ORIG),), nice=int(STATE.get("nice") or _sc.NICE)).start()
    except Exception as e:  # noqa: BLE001  # If the writer process can't start, write files in-process.
        STATE["off_reason"] = f"start_refused:{type(e).__name__}"
        _say(
            f"background writer not started: start_refused ({type(e).__name__}: {e}). Writing "
            "files in the main process."
        )
        return None
    _W["car"] = car
    STATE.update({"on": True, "writer_pid": car.pid, "forked_before_cuda": car.forked_before_cuda})
    _status(f"writer pid={car.pid} forked_before_cuda={car.forked_before_cuda} nice={car.nice}")
    return car


def enable(engine_module=None) -> dict:
    """Patch upstream's writer functions and inference engine. Idempotent."""
    m = engine_module if engine_module is not None else __import__(ENGINE_MODULE, fromlist=["_"])
    cls = getattr(m, ENGINE_CLASS, None)
    ocls = getattr(m, OUTPUT_CLASS, None)
    missing = [w for w in WRITERS if not callable(getattr(m, w, None))]
    missing += [
        w
        for w, ok in (
            (f"{OUTPUT_CLASS}.dump", hasattr(ocls, "dump")),
            (f"{ENGINE_CLASS}.run", hasattr(cls, "run")),
            (f"{ENGINE_CLASS}.{CONSTRUCT}", hasattr(cls, CONSTRUCT)),
        )
        if not ok
    ]
    if missing:
        STATE.update(
            {"installed": False, "on": False, "reason": "unsupported rf3 version, missing: " + ",".join(missing)}
        )
        raise AwriteRefused(STATE["reason"])
    if not getattr(m.dump_ranking_scores, "_rosettafold3_opt_awrite", False):
        _ORIG["dump_ranking_scores"] = m.dump_ranking_scores
        _ORIG["dump_top_ranked_outputs"] = m.dump_top_ranked_outputs
        _ORIG["dump"] = ocls.dump
        for name, fn in (("dump_ranking_scores", _shim_ranking), ("dump_top_ranked_outputs", _shim_top)):
            fn._rosettafold3_opt_awrite = True
            fn.__wrapped__ = _ORIG[name]
            setattr(m, name, fn)
        _shim_dump.__wrapped__ = _ORIG["dump"]
        ocls.dump = _shim_dump
        _ORIG["run"] = cls.run
        cls.run = _wrap_run(cls.run)
        cur = getattr(cls, CONSTRUCT)
        _ORIG[CONSTRUCT] = cur
        setattr(cls, CONSTRUCT, _wrap_construct(cur))
        _sc.watch_closing(cls)
    STATE.update({"installed": True, "reason": None})
    return describe()


def disable(engine_module=None) -> None:
    m = engine_module if engine_module is not None else sys.modules.get(ENGINE_MODULE)
    if m is None or "dump" not in _ORIG:
        return
    cls, ocls = getattr(m, ENGINE_CLASS), getattr(m, OUTPUT_CLASS)
    m.dump_ranking_scores = _ORIG.pop("dump_ranking_scores")
    m.dump_top_ranked_outputs = _ORIG.pop("dump_top_ranked_outputs")
    ocls.dump = _ORIG.pop("dump")
    cls.run = _ORIG.pop("run")
    setattr(cls, CONSTRUCT, _ORIG.pop(CONSTRUCT))
    if _W["car"] is not None:
        _W["car"].stop()
        _W["car"] = None
    STATE.update({"installed": False, "on": False})


CONFLICT_N_GPU = "not supported with n_gpu > 1, where output files are written by the original code"


def decline(kind: str, why: str) -> dict:
    STATE.update(on=False, installed=False, conflict=kind, reason=why, off_reason=kind)
    return describe()


def order_only(module) -> None:
    """Write each ranking file last, without a background writer."""
    if pinned(module):
        STATE["off_reason"] = "as_stock"
        enable(module)
    else:
        as_stock(
            f"{module.__file__} has been edited",
            "As in the original code, skip_existing=true can skip an input that was only partly written.",
        )


def arm(rep: dict, install_watch: Callable) -> dict:
    """Patch the RF3 inference module once it is imported, if `awrite` is enabled."""
    if NAME not in (rep.get("levers") or []) or STATE.get("armed"):
        return rep
    STATE["armed"] = True
    STATE["n_gpu"] = int(rep.get("n_gpu") or 1)
    if STATE["n_gpu"] > 1:  # Not supported in row-sharded multi-GPU runs.
        rep[NAME] = decline("n_gpu", CONFLICT_N_GPU)
        return rep

    def on_engine(module):
        try:
            rep[NAME] = enable(module)
        except AwriteRefused as e:
            rep[NAME] = {"on": False, "installed": False, "reason": str(e), "census": None}
            return
        rep["levers_applied"] = list(dict.fromkeys(list(rep.get("levers_applied") or []) + [NAME]))

    if ENGINE_MODULE in sys.modules:
        on_engine(sys.modules[ENGINE_MODULE])
    else:
        install_watch(ENGINE_MODULE, on_engine, rep)
    return rep


def census() -> dict:
    c = dict(CENSUS)
    here = {k[len("here:") :]: v for k, v in c.items() if k.startswith("here:")}
    return {
        "items": c.get("items", 0),
        "calls": c.get("calls", 0),
        "calls_done": c.get("calls_done", 0),
        "calls_here": c.get("calls_here", 0),
        "files_done": c.get("files_done", 0),
        "files_here": c.get("files_here", 0),
        "errors": c.get("errors", 0),
        "nonfinite": c.get("nonfinite", 0),
        "here": here,
        "flush_wait_ms": c.get("flush_wait_ms", 0),
        "by_key": c,
    }


def describe() -> dict:
    return {
        "on": bool(STATE["on"]),
        "installed": bool(STATE["installed"]),
        "reason": STATE["reason"],
        "off_reason": STATE["off_reason"],
        "conflict": STATE["conflict"],
        "writer_pid": STATE["writer_pid"],
        "forked_before_cuda": STATE["forked_before_cuda"],
        "nice": STATE["nice"],
        "rule": (
            "writes each input's output files in a background process started before CUDA, finishes before run() "
            "returns, and falls back to the original writers otherwise"
        ),
        "census": census(),
        "items": [{k: v for k, v in ir.items() if k not in ("printed", "t0", "t_ack", "closed")} for ir in ITEMS],
    }


def lever_tokens(desc: Optional[dict] = None) -> List[Tuple[str, Any]]:
    d = desc or describe()
    c = d.get("census") or census()
    out: List[Tuple[str, Any]] = [
        ("files", c["files_done"]),
        ("here", c["files_here"]),
        ("errors", c["errors"]),
        ("nonfinite", c["nonfinite"]),
        ("flush_wait_ms", c["flush_wait_ms"]),
    ]
    if c["here"]:
        out.append(("here_by", "|".join(f"{k}:{v}" for k, v in sorted(c["here"].items()))))
    return out
