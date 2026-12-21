"""Overlap AtlasFold multimer output processing with the next batch's forward pass.

Batches are yielded in upstream's order, and output files aim to be byte-identical to upstream's.

`make_fold_iter_batch` returns `atlasfold.runner_multimer.MultimerFoldingRunner.fold_iter_batch`
(runner_multimer.py:241-325), re-stated with output processing moved to a spawned worker process
without GPUs. Outputs are built by `post_batch` below = runner_multimer.py:277-324 on host operands.
Given `--out-dir`, the worker also writes files as in cli/multimer.py `run`.
"""

from __future__ import annotations

import atexit
import contextlib
import itertools
import os
import pickle
import shutil
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Dict, Optional

from opt_core.counters import Ledger
from opt_core.lost import raise_if_from_a_signal

from .. import TAG
from ..source import edited, edited_at_import, patched
from . import Installed, rebind, step_aside

LEVER = "output_overlap"
NAME = "LOCAL.atlasfold.output_overlap"
ENV_SWITCH = "AFO_OUTPUT_OVERLAP"  # Set to 0 to run upstream's generator with no worker.
MAX_INFLIGHT = 2  # Maximum batches in flight before the caller blocks on the oldest.
WORKER_NICE = 10  # Lower the worker's priority so the caller's thread gets the CPU.
WORKER_NAME = "atlasfold_opt.output_overlap"
MEMO_ATTR = "_atlasfold_opt_output_memo"
T_MULTI = "atlasfold.runner_multimer"
T_MONO = "atlasfold.runner"
SOURCE_SHA256 = {  # SHA-256 of the restated upstream source (atlasfold v1.0.0, in stock/src).
    "MultimerFoldingRunner.fold_iter_batch": ("3366ba5f96b16a756feb7442e0b61378d69757eeb29e072130b8a1064b20ad6a",),
}
STOCK = (
    "ba704e5c82f44f8ffc1247c8eb2a333aaaf94e63a2366f567be27cc21fa0386a",
    "atlasfold/runner_multimer.py",
    "atlasfold/cli/multimer.py",
)
WRITERS = (
    "0184b4fe24065da73e83f9f72f4a421059909fc2f615ec924647bbc917bd524a",
    "atlasfold/common/file_io.py",
    "atlasfold/common/protein.py",
    "atlasfold/utils/rasa.py",
)
IMPORTED = (
    "4f06e28667aed8107cc8876b55561f0a5f454b40eadb1511ee38f39d6fb9cf2d",
    "atlasfold/__init__.py",
    "atlasfold/runner.py",
    "atlasfold/cli/__init__.py",
    "atlasfold/cli/multigpu.py",
    "atlasfold/common/*.py",
    "atlasfold/model/**/*.py",
    "atlasfold/utils/**/*.py",
    "atlaslm/**/*.py",
)
_WORKER: "Optional[_Worker]" = None  # The shared output worker process, stopped at exit.
# Forked children can't use the parent's worker.
os.register_at_fork(after_in_child=lambda: globals().update(_WORKER=None))
# Unique per process, so a cancelled job's late result is never mistaken for a later job's.
_JOB_IDS = itertools.count(1)


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_SWITCH, "1")).strip().lower() not in ("0", "off", "no", "false")


def changed_sources() -> Dict[str, str]:
    import importlib
    from opt_core.diffusion_loop.source_guard import source_sha256

    RM = importlib.import_module(T_MULTI)
    funcs = {"MultimerFoldingRunner.fold_iter_batch": RM.MultimerFoldingRunner.fold_iter_batch}
    bad = {}
    for fn, f in funcs.items():
        f = getattr(f, "__wrapped_stock__", f)
        try:
            d = source_sha256(f)
        except Exception as e:  # noqa: BLE001
            d = f"unreadable:{type(e).__name__}"
        if d not in SOURCE_SHA256[fn]:
            bad[fn] = d
    return bad


def write_opts() -> dict:
    """Return write options if called from the multimer CLI's `run`, else {}.

    Other callers may change outputs before writing, so the worker doesn't write their files.
    """
    for frame, _ in traceback.walk_stack(sys._getframe(1)):
        if (
            frame.f_code.co_name == "run"
            and getattr(frame.f_globals.get("__spec__"), "name", None) == "atlasfold.cli.multimer"
        ):
            args = frame.f_locals["args"]
            # Scripts calling `run` may have patched the writer, which the worker can't see.
            typed = any(Path(a).stem in ("atlasfold", "run_atlasfold") for a in sys.argv[:1]) or any(
                str(a).split("=")[0] == "--out-dir" for a in sys.argv
            )
            return {
                "out_dir": str(Path(args.out_dir).absolute()) if typed else None,
                "format": args.format,
                "save_confidence_arrays": args.save_confidence_arrays,
                "save_distogram": args.save_distogram,
                "writer": "stock",
            }
        if not str(frame.f_globals.get("__name__")).startswith("atlasfold_opt."):
            break
    return {}


_WRITER_CACHE: Dict[str, object] = {}


def stock_writer():
    """Return the CLI's nested `write_outputs` as a standalone function.

    Raises if it is missing, has free variables or has an unexpected signature.
    """
    import importlib
    import types

    M = importlib.import_module("atlasfold.cli.multimer")
    code = _GUARD.get("stock_code")
    if code is None:
        for c in M.run.__code__.co_consts:
            if (
                isinstance(c, types.CodeType)
                and c.co_name == "write_outputs"
                and "_afo_output_overlap_write" not in c.co_names
            ):
                code = c
                break
    if code is None:
        raise LookupError("cli.multimer.run has no nested write_outputs")
    if code.co_freevars:
        raise ValueError(f"write_outputs has free variables: {code.co_freevars}")
    names = code.co_varnames[: code.co_argcount]
    if tuple(names[:3]) != ("out_dir", "output", "format"):
        raise ValueError(f"unexpected write_outputs signature: {names}")
    fn = types.FunctionType(code, vars(M), "write_outputs", tuple(False for _ in names[3:]))
    if code.co_kwonlyargcount:
        fn.__kwdefaults__ = {
            k: False for k in code.co_varnames[code.co_argcount : code.co_argcount + code.co_kwonlyargcount]
        }
    return fn


def resolve_writer(spec):
    key = spec or "stock"
    fn = _WRITER_CACHE.get(key)
    if fn is None:
        if key == "stock":
            fn = stock_writer()
        else:
            import importlib

            mod, _, name = key.partition(":")
            fn = getattr(importlib.import_module(mod), name)
        _WRITER_CACHE[key] = fn
    return fn


def early_write(batch_outputs, write: dict) -> dict:
    st = {"early_n": 0, "early_s": 0.0, "early_err": None, "written": {}}
    if not write or not write.get("out_dir"):
        return st
    import pathlib

    t = time.perf_counter()
    try:
        writer = resolve_writer(write.get("writer"))
        root = pathlib.Path(write["out_dir"])
        for fo in batch_outputs:
            rec = writer(
                root / fo.name,
                fo,
                write.get("format", "cif"),
                save_confidence_arrays=bool(write.get("save_confidence_arrays")),
                save_distogram=bool(write.get("save_distogram")),
            )
            st["early_n"] += 1
            st["written"][os.path.abspath(str(root / fo.name))] = rec
    except Exception as e:  # noqa: BLE001
        st["early_err"] = type(e).__name__
    st["early_s"] = round(time.perf_counter() - t, 4)
    st["early_at"] = round(time.time(), 3)
    return st


_GUARD: Dict[str, object] = {"stock_code": None, "state": "stock:not_installed", "ledger": None}
WRITTEN: Dict[str, object] = {}  # Output path -> writer's return value, for outputs the worker already wrote.


def _cli_write_outputs(out_dir, output, format, save_confidence_arrays=False, save_distogram=False):  # noqa: A002
    # This function's code replaces the CLI's nested `write_outputs`, so it must have no free
    # variables. `guard_cli_loop` injects `_afo_output_overlap_write`.
    return _afo_output_overlap_write(out_dir, output, format, save_confidence_arrays, save_distogram)  # noqa: F821


def loop_write(out_dir, output, format, save_confidence_arrays=False, save_distogram=False):  # noqa: A002
    """Return the worker's result if it already wrote this output, else write it."""
    key = os.path.abspath(str(out_dir))
    L = _GUARD.get("ledger")
    if key in WRITTEN:
        rec = WRITTEN.pop(key)
        if L is not None:
            L.set("written_once", int(L.get("written_once", 0)) + 1)
        return rec
    if L is not None:
        L.set("loop_written", int(L.get("loop_written", 0)) + 1)
    return resolve_writer(write_opts().get("writer"))(
        out_dir, output, format, save_confidence_arrays=save_confidence_arrays, save_distogram=save_distogram
    )


def guard_cli_loop() -> str:
    """Redirect the multimer CLI's nested `write_outputs` to `loop_write`.

    Idempotent. Returns `guarded` or `stock:<reason>`.
    """
    import importlib
    import types

    try:
        M = importlib.import_module("atlasfold.cli.multimer")
        consts = list(M.run.__code__.co_consts)
        for c in consts:
            if (
                isinstance(c, types.CodeType)
                and c.co_name == "write_outputs"
                and "_afo_output_overlap_write" in c.co_names
            ):
                vars(M)["_afo_output_overlap_write"] = loop_write
                _GUARD["state"] = "guarded"
                return "guarded"
        idx = [i for i, c in enumerate(consts) if isinstance(c, types.CodeType) and c.co_name == "write_outputs"]
        if len(idx) != 1:
            raise LookupError(f"expected one write_outputs constant in run, got {len(idx)}")
        stock = consts[idx[0]]
        if stock.co_freevars:
            raise ValueError(f"write_outputs has free variables: {stock.co_freevars}")
        if (
            tuple(stock.co_varnames[: stock.co_argcount])
            != ("out_dir", "output", "format", "save_confidence_arrays", "save_distogram")
            or stock.co_kwonlyargcount
        ):
            raise ValueError(f"unexpected write_outputs signature: {stock.co_varnames[: stock.co_argcount]}")
        new = _cli_write_outputs.__code__
        kw = {"co_name": stock.co_name, "co_filename": stock.co_filename, "co_firstlineno": stock.co_firstlineno}
        if hasattr(stock, "co_qualname"):
            kw["co_qualname"] = stock.co_qualname
        new = new.replace(**kw)
        consts[idx[0]] = new
        vars(M)["_afo_output_overlap_write"] = loop_write
        _GUARD["stock_code"] = stock
        M.run.__code__ = M.run.__code__.replace(co_consts=tuple(consts))
        _GUARD["state"] = "guarded"
    except Exception as e:  # noqa: BLE001
        _GUARD["state"] = f"stock:{type(e).__name__}"
    return str(_GUARD["state"])


def _rss_mib() -> float:
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:  # noqa: BLE001
        return -1.0


def _mem_facts() -> dict:
    out = {"rss_mib": _rss_mib(), "pss_mib": -1.0, "uss_mib": -1.0}
    try:
        priv = 0
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                k = line.split(":")[0]
                if k == "Pss":
                    out["pss_mib"] = round(int(line.split()[1]) / 1024.0, 1)
                elif k in ("Private_Clean", "Private_Dirty", "Private_Hugetlb"):
                    priv += int(line.split()[1])
        out["uss_mib"] = round(priv / 1024.0, 1)
    except Exception:  # noqa: BLE001
        pass
    return out


def post_batch(*, complexes, outs, num_samples, return_distogram, post_fn=None, fmt="cif", memo=True, write=None):
    """Build one batch's outputs as in runner_multimer.py:277-324.

    `outs` is [(seed, out), ...] in upstream seed order. Returns (batch_outputs, stats).
    """
    import importlib

    RM = importlib.import_module(T_MULTI)
    MultimerFoldingOutput = RM.MultimerFoldingOutput
    if post_fn is None:
        post_fn = RM.MultimerFoldingRunner._make_outputs
    t0 = time.perf_counter()
    batch_size = len(complexes)
    model_outputs = [
        {} for _ in range(batch_size)
    ]
    batch_distogram_logits = [
        {} for _ in range(batch_size)
    ]
    distogram_boundaries = None
    for seed_value, out in outs:
        if return_distogram:
            distogram_boundaries = out["distogram.boundaries"]
        for batch_i, complex_input in enumerate(complexes):
            if return_distogram:
                length = complex_input.num_residues
                batch_distogram_logits[batch_i][seed_value] = out[
                    "distogram.logits"
                ][batch_i, :length, :length]
            model_outputs[batch_i].update(
                post_fn(
                    complex_input=complex_input,
                    out=out,
                    batch_idx=batch_i,
                    num_samples=num_samples,
                    seed=seed_value,
                )
            )
    batch_outputs = []
    for batch_i, outputs in enumerate(model_outputs):
        ranking = sorted(
            outputs.keys(), key=lambda k: outputs[k].ranking_score, reverse=True
        )
        batch_outputs.append(
            MultimerFoldingOutput(
                outputs,
                ranking,
                distogram_logits=batch_distogram_logits[batch_i],
                distogram_boundaries=distogram_boundaries,
            )
        )
    t1 = time.perf_counter()
    n_memo = 0
    if memo:
        for fo in batch_outputs:
            for sample in fo.outputs.values():
                n_memo += _precompute(sample, fmt)
    t2 = time.perf_counter()
    stats = {"outputs_s": round(t1 - t0, 4), "memo_s": round(t2 - t1, 4), "memo_n": n_memo, "pid": os.getpid()}
    stats.update(early_write(batch_outputs, write))
    return batch_outputs, stats


def _precompute(sample, fmt: str) -> int:
    """Precompute a sample's mmCIF or PDB text and confidence scores as in cli/multimer.py write_outputs."""
    kind = "mmcif" if fmt == "cif" else ("pdb" if fmt == "pdb" else None)
    n = 0
    if kind is not None:
        meth = getattr(type(sample), "to_" + kind, None)
        if meth is not None:
            meth = getattr(meth, "__wrapped_stock__", meth)
            sample.__dict__[MEMO_ATTR] = (kind, "multimer", meth(sample, model="multimer"))
            n = 1
    if hasattr(type(sample), "confidence_scores"):
        try:
            getattr(sample, "confidence_scores")
        except Exception:  # noqa: BLE001
            pass
    return n


def make_memo_method(stock, kind: str, ledger: Ledger):
    """Wrap `to_mmcif` or `to_pdb` to reuse text the worker precomputed for the same `model`."""

    def method(self, model=None):
        m = self.__dict__.get(MEMO_ATTR)
        if m is not None and m[0] == kind and m[1] == model:
            ledger.count("memo_served")
            return m[2]
        return stock(self, model=model)

    method.__name__ = "to_" + kind
    method.__qualname__ = f"ProteinMultimerOutput.to_{kind}[atlasfold_opt:output_overlap:memo]"
    return method


def _worker_main(conn, workdir: str, opts: dict) -> None:
    """Run the output worker loop in a spawned process without GPUs.

    Removes `atlasfold_opt` import hooks so the worker runs unmodified AtlasFold code.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("ATLASFOLD_OPT", None)
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")  # Default to the four Numba threads that upstream requests.
    try:
        import signal

        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:  # noqa: BLE001
        pass
    sys.meta_path[:] = [
        f
        for f in sys.meta_path
        if not (type(f).__name__ == "_Finder" and (type(f).__module__ or "").startswith("atlasfold_opt"))
    ]
    try:
        err = open(os.path.join(workdir, "worker.stderr"), "a", buffering=1)
        os.dup2(err.fileno(), 2)
        sys.stderr = err
        import faulthandler

        faulthandler.enable(err)
    except Exception:  # noqa: BLE001
        pass
    try:
        os.nice(int(opts.get("nice", 0)))
    except Exception:  # noqa: BLE001
        pass
    t0 = time.perf_counter()
    try:
        import importlib
        import warnings

        warnings.simplefilter("ignore")
        importlib.import_module("numpy")
        importlib.import_module(T_MULTI)
        conn.send(
            (
                "ready",
                dict(
                    _mem_facts(),
                    pid=os.getpid(),
                    boot_s=round(time.perf_counter() - t0, 2),
                    cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    nice=opts.get("nice", 0),
                ),
            )
        )
    except BaseException as e:  # noqa: BLE001
        try:
            conn.send(("init_error", f"{type(e).__name__}: {e}", traceback.format_exc()))
        finally:
            return
    idle = True
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if not msg or msg[0] == "stop":
            if not idle:  # Jobs may have run user code, so exit normally.
                return
            # Skip slow interpreter teardown.
            try:
                atexit._run_exitfuncs()
                sys.stdout.flush()
            finally:
                os._exit(0)
        if msg[0] != "job":
            continue
        idle = False
        _, job_id, path = msg[:3]
        t1 = time.perf_counter()
        try:
            with open(path, "rb") as f:
                job = pickle.load(f)
            t2 = time.perf_counter()
            batch_outputs, stats = post_batch(**job)
            t3 = time.perf_counter()
            out_path = path + ".out"
            with open(out_path, "wb") as f:
                pickle.dump(batch_outputs, f, protocol=pickle.HIGHEST_PROTOCOL)
            t4 = time.perf_counter()
            try:
                os.unlink(path)
            except OSError:
                pass
            stats.update(
                _mem_facts(),
                load_s=round(t2 - t1, 4),
                post_s=round(t3 - t2, 4),
                dump_s=round(t4 - t3, 4),
                wall_end=time.time(),
            )
            conn.send(("done", job_id, out_path, stats))
        except BaseException as e:  # noqa: BLE001
            try:
                conn.send(("error", job_id, f"{type(e).__name__}: {e}"))
            except Exception:  # noqa: BLE001
                return


@contextlib.contextmanager
def _spawn_env():
    """Temporarily hide GPUs, unset ATLASFOLD_OPT and keep the child from rerunning `__main__`."""
    keep = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTHONSAFEPATH", "ATLASFOLD_OPT")}
    main = sys.modules.get("__main__")
    spec, had_file, file_ = getattr(main, "__spec__", None), hasattr(main, "__file__"), getattr(main, "__file__", None)
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONSAFEPATH="1")
    os.environ.pop("ATLASFOLD_OPT", None)
    try:
        if main is not None:
            try:
                main.__spec__ = None
                if had_file:
                    del main.__file__
            except Exception:  # noqa: BLE001
                pass
        yield
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if main is not None:
            try:
                main.__spec__ = spec
                if had_file:
                    main.__file__ = file_
            except Exception:  # noqa: BLE001
                pass


class _Worker:
    """Caller-side handle to the output worker process.

    Messages are read on the calling thread only.
    """

    def __init__(self, ledger: Ledger):
        self.ledger = ledger
        self.proc = None
        self.conn = None
        self.dir = None
        self.ready: Optional[dict] = None
        self.dead: Optional[str] = None
        self.results: Dict[int, tuple] = {}
        self.cancelled = set()  # Ids of cancelled jobs, whose results are discarded when they arrive.

    def start(self) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.dir = tempfile.mkdtemp(prefix="afo_output_overlap_")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self.proc = ctx.Process(
            target=_worker_main, args=(child_conn, self.dir, {"nice": WORKER_NICE}), name=WORKER_NAME, daemon=True
        )
        with _spawn_env():
            self.proc.start()
        child_conn.close()
        self.conn = parent_conn
        atexit.register(self.stop)

    def _pump(self) -> None:
        if self.dead is not None or self.conn is None:
            return
        try:
            while self.conn.poll(0):
                msg = self.conn.recv()
                kind = msg[0]
                if kind == "ready":
                    self.ready = dict(msg[1])
                    self._mem(self.ready)
                    self.ledger.set("worker_boot_s", self.ready.get("boot_s"))
                elif kind in ("done", "error"):
                    if int(msg[1]) in self.cancelled:
                        self.cancelled.discard(int(msg[1]))
                        if kind == "done":
                            try:
                                os.unlink(msg[2])
                            except OSError:
                                pass
                        continue
                    self.results[int(msg[1])] = msg
                    if kind == "done":
                        self._mem(msg[3] or {})
                elif kind == "init_error":
                    self._die("init:" + str(msg[1]).split(":", 1)[0].strip()[:40], detail=msg[2])
                    return
        except (EOFError, OSError) as e:
            self._die(f"pipe:{type(e).__name__}")
            raise_if_from_a_signal(e)

    def _mem(self, facts: dict) -> None:
        for k in ("rss_mib", "pss_mib", "uss_mib"):
            try:
                v = float(facts.get(k, -1.0))
            except Exception:  # noqa: BLE001
                v = -1.0
            self.ledger.peak("worker_" + k, v)

    def _die(self, reason: str, detail: str = "") -> None:
        if self.dead is None:
            code = None
            try:
                if self.proc is not None and not self.proc.is_alive():
                    code = self.proc.exitcode
            except Exception:  # noqa: BLE001
                pass
            self.dead = reason if code is None else f"{reason}:exitcode={code}"
            self.ledger.set("worker_dead", self.dead)
            if detail:
                self.ledger.set("worker_detail", detail.strip().splitlines()[-1][:160] if detail.strip() else "")

    def usable(self) -> bool:
        self._pump()
        if self.dead is None and (self.proc is None or not self.proc.is_alive()):
            self._die("died")
        return self.dead is None

    def wait_ready(self) -> bool:
        t = time.perf_counter()
        try:
            while self.usable() and self.ready is None:
                self.conn.poll(0.5)
            return self.dead is None
        finally:
            waited = time.perf_counter() - t
            if waited > 0.001:
                self.ledger.set("boot_wait_s", round(float(self.ledger.get("boot_wait_s", 0.0)) + waited, 3))

    def submit(self, job_id: int, payload: dict) -> str:
        path = os.path.join(self.dir, f"job{job_id:05d}.pkl")
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        self.conn.send(("job", int(job_id), path))
        return path

    def result(self, job_id: int, block: bool):
        waited = 0.0
        try:
            while True:
                self._pump()
                if job_id in self.results:
                    return self.results.pop(job_id)
                if self.dead is not None:
                    return ("dead", job_id, self.dead)
                if not block:
                    return None
                t = time.perf_counter()
                got = self.conn.poll(1.0)
                waited += time.perf_counter() - t
                if not got and self.dead is None and not self.proc.is_alive():
                    self._pump()  # A last message may still be in the pipe.
                    if job_id in self.results:
                        return self.results.pop(job_id)
                    self._die("died")
        finally:
            if waited:
                self.ledger.set("wait_s", round(float(self.ledger.get("wait_s", 0.0)) + waited, 3))

    def worker_stderr_tail(self, n: int = 12) -> str:
        try:
            with open(os.path.join(self.dir, "worker.stderr"), "r", errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""

    def stop(self) -> None:
        proc, conn, self.proc, self.conn = self.proc, self.conn, None, None
        try:
            if conn is not None:
                try:
                    conn.send(("stop",))
                except Exception:  # noqa: BLE001
                    pass
            if proc is not None:
                proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)
        except Exception:  # noqa: BLE001
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
            if self.dir and os.path.isdir(self.dir):
                shutil.rmtree(self.dir, ignore_errors=True)


def start_worker(ledger: Ledger) -> "Optional[_Worker]":
    global _WORKER
    if _WORKER is not None and _WORKER.dead is None and _WORKER.proc is not None and _WORKER.proc.is_alive():
        _WORKER.ledger = ledger
        return _WORKER
    w = _Worker(ledger)
    try:
        w.start()
    except Exception as e:  # noqa: BLE001
        ledger.set("worker_dead", f"unavailable:{type(e).__name__}")
        w.dead = f"unavailable:{type(e).__name__}"
        try:
            w.stop()
        except Exception:  # noqa: BLE001
            pass
        _WORKER = w
        return None
    _WORKER = w
    return w


def stop_worker() -> None:
    global _WORKER
    if _WORKER is not None:
        _WORKER.stop()
    _WORKER = None


class _Pipeline:
    """Track the batches of one `fold_iter_batch` call and yield their outputs in order."""

    def __init__(
        self,
        worker: "Optional[_Worker]",
        ledger: Ledger,
        *,
        post_fn,
        fmt: str,
        num_samples: int,
        return_distogram: bool,
        write: dict = None,
    ):
        self.worker, self.ledger, self.post_fn, self.fmt = worker, ledger, post_fn, fmt
        self.write = dict(write or {})
        self.num_samples, self.return_distogram = int(num_samples), bool(return_distogram)
        self.pending = deque()
        self.n = 0

    def _acc(self, key: str, seconds: float) -> None:
        self.ledger.set(key, round(float(self.ledger.get(key, 0.0)) + float(seconds), 3))

    def submit(self, complexes, outs, *, last: bool = False) -> None:
        self.n = next(_JOB_IDS)
        entry = {
            "id": self.n,
            "complexes": complexes,
            "outs": outs,
            "where": "caller",
            "names": "+".join(getattr(c, "name", "?") for c in complexes),
        }
        w = self.worker
        if last:  # No forward pass follows the last batch, so build its outputs here.
            entry["result"] = self._inline(entry, word="last")
            self.pending.append(entry)
            return
        if w is not None and w.usable() and w.wait_ready():
            t = time.perf_counter()
            try:
                w.submit(
                    self.n,
                    dict(
                        complexes=complexes,
                        outs=outs,
                        num_samples=self.num_samples,
                        return_distogram=self.return_distogram,
                        post_fn=self.post_fn,
                        fmt=self.fmt,
                        memo=bool(self.write),
                        write=self.write or None,
                    ),
                )
                entry["where"] = "worker"
                self.ledger.count("queued")
            except Exception as e:  # noqa: BLE001
                raise_if_from_a_signal(e)
                self.ledger.fallback(f"worker:submit:{type(e).__name__}")
            self._acc("xfer_s", time.perf_counter() - t)
        elif w is None:
            self.ledger.fallback(
                f"worker:{_WORKER.dead}" if _WORKER is not None and _WORKER.dead else "worker:unavailable"
            )
        else:
            self.ledger.fallback(f"worker:{w.dead or 'died'}")
        self.pending.append(entry)
        self.ledger.peak("max_inflight", sum(1 for e in self.pending if e["where"] == "worker"))

    def _inline(self, entry, word: str = "inline"):
        """Build a batch's outputs on the caller's thread."""
        for ending in (".pkl", ".pkl.out") if self.worker else ():  # A failed job's files may be filling the disk.
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(self.worker.dir, f"job{entry['id']:05d}{ending}"))
        t = time.perf_counter()
        batch_outputs, _stats = post_batch(
            complexes=entry["complexes"],
            outs=entry["outs"],
            num_samples=self.num_samples,
            return_distogram=self.return_distogram,
            post_fn=self.post_fn,
            fmt=self.fmt,
            memo=False,
        )
        self._acc(word + "_s", time.perf_counter() - t)
        self.ledger.count(word)
        return batch_outputs

    def _serve(self, entry):
        self.ledger.serve(f"B{len(entry['complexes'])}x{len(entry['outs'])}seed")

    def drain(self, *, block: bool):
        while self.pending:
            head = self.pending[0]
            if head["where"] == "caller":
                self.pending.popleft()
                out = head.pop("result", None)
                if out is None:
                    out = self._inline(head)
                self._serve(head)
                yield out
                continue
            inflight = sum(1 for e in self.pending if e["where"] == "worker")
            r = self.worker.result(head["id"], block=block or inflight > MAX_INFLIGHT)
            if r is None:
                return
            self.pending.popleft()
            t = time.perf_counter()
            if r[0] == "done":
                try:
                    with open(r[2], "rb") as f:
                        batch_outputs = pickle.load(f)
                except FileNotFoundError as e:
                    r = ("error", r[1], f"{type(e).__name__}: {e}")
            if r[0] == "done":
                try:
                    os.unlink(r[2])
                except OSError:
                    pass
                self._acc("xfer_s", time.perf_counter() - t)
                stats = r[3] or {}
                self._acc("post_s", float(stats.get("post_s", 0.0)))
                self._acc("outputs_s", float(stats.get("outputs_s", 0.0)))
                self._acc("memo_s", float(stats.get("memo_s", 0.0)))
                self._acc("worker_io_s", float(stats.get("load_s", 0.0)) + float(stats.get("dump_s", 0.0)))
                self._acc("early_write_s", float(stats.get("early_s", 0.0)))
                self.ledger.set(
                    "early_written", int(self.ledger.get("early_written", 0)) + int(stats.get("early_n", 0) or 0)
                )
                WRITTEN.update(stats.get("written") or {})
                if stats.get("early_err"):
                    self.ledger.set("early_failed", str(stats["early_err"]))
                self._serve(head)
                yield batch_outputs
            else:  # The worker failed or died. An error in the output code itself is raised again here.
                from ..stack import lose

                self.ledger.fallback("worker:" + ("error" if r[0] == "error" else r[2]))
                out = self._inline(head)
                lose({LEVER: f"its worker process failed ({r[2]})"})
                self._serve(head)
                yield out

    def settle(self) -> None:
        post, wait = float(self.ledger.get("post_s", 0.0)), float(self.ledger.get("wait_s", 0.0))
        self.ledger.set("overlapped_s", round(max(0.0, post - wait), 3))

    def cancel(self) -> None:
        for e in list(self.pending):
            if e["where"] == "worker" and self.worker is not None:
                r = self.worker.results.pop(e["id"], None)
                if r is None:
                    self.worker.cancelled.add(e["id"])
                elif r[0] == "done":
                    try:
                        os.unlink(r[2])
                    except OSError:
                        pass
        self.pending.clear()


def _note_batch(complexes, bucket_length) -> None:
    try:
        from .. import phase_timing as PT

        PT.note_batch(complexes, bucket_length)
    except Exception:  # noqa: BLE001
        pass


def _host_code(RM) -> dict:
    owners = (
        RM,
        getattr(RM, "rasa", RM),
        getattr(RM, "confidence_metrics", RM),
        sys.modules.get("atlasfold.common.file_io", RM),
        sys.modules.get("atlasfold.common.residue_constants", RM),
        RM.MultimerFoldingOutput,
        *getattr(RM.ProteinMultimerOutput, "__mro__", ()),
    )
    things = [x for owner in owners for name, x in vars(owner).items() if not name.startswith("__")]
    return {id(x): x for x in (*things, getattr(RM.MultimerFoldingRunner, "_make_outputs", None))}


def make_fold_iter_batch(stock, ledger: Ledger, RM):
    """Build the pipelined fold_iter_batch.

    The restated MultimerFoldingRunner.fold_iter_batch (runner_multimer.py:241-325) runs forward
    passes in the calling thread and output processing in the worker process.
    """
    SamplingConfig = RM.SamplingConfig

    def fold_iter_batch(
        self,
        inputs,
        *,
        num_samples: int = 5,
        seeds=1,
        num_recycles: int = 10,
        sampling_config=None,
        mlm_prob: float = 0.20,
        length_buckets=None,
        max_tokens_per_batch: int = 1024,
        return_distogram: bool = False,
    ):
        if not enabled() or _host_code(RM).keys() != _GUARD["host_code"].keys():
            step_aside(
                ledger, TAG, "patched", "the original code is edited or patched"
            ) if enabled() else ledger.fallback("disabled")
            yield from stock(
                self,
                inputs,
                num_samples=num_samples,
                seeds=seeds,
                num_recycles=num_recycles,
                sampling_config=sampling_config,
                mlm_prob=mlm_prob,
                length_buckets=length_buckets,
                max_tokens_per_batch=max_tokens_per_batch,
                return_distogram=return_distogram,
            )
            return
        # This is upstream's preamble, verbatim (runner_multimer.py:254-270).
        seeds = [seeds] if isinstance(seeds, int) else list(seeds)

        if len(inputs) == 0:
            raise ValueError("No inputs provided.")
        if len(seeds) == 0:
            raise ValueError("No seeds provided.")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}.")
        if max_tokens_per_batch <= 0:
            raise ValueError(
                f"max_tokens_per_batch must be positive, got {max_tokens_per_batch}."
            )
        if sampling_config is None:
            sampling_config = SamplingConfig(num_steps=200)

        normalized_inputs = self._normalize_inputs(inputs)
        bucketed_inputs = self._bucket_inputs(normalized_inputs, length_buckets)

        ledger.set("worker", "process")
        ledger.set("threads", 0)
        worker = start_worker(ledger)
        wo = {} if patched(self.fold_iter_batch) else write_opts()
        WRITTEN.clear()  # Clear records from earlier calls so they are not mistaken for this call's outputs.
        ledger.set("early_by", "worker" if wo.get("out_dir") else "loop:no_out_dir")
        pipe = _Pipeline(
            worker,
            ledger,
            post_fn=self._make_outputs,
            fmt=wo.get("format"),
            num_samples=num_samples,
            return_distogram=return_distogram,
            write=wo,
        )
        try:
            batches = iter(self._iter_batch(bucketed_inputs, max_tokens_per_batch))
            nxt = next(batches, None)
            while nxt is not None:
                # Look ahead one batch to detect the run's last batch.
                (bucket_length, complexes), nxt = nxt, next(batches, None)
                _note_batch(complexes, bucket_length)  # Attribute timings to this batch, not the look-ahead one.
                batch = self._make_batch_features(complexes, bucket_length)
                outs, began = [], time.perf_counter()
                for seed_value in seeds:
                    out = self.model_run(
                        batch,
                        seed=seed_value,
                        num_samples=num_samples,
                        num_recycles=num_recycles,
                        mlm_prob=mlm_prob,
                        sampling_config=sampling_config,
                        return_distogram=return_distogram,
                    )
                    outs.append((seed_value, out))
                pipe.submit(complexes, outs, last=nxt is None)
                slow = (
                    time.perf_counter() - began > 20 * len(seeds)
                    or nxt is not None
                    and nxt[0] > max(1024, bucket_length)
                )
                # If the worker isn't writing files, flush pending batches before a slow forward
                # pass so they aren't lost if the process is killed.
                for batch_outputs in pipe.drain(block=slow and not wo.get("out_dir")):
                    yield batch_outputs
            for batch_outputs in pipe.drain(block=True):
                yield batch_outputs
        except GeneratorExit:
            pipe.cancel()
            raise
        except Exception:
            # If a forward pass raises, yield the batches already computed, then re-raise, as upstream would.
            try:
                for batch_outputs in pipe.drain(block=True):
                    yield batch_outputs
            except GeneratorExit:
                pipe.cancel()
                raise
            except Exception as e2:  # noqa: BLE001
                ledger.set("drain_after_error", type(e2).__name__)
            raise
        finally:
            pipe.cancel()
            pipe.settle()
            if worker is not None:
                worker._pump()  # Collect the worker's boot and memory stats even if no batch was handed over.

    fold_iter_batch.__qualname__ = "MultimerFoldingRunner.fold_iter_batch[atlasfold_opt:output_overlap]"
    return fold_iter_batch


def make_monomer_passthrough(stock, ledger: Ledger):
    def fold_iter_batch(self, *a, **k):
        ledger.fallback("runner:monomer")
        return stock(self, *a, **k)

    fold_iter_batch.__qualname__ = "FoldingRunner.fold_iter_batch[atlasfold_opt:output_overlap:stock_by_name]"
    return fold_iter_batch


def uninstall(stop: bool = True) -> None:
    import importlib

    RM = importlib.import_module(T_MULTI)
    R = importlib.import_module(T_MONO)
    for owner, attr in ((RM.MultimerFoldingRunner, "fold_iter_batch"), (R.FoldingRunner, "fold_iter_batch")):
        f = getattr(owner, attr, None)
        if f is not None and hasattr(f, "__wrapped_stock__"):
            setattr(owner, attr, f.__wrapped_stock__)
    for attr in ("to_mmcif", "to_pdb"):
        if attr in vars(RM.ProteinMultimerOutput) and hasattr(
            vars(RM.ProteinMultimerOutput)[attr], "__wrapped_stock__"
        ):
            delattr(RM.ProteinMultimerOutput, attr)
    if stop:
        stop_worker()


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        RM = importlib.import_module(T_MULTI)
        R = importlib.import_module(T_MONO)
    except Exception as e:  # noqa: BLE001
        return Installed(LEVER, False, reason=f"{type(e).__name__}: {e}")
    cls = RM.MultimerFoldingRunner
    stock = cls.fold_iter_batch
    if hasattr(stock, "__wrapped_stock__") or "[atlasfold_opt:" in getattr(stock, "__qualname__", ""):
        return Installed(LEVER, False, reason=f"not_innermost:{getattr(stock, '__qualname__', '?')}")
    bad = changed_sources()
    if bad:
        return Installed(LEVER, False, reason="source:" + ",".join(f"{k}={v[:12]}" for k, v in bad.items()))
    from ..registry import LEVERS

    words = tuple(LEVERS[LEVER]["expected"]) if LEVER in LEVERS else ("disabled", "runner:monomer")
    ledger = Ledger(
        NAME,
        impl=f"pipeline:caller-forward+worker-process-outputs(inflight<={MAX_INFLIGHT})",
        origin="kit",
        expected=words,
        max_shapes=8,
    )
    for k in (
        "queued", "last", "inline", "wait_s", "boot_wait_s", "post_s", "xfer_s", "overlapped_s", "max_inflight",
        "early_written", "early_write_s", "written_once", "loop_written",
    ):
        ledger.set(k, 0)
    _GUARD["ledger"] = ledger
    ledger.set("loop_write", guard_cli_loop())
    ledger.set("worker", "process")
    ledger.set("threads", 0)
    rebind(cls, "fold_iter_batch", make_fold_iter_batch(stock, ledger, RM), stock)
    mono_stock = R.FoldingRunner.fold_iter_batch
    if not hasattr(mono_stock, "__wrapped_stock__"):
        rebind(R.FoldingRunner, "fold_iter_batch", make_monomer_passthrough(mono_stock, ledger), mono_stock)
    PMO = RM.ProteinMultimerOutput
    for kind in ("mmcif", "pdb"):
        attr = "to_" + kind
        if attr not in vars(PMO):
            inherited = getattr(PMO, attr)
            rebind(
                PMO,
                attr,
                make_memo_method(
                    lambda self, model, attr=attr: getattr(super(PMO, self), attr)(model=model), kind, ledger
                ),
                inherited,
            )
    # Edited or patched upstream code may behave differently in a separate process, so skip the worker.
    changed = (
        edited(*STOCK) or edited(*WRITERS) or edited_at_import(*IMPORTED) or patched(stock, *_host_code(RM).values())
    )
    _GUARD["host_code"] = {} if changed else _host_code(RM)
    started = "not_started:patched" if changed else "not_started:disabled"
    if enabled() and not changed:  # Boot the worker now so its startup overlaps the model load.
        w = start_worker(ledger)
        started = "started" if w is not None else f"unavailable:{_WORKER.dead if _WORKER is not None else '?'}"
    ledger.set("worker_start", started)

    def gate():
        return ledger.gate(require_served=False)

    return Installed(
        LEVER,
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[gate],
        facts={"ledger": ledger, "max_inflight": MAX_INFLIGHT, "enabled": enabled(), "worker": (lambda: _WORKER)},
    )
