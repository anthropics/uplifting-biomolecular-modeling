"""Write Boltz outputs in the background while the next item is predicted.

The tensors that the writer reads are copied to pinned host memory on a side stream. A helper
process runs upstream's BoltzWriter.write_on_batch_end and moves the files. Embeddings whose values
fit in 16 bits are saved uncompressed. Some predictions, such as those with tied confidence scores,
are written inline.
"""

from __future__ import annotations

import glob
import os
import queue
import shutil
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
SWITCH = "BOLTZ_WRITER"
WORD = "overlap"
THREAD = "thread"  # Debug option: write in the consumer thread instead of a process.
LEVERS = ("writer_overlap",)
STRATEGY = "LOCAL.boltz2.writer_overlap"
IMPL = "boltz2_opt.writer"
WRITER_MODULE = "boltz.data.write.writer"
SPAWN = "boltz2_opt.writer:spawn"  # Passed to prep.Zygote.run() to start the writer process.
MAX_PENDING = 4  # submit() waits when more than this many writes are in flight.
# Prediction outputs that BoltzWriter.write_on_batch_end reads.
READ_KEYS = (
    "coords", "masks", "confidence_score", "plddt", "pae", "pde", "ptm", "iptm", "ligand_iptm", "protein_iptm",
    "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde", "pair_chains_iptm",
)
EMBED_KEYS = ("s", "z")  # Needed only when write_embeddings is set.

STATE: Dict[str, Any] = {
    "installed": False,
    "disposition": None,
    "backend": None,
    "orig": None,
    "helper": None,
    "helper_pid": None,
    "forked_before_cuda": None,
    "helper_cuda_initialized": None,
    "items": 0,
    "submitted": 0,
    "served": 0,
    # Items written inline because `_inline_reason` flagged them, and counts by reason.
    "inline": 0,
    "inline_by": {},
    # Items written inline because the background writer was unavailable or staging failed.
    "fallback": 0,
    "fallback_by": {},
    "failed": 0,
    "errors": [],
    "moves": 0,
    "moves_done": 0,
    "queued_max": 0,
    "join_s": 0.0,
    "bytes_written": 0,
    "stage_ms_max": 0.0,
    "stage_ms_total": 0.0,
    "wait_ms_total": 0.0,
    "write_s_total": 0.0,
    "move_s_total": 0.0,
    "d2h_wait_ms_total": 0.0,
    "dead": None,  # Why the background writer died. Later items are written inline.
    "current": None,
    "per_item": [],
    "joined": False,
}
_LOCK = threading.Lock()
_COND = threading.Condition(_LOCK)
_PENDING: Dict[str, int] = {}  # name -> outstanding background jobs
_INFLIGHT: List[dict] = []
_DONE: List[dict] = []
_Q: "queue.Queue" = queue.Queue()
_THREAD: Optional[threading.Thread] = None
_STREAMS: Dict[Any, Any] = {}
_POOL: Dict[tuple, List[Any]] = {}  # (dtype, shape) -> free pinned host tensors
_SEQ = [0]


def _say(*words) -> None:
    sys.stderr.write(f"[{TAG} writer] " + " ".join(str(w) for w in words) + "\n")
    sys.stderr.flush()


def _env(environ=None):
    return os.environ if environ is None else environ


def words(environ=None) -> List[str]:
    return [w.strip() for w in (_env(environ).get(SWITCH) or "").split(",") if w.strip()]


def requested(environ=None) -> bool:
    return WORD in words(environ)


def levers_of(environ=None) -> List[str]:
    return list(LEVERS) if requested(environ) else []


def problems(environ=None) -> List[str]:
    """Return errors for invalid BOLTZ_WRITER values."""
    bad = [w for w in words(environ) if w not in (WORD, THREAD)]
    out = [f"{SWITCH}: unknown option(s) {','.join(bad)} (supported: {WORD}[,{THREAD}])"] if bad else []
    if THREAD in words(environ) and WORD not in words(environ):
        out.append(f"{SWITCH}={THREAD} requires {WORD}. Use {SWITCH}={WORD},{THREAD}.")
    return out


def backend_of(environ=None) -> str:
    return "thread" if THREAD in words(environ) else "process"


_WRITERS: Dict[tuple, Any] = {}


def _original():
    """Return upstream's BoltzWriter.write_on_batch_end."""
    if STATE.get("orig") is not None:
        return STATE["orig"]
    import importlib

    return importlib.import_module(WRITER_MODULE).BoltzWriter.write_on_batch_end


def _writer_for(cfg: dict):
    key = tuple(sorted(cfg.items()))
    w = _WRITERS.get(key)
    if w is None:
        import importlib

        W = importlib.import_module(WRITER_MODULE).BoltzWriter
        w = W(
            data_dir=cfg["data_dir"],
            output_dir=cfg["output_dir"],
            output_format=cfg["output_format"],
            boltz2=cfg["boltz2"],
            write_embeddings=cfg["write_embeddings"],
        )
        _WRITERS[key] = w
    return w


def _to_numpy(x):
    """Convert host tensors to tagged numpy views for sending to the helper."""
    import torch

    if isinstance(x, torch.Tensor):
        return ("t", x.detach().numpy())
    if isinstance(x, dict):
        return {k: _to_numpy(v) for k, v in x.items()}
    return x


def _to_torch(x):
    import numpy as np
    import torch

    if isinstance(x, tuple) and len(x) == 2 and x[0] == "t" and isinstance(x[1], np.ndarray):
        return torch.from_numpy(x[1])
    if isinstance(x, dict):
        return {k: _to_torch(v) for k, v in x.items()}
    return x


NONPOLYMER = 3


def ligand_means(plddt, data_dir: str, record) -> dict:
    """Average each ligand residue's pLDDT per sample, as in to_mmcif's own call to mean().

    Pass GPU tensors, since a CPU mean can round differently.
    """
    import numpy as np
    import torch

    means, start = {}, 0
    with np.load(os.path.join(data_dir, f"{record.id}.npz")) as structure:
        chains, atoms = structure["chains"][structure["mask"]], structure["residues"]["atom_num"].tolist()
    for chain in chains:
        for n in atoms[chain["res_idx"] : chain["res_idx"] + chain["res_num"]]:
            tokens = n if chain["mol_type"] == NONPOLYMER else 1
            if tokens > 1:
                means[start, start + tokens] = torch.stack([sample[start : start + tokens].mean() for sample in plddt])
            start += tokens
    return means


class _Plddts:
    def __init__(self, values, means: dict):
        self.values, self.means, self.cpu = values, means, values.cpu

    def __getitem__(self, at):
        return self.means.get((at.start, at.stop), self.values[at]) if isinstance(at, slice) else self.values[at]


def store_narrow_embeddings(prediction: dict, folder: str, name: str) -> None:
    """If z's values fit in 16 bits, pop s and z from `prediction` and save them uncompressed.

    Compressing z is much slower in that case.
    """
    import numpy as np

    # Values cast from float16 or bfloat16 have the low 13 bits zero.
    if "z" in prediction and not (prediction["z"][0, 0].contiguous().numpy().view(np.int32) & 0x1FFF).any():
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        np.savez(
            os.path.join(folder, name, f"embeddings_{name}.npz"),
            **{key: prediction.pop(key).numpy() for key in EMBED_KEYS},
        )


def do_write(cfg: dict, prediction: dict, records: list) -> dict:
    """Run upstream's write_on_batch_end on host tensors and list the files written."""
    w = _writer_for(cfg)
    t = time.perf_counter()
    store_narrow_embeddings(prediction := dict(prediction), cfg["output_dir"], records[0].id)
    if means := prediction.get("ligand_means"):
        prediction = dict(
            prediction,
            plddt=[
                _Plddts(values, {span: mean[k] for span, mean in means.items()})
                for k, values in enumerate(prediction["plddt"])
            ],
        )
    _original()(w, None, None, prediction, None, {"record": records}, 0, 0)
    dt = time.perf_counter() - t
    files = {}
    for r in records:
        d = os.path.join(cfg["output_dir"], r.id)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p):
                    files[f"{r.id}/{f}"] = os.path.getsize(p)
    return {"write_s": round(dt, 4), "files": files}


def move_file(source, target) -> None:
    try:
        os.rename(source, target)
    except OSError:
        from .resume import _no_setuid

        with _no_setuid():
            shutil.move(source, target)


def do_move(pred_dir: str, dst: str) -> dict:
    """Move every file in pred_dir into dst."""
    t = time.perf_counter()
    os.makedirs(dst, exist_ok=True)
    files = sorted(file for names in ("*", ".*") for file in glob.glob(os.path.join(glob.escape(pred_dir), names)))
    nbytes = 0
    for f in files:
        try:
            nbytes += os.path.getsize(f)
        except OSError:
            pass
        move_file(f, os.path.join(dst, os.path.basename(f)))
    return {"files": [os.path.basename(f) for f in files], "bytes": nbytes, "move_s": round(time.perf_counter() - t, 4)}


def _helper_main(address: str, ready_fd: int) -> None:
    """Handle write and move jobs received over a Unix socket."""
    import multiprocessing
    from multiprocessing.connection import Listener
    import torch

    key = multiprocessing.current_process().authkey
    with Listener(address, family="AF_UNIX", backlog=1, authkey=key) as listener:
        sys.stdout.write(f"ready pid={os.getpid()} cuda_initialized={torch.cuda.is_initialized()}\n")
        sys.stdout.flush()
        os.close(ready_fd)
        conn = listener.accept()
    conn.send(("hello", os.getpid(), bool(torch.cuda.is_initialized()), torch.__version__))
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            break
        if job is None:
            break
        kind, seq = job[0], job[1]
        try:
            if kind == "write":
                _, _, cfg, payload, records = job
                info = do_write(cfg, _to_torch(payload), records)
            elif kind == "move":
                _, _, pred_dir, dst = job
                info = do_move(pred_dir, dst)
            else:
                raise ValueError(f"unknown job kind {kind!r}")
            conn.send(("ok", seq, info))
        except Exception as e:  # noqa: BLE001
            try:
                conn.send(("err", seq, f"{type(e).__name__}: {e}", traceback.format_exc()))
            except Exception:  # noqa: BLE001
                break
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass


def spawn(address: str) -> None:
    """Fork the writer process into a new session and return once it is listening."""
    r, w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            os.close(r)
            os.setsid()
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            _helper_main(address, w)
        except BaseException:
            code = 1
            try:
                sys.__stderr__.write(f"[{TAG} writer] the writer process crashed:\n{traceback.format_exc()}")
                sys.__stderr__.flush()
            except Exception:  # noqa: BLE001
                pass
        finally:
            os._exit(code)
    os.close(w)
    with os.fdopen(r) as fh:
        fh.read()
    print(f"helper pid={pid}")


class Helper:
    """Connection to the writer process. Not thread-safe."""

    def __init__(self):
        import multiprocessing
        import tempfile
        from multiprocessing.connection import Client
        from . import prep

        z = prep.zygote()
        if z is None or not hasattr(z, "run"):
            raise RuntimeError("no_zygote")
        d = z.describe() if hasattr(z, "describe") else {}
        if "zygote_pid" in d and d.get("zygote_pid") is None:
            z.start()
            d = z.describe()
        self.zygote_cuda_initialized = d.get("cuda_initialized_at_fork")
        self.dir = tempfile.mkdtemp(prefix="bz2wr_")
        self.address = os.path.join(self.dir, "s")
        res = z.run(SPAWN, address=self.address)
        if res.rc != 0 or "helper pid=" not in res.out:
            tail = (res.err or res.out).strip().splitlines()
            raise RuntimeError(f"spawn_failed:rc={res.rc}:{tail[-1][:120] if tail else '-'}")
        self.pid = int(res.out.split("helper pid=")[1].split()[0])
        self.conn = Client(self.address, family="AF_UNIX", authkey=multiprocessing.current_process().authkey)
        if not self.conn.poll(60.0):
            raise RuntimeError("spawn_failed:no_hello")
        hello = self.conn.recv()
        if not (isinstance(hello, tuple) and hello[:1] == ("hello",)):
            raise RuntimeError("spawn_failed:bad_hello")
        self.helper_cuda_initialized = bool(hello[2])

    def alive(self) -> bool:
        try:
            os.kill(self.pid, 0)
        except OSError:
            return False
        return not self.conn.closed

    def call(self, msg: tuple, poll_s: float = 1.0):
        """Send one job and wait for its reply.

        Raise RuntimeError if the helper dies.
        """
        seq = msg[1]
        try:
            self.conn.send(msg)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"helper_died:send:{type(e).__name__}") from None
        while True:
            try:
                ready = self.conn.poll(poll_s)
            except (EOFError, OSError) as e:
                raise RuntimeError(f"helper_died:{type(e).__name__}") from None
            if ready:
                try:
                    rep = self.conn.recv()
                except (EOFError, OSError) as e:
                    raise RuntimeError(f"helper_died:{type(e).__name__}") from None
                if rep[1] != seq:
                    continue
                return rep
            if not self.alive():
                raise RuntimeError("helper_died:gone")

    def close(self) -> None:
        for f in (
            lambda: self.conn.send(None),
            lambda: self.conn.close(),
            lambda: shutil.rmtree(self.dir, ignore_errors=True),
        ):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


def _pool_take(shape, dtype):
    import torch

    key = (dtype, tuple(shape))
    with _LOCK:
        free = _POOL.get(key)
        if free:
            return free.pop()
    return torch.empty(tuple(shape), dtype=dtype, pin_memory=True)


def _pool_give(bufs) -> None:
    with _LOCK:
        for b in bufs:
            _POOL.setdefault((b.dtype, tuple(b.shape)), []).append(b)


def _side_stream(device):
    import torch

    s = _STREAMS.get(device)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _STREAMS[device] = s
    return s


def _stage(x, staged: list, streams: dict):
    """Copy CUDA tensors in a nested dict to pinned host buffers on a side stream.

    The side stream waits on the compute stream, and record_stream keeps sources from being reused early.
    """
    import torch

    if isinstance(x, torch.Tensor):
        if not x.is_cuda:
            return x.detach()
        dev = x.device
        side = streams.get(dev)
        if side is None:
            side = _side_stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            streams[dev] = side
        h = _pool_take(x.shape, x.dtype)
        with torch.cuda.stream(side):
            h.copy_(x.detach(), non_blocking=True)
            x.record_stream(side)
        staged.append(h)
        return h
    if isinstance(x, dict):
        return {k: _stage(v, staged, streams) for k, v in x.items()}
    return x


def _inline_reason(prediction: dict) -> Optional[str]:
    """Return why this prediction must use upstream's writer inline, or None."""
    import torch

    if prediction.get("exception"):
        return "exception"
    cs = prediction.get("confidence_score")
    if isinstance(cs, torch.Tensor) and cs.numel() > 1:  # Tied or NaN scores may rank differently on CPU and GPU.
        ok = bool((~torch.isnan(cs)).all().item()) and int(torch.unique(cs).numel()) == int(cs.numel())
        if not ok:
            return "tied_scores"
    return None


def _write_on_batch_end(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx):
    orig = STATE["orig"]
    STATE["items"] += 1
    if STATE["dead"] or not STATE["installed"] or STATE["joined"]:
        why = STATE["dead"] or ("joined" if STATE["joined"] else "not_installed")
        STATE["fallback"] += 1
        STATE["fallback_by"][why] = STATE["fallback_by"].get(why, 0) + 1
        return orig(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx)
    why = _inline_reason(prediction)
    if why:
        STATE["inline"] += 1
        STATE["inline_by"][why] = STATE["inline_by"].get(why, 0) + 1
        wait_item(batch["record"][0].id)  # An earlier seed's files may still be in the same staging folder.
        return orig(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx)
    try:
        submit(self, prediction, batch)
    except Exception as e:  # noqa: BLE001
        why = f"stage_error:{type(e).__name__}"
        _say(
            f"failed to prepare the outputs for background writing ({type(e).__name__}: {e}). Writing this prediction "
            "with the original Boltz writer."
        )
        STATE["fallback"] += 1
        STATE["fallback_by"][why] = STATE["fallback_by"].get(why, 0) + 1
        wait_item(batch["record"][0].id)
        return orig(self, trainer, pl_module, prediction, batch_indices, batch, batch_idx, dataloader_idx)
    return None


def submit(writer, prediction: dict, batch: dict) -> dict:
    """Copy the writer's inputs to host memory and queue the write.

    Call from the predicting thread.
    """
    import torch

    t0 = time.perf_counter()
    cfg = {
        "data_dir": os.path.abspath(str(writer.data_dir)),
        "output_dir": os.path.abspath(str(writer.output_dir)),
        "output_format": writer.output_format,
        "boltz2": bool(writer.boltz2),
        "write_embeddings": bool(writer.write_embeddings),
    }
    keys = [k for k in READ_KEYS if k in prediction] + (
        [k for k in EMBED_KEYS if k in prediction] if writer.write_embeddings else []
    )
    sub = {"exception": False, **{k: prediction[k] for k in keys}}
    records = list(batch["record"])
    staged: list = []
    streams: dict = {}
    with torch.inference_mode():
        if "plddt" in sub and any(chain.mol_type == NONPOLYMER for chain in getattr(records[0], "chains", ())):
            sub["ligand_means"] = ligand_means(sub["plddt"], cfg["data_dir"], records[0])
        host = _stage(sub, staged, streams)
        events = []
        for dev, side in streams.items():
            ev = torch.cuda.Event()
            ev.record(side)
            # Order later compute-stream work, including graph replays, after the copies.
            torch.cuda.current_stream(dev).wait_event(ev)
            events.append(ev)
    nbytes = sum(int(h.numel()) * int(h.element_size()) for h in staged)
    _SEQ[0] += 1
    name, seed = STATE["current"] if STATE["current"] else (records[0].id if records else "?", None)
    job = {
        "kind": "write",
        "seq": _SEQ[0],
        "name": name,
        "seed": seed,
        "names": [r.id for r in records],
        "cfg": cfg,
        "host": host,
        "records": records,
        "events": events,
        "staged": staged,
        "t_submit": time.perf_counter(),
        "stage_bytes": nbytes,
        "done": False,
        "ok": None,
        "error": None,
        "info": None,
    }
    with _COND:
        for n in set(job["names"]) | {name}:
            _PENDING[n] = _PENDING.get(n, 0) + 1
        _INFLIGHT.append(job)
        STATE["submitted"] += 1
        STATE["queued_max"] = max(STATE["queued_max"], len(_INFLIGHT))
    _Q.put(job)
    ms = (time.perf_counter() - t0) * 1000.0
    STATE["stage_ms_max"] = max(STATE["stage_ms_max"], ms)
    STATE["stage_ms_total"] += ms
    if len(_INFLIGHT) > MAX_PENDING:
        tw = time.perf_counter()
        oldest = _INFLIGHT[0]
        with _COND:
            while not oldest["done"]:
                _COND.wait(0.5)
        STATE["wait_ms_total"] += (time.perf_counter() - tw) * 1000.0
    return job


def begin_item(name: str, seed) -> None:
    """Record the (name, seed) of the item about to be predicted."""
    STATE["current"] = (str(name), seed)


def finish_item(name: str, seed, pred_dir, dst) -> Optional[List[str]]:
    """Move the item's files, or queue the move behind a pending write and return None."""
    pred_dir, dst = os.path.abspath(str(pred_dir)), os.path.abspath(str(dst))
    with _COND:
        pending = _PENDING.get(str(name), 0) > 0 and STATE["installed"] and not STATE["joined"]
        if pending:
            _SEQ[0] += 1
            job = {
                "kind": "move",
                "seq": _SEQ[0],
                "name": str(name),
                "seed": seed,
                "pred_dir": pred_dir,
                "dst": dst,
                "t_submit": time.perf_counter(),
                "done": False,
                "ok": None,
                "error": None,
                "info": None,
            }
            _PENDING[str(name)] = _PENDING.get(str(name), 0) + 1
            STATE["moves"] += 1
    if pending:
        _Q.put(job)
        return None
    return do_move(pred_dir, dst)["files"]


def wait_item(name: str) -> float:
    """Block until no background job is pending for `name`.

    Call before the affinity step, which reads the structure files.
    """
    t = time.perf_counter()
    with _COND:
        while _PENDING.get(str(name), 0) > 0 and not STATE["dead"]:
            _COND.wait(0.5)
    dt = time.perf_counter() - t
    STATE["wait_ms_total"] += dt * 1000.0
    return dt


def collect() -> List[dict]:
    """Return and clear the jobs finished since the last call."""
    with _COND:
        out = list(_DONE)
        _DONE.clear()
    return out


def failed_count() -> int:
    return int(STATE["failed"])


def _complete(job: dict, ok: bool, info: Optional[dict], error: Optional[str]) -> None:
    job["ok"], job["info"], job["error"] = ok, info, error
    rec = {"kind": job["kind"], "name": job["name"], "seed": job["seed"], "ok": ok, "error": error, "seq": job["seq"]}
    if job["kind"] == "write":
        rec.update(
            write_s=(info or {}).get("write_s"),
            files=sorted((info or {}).get("files") or {}),
            stage_bytes=job.get("stage_bytes"),
        )
        if ok:
            STATE["served"] += 1
            STATE["write_s_total"] += float((info or {}).get("write_s") or 0.0)
            STATE["bytes_written"] += int(sum(((info or {}).get("files") or {}).values()))
    else:
        rec.update(
            files=list((info or {}).get("files") or []),
            bytes=(info or {}).get("bytes"),
            move_s=(info or {}).get("move_s"),
        )
        if ok:
            STATE["moves_done"] += 1
            STATE["move_s_total"] += float((info or {}).get("move_s") or 0.0)
    if not ok:
        STATE["failed"] += 1
        STATE["errors"].append(f"#{job['seq']} {job['kind']} {job['name']} s{job['seed']}: {error}")
        _say(f"FAILED {job['kind']} item={job['name']} seed={job['seed']} reason={error}")
    STATE["per_item"].append(
        {k: rec[k] for k in ("kind", "name", "seed", "ok", "write_s", "move_s", "stage_bytes") if k in rec}
    )
    with _COND:
        job["done"] = True
        names = (set(job.get("names") or []) | {job["name"]}) if job["kind"] == "write" else {job["name"]}
        for n in names:
            if _PENDING.get(n, 0) > 0:
                _PENDING[n] -= 1
        if job in _INFLIGHT:
            _INFLIGHT.remove(job)
        _DONE.append(rec)
        _COND.notify_all()


def _consumer() -> None:
    """Run queued jobs in the helper process, or in this thread if there is none."""
    helper = STATE.get("helper")
    while True:
        job = _Q.get()
        if job is None:
            break
        ok, info, error = False, None, None
        try:
            if STATE["dead"]:
                raise RuntimeError(STATE["dead"])
            if job["kind"] == "write":
                tw = time.perf_counter()
                for ev in job["events"]:
                    ev.synchronize()
                STATE["d2h_wait_ms_total"] += (time.perf_counter() - tw) * 1000.0
                if helper is not None:
                    rep = helper.call(("write", job["seq"], job["cfg"], _to_numpy(job["host"]), job["records"]))
                    if rep[0] != "ok":
                        raise RuntimeError(rep[2] + (("\n" + rep[3]) if len(rep) > 3 and rep[3] else ""))
                    info = rep[2]
                else:
                    import torch

                    with torch.inference_mode():
                        info = do_write(job["cfg"], job["host"], job["records"])
            else:
                if helper is not None:
                    rep = helper.call(("move", job["seq"], job["pred_dir"], job["dst"]))
                    if rep[0] != "ok":
                        raise RuntimeError(rep[2])
                    info = rep[2]
                else:
                    info = do_move(job["pred_dir"], job["dst"])
            ok = True
        except Exception as e:  # noqa: BLE001
            error = str(e).splitlines()[0][:400] if str(e) else type(e).__name__
            if str(e).startswith("helper_died") and not STATE["dead"]:
                STATE["dead"] = str(e).split(":")[0] + ":" + str(e).split(":")[1] if ":" in str(e) else str(e)
                _say(
                    f"the writer process stopped ({e}). Falling back to the original Boltz writer for all remaining "
                    f"predictions (fallback_by={STATE['dead']})."
                )
            if not str(e).startswith("helper_died"):
                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
        finally:
            if job["kind"] == "write":
                _pool_give(job.get("staged") or [])
                job["host"] = None
                job["staged"] = None
                job["records"] = None
            _complete(job, ok, info, error)


def join(timeout: Optional[float] = None) -> dict:
    """Finish pending jobs, stop the consumer thread and helper, and return the counters.

    Call before the worker reports results.
    """
    global _THREAD
    if STATE["joined"]:
        return census()
    t = time.perf_counter()
    STATE["joined"] = True
    if _THREAD is not None:
        _Q.put(None)
        _THREAD.join(timeout)
        if _THREAD.is_alive():  # Count writes still in flight as failed rather than dropping them silently.
            with _COND:
                hung = [j for j in _INFLIGHT if not j["done"]]
            for j in hung:
                _complete(j, False, None, "join_timeout")
        _THREAD = None
    h = STATE.get("helper")
    if h is not None:
        h.close()
        STATE["helper"] = None
    STATE["join_s"] = round(time.perf_counter() - t, 3)
    return census()


def census() -> dict:
    st = STATE
    return {
        "items": st["items"],
        "submitted": st["submitted"],
        "served": st["served"],
        "inline": st["inline"],
        "inline_by": dict(st["inline_by"]),
        "fallback": st["fallback"],
        "fallback_by": dict(st["fallback_by"]),
        "failed": st["failed"],
        "errors": list(st["errors"]),
        "moves": st["moves"],
        "moves_done": st["moves_done"],
        "queued_max": st["queued_max"],
        "join_s": st["join_s"],
        "bytes_written": st["bytes_written"],
        "complete": bool(
            st["joined"] and st["failed"] == 0 and st["served"] == st["submitted"] and st["moves_done"] == st["moves"]
        ),
    }


def dispositions() -> Dict[str, str]:
    d = STATE.get("disposition")
    return {"writer_overlap": d} if d else {}


def apply(spec=None) -> List[str]:
    """Start the background writer, patch BoltzWriter, and return the enabled optimizations."""
    if STATE["installed"]:
        return list(LEVERS)
    if not requested():
        return []
    bad = problems()
    if bad:
        raise RuntimeError("; ".join(bad))
    from .prefetch import worker_pipeline

    pipe = worker_pipeline()
    if pipe != 1:
        STATE["disposition"] = "skipped_by_name:pipeline0"
        _say(
            f"not installed: background writing is not supported with --pipeline {pipe}. Falling "
            "back to the original writer."
        )
        return []
    import importlib

    W = importlib.import_module(WRITER_MODULE)
    backend = backend_of()
    if backend == "process":
        try:
            h = Helper()
        except Exception as e:  # noqa: BLE001
            STATE["disposition"] = (
                "skipped_by_name:"
                f"{str(e).split(':')[0] if str(e).startswith(('no_zygote', 'spawn_failed')) else 'helper_' + type(e).__name__}"
            )
            _say(
                f"not installed: failed to start the background writer process ({type(e).__name__}: {e}). Using "
                "the original Boltz writer."
            )
            return []
        STATE.update(
            helper=h,
            helper_pid=h.pid,
            forked_before_cuda=(h.zygote_cuda_initialized is False and h.helper_cuda_initialized is False),
            helper_cuda_initialized=h.helper_cuda_initialized,
        )
    _start(backend, W.BoltzWriter.write_on_batch_end)
    W.BoltzWriter.write_on_batch_end = _write_on_batch_end
    import atexit

    atexit.register(_at_exit)
    _say(
        (
            f"helper pid={STATE['helper_pid']} started (forked_before_cuda={STATE['forked_before_cuda']})"
            if backend == "process"
            else "thread backend (diagnostic option: outputs are written by a thread in this process)"
        )
        + "; BoltzWriter.write_on_batch_end replaced with pinned device-to-host copies and background writes"
    )
    return list(LEVERS)


def _start(backend: str, orig) -> None:
    global _THREAD
    STATE["backend"] = backend
    STATE["orig"] = orig
    _THREAD = threading.Thread(target=_consumer, name="bz2_writer", daemon=True)
    _THREAD.start()
    STATE["installed"] = True


def line() -> str:
    from opt_core.report import lever_line

    st = STATE
    if not st["installed"]:
        reason = st.get("disposition") or "not_requested"
        return lever_line(
            TAG,
            "writer_overlap",
            "skipped",
            reason=reason.replace("skipped_by_name:", ""),
            impl=IMPL,
            origin="kit",
            strategy=STRATEGY,
            execution=st.get("disposition") or "not_requested",
        )
    fields: Dict[str, Any] = dict(backend=st["backend"], items=st["items"], served=st["served"], inline=st["inline"])
    if st["inline_by"]:
        fields["inline_by"] = ",".join(f"{k}:{v}" for k, v in sorted(st["inline_by"].items()))
    fields["fallback"] = st["fallback"]
    if st["fallback_by"]:
        fields["fallback_by"] = ",".join(f"{k}:{v}" for k, v in sorted(st["fallback_by"].items()))
    fields.update(
        failed=st["failed"],
        moves=st["moves"],
        queued_max=st["queued_max"],
        join_s=st["join_s"],
        bytes_written=st["bytes_written"],
        stage_ms_max=round(st["stage_ms_max"], 2),
        wait_ms_total=round(st["wait_ms_total"], 1),
        write_s_total=round(st["write_s_total"], 2),
        helper_pid=st["helper_pid"],
        helper_lineage="zygote" if st["backend"] == "process" else "none",
        forked_before_cuda=st["forked_before_cuda"],
        execution=(f"dead:{st['dead']}" if st["dead"] else f"executed:{st['served']}"),
    )
    return lever_line(TAG, "writer_overlap", "on", impl=IMPL, origin="kit", strategy=STRATEGY, **fields)


def gate() -> Dict[str, Any]:
    """Check that all background writes and moves succeeded without falling back.

    With the process backend, also require that the helper was forked before CUDA init.
    """
    st = STATE
    lineage_ok = (st["forked_before_cuda"] is True) if st["backend"] == "process" else True
    ok = bool(
        st["installed"]
        and st["joined"]
        and st["failed"] == 0
        and st["fallback"] == 0
        and not st["dead"]
        and lineage_ok
        and st["served"] == st["submitted"]
        and st["moves_done"] == st["moves"]
    )
    why = (
        []
        if ok
        else [
            w
            for w, c in (
                ("not_installed", not st["installed"]),
                ("not_joined", not st["joined"]),
                ("failed_writes", st["failed"] > 0),
                ("fallbacks", st["fallback"] > 0),
                ("dead", bool(st["dead"])),
                ("forked_after_cuda", not lineage_ok),
                ("unserved", st["served"] != st["submitted"] or st["moves_done"] != st["moves"]),
            )
            if c
        ]
    )
    return {"ok": ok, "why": why, "idle": bool(st["installed"] and st["submitted"] == 0)}


def report() -> Dict[str, Any]:
    st = STATE
    return {
        "installed": st["installed"],
        "applied": list(LEVERS) if st["installed"] else [],
        "disposition": st["disposition"],
        "switch": os.environ.get(SWITCH),
        "backend": st["backend"],
        "helper_pid": st["helper_pid"],
        "forked_before_cuda": st["forked_before_cuda"],
        "helper_cuda_initialized": st["helper_cuda_initialized"],
        **census(),
        "stage_ms_max": round(st["stage_ms_max"], 3),
        "stage_ms_total": round(st["stage_ms_total"], 3),
        "wait_ms_total": round(st["wait_ms_total"], 1),
        "d2h_wait_ms_total": round(st["d2h_wait_ms_total"], 1),
        "write_s_total": round(st["write_s_total"], 3),
        "move_s_total": round(st["move_s_total"], 3),
        "dead": st["dead"],
        "per_item": list(st["per_item"]),
        "gate": gate(),
        "line": line(),
    }


def _at_exit() -> None:
    """At exit, finish pending jobs if join() was not called, then print the status line."""
    try:
        if STATE["installed"] and not STATE["joined"]:
            _say("the worker exited without waiting for pending writes. Finishing them now.")
            join(timeout=120.0)
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[{TAG} writer] failed to finish pending writes at exit: {type(e).__name__}: {e}\n")
    try:
        sys.stderr.write(line() + "\n")
        sys.stderr.flush()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[{TAG} writer] LEVER line not written: {type(e).__name__}: {e}\n")


def reset_for_tests() -> None:
    """Undo apply() and reset the counters for tests."""
    global _THREAD
    if STATE.get("orig") is not None:
        try:
            import importlib

            importlib.import_module(WRITER_MODULE).BoltzWriter.write_on_batch_end = STATE["orig"]
        except Exception:  # noqa: BLE001
            pass
    if _THREAD is not None and not STATE["joined"]:
        try:
            join(timeout=30.0)
        except Exception:  # noqa: BLE001
            pass
    _THREAD = None
    for k, v in (
        ("installed", False), ("disposition", None), ("backend", None), ("orig", None), ("helper", None),
        ("helper_pid", None), ("forked_before_cuda", None), ("helper_cuda_initialized", None), ("items", 0),
        ("submitted", 0), ("served", 0), ("inline", 0), ("fallback", 0), ("failed", 0), ("moves", 0), ("moves_done", 0),
        ("queued_max", 0), ("join_s", 0.0), ("bytes_written", 0), ("stage_ms_max", 0.0), ("stage_ms_total", 0.0),
        ("wait_ms_total", 0.0), ("write_s_total", 0.0), ("move_s_total", 0.0), ("d2h_wait_ms_total", 0.0),
        ("dead", None), ("current", None), ("joined", False),
    ):
        STATE[k] = v
    for k in ("inline_by", "fallback_by"):
        STATE[k] = {}
    STATE["errors"] = []
    STATE["per_item"] = []
    _PENDING.clear()
    _INFLIGHT.clear()
    _DONE.clear()
    _WRITERS.clear()
    while not _Q.empty():
        try:
            _Q.get_nowait()
        except Exception:  # noqa: BLE001
            break
