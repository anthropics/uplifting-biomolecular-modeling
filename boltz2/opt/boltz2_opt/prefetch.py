"""Featurize Boltz-2 inputs in one persistent helper process.

Forking DataLoader workers from the process that holds the CUDA context slows the next forward pass,
so the helper is forked from a fork server started before CUDA is initialized. The base seed is
drawn as in torch.utils.data.dataloader._BaseDataLoaderIter, and the helper replays _worker_loop's
preamble for worker 0, so batches should match upstream's.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import pickle
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
SWITCH = "BOLTZ_PREFETCH"
WORD = "persistent"
NOPIN = "nopin"
# Seconds to wait for the helper's reply before falling back to upstream.
HELPER_TIMEOUT_ENV = "BOLTZ_OPT_HELPER_TIMEOUT_S"
HELPER_TIMEOUT_S = 3600.0
# Seconds to wait for a batch from the DataLoaders this module creates, rather than hanging if a
# worker never delivers it.
LOADER_TIMEOUT_ENV = "BOLTZ_OPT_LOADER_TIMEOUT_S"
LOADER_TIMEOUT_S = 1800.0


def _seconds(name: str, default: float) -> float:
    """Read a positive number of seconds from the environment, else return `default`."""
    v = (os.environ.get(name) or "").strip()
    if not v:
        return float(default)
    try:
        s = float(v)
        if s > 0:
            return s
    except ValueError:
        pass
    sys.stderr.write(
        f"[{TAG} prefetch] {name}={v!r} is not a positive number of seconds, using the default of {default:g} s\n"
    )
    return float(default)


def helper_timeout_s() -> float:
    return _seconds(HELPER_TIMEOUT_ENV, HELPER_TIMEOUT_S)


def loader_timeout_s() -> float:
    return _seconds(LOADER_TIMEOUT_ENV, LOADER_TIMEOUT_S)


def batch_bytes(batch) -> int:
    """Return the total bytes of the distinct tensor storages in a nested batch."""
    import torch

    seen, total = set(), 0
    stack = [batch]
    while stack:
        x = stack.pop()
        if isinstance(x, torch.Tensor):
            try:
                u = x.untyped_storage()
                key = (u.data_ptr(), int(u.nbytes()))
            except Exception:  # noqa: BLE001
                continue
            if key not in seen:
                seen.add(key)
                total += key[1]
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
    return total


LEVERS = ("prefetch",)
STRATEGY = "LOCAL.boltz2.persistent_featurizer"
IMPL = "boltz2_opt.prefetch"
DM_MODULE = "boltz.data.module.inferencev2"

STATE: Dict[str, Any] = {
    "installed": False,
    "disposition": None,
    "helper": None,
    "pin": True,
    "served": 0,
    "fallback": 0,
    "fallback_by": {},
    "base_seed_draws": 0,
    "featurize_s_total": 0.0,
    "handoff_ms_max": 0.0,
    "wait_ms_total": 0.0,
    "pin_ms_total": 0.0,
    "per_item": [],
    "feats_bytes_max": 0,
    "helper_xfer": None,
    "forked_before_cuda": None,
    "helper_pid": None,
    "orig_predict_dataloader": None,
    "helper_cuda_initialized": None,
    "ref_forks": 0,
    "bit_compare": None,
    "refused": None,  # Set if the first-batch check fails, so new iterators use upstream's loader.
}
_LOCK = threading.Lock()


def _say(*words) -> None:
    sys.stderr.write(f"[{TAG} prefetch] " + " ".join(str(w) for w in words) + "\n")
    sys.stderr.flush()


def _env(environ=None):
    return os.environ if environ is None else environ


def words(environ=None) -> List[str]:
    return [w.strip() for w in _env(environ).get(SWITCH, "").split(",") if w.strip()]


def requested(environ=None) -> bool:
    return WORD in words(environ)


def levers_of(environ=None) -> List[str]:
    return list(LEVERS) if requested(environ) else []


def problems(environ=None) -> List[str]:
    out = [
        f"{SWITCH}: invalid value {w!r}, expected {WORD} or {NOPIN}" for w in words(environ) if w not in (WORD, NOPIN)
    ]
    from . import xfer

    for probe in (xfer.word, xfer.min_bytes):
        try:
            probe(environ)
        except xfer.Refused as e:
            out.append(str(e))
    return out


def worker_pipeline(argv=None) -> Optional[int]:
    """Return the worker script's `--pipeline` value from argv, or None."""
    argv = sys.argv if argv is None else argv
    if "--pipeline" in argv:
        try:
            return int(argv[argv.index("--pipeline") + 1])
        except (ValueError, IndexError):
            return None
    return None


def worker_attaches(argv=None) -> List[str]:
    argv = list(getattr(sys, "orig_argv", None) or []) if argv is None else list(argv)
    if "--attach" in argv:
        try:
            return [n for n in argv[argv.index("--attach") + 1].split(",") if n]
        except IndexError:
            return []
    return []


def rng_digest() -> str:
    import torch

    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]


def _worker_preamble(base_seed: int, worker_id: int, num_workers: int, dataset) -> int:
    """Replay `torch.utils.data._utils.worker._worker_loop`'s per-worker preamble statement for
    statement, and return the worker seed.
    """
    import random
    import torch
    from torch.utils.data._utils import worker as _w

    torch.set_num_threads(1)
    seed = base_seed + worker_id
    random.seed(seed)
    torch.manual_seed(seed)
    if _w.HAS_NUMPY:
        np_seed = _w._generate_state(base_seed, worker_id)
        import numpy as np

        np.random.seed(np_seed)
    _w._worker_info = _w.WorkerInfo(id=worker_id, num_workers=num_workers, seed=seed, dataset=dataset)
    return seed


def generators(states=None) -> tuple:
    import random
    import numpy as np
    import torch

    if states:
        torch.set_rng_state(torch.tensor(states[0]))
        np.random.set_state(states[1])
        random.setstate(states[2])
    return torch.get_rng_state().numpy(), np.random.get_state(), random.getstate()


def featurize(dataset_kwargs: dict, base_seed: int, num_workers: int, dataset=None, collate_fn=None, states=None):
    """Compute what upstream's loader worker 0 returns for a one-record dataset."""
    from torch.utils.data import _DatasetKind

    if dataset is None or collate_fn is None:
        import importlib

        inf = importlib.import_module(DM_MODULE)
        from . import skipped

        ds = skipped.one_try(inf.PredictionDataset(**dataset_kwargs)) if dataset is None else dataset
        collate_fn = inf.collate if collate_fn is None else collate_fn
    else:
        ds = dataset
    _worker_preamble(base_seed, 0, num_workers, ds)
    generators(states)
    # auto_collation=True (batch_size=1), drop_last=False
    fetcher = _DatasetKind.create_fetcher(_DatasetKind.Map, ds, True, collate_fn, False)
    return fetcher.fetch([0])


SPAWN = "boltz2_opt.prefetch:spawn"


def _helper_main(address: str, attaches, ready_fd: int) -> None:
    """Handle featurization jobs from one socket connection until it gets None or EOF."""
    import multiprocessing
    from multiprocessing.connection import Listener
    import torch
    import torch.multiprocessing  # noqa: F401
    from . import xfer

    try:  # By default, send large storages as files on disk instead of /dev/shm.
        xfer.install()
        xfer_word = xfer.describe()["word"]
    except Exception as e:  # noqa: BLE001
        xfer_word = f"shm:refused:{type(e).__name__}"
        _say(f"helper: file transport not installed ({type(e).__name__}: {e}). Using torch's shared-memory transport.")
    if "templ" in attaches:
        try:
            import boltz.data.feature.featurizerv2 as FZ
            from . import templates as _T

            _T._wrap_featurizer(FZ)
        except Exception as e:  # noqa: BLE001
            _say(f"helper: templ featurizer statistics not installed: {type(e).__name__}: {e}")
    try:  # Match the RDKit pickle option that boltz's predict() sets before loader workers fork.
        from rdkit import Chem

        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    except Exception as e:  # noqa: BLE001
        _say(f"helper: RDKit pickle option not set: {type(e).__name__}: {e}")
    key = multiprocessing.current_process().authkey
    with Listener(address, family="AF_UNIX", backlog=1, authkey=key) as listener:
        sys.stdout.write(f"ready pid={os.getpid()} cuda_initialized={torch.cuda.is_initialized()}\n")
        sys.stdout.flush()
        os.close(ready_fd)
        conn = listener.accept()
    conn.send(("hello", os.getpid(), bool(torch.cuda.is_initialized()), torch.__version__, xfer_word))
    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):
            break
        if job is None:
            break
        seq = job[0]
        try:
            _, kwargs, base_seed, num_workers, states = job
            t = time.perf_counter()
            batch = featurize(kwargs, base_seed, num_workers, states=states)
            dt = time.perf_counter() - t
            sys.stdout.flush()  # Flush boltz's warnings, since this process exits without flushing.
            facts = {"feats_bytes": batch_bytes(batch), "states": states and generators()}
            conn.send(("ok", seq, batch, dt, facts))
            del batch
        except Exception:  # noqa: BLE001
            try:
                conn.send(("err", seq, traceback.format_exc()))
            except Exception:  # noqa: BLE001
                break
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass


def spawn(address: str, attaches=()) -> None:
    """Fork the helper process and return once it is listening."""
    r, w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            os.close(r)
            os.setsid()
            # Undo the fork server's redirection of stdout and stderr.
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
            _helper_main(address, tuple(attaches), w)
        except BaseException:
            code = 1
            try:
                sys.__stderr__.write(f"[{TAG} prefetch] helper died:\n{traceback.format_exc()}")
                sys.__stderr__.flush()
            except Exception:  # noqa: BLE001
                pass
        finally:
            os._exit(code)
    os.close(w)
    with os.fdopen(r) as fh:  # Blocks until the helper binds its listener or dies.
        fh.read()
    print(f"helper pid={pid}")


class Helper:
    """Client handle on the helper process. Not thread-safe."""

    early = None

    def __init__(self, attaches=()):
        import multiprocessing
        import tempfile
        from multiprocessing.connection import Client
        import torch.multiprocessing  # noqa: F401
        from . import prep

        z = prep.zygote()
        if z is None or not hasattr(z, "run"):
            raise RuntimeError("no_zygote")
        d = z.describe() if hasattr(z, "describe") else {}
        if "zygote_pid" in d and d.get("zygote_pid") is None:
            z.start()
            d = z.describe()
        self.zygote_cuda_initialized = d.get("cuda_initialized_at_fork")
        self.dir = tempfile.mkdtemp(prefix="bz2pf_")
        self.address = os.path.join(self.dir, "s")
        res = z.run(SPAWN, address=self.address, attaches=list(attaches))
        if res.rc != 0 or "helper pid=" not in res.out:
            raise RuntimeError(
                f"spawn_failed:rc={res.rc}:"
                f"{(res.err or res.out).strip().splitlines()[-1][:120] if (res.err or res.out).strip() else '-'}"
            )
        self.pid = int(res.out.split("helper pid=")[1].split()[0])
        self.conn = Client(self.address, family="AF_UNIX", authkey=multiprocessing.current_process().authkey)
        if not self.conn.poll(60.0):
            raise RuntimeError("spawn_failed:no_hello")
        hello = self.conn.recv()
        if not (isinstance(hello, tuple) and hello[:1] == ("hello",)):
            raise RuntimeError("spawn_failed:bad_hello")
        self.helper_cuda_initialized = bool(hello[2])
        self.helper_xfer = str(hello[4]) if len(hello) > 4 else None
        self.seq = 0
        self.pending = None

    def alive(self) -> bool:
        try:
            os.kill(self.pid, 0)
        except OSError:
            return False
        return not self.conn.closed

    def submit(self, dataset_kwargs: dict, base_seed: int, num_workers: int, states=None) -> int:
        # Collect the pending reply first, or large sends can deadlock.
        if self.pending and len(pickle.dumps(dataset_kwargs)) > 1 << 16:
            self.early = self.result(self.pending)
        self.seq += 1
        self.conn.send((self.seq, dataset_kwargs, int(base_seed), int(num_workers), states))
        self.pending = self.seq
        return self.seq

    def result(self, seq: int, poll_s: float = 1.0, timeout_s: Optional[float] = None):
        """Wait for the reply to job `seq`.

        Raises RuntimeError if the helper dies or the wait times out.
        """
        if self.early and self.early[1] == seq:
            msg, self.early = self.early, None
            return msg
        deadline = time.monotonic() + float(helper_timeout_s() if timeout_s is None else timeout_s)
        while True:
            if time.monotonic() > deadline:
                raise RuntimeError(f"helper_timeout:{int(helper_timeout_s() if timeout_s is None else timeout_s)}s")
            try:
                ready = self.conn.poll(poll_s)
            except (EOFError, OSError) as e:
                raise RuntimeError(f"helper_died:{type(e).__name__}") from None
            if ready:
                try:
                    msg = self.conn.recv()
                except (EOFError, OSError) as e:
                    raise RuntimeError(f"helper_died:{type(e).__name__}") from None
                if msg[1] != seq:  # Drop a stale reply from an earlier job.
                    continue
                self.pending = None if seq == self.pending else self.pending
                return msg
            if not self.alive():
                raise RuntimeError("helper_died:gone")

    def close(self) -> None:
        try:
            self.conn.send(None)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            import shutil

            shutil.rmtree(self.dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass


def dataset_kwargs_of(dm) -> dict:
    return dict(
        manifest=dm.manifest,
        target_dir=dm.target_dir,
        msa_dir=dm.msa_dir,
        mol_dir=dm.mol_dir,
        constraints_dir=dm.constraints_dir,
        template_dir=dm.template_dir,
        extra_mols_dir=dm.extra_mols_dir,
        override_method=dm.override_method,
        affinity=dm.affinity,
    )


def draw_base_seed() -> int:
    """Draw a base seed as `_BaseDataLoaderIter.__init__` does for a loader with no generator."""
    import torch

    return torch.empty((), dtype=torch.int64).random_().item()


class _Iter:
    def __init__(self, loader: "PrefetchLoader"):
        import torch

        self.loader = loader
        self.done = False
        self.rng_before = torch.get_rng_state()
        self.base_seed = draw_base_seed()  # Draw the seed during iter(), as upstream's DataLoader does.
        self.digest = rng_digest()
        # With no workers, upstream uses this process's RNGs.
        self.states = None if loader.num_workers else generators()
        with _LOCK:
            STATE["base_seed_draws"] += 1
        self.seq = None
        self.fallback_iter = None
        self.fallback_reason = None
        self.fallback_timeout = 0
        if STATE["refused"]:
            self._fallback(STATE["refused"])
            return
        h: Optional[Helper] = STATE["helper"]
        if h is None or not h.alive():
            self._fallback("helper_not_alive")
            return
        try:
            self.seq = h.submit(loader.dataset_kwargs, self.base_seed, loader.num_workers, self.states)
            self.t_submit = time.perf_counter()
        except Exception as e:  # noqa: BLE001
            self._fallback(f"submit:{type(e).__name__}")

    def _fallback(self, reason: str):
        """Load this input with upstream's DataLoader instead.

        Restores the CPU RNG state first so the loader draws the same base seed.
        """
        import torch
        from torch.utils.data import DataLoader

        _say(f"FALLBACK to the original Boltz DataLoader for this input: {reason}")
        with _LOCK:
            STATE["fallback"] += 1
            STATE["fallback_by"][reason] = STATE["fallback_by"].get(reason, 0) + 1
        torch.set_rng_state(self.rng_before)
        self.fallback_reason = reason
        self.fallback_timeout = loader_timeout_s() if int(self.loader.num_workers) > 0 else 0
        dl = DataLoader(
            self.loader.dataset,
            batch_size=1,
            num_workers=self.loader.num_workers,
            pin_memory=True,
            shuffle=False,
            collate_fn=self.loader.collate_fn,
            timeout=self.fallback_timeout,
        )
        self.fallback_iter = iter(dl)
        generators(self.states)

    def _fallback_next(self):
        """Return the fallback loader's batch, raising if it fails or times out."""
        try:
            return next(self.fallback_iter)
        except StopIteration:
            raise
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"[{TAG} prefetch] FAILED: the original DataLoader this input fell back to "
                f"(fallback_by={self.fallback_reason}) delivered no batch: {type(e).__name__}: {str(e).strip()[:400]} "
                f"(timeout {LOADER_TIMEOUT_ENV}={self.fallback_timeout:g}s). See any loader worker traceback above."
            ) from e

    def __iter__(self):
        return self

    def __next__(self):
        if self.fallback_iter is not None:
            return self._fallback_next()
        if self.done:
            raise StopIteration
        h: Helper = STATE["helper"]
        from . import xfer

        xf0 = xfer.stats()
        t0 = time.perf_counter()
        try:
            msg = h.result(self.seq)
        except Exception as e:  # noqa: BLE001
            self._fallback(
                f"{e}" if str(e).startswith(("helper_died", "helper_timeout")) else f"result:{type(e).__name__}"
            )
            return self._fallback_next()
        wait_ms = (time.perf_counter() - t0) * 1e3
        if msg[0] != "ok":
            _say("helper raised while featurizing:\n" + str(msg[2])[-2000:])
            self._fallback("helper_raised")
            return self._fallback_next()
        batch, feat_s = msg[2], msg[3]
        facts = msg[4] if len(msg) > 4 and isinstance(msg[4], dict) else {}
        feats_bytes = int(facts.get("feats_bytes") or batch_bytes(batch))
        if STATE["bit_compare"] is None:  # Check the first batch from the helper bitwise against upstream's loader.
            try:
                ref = _stock_reference_batch(self.loader, self.rng_before)
                diffs = compare_batches(ref, batch)
                n = sum(1 for v in batch.values() if hasattr(v, "dtype")) if isinstance(batch, dict) else 0
                STATE["bit_compare"] = f"equal:{n}" if not diffs else f"differ:{diffs[0]}"
                del ref
            except Exception as e:  # noqa: BLE001
                STATE["bit_compare"] = f"not_run:{type(e).__name__}"
                _say(
                    f"first input: the reference batch from the original loader did not arrive: {type(e).__name__}: "
                    f"{str(e).strip()[:400]} (timeout {LOADER_TIMEOUT_ENV}={loader_timeout_s():g}s)"
                )
            if not STATE["bit_compare"].startswith("equal:"):
                STATE["refused"] = f"refused:featurized_{STATE['bit_compare'].replace(':', '_', 1).split(':')[0]}"
                _say(
                    "The helper's featurized batch differs from the original loader's batch or could not be "
                    f"compared with it ({STATE['bit_compare']}). Falling back to the original DataLoader for "
                    "this and every later input."
                )
                del batch
                self._fallback(STATE["refused"])
                return self._fallback_next()
            _say(f"first input: helper batch is identical to the original loader's batch ({STATE['bit_compare']})")
        t1 = time.perf_counter()
        if self.loader.pin:
            from torch.utils.data._utils.pin_memory import pin_memory

            batch = pin_memory(batch, None)
        pin_ms = (time.perf_counter() - t1) * 1e3
        self.done = True
        generators(facts.get("states"))
        with _LOCK:
            STATE["served"] += 1
            STATE["featurize_s_total"] += float(feat_s)
            STATE["wait_ms_total"] += wait_ms
            STATE["pin_ms_total"] += pin_ms
            STATE["handoff_ms_max"] = max(STATE["handoff_ms_max"], pin_ms)
            STATE["feats_bytes_max"] = max(int(STATE["feats_bytes_max"]), feats_bytes)
            xf1 = xfer.stats()
            STATE["per_item"].append(
                {
                    "seq": self.seq,
                    "base_seed": int(self.base_seed),
                    "rng_after_iter": self.digest,
                    "featurize_s": round(float(feat_s), 3),
                    "wait_ms": round(wait_ms, 1),
                    "pin_ms": round(pin_ms, 1),
                    "feats_gib": round(feats_bytes / 2**30, 3),
                    "xfer_files": int(xf1["files_read"]) - int(xf0["files_read"]),
                    "xfer_gib": round(float(xf1["gib_read"]) - float(xf0["gib_read"]), 3),
                }
            )
        return batch

    def __len__(self):
        return 1


class PrefetchLoader:
    """One-batch loader returned by the patched `predict_dataloader`."""

    def __init__(self, dataset, collate_fn, dataset_kwargs: dict, num_workers: int, pin: bool):
        self.dataset, self.collate_fn, self.dataset_kwargs, self.num_workers, self.pin = (
            dataset,
            collate_fn,
            dataset_kwargs,
            num_workers,
            pin,
        )

    def __iter__(self):
        return _Iter(self)

    def __len__(self):
        return 1


def _patched_predict_dataloader(self):
    """Build the dataset as in upstream's body, and return a PrefetchLoader if it has one record."""
    import importlib

    inf = importlib.import_module(DM_MODULE)
    kwargs = dataset_kwargs_of(self)
    dataset = inf.PredictionDataset(**kwargs)
    if len(dataset) != 1:
        _say(
            f"FALLBACK to the original DataLoader: dataset has {len(dataset)} records, but only "
            "one-record datasets are supported"
        )
        with _LOCK:
            STATE["fallback"] += 1
            STATE["fallback_by"]["multi_record"] = STATE["fallback_by"].get("multi_record", 0) + 1
        return STATE["orig_predict_dataloader"](self)
    return PrefetchLoader(dataset, inf.collate, kwargs, int(self.num_workers), STATE["pin"])


def _tensor_bytes(t):
    import torch

    t = t.detach().cpu().contiguous()
    return t.view(torch.uint8) if t.dtype != torch.bool else t.to(torch.uint8)


def compare_batches(x, y, path="batch") -> List[str]:
    import torch

    out: List[str] = []
    if isinstance(x, dict):
        if not isinstance(y, dict) or set(x) != set(y):
            return [f"{path}:keys"]
        for k in sorted(x):
            out += compare_batches(x[k], y[k], f"{path}.{k}")
    elif isinstance(x, torch.Tensor):
        if not isinstance(y, torch.Tensor) or x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape):
            out.append(f"{path}:dtype_or_shape")
        elif not bool(torch.equal(_tensor_bytes(x), _tensor_bytes(y))):
            out.append(f"{path}:bytes")
    elif isinstance(x, (list, tuple)):
        if not isinstance(y, (list, tuple)) or len(x) != len(y):
            return [f"{path}:len"]
        for i, (a, b) in enumerate(zip(x, y)):
            out += compare_batches(a, b, f"{path}[{i}]")
    elif x != y:
        out.append(f"{path}:value")
    return out


def _stock_reference_batch(loader: "PrefetchLoader", rng_before_draw):
    """Return the batch from upstream's DataLoader, starting from RNG state `rng_before_draw`.

    Leaves the CPU RNG state unchanged.
    """
    import torch
    from torch.utils.data import DataLoader

    after = torch.get_rng_state()
    with _LOCK:
        STATE["ref_forks"] += 1
    try:
        torch.set_rng_state(rng_before_draw)
        dl = DataLoader(
            loader.dataset,
            batch_size=1,
            num_workers=int(loader.num_workers),
            pin_memory=False,
            shuffle=False,
            collate_fn=loader.collate_fn,
            timeout=loader_timeout_s() * bool(loader.num_workers),
        )
        it = iter(dl)
        ref = next(it)
        del it, dl
    finally:
        torch.set_rng_state(after)
    return ref


def dispositions() -> Dict[str, str]:
    d = STATE.get("disposition")
    return {"prefetch": d} if d else {}


def apply(spec=None) -> List[str]:
    """Spawn the helper, patch the DataModule, and return the installed optimizations."""
    if STATE["installed"]:
        return list(LEVERS)
    if not requested():
        return []
    bad = problems()
    if bad:
        raise RuntimeError("; ".join(bad))
    pipe = worker_pipeline()
    if pipe != 1:
        STATE["disposition"] = "skipped_by_name:pipeline0"
        _say(f"not installed: requires --pipeline 1, got {pipe}. Using the original DataLoader.")
        return []
    # The helper needs /dev/shm even without workers.
    if ("--num_workers", "0") in zip(sys.argv, sys.argv[1:]) and not (
        os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free >= 4 << 30
    ):
        STATE["disposition"] = "skipped_by_name:num_workers0"
        return []
    import importlib

    inf = importlib.import_module(DM_MODULE)
    STATE["pin"] = NOPIN not in words()
    from . import xfer

    xfer.install()  # Loader workers forked from this process inherit the file transport for large storages.
    try:
        h = Helper(attaches=worker_attaches())
    except Exception as e:  # noqa: BLE001
        STATE["disposition"] = (
            "skipped_by_name:"
            f"{str(e).split(':')[0] if str(e).startswith(('no_zygote', 'spawn_failed')) else 'helper_' + type(e).__name__}"
        )
        _say(
            f"not installed: failed to start the helper process from the zygote ({type(e).__name__}: {e}). Using "
            "the original DataLoader."
        )
        return []
    STATE.update(
        helper=h,
        helper_pid=h.pid,
        forked_before_cuda=(h.zygote_cuda_initialized is False and h.helper_cuda_initialized is False),
        helper_cuda_initialized=h.helper_cuda_initialized,
        helper_xfer=h.helper_xfer,
    )
    STATE["orig_predict_dataloader"] = inf.Boltz2InferenceDataModule.predict_dataloader
    inf.Boltz2InferenceDataModule.predict_dataloader = _patched_predict_dataloader
    STATE["installed"] = True
    import atexit

    atexit.register(_at_exit)
    _say(
        f"helper pid={h.pid} started from the zygote (zygote "
        f"cuda_initialized_at_fork={h.zygote_cuda_initialized}). Using the persistent featurizer: "
        f"pin={'parent' if STATE['pin'] else 'none'}, transport {xfer.describe()['word']} (helper: "
        f"{h.helper_xfer}), CPU storages of {xfer.describe()['min_mib']} MiB or more sent as files under "
        f"{xfer.describe()['dir']}, timeouts helper {helper_timeout_s():g}s, loader {loader_timeout_s():g}s"
    )
    return list(LEVERS)


def line() -> str:
    from opt_core.report import lever_line

    st = STATE
    if not st["installed"]:
        reason = st.get("disposition") or "not_requested"
        return lever_line(
            TAG,
            "prefetch",
            "skipped",
            reason=reason.replace("skipped_by_name:", ""),
            impl=IMPL,
            origin="kit",
            strategy=STRATEGY,
            execution=st.get("disposition") or "not_requested",
        )
    fields = dict(served=st["served"], fallback=st["fallback"])
    if st["fallback_by"]:
        fields["fallback_by"] = ",".join(f"{k}:{v}" for k, v in sorted(st["fallback_by"].items()))
    fields.update(
        forks_avoided=st["served"] - st["ref_forks"],
        ref_forks=st["ref_forks"],
        helper_pid=st["helper_pid"],
        helper_lineage="zygote",
        forked_before_cuda=st["forked_before_cuda"],
        helper_cuda_initialized=st["helper_cuda_initialized"],
        pin="parent" if st["pin"] else "none",
        featurize_s_total=round(st["featurize_s_total"], 2),
        wait_ms_total=round(st["wait_ms_total"], 1),
        pin_ms_total=round(st["pin_ms_total"], 1),
        handoff_ms_max=round(st["handoff_ms_max"], 1),
        base_seed_draws=st["base_seed_draws"],
        bit_compare=st["bit_compare"] or "not_run:no_input",
        execution=(st["refused"] or f"executed:{st['served']}"),
    )
    return lever_line(TAG, "prefetch", "on", impl=IMPL, origin="kit", strategy=STRATEGY, **fields)


def xfer_line() -> Optional[str]:
    st = STATE
    if not st["installed"]:
        return None
    try:
        from . import xfer

        x = xfer.stats()
    except Exception as e:  # noqa: BLE001
        return f"[{TAG}] XFER lever=prefetch word=unknown:{type(e).__name__}"
    words = [f"word={x['word'] or 'not_installed'}"] + ([f"min_mib={x['min_mib']}"] if x["word"] == "auto" else [])
    words += [
        f"feats_gib_max={int(st['feats_bytes_max']) / 2**30:.2f}",
        f"files_read={x['files_read']}",
        f"gib_read={x['gib_read']}",
        f"read_s={x['read_s']}",
        f"helper={st.get('helper_xfer') or 'unknown'}",
        f"helper_timeout_s={helper_timeout_s():g}",
        f"loader_timeout_s={loader_timeout_s():g}",
        f"dir={x['dir'] or '-'}",
    ]
    if x.get("errors"):
        words.append(f"errors={len(x['errors'])}")
    return f"[{TAG}] XFER lever=prefetch " + " ".join(words)


def _xfer_report() -> Dict[str, Any]:
    try:
        from . import xfer

        out = xfer.stats()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    out["helper_word"] = STATE.get("helper_xfer")
    out["helper_timeout_s"], out["loader_timeout_s"] = helper_timeout_s(), loader_timeout_s()
    return out


def gate() -> Dict[str, Any]:
    st = STATE
    compared = bool(st["bit_compare"] and st["bit_compare"].startswith("equal:"))
    ok = bool(
        st["installed"]
        and st["fallback"] == 0
        and st["forked_before_cuda"]
        and st["served"] == st["base_seed_draws"]
        and compared
        and not st["refused"]
    )
    why = (
        []
        if ok
        else [
            w
            for w, c in (
                ("not_installed", not st["installed"]),
                ("fallbacks", st["fallback"] > 0),
                ("forked_after_cuda", st["forked_before_cuda"] is False),
                ("unserved_iterators", st["served"] != st["base_seed_draws"]),
                ("bit_compare_" + (st["bit_compare"] or "not_run"), not compared),
                ("refused", bool(st["refused"])),
            )
            if c
        ]
    )
    return {"ok": ok, "why": why}


def report() -> Dict[str, Any]:
    st = STATE
    return {
        "installed": st["installed"],
        "applied": list(LEVERS) if st["installed"] else [],
        "disposition": st["disposition"],
        "switch": os.environ.get(SWITCH),
        "helper_pid": st["helper_pid"],
        "forked_before_cuda": st["forked_before_cuda"],
        "helper_cuda_initialized": st["helper_cuda_initialized"],
        "pin": "parent" if st["pin"] else "none",
        "served": st["served"],
        "fallback": st["fallback"],
        "fallback_by": dict(st["fallback_by"]),
        "forks_avoided": st["served"] - st["ref_forks"],
        "ref_forks": st["ref_forks"],
        "base_seed_draws": st["base_seed_draws"],
        "featurize_s_total": round(st["featurize_s_total"], 3),
        "wait_ms_total": round(st["wait_ms_total"], 1),
        "pin_ms_total": round(st["pin_ms_total"], 1),
        "handoff_ms_max": round(st["handoff_ms_max"], 1),
        "per_item": list(st["per_item"]),
        "bit_compare": st["bit_compare"],
        "refused": st["refused"],
        "feats_gib_max": round(int(st["feats_bytes_max"]) / 2**30, 3),
        "xfer": _xfer_report(),
        "gate": gate(),
        "line": line(),
    }


def _at_exit() -> None:
    try:
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(line() + "\n")
        sys.stderr.flush()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[{TAG} prefetch] LEVER line not written: {type(e).__name__}: {e}\n")
    try:
        xl = xfer_line()
        if xl:
            sys.stderr.write(xl + "\n")
            sys.stderr.flush()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[{TAG} prefetch] XFER line not written: {type(e).__name__}: {e}\n")
    h = STATE.get("helper")
    if h is not None:
        h.close()
    try:
        from . import xfer

        xfer.cleanup()
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"[{TAG} prefetch] transport directory not removed: {type(e).__name__}: {e}\n")
