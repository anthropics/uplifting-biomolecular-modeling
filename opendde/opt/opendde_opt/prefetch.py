"""Per-item timing of upstream's inference loop, and the `prefetch` optimization.

Wraps upstream's item-loop functions in runner/inference.py to measure each item's time spent
outside the model forward.

`prefetch` raises num_workers from upstream's default of 0 to 1 so that a DataLoader worker
featurizes the next items while the current one runs.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import multiprocessing.connection
import os
import pickle
import re
import shutil
import sys
import time

RUNNER_MODULE = "runner.inference"
SITES = {  # Maps each timing field to the runner.inference functions timed for it.
    "seed": ("seed_everything",),
    "feat": ("_next_inference_batch_synchronized",),
    "prep": ("_prepare_inference_batch", "_prepare_prediction_batch"),
    "cleanup": ("_cleanup_batch_synchronized", "cleanup_device_memory"),
    "iter": ("_create_dataloader_iterator_synchronized",),
}
MARK = "_opendde_opt_item_census"
STATS = {"installed": False, "armed": False, "items": 0, "missing": [], "totals": {}, "lines": 0}
_ACC = {"seed": 0.0, "feat": 0.0, "prep": 0.0, "cleanup": 0.0, "dump": 0.0, "predict": 0.0}
_ST = {"t_prev": None, "item": None, "n": 0, "pending": False, "t_end_cleanup": None, "orig": {}}


def _emit(line: str) -> None:
    if os.environ.get("RANK", "0") in ("0", ""):
        print(line, flush=True)


def _prefix() -> str:
    try:
        from .report import PREFIX

        return PREFIX
    except Exception:  # noqa: BLE001
        return "[opendde-opt]"


def _flush_line() -> None:
    """Record the pending item's timings and reset the accumulators."""
    if not _ST["pending"]:
        return
    now = time.perf_counter()
    t_prev = _ST["t_prev"] if _ST["t_prev"] is not None else now
    loop = max(0.0, _ST["t_end_cleanup"] - t_prev) if _ST.get("t_end_cleanup") else max(0.0, now - t_prev)
    named = sum(_ACC[k] for k in ("seed", "feat", "prep", "cleanup", "dump", "predict"))
    other = max(0.0, loop - named)
    outside = max(0.0, loop - _ACC["predict"])
    _ST["n"] += 1
    STATS["lines"] += 1
    tot = STATS["totals"]
    for k, v in _ACC.items():
        tot[k] = tot.get(k, 0.0) + v
    tot["loop"] = tot.get("loop", 0.0) + loop
    tot["outside"] = tot.get("outside", 0.0) + outside
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _emit(
            f"{_prefix()} ITEM item={_ST['item']} n={_ST['n']} seed_s={_ACC['seed']:.3f} feat_s={_ACC['feat']:.3f} "
            f"prep_s={_ACC['prep']:.3f} predict_s={_ACC['predict']:.3f} dump_s={_ACC['dump']:.3f} "
            f"cleanup_s={_ACC['cleanup']:.3f} other_s={other:.3f} loop_s={loop:.3f} outside_s={outside:.3f}"
        )
    _ST["t_prev"] = _ST.get("t_end_cleanup") or now
    _ST["pending"] = False
    _ST["item"] = None
    _ST["t_end_cleanup"] = None
    for k in _ACC:
        _ACC[k] = 0.0


_DEPTH = {k: 0 for k in SITES}


def _timed(fn, field: str):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if field in ("seed", "feat", "iter"):  # A new item or seed has started, so the previous item is complete.
            _flush_line()
        outer = _DEPTH[field] == 0  # Nested calls of the same field are timed once.
        t0 = time.perf_counter()
        if _ST["t_prev"] is None:
            _ST["t_prev"] = t0
        _DEPTH[field] += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _DEPTH[field] -= 1
            t1 = time.perf_counter()
            if outer and field != "iter":
                _ACC[field] += t1 - t0
                if field == "cleanup" and _ST["pending"]:
                    _ST["t_end_cleanup"] = t1

    setattr(wrapper, MARK, field)
    return wrapper


def _wrap_predict(fn):
    @functools.wraps(fn)
    def predict(self, data, *args, **kwargs):
        try:
            _ST["item"] = str(data.get("sample_name", "unknown"))
        except Exception:  # noqa: BLE001
            _ST["item"] = "unknown"
        _ST["pending"] = True
        STATS["items"] += 1
        t0 = time.perf_counter()
        try:
            return fn(self, data, *args, **kwargs)
        finally:
            _ACC["predict"] += time.perf_counter() - t0

    predict.__dict__[MARK] = "predict"
    return predict


def _wrap_dump(fn):
    @functools.wraps(fn)
    def dump(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(self, *args, **kwargs)
        finally:
            _ACC["dump"] += time.perf_counter() - t0

    dump.__dict__[MARK] = "dump"
    return dump


def _wrap_close(fn):
    @functools.wraps(fn)
    def close(self, *args, **kwargs):
        _flush_line()
        tot = STATS["totals"]
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            if STATS["lines"]:
                _emit(
                    f"{_prefix()} ITEMS n={STATS['lines']} "
                    + " ".join(
                        f"{k}_s={tot.get(k, 0.0):.3f}"
                        for k in ("seed", "feat", "prep", "predict", "dump", "cleanup", "loop", "outside")
                    )
                )
        return fn(self, *args, **kwargs)

    close.__dict__[MARK] = "close"
    return close


def _bind(module) -> None:
    for field, names in SITES.items():
        for name in names:
            cur = getattr(module, name, None)
            if cur is None:
                if name not in STATS["missing"]:
                    STATS["missing"].append(name)
                continue
            if getattr(cur, MARK, None) == field:
                continue
            _ST["orig"][name] = cur
            setattr(module, name, _timed(cur, field))
    cls = getattr(module, "InferenceRunner", None)
    if cls is not None:
        for attr, wrap, tag in (("predict", _wrap_predict, "predict"), ("close", _wrap_close, "close")):
            cur = getattr(cls, attr, None)
            if cur is not None and cur.__dict__.get(MARK) != tag:
                _ST["orig"][f"InferenceRunner.{attr}"] = cur
                setattr(cls, attr, wrap(cur))
    dm = sys.modules.get("runner.dumper")
    dcls = getattr(dm, "DataDumper", None) if dm is not None else None
    dfn = getattr(dcls, "dump", None) if dcls is not None else None
    if dfn is not None and dfn.__dict__.get(MARK) != "dump":
        _ST["orig"]["DataDumper.dump"] = dfn
        setattr(dcls, "dump", _wrap_dump(dfn))
    STATS["installed"] = True


def install() -> str:
    """Install the per-item timing hooks, now or when runner.inference is imported."""
    if STATS["installed"]:
        return "installed"
    from . import phase

    STATS["armed"] = True
    return phase.on_runner_module(_bind)


def _reset() -> None:
    """Remove all hooks and clear the timing and prefetch state."""
    _reset_prefetch()
    mod = sys.modules.get(RUNNER_MODULE)
    for name, orig in list(_ST["orig"].items()):
        try:
            if name.startswith("InferenceRunner.") and mod is not None:
                setattr(mod.InferenceRunner, name.split(".", 1)[1], orig)
            elif name == "DataDumper.dump":
                dm = sys.modules.get("runner.dumper")
                if dm is not None:
                    dm.DataDumper.dump = orig
            elif mod is not None:
                setattr(mod, name, orig)
        except Exception:  # noqa: BLE001
            pass
    _ST["orig"].clear()
    try:
        from . import phase

        if _bind in phase._SUBSCRIBERS:
            phase._SUBSCRIBERS.remove(_bind)
    except Exception:  # noqa: BLE001
        pass
    STATS.update(installed=False, armed=False, items=0, lines=0)
    STATS["missing"].clear()
    STATS["totals"].clear()
    _ST.update(t_prev=None, item=None, n=0, pending=False, t_end_cleanup=None)
    for k in _ACC:
        _ACC[k] = 0.0
    for k in _DEPTH:
        _DEPTH[k] = 0


def kit_stats() -> dict:
    return {
        "installed": STATS["installed"],
        "items": STATS["items"],
        "lines": STATS["lines"],
        "missing": list(STATS["missing"]),
        "totals": {k: round(v, 3) for k, v in STATS["totals"].items()},
    }


# The `prefetch` optimization.
LEVER = "prefetch"
CREATE_SITE = "_create_inference_dataloader_synchronized"
WORKERS = 1  # A single worker featurizes items in order, one at a time.
PMARK = "_opendde_opt_prefetch"
SEED_SITE = "seed_everything"
DATASET = ("opendde.data.inference.infer_dataloader", "InferenceDataset")
PSTATS = {
    "installed": False,
    "armed": False,
    "calls": 0,
    "engaged": 0,
    "workers": 0,
    "aside": {},
    "missing": [],
    "errors": 0,
    "reseeds": 0,
    "relayed": 0,
}
_PST = {"orig": None, "module": None, "orig_seed": None, "orig_getitem": None, "dataset_cls": None}
# The loop's last seed_everything arguments, inherited by forked workers.
_SEED = {"seed": None, "deterministic": False}
NEXT_SITE = "_next_inference_batch_synchronized"
RELAY = (
    ("opendde_opt.bondmask", "dropped"),
    ("opendde_opt.bondmask", "bytes_dropped"),
    ("opendde_opt.bondmask", "missing"),
)
# State for copying the `RELAY` counters back from the worker through shared memory.
# The shared array must exist before the DataLoader forks its worker, or counts are lost.
_RELAY = {"shm": None, "folded": None, "orig_next": None}


def _p_emit(line: str) -> None:
    print(f"[opendde-opt] {line}", flush=True)


def _p_aside(reason: str) -> None:
    PSTATS["aside"][reason] = PSTATS["aside"].get(reason, 0) + 1
    _p_emit(f"PREFETCH aside reason={reason} (using OpenDDE's DataLoader as configured, num_workers unchanged)")


def _world() -> int:
    try:
        dist = sys.modules.get("torch.distributed")
        if dist is not None and dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:  # noqa: BLE001
        pass
    return 1


def _record_seed(orig):
    """Wrap seed_everything to record its arguments for replay in the worker."""

    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        try:
            seed = kwargs["seed"] if "seed" in kwargs else (args[0] if args else None)
            det = kwargs["deterministic"] if "deterministic" in kwargs else (args[1] if len(args) > 1 else False)
            _SEED["seed"], _SEED["deterministic"] = (int(seed) if seed is not None else None), bool(det)
        except Exception:  # noqa: BLE001
            pass
        return orig(*args, **kwargs)

    setattr(wrapper, PMARK, True)
    return wrapper


def _reseed(seed: int, deterministic: bool) -> None:
    """Replay the loop's RNG reset in this worker process."""
    fn = getattr(sys.modules.get("opendde.utils.seed"), "seed_everything", None)
    if fn is not None:
        try:
            fn(seed=seed, deterministic=deterministic)
            return
        except Exception:  # noqa: BLE001
            # CUDA calls may raise in a forked worker, but featurization only needs the host RNGs.
            pass
    import random

    random.seed(seed)
    np = sys.modules.get("numpy")
    if np is not None:
        np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.random.manual_seed(seed)


def _relay_read(i: int):
    mod, key = RELAY[i]
    m = sys.modules.get(mod)
    st = getattr(m, "STATS", None) if m is not None else None
    try:
        return int(st.get(key) or 0) if isinstance(st, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _relay_fold() -> int:
    """Add the worker's counter deltas from shared memory to this process's counters."""
    shm, folded = _RELAY["shm"], _RELAY["folded"]
    if shm is None or folded is None:
        return 0
    moved = 0
    try:
        with shm.get_lock():
            vals = [int(v) for v in shm[:]]
        for i, v in enumerate(vals):
            d = v - folded[i]
            if d:
                mod, key = RELAY[i]
                m = sys.modules.get(mod)
                st = getattr(m, "STATS", None) if m is not None else None
                if isinstance(st, dict):
                    st[key] = int(st.get(key) or 0) + d
                    folded[i] = v
                    moved += d
    except Exception:  # noqa: BLE001
        PSTATS["errors"] += 1
    PSTATS["relayed"] += moved
    return moved


def _wrap_next(orig):
    @functools.wraps(orig)
    def wrapper(*args, **kwargs):
        try:
            return orig(*args, **kwargs)
        finally:
            _relay_fold()

    setattr(wrapper, PMARK, True)
    return wrapper


def _getitem_replayed(orig):
    """Wrap __getitem__ to replay the loop's RNG reset in a DataLoader worker.

    Featurization draws random numbers, so this keeps features the same as upstream's.
    """

    @functools.wraps(orig)
    def __getitem__(self, index):
        try:
            import torch.utils.data as _tud

            wi = _tud.get_worker_info()
        except Exception:  # noqa: BLE001
            wi = None
        if wi is None:
            return orig(self, index)
        if _SEED["seed"] is not None:
            _reseed(_SEED["seed"], _SEED["deterministic"])
            PSTATS["reseeds"] += 1
        before = [_relay_read(i) for i in range(len(RELAY))]
        try:
            return orig(self, index)
        finally:
            shm = _RELAY["shm"]
            if shm is not None:
                try:
                    after = [_relay_read(i) for i in range(len(RELAY))]
                    with shm.get_lock():
                        for i, (b, a) in enumerate(zip(before, after)):
                            if a is not None and b is not None and a > b:
                                shm[i] += a - b
                except Exception:  # noqa: BLE001
                    pass

    setattr(__getitem__, PMARK, True)
    return __getitem__


RDKIT_ASIDE = "rdkit_rng_multiseed"


def _seed_passes(configs, items) -> int:
    """Count upstream's passes over the inputs, one per distinct seed.

    Follows runner/inference.py:1606-1615. A job without seeds counts as one pass, as in lines 870-892.
    """
    cli = getattr(configs, "seeds", None)
    try:
        cli = [int(x) for x in cli] if cli else []
    except Exception:  # noqa: BLE001
        cli = list(cli or [])
    if cli:
        return len(dict.fromkeys(cli))
    union, drawn = set(), 0
    for job in (items or []):
        ms = job.get("modelSeeds") if isinstance(job, dict) else None
        if ms:
            try:
                union.update(int(x) for x in ms)
            except Exception:  # noqa: BLE001
                drawn += 1
        else:
            drawn += 1
    return len(union) + drawn


def _rdkit_ligand_jobs(items) -> int:
    """Count jobs with a ligand built by RDKit rather than from CCD atoms.

    Follows json_parser.py:600-628.
    """
    n = 0
    for job in (items or []):
        seqs = job.get("sequences") if isinstance(job, dict) else None
        for ent in (seqs or []):
            info = ent.get("ligand") if isinstance(ent, dict) else None
            lig = info.get("ligand") if isinstance(info, dict) else None
            if isinstance(lig, str) and not lig.startswith("CCD_"):
                n += 1
                break
    return n


_EMBEDDED_BY_WORKERS = []  # SMILES embedded by a DataLoader worker but not by the main process.


def _smiles(items) -> list:
    ligands = [entity.get("ligand") or {} for job in items or () for entity in job.get("sequences") or ()]
    return [
        x
        for x in (ligand.get("ligand") for ligand in ligands)
        if isinstance(x, str) and not x.startswith(("CCD_", "FILE_"))
    ]


def _catch_up_with_workers() -> None:
    """Re-embed worker-embedded SMILES so RDKit's RNG matches upstream's."""
    from opendde.data.inference.json_parser import smiles_to_atom_info

    while _EMBEDDED_BY_WORKERS:
        # The worker already reported any error for this SMILES, so ignore it here.
        with contextlib.suppress(Exception):
            smiles_to_atom_info(_EMBEDDED_BY_WORKERS.pop(0))


class _ByValue:
    """Sends an item through the loader's pipe instead of shared memory."""

    def __init__(self, item):
        self.data = pickle.dumps(item, pickle.HIGHEST_PROTOCOL)

    def __reduce__(self):
        return pickle.loads, (self.data,)


def _tensors(x) -> list:
    if isinstance(x, (dict, list, tuple)):
        return [t for part in (x.values() if isinstance(x, dict) else x) for t in _tensors(part)]
    # Touching a BondMask's storage would build it.
    return [x] if hasattr(x, "untyped_storage") and type(x).__name__ != "BondMask" else []


def _hand_over(collate, items):
    """Collate items, sending tensors through /dev/shm if they fit.

    Docker's default /dev/shm has 64 MB.
    """
    tensors = _tensors(batch := collate(items))
    size = sum(t.untyped_storage().nbytes() for t in tensors)
    with contextlib.suppress(OSError), contextlib.ExitStack() as undo:
        # Sharing needs a socket in TMPDIR. If that is full or its path too long, the loader would wait forever.
        multiprocessing.connection.Listener().close()
        if size > shutil.disk_usage("/dev/shm").free / 32:  # Space is tight, so stop other jobs from counting on it.
            undo.callback(os.close, lock := os.open("/dev/shm", os.O_RDONLY))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Raises if another job holds the lock.
        # Leave half of the free space in /dev/shm for other jobs.
        if size <= shutil.disk_usage("/dev/shm").free / 2:
            for t in tensors:
                t.share_memory_()  # Move tensors to shared memory now, before /dev/shm can fill up.
            return batch
    return _ByValue(batch)


def _wrap_create(orig):
    from . import stack

    @functools.wraps(orig)
    def wrapper(configs, *args, **kwargs):
        engaged = PSTATS["engaged"]
        PSTATS["calls"] += 1
        try:
            nw = getattr(configs, "num_workers", None)
            items = args[0] if args else kwargs.get("inputs")
            n_items = len(items) if hasattr(items, "__len__") else None
            if _EMBEDDED_BY_WORKERS and _smiles(items):
                _catch_up_with_workers()
            if nw is None:
                _p_aside("configs_without_num_workers")
            elif n_items is not None and n_items < 2:
                _p_aside(f"single_item_query")
            elif int(nw) != 0:
                _p_aside(f"num_workers={int(nw)}_set_by_the_caller")
            elif _world() > 1:
                _p_aside(f"process_group_of_{_world()}_ranks")
            elif _seed_passes(configs, items) >= 2 and _rdkit_ligand_jobs(items):
                # Forking a new worker for each seed would restart RDKit's RNG and change the conformers.
                _p_aside(RDKIT_ASIDE)
            elif stack.status().get("mode") == "exact" and (
                "sfp_draw" in PSTATS["aside"] or re.search(r"'(CCD\w*_SFP|SFP')", str(items))
            ):
                # A worker would draw different random numbers than upstream for CCD component SFP.
                _p_aside("sfp_draw")
            elif not os.path.isdir("/dev/shm") or shutil.disk_usage("/dev/shm").free < 1 << 20:
                # The worker's queues need /dev/shm for their locks, even when tensors go through the pipe.
                _p_aside("too_little_shared_memory")
            elif _PST["orig_seed"] is None or _PST["orig_getitem"] is None:
                _p_aside("rng_replay_unbound")  # Without the RNG replay, features would differ from upstream's.
            else:
                configs.num_workers = WORKERS
                if int(getattr(configs, "num_workers", 0)) != WORKERS:
                    _p_aside("configs_immutable")
                else:
                    if _RELAY["shm"] is None:
                        import multiprocessing as _mp

                        _RELAY["shm"], _RELAY["folded"] = _mp.Array("q", len(RELAY), lock=True), [0] * len(RELAY)
                    PSTATS["engaged"] += 1
                    PSTATS["workers"] = WORKERS
                    if stack.status().get("mode") == "exact" and _rdkit_ligand_jobs(items):
                        _EMBEDDED_BY_WORKERS.extend(_smiles(items))
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _p_emit(
                            f"PREFETCH dataloader num_workers=0->{WORKERS} (one worker process featurizes the next "
                            "input in advance, prefetch_factor=2)"
                        )
        except Exception as e:  # noqa: BLE001  # Count the error and fall back to upstream's loader.
            PSTATS["errors"] += 1
            _p_emit(f"PREFETCH aside reason=error:{type(e).__name__}:{e}")
        try:
            loader = orig(configs, *args, **kwargs)
            if PSTATS["engaged"] > engaged and hasattr(loader, "collate_fn"):
                loader.collate_fn = functools.partial(_hand_over, loader.collate_fn)
            return loader
        finally:
            if PSTATS["engaged"] > engaged:
                configs.num_workers = 0  # Restore 0 so the next call doesn't mistake 1 for a user setting.

    setattr(wrapper, PMARK, True)
    return wrapper


def _bind_prefetch(module) -> None:
    _PST["module"] = module
    cur = getattr(module, CREATE_SITE, None)
    if cur is None:
        if f"runner.inference.{CREATE_SITE}" not in PSTATS["missing"]:
            PSTATS["missing"].append(f"runner.inference.{CREATE_SITE}")
        return
    if getattr(cur, PMARK, False):
        PSTATS["installed"] = True
        return
    se = getattr(module, SEED_SITE, None)
    if se is not None and not getattr(se, PMARK, False):
        _PST["orig_seed"] = se
        setattr(module, SEED_SITE, _record_seed(se))
    elif se is None and f"runner.inference.{SEED_SITE}" not in PSTATS["missing"]:
        PSTATS["missing"].append(f"runner.inference.{SEED_SITE}")
    dmod = sys.modules.get(DATASET[0])
    dcls = getattr(dmod, DATASET[1], None) if dmod is not None else None
    gi = getattr(dcls, "__getitem__", None) if dcls is not None else None
    if gi is not None and not getattr(gi, PMARK, False):
        _PST["orig_getitem"], _PST["dataset_cls"] = gi, dcls
        dcls.__getitem__ = _getitem_replayed(gi)
    elif gi is None and f"{DATASET[0]}.{DATASET[1]}.__getitem__" not in PSTATS["missing"]:
        PSTATS["missing"].append(f"{DATASET[0]}.{DATASET[1]}.__getitem__")
    nx = getattr(module, NEXT_SITE, None)
    if nx is not None and not getattr(nx, PMARK, False):
        _RELAY["orig_next"] = nx
        setattr(module, NEXT_SITE, _wrap_next(nx))
    _PST["orig"] = cur
    setattr(module, CREATE_SITE, _wrap_create(cur))
    PSTATS["installed"] = True


def install_prefetch() -> str:
    """Install the prefetch hooks, now or when runner.inference is imported."""
    if PSTATS["installed"]:
        return "installed"
    from . import phase

    PSTATS["armed"] = True
    return phase.on_runner_module(_bind_prefetch)


def uninstall_prefetch() -> None:
    mod = _PST["module"]
    if mod is not None and _PST["orig"] is not None and getattr(getattr(mod, CREATE_SITE, None), PMARK, False):
        setattr(mod, CREATE_SITE, _PST["orig"])
    if mod is not None and _PST["orig_seed"] is not None and getattr(getattr(mod, SEED_SITE, None), PMARK, False):
        setattr(mod, SEED_SITE, _PST["orig_seed"])
    if (
        _PST["dataset_cls"] is not None
        and _PST["orig_getitem"] is not None
        and getattr(getattr(_PST["dataset_cls"], "__getitem__", None), PMARK, False)
    ):
        _PST["dataset_cls"].__getitem__ = _PST["orig_getitem"]
    if mod is not None and _RELAY["orig_next"] is not None and getattr(getattr(mod, NEXT_SITE, None), PMARK, False):
        setattr(mod, NEXT_SITE, _RELAY["orig_next"])
    _RELAY.update(shm=None, folded=None, orig_next=None)
    try:
        from . import phase

        if _bind_prefetch in phase._SUBSCRIBERS:
            phase._SUBSCRIBERS.remove(_bind_prefetch)
    except Exception:  # noqa: BLE001
        pass
    _PST.update(orig=None, module=None, orig_seed=None, orig_getitem=None, dataset_cls=None)
    PSTATS["installed"] = False
    PSTATS["armed"] = False


def _reset_prefetch() -> None:
    uninstall_prefetch()
    PSTATS.update(installed=False, armed=False, calls=0, engaged=0, workers=0, errors=0, reseeds=0, relayed=0)
    _SEED.update(seed=None, deterministic=False)
    PSTATS["aside"].clear()
    PSTATS["missing"].clear()


def kit_stats_prefetch() -> dict:
    _relay_fold()
    return {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in PSTATS.items()}


def fallbacks_prefetch(planned) -> list:
    if LEVER not in (planned or ()):
        return []
    _relay_fold()
    out = [
        f"prefetch: {m} not found in the installed OpenDDE (inputs featurized in the main loop)"
        for m in PSTATS["missing"]
    ]
    if PSTATS["errors"]:
        out.append(f"prefetch: {PSTATS['errors']} internal error(s) (inputs featurized in the main loop)")
    mod = _PST["module"]
    if PSTATS["installed"] and mod is not None and not getattr(getattr(mod, CREATE_SITE, None), PMARK, False):
        out.append(
            f"prefetch: runner.inference.{CREATE_SITE} was replaced after the optimization was installed, and the "
            "replacement does not call it"
        )
    return out
