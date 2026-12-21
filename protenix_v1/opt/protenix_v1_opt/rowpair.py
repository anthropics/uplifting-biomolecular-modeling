"""Multi-GPU `big` mode that row-shards the pair representation across ranks.

Rank 0 featurizes each item and broadcasts it to every rank. Only rank 0 writes outputs.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import sys
from typing import Callable, List, Optional, Sequence

from opt_core.mem.rowpair import dist as D
from opt_core.mem.rowpair import evidence as EV
from opt_core.mem.rowpair import launch as L
from opt_core.mem.rowpair import rankdata as RKD

from . import report as R
from . import tp as TP

from opt_core.mem import rowpair as RP

STRATEGY = RP.LEVER
LEVER = "rowpair"
MODEL_MODULE = "protenix.model.protenix"
DUMPER_MODULE = "runner.dumper"
DATASET_MODULE = "protenix.data.inference.infer_dataloader"
DIST_MODULE = "protenix.utils.distributed"
DATA_FORM = RKD.check_data_form("rank0_bcast")
ITEM_ERROR = "item_error"
REFUSE_UNREPLICATED = (
    "rowpair_item_unreplicated: the input passed to predict ({got}) is not the one last received from rank 0 ({want})"
)
NCCL_TIMEOUT_S = 300.0  # Collective timeout in seconds, so a dead peer causes an error, not a hang.
SEARCH_WAIT_S = 7 * 24 * 3600.0  # How long other ranks wait for rank 0's MSA and template searches.
STATE = {"P": 1, "rank": 0, "device": None, "group": False, "installed": False, "items": 0, "sites": []}


def _refuse(msg: str):
    raise D.RowpairRefused(msg)


def world_size() -> int:
    return L.world_size()


def rank() -> int:
    return L.rank()


def is_rank_process() -> bool:
    return world_size() > 1


def is_output_rank() -> bool:
    return L.is_output_rank()


def rank_argv(kit_args: Sequence[str]) -> List[str]:
    return [sys.executable, "-m", "protenix_v1_opt", "pred", *kit_args]


def rank_log(out_dir: str, rank: int) -> str:
    return os.path.join(out_dir, "rowpair", f"rank{int(rank)}.log")


def run_ranks(
    n_gpu: int, kit_args: Sequence[str], out_dir: str, on_line: Optional[Callable[[str], None]] = None
) -> List[dict]:
    """Launch `n_gpu` rank processes running `pred` and return their records.

    Raises launch.RankFailed if any rank fails.
    """
    log_dir = os.path.join(out_dir, "rowpair")
    os.makedirs(log_dir, exist_ok=True)
    return L.run_rank_processes(
        n_gpu,
        argv_of=lambda r: rank_argv(kit_args),
        mode="big",
        env=dict(os.environ, **{L.ENV_TAG: R.TAG}),
        log_dir=log_dir,
        isolate_devices=True,
        nccl_timeout_s=NCCL_TIMEOUT_S,
        on_line=on_line or (lambda line: L.is_shown(line) and R.log(line.rstrip("\n"))),
    )


def rank_failed_line(exc) -> str:
    return EV.rank_failed_line(R.PREFIX.strip("[]"), exc)


def init_rank(timeout_s: float = NCCL_TIMEOUT_S) -> dict:
    if STATE["group"]:
        return dict(STATE)
    P, r, device = D.init_from_env(backend=None, timeout_s=timeout_s, device_index=0)
    STATE.update(P=int(P), rank=int(r), device=device, group=True)
    return dict(STATE)


REFUSE_INSTALL_P1 = "rowpair.install: requires n_gpu > 1"


SYNC_ENV = "ROWPAIR_DIFF_NOISE_SYNC"


def sync_policy(det: bool, environ=None) -> dict:
    """Choose to check replicated tensors (`guard`) or broadcast them from rank 0 (`bcast`).

    `guard` requires bit equality and is the default under `--det 1`. ROWPAIR_DIFF_NOISE_SYNC
    overrides the default.
    """
    environ = os.environ if environ is None else environ
    explicit = (environ.get(SYNC_ENV) or "").strip().lower()
    if explicit in ("guard", "bcast"):
        return {"mode": explicit, "det": bool(det), "source": SYNC_ENV}
    if explicit:
        _refuse(f"invalid {SYNC_ENV} value {explicit!r}, expected guard or bcast")
    return {"mode": "guard" if det else "bcast", "det": bool(det), "source": "det"}


def install(det: bool = False, on_item_error: Optional[Callable[[dict, str], None]] = None) -> bool:
    """Install the row-sharded patches in a rank process of a multi-GPU run. Idempotent."""
    import importlib

    if not is_rank_process():
        _refuse(REFUSE_INSTALL_P1)
    if STATE["installed"]:
        return True
    TP.SYNC.update(sync_policy(det))
    STATE["det"] = bool(det)
    STATE["on_item_error"] = on_item_error
    TP.C("EV").record_schedule(
        noise_sync=TP.SYNC["mode"], noise_sync_source=TP.SYNC["source"], det=int(bool(det)), data_form=DATA_FORM
    )
    STATE["sites"] = TP.install(STATE["P"], STATE["rank"])
    ds = importlib.import_module(DATASET_MODULE)
    gorig = ds.InferenceDataset.__getitem__
    if not getattr(gorig, "__rowpair__", False):

        def __getitem__(self, index, _orig=gorig):
            return item_of_rank0(self, index, _orig)

        __getitem__.__rowpair__ = True
        __getitem__.__wrapped__ = gorig
        ds.InferenceDataset.__getitem__ = __getitem__
    # Patch `sample_diffusion` in the model module, which calls it as a global.
    pm = importlib.import_module(MODEL_MODULE)
    sorig = pm.sample_diffusion
    if not getattr(sorig, "__rowpair__", False):

        def sample_diffusion(*a, _orig=sorig, **kw):
            sync_rng_from_rank0("diffusion_rng_state")
            try:
                out = _orig(*a, **kw)
            finally:
                TP.dit_rollout_clear()
            return coordinates_of_rank0(out)

        sample_diffusion.__rowpair__ = True
        sample_diffusion.__wrapped__ = sorig
        pm.sample_diffusion = sample_diffusion
    dm = importlib.import_module(DUMPER_MODULE)
    dorig = dm.DataDumper.dump
    if not getattr(dorig, "__rowpair__", False):

        def dump(self, *a, _orig=dorig, **kw):
            if STATE["P"] > 1 and not is_output_rank():
                return None
            return _orig(self, *a, **kw)

        dump.__rowpair__ = True
        dump.__wrapped__ = dorig
        dm.DataDumper.dump = dump
    STATE["installed"] = True
    return True


REFUSE_LOADER_WORKER = (
    "rowpair rank0 featurisation: multi-GPU mode requires num_workers 0, but the input is loaded in a "
    "DataLoader worker process"
)
REFUSE_SAMPLER_WORLD = (
    "rowpair rank0 featurisation: multi-GPU mode requires a Protenix sampler world size of 1, got {world} "
    "(RANK/WORLD_SIZE is set)"
)


def on_any_rank(found: bool) -> bool:
    """Return whether `found` is true on any rank. Every rank must call this, once."""
    if not is_rank_process():
        return found
    # Wait up to 30 minutes for rank 0, then 10 for each other rank. A collective would time out after 5.
    D.host_signal(f"any/{STATE['rank']}", str(found))
    return "True" in [D.host_wait(f"any/{r}", 600 if r else D.HOST_WAIT_S) for r in range(STATE["P"])]


def prepared_by_rank0(prepare):
    """Wrap upstream's `preprocess_input` to run only on rank 0, since every rank would write the same files."""
    calls = itertools.count()

    def call(*a, **kw):
        key, outcome = f"prepared/{next(calls)}", {}
        if is_output_rank():
            try:
                outcome["path"] = prepare(*a, **kw)
            except SystemExit as stop:
                outcome["exit"] = stop.code
                raise
            finally:
                D.host_signal(key, json.dumps(outcome, default=str))
        else:
            outcome = json.loads(D.host_wait(key, SEARCH_WAIT_S))
            if "path" not in outcome:
                raise SystemExit(outcome["exit"]) if outcome else RuntimeError("rank 0 could not prepare this input")
        return outcome["path"]

    return call


def end_of_fold(failed: bool) -> None:
    """Exit if this rank failed and not every rank reaches this point within 20 s.

    Every rank calls this after each fold.
    """
    import signal
    import time
    import traceback
    import torch.distributed as dist

    if not dist.is_initialized():
        return
    store, key = (
        dist.distributed_c10d._get_default_store(),
        f"ended/{STATE['items']}/{dist.group.WORLD._get_sequence_number_for_group()}",
    )
    ended, deadline = store.add(key, 1), time.monotonic() + 20
    while failed and ended < STATE["P"]:
        if time.monotonic() > deadline:
            (
                traceback.print_exc(),
                R.log(
                    f"{R.PREFIX} ERROR: this input failed on only some of the GPUs, so the run stops here and later "
                    "inputs are not predicted"
                ),
            )
            # Exit via SIGTERM so the launcher stops the other ranks immediately.
            signal.signal(signal.SIGTERM, signal.SIG_DFL), signal.raise_signal(signal.SIGTERM)
        ended = time.sleep(0.2) or store.add(key, 0)


def end_of_run() -> None:
    """Wait until rank 0 has written the outputs, since the launcher stops it soon after any other rank exits."""
    if not STATE["items"]:  # There is only one GPU, or no input was reached.
        return
    if is_output_rank():
        return D.host_signal("written")
    with contextlib.suppress(D.RowpairRefused):
        D.host_wait("written", RKD.FEATS_WAIT_S)


def _assert_item_pairing() -> None:
    """Reject DataLoader workers and distributed sampling, since ranks must fetch in lockstep."""
    import importlib
    from torch.utils.data import get_worker_info

    if get_worker_info() is not None:
        _refuse(REFUSE_LOADER_WORKER)
    w = int(getattr(importlib.import_module(DIST_MODULE).DIST_WRAPPER, "world_size", 1) or 1)
    if w != 1:
        _refuse(REFUSE_SAMPLER_WORLD.format(world=w))


def item_of_rank0(dataset, index: int, stock_getitem):
    """Featurize on rank 0 and return `(data, atom_array, error_message)` on every rank.

    Other ranks get None for `atom_array`. A `RowpairRefused` error exits the rank instead of
    reaching upstream's error handler.
    """
    if STATE["P"] <= 1:
        return stock_getitem(dataset, index)
    name = str(dataset.inputs[index]["name"])
    try:
        _assert_item_pairing()
        return replicate_inputs(lambda: stock_getitem(dataset, index), name, index)
    except D.RowpairRefused as e:
        R.log(f"{R.PREFIX} ROWPAIR event=refused rank={TP.world()[1]} item={name} reason={R._token(e)}")
        cb = STATE.get("on_item_error")
        if cb is not None:
            cb({"sample_name": name, "sample_index": index}, str(e))
        raise SystemExit(R.EXIT_NOT_ACTIVE) from e


def replicate_inputs(featurise: Callable[[], tuple], name: str, index: int):
    """Run `featurise()` on rank 0 only and broadcast its features to every rank."""
    P, rank = TP.world()
    if P <= 1:
        return featurise()
    STATE["items"] += 1
    calls = STATE.setdefault("calls", {})
    calls[rank] = calls.get(rank, 0) + 1  # Key each broadcast by the call count, which is equal across ranks.
    key = f"feats/{calls[rank]}"
    STATE.setdefault("last_item", {})[rank] = (str(name), int(index))
    src = rank == 0
    data, atom_array, error_message, mine, status = None, None, "", {}, None
    if src:
        try:
            data, atom_array, error_message = featurise()
            error_message = str(error_message or "")
            if error_message:
                head = " ".join((error_message.strip().splitlines() or [""])[0].split())[: RKD.STATUS_MAX]
                status = f"{ITEM_ERROR} {head}"
            else:
                feats_in = data.get("input_feature_dict", data)
                mine = TP.msa_host_take(feats_in)
        except Exception as e:  # Report the failure so the other ranks stop waiting for the features.
            status = RKD.status_word(e)
    fb = RKD.broadcast_features(
        data if src else None, src=0, key=key, status=status, device=STATE["device"], carry_rng=True, what="feats"
    )
    if (fb.status.split() or [""])[0] == ITEM_ERROR:
        if not src:
            data = {"sample_name": name, "sample_index": index}
            error_message = (
                f"{name}: featurization failed on rank 0: {fb.status[len(ITEM_ERROR) :].strip()} (the traceback is in "
                "rank 0's log and in the error file)"
            )
        R.log(f"{R.PREFIX} ROWPAIR event=feats rank={rank} item={name} {RKD.data_form_word(DATA_FORM)} {fb.words()}")
        cb = STATE.get("on_item_error")
        if cb is not None:
            cb(data, error_message)
        return data, atom_array, error_message
    data = fb.feats
    feats = data.get("input_feature_dict", data)
    hold = TP.msa_host_hold(feats, mine=mine if src else None)
    dg = RKD.digest_features(data)
    agree = RKD.assert_ranks_agree(dg.digest, what="feats", mode="census", log=R.log)
    if agree is False:
        raise RKD.differ_refusal("feats", rank, dg.digest)
    TP.msa_host_land(feats, hold, STATE["device"])
    R.log(
        f"{R.PREFIX} ROWPAIR event=feats rank={rank} item={name} {RKD.data_form_word(DATA_FORM)} "
        f"digest={dg.digest[: RKD.DIGEST_HEX]} {RKD.agree_word('feats', agree)} {dg.words()} "
        f"held={','.join(hold['meta']) if hold else 'none'} {fb.words()}"
    )
    if hold is not None:
        R.log(
            f"{R.PREFIX} ROWPAIR event=msa_host_hold rank={rank} mode={hold['mode']} "
            f"held={','.join(hold['meta']) or '-'} "
            f"landed={'sync_host_features' if hold['mode'] == 'all' else 'rank0_only'}"
        )
    return data, atom_array, error_message


def host_side_inputs(data, configs=None):
    """Keep this rank's pair-shaped input features in host memory.

    `data` must be the latest item from `replicate_inputs`.
    """
    if STATE["P"] <= 1:
        return data
    want = (STATE.get("last_item") or {}).get(TP.world()[1])
    got = (
        (str(data.get("sample_name")), _int_or_none(data.get("sample_index")))
        if isinstance(data, dict)
        else (None, None)
    )
    if want is None or got != want:
        _refuse(REFUSE_UNREPLICATED.format(got=f"{got[0]}#{got[1]}", want=(f"{want[0]}#{want[1]}" if want else "none")))
    feats = data.get("input_feature_dict", data) if isinstance(data, dict) else data
    STATE["host_facts"] = TP.host_side_inputs(feats, configs)
    return data


def _int_or_none(v):
    try:
        return int(v.item()) if hasattr(v, "item") else int(v)
    except Exception:
        return None


RANK_SPREAD_MAX_A = 1.0  # Maximum cross-rank coordinate difference after diffusion, in angstroms.


def coordinates_of_rank0(x):
    """Check the cross-rank spread and return rank 0's sampled coordinates on every rank."""
    if STATE["P"] <= 1:
        return x
    import torch

    DF = TP.C("DF")
    x0 = DF.sync_replicated(x.detach().clone().contiguous(), "diffusion_coordinates", mode="bcast")
    spread = (x.detach().float() - x0.float()).abs().max().reshape(1)
    D.allreduce_(spread, op="max")
    val = float(spread.item())
    STATE["rank_spread_A"] = max(float(STATE.get("rank_spread_A", 0.0)), val)
    TP.C("EV").record_schedule(diff_rank_spread_A=round(STATE["rank_spread_A"], 6))
    if not (val <= RANK_SPREAD_MAX_A):
        _refuse(
            f"tp_rank_spread: sampled coordinates differ across ranks by {val:.3f} Å, more than the "
            f"{RANK_SPREAD_MAX_A} Å limit (the ranks are out of sync)"
        )
    if STATE.get("det") and val != 0.0:
        _refuse(f"tp_rank_spread_det: sampled coordinates differ across ranks by {val:.3e} Å under --det 1 (must be 0)")
    return x0.to(dtype=x.dtype)


def sync_rng_from_rank0(name: str = "diffusion_rng_state") -> None:
    if STATE["P"] <= 1:
        return
    import torch

    DF = TP.C("DF")
    dev = STATE["device"]
    cpu_state = TP.sync(torch.get_rng_state().to(dev), f"{name}:cpu")
    torch.set_rng_state(cpu_state.to("cpu"))
    if torch.cuda.is_available():
        cuda_state = TP.sync(torch.cuda.get_rng_state(dev).to(dev), f"{name}:cuda")
        torch.cuda.set_rng_state(cuda_state.to("cpu"), dev)
    STATE["rng_syncs"] = STATE.get("rng_syncs", 0) + 1
    TP.C("EV").record_schedule(
        diff_noise=("bcast_rank0_state" if TP.SYNC["mode"] == "bcast" else "guard_state"),
        diff_noise_syncs=STATE["rng_syncs"],
    )


def assert_rng_replicated(name: str = "rng_state") -> None:
    """Check that every rank's CPU and CUDA RNG states are identical."""
    if STATE["P"] <= 1:
        return
    import torch

    dev = STATE["device"]
    cpu_state = torch.get_rng_state().to(dev)
    D.allreduce_checksum(cpu_state, f"{name}:cpu")
    if torch.cuda.is_available():
        D.allreduce_checksum(torch.cuda.get_rng_state().to(dev), f"{name}:cuda")


def lever_line(state: str = None, reason: str = None, peaks_gib=None) -> str:
    P = STATE["P"]
    if state is None:
        state = "on" if P > 1 else "off"
    if reason is None and P <= 1:
        reason = "n_gpu_1"
    c = TP.COUNTS
    ev = dict(stacks=c["pairstack_calls"], blocks=c["pair_blocks"], items=STATE["items"])
    if P > 1:
        ev.update(
            rank=STATE["rank"],
            peak_alloc_gib=_own_peak_gib(),
            trunk_inits=c["trunk_inits"],
            recycles=c["recycles"],
            msa_blocks_rows=c["msa_blocks_rows"],
            template_calls=c["template_calls"],
            gathers_in_trunk=c["gathers_in_trunk"],
            distogram_rows=c["distogram_rows"],
            conf_samples=c["conf_samples"],
            conf_rows=c["conf_rows"],
            zcond_rows=c["zcond_rows"],
            band_calls=c["band_calls"],
            dit_calls=c["dit_calls"],
            replicated=",".join(f"{k}:{v}" for k, v in sorted(TP.REPLICATED.items())) or "-",
        )
    return EV.lever_line(
        R.PREFIX.strip("[]"),
        state,
        P,
        name=LEVER,
        layout=TP.STATE.get("layout"),
        reason=reason,
        peaks_gib=peaks_gib,
        **ev,
    )


def emit_kernel_lines() -> List[str]:
    return TP.emit_tp_kernel_lines()


def _own_peak_gib():
    try:
        import torch

        if torch.cuda.is_available():
            from . import phase as PHASE  # phase.py resets the peak counters per item, so take its process-wide max.

            return round(
                max(int((PHASE.process_peak() or {}).get("alloc") or 0), int(torch.cuda.max_memory_allocated()))
                / 2**30,
                2,
            )
    except Exception:
        pass
    return "none"


def record() -> dict:
    tp = TP.record()
    return {
        "P": STATE["P"],
        "rank": STATE["rank"],
        "installed": STATE["installed"],
        "items": STATE["items"],
        "sites": list(STATE.get("sites") or []),
        "counts": tp["counts"],
        "replicated_bytes": tp["replicated_bytes"],
        "parks": tp["parks"],
        "rows": tp["rows"],
    }
