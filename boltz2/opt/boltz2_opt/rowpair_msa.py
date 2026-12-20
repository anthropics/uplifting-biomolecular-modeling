"""Tensor-parallel input path for the Boltz-2 MSA module.

Follows the input code of `MSAModule.forward`, trunkv2.py:614-634. With ROWPAIR_MSA_HOST set, the
raw MSA features stay in host memory and the rows that each cycle uses are copied to the device. At
n_gpu > 1, rank 0 featurizes each batch and broadcasts it to the other ranks.

The one-hot, concatenation and subsampling code is boltz's, verbatim and in boltz's order, but the
host path subsamples first.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

DATAMODULE = "boltz.data.module.inferencev2"
DATAMODULE_CLASS = "Boltz2InferenceDataModule"
HOST_KEYS: Tuple[str, ...] = ("msa", "has_deletion", "deletion_value", "msa_paired")
ROW_DIM = 1
DEPTH_KEY = "msa_mask"
M_LAYOUT_ENV = "ROWPAIR_MSA_M_LAYOUT"
M_LAYOUTS: Tuple[str, ...] = ("token_sharded", "replicated")
COL_DIM = 2
FEATS_WHAT = "feats"
FEATS_FORM = "rank0_bcast"
NON_FEATURE_KEYS: Tuple[str, ...] = ("record",)
SOURCE_ATTR = "predict_dataloader"
SOURCE_ONCE = "the rank0_bcast feature batch source was iterated twice, but it supports only one pass"
SOURCE_VERB = "rowpair feats source:"

_STATE: Dict[str, Any] = {
    "orig": None,
    "orig_source": None,
    "owner": None,
    "armed": False,
    "parked": None,
    "cycles": 0,
    "guarded": None,
    "feats": None,
    "source": None,
    "batches": 0,
}


class Refused(RuntimeError):
    """Raised for an unsupported setting, input or upstream version."""


def _core():
    from opt_core.mem.rowpair import msa_host as MH, evidence as EV, trunk as TRK

    return MH, EV, TRK


def host_mode() -> Optional[str]:
    return _core()[0].host_mode()


def m_layout() -> str:
    """Return the MSA representation layout from ROWPAIR_MSA_M_LAYOUT."""
    from opt_core.mem.rowpair.msa import M_LAYOUTS as CORE_M_LAYOUTS

    if set(CORE_M_LAYOUTS) != set(M_LAYOUTS):
        raise Refused(
            f"{M_LAYOUT_ENV}: the kit's layouts {M_LAYOUTS} do not match the opt_core layouts {tuple(CORE_M_LAYOUTS)}"
        )
    v = (os.environ.get(M_LAYOUT_ENV) or "token_sharded").strip()
    if v not in M_LAYOUTS:
        raise Refused(f"invalid {M_LAYOUT_ENV}={v!r}, expected one of {'|'.join(M_LAYOUTS)}")
    return v


def feats_census(batch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Hash this rank's input features and raise if the ranks disagree."""
    from opt_core.mem.rowpair import dist as D, rankdata as RD

    if not D.is_dist():
        return None
    from . import rowpair as RP  # Import here because rowpair imports this module at load time.

    fd = RD.digest_features(batch, exclude=NON_FEATURE_KEYS)
    equal = RD.assert_ranks_agree(
        fd.digest, what=FEATS_WHAT, mode="census", log=lambda text: RP._say(f"{RP.TAG} {text}")
    )
    RP._STATE["guards"]["inputs_checked"] += 1
    RP._STATE["guards"]["inputs_equal"] += int(bool(equal))
    facts = {
        "form": FEATS_FORM,
        "rank": int(D.comm().rank),
        "digest": fd.digest,
        "equal": bool(equal),
        "excluded": list(NON_FEATURE_KEYS),
        "tensor_leaves": int(fd.tensor_leaves),
        "nontensor_leaves": list(fd.nontensor_leaves),
        "unhashed": list(fd.unhashed),
        "batches": int(RP._STATE["guards"]["inputs_checked"]),
    }
    _STATE["feats"] = facts
    if not equal:
        raise RD.differ_refusal(FEATS_WHAT, int(D.comm().rank), fd.digest)
    return facts


def _feats_key() -> str:
    _STATE["batches"] += 1
    return f"{FEATS_WHAT}/{_STATE['batches']}"


def source_bytes(batch: Dict[str, Any], keys: Tuple[str, ...]) -> Dict[str, Any]:
    import torch

    return {
        k: {
            "dtype": str(v.dtype).replace("torch.", ""),
            "shape": list(v.shape),
            "bytes": int(v.numel()) * int(v.element_size()),
        }
        for k, v in batch.items()
        if k in keys and isinstance(v, torch.Tensor)
    }


def _source_facts(role: str, fb, batch) -> Dict[str, Any]:
    from opt_core.mem.rowpair import dist as D, rankdata as RD
    from opt_core.report import kv
    from . import rowpair as RP

    msa_keys = source_bytes(batch, tuple(HOST_KEYS) + (DEPTH_KEY,)) if isinstance(batch, dict) else {}
    facts = {
        "form": FEATS_FORM,
        "role": role,
        "rank": int(D.comm().rank),
        "batches": int(_STATE["batches"]),
        "status": str(fb.status).split()[0],
        "tensors": int(fb.n_tensors),
        "gib": round(fb.nbytes / 2**30, 3),
        "bytes": int(fb.nbytes),
        "skipped": sorted(fb.skipped),
        "host_keys": list(fb.host),
        "rng": fb.rng,
        "wait_s": round(float(fb.wait_s), 1),
        "bcast_s": round(float(fb.bcast_s), 1),
        "words": fb.words(),
        "msa_keys": msa_keys,
        "msa_keys_bytes": int(sum(v["bytes"] for v in msa_keys.values())),
    }
    _STATE["source"] = facts
    RP._say(
        f"{RP.TAG} {SOURCE_VERB} "
        + kv(role=role, rank=facts["rank"])
        + f" {RD.data_form_word(FEATS_FORM)} {fb.words()} "
        + kv(msa_keys_gib=round(facts["msa_keys_bytes"] / 2**30, 3))
    )
    return facts


def _iterate_once(source) -> None:
    """Raise if a batch source is iterated more than once."""
    from opt_core.mem.rowpair import RowpairRefused

    if source.iterated:
        raise RowpairRefused(f"cannot continue: {SOURCE_ONCE}", lever="n_gpu")
    source.iterated = True


FEATS_DIET_ENV = "ROWPAIR_FEATS_DIET"
FEATS_DIET_DROP = ("disto_target", "r_set_to_rep_atom", "token_to_center_atom")
FEATS_DIET_UINT8 = ("atom_to_token", "token_to_rep_atom")


def feats_diet_(batch) -> Dict[str, Any]:
    """Shrink a featurized batch in place on rank 0 before the broadcast."""
    from opt_core.mem.rowpair import evidence as EV

    facts: Dict[str, Any] = {"on": False, "dropped": [], "uint8": [], "kept": [], "saved_bytes": 0}
    word = (os.environ.get(FEATS_DIET_ENV, "") or "1").strip().lower()
    if word in ("0", "off") or not isinstance(batch, dict):
        EV.record_schedule(feats_diet="off")
        _STATE["diet"] = facts
        return facts
    import torch

    facts["on"] = True
    for k in FEATS_DIET_DROP:
        t = batch.get(k)
        if isinstance(t, torch.Tensor):
            facts["saved_bytes"] += int(t.numel()) * int(t.element_size())
            del batch[k]
            facts["dropped"].append(k)
    for k in FEATS_DIET_UINT8:
        t = batch.get(k)
        if not isinstance(t, torch.Tensor) or t.dtype == torch.uint8:
            continue
        ok = (not t.dtype.is_floating_point) and (t.numel() == 0 or (int(t.min()) >= 0 and int(t.max()) <= 1))
        if not ok:
            facts["kept"].append(f"{k}:{str(t.dtype).replace('torch.', '')}")
            continue
        u = t.to(torch.uint8)
        facts["saved_bytes"] += int(t.numel()) * (int(t.element_size()) - 1)
        batch[k] = u.pin_memory() if (t.is_pinned() if hasattr(t, "is_pinned") else False) else u
        facts["uint8"].append(k)
    EV.record_schedule(
        feats_diet="on",
        feats_dropped=",".join(facts["dropped"]) or "-",
        feats_uint8=",".join(facts["uint8"]) or "-",
        feats_diet_saved_gib=round(facts["saved_bytes"] / 2**30, 3),
        **({"feats_diet_kept": ",".join(facts["kept"])} if facts["kept"] else {}),
    )
    _STATE["diet"] = facts
    return facts


class _Rank0Batches:
    """Batch source for rank 0 that broadcasts each DataLoader batch to the other ranks."""

    def __init__(self, loader):
        self.loader = loader
        self.iterated = False

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        _iterate_once(self)
        return _Rank0Iter(iter(self.loader))


class _Rank0Iter:
    def __init__(self, it):
        self.it = it

    def __iter__(self):
        return self

    def __next__(self):
        from opt_core.mem.rowpair import rankdata as RD

        try:
            batch = next(self.it)
        except StopIteration:
            raise
        except BaseException as e:  # Broadcast the failure so the other ranks raise instead of waiting.
            RD.broadcast_features(None, src=0, key=_feats_key(), status=RD.status_word(e), what=FEATS_WHAT)
            raise
        feats_diet_(batch)
        fb = RD.broadcast_features(batch, src=0, key=_feats_key(), what=FEATS_WHAT)
        _source_facts("featurize", fb, batch)
        return batch


class _ReceivedBatches:
    """Batch source for ranks > 0, receiving each batch from rank 0."""

    def __init__(self, n_batches: int):
        self.n = int(n_batches)
        self.iterated = False

    def __len__(self):
        return self.n

    def __iter__(self):
        _iterate_once(self)
        import torch

        torch.empty((), dtype=torch.int64).random_()  # Match the base_seed draw in torch's _BaseDataLoaderIter.
        return _ReceivedIter(self.n)


class _ReceivedIter:
    def __init__(self, n: int):
        self.left = int(n)

    def __iter__(self):
        return self

    def __next__(self):
        if self.left <= 0:
            raise StopIteration
        self.left -= 1
        from opt_core.mem.rowpair import rankdata as RD

        fb = RD.broadcast_features(None, src=0, key=_feats_key(), what=FEATS_WHAT)
        _source_facts("receive", fb, fb.feats)
        return fb.feats


def _predict_dataloader(self):
    """Return this rank's batch source, or the original loader if not distributed."""
    from opt_core.mem.rowpair import RowpairRefused, dist as D, launch

    orig = _STATE["orig_source"]
    if not D.is_dist():
        if int(launch.world_size()) > 1:
            raise RowpairRefused(
                f"rank {launch.rank()} of {launch.world_size()} has no process group for the {FEATS_FORM} batch source",
                lever="n_gpu",
            )
        return orig(self)
    if int(D.comm().rank) == 0:
        return _Rank0Batches(orig(self))
    return _ReceivedBatches(len(self.manifest.records))


def _transfer_batch_to_device(self, batch, device, dataloader_idx):
    """Move a batch to the device, keeping HOST_KEYS on the host when ROWPAIR_MSA_HOST is set."""
    MH, EV, _ = _core()
    md = MH.host_mode()
    orig = _STATE["orig"]
    feats_census(batch)  # Compare the batch across ranks first, since park_features() may keep the MSA only on rank 0.
    if md is None:
        return orig(self, batch, device, dataloader_idx)
    held = {k: batch.pop(k) for k in HOST_KEYS if k in batch}
    batch = orig(self, batch, device, dataloader_idx)
    facts = MH.park_features(held, HOST_KEYS, mode=md, row_dims=ROW_DIM)
    batch.update(held)
    _STATE["parked"] = {
        "mode": facts["mode"],
        "parked": list(facts["parked"]),
        "placeholders": list(facts["placeholders"]),
        "where": dict(facts["where"]),
        "rows": dict(facts["rows"]),
        "gib": round(
            sum(int(v.numel()) * int(v.element_size()) for v in held.values() if hasattr(v, "numel")) / 2**30, 3
        ),
    }
    EV.record_schedule(msa_host=md, msa_host_keys=",".join(k for k in HOST_KEYS if k in held))
    return batch


def install_batch_transfer() -> bool:
    """Patch the data module's hooks."""
    mod = sys.modules.get(DATAMODULE)
    if mod is not None:
        _bind(mod)
        return True
    if not _STATE["armed"]:
        from boltz2_opt.worker_launch import _AfterImport

        sys.meta_path.insert(0, _AfterImport(DATAMODULE, _bind))
        _STATE["armed"] = True
    return False


def _bind(mod) -> None:
    cls = getattr(mod, DATAMODULE_CLASS, None)
    if cls is None:
        raise Refused(f"{DATAMODULE_CLASS} not found in {DATAMODULE}. This kit requires boltz 2.2.1.")
    for attr in ("transfer_batch_to_device", SOURCE_ATTR):
        if not hasattr(cls, attr):
            raise Refused(f"{DATAMODULE}.{DATAMODULE_CLASS} has no attribute {attr}. This kit requires boltz 2.2.1.")
    if _STATE["orig"] is not None:
        return
    from opt_core.mem.rowpair.rankdata import check_data_form

    check_data_form(FEATS_FORM)
    _STATE["orig"], _STATE["orig_source"], _STATE["owner"] = (
        cls.transfer_batch_to_device,
        getattr(cls, SOURCE_ATTR),
        cls,
    )
    cls.transfer_batch_to_device = _transfer_batch_to_device
    setattr(cls, SOURCE_ATTR, _predict_dataloader)


def reset_for_tests() -> None:
    if _STATE["orig"] is not None and _STATE["owner"] is not None:
        _STATE["owner"].transfer_batch_to_device = _STATE["orig"]
        setattr(_STATE["owner"], SOURCE_ATTR, _STATE["orig_source"])
    _STATE.update(
        orig=None, orig_source=None, owner=None, parked=None, cycles=0, guarded=None, feats=None, source=None, batches=0
    )


def msa_input(
    msa_module, feats: Dict[str, Any], device, guards: Optional[dict] = None, cols: Optional[Tuple[int, int]] = None
):
    """Build the MSA module input (m, msa_mask), following trunkv2.py:614-634.

    With `cols = (c0, c1)`, m holds only those token columns and msa_mask stays whole. MSA rows may
    be subsampled at random.

    The random draw is boltz's code.
    """
    import torch
    from boltz.data import const

    MH, EV, TRK = _core()
    md = MH.host_mode()
    msa_mask = feats[DEPTH_KEY]
    N = int(msa_mask.shape[COL_DIM])
    c0, c1 = (0, N) if cols is None else (int(cols[0]), int(cols[1]))
    if not (0 <= c0 < c1 <= N):
        raise Refused(f"msa_input: invalid cols={cols}, expected a column range within [0, {N})")
    col = (lambda x: x) if cols is None else (lambda x: x.narrow(COL_DIM, c0, c1 - c0))  # noqa: E731
    cols_word = "all" if cols is None else f"{c0}:{c1}/{N}"
    if md is None:
        msa = col(feats["msa"])
        msa = torch.nn.functional.one_hot(msa, num_classes=const.num_tokens)
        has_deletion = col(feats["has_deletion"]).unsqueeze(-1)
        deletion_value = col(feats["deletion_value"]).unsqueeze(-1)
        is_paired = col(feats["msa_paired"]).unsqueeze(-1)
        if msa_module.use_paired_feature:
            m = torch.cat([msa, has_deletion, deletion_value, is_paired], dim=-1)
        else:
            m = torch.cat([msa, has_deletion, deletion_value], dim=-1)
        S = int(msa.shape[1])
        idx = _draw(msa_module, S, device, guards, TRK)
        if idx is not None:
            m = m[:, idx]
            msa_mask = msa_mask[:, idx]
        EV.record_schedule(
            msa_host="off", msa_subsample=int(idx is not None), msa_rows=f"{int(m.shape[1])}/{S}", msa_cols=cols_word
        )
        return m, msa_mask
    for k in HOST_KEYS:
        v = feats.get(k)
        if torch.is_tensor(v) and v.is_cuda:
            raise Refused(
                f"ROWPAIR_MSA_HOST={md} is set, but feats[{k!r}] is on {v.device} because the batch did not "
                f"pass through {DATAMODULE_CLASS}.transfer_batch_to_device. Unset ROWPAIR_MSA_HOST or pass "
                "the batch through that method."
            )
    S = int(msa_mask.shape[1])  # Read S from msa_mask, since ranks > 0 may hold zero-row placeholders for msa.
    B = int(msa_mask.shape[0])
    # Check once per batch that msa_mask matches across ranks before copying rows.
    if _STATE.get("guarded") is not msa_mask:
        TRK.guard_replicated(msa_mask, "msa_mask")
        _STATE["guarded"] = msa_mask
        if guards is not None:
            guards["replicated_checked"] = int(guards.get("replicated_checked", 0)) + 1
    idx = _draw(msa_module, S, device, guards, TRK)
    n = S if idx is None else int(idx.numel())
    keys = HOST_KEYS if msa_module.use_paired_feature else HOST_KEYS[:3]
    staged = 0
    rows = {}
    for k in keys:

        def build(k=k):
            ht = MH.HostTensor(feats[k], name=k, row_dim=ROW_DIM)
            return ht.to(device).contiguous() if idx is None else ht.rows_to(idx, device)

        rows[k] = MH.rows_to_device(build, shape=(B, n, N), dtype=feats[k].dtype, device=device, mode=md, name=k)
        staged += int(rows[k].numel()) * int(rows[k].element_size())
    msa = torch.nn.functional.one_hot(col(rows["msa"]), num_classes=const.num_tokens)
    parts = [msa, col(rows["has_deletion"]).unsqueeze(-1), col(rows["deletion_value"]).unsqueeze(-1)]
    if msa_module.use_paired_feature:
        parts.append(col(rows["msa_paired"]).unsqueeze(-1))
    m = torch.cat(parts, dim=-1)
    del rows, parts, msa
    if idx is not None:
        msa_mask = msa_mask[:, idx]
    _STATE["cycles"] += 1
    EV.record_schedule(
        msa_host=md,
        msa_subsample=int(idx is not None),
        msa_rows=f"{n}/{S}",
        msa_host_cycle_gib=round(staged / 2**30, 3),
        msa_host_cycles=int(_STATE["cycles"]),
        msa_cols=cols_word,
    )
    return m, msa_mask


def _draw(msa_module, S: int, device, guards: Optional[dict], TRK):
    """Draw subsample indices as in trunkv2.py:631-632 and check that all ranks agree."""
    import torch

    if not msa_module.subsample_msa:
        return None
    idx = torch.randperm(S)[: msa_module.num_subsampled_msa]
    TRK.guard_replicated(idx.to(device), "msa_indices")
    if guards is not None:
        guards["replicated_checked"] = int(guards.get("replicated_checked", 0)) + 1
    return idx


def report() -> Dict[str, Any]:
    return {
        "mode": host_mode() or "off",
        "hook_bound": _STATE["orig"] is not None,
        "hook_armed": bool(_STATE["armed"]),
        "parked": _STATE["parked"],
        "cycles": int(_STATE["cycles"]),
        "host_keys": list(HOST_KEYS),
        "depth_key": DEPTH_KEY,
        "feats": _STATE["feats"],
        "source": _STATE["source"],
    }
