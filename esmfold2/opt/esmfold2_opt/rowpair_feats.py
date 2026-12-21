"""Share model-input features across ranks when mode `big` splits one fold across GPUs.

Rank 0 builds the features and broadcasts them with its RNG state, and all ranks check that their
feature hashes match. Without `prepare_input_rank0`, each rank builds its own features and a hash
mismatch is only logged.
"""

from __future__ import annotations

import functools
import sys
import time
from typing import Callable, Dict, Optional, Tuple

from opt_core.mem.rowpair import RowpairRefused, rankdata as RK
from opt_core.report import kv

from . import report as _report

__all__ = [
    "WHAT", "SRC", "CHAINS_KEY", "CALL_SETTINGS", "FORM_PER_RANK", "FORM_BCAST", "WORD_FORM", "WORD_EQUAL", "STATE",
    "model_inputs", "digest_inputs", "feature_digest", "prepare_input_rank0", "featurise_rank0", "census_per_rank",
    "fold_fields", "reset",
]

WHAT = "feats"
SRC = 0  # Source rank for the feature broadcast.
CHAINS_KEY = "chain_infos"  # Payload key for the chain records, which are not hashed.
# Fold settings, which are left out of the input hash.
CALL_SETTINGS = (
    "num_loops", "num_sampling_steps", "num_diffusion_samples", "early_exit", "msa_max_depth", "msa_column_mask_rate",
    "msa_subsample_at_inference", "lm_mask_pct", "noise_scale", "step_scale", "max_inference_sigma",
)
FORM_PER_RANK = RK.check_data_form("per_rank")  # Every rank builds its own features.
FORM_BCAST = RK.check_data_form("rank0_bcast")  # Rank SRC builds the features and broadcasts them.
WORD_FORM = RK.data_form_word(FORM_PER_RANK).split("=")[0]
WORD_EQUAL = RK.agree_word(WHAT, None).split("=")[0]
LINE_HEAD = "rowpair feats:"
N_KEY = "token_attention_mask"  # Feature whose last dimension is the token count.
STATE: Dict[str, object] = {"form": FORM_PER_RANK, "calls": 0, "last": None}


def reset() -> None:
    STATE.update({"form": FORM_PER_RANK, "calls": 0, "last": None})


def model_inputs(d) -> Tuple[dict, Tuple[str, ...], Tuple[str, ...]]:
    """Return `d` without fold settings or None values, along with the dropped keys."""
    d = {str(k): v for k, v in dict(d).items()}
    excluded = tuple(sorted(k for k in d if k in CALL_SETTINGS))
    none = tuple(sorted(k for k, v in d.items() if v is None and k not in CALL_SETTINGS))
    return {k: v for k, v in d.items() if k not in excluded and k not in none}, excluded, none


def digest_inputs(d):
    """Hash the model inputs and return the digest along with the dropped keys."""
    view, excluded, none = model_inputs(d)
    return RK.digest_features(view), excluded, none


def feature_digest(feats) -> str:
    """Return the sha256 hex digest of the model inputs."""
    return digest_inputs(feats)[0].digest


def _aside_words(fd, excluded, none) -> str:
    return kv(("excluded", _names(excluded)), ("none", _names(none))) + " " + fd.words()


def _emit(line: str) -> None:
    print(f"{_report.PREFIX} {line}", file=sys.stderr, flush=True)


def _secs(x) -> Optional[float]:
    return None if x is None else round(float(x), 3)


def prepare_input_rank0(inner: Callable) -> Callable:
    """Wrap the builder's `prepare_input` so that only rank SRC builds the features."""
    STATE["form"] = FORM_BCAST

    @functools.wraps(inner)
    def prepare_input(input, seed=None, device=None):
        return featurise_rank0(inner, input, seed=seed, device=device)

    prepare_input._esmfold2_opt_data_form = FORM_BCAST
    return prepare_input


def _split(tree) -> Tuple[dict, list]:
    return {k: v for k, v in tree.items() if k != CHAINS_KEY}, list(tree[CHAINS_KEY])


def featurise_rank0(inner: Callable, input, seed=None, device=None):
    """Featurize on rank SRC, broadcast, and check that all ranks' hashes agree.

    Every rank must call this in lockstep.
    """
    from opt_core.mem.rowpair import dist as RD

    P, rank = RD.world() if RD.is_dist() else (1, 0)
    call = int(STATE["calls"]) + 1  # Must match on every rank, since it identifies this broadcast.
    STATE["calls"] = call
    key = f"{WHAT}/{call}"
    t0 = time.perf_counter()
    feat_s = None
    if rank == SRC:
        try:
            features, chain_infos = inner(input, seed=seed, device=device)
            # Keep all pre-broadcast work in this try block so errors reach the other ranks.
            payload = {**features, CHAINS_KEY: list(chain_infos)}
            feat_s = time.perf_counter() - t0
        except BaseException as exc:  # Tell the other ranks first so they don't hang.
            try:
                RK.broadcast_features(None, src=SRC, key=key, status=RK.status_word(exc), device=device, what=WHAT)
            except RowpairRefused as refused:
                from opt_core.oom import is_oom

                if isinstance(exc, Exception) and not is_oom(exc):
                    raise refused from exc
            raise  # Interrupts, exits and GPU OOM errors are re-raised unchanged.
        fb = RK.broadcast_features(payload, src=SRC, key=key, device=device, what=WHAT)
    else:
        fb = RK.broadcast_features(None, src=SRC, key=key, device=device, what=WHAT)
    features, chain_infos = _split(fb.feats)
    fd, excluded, none = digest_inputs(features)
    # Raises on every rank if the ranks' feature hashes differ.
    identical = RK.assert_ranks_agree(fd.digest, what=WHAT, mode="refuse")
    n_tok = int(features[N_KEY].shape[-1]) if hasattr(features.get(N_KEY), "shape") else None
    rec = {
        "form": FORM_BCAST,
        "src": SRC,
        "rank": int(rank),
        "P": int(P),
        "call": call,
        "N": n_tok,
        "keys": len(features),
        "digest": fd.digest,
        "equal": identical,
        **_aside(fd, excluded, none),
        "status": fb.status,
        "tensors": fb.n_tensors,
        "bytes": fb.nbytes,
        "rng": fb.rng,
        "wait_s": fb.wait_s,
        "bcast_s": fb.bcast_s,
        "feat_s": feat_s,
    }
    STATE["last"] = rec
    _emit(
        f"{LINE_HEAD} "
        + kv(
            (WORD_FORM, FORM_BCAST),
            ("src", SRC),
            ("rank", rec["rank"]),
            ("call", call),
            ("N", n_tok),
            ("keys", rec["keys"]),
            ("digest", fd.digest[: RK.DIGEST_HEX]),
        )
        + f" {RK.agree_word(WHAT, rec['equal'])} {fb.words()} "
        + kv(("feat_s", _secs(feat_s)))
        + " "
        + _aside_words(fd, excluded, none)
    )
    return dict(features), chain_infos


def census_per_rank(call) -> Optional[dict]:
    """Gather and log every rank's input hash without raising on a mismatch.

    Returns None without a multi-rank group.
    """
    from opt_core.mem.rowpair import dist as RD

    if not RD.is_dist():
        return None
    P, rank = RD.world()
    fd, excluded, none = digest_inputs(call)
    identical = RK.assert_ranks_agree(fd.digest, what=WHAT, mode="census", log=_emit)
    if identical is None:
        return None
    rec = {
        "form": FORM_PER_RANK,
        "rank": int(rank),
        "P": int(P),
        "call": int(STATE["calls"]) + 1,
        "keys": len(model_inputs(call)[0]),
        "digest": fd.digest,
        "equal": bool(identical),
        **_aside(fd, excluded, none),
    }
    STATE["calls"] = rec["call"]
    STATE["last"] = rec
    return rec


def fold_fields() -> dict:
    """Return the feature-digest fields for the fold record."""
    rec = STATE["last"] if isinstance(STATE["last"], dict) else None
    return {
        WORD_FORM: STATE["form"],
        "feats_digest": (rec["digest"][: RK.DIGEST_HEX] if rec else None),
        WORD_EQUAL: (RK.agree_word(WHAT, rec["equal"]).split("=", 1)[1] if rec else None),
        "feats_excluded": (_names(rec["excluded"]) if rec else None),
        "feats_none": (_names(rec["none"]) if rec else None),
        "feats_tensor_leaves": (rec["tensor_leaves"] if rec else None),
        "feats_nontensor_leaves": (_names(rec["nontensor_leaves"]) if rec else None),
        "feats_unhashed": (_names(rec["unhashed"]) if rec else None),
    }


def _names(xs) -> str:
    return ",".join(xs) or "none"


def _aside(fd, excluded, none) -> dict:
    return {
        "excluded": tuple(excluded),
        "none": tuple(none),
        "tensor_leaves": int(fd.tensor_leaves),
        "nontensor_leaves": tuple(fd.nontensor_leaves),
        "unhashed": tuple(fd.unhashed),
    }
