"""Host-side optimizations for the CUDA-graphed diffusion sampler.

These do not change the model's kernels, the random numbers or the captured graph.
"""

from __future__ import annotations
import os
import re
import time
from typing import Dict, Optional
import torch

PARTS = ("rot_async", "keycheck", "warmup1", "poison_once", "pool_chain", "stepvec")


class PrepConfig:
    def __init__(self, on: bool, parts=PARTS):
        self.on = bool(on)
        self.parts = tuple(p for p in PARTS if p in parts) if self.on else ()
        for p in PARTS:
            setattr(self, p, self.on and p in self.parts)

    def describe(self) -> str:
        if not self.on:
            return "off"
        return "+".join(self.parts) if self.parts else "none"


STATS: Dict[str, int] = {
    "rot_uploads": 0,
    "rot_ring_waits": 0,
    "key_hits": 0,
    "key_value_miss": 0,
    "key_shape_miss": 0,
    "statics_released": 0,
    "pool_chained": 0,
    "pool_renewed": 0,
    "padbias_dropped": 0,
    "poison_skipped": 0,
}
POISON_MIN_RATIO = 10.0
POISON_MIN_ABS = 1.0
# The poison test overwrites these per-step inputs to check that the graph reads them.
POISON_REQUIRED_STEP = ("st.rot", "st.trans", "st.eps", "st.t_hat", "st.delta", "st.dt")
_WHY_COND = (
    "step-invariant conditioning, used by the DiT hoist at record time to build the slots the step reads; read "
    "directly only when no hoist is enabled"
)
_WHY_FEAT = (
    "step-invariant input feature used at record time by the atom and pair encoders; integer and mask features "
    "cannot contain NaN and are checked for each input by keycheck"
)
_WHY_INTERM = "intermediate used at record time to build the per-step slots; not read by the captured step"
POISON_EXPECTED_UNREAD: Dict[str, str] = {
    "cond.s_inputs": _WHY_COND,
    "cond.s_trunk": _WHY_COND,
    "cond.z_trunk": _WHY_COND,
    "cond.pair_z": _WHY_COND,
    "cond.p_lm": _WHY_COND,
    "cond.input_feature_dict.restype": _WHY_FEAT,
    "cond.input_feature_dict.token_bonds": _WHY_FEAT,
    "cond.input_feature_dict.ref_pos": _WHY_FEAT,
    "cond.input_feature_dict.resolution": _WHY_FEAT,
    "cond.input_feature_dict.relp": _WHY_FEAT,
    "cond.input_feature_dict.d_lm": _WHY_FEAT,
    "hoist.glue.pair_z_clone": _WHY_INTERM,
    "hoist.enc.p_cl": _WHY_INTERM,
    "hoist.enc.p_cm": _WHY_INTERM,
    "hoist.enc.p_mlp": _WHY_INTERM,
    "hoist.tok.znorm": _WHY_INTERM,
}


def poison_class_key(name: str) -> str:
    """Return a graph input's name, replacing block indices in `hoist.` names with `#`."""
    if name.startswith("hoist."):
        return "hoist." + re.sub(r"\d+", "#", name[len("hoist.") :])
    return name


# Known graph inputs cached by `dit_hoist`.
POISON_KNOWN_HOIST = tuple(
    ["hoist.cond.single", "hoist.enc.cl_s", "hoist.tok.bias#"]
    + [
        f"hoist.{blk}#.{k}"
        for blk in ("atomenc", "atomdec")
        for k in (
            "layernorm_a.sig", "layernorm_a.lin", "layernorm_kv.sig", "layernorm_kv.lin", "locbias", "gate_lin",
            "ctb.adaln.sig", "ctb.adaln.lin", "ctb.gate_lin",
        )
    ]
)
POISON_REQUIRED_HOIST = POISON_KNOWN_HOIST

POISON_STATUS = {"ran": False, "unlisted": [], "subsumed": [], "squash": [], "failed": False}


def poison_status() -> str:
    if not POISON_STATUS["ran"]:
        return "not-run"
    out = "failed" if POISON_STATUS["failed"] else "ok"
    for key in ("subsumed", "squash", "unlisted"):
        if POISON_STATUS.get(key):
            out += f";{key}:" + ",".join(POISON_STATUS[key])
    return out


def poison_moved(d_max: float, replay_noise: float) -> bool:
    return d_max == float("inf") or (d_max >= POISON_MIN_RATIO * max(replay_noise, 1e-6) and d_max >= POISON_MIN_ABS)


def poison_needs_magnitude(name: str, *, recorded, hoist_bound: bool) -> bool:
    if name in POISON_REQUIRED_STEP:
        return True
    return bool(
        hoist_bound and name.startswith("hoist.") and name not in POISON_EXPECTED_UNREAD and recorded.get(name, True)
    )


def poison_classify(*, read, squash, unread, recorded, hoist_bound: bool, hoist_present=()):
    """Classify the graph's inputs, reporting required but unread ones as `missing`."""
    seen = list(read) + list(squash) + list(unread)
    ok = set(read) | set(squash)
    required = []
    for n in seen:
        if n in POISON_REQUIRED_STEP:
            required.append(n)
        elif hoist_bound and n.startswith("hoist.") and n not in POISON_EXPECTED_UNREAD and recorded.get(n, True):
            required.append(n)
    missing = [n for n in required if n not in ok]
    present_kinds = {poison_class_key("hoist." + str(h)) for h in hoist_present}
    subsumed = (
        sorted(k for k in POISON_KNOWN_HOIST if hoist_bound and k not in present_kinds)
        if hoist_present or hoist_bound
        else []
    )
    unlisted = poison_unlisted(seen)
    return {"required": required, "missing": missing, "subsumed": subsumed, "unlisted": unlisted}


def poison_required(name: str, hoist_bound: bool) -> bool:
    if name in POISON_REQUIRED_STEP:
        return True
    return bool(hoist_bound and name.startswith("hoist.") and name not in POISON_EXPECTED_UNREAD)


def poison_unlisted(names) -> list:
    known = set(POISON_REQUIRED_STEP) | set(POISON_KNOWN_HOIST) | set(POISON_EXPECTED_UNREAD) | {"cond.c_l"}
    return [n for n in names if n not in known]


RING_SLOTS = 256
CHAIN_MIN_FRAC = 0.8  # Minimum ratio of new to original token count for reusing a graph's memory pool.
CHAIN_MAX_TOKENS = 1536  # Larger inputs always get a fresh pool.


class RotationRing:
    """Pinned host ring for async upload of per-step rotations.

    A slot is reused only after its previous copy completes.
    """

    def __init__(self, slots: int = 256):
        self.slots = int(slots)
        self.rings: Dict[tuple, dict] = {}

    def upload(self, rot_cpu: torch.Tensor, device) -> torch.Tensor:
        key = (rot_cpu.numel(), rot_cpu.dtype, torch.is_inference_mode_enabled())
        r = self.rings.get(key)
        if r is None:
            r = {
                "pin": torch.empty((self.slots, rot_cpu.numel()), dtype=rot_cpu.dtype, pin_memory=True),
                "ev": [None] * self.slots,
                "i": 0,
            }
            self.rings[key] = r
        i = r["i"]
        ev = r["ev"][i]
        if ev is not None and not ev.query():
            ev.synchronize()
            STATS["rot_ring_waits"] += 1
        slot = r["pin"][i]
        slot.copy_(rot_cpu.reshape(-1))
        dev = slot.to(device, non_blocking=True).reshape(rot_cpu.shape)
        e = torch.cuda.Event()
        e.record()
        r["ev"][i] = e
        r["i"] = (i + 1) % self.slots
        STATS["rot_uploads"] += 1
        return dev


_RING: Optional[RotationRing] = None


def rotation_to_device(rot_cpu: torch.Tensor, device, prep: PrepConfig) -> torch.Tensor:
    global _RING
    if prep.rot_async and torch.device(device).type == "cuda":
        if _RING is None:
            _RING = RotationRing(RING_SLOTS)
        return _RING.upload(rot_cpu, device)
    return rot_cpu.to(device)


def feature_shape_key(input_feature_dict) -> tuple:
    return tuple(
        sorted((k, tuple(v.shape), str(v.dtype)) for k, v in input_feature_dict.items() if isinstance(v, torch.Tensor))
    )


def same_index_values(ent: dict, input_feature_dict) -> bool:
    """Return True if all non-floating features equal the entry's static copies.

    Captured graphs may bake these values into their launches.
    """
    sifd = (ent.get("cond") or {}).get("input_feature_dict")
    if not isinstance(sifd, dict):
        return False
    for k, v in input_feature_dict.items():
        if not isinstance(v, torch.Tensor) or v.is_floating_point() or v.is_complex():
            continue
        sv = sifd.get(k)
        if not isinstance(sv, torch.Tensor) or sv.shape != v.shape or sv.dtype != v.dtype or not torch.equal(sv, v):
            return False
    return True


def release_statics(loop, key):
    """Free an entry's static buffers and return its CUDA graph."""
    ent = loop.entries.get(key)
    if not ent:
        return None
    g = ent.get("graph")
    for k in ("st", "cond", "bc", "dit_hoist"):
        if k in ent:
            ent[k] = None
    ent.pop("body", None)  # Drop the step closure too, since it also holds `st` and `cond`.
    STATS["statics_released"] += 1
    return g


def drop_padbias(loop, keep_n_atom: int) -> int:
    H = getattr(loop, "biascache", None)
    d = getattr(H, "_padbias", None)
    if not isinstance(d, dict) or not d:
        return 0
    drop = [k for k in list(d.keys()) if not (isinstance(k, tuple) and len(k) > 0 and k[0] == keep_n_atom)]
    for k in drop:
        d.pop(k, None)
    STATS["padbias_dropped"] += len(drop)
    return len(drop)


def prepare_capture(loop, n_tok: int, n_atom: int, n_sample: int):
    """Free the newest entry's buffers and decide whether to reuse its graph pool.

    Return (graph, limits) if reusing, else evict all entries and return (None, None). `limits` is
    the pool's maximum (n_tok, n_atom, n_sample). The caller keeps a returned graph alive until the
    new capture ends.
    """
    prev_key = loop.order[-1]
    prev = loop.entries.get(prev_key) or {}
    env = prev.get("prep_envelope")
    g = release_statics(loop, prev_key)
    drop_padbias(loop, n_atom)
    if (
        g is not None
        and env is not None
        and CHAIN_MIN_FRAC * env[0] <= n_tok <= env[0]
        and n_atom <= env[1]
        and n_sample <= env[2]
        and n_tok <= CHAIN_MAX_TOKENS
    ):
        STATS["pool_chained"] += 1
        return g, env
    g = None
    prev = None
    while loop.order:
        loop._evict_oldest()
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    STATS["pool_renewed"] += 1
    loop._prep_renewed = True
    return None, None


def envelope_after_capture(chained_env, n_tok: int, n_atom: int, n_sample: int):
    if chained_env is None:
        return (int(n_tok), int(n_atom), int(n_sample))
    return (max(int(n_tok), chained_env[0]), max(int(n_atom), chained_env[1]), max(int(n_sample), chained_env[2]))


def step_scalars(noise_schedule: torch.Tensor, gamma_pattern, gamma0: float):
    """Compute (t_hat, sqrt(t_hat^2 - c_last^2), dt) for all steps at once."""
    c_last = noise_schedule[:-1]
    c_next = noise_schedule[1:]
    fac = torch.tensor([(float(gamma0) if gp else 0) + 1 for gp in gamma_pattern], dtype=torch.float64).to(
        dtype=c_last.dtype, device=c_last.device
    )
    t_hat = c_last * fac
    dnl = torch.sqrt(t_hat**2 - c_last**2)
    dt = c_next - t_hat
    return [(t_hat[i], dnl[i], dt[i]) for i in range(t_hat.shape[0])]


def report() -> dict:
    return dict(STATS)
