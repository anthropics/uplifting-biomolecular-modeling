"""Host-side optimizations for the graphed Protenix diffusion sampler.

Kernels, random numbers and the graph are unchanged. Vectorized step scalars use the same fp32
arithmetic as per-step ops, so outputs stay bit-identical under deterministic algorithms.
"""

from __future__ import annotations
import os
import re
import time
from typing import Dict, Optional
import torch

PARTS = ("rot_async", "keycheck", "warmup1", "poison_once", "pool_chain", "stepvec")


class PrepConfig:
    """Sampler optimizations enabled by PTX_SAMPLER_PREP and PTX_SAMPLER_REACH."""

    def __init__(self, on: bool, parts=PARTS, reach: bool = False):
        self.on = bool(on)
        self.parts = tuple(p for p in PARTS if p in parts) if self.on else ()
        for p in PARTS:
            setattr(self, p, self.on and p in self.parts)
        self.reach = bool(reach) and self.on

    @classmethod
    def from_env(cls, environ=None) -> "PrepConfig":
        env = os.environ if environ is None else environ
        return cls(env.get("PTX_SAMPLER_PREP", "0") == "1", reach=env.get("PTX_SAMPLER_REACH", "0") == "1")

    def describe(self) -> str:
        if not self.on:
            return "off"
        return "+".join(self.parts) if self.parts else "none"

    def describe_reach(self) -> str:
        return f"on(floor={REACH_FLOOR_TOKENS}; routes by fpf_clisampler.policy)" if self.reach else "off"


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
    "reach_graph": 0,
    "reach_hoist_eager": 0,
    "reach_stock": 0,
    "reach_released": 0,
}
POISON_MIN_RATIO = 10.0  # Minimum output change from corrupting a graph input, as a multiple of run-to-run noise.
POISON_MIN_ABS = 1.0
# Graph inputs that the captured diffusion step must read, checked by NaN poisoning.
# Random numbers and noise-schedule scalars.
POISON_REQUIRED_STEP = ("st.rot", "st.trans", "st.eps", "st.t_hat", "st.delta", "st.dt")
_WHY_COND = (
    "step-invariant conditioning that the DiT hoist caches during its recording pass, read directly only "
    "when the hoist is disabled"
)
_WHY_FEAT = "step-invariant input feature, read by the atom and pair encoders during the recording pass"
_WHY_INTERM = "intermediate value used to build the hoist's cache, not read by the captured step"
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
CHAIN_MIN_FRAC = 0.8  # Reuse a graph's memory pool only for inputs with at least 80% of its token count.
REACH_FLOOR_TOKENS = 1536  # With PTX_SAMPLER_REACH, `reach_admit` picks the code path above this token count.


class RotationRing:
    """Pinned ring buffer for copying rotation matrices to the GPU asynchronously.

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
    ent.pop("body", None)  # The body closure also holds `st` and `cond`.
    STATS["statics_released"] += 1
    return g


def drop_padbias(loop, keep_n_atom: int) -> int:
    """Drop cached padding biases for every atom count except `keep_n_atom`."""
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
    """Free memory before capturing a new graph.

    If the previous graph's memory pool can be reused, return that graph and the pool's input size
    limits, else (None, None). The caller must keep that graph alive until capture ends.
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
        and n_tok <= REACH_FLOOR_TOKENS
    ):  # Above `REACH_FLOOR_TOKENS` tokens, always capture into a fresh pool.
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
    """Compute (t_hat, sqrt(t_hat^2 - c_last^2), dt) for all steps at once.

    The fp32 arithmetic must exactly match upstream's per-step loop.
    """
    c_last = noise_schedule[:-1]
    c_next = noise_schedule[1:]
    fac = torch.tensor([(float(gamma0) if gp else 0) + 1 for gp in gamma_pattern], dtype=torch.float64).to(
        dtype=c_last.dtype, device=c_last.device
    )
    t_hat = c_last * fac
    dnl = torch.sqrt(t_hat**2 - c_last**2)
    dt = c_next - t_hat
    return [(t_hat[i], dnl[i], dt[i]) for i in range(t_hat.shape[0])]


def reach_policy():
    """Import the policy module that chooses the sampler's code path."""
    try:
        from fpf_clisampler import policy
    except ImportError as e:
        raise RuntimeError(
            f"sampler_reach requires fpf_clisampler.policy, which could not be imported: {e!r}"
        ) from None
    missing = [n for n in ("ROUTES", "admit", "note_measured", "release") if not hasattr(policy, n)]
    if missing:
        raise RuntimeError(
            f"sampler_reach: fpf_clisampler.policy is missing {missing} (expected admit, note_measured, release, "
            "run_hoist_eager and ROUTES)"
        )
    return policy


def reach_admit(loop, n_tok: int, n_atom: int, n_sample: int):
    """Choose the sampler code path for an input above `REACH_FLOOR_TOKENS` tokens."""
    pol = reach_policy()
    hoist = getattr(loop, "biascache", None) is not None
    cands = tuple(
        r for r in pol.ROUTES if r != "hoist_eager" or (hoist and callable(getattr(pol, "run_hoist_eager", None)))
    )
    free, total = torch.cuda.mem_get_info()
    adm = pol.admit(
        n_tok=int(n_tok),
        n_atom=int(n_atom),
        allocated_gib=torch.cuda.memory_allocated() / 2**30,
        trunk_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        total_gib=total / 2**30,
        candidates=cands,
        graph_cap=int(getattr(loop, "max_tokens", 0) or 0),
        hoist_bound=hoist,
        n_sample=int(n_sample),
    )
    route = str(getattr(adm, "route", "stock"))
    if route not in ("graph", "hoist_eager", "stock"):
        raise RuntimeError(f"sampler_reach: fpf_clisampler.policy selected an unknown code path {route!r}")
    STATS["reach_" + route] += 1
    return pol, adm


def reach_release(loop, pol) -> str:
    drop_padbias(loop, -1)
    out = str(pol.release(loop))
    loop._prep_chain = None
    STATS["reach_released"] += 1
    return out


def reach_finish(loop, pol, adm, n_tok: int, t0: float) -> None:
    """Free cached graphs and buffers after sampling, and log peak memory."""
    released = ""
    if loop.order or getattr(loop, "biascache", None) is not None:
        released = reach_release(loop, pol)
    pol.note_measured(
        adm,
        torch.cuda.max_memory_allocated() / 2**30,
        alloc_at_exit_gib=torch.cuda.memory_allocated() / 2**30,
        sampler_wall_s=time.time() - t0,
        released=released,
    )


def report() -> dict:
    return dict(STATS)
