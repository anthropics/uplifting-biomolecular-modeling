"""Exact optimizations for the chunked inference paths of the Boltz-2 MSA module.

Above 384 tokens, Boltz runs PairWeightedAveraging, Transition and OuterProductMean in chunk loops,
as in boltz/model/modules/trunkv2.py MSAModule.forward. These patches hoist autocast's bf16 casts
out of the loops, cache the OuterProductMean mask count and avoid a reshape copy.

`ctorskip` skips truncated-normal initialization, which the checkpoint overwrites. It still draws
the same random numbers as scipy's truncnorm, which uses rv_generic's generic inverse-cdf path.

The boltz 2.2.1 source files must match the pinned hashes, since the bodies here are their verbatim
copies plus the hoists.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import weakref
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

SWITCH = "BOLTZ_WASTE"
LEVERS = ("chunkcast", "opmmask", "opmdiv", "ctorskip")
NAME = "W1.waste"
BOLTZ_VERSION = "2.2.1"
PINNED_SHA256 = {  # SHA-256 of the files in the boltz 2.2.1 wheel whose chunked bodies are copied below.
    "boltz/model/layers/transition.py": "cc50a51a6aa669455420549de16e29558d7b96f8a7d8da6f69930ab9e738cf37",
    "boltz/model/layers/pair_averaging.py": "5d7662a723a5c59bf8411e1493670851ef0ec3f5e9af8e5e102aac5a8b8d015b",
    "boltz/model/layers/outer_product_mean.py": "c7966c776a9f5b8075f2d75c59ec88cc0ea2ba38694b568167c64ede619a774c",
}
_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"applied": False, "levers": (), "state": {}, "orig": {}, "t_apply": None}
STATS: Dict[str, int] = {
    "transition_chunked_calls": 0,
    "transition_delegated_calls": 0,
    "transition_cast_hoisted": 0,
    "pwa_chunked_calls": 0,
    "pwa_delegated_calls": 0,
    "pwa_cast_hoisted": 0,
    "opm_chunked_calls": 0,
    "opm_delegated_calls": 0,
    "opm_cast_hoisted": 0,
    "opm_nummask_computed": 0,
    "opm_nummask_reused": 0,
    "opm_operand_cast_hoisted": 0,
    "opm_div_out": 0,
    "ctorskip_calls": 0,
    "ctorskip_elements": 0,
}


def _requested(environ=None) -> Tuple[str, ...]:
    env = os.environ if environ is None else environ
    words = [w.strip().lower() for w in env.get(SWITCH, "").split(",") if w.strip()]
    unknown = [w for w in words if w not in LEVERS]
    if unknown:
        raise RuntimeError(
            f"[boltz_waste_levers] {SWITCH}: unknown optimization(s) {unknown}. Supported: {list(LEVERS)}"
        )
    return tuple(w for w in LEVERS if w in words)


def _bf16_autocast() -> bool:
    try:
        # These calls need torch 2.4 or later.
        return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
    except TypeError:
        return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16


def _q(x: torch.Tensor) -> torch.Tensor:
    """Apply autocast's bf16 cast to an fp32 CUDA tensor, as in at::autocast::cached_cast."""
    return x.to(torch.bfloat16) if (x.dtype == torch.float32 and x.is_cuda) else x


def _check_pin() -> None:
    import importlib.metadata as im

    v = im.version("boltz")
    if v != BOLTZ_VERSION:
        raise RuntimeError(
            f"[boltz_waste_levers] boltz {v} is installed, but these optimizations require boltz {BOLTZ_VERSION}"
        )
    import boltz

    root = os.path.dirname(os.path.dirname(boltz.__file__))
    for rel, want in PINNED_SHA256.items():
        with open(os.path.join(root, rel), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        if got != want:
            raise RuntimeError(
                f"[boltz_waste_levers] checksum mismatch for {rel}: expected {want[:16]}, got {got[:16]}. The "
                "original Boltz-2 source has changed."
            )


def _make_transition_forward(prev):
    def forward(self, x, chunk_size: int = None):
        if chunk_size is None or self.training:
            STATS["transition_delegated_calls"] += 1
            return prev(self, x, chunk_size) if chunk_size is not None else prev(self, x)
        STATS["transition_chunked_calls"] += 1
        # Follows boltz 2.2.1's Transition.forward, chunked branch, verbatim except `xq` (the
        # autocast cast of x applied once).
        x = self.norm(x)
        if _bf16_autocast() and x.dtype == torch.float32:
            xq = _q(x)
            STATS["transition_cast_hoisted"] += 1
        else:
            xq = x
        for i in range(0, self.hidden, chunk_size):
            fc1_slice = self.fc1.weight[i : i + chunk_size, :]
            fc2_slice = self.fc2.weight[i : i + chunk_size, :]
            fc3_slice = self.fc3.weight[:, i : i + chunk_size]
            x_chunk = self.silu((xq @ fc1_slice.T)) * (xq @ fc2_slice.T)
            if i == 0:
                x_out = x_chunk @ fc3_slice.T
            else:
                x_out = x_out + x_chunk @ fc3_slice.T
        return x_out

    return forward


def _make_pwa_forward(prev):
    def forward(self, m, z, mask, chunk_heads: bool = False):
        if not (chunk_heads and not self.training):
            STATS["pwa_delegated_calls"] += 1
            return prev(self, m, z, mask, chunk_heads)
        STATS["pwa_chunked_calls"] += 1
        # This body follows upstream boltz 2.2.1 PairWeightedAveraging.forward, chunk_heads branch,
        # verbatim except mq/zq (the autocast casts applied once).
        # Compute layer norms
        m = self.norm_m(m)
        z = self.norm_z(z)
        if _bf16_autocast() and (m.dtype == torch.float32 or z.dtype == torch.float32):
            mq, zq = _q(m), _q(z)
            STATS["pwa_cast_hoisted"] += 1
        else:
            mq, zq = m, z
        # Compute heads sequentially
        sliced_weight_proj_m = self.proj_m.weight.view(self.num_heads, self.c_h, self.c_m)
        sliced_weight_proj_g = self.proj_g.weight.view(self.num_heads, self.c_h, self.c_m)
        sliced_weight_proj_z = self.proj_z.weight.view(self.num_heads, 1, self.c_z)
        sliced_weight_proj_o = self.proj_o.weight.view(self.c_m, self.num_heads, self.c_h).permute(1, 0, 2)
        for head_idx in range(self.num_heads):
            sliced_weight_proj_m_head = sliced_weight_proj_m[head_idx]
            sliced_weight_proj_g_head = sliced_weight_proj_g[head_idx]
            sliced_weight_proj_z_head = sliced_weight_proj_z[head_idx]
            sliced_weight_proj_o_head = sliced_weight_proj_o[head_idx]

            # Project input tensors
            v: torch.Tensor = mq @ sliced_weight_proj_m_head.T
            v = v.reshape(*v.shape[:3], 1, self.c_h)
            v = v.permute(0, 3, 1, 2, 4)

            # Compute weights
            b: torch.Tensor = zq @ sliced_weight_proj_z_head.T
            b = b.permute(0, 3, 1, 2)
            b = b + (1 - mask[:, None]) * -self.inf
            w = torch.softmax(b, dim=-1)

            # Compute gating
            g: torch.Tensor = mq @ sliced_weight_proj_g_head.T
            g = g.sigmoid()

            # Compute output
            o = torch.einsum("bhij,bhsjd->bhsid", w, v)
            o = o.permute(0, 2, 3, 1, 4)
            o = o.reshape(*o.shape[:3], 1 * self.c_h)
            o_chunks = g * o
            if head_idx == 0:
                o_out = o_chunks @ sliced_weight_proj_o_head.T
            else:
                o_out += o_chunks @ sliced_weight_proj_o_head.T
        return o_out

    return forward


_NUMMASK: Dict[int, Tuple[Any, int, torch.dtype, torch.Tensor]] = {}


def _ver(t: torch.Tensor) -> int:
    """Return the tensor's version counter, or -1 for inference-mode tensors.

    For inference-mode masks, the cache assumes boltz never modifies feats["msa_mask"] in place.
    """
    try:
        return t._version
    except RuntimeError:
        return -1


def _nummask_lookup(mask_in: torch.Tensor, dtype: torch.dtype):
    for k in [k for k, (r, _v, _d, _t) in _NUMMASK.items() if r() is None]:
        del _NUMMASK[k]
    e = _NUMMASK.get((id(mask_in), dtype))
    if e is not None and e[0]() is mask_in and e[1] == _ver(mask_in) and e[2] == dtype:
        return e[3]
    return None


def _nummask_store(mask_in: torch.Tensor, dtype: torch.dtype, num_mask: torch.Tensor) -> None:
    if len(_NUMMASK) > 8:
        _NUMMASK.clear()
    key = (id(mask_in), dtype)
    _NUMMASK[key] = (weakref.ref(mask_in, lambda _r, _k=key: _NUMMASK.pop(_k, None)), _ver(mask_in), dtype, num_mask)


def _make_opm_forward(prev, cast_hoist: bool, mask_cache: bool, div_out: bool = False):
    def forward(self, m, mask, chunk_size: int = None):
        if not (chunk_size is not None and not self.training):
            STATS["opm_delegated_calls"] += 1
            return prev(self, m, mask, chunk_size) if chunk_size is not None else prev(self, m, mask)
        STATS["opm_chunked_calls"] += 1
        mask_in = mask
        # This body follows upstream boltz 2.2.1 OuterProductMean.forward, chunked branch, verbatim
        # except mq (cast once) and the num_mask reuse, plus the changes marked below.
        # Expand mask
        mask = mask.unsqueeze(-1).to(m)

        # Compute projections
        m = self.norm(m)
        if cast_hoist and _bf16_autocast() and m.dtype == torch.float32:
            mq = _q(m)
            STATS["opm_cast_hoisted"] += 1
        else:
            mq = m
        a = self.proj_a(mq) * mask
        b = self.proj_b(mq) * mask

        # Compute pairwise mask
        num_mask = _nummask_lookup(mask_in, mask.dtype) if mask_cache else None
        if num_mask is None:
            for i in range(0, mask.shape[1], 64):
                if i == 0:
                    num_mask = (
                        mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
                    ).sum(1)
                else:
                    num_mask += (
                        mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
                    ).sum(1)
            num_mask = num_mask.clamp(min=1)
            if mask_cache:
                _nummask_store(mask_in, mask.dtype, num_mask)
                STATS["opm_nummask_computed"] += 1
        else:
            STATS["opm_nummask_reused"] += 1

        # Autocast would recast both einsum operands on every chunk, so cast them once.
        if cast_hoist and _bf16_autocast() and a.dtype == torch.float32 and b.dtype == torch.float32:
            a16 = _q(a)
            b16 = _q(b)
            STATS["opm_operand_cast_hoisted"] += 1
        else:
            a16, b16 = a, b
        # Compute squentially in chunks
        for i in range(0, self.c_hidden, chunk_size):
            a_chunk = a16[:, :, :, i : i + chunk_size]
            if a16 is not a:
                a_chunk = a_chunk.contiguous()  # Match the contiguous layout that autocast's per-chunk cast produces.
            sliced_weight_proj_o = self.proj_o.weight[
                :, i * self.c_hidden : (i + chunk_size) * self.c_hidden
            ]

            z = torch.einsum("bsic,bsjd->bijcd", a_chunk, b16)
            if div_out:
                # Write the quotient to a contiguous buffer so the reshape doesn't copy.
                zq = torch.empty(z.shape, dtype=torch.result_type(z, num_mask), device=z.device)
                torch.div(z, num_mask.unsqueeze(-1), out=zq)
                z = zq.reshape(*zq.shape[:3], -1)
                STATS["opm_div_out"] += 1
            else:
                z = z.reshape(*z.shape[:3], -1)
                z = z / num_mask

            # Project to output
            if i == 0:
                z_out = z.to(m) @ sliced_weight_proj_o.T
            else:
                z_out = z_out + z.to(m) @ sliced_weight_proj_o.T

        z_out = z_out + self.proj_o.bias  # add bias
        return z_out

    return forward


CTORSKIP_PINS = {
    "scipy_series": ("1.13",),
    # The only RNG draw in scipy.stats._distn_infrastructure.rv_generic._rvs.
    "rvs_stmt": "U = random_state.uniform(size=size)",
    # Unused. `_ctorskip_check` looks for differences from the vendored 2.2.1 source text below.
    "trunc_normal_init_sha256": None,
}
_TRUNC_NORMAL_INIT_SRC_221 = (
    'def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):\n'
    '    shape = weights.shape\n'
    '    f = _calculate_fan(shape, fan)\n'
    '    scale = scale / max(1, f)\n'
    '    a = -2\n'
    '    b = 2\n'
    '    std = math.sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)\n'
    '    size = _prod(shape)\n'
    '    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)\n'
    '    samples = np.reshape(samples, shape)\n'
    '    with torch.no_grad():\n'
    '        weights.copy_(torch.tensor(samples, device=weights.device))\n'
)


def _ctorskip_check() -> str:
    import inspect

    try:
        import scipy
        from scipy.stats import truncnorm
        from scipy.stats._distn_infrastructure import rv_generic
        import boltz.model.layers.initialize as INIT
    except Exception as e:  # noqa: BLE001
        return f"import:{type(e).__name__}"
    if not any(scipy.__version__.startswith(v) for v in CTORSKIP_PINS["scipy_series"]):
        return f"scipy_version:{scipy.__version__}"
    try:
        if CTORSKIP_PINS["rvs_stmt"] not in inspect.getsource(rv_generic._rvs):
            return "rv_generic._rvs:source_changed"
        if type(truncnorm)._rvs is not rv_generic._rvs:
            return "truncnorm._rvs:overridden"
        src = inspect.getsource(INIT.trunc_normal_init_)
    except Exception as e:  # noqa: BLE001
        return f"inspect:{type(e).__name__}"
    if src.strip() != _TRUNC_NORMAL_INIT_SRC_221.strip():
        return "trunc_normal_init_:source_changed"
    return ""


def _trunc_normal_init_rng_only(weights, scale=1.0, fan="fan_in"):
    """Draw the same random numbers as boltz.model.layers.initialize.trunc_normal_init_.

    This keeps numpy's global RNG state in sync with upstream. The weights are left untouched, since
    load_state_dict replaces them.
    """
    import boltz.model.layers.initialize as INIT

    shape = weights.shape
    INIT._calculate_fan(shape, fan)  # Raise upstream's ValueError for an invalid `fan` before drawing.
    size = INIT._prod(shape)
    np.random.mtrand._rand.uniform(size=size)
    STATS["ctorskip_calls"] += 1
    STATS["ctorskip_elements"] += int(size)


STOCK_MODULE = {
    "transition": "boltz.model.layers.transition",
    "pwa": "boltz.model.layers.pair_averaging",
    "opm": "boltz.model.layers.outer_product_mean",
}
# Modules whose patches fall back to upstream for chunked calls in the `exact` variant.
DELEGATING_MODULE = {"transition": {"boltz2_opt.transition"}, "pwa": set(), "opm": set()}


def _forward_origin(fn) -> str:
    return getattr(fn, "__module__", None) or "?"


def _transition_adapter_variant() -> str:
    try:
        import boltz2_opt.transition as T5

        v = (getattr(T5, "_STATE", {}) or {}).get("variant") or ""
        if v:
            return str(v).lower()
    except Exception:
        pass
    return os.environ.get("BOLTZ_TRANSITION", "").strip().lower()


def _skips(current: Dict[str, Any], environ=None) -> Dict[str, str]:
    env = os.environ if environ is None else environ
    out = {}
    for unit, fn in current.items():
        origin = _forward_origin(fn)
        if origin == STOCK_MODULE[unit]:
            continue
        if origin in DELEGATING_MODULE[unit]:
            if unit == "transition" and _transition_adapter_variant() == "fast":
                out[unit] = "transition_fast_serves_chunked (boltz2_opt.transition variant=fast)"
            continue
        out[unit] = f"foreign_forward:{origin}"
    mk = {w.strip().lower() for w in env.get("BOLTZ_MSA_KERNELS", "").split(",") if w.strip()}
    if env.get("BOLTZ_XL", "").strip():
        for u in ("transition", "pwa", "opm"):
            out.setdefault(u, "BOLTZ_XL is set (the memory optimization handles these modules)")
    if "transition" in mk:
        out.setdefault("transition", "BOLTZ_MSA_KERNELS=transition replaces the MSA transition")
    if "pwa" in mk:
        out.setdefault("pwa", "BOLTZ_MSA_KERNELS=pwa replaces PairWeightedAveraging")
    if "opm" in mk:
        out.setdefault("opm", "BOLTZ_MSA_KERNELS=opm replaces OuterProductMean")
    return out


def apply(environ=None) -> Tuple[str, ...]:
    """Apply the optimizations listed in BOLTZ_WASTE and return the requested names."""
    with _LOCK:
        if _STATE["applied"]:
            return _STATE["levers"]
        levers = _requested(environ)
        state = {lv: {"state": "off", "reason": "not in " + SWITCH} for lv in LEVERS}
        if not levers:
            _STATE.update(applied=True, levers=(), state=state, t_apply=time.time())
            return ()
        _check_pin()
        from boltz.model.layers import transition as TRN
        from boltz.model.layers import pair_averaging as PWA
        from boltz.model.layers import outer_product_mean as OPM

        current = {
            "transition": TRN.Transition.forward,
            "pwa": PWA.PairWeightedAveraging.forward,
            "opm": OPM.OuterProductMean.forward,
        }
        skips = _skips(current, environ)
        _STATE["over"] = {u: _forward_origin(f) for u, f in current.items()}
        O = _STATE["orig"]
        patched: List[str] = []
        cast = "chunkcast" in levers
        if cast:
            done, skipped = [], []
            if "transition" in skips:
                skipped.append("transition:" + skips["transition"])
            else:
                O["transition_fwd"] = TRN.Transition.forward
                TRN.Transition.forward = _make_transition_forward(O["transition_fwd"])
                done.append("Transition")
            if "pwa" in skips:
                skipped.append("pwa:" + skips["pwa"])
            else:
                O["pwa_fwd"] = PWA.PairWeightedAveraging.forward
                PWA.PairWeightedAveraging.forward = _make_pwa_forward(O["pwa_fwd"])
                done.append("PairWeightedAveraging")
            state["chunkcast"] = {
                "state": "on" if done else "skipped",
                "patched": done,
                "skipped": skipped,
                "reason": "; ".join(skipped) if (skipped and not done) else "",
            }
            patched += done
        opm_cast, opm_mask = cast and "opm" not in skips, ("opmmask" in levers) and "opm" not in skips
        opm_div = ("opmdiv" in levers) and "opm" not in skips
        if opm_cast or opm_mask or opm_div:
            O["opm_fwd"] = OPM.OuterProductMean.forward
            OPM.OuterProductMean.forward = _make_opm_forward(
                O["opm_fwd"], cast_hoist=opm_cast, mask_cache=opm_mask, div_out=opm_div
            )
            patched.append("OuterProductMean")
            if cast:
                state["chunkcast"]["patched"] = state["chunkcast"].get("patched", []) + ["OuterProductMean(proj casts)"]
        if "opmmask" in levers:
            state["opmmask"] = (
                {"state": "on", "reason": ""} if opm_mask else {"state": "skipped", "reason": skips.get("opm", "")}
            )
        if "opmdiv" in levers:
            state["opmdiv"] = (
                {"state": "on", "reason": ""} if opm_div else {"state": "skipped", "reason": skips.get("opm", "")}
            )
        elif cast and "opm" in skips:
            state["chunkcast"].setdefault("skipped", []).append("opm:" + skips["opm"])
        if "ctorskip" in levers:
            why = _ctorskip_check()
            if why:
                state["ctorskip"] = {"state": "skipped", "reason": why}
            else:
                import boltz.model.layers.initialize as INIT

                O["trunc_normal_init_"] = INIT.trunc_normal_init_
                INIT.trunc_normal_init_ = _trunc_normal_init_rng_only
                state["ctorskip"] = {"state": "on", "reason": ""}
                patched.append("initialize.trunc_normal_init_")
        _STATE.update(applied=True, levers=levers, state=state, t_apply=time.time(), patched=patched)
    if (os.environ if environ is None else environ).get("BOLTZ_WASTE_VERBOSE", "1") == "1":
        for ln in lever_lines():
            print(ln, flush=True)
    return levers


def remove() -> None:
    with _LOCK:
        if not _STATE["applied"]:
            return
        from boltz.model.layers import transition as TRN
        from boltz.model.layers import pair_averaging as PWA
        from boltz.model.layers import outer_product_mean as OPM

        O = _STATE["orig"]
        if "transition_fwd" in O:
            TRN.Transition.forward = O["transition_fwd"]
        if "pwa_fwd" in O:
            PWA.PairWeightedAveraging.forward = O["pwa_fwd"]
        if "trunc_normal_init_" in O:
            import boltz.model.layers.initialize as INIT

            INIT.trunc_normal_init_ = O["trunc_normal_init_"]
        if "opm_fwd" in O:
            OPM.OuterProductMean.forward = O["opm_fwd"]
        _NUMMASK.clear()
        _STATE.update(applied=False, levers=(), state={}, orig={})


def report() -> Dict[str, Any]:
    return {
        "name": NAME,
        "switch": SWITCH,
        "applied": _STATE["applied"],
        "levers": list(_STATE["levers"]),
        "state": dict(_STATE["state"]),
        "patched": list(_STATE.get("patched", [])),
        "over": dict(_STATE.get("over") or {}),
        "nummask_entries": len(_NUMMASK),
        "stats": dict(STATS),
        "torch": torch.__version__,
        "boltz": BOLTZ_VERSION,
    }


def lever_lines() -> List[str]:
    out = []
    for lv in LEVERS:
        st = _STATE["state"].get(lv, {"state": "off", "reason": "not applied"})
        extra = ""
        if st.get("patched"):
            extra += " patched=" + ",".join(st["patched"])
        if st.get("skipped"):
            extra += " skipped=" + "|".join(s.replace(" ", "_") for s in st["skipped"])
        over = _STATE.get("over") or {}
        if st.get("state") == "on" and lv == "ctorskip":
            extra += f" calls={STATS['ctorskip_calls']} elements={STATS['ctorskip_elements']}"
        elif st.get("state") == "on" and over:
            units = ("transition", "pwa", "opm") if lv == "chunkcast" else ("opm",)
            extra += " over=" + ",".join(f"{u}:{over.get(u, '?')}" for u in units)
        reason = st.get("reason") or ""
        out.append(
            f"[boltz2-opt] LEVER name=W1.{lv} state={st['state']} class=exact switch={SWITCH}"
            + (f" reason={reason.replace(' ', '_')}" if reason else "")
            + extra
        )
    return out


def verdict() -> Tuple[bool, str]:
    if not _STATE["applied"]:
        return True, "not-applied"
    st = _STATE["state"]
    problems = []
    if (
        st.get("chunkcast", {}).get("state") == "on"
        and (STATS["transition_cast_hoisted"] + STATS["pwa_cast_hoisted"] + STATS["opm_cast_hoisted"]) == 0
        and (STATS["transition_chunked_calls"] + STATS["pwa_chunked_calls"]) > 0
    ):
        problems.append("chunkcast:on-but-never-hoisted")
    if (
        st.get("opmmask", {}).get("state") == "on"
        and STATS["opm_chunked_calls"] > 1
        and STATS["opm_nummask_reused"] == 0
    ):
        problems.append("opmmask:on-but-never-reused")
    if st.get("opmdiv", {}).get("state") == "on" and STATS["opm_chunked_calls"] > 0 and STATS["opm_div_out"] == 0:
        problems.append("opmdiv:on-but-never-used")
    if st.get("ctorskip", {}).get("state") == "on" and STATS["ctorskip_calls"] == 0:
        problems.append("ctorskip:on-but-no-constructor-ran-after-apply")
    return (not problems), (",".join(problems) or "ok")
