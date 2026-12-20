"""Free cached graphs and buffers when GPU memory is tight.

Memory is released between the diffusion sampler and the confidence head, and again after the
model's forward, when the token count or free memory crosses a threshold. Outputs are unchanged.
"""

from __future__ import annotations

import atexit
import gc
import os
import sys
from typing import Any, Dict, Optional

PREFIX = "[opt_core/of3_sampler.post_release]"
ENV: Optional[str] = None  # Environment variable that enables the release, set by the kit.
ENV_NTOK: Optional[str] = None
ENV_MIN_FREE_GB: Optional[str] = None
VALUES = ("1",)
NTOK_DEFAULT = 2400
MIN_FREE_GB_DEFAULT = 16.0
M_DIFFUSION: Optional[str] = None
SAMPLER_CLASS = "SampleDiffusion"
M_MODEL: Optional[str] = None
MODEL_CLASS: Optional[str] = None
M_GRAPHS = "of3_graphs"
M_PAIRCACHE = "of3t_paircache"
CONFIGURABLE = (
    "PREFIX", "ENV", "ENV_NTOK", "ENV_MIN_FREE_GB", "M_DIFFUSION", "SAMPLER_CLASS", "M_MODEL", "MODEL_CLASS",
    "M_GRAPHS", "M_PAIRCACHE",
)
SD_PARAMS = (
    "batch", "si_input", "si_trunk", "zij_trunk", "noise_schedule", "no_rollout_samples", "use_conditioning",
    "chunk_size", "use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma",
    "use_high_precision_attention", "_mask_trans",
)


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "ntok": None,
    "min_free_gb": None,
    "pre_confidence": 0,
    "post_forward": 0,
    "kept": 0,
    "flushes": 0,
    "freed_mib": {},
    "dropped_mib": {},
    "fallback": {},
    "released_pending_flush": False,
    "total": None,
    "patched": [],
}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def _knob(environ, name, default, conv):
    raw = (environ.get(name) or "").strip() if name else ""
    if not raw:
        return default
    try:
        v = conv(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if v < 0:
        raise ValueError(f"{name}={raw!r} must be >= 0")
    return v


def serving() -> bool:
    return STATE["state"] == "on"


def _empty_cache(torch):
    """Flush the allocator cache, bypassing any patch on torch.cuda.empty_cache."""
    f = getattr(getattr(torch.cuda, "memory", None), "empty_cache", None)
    (f if callable(f) else torch.cuda.empty_cache)()


def _free_bytes(torch) -> int:
    """Return total minus reserved device memory, without a driver call."""
    if STATE["total"] is None:
        STATE["total"] = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return STATE["total"] - torch.cuda.memory_reserved()


def _n_tok(batch) -> Optional[int]:
    """Return the batch's token count, or None if it can't be read."""
    try:
        tm = batch.get("token_mask") if isinstance(batch, dict) else None
        if tm is None:
            _count(STATE["fallback"], "n_tok_unreadable:no_token_mask")
            return None
        return int(tm.shape[-1])
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        _count(STATE["fallback"], f"n_tok_unreadable:{type(e).__name__}")
        return None


def _gate(torch, n_tok) -> Optional[str]:
    """Return the reason to release memory now, or None to keep it cached."""
    if n_tok is not None and n_tok >= STATE["ntok"]:
        return f"n_tok_{n_tok}_ge_{STATE['ntok']}"
    free = _free_bytes(torch)
    if free < STATE["min_free_gb"] * 2**30:
        return "free_%.1fGB_lt_%.0fGB" % (free / 2**30, STATE["min_free_gb"])
    return None


def release(torch, why: str, point: str) -> None:
    """Release cached graphs, buffers and workspaces, recording the memory each one frees."""
    dev = torch.cuda.current_device()
    torch.cuda.synchronize(dev)
    free0 = torch.cuda.mem_get_info(dev)[0]
    last = free0
    alloc0 = torch.cuda.memory_allocated(dev)
    last_alloc = alloc0

    def measured(name, fn) -> bool:
        nonlocal last, last_alloc
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            from ..oom import is_oom

            if is_oom(e):
                raise
            _count(STATE["fallback"], f"{name}:release_error:{type(e).__name__}")
            _log(f"failed to release {name} ({type(e).__name__}: {e}), leaving it in memory")
            if os.environ.get("OF3_GRAPHS_STRICT") == "1":  # In strict mode, a partial release is an error.
                raise
            return False
        gc.collect()
        _empty_cache(torch)
        free = torch.cuda.mem_get_info(dev)[0]
        alloc = torch.cuda.memory_allocated(dev)
        _count(STATE["freed_mib"], name, int((free - last) / 2**20))
        last = free
        _count(STATE["dropped_mib"], name, int((last_alloc - alloc) / 2**20))
        last_alloc = alloc
        return True

    graphs_resident = False  # If the sampler graph stays resident, keep the buffers it reads.
    gm = sys.modules.get(M_GRAPHS)
    if gm is not None:
        fn = getattr(gm, "release", None)
        if not callable(fn):
            _count(STATE["fallback"], f"{M_GRAPHS}:no_release_api")
            graphs_resident = True
        elif not measured(M_GRAPHS, fn):
            graphs_resident = True
    pm = sys.modules.get(M_PAIRCACHE)
    if pm is not None:
        fn = getattr(pm, "release", None)
        if not callable(fn):
            _count(STATE["fallback"], f"{M_PAIRCACHE}:no_release_api")
        elif graphs_resident:
            _count(STATE["fallback"], f"{M_PAIRCACHE}:skipped:graphs_resident")
        else:
            measured(M_PAIRCACHE, fn)
    tg = sys.modules.get("opt_core.of3_trunk.trunk_graph")
    if tg is not None:
        # Trunk graphs are independent of the sampler graph, so release them even if it stays resident.
        measured("trunk_graph", tg.release)
    ah = sys.modules.get("opt_core.of3_trunk.apb_hoist")
    if ah is not None:
        if graphs_resident:
            _count(STATE["fallback"], "apb_hoist:skipped:graphs_resident")
        else:
            measured("apb_hoist", ah.release)
    clear_ws = getattr(getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None)
    if callable(clear_ws):
        measured("cublas_workspaces", clear_ws)
    else:
        _count(STATE["fallback"], "cublas_workspaces:no_api")
    measured("allocator_cache", lambda: None)  # Flush any remaining cached memory.
    STATE["released_pending_flush"] = True
    _count(STATE, point)
    _log(
        "released memory at %s (%s): free memory %.1f GB to %.1f GB, live tensors %.1f GB to %.1f GB, dropped MiB %s"
        % (point, why, free0 / 2**30, last / 2**30, alloc0 / 2**30, last_alloc / 2**30, dict(STATE["dropped_mib"]))
    )


def _make_sampler_forward(orig):
    import torch

    def forward(self, *a, **k):
        # After a release, flush memory the trunk left cached, which the sampler's side-stream warm-up cannot reuse.
        if serving() and STATE["released_pending_flush"]:
            STATE["released_pending_flush"] = False
            torch.cuda.synchronize()
            _empty_cache(torch)
            STATE["flushes"] += 1
        out = orig(self, *a, **k)
        if serving() and not self.training:
            args = dict(zip(SD_PARAMS, a))
            args.update(k)
            why = _gate(torch, _n_tok(args.get("batch")))
            if why:
                release(torch, why, "pre_confidence")
            else:
                STATE["kept"] += 1
        return out

    forward.__wrapped__ = orig
    forward._of3opt_post_release = True
    for att in dir(orig):  # Keep other optimizations' markers visible for their idempotence checks.
        if att.startswith("_of3") and not hasattr(forward, att):
            try:
                setattr(forward, att, getattr(orig, att))
            except Exception as e:  # noqa: BLE001
                from ..oom import is_oom

                if is_oom(e):
                    raise
                pass
    return forward


def _make_model_forward(orig):
    import torch

    def forward(self, batch, *a, **k):
        try:
            return orig(self, batch, *a, **k)
        finally:
            if serving() and not self.training and torch.cuda.is_available():
                why = _gate(torch, _n_tok(batch))
                if why:
                    release(torch, why, "post_forward")

    forward.__wrapped__ = orig
    forward._of3opt_post_release = True
    for att in dir(orig):
        if att.startswith("_of3") and not hasattr(forward, att):
            try:
                setattr(forward, att, getattr(orig, att))
            except Exception as e:  # noqa: BLE001
                from ..oom import is_oom

                if is_oom(e):
                    raise
                pass
    return forward


def census_line() -> str:
    freed = ",".join("%s:%d" % kv for kv in sorted(STATE["freed_mib"].items())) or "none"
    dropped = ",".join("%s:%d" % kv for kv in sorted(STATE["dropped_mib"].items())) or "none"
    return (
        f"{PREFIX} LEVER name=post_release state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" ntok={STATE['ntok']} min_free_gb={STATE['min_free_gb']} pre_confidence={STATE['pre_confidence']} "
        f"post_forward={STATE['post_forward']} kept={STATE['kept']} flushes={STATE['flushes']} freed_mib={freed} "
        f"dropped_mib={dropped} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'}"
    )


def install(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_DIFFUSION and M_MODEL and MODEL_CLASS):
        raise RuntimeError(
            f"{PREFIX} is not configured for a model: the kit adapter must call configure(M_DIFFUSION=, M_MODEL=, "
            "MODEL_CLASS=) before install"
        )
    STATE["ntok"] = _knob(environ, ENV_NTOK, NTOK_DEFAULT, int)
    STATE["min_free_gb"] = _knob(environ, ENV_MIN_FREE_GB, MIN_FREE_GB_DEFAULT, float)
    import importlib

    D = importlib.import_module(M_DIFFUSION)
    M = importlib.import_module(M_MODEL)
    S = getattr(D, SAMPLER_CLASS)
    C = getattr(M, MODEL_CLASS)
    if not getattr(S.forward, "_of3opt_post_release", False):
        S.forward = _make_sampler_forward(S.forward)
        STATE["patched"].append(f"{SAMPLER_CLASS}.forward")
    if not getattr(C.forward, "_of3opt_post_release", False):
        C.forward = _make_model_forward(C.forward)
        STATE["patched"].append(f"{MODEL_CLASS}.forward")
    STATE.update(installed=True, state="on")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: releases GPU memory after {SAMPLER_CLASS}.forward (pre_confidence) and {MODEL_CLASS}.forward "
            f"(post_forward) when n_tok >= {STATE['ntok']} or free memory < {STATE['min_free_gb']:g} GB. Releases "
            f"{M_GRAPHS}, {M_PAIRCACHE}, trunk_graph, apb_hoist, cuBLAS workspaces and the allocator cache"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
