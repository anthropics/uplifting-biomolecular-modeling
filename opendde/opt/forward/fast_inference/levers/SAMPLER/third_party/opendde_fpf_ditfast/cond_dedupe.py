"""Compute the diffusion conditioning once instead of once per sample.

When the noise level's sample dimension is expanded (stride 0), DiffusionConditioning runs on
t_hat[..., :1], and consumers broadcast its output over the samples.

Results may differ slightly from upstream.
"""

import os, torch
from ._plumbing import LeverRefused, diffusion_module, say, register_exit

NAME = "cond_dedupe"
REPORT = {
    "installed": False,
    "census": {"dedupe_calls": 0, "dedupe_calls_captured": 0, "stock_path_calls": 0, "rows_in": 0, "rows_computed": 0},
}
LATCH = {"expanded_seen": False}


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


COUNTS = REPORT["census"]


def install(model):
    dm = diffusion_module(model)
    cond = dm.diffusion_conditioning
    if "forward" in cond.__dict__ and getattr(cond.__dict__["forward"], "_fpf_lever", None) == NAME:
        return REPORT
    inner = cond.forward

    def forward(t_hat_noise_level, *a, **k):
        t = t_hat_noise_level
        c = REPORT["census"]
        if torch.is_tensor(t) and t.dim() >= 1 and t.shape[-1] > 1:
            if t.stride(-1) == 0:
                LATCH["expanded_seen"] = True
                c["dedupe_calls"] += 1
                c["rows_in"] += int(t.shape[-1])
                c["rows_computed"] += 1
                return inner(t[..., :1], *a, **k)
            # During CUDA graph capture the expanded noise level arrives as a contiguous copy, so
            # dedupe it too to match eager steps.
            if LATCH["expanded_seen"] and _capturing():
                c["dedupe_calls"] += 1
                c["dedupe_calls_captured"] += 1
                c["rows_in"] += int(t.shape[-1])
                c["rows_computed"] += 1
                return inner(t[..., :1], *a, **k)
        c["stock_path_calls"] += 1
        n = int(t.shape[-1]) if torch.is_tensor(t) and t.dim() >= 1 else 1
        c["rows_in"] += n
        c["rows_computed"] += n
        return inner(t, *a, **k)

    forward._fpf_lever = NAME
    cond.forward = forward
    REPORT.update(installed=True)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        say("CONDDEDUPE:on(guard=stride0|captured-after-stride0)")
    register_exit(
        NAME,
        lambda: dict(
            REPORT["census"], note="Python-level DiffusionConditioning calls (sampler graph replays are not counted)"
        ),
    )
    return REPORT
