"""Compute diffusion conditioning once when all samples share the same noise level.

If the sample dimension of `t_hat_noise_level` has stride 0, only the first sample is computed, and
`s` is returned with sample dimension 1 for consumers to broadcast. Results may not be bit-identical
to upstream.
"""

import os, torch
from ._plumbing import LeverRefused, diffusion_module, say, register_exit

NAME = "cond_dedupe"
REPORT = {"installed": False, "census": {"dedupe_calls": 0, "stock_path_calls": 0, "rows_in": 0, "rows_computed": 0}}


def install(model):
    dm = diffusion_module(model)
    cond = dm.diffusion_conditioning
    if "forward" in cond.__dict__ and getattr(cond.__dict__["forward"], "_fpf_lever", None) == NAME:
        return REPORT
    inner = cond.forward

    def forward(t_hat_noise_level, *a, **k):
        t = t_hat_noise_level
        c = REPORT["census"]
        if torch.is_tensor(t) and t.dim() >= 1 and t.shape[-1] > 1 and t.stride(-1) == 0:
            c["dedupe_calls"] += 1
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
        say("CONDDEDUPE:on(guard=stride0)")
    register_exit(
        NAME,
        lambda: dict(
            REPORT["census"],
            note=(
                "Python-level DiffusionConditioning calls (includes the sampler's record and capture steps, "
                "but not CUDA graph replays)"
            ),
        ),
    )
    return REPORT
