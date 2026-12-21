# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run the sampler's bfloat16 matmuls in float16, rerunning one GPU's non-finite results in bfloat16.

float16 is used because bfloat16 moves bond lengths further from ideal than upstream does.
"""

import contextlib
import functools
import sys
import types

STATS = {"reruns": 0}
# Checksums of ESMFold2 and ESMFold2-Fast structure-head weights known not to overflow float16.
PINNED_SUMS = (-6529197385906253, -6395927539556658)


def install(model, chosen: dict, can_rerun: bool = False) -> None:
    tokens = getattr(getattr(getattr(model, "structure_head", None), "diffusion_module", None), "_dit", None)
    tables = [("af", getattr(sys.modules.get("ef2_atom"), "_CFG", {}))]
    tables += [("dit", tokens.cfg), ("dit", sys.modules["ef2_dit"]._CFG)] if tokens else []
    settings = [
        (table, key)
        for lever, table in tables
        for key in ("gemm", "cond", "attn_precision")
        if table.get(key) == "bf16" and not any(name.startswith(f"{lever}.") for name in chosen)
    ]
    if not settings:
        return
    import torch
    from opt_core.gates import keep_float32_sums

    pinned = (
        int(sum(w.detach().float().view(torch.int32).sum() for w in model.structure_head.parameters())) in PINNED_SUMS
    )
    # Other weights may overflow, so they get float16 only where every fold can be rerun, and only until one is.
    usual = "fp16" if pinned or can_rerun else "bf16"
    if usual == "fp16":
        keep_float32_sums()
    if tokens:
        tokens.cfg.update(show_overflow=not pinned)

    def choose(precision: str) -> None:
        for table, key in settings:
            table[key] = precision

    def switch(precision: str) -> None:
        choose(precision)
        sys.modules["ef2_opt"].drop_graphs_before_a_configure()

    own_forward = vars(model).get("forward")

    @functools.wraps(type(model).forward)
    def forward(self, *args, **kwargs):
        nonlocal usual
        run = own_forward or types.MethodType(type(self).forward, self)
        choose(usual)  # Reset precision each call, since some settings are process-wide.
        if usual == "bf16":
            return run(*args, **kwargs)
        host_draws, device_draws = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
        with contextlib.suppress(torch.linalg.LinAlgError):  # Upstream raises this on NaN.
            output = run(*args, **kwargs)
            coords = output.get("sample_atom_coords") if isinstance(output, dict) else None
            if not torch.is_tensor(coords) or coords.isfinite().all():
                return output
            del output
        STATS["reruns"] += 1
        print(
            "[esmfold2-opt] WARNING: the sampler gave NaN or infinity in float16, so this input is "
            "predicted again in bfloat16",
            file=sys.stderr,
            flush=True,
        )
        try:
            switch("bf16")
            torch.set_rng_state(host_draws)
            torch.cuda.set_rng_state(device_draws, self.device)
            return run(*args, **kwargs)
        finally:
            switch(usual := "fp16" if pinned else "bf16")

    choose(usual)
    model.forward = types.MethodType(forward, model)
