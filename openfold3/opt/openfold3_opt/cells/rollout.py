"""Run the diffusion denoiser step under 16-bit autocast.

The atom-attention encoder and decoder read or write coordinates, so they stay in fp32 (using
upstream's fp32 autocast idiom), as does the sampler's rotation, noise and update arithmetic.
"""

import atexit
import os
import sys

from opt_core import of3_users_code
from opt_core.of3_sampler import float16

PREFIX = "[openfold3-opt/rollout]"
ENV = "OPENFOLD3_OPT_ROLLOUT"
FP32_ISLANDS = ("atom_attn_enc", "atom_attn_dec")
GRAPHS_MODULE, GRAPHS_STEP = "of3_graphs", "GraphedStep"
MARK = "_openfold3_opt_rollout_bf16"
STATE = {
    "installed": False,
    "denoiser_calls": 0,
    "regions": 0,
    "islands": 0,
    "graphed_step": 0,
    "dtype": None,
    "wrapped": [],
}
_REGIONS = []
_ISLANDS = []


def _log(msg):
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


def requested(environ=None) -> bool:
    v = ((environ if environ is not None else os.environ).get(ENV) or "").strip()
    if not v:
        return False
    if v != "bf16":
        raise ValueError(f"{PREFIX} invalid {ENV} value {v!r}, expected bf16")
    return True


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=rollout_bf16 state={'on' if STATE['installed'] else 'off'} "
        f"denoiser_calls={STATE['denoiser_calls']} bf16_regions={STATE['regions']} fp32_islands={STATE['islands']} "
        f"graphed_step={STATE['graphed_step']} dtype={STATE['dtype']} hooks=class"
    )


def region_enter(torch, serve: bool = True) -> None:
    """Enter 16-bit autocast for one denoiser step call, if enabled."""
    if not serve or of3_users_code.FRACTIONAL:
        _REGIONS.append(None)
        return
    # Disable autocast's weight cache, which a CUDA graph can outlive.
    ctx = torch.autocast("cuda", dtype=float16.dtype(torch), cache_enabled=False)
    ctx.__enter__()
    _REGIONS.append(ctx)
    STATE["regions"] += 1
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        if STATE["regions"] == 1:
            _log(
                f"first 16-bit denoiser step (DiffusionModule.{' / .'.join(FP32_ISLANDS)} and the sampler's "
                "coordinate updates stay in fp32)"
            )


def region_leave() -> None:
    island_leave()  # After Ctrl-C or a time limit, PyTorch skips the hook that does this.
    if _REGIONS:
        ctx = _REGIONS.pop()
        if ctx is not None:
            ctx.__exit__(None, None, None)


def island_enter(torch, serve: bool = True) -> None:
    if not serve:
        _ISLANDS.append(None)
        return
    ctx = torch.autocast("cuda", dtype=torch.float32)
    ctx.__enter__()
    _ISLANDS.append(ctx)


def island_leave() -> None:
    if _ISLANDS:
        ctx = _ISLANDS.pop()
        if ctx is not None:
            ctx.__exit__(None, None, None)


def attach_islands(torch, denoiser, serving=lambda: True) -> int:
    """Register fp32 autocast hooks on `FP32_ISLANDS` submodules and return the number hooked."""
    if getattr(denoiser, MARK, False):
        return 0
    n = 0
    for name in FP32_ISLANDS:
        sub = getattr(denoiser, name)
        sub.register_forward_pre_hook(lambda m, a: island_enter(torch, bool(serving())))
        sub.register_forward_hook(lambda m, a, o: island_leave(), always_call=True)
        n += 1
    setattr(denoiser, MARK, True)
    STATE["islands"] += n
    return n


def wrap_graphed_step(torch, serving=lambda: True, modules=None) -> bool:
    """Wrap the CUDA-graphed step in 16-bit autocast, if `of3_graphs` is loaded.

    `of3t_paircache` refreshes its static buffers inside that step, so the refresh runs in 16 bits too.
    """
    mod = (modules if modules is not None else sys.modules).get(GRAPHS_MODULE)
    cls = getattr(mod, GRAPHS_STEP, None) if mod is not None else None
    if cls is None or getattr(cls, MARK, False):
        return False
    inner = cls.__call__

    def __call__(self, *a, **kw):
        region_enter(torch, bool(serving()))
        try:
            return inner(self, *a, **kw)
        finally:
            region_leave()

    cls.__call__ = __call__
    setattr(cls, MARK, True)
    STATE["graphed_step"] = 1
    return True


def wrap_classes(torch, SampleDiffusion, DiffusionModule, serving=lambda: True) -> list:
    done = []
    if not getattr(DiffusionModule.forward, MARK, False):
        inner_d = DiffusionModule.forward

        def forward(self, *a, **kw):  # noqa: E306
            STATE["denoiser_calls"] += 1
            attach_islands(torch, self, serving)
            region_enter(torch, bool(serving()))
            try:
                return inner_d(self, *a, **kw)
            finally:
                region_leave()

        setattr(forward, MARK, True)
        forward.__wrapped__ = inner_d
        DiffusionModule.forward = forward
        done.append("DiffusionModule.forward")
    if not getattr(SampleDiffusion.forward, MARK, False):
        inner_s = SampleDiffusion.forward

        def forward(self, *a, **kw):  # noqa: E306
            # Wrap the graphed step at call time, after import-time patches are applied.
            wrap_graphed_step(torch, serving)
            return inner_s(self, *a, **kw)

        setattr(forward, MARK, True)
        forward.__wrapped__ = inner_s
        SampleDiffusion.forward = forward
        done.append("SampleDiffusion.forward")
    return done


def install(environ=None) -> dict:
    if STATE["installed"] or not requested(environ):
        return STATE
    import torch
    from openfold3.core.model.structure.diffusion_module import DiffusionModule, SampleDiffusion
    from opt_core.of3_sampler import rotation

    rotation.install(torch, sys.modules["openfold3.core.model.structure.diffusion_module"])
    SampleDiffusion.forward = float16.sampling(torch, SampleDiffusion.forward, PREFIX)
    STATE["wrapped"] = wrap_classes(torch, SampleDiffusion, DiffusionModule)
    STATE["installed"] = True
    STATE["dtype"] = "float16" if float16.ALLOWED else "bfloat16"
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
