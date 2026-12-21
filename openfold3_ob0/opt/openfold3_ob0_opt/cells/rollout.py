"""Run the diffusion denoiser step under 16-bit autocast, keeping coordinate math in fp32.

The atom-attention encoder and decoder stay under fp32 autocast, which is upstream's own rollout
idiom. Predictions with fewer than OPENFOLD3_OB0_OPT_ROLLOUT_MIN_TOKENS tokens use upstream's
fp32 rollout.
"""

import atexit
import os
import sys

from opt_core import of3_users_code
from opt_core.of3_sampler import float16

PREFIX = "[openfold3_ob0-opt/rollout]"
ENV = "OPENFOLD3_OB0_OPT_ROLLOUT"
ENV_MIN_TOKENS = "OPENFOLD3_OB0_OPT_ROLLOUT_MIN_TOKENS"
MIN_TOKENS_DEFAULT = 0
FP32_ISLANDS = ("atom_attn_enc", "atom_attn_dec")
GRAPHS_MODULE, GRAPHS_STEP = "of3_graphs", "GraphedStep"
STATE = {
    "installed": False, "calls": 0, "served": 0, "gated": 0, "unsized": 0, "denoiser_calls": 0,
    "regions": 0, "islands": 0, "graphed_step": 0, "dtype": None, "min_tokens": None, "n_tokens": None,
    "classes": None, "logged": set(),
}
_CTXS = []
_REGIONS = []
_ISLANDS = []


def _log(msg):
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


def _log_once(key, msg):
    if key not in STATE["logged"]:
        STATE["logged"].add(key)
        _log(msg)


def min_tokens(environ=None) -> int:
    v = ((environ if environ is not None else os.environ).get(ENV_MIN_TOKENS) or "").strip()
    if not v:
        return MIN_TOKENS_DEFAULT
    if not v.isdigit():
        raise ValueError(f"{PREFIX} {ENV_MIN_TOKENS}={v!r} is not a non-negative integer")
    return int(v)


def requested(environ=None) -> bool:
    v = ((environ if environ is not None else os.environ).get(ENV) or "").strip()
    min_tokens(environ)  # Reject a bad threshold even when the optimization is off.
    if not v:
        return False
    if v != "bf16":
        raise ValueError(f"{PREFIX} invalid {ENV} value {v!r}, expected bf16")
    return True


def fallbacks() -> dict:
    return {}


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=rollout_bf16 state={'on' if STATE['installed'] else 'off'} calls={STATE['calls']} "
        f"served={STATE['served']} gated={STATE['gated']} unsized={STATE['unsized']} "
        f"min_tokens={STATE['min_tokens']} bf16_regions={STATE['regions']} fp32_islands={STATE['islands']} "
        f"graphed_step={STATE['graphed_step']} dtype={STATE['dtype']}"
    )


def observe_model_call(args) -> None:
    """Record the padded token count of the model's input batch, or None."""
    n = None
    try:
        batch = args[0] if args else None
        if isinstance(batch, dict) and "token_mask" in batch:
            n = int(batch["token_mask"].shape[-1])
    except Exception:  # noqa: BLE001
        n = None
    STATE["n_tokens"] = n


def gate_decision():
    """Return whether the next sampler call uses 16 bits, and the reason."""
    n, m = STATE["n_tokens"], STATE["min_tokens"]
    if n is None:
        return True, "unsized"
    if n < m:
        return False, f"n_tokens={n} < {m}"
    return True, f"n_tokens={n} >= {m}"


def sampler_pre(torch=None):
    STATE["calls"] += 1
    serve, why = gate_decision()
    if not serve:
        STATE["gated"] += 1
        _CTXS.append(None)
        _log_once(
            "gated", f"rollout_bf16: {why} ({ENV_MIN_TOKENS}), using the original fp32 sampling for this prediction"
        )
        return
    if why == "unsized":
        STATE["unsized"] += 1
    STATE["served"] += 1
    _CTXS.append(why)
    if STATE["unsized"] and STATE["min_tokens"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log_once("served", f"first 16-bit sampler call ({why})")


def sampler_post():
    if _CTXS:
        _CTXS.pop()


def serving() -> bool:
    return bool(_CTXS) and _CTXS[-1] is not None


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


def keep_atom_inputs(torch, denoiser) -> None:
    """Protect two atom encoder inputs from rounding errors that affect bond lengths."""
    from .. import z_dtype

    def positions(layer, args, made):
        # Recompute the output without TF32, except where another hook or patch changed it.
        unchanged = made == torch.nn.functional.linear(args[0], layer.weight)
        return torch.where(unchanged, (args[0][..., None] * layer.weight.T).sum(-2, dtype=made.dtype), made)

    for name, layer in denoiser.named_modules():
        if name.endswith("noisy_position_embedder.layer_norm_s"):
            layer.register_forward_pre_hook(lambda layer, args: tuple(map(z_dtype.for_atoms, args)))
        elif name.endswith("noisy_position_embedder.linear_r") and isinstance(layer, torch.nn.Linear):
            layer.register_forward_hook(positions)


def attach_islands(torch, denoiser, serving=lambda: True) -> int:
    """Hook the denoiser's atom encoder and decoder to run under fp32 autocast.

    Returns the number of submodules newly hooked.
    """
    if getattr(denoiser, "_openfold3_ob0_opt_rollout_bf16", False):
        return 0
    n = 0
    for name in FP32_ISLANDS:
        sub = getattr(denoiser, name)
        sub.register_forward_pre_hook(lambda m, a: island_enter(torch, bool(serving())))
        sub.register_forward_hook(lambda m, a, o: island_leave(), always_call=True)
        n += 1
    keep_atom_inputs(torch, denoiser)
    denoiser._openfold3_ob0_opt_rollout_bf16 = True
    STATE["islands"] += n
    return n


def wrap_graphed_step(torch, serving=lambda: True, modules=None) -> bool:
    """Patch the CUDA-graphed denoiser step to run under 16-bit autocast."""
    mod = (modules if modules is not None else sys.modules).get(GRAPHS_MODULE)
    cls = getattr(mod, GRAPHS_STEP, None) if mod is not None else None
    if cls is None or getattr(cls, "_openfold3_ob0_opt_rollout_bf16", False):
        return False
    inner = cls.__call__

    def __call__(self, *a, **kw):
        region_enter(torch, bool(serving()))
        try:
            return inner(self, *a, **kw)
        finally:
            region_leave()

    cls.__call__ = __call__
    cls._openfold3_ob0_opt_rollout_bf16 = True
    STATE["graphed_step"] = 1
    return True


def install(environ=None) -> dict:
    if STATE["installed"] or not requested(environ):
        return STATE
    import torch
    from openfold3.core.model.structure.diffusion_module import DiffusionModule, SampleDiffusion
    from openfold3.projects.of3_all_atom.model import OpenFold3
    from opt_core.of3_sampler import rotation

    rotation.install(torch, sys.modules["openfold3.core.model.structure.diffusion_module"])
    STATE["min_tokens"] = min_tokens(environ)
    STATE["classes"] = (OpenFold3, SampleDiffusion, DiffusionModule)

    model_cls, sampler_cls, denoiser_cls = STATE["classes"]

    def _wrap(cls, pre, post, tag):
        inner = cls.forward
        if getattr(inner, "_openfold3_ob0_opt_rollout_wrap", None) == tag:
            return

        def forward(self, *args, **kwargs):
            pre(self, args)
            try:
                return inner(self, *args, **kwargs)
            finally:
                post(self)

        forward._openfold3_ob0_opt_rollout_wrap = tag
        forward.__wrapped__ = inner
        forward.__name__ = getattr(inner, "__name__", "forward")
        forward.__qualname__ = getattr(inner, "__qualname__", "forward")
        forward.__doc__ = inner.__doc__
        cls.forward = forward

    def model_pre(module, args):
        observe_model_call(args)

    def sampler_pre_(module, args):
        wrap_graphed_step(torch, serving)  # Wrap at the first sampler call, after all import-time patches.
        sampler_pre(torch)

    def denoiser_pre(module, args):
        STATE["denoiser_calls"] += 1
        attach_islands(torch, module, serving)
        region_enter(torch, serving())

    _wrap(model_cls, model_pre, lambda m: None, "model")
    sampler_cls.forward = float16.sampling(torch, sampler_cls.forward, PREFIX)
    _wrap(sampler_cls, sampler_pre_, lambda m: sampler_post(), "sampler")
    _wrap(denoiser_cls, denoiser_pre, lambda m: region_leave(), "denoiser")
    STATE["installed"] = True
    STATE["dtype"] = "float16" if float16.ALLOWED else "bfloat16"
    STATE["wrapped"] = [
        c.__module__ + "." + c.__qualname__ + ".forward" for c in (model_cls, sampler_cls, denoiser_cls)
    ]
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: predictions of at least {STATE['min_tokens']} tokens ({ENV_MIN_TOKENS}) run the denoiser "
            f"step under 16-bit autocast (including {GRAPHS_MODULE}.{GRAPHS_STEP} when graphed), and smaller ones use "
            f"the original fp32 sampling. DiffusionModule.{' / .'.join(FP32_ISLANDS)} and the sampler's coordinate "
            "updates stay in fp32, and attention cores keep use_high_precision"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
