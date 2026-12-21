"""Run matmuls in AlphaFold 3's sampler transformers with float16 operands.

Float16 is used because bfloat16 rounding distorts bond lengths. Folds that overflow in float16 are
rerun in float32.
"""

import os
import sys

ENV_SWITCH = "AF3_JAX_SAMPLER_BF16"
REBINDS = (
    "alphafold3.model.network.diffusion_transformer:adaptive_layernorm",
    "alphafold3.model.network.diffusion_transformer:adaptive_zero_init",
    "alphafold3.model.network.diffusion_head:sample",
)
RECIPE = "16bit_operands(f32_stream,f32_ln_stats,f32_softmax,highest_pinned_f32)"
LARGEST_WEIGHT = 256
_STATE = {"installed": False, "unsafe": False, "depth": 0, "traced": 0, "passed": 0, "sites": {}, "stock": {}}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") in ("1", "check")


def _site(name) -> str:
    return "atom" if "atom" in str(name) else "token"


def _own_weights() -> bool:
    return os.environ.get("AF3_JAX_SAMPLER_BF16") == "check"


def _make(DT):
    """Build 16-bit versions of the diffusion transformer's conditioning layers.

    They follow upstream's adaptive_layernorm and adaptive_zero_init (diffusion_transformer.py),
    line for line.
    """
    import jax
    import jax.numpy as jnp

    hm = DT.hm
    LOW = jnp.float16
    stock_aln, stock_azi = DT.adaptive_layernorm, DT.adaptive_zero_init

    def adaptive_layernorm(x, single_cond, name):
        if _STATE["depth"] <= 0 or _STATE["unsafe"] or x.dtype != jnp.float32 or single_cond is None:
            _STATE["passed"] += 1
            return stock_aln(x, single_cond, name)
        _STATE["traced"] += 1
        _STATE["sites"][_site(name)] = _STATE["sites"].get(_site(name), 0) + 1
        x = hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=False, create_scale=False, create_offset=False)(x)
        single_cond = hm.LayerNorm(name=f"{name}single_cond_layer_norm", use_fast_variance=False, create_offset=False)(
            single_cond
        )
        single_cond = single_cond.astype(LOW)
        single_scale = hm.Linear(x.shape[-1], initializer="zeros", use_bias=True, name=f"{name}single_cond_scale")(
            single_cond
        )
        single_bias = hm.Linear(x.shape[-1], initializer="zeros", name=f"{name}single_cond_bias")(single_cond)
        x = jax.nn.sigmoid(single_scale.astype(jnp.float32)) * x + single_bias
        return x.astype(LOW)

    def adaptive_zero_init(x, num_channels, single_cond, global_config, name):
        if _STATE["depth"] <= 0 or single_cond is None or single_cond.dtype != jnp.float32 or x.dtype != LOW:
            _STATE["passed"] += 1
            return stock_azi(x, num_channels, single_cond, global_config, name)
        output = hm.Linear(num_channels, name=f"{name}transition2")(x)
        cond = hm.Linear(
            output.shape[-1], initializer="zeros", use_bias=True, bias_init=-2.0, name=f"{name}adaptive_zero_cond"
        )(single_cond)
        return jax.nn.sigmoid(cond) * output

    return adaptive_layernorm, adaptive_zero_init


class scope:
    """Context manager that enables the 16-bit casts while tracing the sampler."""

    def __enter__(self):
        _STATE["depth"] += 1
        return self

    def __exit__(self, *exc):
        _STATE["depth"] -= 1
        return False


def _scoped_sample(stock_sample):
    def sample(denoising_step, batch, key, config):
        with scope():
            return stock_sample(denoising_step=denoising_step, batch=batch, key=key, config=config)

    sample._sampler_bf16_scoped = True
    sample._sampler_bf16_scope = scope
    # Don't name this `__wrapped_stock__`, which big_levers.py uses to detect its own wrapper.
    sample._sampler_bf16_inner = stock_sample
    return sample


def largest_weight(params) -> float:
    import jax

    weights = [
        x
        for scope, leaves in params.items()
        if "diffusion_head" in scope and "transformer" in scope
        for x in leaves.values()
    ]
    return float(jax.jit(lambda weights: jax.numpy.stack([abs(x).max() for x in weights]).max())(weights))


def _guarded(run):
    import numpy as np

    unchecked = _own_weights()

    def run_inference(self, example, key):
        nonlocal unchecked
        result = run(self, example, key)
        if not _STATE["traced"] or _STATE["unsafe"]:
            return result
        if not np.isfinite(result["diffusion_samples"]["atom_positions"]).all():
            why = "a fold gave NaN or infinite coordinates in float16"
        elif unchecked and largest_weight(self.model_params) > LARGEST_WEIGHT:
            why = f"the sampler has a weight beyond {LARGEST_WEIGHT}, so float16 may be too coarse"
        else:
            if unchecked:
                print(
                    "[af3-jax-opt] NOTE the sampler uses float16, which was tested only with the default weights. "
                    "Compare a few results with mode exact.",
                    flush=True,
                )
            unchecked = False
            return result
        print(
            f"[af3-jax-opt] SAMPLER_BF16 NOTE {why}. This fold will be repeated, and the rest of the run samples in "
            "float32, which is slower.",
            flush=True,
        )
        _STATE["unsafe"] = True
        # Clear the cached model so the rerun retraces in float32.
        del result, self._model, self._jitted_apply
        return run(self, example, key)

    return run_inference


def install() -> bool:
    """Patch the diffusion transformer functions and wrap `diffusion_head.sample` in `scope`.

    Idempotent.
    """
    if _STATE["installed"]:
        return True
    from alphafold3.model.network import diffusion_transformer as DT
    from alphafold3.model.network import diffusion_head as DH

    _STATE["stock"] = {"aln": DT.adaptive_layernorm, "azi": DT.adaptive_zero_init, "sample": DH.sample}
    DT.adaptive_layernorm, DT.adaptive_zero_init = _make(DT)
    import haiku as hk
    from absl import app

    sample, run = DH.sample, app.run

    def cast_weights(get, weights, context):
        return get(weights.astype("float16") if context.original_dtype == "float16" else weights)

    def widen_gates(call, args, kwargs, context):  # A float16 sigmoid underflows to 0 below -11.
        out = call(*args, **kwargs)
        return (
            out.astype("float32")
            if context.method_name == "__call__" and context.module.name.endswith("gating_query") and _own_weights()
            else out
        )

    def casting(**how):
        with hk.custom_getter(cast_weights), hk.intercept_methods(widen_gates):
            return sample(**how)

    def guarding(main, *args, **kwargs):
        if runner := getattr(sys.modules.get("af3_jax_runner_script", sys.modules["__main__"]), "ModelRunner", None):
            runner.run_inference = _guarded(runner.run_inference)
        return run(main, *args, **kwargs)

    DH.sample, app.run = _scoped_sample(casting), guarding
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        from alphafold3.model.network import diffusion_transformer as DT
        from alphafold3.model.network import diffusion_head as DH

        DT.adaptive_layernorm, DT.adaptive_zero_init, DH.sample = (
            _STATE["stock"]["aln"],
            _STATE["stock"]["azi"],
            _STATE["stock"]["sample"],
        )
        _STATE["installed"] = False


def report() -> dict:
    return {
        "installed": _STATE["installed"],
        "traced": _STATE["traced"],
        "passed": _STATE["passed"],
        "sites": dict(_STATE["sites"]),
        "recipe": RECIPE,
    }
