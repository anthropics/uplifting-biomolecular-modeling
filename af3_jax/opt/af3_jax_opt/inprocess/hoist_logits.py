"""Reduce copying of the diffusion transformer's precomputed pair logits."""

import contextlib
import os
import re
import sys
from unittest import mock

ENV_SWITCH = "AF3_JAX_HOIST_LOGITS"
REBINDS = ("af3_flashpairformer.diffusion_hoist:HoistTransformer",)
INSTALL_AFTER_ADDON = True
STORE_DTYPE = "float32"  # bfloat16 halves the stored logits' memory but rounds them.
PAIR_BYTES = 3800  # Estimated GPU memory for a fold, per pair of tokens.
_STATE = {
    "installed": False,
    "dtype": None,
    "traced": {"precompute": 0, "step": 0},
    "skipped": "",
    "stock": {},
    "no_room": False,
}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") == "1"


def _store_dtype():
    import jax.numpy as jnp

    return {"bfloat16": jnp.bfloat16, "float32": jnp.float32}[STORE_DTYPE]


def _make_class(DHM):
    """Build a HoistTransformer subclass that looks up pair logits by block index."""
    import haiku as hk
    import jax
    import jax.numpy as jnp
    from alphafold3.model.components import haiku_modules as hm
    from alphafold3.model.network import diffusion_transformer as DT

    LS = DHM.LS
    Stock = DHM.HoistTransformer
    dt = _store_dtype()
    _STATE["dtype"] = jnp.dtype(dt).name

    class HoistTransformer(Stock):
        def __call__(self, act, mask, single_cond, pair_cond, mode="stock", pair_logits_pre=None):
            if mode == "precompute" and _STATE["no_room"]:
                return None
            of3 = getattr(self.global_config, "of3_weights", False)
            if mode == "stock" or not of3 or (mode == "step" and pair_logits_pre is None):
                return super().__call__(act, mask, single_cond, pair_cond, mode=mode, pair_logits_pre=pair_logits_pre)
            nsb = self.config.num_blocks // self.config.super_block_size
            sbs = self.config.super_block_size
            if mode == "precompute":

                def blk(c):
                    pair_act = hm.LayerNorm(name="pair_input_layer_norm", use_fast_variance=False, create_offset=False)(
                        pair_cond
                    )
                    lg = hm.Linear(self.config.attention.num_head, name="pair_logits_projection")(pair_act)
                    return c, jnp.transpose(lg, [2, 0, 1]).astype(dt)

                def sb(c):
                    return hk.experimental.layer_stack(sbs, with_per_layer_inputs=True, name=LS)(blk)(c)

                _, logits = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True, name=LS)(sb)(
                    jnp.zeros((), jnp.float32)
                )
                _STATE["traced"]["precompute"] += 1
                return logits  # [nsb, sbs, H, N, N]
            assert mode == "step"
            # [nsb * sbs, H, N, N] view of the stored logits.
            flat = jnp.reshape(pair_logits_pre, (nsb * sbs,) + tuple(pair_logits_pre.shape[2:]))

            def super_block(act, i):
                def block(act, j):
                    lg = jax.lax.dynamic_index_in_dim(flat, i * sbs + j, keepdims=False)
                    act += DT.self_attention(
                        act, mask, lg, self.config.attention, self.global_config, single_cond, name=self.name
                    )
                    act += DT.transition_block(
                        act, self.config.num_intermediate_factor, self.global_config, single_cond, name=self.name
                    )
                    return act, None

                act, _ = hk.experimental.layer_stack(sbs, with_per_layer_inputs=True, name=LS)(block)(
                    act, jnp.arange(sbs, dtype=jnp.int32)
                )
                return act, None

            act, _ = hk.experimental.layer_stack(nsb, with_per_layer_inputs=True, name=LS)(super_block)(
                act, jnp.arange(nsb, dtype=jnp.int32)
            )
            _STATE["traced"]["step"] += 1
            return act

    HoistTransformer.__module__ = Stock.__module__
    return HoistTransformer


def _checking_room(runner, tokens):
    """Raise early if a large fold won't fit, since JAX does not free a failed call's outputs."""
    import jax

    model, stats = runner._model, runner._device.memory_stats() or {}

    def fold(key, batch):
        # Skip the memory check when traced, as tokamax's autotuner traces this call.
        if hasattr(runner._jitted_apply, "lower") and not isinstance(key, jax.core.Tracer):
            need = runner._jitted_apply.lower(runner.model_params, key, batch).compile().memory_analysis()
            if (size := need.temp_size_in_bytes + need.output_size_in_bytes) > stats[
                "bytes_limit"
            ] - runner._device.memory_stats()["bytes_in_use"]:
                raise RuntimeError(f"RESOURCE_EXHAUSTED: Out of memory while trying to allocate {size / 2**30:.2f}GiB.")
        return model(key, batch)

    # Only JAX's default allocator has a hard memory limit to check against.
    large = "pool_bytes" in stats and 2**31 + PAIR_BYTES * tokens**2 > stats["bytes_limit"]
    return mock.patch.object(runner, "_model", fold) if large else contextlib.nullcontext()


UPSTREAM = []  # The launcher lists upstream's network code here, as (owner, name, value).


def _making_room(run):
    """Retry out-of-memory folds with some upstream layers and no hoisted logits to save memory."""
    from alphafold3.model.network import modules

    def stock(owner, name):
        return mock.patch.object(
            owner, name, next(cls for cls in reversed(getattr(owner, name).__mro__) if cls.__module__ == owner.__name__)
        )

    def run_inference(self, featurised_example, *args, **kwargs):
        try:
            with _checking_room(self, len(featurised_example["seq_mask"])):
                return run(self, featurised_example, *args, **kwargs)
        except Exception as error:
            if not _STATE["traced"]["step"] or not re.search("(?s)RESOURCE_EXHAUSTED.* to allocate", str(error)):
                raise
        print(
            "[af3-jax-opt] NOTE this fold ran out of GPU memory, so it will be tried again with slower code.",
            flush=True,
        )
        # Clear cached properties that hold the traced model so the retry retraces it.
        del self._model, self._jitted_apply
        try:
            with mock.patch.dict(_STATE, no_room=True), stock(modules.hm, "LayerNorm"), stock(
                modules, "TriangleMultiplication"
            ), stock(modules, "GridSelfAttention"), _checking_room(self, len(featurised_example["seq_mask"])):
                return run(self, featurised_example, *args, **kwargs)
        except Exception as error:
            if not UPSTREAM or not re.search("(?s)RESOURCE_EXHAUSTED.* to allocate", str(error)):
                raise
        print("[af3-jax-opt] WARNING: still out of GPU memory, so this fold runs the original code.", flush=True)
        del self._model, self._jitted_apply
        with contextlib.ExitStack() as restored:
            for original in UPSTREAM:
                restored.enter_context(mock.patch.object(*original))
            return run(self, featurised_example, *args, **kwargs)

    return run_inference


def _wrap_folds():
    from absl import app

    run = app.run

    def bound(*args, **kwargs):
        runner = sys.modules["__main__"].ModelRunner
        runner.run_inference = _making_room(runner.run_inference)
        return run(*args, **kwargs)

    app.run = bound


def install() -> bool:
    """Install the subclass, or return False if the hoist module is missing or disabled."""
    if _STATE["installed"]:
        return True
    DHM = sys.modules.get("af3_flashpairformer.diffusion_hoist")
    if DHM is None:
        try:
            from af3_flashpairformer import diffusion_hoist as DHM
        except Exception as e:  # noqa: BLE001
            _STATE["skipped"] = f"hoist_module_absent({type(e).__name__})"
            return False
    if not DHM._STOCK:
        _STATE["skipped"] = "hoist_off"
        return False
    _STATE["stock"] = {"cls": DHM.HoistTransformer, "module": DHM}
    DHM.HoistTransformer = _make_class(DHM)  # HoistDiffusionHead looks up this module global at trace time.
    _wrap_folds()
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        _STATE["stock"]["module"].HoistTransformer = _STATE["stock"]["cls"]
        _STATE["installed"] = False


def report() -> dict:
    return {
        "installed": _STATE["installed"],
        "dtype": _STATE["dtype"],
        "traced": dict(_STATE["traced"]),
        "skipped": _STATE["skipped"],
    }
