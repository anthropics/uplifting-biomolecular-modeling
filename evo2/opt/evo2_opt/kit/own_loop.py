# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Lets a user-written decode loop replay the decode step's CUDA graph.

Callers get copies of their states, since graph replays update states in place.
"""

import functools
import sys
import weakref

import torch

STATES = "fir_state_dict", "fir_inner_state_dict", "state_dict"


class ModelChanged(Exception):
    """Signal that a graph replay's result must be discarded."""


class OwnLoop:
    def __init__(self, guard):
        self.guard, self.model, self.runner = guard, guard.model, getattr(guard.model, "_evo2_gen_cudagraph", None)
        self.recorded_with = self.held = self.too_large = None
        for block in self.model.blocks:
            if hasattr(block, "filter"):
                block.filter.register_load_state_dict_post_hook(lambda *_: self.forget())
        generator = sys.modules["vortex.model.generation"].Generator
        generator.generate = self.around(generator.generate)

    def forget(self):
        """Drop the captured graph, since other calls may free or change the memory it reads."""
        if self.runner and self.held:
            self.runner._drop_graphs()
        if self.runner:
            self.runner.pending_mha = None
        self.recorded_with = self.held = None

    def _entries(self) -> list:
        return [entry for seg in self.runner.segs for entry in seg.entries] if self.runner else []

    @staticmethod
    def _tables(cache) -> list:
        return [getattr(params, name) for params in cache.values() for name in STATES if hasattr(params, name)]

    def is_recorded(self, x, cache) -> bool:
        mha = cache["mha"]
        if not (
            self.held
            and self.runner.mha_ref
            and self.runner.mha_ref() is mha
            and mha.seqlen_offset > 0
            and mha.lengths_per_sample is None
        ):
            return False
        return (
            self._layout(x, mha, [(d, k, t) for d in self._tables(cache) for k, t in d.items()]) == self.recorded_with
        )

    @staticmethod
    def _layout(x, mha, given) -> list:
        return [
            x.shape,
            x.dtype,
            x.device,
            mha.max_seqlen,
            mha.batch_size_offset,
            *((id(d), k, t.shape, t.dtype, t.device) for d, k, t in given),
            *((k, kv.data_ptr(), kv.shape, kv.stride()) for k, kv in mha.key_value_memory_dict.items()),
        ]

    def _hand_back(self):
        """Give the caller fresh copies of its states so later graph replays don't overwrite them."""
        for ctx in getattr(self.model, "_hyenafuse_ctx", {}).values():
            ctx.ss = ctx.si = ctx.ss_alt = ctx.si_alt = None
        if entries := [(d, k, t) for d, k, t in self._entries() if d.get(k) is t]:
            for (d, k, _), copy in zip(entries, torch._foreach_mul([t for _, _, t in entries], 1)):
                d[k] = copy

    def step(self, original, x, cache, *args, **kwargs):
        guard, runner, mha = self.guard, self.runner, cache["mha"]
        tables = self._tables(cache)
        given = [(d, k, t) for d in tables for k, t in d.items()]

        def reset():
            for d in tables:
                d.clear()
            for d, k, t in given:
                d[k] = t

        def has_graph():
            return runner and runner.mha_ref and runner.mha_ref() is mha

        def optimized():
            reset()
            layout = self.recorded_with if guard.replay and self.held else self._layout(x, mha, given)
            if has_graph() and layout == self.recorded_with:
                entries = self._entries()
                with torch.inference_mode():
                    torch._foreach_copy_([t for _, _, t in entries], [d[k] for d, k, _ in entries])
                for d, k, t in entries:
                    d[k] = t
            else:
                if has_graph():
                    # The caller replaced cache tensors, so don't capture a graph for this cache again.
                    if self.recorded_with and mha.seqlen_offset:
                        runner.refused_mha = weakref.ref(mha)
                    runner._drop_graphs()
                for d, k, t in given:
                    d[k] = t.clone()
            try:
                logits, _ = guard.checked(runner.forward if runner else original, x, cache, *args, **kwargs)
            finally:
                self._hand_back()
            # Clone inference tensors so the caller can edit its states in place.
            if not torch.is_inference_mode_enabled():
                for d in tables:
                    d.update({k: t.clone() for k, t in d.items() if t.is_inference()})
            if has_graph() and runner.record["captures"] != (self.held or [0])[0]:
                # Keep alive what the new graph reads.
                rotary = [(m._cos_cached, m._sin_cached) for m in guard.modules if hasattr(m, "_cos_cached")]
                self.recorded_with, self.held = layout, (runner.record["captures"], rotary)
            return (
                logits.clone() if logits.is_inference() and not torch.is_inference_mode_enabled() else logits
            ), cache

        def unoptimized():
            reset()
            given.clear()  # Drop our references so upstream can free each old state as it goes.
            guard.uncompared, self.too_large = False, weakref.ref(mha)
            return original(x, cache, *args, **kwargs)

        try:
            return guard.compared(lambda: guard.with_retry(optimized, unoptimized))
        except ModelChanged:
            reset()
            raise

    def around(self, original):
        """Wrap vortex's `Generator.generate` so a call with no user cache or callback is checked once."""
        guard, model = self.guard, self.model

        @functools.wraps(original)
        def generate(generator, *args, **kwargs):
            call = functools.partial(original, generator, *args, **kwargs)
            if (
                generator.model is model
                and not args
                and kwargs.get("inference_params_dict") is kwargs.get("token_callback") is None
            ):
                with guard.lock, torch.no_grad():
                    if (
                        model._evo2_kit_caller is None
                        and model.forward == guard.forward
                        and not guard.objection(model, cache={})
                    ):
                        self.forget()
                        try:
                            return guard.with_retry(lambda: guard.checked(call), call)
                        finally:
                            self._hand_back()
            return call()

        return generate
