# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Handle prompts too short to fill the short filters' states in cached generation."""

import functools
import sys

import torch.nn.functional as F


@functools.lru_cache(maxsize=None)
def say_once(text):
    print(f"[evo2-kit] {text}", file=sys.stderr, flush=True)


def after_prefill(model, cache):
    """Zero-pad short filter states in `fast` mode."""
    outer = [(getattr(params, "fir_state_dict", {}), model.config.short_filter_length) for params in cache.values()]
    for states, taps in *outer, (getattr(cache.get("hcs"), "fir_inner_state_dict", {}), model.config.hcs_filter_length):
        for layer, state in states.items():
            if not isinstance(layer, int) or (missing := taps - 1 - state.shape[-1]) <= 0:
                continue
            if not getattr(model, "_evo2_gen_fast", False):
                return say_once(
                    "WARNING: With a prompt of fewer than six bases, the original's cached generation does not "
                    "follow the model's probabilities, and this call gives the same results. Use a longer prompt, or "
                    "fast mode."
                )
            states[layer] = F.pad(state, (missing, 0))
