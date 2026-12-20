# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
"""Adapt upstream's ProGen2 class to transformers 4.57.6."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import tempfile

from .stack import temporary_root

# Keep the order transformers uses, since it loads the first file that exists.
WEIGHTS_FILES = "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json"
CONFIG_FILE = "config.json"
FELL_BACK = "MODEL_OPT_FELL_BACK_TO_CPU"  # Set when mode exact continues as off.
UNUSED_SETTINGS = (
    "_from_model_config transformers_version bos_token_id pad_token_id use_cache do_sample temperature top_p "
    "max_length num_return_sequences"
).split()


def weight_files(folder) -> list:
    first = next((name for name in WEIGHTS_FILES if os.path.isfile(os.path.join(folder, name))), "pytorch_model.bin")
    if not first.endswith(".json"):
        return [first]
    with open(os.path.join(folder, first), encoding="utf-8") as fh:
        return [first, *sorted(set(json.load(fh)["weight_map"].values()))]


def saved_settings(folder) -> tuple:
    """Return settings where generation_config.json differs from config.json, as (used, ignored).

    Settings are ignored if the folder has a pytorch_model.bin, which may hold upstream's weights.
    """
    saved, config = (pathlib.Path(folder, name) for name in ("generation_config.json", CONFIG_FILE))
    with contextlib.suppress(OSError, ValueError, AttributeError):
        if saved.is_file():
            saved, config = json.loads(saved.read_bytes()), json.loads(config.read_bytes())
            added = {key: value for key, value in saved.items() if value not in (config.get(key), [config.get(key)])}
            if added.keys() - UNUSED_SETTINGS:
                return ({}, added) if os.path.lexists(os.path.join(folder, "pytorch_model.bin")) else (added, {})
    return {}, {}


def read_weights(folder) -> dict:
    import torch

    tensors = {}
    for name in weight_files(folder):
        if name.endswith(".bin"):
            tensors.update(torch.load(os.path.join(folder, name), map_location="cpu", weights_only=True, mmap=True))
        elif name.endswith(".safetensors"):
            from safetensors.torch import load_file

            tensors.update(load_file(os.path.join(folder, name)))
    return tensors


def _restore_stored_tensors(model, path: str) -> None:
    import torch

    tensors = read_weights(path)
    known = set(model.state_dict())
    # Drop unknown names only if all parameters are present, so misnamed weights still raise an error.
    if all(name in tensors for name, _ in model.named_parameters()):
        tensors = {name: stored for name, stored in tensors.items() if name in known}
    for name, stored in tensors.items():
        module_name, _, leaf = name.rpartition(".")
        module = model.get_submodule(module_name)
        loaded = getattr(module, leaf)
        if (loaded.dtype, loaded.stride()) == (stored.dtype, stored.stride()):
            continue
        if leaf in module._parameters:
            module._parameters[leaf] = torch.nn.Parameter(stored)
        else:
            module._buffers[leaf] = stored


def original_top_p(warper):
    """Return `warper`, or for top-p the filter of transformers 4.16.2, which breaks ties differently."""
    from transformers import TopPLogitsWarper

    from .watch import edited_library, is_stock

    if type(warper) is not TopPLogitsWarper or not is_stock(TopPLogitsWarper, "__call__") or edited_library():
        return warper

    class OriginalTopP(TopPLogitsWarper):
        def __call__(self, input_ids, scores):
            ranked, order = scores.sort(descending=True)
            drop = (ranked.softmax(dim=-1).cumsum(dim=-1) > self.top_p).roll(1, -1)
            drop[..., : self.min_tokens_to_keep] = False
            return scores.masked_fill(drop.scatter(1, order, drop), self.filter_value)

    return OriginalTopP(warper.top_p, warper.filter_value, warper.min_tokens_to_keep)


def install():
    """Replace upstream's ProGenForCausalLM with a subclass and return it.

    Call before importing `sample` or `likelihood`.
    """
    from models.progen import modeling_progen

    try:
        from transformers import GenerationMixin
    except ImportError as e:
        raise ImportError(
            "this kit needs a newer transformers. Build a new environment, as in README.md's Setup"
        ) from e

    stock_class = modeling_progen.ProGenForCausalLM
    if stock_class.__module__ == __name__:
        return stock_class

    class ProGenForCausalLM(stock_class, GenerationMixin):
        @classmethod
        def _supports_default_dynamic_cache(cls) -> bool:
            return False

        def _get_logits_processor(self, *args, **kwargs):
            processors = super()._get_logits_processor(*args, **kwargs)
            return type(processors)(map(original_top_p, processors))

        def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
            if not isinstance(past_key_values, (tuple, type(None))):
                raise TypeError(
                    f"generate() passed the key/value cache as {type(past_key_values).__name__}, not as tuples: "
                    "install the transformers version listed in environment/requirements.lock"
                )
            return super().prepare_inputs_for_generation(input_ids, past=past_key_values, **kwargs)

        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
            # Use a temporary directory to load only the weights and config.json.
            with tempfile.TemporaryDirectory(prefix="progen2-opt-ckpt-", dir=temporary_root()) as private:
                shards = [path.name for path in pathlib.Path(pretrained_model_name_or_path).glob("*-of-*")]
                for name in (weight_files(pretrained_model_name_or_path)[0], *shards, CONFIG_FILE):
                    os.symlink(
                        os.path.abspath(os.path.join(pretrained_model_name_or_path, name)), os.path.join(private, name)
                    )
                model = super().from_pretrained(private, *args, **kwargs)
            vars(model.generation_config).update(saved_settings(pretrained_model_name_or_path)[0])
            # Keep the checkpoint's dtypes and memory layouts under `low_cpu_mem_usage`, as transformers 4.16.2 did.
            if kwargs.get("low_cpu_mem_usage"):
                _restore_stored_tensors(model, pretrained_model_name_or_path)
            elif os.environ.get(FELL_BACK):
                stored = read_weights(pretrained_model_name_or_path).keys()
                if (unknown := stored - model.state_dict().keys()) and dict(model.named_parameters()).keys() - stored:
                    raise RuntimeError(f"the checkpoint's tensors do not match the model: it has {min(unknown)}")
            return model

    modeling_progen.ProGenForCausalLM = ProGenForCausalLM
    return ProGenForCausalLM
