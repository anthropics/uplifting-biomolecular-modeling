# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Merge `templ_census` records across processes in upstream's multi-GPU mode."""

import contextlib
import functools

from . import templ_census


def gathering(end):
    @functools.wraps(end)
    def call(module):
        import torch.distributed as dist

        end(module)
        if module.trainer.world_size > 1:
            dist.all_gather_object(every := [None] * dist.get_world_size(), templ_census._FEATURISED)
            for item, rec in [pair for records in every for pair in records.items()]:
                templ_census._keep(item, rec)

    return call


def install(tag: str) -> None:
    from opt_core import autoload

    autoload.patch_attr_at_import(
        "openfold3.core.runners.model_runner", "ModelRunner.on_predict_end", gathering, tag=tag, name="templ_census"
    )


def install_in_stock() -> None:
    """Patch `ModelRunner.on_predict_end` directly, because mode `off` allows no import hook."""
    with contextlib.suppress(ModuleNotFoundError):
        from openfold3.core.runners.model_runner import ModelRunner

        ModelRunner.on_predict_end = gathering(ModelRunner.on_predict_end)
