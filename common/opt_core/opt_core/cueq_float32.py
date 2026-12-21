# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Disable TF32 in no-grad float32 cuEquivariance triangle attention."""

import functools

from . import autoload
from .clashes import without_tf32

THEIRS = "cuequivariance_torch.primitives.triangle:triangle_attention"


def _in_float32(attention):
    import torch

    in_full = without_tf32(attention)

    @functools.wraps(attention)
    def call(q, *words, **named):
        return (in_full if q.dtype == torch.float32 and not torch.is_grad_enabled() else attention)(q, *words, **named)

    return call


def install(tag: str, function: str = THEIRS) -> None:
    """Patch triangle attention once its module is imported.

    `function` should be the "module:name" of the attribute that the model looks up on each call.
    """
    autoload.patch_attr_at_import(*function.split(":"), _in_float32, tag=tag, name="cueq_float32", optional=True)
