# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run clash-counting functions without TF32.

With TF32, torch.cdist can report false clashes in long complexes.
"""

from __future__ import annotations

import functools

from . import autoload
from .precision.policy import _fp32_state


def without_tf32(count):
    @functools.wraps(count)
    def counted(*words, **named):
        import torch

        was, on, _ = _fp32_state(torch)
        if not on:
            return count(*words, **named)
        # In newer torch, set_float32_matmul_precision also changes CPU matmul precision.
        cpu = getattr(torch.backends.mkldnn, "matmul", None)
        cpu_was = cpu and cpu.fp32_precision
        torch.set_float32_matmul_precision("highest")
        try:
            return count(*words, **named)
        finally:
            torch.set_float32_matmul_precision(was)
            if cpu:
                cpu.fp32_precision = cpu_was

    return counted


def install(tag: str, *functions: str) -> None:
    for function in functions:
        autoload.patch_attr_at_import(*function.split(":"), without_tf32, tag=tag, name="clashes", optional=True)
