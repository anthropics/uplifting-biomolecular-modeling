# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Ensure that Protenix scales triangle attention logits for inputs of 16 tokens or fewer.

Upstream skips this scaling with some `triangle_attention` options.
"""

import functools
import sys

from . import autoload


def scaled(theirs, tag: str):
    say_once = functools.lru_cache(None)(
        lambda: print(
            f"[{tag}] NOTE at 16 tokens or fewer, results differ from the original code, which does not scale the "
            "triangle attention logits there",
            file=sys.stderr,
            flush=True,
        )
    )

    @functools.wraps(theirs)
    def forward(self, q_x, kv_x, biases=None, triangle_attention="torch", *words, **named):
        if q_x.shape[-2] <= 16 and triangle_attention not in ("torch", "triattention"):
            say_once()
            triangle_attention = "torch"
        return theirs(self, q_x, kv_x, biases, triangle_attention, *words, **named)

    return forward


def install(package: str, tag: str) -> None:
    autoload.patch_attr_at_import(
        f"{package}.model.triangular.layers",
        "Attention.forward",
        functools.partial(scaled, tag=tag),
        tag=tag,
        name="few_tokens",
        optional=True,
    )
