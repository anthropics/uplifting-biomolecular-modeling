# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Count language model start and end tokens when bucketing complexes of over 16 chains.

Upstream already reserves room for 32 such tokens, so only tokens beyond those are counted.
"""

from opt_core import autoload


def with_room(theirs):
    def _bucket_inputs(cls, inputs, length_buckets):
        buckets = {}
        for bucket, items in theirs.__func__(cls, inputs, length_buckets).items():
            for item in items:
                needed = sum(len(chain) + 2 for chain in item.chains) - 32
                if needed > bucket and max(map(len, item.chains)) == 1:
                    raise ValueError(
                        f"every chain of {item.name} has one residue. Give the chains as a list of "
                        "sequences, not as one string"
                    )
                offered = length_buckets if needed <= max([0] if length_buckets is None else length_buckets) else None
                buckets.setdefault(bucket if needed <= bucket else cls._get_length_bucket(needed, offered), []).append(
                    item
                )
        return buckets

    return classmethod(_bucket_inputs)


def install(tag: str) -> None:
    from .hooks.output_overlap import STOCK, edited

    if not edited(*STOCK):
        autoload.patch_attr_at_import(
            "atlasfold.runner_multimer", "MultimerFoldingRunner._bucket_inputs", with_room, tag=tag, name="many_chains"
        )
