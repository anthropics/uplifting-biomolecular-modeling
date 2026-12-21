# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect whether the projection weights could have changed since the last check.

They are too large to compare at every call. To write to a weight, code must either get it from its
module or already hold a reference to it or a view of it.
"""

import functools
import sys

import torch


class Parameters(dict):
    """Parameter dict that records when it is read."""

    was_read = True

    def __reduce__(self):
        return dict, (list(self.items()),)


def _noting(method):
    @functools.wraps(method)
    def noted(self, *args):
        self.was_read = True
        return method(self, *args)

    return noted


for _name in "__getitem__", "__iter__", "copy", "get", "items", "pop", "popitem", "setdefault", "values":
    setattr(Parameters, _name, _noting(getattr(dict, _name)))


class Untouched:
    def __init__(self, modules):
        for module in modules:
            module._parameters = Parameters(module._parameters)
        self.tables, self.fewest, self.was_held = [module._parameters for module in modules], None, True

    def since_last_asked(self) -> bool:
        untouched = not self.was_held and not any(table.was_read for table in self.tables)
        if not untouched and hasattr(torch._C, "_storage_Use_Count") and hasattr(torch.Tensor, "_use_count"):
            holders = []
            for table in self.tables:
                table.was_read, w = False, dict.get(table, "weight")
                holders += [sys.getrefcount(w), w._use_count(), torch._C._storage_Use_Count(w.untyped_storage()._cdata)]
            self.fewest = list(map(min, holders, self.fewest or holders))
            self.was_held = holders != self.fewest
        return untouched
