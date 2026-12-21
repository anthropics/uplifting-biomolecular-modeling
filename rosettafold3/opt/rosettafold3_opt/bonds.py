# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Make `FeatureInitializer.process_token_bonds` input contiguous.

Some torch versions give wrong results for this layer on large transposed inputs.
"""

from __future__ import annotations

import sys
from typing import Callable

MODULE, CLASS, LAYER = "rf3.model.layers.pairformer_layers", "FeatureInitializer", "process_token_bonds"
WRAP_NAME = "__init___token_bonds_in_row_order"
STATE = {"layers": 0, "copied": 0}


def row_order(layer, args):
    if not args[0].is_contiguous():
        STATE["copied"] += 1
    return (args[0].contiguous(),) + args[1:]


def enable(module) -> None:
    cls = getattr(module, CLASS)
    orig = cls.__init__
    if orig.__name__ == WRAP_NAME:
        return

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        getattr(self, LAYER).register_forward_pre_hook(row_order)
        STATE["layers"] += 1

    __init__.__name__ = WRAP_NAME
    cls.__init__ = __init__


def arm(rep: dict, install_watch: Callable) -> None:
    """Patch `FeatureInitializer` now, or once its module is imported."""
    rep["bonds"] = STATE
    if MODULE in sys.modules:
        enable(sys.modules[MODULE])
    else:
        install_watch(MODULE, enable, rep)
