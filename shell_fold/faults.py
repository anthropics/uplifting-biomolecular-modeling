# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Count and report non-fatal step failures."""

import os
import re
import traceback

import numpy as np
import torch

from . import notes

count = 0


def add(why):
    global count
    count += 1
    notes.say(f"A step failed ({why}), so the result may be worse than usual. Try another --seed.")


def check(*arrays):
    if not all(np.isfinite(x).all() for x in arrays):
        add("a model returned NaN or infinite values")


def spoils(error):
    """Return whether an error or its cause came from the GPU, and so may corrupt later results."""
    return error is not None and bool(
        re.search(r"(?i)(cuda|cudnn|cusolver)[ _]?(driver )?error|\[CUDA\]", str(error)) or spoils(error.__context__)
    )


def caught(error):
    """Print a step's error, then count it or exit."""
    notes.show("".join(traceback.format_exception(error)))
    if spoils(error):
        notes.show("Stopped after a GPU error, which could make the results wrong. Run the command again.")
        os._exit(1)
    add("out of GPU memory" if isinstance(error, torch.OutOfMemoryError) else type(error).__name__)
