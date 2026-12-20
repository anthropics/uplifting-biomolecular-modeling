# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Handle errors that interrupt the kit from outside."""

import signal
import traceback


def from_signal_handler(error) -> bool:
    """Return whether a signal handler, such as a script's time limit, raised this error."""
    handlers = [getattr(handler, "func", handler) for handler in map(signal.getsignal, signal.valid_signals())]
    codes = {getattr(handler, "__code__", None) for handler in handlers}
    return any(frame.f_code in codes for frame, _ in traceback.walk_tb(error.__traceback__))


def record(graph, call, **options):
    """Record call() in a CUDA graph. An interrupt must not leave the stream recording."""
    import torch

    try:
        graph.capture_begin(**options)
        out = call()
        graph.capture_end()
        return out
    finally:
        if torch.cuda.is_current_stream_capturing():
            graph.capture_end()
