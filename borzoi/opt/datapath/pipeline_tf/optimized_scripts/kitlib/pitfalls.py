# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about misleading score files and save partial scores under a new name on SIGTERM."""

import atexit
import os
import signal
import sys
import threading
import time

PAPER_TRACKS = (7611, 2608)  # Human and mouse track counts in the Borzoi paper.


def warn(message: str) -> None:
    print(f"[borzoi-opt] WARNING: {message}", file=sys.stderr, flush=True)


def rescue_at_sigterm(file) -> None:
    """On SIGTERM, rename the file so partial scores aren't mistaken for a finished run."""

    def rescue(number, frame):
        signal.signal(number, signal.SIG_IGN)  # Ignore repeated SIGTERMs, which more than one process may send.
        try:
            if file and os.path.samestat(ours, os.lstat(file.filename)):
                os.rename(file.filename, name := file.filename + time.strftime(".stopped-%Y%m%d-%H%M%S"))
                file.flush()
                open(file.filename, "x").close()
                warn(
                    f"terminated. {name} has the scores so far, and zeros after them. Run again from the "
                    "last variant that has scores"
                )
        finally:
            signal.signal(number, signal.SIG_DFL)
            signal.raise_signal(number)
            # As PID 1 in a container, the process survives SIGTERM's default action, so exit explicitly.
            os._exit(128 + number)

    ours = os.stat(file.filename)
    if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, rescue)


def rescue_gene_scores() -> None:
    """Apply `rescue_at_sigterm` to sed.h5 when it is opened with mode "w"."""
    import h5py

    original = h5py.File.__init__

    def __init__(self, name, mode="r", *args, **kwargs):
        original(self, name, mode, *args, **kwargs)
        if (
            mode == "w"
            and os.path.basename(self.filename) == "sed.h5"
            and threading.current_thread() is threading.main_thread()
        ):
            h5py.File.__init__ = original
            rescue_at_sigterm(self)

    h5py.File.__init__ = __init__


def check(options, seqnn_model, stats, known_stats, file) -> None:
    # Count tracks from the head's bias.
    # The model's output shape may not show the number of tracks.
    messages, tracks = [], seqnn_model.models[0].weights[-1].shape.num_elements()
    if unknown := [name for name in stats if name not in known_stats]:
        messages.append(
            f"--stats: this script doesn't compute {', '.join(map(repr, unknown))}, and saves zeros instead. Choose "
            f"from {','.join(known_stats)}"
        )
    if options.targets_file and not (options.no_untransform or options.untransform_old) and tracks in PAPER_TRACKS:
        messages.append(
            "this looks like a model from the Borzoi paper. If so, add -u. Without it, predictions are converted "
            "back to coverage with the wrong transform, which distorts the scores."
        )
    for message in messages:
        warn(message)
        atexit.register(warn, message)
    atexit.register(
        lambda: file
        and warn(
            f"{file.filename} is incomplete. Variants that were not scored are saved as 0, which does not mean they "
            "have no effect. Rerun them with a different output directory (-o)."
        )
    )
