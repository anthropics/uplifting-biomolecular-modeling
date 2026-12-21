# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Restart a multi-GPU run without fused triangle kernels if they fail before any prediction.

Switch all ranks together, since the kernels set the dtype of exchanged tensors.
"""

import contextlib
import os
import sys
import traceback
from pathlib import Path

from ... import lost
from ...oom import is_oom

WITHOUT_KERNELS = {"ROWPAIR_TRIATT_CORE": "torch", "ROWPAIR_TRIMUL_KERNELS": "torch"}
_KERNEL_FILES = ("kernels/", "attn/", "mem/rowpair/trimul_fused.py")


def note(error: Exception, folder: str) -> None:
    # A data loader worker's death can raise an error at any line.
    if not folder or is_oom(error) or any(words in str(error) for words in ("out of memory", "DataLoader worker")):
        return
    core = f"{Path(lost.__file__).resolve().parent}/"
    files = (os.path.realpath(frame.f_code.co_filename) for frame, _ in traceback.walk_tb(error.__traceback__))
    last = ["", *(file[len(core) :] for file in files if file.startswith(core))][-1]
    if last.startswith(_KERNEL_FILES) or any(f"{name}=torch" in str(error) for name in WITHOUT_KERNELS):
        with contextlib.suppress(OSError):
            Path(folder, f"{os.getpid()}.kernel_error").write_text(f"{type(error).__name__}: {error}", errors="replace")


def stamps(paths) -> list:
    found = (os.path.exists(path) and os.stat(path) for path in paths)
    return [x and (x.st_mtime_ns, x.st_ctime_ns, x.st_ino) for x in found]  # A replaced file can have the same mtime.


def wanted(tag: str, folder: str, predicted: bool) -> bool:
    """Return whether to restart without the kernels."""
    errors = sorted(Path(folder).glob("*.kernel_error"))
    if not errors or WITHOUT_KERNELS.items() <= os.environ.items():
        return False
    if predicted:  # Restarting would replace existing predictions.
        settings = " ".join(map("=".join, WITHOUT_KERNELS.items()))
        print(
            f"{tag} WARNING: one of the kit's kernels failed. Run the unfinished queries again with {settings}",
            file=sys.stderr,
        )
        return False
    lost.go_on(tag, "big", dict.fromkeys(("tp_triatt", "tp_trimul"), errors[0].read_text(errors="replace")))
    print(f"{tag} WARNING: Starting again without them, which repeats any MSA or template search.", file=sys.stderr)
    return True
