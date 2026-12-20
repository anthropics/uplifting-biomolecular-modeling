"""Background CIF writers for `run_seq_des`, built on opt_core's `AsyncWriter`."""

import multiprocessing
import os
import sys
import threading
from typing import Any, Callable, List, Optional, Sequence, Tuple

from .env_words import choice_word, int_word

MODE_SWITCH, WORKERS_SWITCH = "CALIBY_X_BG_CIF", "CALIBY_X_CIF_WORKERS"
MODES = ("fork", "thread")
FAILURE_MARKER = f"[{MODE_SWITCH}]"
CHUNK_MIN = 8  # Minimum files per chunk, as smaller chunks cost more to hand off than to write.
STRATEGY = "F6.output_overlap"
STATE = {"mode": None, "workers": 0, "batches": 0, "chunks": 0, "files": 0, "failed": 0, "joined": False}
FORKING = threading.RLock()


def fork_in_turn() -> None:
    """Make threads fork one at a time. filelock refuses overlapping forks, and our workers fork often."""
    as_shipped = os.fork

    def fork() -> int:
        with FORKING:
            return as_shipped()

    os.fork = fork


def settings() -> Tuple[Optional[str], int]:
    """Return (mode, workers) from the environment, with mode None for synchronous writes.

    Mode is also None in a daemon process.
    """
    from .script_patches import gated

    mode = choice_word(MODE_SWITCH, MODES + ("0",), default="0")
    workers = int_word(WORKERS_SWITCH, default=0)
    gate = "no_workers" if multiprocessing.current_process().daemon else None
    return (None if mode == "0" or gated(MODE_SWITCH, gate) else mode), max(1, workers)


def chunks(items: Sequence[Any], workers: int) -> List[Sequence[Any]]:
    if not items:
        return []
    k = max(1, min(int(workers), len(items) // CHUNK_MIN))
    q, r = divmod(len(items), k)
    out, start = [], 0
    for i in range(k):
        size = q + (1 if i < r else 0)
        out.append(items[start : start + size])
        start += size
    return out


class Writers:
    def __init__(self, write: Callable[[Any], Any], mode: str, workers: int, tag: str = "caliby-opt") -> None:
        from opt_core.host.outputs import AsyncWriter

        self.mode, self.workers, self.tag, self.paths = mode, int(workers), tag, set()
        self.unavailable = False
        self.aw = AsyncWriter(write, workers=self.workers, max_pending=2 * self.workers, name="cif", mode=mode)
        STATE.update(mode=mode, workers=self.workers, joined=False)

    def lever_line(self) -> str:
        return self.aw.active_line(self.tag, STRATEGY)

    def submit_batch(self, items: Sequence[Any]) -> int:
        paths = {path for path, _ in items}
        if paths & self.paths:  # Drain first so a later write to the same path lands last.
            self.aw.drain()
        self.paths |= paths
        parts = chunks(items, self.workers)
        for part in parts:
            if self.unavailable or not self._hand_over(list(part)):
                self.aw.write(part)
        STATE["batches"] += 1
        STATE["chunks"] += len(parts)
        STATE["files"] += len(items)
        return len(parts)

    def _hand_over(self, part: List[Any]) -> bool:
        """Submit a chunk, returning False if workers can't start."""
        try:
            self.aw.submit(part)
        except (OSError, RuntimeError) as error:
            # Never fall back once a chunk has been submitted. A TimeoutError is the caller's
            # timeout, not a startup failure.
            if self.aw.tally()["submitted"] or isinstance(error, TimeoutError):
                raise
            from .script_patches import gated

            self.unavailable = gated(MODE_SWITCH, "no_workers")
        return not self.unavailable

    def join(self) -> None:
        """Wait for all writes, then report any failure on stderr and re-raise.

        Call before `run_seq_des` returns, so no CIF file is still being written.
        """
        try:
            self.aw.close()
        except RuntimeError:
            failed = int(self.aw.tally().get("failed", 0)) or 1
            STATE["failed"] = failed
            sys.stderr.write(
                f"{FAILURE_MARKER} {failed} background CIF write(s) failed ({self.mode} mode, {self.workers} "
                "worker(s)): the outputs of this run are incomplete\n"
            )
            sys.stderr.flush()
            raise
        finally:
            STATE["joined"] = True


def _has_custom_writer(*writers) -> bool:
    from atomworks.io.utils.io_utils import _to_cif_or_bcif, pdbx, to_cif_buffer
    from .script_patches import gated, is_shipped

    return gated(
        MODE_SWITCH,
        None
        if all(map(is_shipped, (*writers, to_cif_buffer, _to_cif_or_bcif, pdbx.set_structure, pdbx.CIFFile.write)))
        else "own_writer",
    )


def from_env(
    write: Callable[[Any], Any], tag: str = "caliby-opt", to_text: Optional[Callable] = None
) -> Optional[Writers]:
    mode, workers = settings()
    if mode is None or to_text and _has_custom_writer(write, to_text):
        STATE.update(mode="0", workers=0)
        return None
    writers = Writers(write, mode, workers, tag)
    from . import report, script_patches

    script_patches.warn_of_patches("atomworks.io.utils", "biotite.file", "biotite.structure.io.pdbx")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        report.say(writers.lever_line())
    return writers


def census_word() -> str:
    if STATE["mode"] is None:
        return "unused"
    if STATE["mode"] == "0":
        return "sync"
    word = f"{STATE['mode']}:{STATE['workers']}w/{STATE['chunks']}chunks/{STATE['files']}files"
    if STATE["failed"]:
        word += f",failed:{STATE['failed']}"
    return word
