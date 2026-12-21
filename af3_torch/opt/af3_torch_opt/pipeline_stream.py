"""Run the steps of `pred` concurrently, coordinated through marker files.

A producer creates an empty marker after closing its files, and a consumer reads them only once the
marker exists. Uses only the standard library because both the JAX and torch environments import
this module.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from typing import Callable, Dict, List, Optional, Sequence

STREAM_LEVERS = ("prefetch", "write_behind", "feat_par")
FEAT_WORKERS = 2
SEEDS_MARK = "SEEDS "
BATCH_READY = "batch.ready"
RESULT_READY = "result.ready"
RESULT_FAILED = "result.failed"
ITEM_OK = "featurise.ok"
ITEM_FAILED = "featurise.failed"
STEP_DONE = "{step}.done"
MODEL_BUSY = "forward.busy"  # Symlink that breaks when the model process exits.
MOST_AHEAD = 16
_SAMPLE_DIR = re.compile(r"seed-\d+_sample-\d+")
POLL_S = 0.02


def arguments(argv: Optional[Sequence[str]] = None) -> Sequence[str]:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 1 and argv[0].startswith("@"):
        with open(argv[0][1:], encoding="utf-8") as f:
            return json.load(f)
    return argv


def joined(*values) -> str:
    return "=".join(re.sub("[%=]|^-", lambda found: f"%{ord(found[0]):X}", str(value)) for value in values)


def fields(argument: str) -> List[str]:
    return [urllib.parse.unquote(field) for field in argument.split("=")]


def exit_with_parent(poll_s: float = 1.0) -> None:
    """Exit this process when the parent process that launched it dies."""
    parent = os.getppid()

    def _watch():
        while True:
            time.sleep(poll_s)
            if os.getppid() != parent:
                os._exit(70)

    threading.Thread(target=_watch, name="af3t-parent-watch", daemon=True).start()


def touch(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8"):
        pass


def step_done_path(root: str, step: str) -> str:
    return os.path.join(root, STEP_DONE.format(step=step))


def item_dir_of(seed_file: str) -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(seed_file)))


def await_batch(batch_path: str, root: str, poll_s: float = POLL_S, clock=time.monotonic) -> dict:
    """Wait until the batch is ready, or report that it never will be."""
    seed_dir = os.path.dirname(os.path.abspath(batch_path))
    item_dir = os.path.dirname(seed_dir)
    ready = os.path.join(seed_dir, BATCH_READY)
    terminal = (
        (os.path.join(item_dir, ITEM_FAILED), "featurise_failed"),
        (os.path.join(item_dir, ITEM_OK), "seed_not_featurised"),
        (step_done_path(root, "featurise"), "featuriser_gone"),
    )
    t0, busy = clock(), os.path.join(root, MODEL_BUSY)
    while True:
        if os.path.exists(ready):
            with contextlib.suppress(OSError):
                os.symlink(f"/proc/{os.getpid()}/exe", busy)
            return {"ready": True, "wait_s": round(clock() - t0, 3)}
        for marker, reason in terminal:
            if os.path.exists(marker):
                # Recheck, as the batch may have become ready just before this marker appeared.
                if os.path.exists(ready):
                    return {"ready": True, "wait_s": round(clock() - t0, 3)}
                return {"ready": False, "wait_s": round(clock() - t0, 3), "reason": reason}
        with contextlib.suppress(FileNotFoundError):
            os.remove(busy)
        time.sleep(poll_s)


def await_room(item_dirs: Sequence[str]) -> None:
    """Pause the featurizer while it is `MOST_AHEAD` items ahead and the model is busy.

    This keeps a long input list from filling the disk.
    """
    latest, waits = item_dirs[-MOST_AHEAD:], lambda d: os.path.isdir(d) and not glob.glob("seed-*/result.*", root_dir=d)
    while (
        len(latest) == MOST_AHEAD
        and os.path.exists(os.path.join(os.path.dirname(latest[0]), MODEL_BUSY))
        and all(map(waits, latest))
    ):
        time.sleep(10 * POLL_S)


def seed_dirs_present(item_dir: str) -> List[str]:
    out = []
    if os.path.isdir(item_dir):
        for d in os.listdir(item_dir):
            if d.startswith("seed-") and d[5:].isdigit() and os.path.isfile(os.path.join(item_dir, d, "batch.pkl")):
                out.append((int(d[5:]), os.path.join(item_dir, d)))
    return [p for _, p in sorted(out)]


def left_sample_dirs(out_dir: str) -> List[str]:
    return sorted(
        d for d in os.listdir(out_dir) if _SAMPLE_DIR.fullmatch(d) and os.path.isdir(os.path.join(out_dir, d))
    )


def await_results(item_dir: str, root: str, poll_s: float = POLL_S, clock=time.monotonic) -> dict:
    """Wait for the item's per-seed results, or report that the item failed."""
    t0 = clock()
    failed, ok = os.path.join(item_dir, ITEM_FAILED), os.path.join(item_dir, ITEM_OK)
    feat_done, fwd_done = step_done_path(root, "featurise"), step_done_path(root, "forward")
    while True:
        if os.path.exists(failed):
            return {"state": "withdrawn", "reason": "featurise_failed", "wait_s": round(clock() - t0, 3), "early": 0}
        featurised = os.path.exists(ok) or os.path.exists(feat_done)
        model_gone = os.path.exists(fwd_done)
        if featurised or model_gone:
            dirs = seed_dirs_present(item_dir)
            have = [d for d in dirs if os.path.exists(os.path.join(d, RESULT_READY))]
            if dirs and len(have) == len(dirs) and featurised:
                return {
                    "state": "ready",
                    "wait_s": round(clock() - t0, 3),
                    "early": int(not model_gone),
                    "seeds": len(dirs),
                }
            if model_gone or all(os.path.exists(os.path.join(d, RESULT_FAILED)) for d in set(dirs) - set(have)):
                if have:
                    return {
                        "state": "ready",
                        "wait_s": round(clock() - t0, 3),
                        "early": int(not model_gone),
                        "seeds": len(dirs),
                    }
                return {"state": "withdrawn", "reason": "no_result", "wait_s": round(clock() - t0, 3), "early": 0}
        time.sleep(poll_s)


def merge_featurise_reports(reports: Sequence[dict], names: Sequence[str]) -> dict:
    reports = [r or {"items": []} for r in reports]
    rows = {row.get("name"): row for r in reports for row in (r.get("items") or [])}
    merged = dict(reports[0])
    merged["items"] = [rows[n] for n in names if n in rows] + [row for k, row in rows.items() if k not in names]
    merged["ok"] = (
        bool(merged["items"])
        and all(bool(row.get("ok")) for row in merged["items"])
        and all(r.get("ok", True) is not False or r.get("items") for r in reports)
    )
    merged["workers"] = len(reports)
    return merged


def merge_step_records(records: Sequence[dict]) -> dict:
    recs = [r for r in records if r]
    out = dict(recs[0])
    out["wall_s"] = max(float(r.get("wall_s") or 0.0) for r in recs)
    out["ok"] = all(bool(r.get("ok")) for r in recs)
    bad = [r for r in recs if r.get("rc")]
    if bad:
        out["rc"] = bad[0]["rc"]
        out.update({k: bad[0][k] for k in ("error", "reason") if k in bad[0]})
    out["workers"] = len(recs)
    out["logs"] = [r.get("log") for r in recs]
    return out


def seeds_line(table: Dict[str, Sequence[int]]) -> str:
    return SEEDS_MARK + json.dumps({k: [int(s) for s in v] for k, v in table.items()}, sort_keys=False)


def parse_seeds_line(text: str) -> Optional[Dict[str, List[int]]]:
    s = text.strip()
    if not s.startswith(SEEDS_MARK):
        return None
    try:
        d = json.loads(s[len(SEEDS_MARK) :])
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    return {str(k): [int(x) for x in (v or [])] for k, v in d.items()}


class Job:
    """Run one pipeline step in a background thread."""

    def __init__(
        self,
        step: str,
        root: str,
        run: Callable[..., dict],
        argv: Sequence[str],
        env: dict,
        log_path: str,
        on_line: Optional[Callable[[str], None]] = None,
        mark_done: bool = True,
    ):
        self.step, self.root = step, root
        self.seeds: Optional[Dict[str, List[int]]] = None
        self.announced, self.finished = threading.Event(), threading.Event()
        self.record: Optional[dict] = None
        self.error: Optional[BaseException] = None
        self.t0 = time.monotonic()
        self.t1: Optional[float] = None

        def _on_line(ln: str):
            tbl = parse_seeds_line(ln)
            if tbl is not None and self.seeds is None:
                self.seeds = tbl
                self.announced.set()
            if on_line is not None:
                on_line(ln)

        def _body():
            try:
                self.record = run(step, list(argv), env, log_path, on_line=_on_line)
            except BaseException as e:  # noqa: BLE001
                self.error = e
            finally:
                self.t1 = time.monotonic()
                if step == "forward":
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(root, MODEL_BUSY))
                try:
                    if mark_done:  # With several featurizer workers, the caller marks the step done after all exit.
                        touch(step_done_path(root, step))
                except OSError as e:  # Without the marker, later steps would wait forever, so fail the run.
                    self.error = e
                finally:
                    # Release waiters even if no SEEDS line was printed.
                    self.finished.set()
                    self.announced.set()

        self.thread = threading.Thread(target=_body, name=f"af3t-{step}", daemon=True)
        self.thread.start()

    def wait_announced(self) -> Optional[Dict[str, List[int]]]:
        self.announced.wait()
        return self.seeds

    def join(self) -> dict:
        self.thread.join()
        if self.error is not None:
            raise self.error
        return self.record

    @property
    def span(self):
        return self.t0, self.t1


def overlap_s(spans) -> float:
    spans = sorted((a, b) for a, b in spans if a is not None and b is not None)
    total = sum(b - a for a, b in spans)
    union, cur = 0.0, None
    for a, b in spans:
        if cur is None or a > cur[1]:
            if cur is not None:
                union += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur is not None:
        union += cur[1] - cur[0]
    return round(total - union, 3)
