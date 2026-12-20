"""Run many items in one process, recording a status row for each.

Rows can also be appended and fsynced to a JSON-lines journal.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Optional

STATUSES = ("ok", "failed", "not_run", "interrupted")


class Census:
    """Status rows for the items of one `run_items` call."""

    def __init__(self, name: str = "resident"):
        self.name = name
        self.rows = []

    @property
    def requested(self) -> int:
        return len(self.rows)

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r["status"] == status)

    @property
    def ok(self) -> int:
        return self.count("ok")

    @property
    def complete(self) -> bool:
        return self.requested > 0 and self.ok == self.requested

    def failures(self) -> list:
        return [
            (r["id"], r["status"] if r["status"] != "failed" else r["reason"]) for r in self.rows if r["status"] != "ok"
        ]

    def incomplete(self) -> Optional[str]:
        """Return a summary of items that are not ok, or None if all are ok."""
        if self.complete:
            return None
        if not self.rows:
            return "no inputs were processed"
        bad = self.failures()
        head = "; ".join(f"{i} ({why})" for i, why in bad[:5]) + (f"; … (+{len(bad) - 5})" if len(bad) > 5 else "")
        return f"{len(bad)} of {self.requested} inputs did not complete: {head}"

    def fields(self) -> dict:
        bad = [i for i, _ in self.failures()]
        return {f"{self.name}_items": f"{self.ok}/{self.requested}", f"{self.name}_failed": bad or None}

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "n_items": self.requested,
            "n_items_complete": self.ok,
            "items_complete": self.complete,
            "item_failed": [
                {"id": r["id"], "status": r["status"], "reason": r.get("reason")}
                for r in self.rows
                if r["status"] != "ok"
            ],
            "wall_s_total": round(sum(r.get("wall_s") or 0.0 for r in self.rows), 3),
        }


def _jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except (TypeError, ValueError):
        return repr(x)


def _append(journal: Optional[str], row: dict) -> None:
    if not journal:
        return
    with open(journal, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run_items(
    items: Iterable[Any],
    run_one: Callable[[Any], Any],
    *,
    item_id: Callable[[int, Any], str] = None,
    before_item: Optional[Callable[[int, Any], None]] = None,
    after_item: Optional[Callable[[int, Any, dict], None]] = None,
    journal: Optional[str] = None,
    stop_on_error: bool = False,
    name: str = "resident",
    clock: Callable[[], float] = time.perf_counter,
    stderr=None,
) -> Census:
    """Run each item in order and return the per-item statuses.

    `before_item` should reseed random number generators as a fresh process would.
    """
    err = stderr if stderr is not None else sys.stderr
    items = list(items)
    census = Census(name)

    def ident(i, item):
        if item_id is not None:
            return str(item_id(i, item))
        return str(item) if isinstance(item, (str, int)) else str(i)

    stopped_at = None
    for i, item in enumerate(items):
        row = {"i": i, "id": ident(i, item), "status": None, "reason": None, "wall_s": None, "t_end": None}
        if stopped_at is not None:
            row.update(status="not_run", reason=f"stop_on_error after input {stopped_at}")
            census.rows.append(row)
            _append(journal, row)
            continue
        t0 = clock()
        try:
            if before_item is not None:
                before_item(i, item)
            result = run_one(item)
        except (KeyboardInterrupt, SystemExit) as e:
            row.update(status="interrupted", reason=type(e).__name__, wall_s=round(clock() - t0, 3), t_end=time.time())
            census.rows.append(row)
            _append(journal, row)
            raise
        except Exception as e:
            traceback.print_exc(file=err)
            row.update(
                status="failed", reason=f"{type(e).__name__}: {e}", wall_s=round(clock() - t0, 3), t_end=time.time()
            )
            if stop_on_error:
                stopped_at = i
        else:
            row.update(status="ok", wall_s=round(clock() - t0, 3), t_end=time.time())
            if result is not None:
                row["result"] = _jsonable(result)
        if after_item is not None:  # A failure in `after_item` fails the item, so record the row afterward.
            try:
                after_item(i, item, row)
            except Exception as e:
                traceback.print_exc(file=err)
                if row["status"] == "ok":
                    row.update(status="failed", reason=f"after_item: {type(e).__name__}: {e}")
                    row.pop("result", None)
                    if stop_on_error:
                        stopped_at = i
        census.rows.append(row)
        _append(journal, row)
    return census


def read_journal(path: str) -> list:
    """Read journal rows in order, recording unparsable lines as `interrupted`."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append(
                    {
                        "i": None,
                        "id": f"line{n}",
                        "status": "interrupted",
                        "reason": "torn journal line",
                        "raw": line[:200],
                    }
                )
    return rows
