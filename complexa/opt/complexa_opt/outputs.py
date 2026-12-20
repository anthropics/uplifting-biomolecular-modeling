"""Locate and count a Complexa run's PDB designs."""

from __future__ import annotations

import contextlib
import glob
import os
from typing import Dict, Iterable, List, Optional

CONFIG_NAME = "search_binder_local_pipeline"
INFERENCE_DIR = "inference"
DESIGN_GLOB = os.path.join("job_*", "*.pdb")


def run_root(out_dir: str, item: Optional[str], run_name: Optional[str]) -> str:
    """Return the root directory for a run's designs.

    Follows upstream's generate.py setup function.
    """
    name = CONFIG_NAME
    if item:
        name += f"_{item}"
        if run_name:
            name += f"_{run_name}"
    return os.path.join(out_dir, INFERENCE_DIR, name)


def results_csv(out_dir: str, job_id: int = 0) -> str:
    """Return the results CSV path.

    Upstream skips generation if the file exists.
    """
    return os.path.join(out_dir, INFERENCE_DIR, f"results_{CONFIG_NAME}_{int(job_id)}.csv")


def design_files(root: str) -> List[str]:
    return sorted(glob.glob(os.path.join(glob.escape(root), DESIGN_GLOB)))


def design_times(root: str) -> Dict[str, int]:
    """Return each design's modification time, to tell which ones a run replaces."""
    times = {}
    for path in design_files(root):
        with contextlib.suppress(OSError):  # Another program may have just moved it.
            times[path] = os.lstat(path).st_mtime_ns
    return times


def newest_root(out_dir: str, since: float) -> Optional[str]:
    """Return the newest run root modified since `since`, or None."""
    roots = [
        p
        for p in glob.glob(os.path.join(glob.escape(out_dir), INFERENCE_DIR, CONFIG_NAME + "*"))
        if os.path.isdir(p) and os.path.getmtime(p) >= since - 1.0
    ]
    return max(roots, key=os.path.getmtime) if roots else None


def census(
    out_dir: str,
    root: str,
    item: Optional[str],
    designs_expected: Optional[int],
    preexisting: Iterable[str] = (),
    root_source: str = "composed",
) -> Dict[str, object]:
    """Count new designs under a run root and report whether the run is complete."""
    before = set(preexisting)
    files = design_files(root)
    new = [f for f in files if f not in before]
    w = len(new)
    e = None if designs_expected is None else int(designs_expected)
    # Upstream's search may keep several candidates per design, so extra files still count as complete.
    ok = (w >= e and w > 0) if e is not None else (w > 0)
    key = item or "none"
    if ok:
        failed, incomplete = {}, None
    elif not os.path.isdir(root):
        failed, incomplete = {key: "run root missing"}, "run root missing"
    else:
        failed, incomplete = (
            {key: f"{w}/{e if e is not None else '?'} designs written"},
            f"designs {w}/{e if e is not None else 'unknown'}",
        )
    return {
        "item": item,
        "root": root,
        "root_source": root_source,
        "designs_expected": e,
        "designs_written": w,
        "designs_preexisting": len(files) - w,
        "files": [os.path.relpath(f, out_dir) for f in new],
        "items_complete": ok,
        "item_failed": failed,
        "incomplete": incomplete,
        "n_items": 1,
        "n_items_complete": int(ok),
    }
