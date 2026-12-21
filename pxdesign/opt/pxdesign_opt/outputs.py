"""Count the design CIFs that upstream writes under an output directory.

The layout follows pxdesign/runner/dumper.py:82-104,120,141. Upstream skips any (task, seed) pair
whose directory contains `SUCCESS_FILE`, as in runner/inference.py:174-176 and dumper.py:125-128.
"""

import glob
import json
import os
from typing import List, Optional

SUCCESS_FILE = "SUCCESS_FILE"
PREDICTIONS_DIR = "predictions"
MANIFEST_NAME = "opt_manifest.json"
STOCK_PROOF_NAME = "stock_env_proof.json"
YAML_SUFFIXES = (".yaml",)  # Input extensions that upstream converts, as in utils/inputs.py:165-176.


def design_files(out_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(glob.escape(out_dir), "*", "seed_*", PREDICTIONS_DIR, "*.cif")))


def success_files(out_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(glob.escape(out_dir), "*", "seed_*", SUCCESS_FILE)))


def pair_key(task: str, seed) -> str:
    return f"{task}/seed_{int(seed)}"


def _key_of(path: str, out_dir: str) -> str:
    rel = os.path.relpath(path, out_dir).split(os.sep)
    return "/".join(rel[:2])


def dumped_pairs(out_dir: str) -> List[str]:
    """Return the `<task>/seed_<s>` keys under `out_dir` that upstream will skip as complete.

    Follows dumper.check_completion.
    """
    return sorted(_key_of(p, out_dir) for p in success_files(out_dir))


def read_tasks(path: str) -> list:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def is_yaml(path: Optional[str]) -> bool:
    return bool(path) and os.path.splitext(str(path))[1].lower() in YAML_SUFFIXES


def task_names(path: Optional[str], out_dir: Optional[str] = None) -> List[str]:
    """Return the task names from a JSON input, or from upstream's JSON copy of a YAML input."""
    if is_yaml(path):
        conv = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".json") if out_dir else None
        if not conv or not os.path.isfile(conv):
            return []
        path = conv
    if not path or not os.path.isfile(path):
        return []
    t = read_tasks(path)
    t = t if isinstance(t, list) else [t]
    return [str(x.get("name") or f"sample_{i}") if isinstance(x, dict) else f"sample_{i}" for i, x in enumerate(t)]


def n_tasks_of(path: Optional[str]) -> int:
    if is_yaml(path):
        return 1
    return len(task_names(path))


def count_designs(
    out_dir: str,
    tasks: List[str],
    seeds: Optional[List[int]],
    n_sample: int,
    n_tasks: Optional[int] = None,
    existed: Optional[List[str]] = None,
) -> dict:
    """Count design CIFs against tasks * seeds * N_sample, noting skipped (task, seed) pairs.

    `existed` must be `dumped_pairs(out_dir)` taken before the run starts.
    """
    existed = set(existed or ())
    if tasks and seeds:
        # Deduplicate task names, since upstream skips a second task with the same name.
        ts = [(t, int(s)) for t in dict.fromkeys(tasks) for s in seeds]
        pairs = [pair_key(t, s) for t, s in ts]
        # Cap each pair at `n_sample` CIFs, since earlier runs may have left more.
        files = [
            p
            for t, s in ts
            for p in sorted(
                glob.glob(os.path.join(glob.escape(out_dir), glob.escape(t), f"seed_{s}", PREDICTIONS_DIR, "*.cif"))
            )[: int(n_sample)]
        ]
        scope = "job"
        skipped = [k for k in pairs if k in existed]
    else:
        files = [p for p in design_files(out_dir) if _key_of(p, out_dir) not in existed]
        scope, pairs, skipped = "dir", None, []
    finished = set(dumped_pairs(out_dir))
    # Skip partial outputs of interrupted runs.
    files = [p for p in files if _key_of(p, out_dir) in finished]
    n_t = len(tasks) if tasks else int(n_tasks or 0)
    expected = n_t * (len(seeds) if seeds else 1) * int(n_sample)
    produced = sum(1 for p in files if _key_of(p, out_dir) not in existed)
    return {
        "n_designs": len(files),
        "expected": expected,
        "complete": len(files) == expected,
        "scope": scope,
        "n_pairs": len(pairs) if pairs is not None else None,
        "skipped_existing": len(skipped),
        "skipped_pairs": skipped,
        "produced": produced,
        "nothing_ran": bool(pairs) and len(skipped) == len(pairs),
        "n_success_files": len(success_files(out_dir)),
        "cifs": [os.path.relpath(p, out_dir) for p in files],
    }


def summarize(
    out_dir: str,
    tasks_path: Optional[str],
    seeds: Optional[List[int]],
    n_sample: int,
    existed: Optional[List[str]] = None,
) -> dict:
    names = task_names(tasks_path, out_dir)
    n_tasks = len(names) if names else (n_tasks_of(tasks_path) if tasks_path and os.path.exists(str(tasks_path)) else 0)
    seeds = [int(s) for s in (seeds or [])]
    c = count_designs(out_dir, names, seeds, n_sample, n_tasks=n_tasks, existed=existed)
    return {
        "tasks": names,
        "n_tasks": n_tasks,
        "seeds": seeds,
        "n_seeds": len(seeds) or 1,
        "N_sample": int(n_sample),
        **c,
    }
