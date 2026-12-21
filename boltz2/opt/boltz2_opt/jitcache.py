"""Rewrite absolute paths in Triton group files after a JIT cache is moved.

Triton looks up cached kernels by the absolute paths in `__grp__*.json`, so a moved cache would
otherwise be recompiled.

    python -s -m boltz2_opt.jitcache relocate --root <MODEL_OPT_JIT_ROOT>
"""

import json
import os
import sys
from typing import Dict, Iterator, List, Optional

PREFIX = "[boltz2-opt jitcache]"
GROUP_PREFIX = "__grp__"
CHILD_PATHS = "child_paths"


def group_files(root: str) -> Iterator[str]:
    for dirpath, _dirs, files in os.walk(os.fspath(root)):
        for f in sorted(files):
            if f.startswith(GROUP_PREFIX) and f.endswith(".json"):
                yield os.path.join(dirpath, f)


def relocate_group(path: str) -> str:
    """Point one group file's child paths at its directory, and return a status."""
    try:
        with open(path) as f:
            data = json.load(f)
        children = data.get(CHILD_PATHS) if isinstance(data, dict) else None
        if not isinstance(children, dict):
            return "invalid"
    except (OSError, ValueError):
        return "invalid"
    here = os.path.dirname(os.path.abspath(path))
    new: Dict[str, str] = {}
    changed = unresolved = 0
    for child, recorded in children.items():
        recorded = os.fspath(recorded) if isinstance(recorded, (str, os.PathLike)) else str(recorded)
        beside = os.path.join(here, os.path.basename(recorded) or str(child))
        if os.path.exists(beside):
            new[child] = beside
            changed += int(beside != recorded)
        else:
            new[child] = recorded
            unresolved += 1
    if changed:
        data[CHILD_PATHS] = new
        tmp = path + ".relocate.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)  # Atomic, so readers never see a half-written file.
    if unresolved:
        return "unresolved"
    return "rewritten" if changed else "already"


def relocate(root: str) -> Dict[str, object]:
    out: Dict[str, object] = {
        "root": os.fspath(root),
        "groups": 0,
        "rewritten": 0,
        "already": 0,
        "unresolved": 0,
        "invalid": 0,
    }
    if not os.path.isdir(os.fspath(root)):
        return out
    for g in group_files(root):
        out["groups"] = int(out["groups"]) + 1
        word = relocate_group(g)
        out[word] = int(out[word]) + 1
    return out


def line(census: Dict[str, object]) -> str:
    return f"{PREFIX} relocate " + " ".join(
        f"{k}={census[k]}" for k in ("root", "groups", "rewritten", "already", "unresolved", "invalid")
    )


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] == "relocate" and argv[1] == "--root":
        print(line(relocate(argv[2])), flush=True)
        return 0
    if len(argv) == 2 and argv[0] == "relocate" and argv[1].startswith("--root="):
        print(line(relocate(argv[1].split("=", 1)[1])), flush=True)
        return 0
    sys.stderr.write("usage: python -s -m boltz2_opt.jitcache relocate --root <MODEL_OPT_JIT_ROOT>\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
