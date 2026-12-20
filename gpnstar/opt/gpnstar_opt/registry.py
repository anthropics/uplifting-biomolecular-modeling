"""Registry of supported models with their Hugging Face repositories, revisions and pinned checksums."""

from __future__ import annotations

import ast
import json
import os
from typing import Dict, List, Optional

from ._names import ACCEL_DIR

PRIMARY = "v100-200m"


def opt_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    """Return the gpnstar/ directory, assuming an editable install of the package."""
    return os.path.dirname(opt_home())


def pins_json_path() -> str:
    return os.path.join(tree_home(), "stock", "PINS.json")


def load_pins(path: Optional[str] = None) -> dict:
    path = path or pins_json_path()
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def models(accel_dir: Optional[str] = None) -> Dict[str, dict]:
    """Parse the MODELS table from `__init__.py` in `accel_dir` without importing it."""
    path = os.path.join(accel_dir or ACCEL_DIR, "__init__.py")
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets):
            out = {}
            if not isinstance(node.value, ast.Dict):
                raise ValueError(f"{path}: MODELS must be a dict literal")
            for k, v in zip(node.value.keys, node.value.values):
                key = ast.literal_eval(k)
                if isinstance(v, ast.Call) and getattr(v.func, "id", None) == "dict":
                    out[key] = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
                else:
                    out[key] = ast.literal_eval(v)
            return out
    raise ValueError(f"{path}: MODELS is not defined at the top level")


def gpn_commit(accel_dir: Optional[str] = None) -> str:
    from opt_core.modes import literal_assignment

    return literal_assignment(os.path.join(accel_dir or ACCEL_DIR, "__init__.py"), "GPN_COMMIT")


def keys() -> List[str]:
    return list(models())


def resolve(name: Optional[str]) -> Optional[str]:
    """Return the model key for a name, repo id or snapshot path, or None if unknown."""
    if name is None or not str(name).strip():
        return PRIMARY
    n = str(name).strip().rstrip("/")
    table = models()
    if n in table:
        return n
    low = n.lower()
    for k, m in table.items():
        repo = m["repo"].lower()
        if (
            low == repo
            or low == repo.split("/")[-1]
            or f"models--{repo.replace('/', '--')}" in low.replace(os.sep, "/")
        ):
            return k
    return None


def checkpoint(key: str, pins: Optional[dict] = None) -> dict:
    m = models()[key]
    files = {}
    try:
        w = weights_entry(key, pins if pins is not None else load_pins())
    except (OSError, ValueError):
        w = {}
    raw = w.get("files") or {}
    for rel, ent in raw.items():
        if isinstance(ent, dict):
            files[rel] = {"sha256": ent.get("sha256"), "bytes": ent.get("size_bytes", ent.get("bytes"))}
        else:
            files[rel] = {"sha256": str(ent), "bytes": None}
    pins_rev = w.get("snapshot_commit") or w.get("rev")
    if pins_rev and pins_rev != m["revision"]:
        files = {}  # Checksums pinned for another revision don't apply.
    return {
        "key": key,
        "repo": m["repo"],
        "rev": m["revision"],
        "files": files,
        "n_species": m.get("n_species"),
        "native_window": m.get("native_window"),
        "pins_rev": pins_rev,
    }


def weights_entry(key: str, pins: dict) -> dict:
    w = pins.get("weights") or {}
    repo = models()[key]["repo"]
    ent = w.get(repo) or w.get(key) or {}
    return ent if isinstance(ent, dict) else {}


def label(key: Optional[str], repo: Optional[str] = None, rev: Optional[str] = None) -> str:
    if key is not None:
        m = models()[key]
        repo, rev = m["repo"], rev or m["revision"]
    tail = (repo or "none").split("/")[-1]
    return f"{tail}@{(rev or 'none')[:8]}"


def snapshot_dir(key: str, hf_home: Optional[str] = None) -> str:
    m = models()[key]
    root = hf_home or os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    hub = (
        os.environ.get("HF_HUB_CACHE")
        if hf_home is None and os.environ.get("HF_HUB_CACHE")
        else os.path.join(root, "hub")
    )
    return os.path.join(hub, f"models--{m['repo'].replace('/', '--')}", "snapshots", m["revision"])


def has_other_default(snap) -> bool:
    """Return whether the cache's default revision differs from `snap`."""
    snapshots, commit = os.path.split(snap)
    try:
        with open(os.path.join(os.path.dirname(snapshots), "refs", "main"), "rb") as fh:
            return fh.read(100) != commit.encode()
    except OSError:
        return os.path.exists(os.path.join(snapshots, "main"))


def has_other_settings(snap) -> bool:
    try:
        return any(
            name.endswith(".json") and name != "config.json" and not name.startswith("._") for name in os.listdir(snap)
        )
    except OSError:
        return True


def cross_check(pins: Optional[dict] = None) -> List[str]:
    """List where stock/PINS.json disagrees with GPN_COMMIT or the MODELS table."""
    try:
        pj = pins if pins is not None else load_pins()
    except OSError:
        return []
    except ValueError as e:
        return [f"could not read {pins_json_path()} ({e})"]
    bad = []
    up = (pj.get("upstream") or {}).get("gpn") or {}
    if up.get("commit") and up["commit"] != gpn_commit():
        bad.append(f"it lists gpn commit {up['commit']}, expected {gpn_commit()}")
    table = models()
    by_repo = {m["repo"]: k for k, m in table.items()}
    for name, w in (pj.get("weights") or {}).items():
        if not isinstance(w, dict) or not (w.get("snapshot_commit") or w.get("rev")):
            continue
        k = by_repo.get(name) or (name if name in table else None)
        if k is None:
            bad.append(f"it lists an unknown model, {name}")
            continue
        rev = w.get("snapshot_commit") or w.get("rev")
        if rev != table[k]["revision"]:
            bad.append(f"it lists {name} at revision {rev}, expected {table[k]['revision']}")
    return bad
