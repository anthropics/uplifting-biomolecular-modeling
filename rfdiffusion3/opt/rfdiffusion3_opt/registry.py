"""Locate the kit, check its files, and detect whether rfd3 is patched."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

KIT_RELPATH = os.path.join("opt", "forward", "model_overlay")
ENV_HOME = "MODEL_OPT"
TABLES = {"stock": "STOCK_SHA256_upstream_4010e3e.txt", "stock-head": "STOCK_SHA256_upstream_faf4299_extra.txt"}
NEW_FILES = ("rfd3/model/hoist.py", "rfd3/model/cudagraph_sampler.py")


def tree_home() -> str:
    """Return the rfdiffusion3/ directory, which MODEL_OPT can override."""
    env = os.environ.get(ENV_HOME)
    # MODEL_OPT may point at another kit, so check for rfdiffusion3_opt.
    if env and os.path.isdir(os.path.join(env, "opt", "rfdiffusion3_opt")) and not os.stat(env).st_mode & 0o1000:
        return os.path.abspath(env)
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def kit_home() -> str:
    return os.path.join(tree_home(), KIT_RELPATH)


def pins() -> dict:
    with open(os.path.join(tree_home(), "stock", "PINS.json"), encoding="utf-8") as fh:
        return json.load(fh)


def check_pins_module():
    """Load stock/check_pins.py directly from its file."""
    import importlib.util

    path = os.path.join(tree_home(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("rfdiffusion3_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_table(name: str, kit: Optional[str] = None) -> Dict[str, str]:
    out = {}
    with open(os.path.join(kit or kit_home(), name), encoding="utf-8") as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                sha, path = line.split()
                out[path] = sha
    return out


def manifest(kit: Optional[str] = None) -> dict:
    with open(os.path.join(kit or kit_home(), "MANIFEST.json"), encoding="utf-8") as fh:
        return json.load(fh)


def carried_files(kit: Optional[str] = None) -> List[str]:
    return list(manifest(kit)["files"])


def _files(folder: str) -> List[str]:
    found = (os.path.relpath(os.path.join(root, f), folder) for root, _, files in os.walk(folder) for f in files)
    return sorted(rel for rel in found if not re.search(r"(^|/)(\.|__pycache__/)|(~|:Zone\.Identifier)$", rel))


def check_tree(kit: Optional[str] = None) -> dict:
    """Check that the files in MANIFEST.json are present and unmodified, with no stray files.

    Modified files are detected only in a git checkout.
    """
    kit = kit or kit_home()
    res = {
        "ok": False,
        "kit": kit,
        "checked": 0,
        "missing": [],
        "stray": [],
        "version": None,
        "modified": [],
        "git_check": None,
    }
    if not os.path.isfile(os.path.join(kit, "MANIFEST.json")):
        res["reason"] = "MANIFEST.json is missing"
        return res
    man = manifest(kit)
    res["version"] = man.get("version")
    want = carried_files(kit)
    for rel in want:
        if os.path.isfile(os.path.join(kit, rel)):
            res["checked"] += 1
        else:
            res["missing"].append(rel)
    known = set(want) | {"MANIFEST.json"}
    res["stray"] = [rel for rel in _files(kit) if rel not in known and not rel.endswith(".md")]
    try:
        is_repo = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=kit, capture_output=True, text=True)
    except OSError as ex:
        res["git_check"] = f"skipped: git not available ({ex})"
        is_repo = None
    if is_repo is not None and is_repo.returncode == 0 and is_repo.stdout.strip() == "true":
        present = [rel for rel in want if rel not in res["missing"]]
        diff = (
            subprocess.run(
                ["git", "-c", "core.fileMode=false", "diff", "--name-only", "HEAD", "--"] + present,
                cwd=kit,
                capture_output=True,
                text=True,
            )
            if present
            else None
        )
        if diff is not None and diff.returncode == 0:
            res["modified"] = sorted(l for l in diff.stdout.splitlines() if l)
            res["git_check"] = "modified" if res["modified"] else "clean"
        elif diff is None:
            res["git_check"] = "clean"
        else:
            res["git_check"] = f"skipped: git diff failed ({diff.stderr.strip()[:100]})"
    elif is_repo is not None:
        res["git_check"] = "skipped: not a git checkout"
    res["ok"] = not (res["missing"] or res["stray"]) and res["version"] is not None
    return res


def target_files(kit: Optional[str] = None) -> List[str]:
    """Return the files that the installer overlays, relative to `patched/`."""
    kit = kit or kit_home()
    return _files(os.path.join(kit, "patched"))


def site_dir(package: str = "rfd3") -> Optional[str]:
    """Locate `package` without importing it and return its site-packages directory, or None.

    Uses PathFinder to bypass the kit's import hook.
    """
    spec = importlib.machinery.PathFinder.find_spec(package)
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))


def classify(site: Optional[str] = None, kit: Optional[str] = None) -> Dict[str, str]:
    """Map each target file to its install state, as install.sh classifies it."""
    kit = kit or kit_home()
    site = site or site_dir()
    if site is None:
        return {}
    tables = {name: read_table(fn, kit) for name, fn in TABLES.items()}
    out = {}
    for rel in target_files(kit):
        p = os.path.join(site, rel) if site else None
        if p is None or not os.path.isfile(p):
            # An absent upstream file is `unknown`, as in install.sh.
            out[rel] = "absent-ok" if rel in NEW_FILES else "unknown"
            continue
        sha = sha256_of(p)
        if sha == sha256_of(os.path.join(kit, "patched", rel)):
            out[rel] = "patched"
            continue
        state = "unknown"
        for name in ("stock", "stock-head"):
            if tables[name].get(rel) == sha:
                state = name
                break
        out[rel] = state
    return out


def summarize(states: Dict[str, str]) -> Tuple[str, str]:
    """Return (label, detail) summarizing the states from classify()."""
    vals = list(states.values())
    n = len(vals)
    if not vals:
        return "not-installed", "no target files"
    if all(v == "patched" for v in vals):
        return "patched", f"{n}/{n} patched"
    if all(v == "stock" or (v == "absent-ok" and k in NEW_FILES) for k, v in states.items()):
        return "pristine", f"{n - len(NEW_FILES)}/{n - len(NEW_FILES)} stock, {len(NEW_FILES)} kit files absent"
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    label = "mixed"
    if set(counts) <= {"stock", "stock-head", "absent-ok"} and counts.get("stock-head"):
        label = "stock-head"
    elif counts.get("unknown"):
        label = "unknown"
    return label, ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))


CACHE_ENV = "RFDIFFUSION3_OPT_CACHE"


def digest_cache_path() -> str:
    base = os.environ.get(CACHE_ENV) or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "rfdiffusion3_opt"
    )
    return os.path.join(base, "checkpoint_sha256.json")


def absolute(path: str) -> str:
    """Return os.path.abspath, or the real path if abspath would name another file."""
    with contextlib.suppress(FileNotFoundError):
        # Raise OSError on unresolvable links, such as loops, where the realpath below could name another file.
        os.path.realpath(path, strict=True)
    plain, real = os.path.abspath(path), os.path.realpath(path)
    return plain if os.path.realpath(plain) == real else real


def _odd_link(path: Path) -> bool:
    links = (part.parent.resolve(strict=True) / part.name for part in (path, *path.parents) if part.is_symlink())
    return any(
        link.is_relative_to("/proc")
        or len(bytes(link)) > 2048
        or link.readlink().parts.count("..") > 16
        or _odd_link(link.parent / link.readlink())
        for link in links
    )


def unsteady(path: str) -> Optional[str]:
    """Return why a checkpoint path can't be verified, or None."""
    try:
        for form in path, absolute(path):
            absolute(form)  # Raises OSError on links that are too long.
            if re.search(r"\$\{|\\\W", form) or form == "rfd3":
                return (
                    "could be read as a different path by RFdiffusion3 (it is 'rfd3', or contains '${' or a "
                    "backslash before a space or punctuation)"
                )
            if _odd_link(Path(form)):
                return "goes through /proc or a very deep symlink, so it might point to a different file later"
    except OSError as e:
        return f"can't be resolved safely ({e.strerror})"


def checkpoint_sha256(path: str, fresh: bool = False) -> Tuple[str, str]:
    st = os.stat(path)
    key = f"{absolute(path)}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}|{st.st_ino}"
    cache_path = digest_cache_path()
    try:
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    if isinstance(cache, dict) and isinstance(cache.get(key), str) and not fresh:
        return cache[key], "cache"
    sha = sha256_of(path)
    cache = cache if isinstance(cache, dict) else {}
    cache[key] = sha
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=1, sort_keys=True)
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return sha, "hashed"
