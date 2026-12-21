#!/usr/bin/env python3
"""Check the installed Proteina-Complexa code and configs against stock/PINS.json.

Weights are checked only with --weights, and configs only for presence. Exits with status 3 if a
check fails. The library-version report is informational only. Avoids importing proteinfoundation,
which imports torch, jax and atomworks.

Usage:
    python -I stock/check_pins.py [--quiet] [--json] [--no-torch] [--weights DIR] [--no-sha]
"""

import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import stat
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)
PINS_PATH = os.path.join(HERE, "PINS.json")
DIST = "proteinfoundation"
PACKAGE = "proteinfoundation"
TAG = "complexa-opt"
ENV_UPSTREAM = "LOCAL_CODE_PATH"
EXIT_NOT_PINNED = 3


def load_pins(path=PINS_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def installed_upstream():
    """Return (version, package_dir, PEP 610 direct_url) for proteinfoundation.

    Returns (None, None, {}) if it is not installed.
    """
    try:
        dist = md.distribution(DIST)
    except md.PackageNotFoundError:
        return None, None, {}
    pkg_dir = None
    spec = importlib.util.find_spec(PACKAGE)
    if spec is not None and spec.submodule_search_locations:
        pkg_dir = os.path.abspath(list(spec.submodule_search_locations)[0])
    raw = dist.read_text("direct_url.json")
    try:
        direct_url = json.loads(raw) if raw else {}
    except ValueError:
        direct_url = {}
    return dist.version, pkg_dir, direct_url


def checkout_dir(direct_url, pkg_dir):
    """Return the checkout from $LOCAL_CODE_PATH, a file:// install URL, or two levels above the package."""
    env = os.environ.get(ENV_UPSTREAM)
    if env:
        plain = os.path.abspath(env)
        real, plain_real = (str(Path(path).resolve(strict=os.path.exists(path))) for path in (env, plain))
        return plain if plain_real == real else real  # abspath misreads '..' after a symbolic link.
    url = (direct_url or {}).get("url") or ""
    if url.startswith("file://"):
        return os.path.abspath(url[len("file://") :])
    if pkg_dir:
        return os.path.dirname(os.path.dirname(pkg_dir))
    return None


def git_head(path):
    """Return (commit, note, dirty count) for the checkout, counting changes under src/.

    `dirty` is None if `git status` fails, and callers must not treat that as clean.
    """
    if not path or not os.path.isdir(os.path.join(path, ".git")):
        return None, "no .git folder", 0
    try:
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"git unavailable ({type(e).__name__})", 0
    if head.returncode != 0:
        return None, f"git rev-parse failed: {head.stderr.strip()[-200:]}", 0
    commit = head.stdout.strip()
    try:
        stat = subprocess.run(
            ["git", "-C", path, "status", "--porcelain", "--", "src", "configs"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return commit, f"git status couldn't run ({type(e).__name__})", None
    if stat.returncode != 0:
        return commit, f"git status failed ({stat.stderr.strip()[-200:]})", None
    changed = [ln[3:].strip('"') for ln in stat.stdout.splitlines() if ln.strip()]
    dirty = [name for name in changed if not name.startswith("configs/") or "src/" in name.partition(" -> ")[2]]
    if configs := [name for name in changed if name not in dirty]:
        print(
            f"[{TAG}] NOTE these configs were added or changed: {', '.join(configs)}. The kit doesn't check them, and "
            "they can change a run's settings or load other code or checkpoints.",
            file=sys.stderr,
        )
    return (
        commit,
        (f"src/ has {len(dirty)} modified or untracked file(s)" if dirty else "no changes in src/"),
        len(dirty),
    )


def check_upstream(pins):
    """Check the proteinfoundation version, checkout commit, src/ changes and generate.py.

    Return (problems, detail). Without git, the commit and src/ changes are not checked.
    """
    want = pins["upstream"][DIST]
    version, pkg_dir, direct_url = installed_upstream()
    detail = {
        "version": version,
        "pinned_version": want["version"],
        "package_dir": pkg_dir,
        "editable": bool((direct_url.get("dir_info") or {}).get("editable")),
        "checkout": None,
        "commit": None,
        "git_note": None,
        "dirty": None,
        "generate_py_present": None,
    }
    bad = []
    if version is None:
        bad.append(
            f"Proteina-Complexa ({DIST}) is not installed. Get its source at commit {want['commit'][:12]}, "
            "and run 'pip install -e <source folder>'"
        )
        detail["pinned"] = False
        return bad, detail
    if version != want["version"]:
        bad.append(f"{DIST} {version} is installed, but the kit needs version {want['version']}")
    if pkg_dir is None or not os.path.isdir(pkg_dir):
        bad.append(
            f"{DIST} is installed, but Python can't find its code. Reinstall it with 'pip install -e <source folder>'"
        )
        detail["pinned"] = False
        return bad, detail
    detail["generate_py_present"] = os.path.isfile(os.path.join(pkg_dir, "generate.py"))
    if not detail["generate_py_present"]:
        bad.append(f"generate.py not found in {pkg_dir}. Reinstall Proteina-Complexa")
    co = checkout_dir(direct_url, pkg_dir)
    detail["checkout"] = co
    commit, note, dirty = git_head(co)
    detail["commit"], detail["git_note"], detail["dirty"] = commit, note, dirty
    if commit is not None:
        if commit != want["commit"]:
            bad.append(
                f"{co} is at commit {commit[:12]}, but the kit needs {want['commit'][:12]}. To switch, run 'git "
                f"checkout {want['commit']}' there"
            )
        elif dirty is None:
            bad.append(f"couldn't check {co} for local changes: {note}")
        elif dirty:
            bad.append(
                f"{co} is at the right commit, but {note}. Revert those changes (save a copy "
                "first), or use a fresh checkout"
            )
    detail["pinned"] = not bad
    return bad, detail


def check_configs(pins, checkout=None):
    """Check that the pinned config files exist in the checkout."""
    rec = pins["configs"]
    if checkout is None:
        _, pkg_dir, direct_url = installed_upstream()
        checkout = checkout_dir(direct_url, pkg_dir)
    detail = {"checkout": checkout, "files": {}}
    bad = []
    if not checkout or not os.path.isdir(checkout):
        return [f"can't find the config files. Set {ENV_UPSTREAM} to the Proteina-Complexa source folder"], detail
    for rel in rec["files"]:
        p = os.path.join(checkout, rel)
        present = os.path.isfile(p)
        detail["files"][rel] = "present" if present else "absent"
        if not present:
            bad.append(f"{rel} not found in {checkout}")
    detail["pinned"] = not bad
    return bad, detail


def _dist_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def stack_report(pins, import_torch=True):
    """Compare running library versions with "pinned_stack", for reporting only."""
    sor = pins.get("pinned_stack") or {}
    record = dict(sor.get("pins") or {})
    running = {
        "python": platform.python_version(),
        "torch": _dist_version("torch"),
        "cuda": None,
        "nvidia-cudnn-cu12": _dist_version("nvidia-cudnn-cu12"),
        "cudnn_runtime": None,
        "numpy": _dist_version("numpy"),
        "lightning": _dist_version("lightning"),
        "hydra-core": _dist_version("hydra-core"),
        "triton": _dist_version("triton"),
        "jax": _dist_version("jax"),
        "atomworks": _dist_version("atomworks"),
        DIST: _dist_version(DIST),
        "torch_imported": False,
    }
    if import_torch:
        try:
            import torch

            running["torch"] = torch.__version__
            running["cuda"] = torch.version.cuda
            running["cudnn_runtime"] = torch.backends.cudnn.version()
            running["torch_imported"] = True
        except Exception as e:
            running["torch_import_error"] = f"{type(e).__name__}: {e}"
    keys = [
        k
        for k in (
            "python", "torch", "cuda", "nvidia-cudnn-cu12", "cudnn_runtime", "numpy", "lightning", "hydra-core",
            "triton", "jax", "atomworks", DIST,
        )
        if k in record
    ]
    matches = {k: running.get(k) == record.get(k) for k in keys}
    unread = [k for k in keys if running.get(k) is None]
    return {
        "running": running,
        "record": {k: record[k] for k in keys},
        "matches": matches,
        "unread": unread,
        "matches_record": all(matches.values()),
    }


def ambiguous(path):
    """Return why `path` is unsupported, or None."""
    done, names, links = os.sep if os.path.isabs(path) else os.getcwd(), path.split(os.sep), 0
    while names:  # Resolve the path like os.path.realpath, but inspect each symbolic link.
        done = os.path.normpath(os.path.join(done, names.pop(0)))
        if odd := re.search(r"\$\{|\\\W" + (r"|\s$" if len(names) == 1 else ""), done):
            return f"The '{odd[0]}' in '{done}' isn't supported. Rename that folder, or use another"
        try:
            if stat.S_ISLNK(os.lstat(done).st_mode):
                if done.startswith("/proc/") or (links := links + 1) > 40:  # 40 is the Linux symlink limit.
                    return (
                        "its path has symbolic links that loop or go through /proc. Copy the "
                        "weights to a regular folder"
                    )
                done, names = os.sep, os.path.join(os.path.dirname(done), os.readlink(done)).split(os.sep) + names
        except FileNotFoundError:
            pass
        except OSError as e:
            return f"its path can't be accessed ({e.strerror})"
    # Also check the absolute path, since upstream may be given that form instead.
    return ambiguous(plain) if (plain := os.path.abspath(path)) != path else None


def check_weights(pins, path, with_sha=True):
    """Check the pinned checkpoints in `path` by size, then by sha256 if `with_sha`."""
    detail, bad = {"dir": path, "files": {}}, []
    if not path or not os.path.isdir(path):
        bad.append(
            f"weights folder {path!r} not found (it should contain "
            f"{' and '.join(w['file'] for w in pins['weights']['files'])})"
        )
        return bad, detail
    for rec in pins["weights"]["files"]:
        p = os.path.join(path, rec["file"])
        d = {"path": p}
        detail["files"][rec["file"]] = d
        if not os.path.isfile(p):
            bad.append(f"{rec['file']} not found in {path}")
            continue
        if with_sha and (why := ambiguous(p)):
            bad.append(f"{rec['file']} can't be checked: {why}")
            continue
        size = os.path.getsize(p)
        d["bytes_ok"] = size == rec["bytes"]
        if not d["bytes_ok"]:
            bad.append(f"{rec['file']} has the wrong size ({size} bytes, expected {rec['bytes']})")
            continue
        if with_sha:
            d["sha256_ok"] = sha256_file(p) == rec["sha256"]
            if not d["sha256_ok"]:
                bad.append(f"{rec['file']} has the wrong SHA-256 checksum (expected {rec['sha256'][:12]}...)")
        else:
            d["sha256_ok"] = None
    return bad, detail


def weights_line(pins, path, pinned=True, with_sha=True):
    """Format the WEIGHTS log line with each checkpoint's pinned hash prefix.

    The prefixes are omitted when the sizes matched but hashing was skipped.
    """
    if pinned and not with_sha:
        return (
            f"[{TAG}] WEIGHTS dir={path} not hashed in this run (the sizes match; 'run.sh install --weights "
            "DIR' checks the contents)"
        )
    parts = " ".join(f"{w['file']}={w['sha256'][:12]}" for w in pins["weights"]["files"])
    tail = "(pinned)" if pinned else "UNPINNED (the files are missing or don't match stock/PINS.json)"
    return f"[{TAG}] WEIGHTS dir={path} {parts} {tail}"


def _fmt_stack(rep):
    r, rec = rep["running"], rep["record"]
    return (
        f"Installed: python {r['python']}, torch {r['torch']}, cuda {r['cuda']}, cudnn "
        f"{r.get('nvidia-cudnn-cu12') or r.get('cudnn_runtime')}, numpy {r['numpy']}, lightning {r['lightning']}, "
        f"hydra {r['hydra-core']}, jax {r['jax']}, atomworks {r['atomworks']}, {DIST} {r[DIST]}. "
        + (
            "These are the recommended versions."
            if rep["matches_record"]
            else (
                "Not all of these match the recommended versions in stock/PINS.json (such as python "
                f"{rec.get('python')}, torch {rec.get('torch')} and cuda {rec.get('cuda')}), but that is not an error."
            )
        )
        + (f" Not detected: {', '.join(rep['unread'])}." if rep["unread"] else "")
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    quiet, want_json, no_torch, no_sha = "--quiet" in args, "--json" in args, "--no-torch" in args, "--no-sha" in args
    weights = None
    if "--weights" in args:
        i = args.index("--weights")
        if i + 1 >= len(args) or args[i + 1].startswith("--"):
            print("check_pins: --weights needs a directory", file=sys.stderr)
            sys.exit(2)
        weights = args[i + 1]
    pins = load_pins()
    bad, detail = check_upstream(pins)
    cbad, cdetail = check_configs(pins, detail.get("checkout"))
    bad += cbad
    rep = stack_report(pins, import_torch=not no_torch)
    out = {DIST: detail, "configs": cdetail, "stack": rep}
    if weights is not None:
        wbad, wdetail = check_weights(pins, weights, with_sha=not no_sha)
        bad += wbad
        out["weights"] = {"dir": weights, "detail": wdetail, "pinned": not wbad and (None if no_sha else True)}
    if want_json:
        print(json.dumps(dict(out, bad=bad, pinned=not bad and (None if no_sha and weights else True)), indent=1))
    elif not quiet:
        if detail.get("pinned"):
            print(
                f"Proteina-Complexa {detail['version']} is installed. Source folder: {detail['checkout']} (commit "
                f"{(detail['commit'] or 'not checked')[:12]}, {detail['git_note']})"
            )
        print(_fmt_stack(rep))
        if weights is not None and not wbad:
            print(
                f"{' and '.join(w['file'] for w in pins['weights']['files'])} in {weights}: "
                f"{'sizes match (checksums not verified)' if no_sha else 'checksums match'}"
            )
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(EXIT_NOT_PINNED)


if __name__ == "__main__":
    main()
