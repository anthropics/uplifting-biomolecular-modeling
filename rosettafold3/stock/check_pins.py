#!/usr/bin/env python
"""Check that the installed rc-foundry matches the commit pinned in PINS.json.

Accepts a git install at the pinned commit, an editable checkout at that commit, or the bundled
archive with a matching sha256.

Usage:
    check_pins.py [--json] [--python INTERPRETER]
"""

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = "rc-foundry"


def pins():
    return json.load(open(os.path.join(HERE, "PINS.json"), "r", encoding="utf-8"))


def archive_sha():
    """Return (sha256, filename) of the bundled archive, or (None, filename) if missing."""
    p = pins()
    name = p["archive"]["filename"]
    path = os.path.join(HERE, name)
    if not os.path.isfile(path):
        return None, name
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), name


def _git_head(path):
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def check():
    p = pins()
    want = p["upstream"]["commit"]
    out = {
        "ok": False,
        "dist": DIST,
        "route": "none",
        "version": None,
        "commit": None,
        "archive_sha256": None,
        "pin": want,
        "detail": None,
    }
    try:
        d = importlib.metadata.distribution(DIST)
    except importlib.metadata.PackageNotFoundError:
        out["detail"] = f"{DIST} is not installed in {sys.executable}"
        return out
    out["version"] = d.version
    du = d.read_text("direct_url.json")
    if not du:
        out["detail"] = (
            f"{DIST} {d.version} has no direct_url.json (not installed from the required git commit or from "
            f"stock/{p['archive']['filename']})"
        )
        return out
    du = json.loads(du)
    vcs = du.get("vcs_info") or {}
    if vcs.get("commit_id"):
        out["route"], out["commit"] = "vcs", vcs["commit_id"]
        out["ok"] = vcs["commit_id"] == want
        out["detail"] = (
            "commit is the required one" if out["ok"] else f"expected commit {want[:12]}, got {vcs['commit_id'][:12]}"
        )
        return out
    if du.get("dir_info", {}).get("editable") and du.get("url", "").startswith("file://"):
        head = _git_head(du["url"][7:])
        out["route"], out["commit"] = "editable", head
        out["ok"] = head == want
        out["detail"] = (
            "checkout HEAD is the required commit" if out["ok"] else f"expected checkout HEAD {want[:12]}, got {head}"
        )
        return out
    ah = (du.get("archive_info") or {}).get("hash") or ""
    if ah:
        want_sha, name = archive_sha()
        got = ah.split("=", 1)[-1]
        out["route"], out["archive_sha256"] = "archive", got
        out["ok"] = bool(want_sha) and got == want_sha and du.get("url", "").endswith(name)
        out["detail"] = (
            f"archive sha256 matches {name}"
            if out["ok"]
            else f"archive {du.get('url')} has sha256 {got[:12]}, expected {str(want_sha)[:12]} ({name})"
        )
        return out
    out["detail"] = f"direct_url.json of {DIST} contains neither a git commit nor an archive hash: {du}"
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--python" in argv:
        py = argv[argv.index("--python") + 1]
        r = subprocess.run([py, os.path.abspath(__file__)] + [a for a in argv if a not in ("--python", py)], text=True)
        return r.returncode
    res = check()
    if "--json" in argv:
        print(json.dumps(res))
    else:
        if not res["ok"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[check_pins] {'OK' if res['ok'] else 'FAIL'} {DIST} {res['version']} "
                f"route={res['route']}: {res['detail']}"
            )
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
