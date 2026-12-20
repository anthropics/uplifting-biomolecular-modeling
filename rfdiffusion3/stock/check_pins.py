#!/usr/bin/env python3
"""Check that the pinned rc-foundry is installed and its files are in the expected state.

Usage:
    python -I stock/check_pins.py [--quiet] [--expect pristine|any] [--json]

Exits with status 3 if a check fails. Uses only the standard library and never imports rfd3.
"""

import hashlib
import importlib.metadata as md
import importlib.machinery
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXIT_NOT_PINNED = 3


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def site_dir(package="rfd3"):
    """Return the directory that contains `package`, without importing it."""
    spec = importlib.machinery.PathFinder.find_spec(package)
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))


def archive_sha256(pin):
    path = os.path.join(HERE, os.path.basename(pin["archive"]))
    return sha256_of(path) if os.path.isfile(path) else None


def distribution_state(pin):
    try:
        dist = md.distribution(pin["distribution"])
    except md.PackageNotFoundError:
        return {
            "installed": False,
            "version": None,
            "commit": None,
            "archive_sha256": None,
            "source": "not installed",
            "pinned": False,
        }
    raw = dist.read_text("direct_url.json")
    info = json.loads(raw) if raw else {}
    commit = (info.get("vcs_info") or {}).get("commit_id")
    archive_sha = ((info.get("archive_info") or {}).get("hashes") or {}).get("sha256")
    want_archive = archive_sha256(pin)
    version_ok = dist.version == pin["version"]
    src_ok = bool(commit == pin["commit"] or (archive_sha and archive_sha == want_archive))
    how = (
        f"commit {commit}"
        if commit
        else f"archive sha256 {archive_sha[:12]}…"
        if archive_sha
        else "a local directory"
        if (info.get("url") or "").startswith("file:")
        else "an unrecognized source"
    )
    if not commit and not archive_sha and (info.get("url") or "").startswith("file:"):
        src_ok = version_ok  # A local build is accepted on its version string, which names the commit.
    return {
        "installed": True,
        "version": dist.version,
        "commit": commit,
        "archive_sha256": archive_sha,
        "source": how,
        "pinned": version_ok and src_ok,
        "version_ok": version_ok,
    }


KIT_STOCK_TABLE = os.path.join(HERE, "..", "opt", "forward", "model_overlay", "STOCK_SHA256_upstream_4010e3e.txt")


def kit_stock_table():
    """Return {path: sha256} for selected rfd3 files at the pinned commit."""
    out = {}
    for line in open(KIT_STOCK_TABLE, encoding="utf-8"):
        if line.strip():
            sha, path = line.split()
            out[path] = sha
    return out


def stock_reference(pins):
    ref = kit_stock_table()
    ref.update(pins["stock_files_sha256"])
    return ref


def tree_state(pins, ref, site):
    """Return {path: state} for the `ref` files and the kit's new files."""
    out = {}
    for rel, want in ref.items():
        # Editable installs keep foundry/ and rfd3/ in separate directories.
        p = os.path.join(site_dir(rel.split("/")[0]) or site, rel)
        out[rel] = "absent" if not os.path.isfile(p) else ("stock" if sha256_of(p) == want else "differs")
    for rel in pins["kit_new_files_absent_in_stock"]:
        out[rel] = "present" if os.path.isfile(os.path.join(site, rel)) else "absent"
    return out


def stack_versions():
    vers = {"python": ".".join(str(x) for x in sys.version_info[:3])}
    for name in ("torch", "triton"):
        try:
            vers[name] = md.version(name)
        except md.PackageNotFoundError:
            vers[name] = None
    return vers


def check(pins, expect="pristine"):
    """Return (bad, detail): a list of failed checks and the observed state."""
    pin = pins["upstream"]["foundry"]
    bad = []
    dist = distribution_state(pin)
    if not dist["pinned"]:
        found = f"{dist['version']} was installed from {dist['source']}" if dist["version"] else "is not installed"
        bad.append(
            f"{pin['distribution']} {found}. Expected version {pin['version']} from {pin['repo']} at commit "
            f"{pin['commit']} (or from {pin['archive']})"
        )
    site = site_dir("rfd3")
    files = {}
    ref = stock_reference(pins)
    if site is None:
        bad.append("RFdiffusion3 (the rfd3 package) is not installed")
    else:
        files = tree_state(pins, ref, site)
        torch_py = files.get("foundry/utils/torch.py")
        if torch_py != "stock":
            bad.append("foundry/utils/torch.py " + ("is missing" if torch_py == "absent" else "has been modified"))
        rfd3_files = {k: v for k, v in files.items() if k.startswith("rfd3/")}
        pristine = all(v in ("stock", "absent") for v in rfd3_files.values()) and all(
            files[k] == "stock" for k in ref if k.startswith("rfd3/")
        )
        if expect == "pristine" and not pristine:
            bad.append(
                "RFdiffusion3 has been patched or modified: "
                + ", ".join(
                    f"{k}={v}"
                    for k, v in sorted(rfd3_files.items())
                    if v not in ("stock",) and not (v == "absent" and k in pins["kit_new_files_absent_in_stock"])
                )
            )
    detail = {
        "distribution": dist,
        "site": site,
        "files": files,
        "pristine": site is not None
        and not [
            k
            for k, v in files.items()
            if k.startswith("rfd3/")
            and v not in ("stock",)
            and not (v == "absent" and k in pins["kit_new_files_absent_in_stock"])
        ],
        "stack": stack_versions(),
        "pinned_stack": {k: pins["pinned_stack"].get(k) for k in ("python", "torch", "triton")},
    }
    return bad, detail


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    quiet, as_json, expect = "--quiet" in argv, "--json" in argv, "pristine"
    if "--expect" in argv:
        expect = argv[argv.index("--expect") + 1]
    if expect not in ("pristine", "any"):
        print("check_pins: --expect must be 'pristine' or 'any'", file=sys.stderr)
        return 2
    pins = json.load(open(os.path.join(HERE, "PINS.json"), encoding="utf-8"))
    bad, detail = check(pins, expect)
    if as_json:
        print(json.dumps({"bad": bad, **detail}, indent=1, default=str))
    elif not quiet:
        d = detail["distribution"]
        if d["installed"]:
            print(
                f"rc-foundry {d['version']} (from {d['source']}) {'is' if d['pinned'] else 'is not'} the expected "
                f"build. The rfd3 package in {detail['site']} is "
                f"{'unpatched' if detail['pristine'] else 'patched or modified'}."
            )
        s, r = detail["stack"], detail["pinned_stack"]
        print(
            "stack: "
            + " ".join(
                f"{k}={s.get(k)}"
                f"{'' if str(s.get(k)) == str(r.get(k)) or (k == 'torch' and r.get(k, '').startswith(str(s.get(k)))) else ' (tested with ' + str(r.get(k)) + ')'}"
                for k in ("python", "torch", "triton")
            )
        )
    for b in bad:
        print(f"check_pins: {b}", file=sys.stderr)
    return EXIT_NOT_PINNED if bad else 0


if __name__ == "__main__":
    sys.exit(main())
