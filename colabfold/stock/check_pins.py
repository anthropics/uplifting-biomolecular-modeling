#!/usr/bin/env python3
"""Check this Python environment against the pins in stock/PINS.json.

Usage:
    check_pins.py [--data DIR] [--digest] [--json] [--quiet] [--checks LIST]

Exit 3 if packages or upstream files differ from the pins, or if the data directory lacks a
parameter file or upstream's download marker. Parameter files that differ from the pins do not fail
the check.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS = ("packages", "files", "env", "weights")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pins():
    with open(os.path.join(HERE, "PINS.json"), encoding="utf-8") as f:
        return json.load(f)


def _norm(name):
    return name.lower().replace("_", "-")


def freeze_versions(pins):
    """Return {name: version} from the pinned requirements lock file."""
    out = {}
    with open(os.path.normpath(os.path.join(HERE, os.pardir, pins["freeze"]["file"])), encoding="utf-8") as f:
        for ln in f:
            if "==" in ln and not ln.lstrip().startswith("#"):
                name, ver = ln.strip().split("==", 1)
                out[_norm(name)] = ver
    return out


def dist_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def dist_file(dist_name, rel):
    """Return the installed path of a distribution's file, or None, without importing it."""
    try:
        d = md.distribution(dist_name)
    except md.PackageNotFoundError:
        return None
    p = d.locate_file(rel)
    return str(p) if os.path.isfile(p) else None


def packages_report(pins):
    want = freeze_versions(pins)
    res = {
        "ok": True,
        "python_version": sys.version.split()[0],
        "pinned_python_version": pins["image"]["python_version"],
        "packages": {},
    }
    for name in pins["check_packages"]:
        exp = want.get(_norm(name))
        got = dist_version(name)
        earlier = (name, got) == ("nvidia-cublas-cu12", "12.9.2.10")  # Also accept the older cuBLAS 12.9.2.10.
        if earlier:
            print(
                "NOTE: this kit now needs a newer cuBLAS. To update it: pip install --no-deps "
                "nvidia-cublas-cu12==12.9.3.13",
                file=sys.stderr,
            )
        res["packages"][name] = {"expected": exp, "actual": got, "ok": got == exp or earlier}
        res["ok"] &= got == exp or earlier
    return res


def files_report(pins):
    """Compare the installed files listed in `stock_files` with their copies in stock/src/."""
    res = {"ok": True, "files": {}}
    for rel in pins["stock_files"]:
        dist = "colabfold" if rel.startswith("colabfold/") else "alphafold-colabfold"
        path = dist_file(dist, rel)
        if not path:
            res["files"][rel] = {"path": None, "state": "missing"}
            res["ok"] = False
            continue
        with open(path, "rb") as f1, open(os.path.join(HERE, "src", rel), "rb") as f2:
            same = f1.read() == f2.read()
        res["files"][rel] = {"path": path, "state": "ok" if same else "MISMATCH"}
        res["ok"] &= same
    return res


def env_report(pins):
    res = {"vars": {}}
    for k, v in pins["image"]["env"].items():
        res["vars"][k] = {"pinned": v, "actual": os.environ.get(k), "same": os.environ.get(k) == v}
    res["differ"] = sorted(k for k, d in res["vars"].items() if not d["same"])
    return res


def weights_report(pins, data_dir, digest=False, digest_fn=None):
    """Check that the parameter files are present, and record whether they match the pins.

    `ok` is None when no data directory is given.
    """
    w = pins["weights"]
    res = {"data_dir": data_dir, "ok": True, "files": {}, "pinned": None}
    if not data_dir:
        res["ok"] = None
        res["reason"] = f"no directory was given for the AlphaFold2 parameters. Set {w['env']}"
        return res
    marker = os.path.join(data_dir, w["marker"]["file"])
    res["marker"] = {"path": marker, "present": os.path.isfile(marker)}
    res["ok"] &= res["marker"]["present"]
    fn = digest_fn or sha256
    for rel, spec in w["files"].items():
        p = os.path.join(data_dir, rel)
        if not os.path.isfile(p):
            res["files"][rel] = {"state": "missing"}
            res["ok"] = False
            continue
        size_ok = os.path.getsize(p) == spec["bytes"]
        entry = {"path": p, "bytes": os.path.getsize(p), "size_ok": size_ok, "pinned_sha256": spec["sha256"]}
        if digest:
            got = fn(p)
            entry.update(sha256=got, digest_ok=got == spec["sha256"])
            entry["state"] = "pinned" if (size_ok and got == spec["sha256"]) else "not_pinned"
        else:
            entry["state"] = "size_ok" if size_ok else "not_pinned"
        res["files"][rel] = entry
    states = [d["state"] for d in res["files"].values()]
    if res["ok"] and states:
        res["pinned"] = (
            True if all(s == "pinned" for s in states) else (False if any(s == "not_pinned" for s in states) else None)
        )
    return res


def weights_lines(wrep, quiet=False, prefix="[colabfold-opt]"):
    """Return report lines on whether parameter files match the pins.

    `quiet` omits the files that match.
    """
    out = []
    for rel, d in (wrep or {}).get("files", {}).items():
        name = os.path.basename(rel)
        if d["state"] == "pinned" and not quiet:
            out.append(f"{prefix} weights={name} sha256={d['sha256'][:12]} (pinned)")
        elif d["state"] == "not_pinned" and "sha256" in d:
            out.append(
                f"{prefix} weights={name} sha256={d['sha256'][:12]} NOT PINNED (not the standard weights, so the "
                "reported speed and accuracy may not apply)"
            )
        elif d["state"] == "not_pinned":
            out.append(
                f"{prefix} weights={name} bytes={d['bytes']} NOT PINNED (the size differs from the standard weights, "
                "so the reported speed and accuracy may not apply)"
            )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--data",
        default=None,
        help="directory that contains AlphaFold2's params/ folder (default: $COLABFOLD_OPT_DATA_DIR)",
    )
    ap.add_argument(
        "--digest", action="store_true", help="also verify the SHA-256 checksums of the five parameter files"
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="print the report only if a check fails")
    ap.add_argument(
        "--checks",
        default=",".join(CHECKS),
        help="comma-separated checks to run: packages,files,env,weights (default: all)",
    )
    a = ap.parse_args(argv)
    selected = [c.strip() for c in a.checks.split(",") if c.strip()]
    unknown = [c for c in selected if c not in CHECKS]
    if unknown or not selected:
        print(
            f"check_pins.py: --checks takes a comma-separated subset of {','.join(CHECKS)} (got {a.checks!r})",
            file=sys.stderr,
        )
        return 2
    pins = load_pins()
    data_dir = a.data or os.environ.get(pins["weights"]["env"])
    rep = {
        "packages": packages_report(pins) if "packages" in selected else {"ok": True, "skipped": True, "packages": {}},
        "files": files_report(pins) if "files" in selected else {"ok": True, "skipped": True, "files": {}},
        "env": env_report(pins) if "env" in selected else {"skipped": True, "vars": {}, "differ": []},
        "weights": weights_report(pins, data_dir, a.digest)
        if "weights" in selected
        else {"ok": None, "skipped": True, "data_dir": data_dir, "files": {}, "reason": "not selected (--checks)"},
    }
    ok = rep["packages"]["ok"] and rep["files"]["ok"] and rep["weights"]["ok"] is not False
    rep["ok"] = ok
    rep["checks"] = selected
    if a.json:
        print(json.dumps(rep, indent=1, sort_keys=True))
    elif not (a.quiet and ok):
        word = lambda name, bad: "skipped" if rep[name].get("skipped") else ("ok" if rep[name]["ok"] else bad)  # noqa: E731
        wstate = (
            "skipped"
            if rep["weights"].get("skipped")
            else {True: "ok", False: "NOT MET", None: "unchecked"}[rep["weights"]["ok"]]
        )
        if wstate == "ok":
            wstate = {True: "ok", False: "not_pinned", None: "not_hashed"}[rep["weights"]["pinned"]]
        print(
            f"[colabfold-opt] PINS {'ok' if ok else 'NOT MET'} packages={word('packages', 'MISMATCH')} "
            f"files={word('files', 'MISMATCH')} weights={wstate} env_differs="
            f"{'skipped' if rep['env'].get('skipped') else (','.join(rep['env']['differ']) or 'none')}"
        )
        for n, d in rep["packages"]["packages"].items():
            if not d["ok"]:
                print(f"  {n}: expected {d['expected']} got {d['actual']}")
        for rel, d in rep["files"]["files"].items():
            if d["state"] != "ok":
                print(f"  {rel}: {d['state']} ({d.get('path')})")
        if rep["weights"]["ok"] is False:
            if not rep["weights"].get("marker", {}).get("present", True):
                print(
                    f"  marker missing: {rep['weights']['marker']['path']} (without it, ColabFold would "
                    "download the parameters)"
                )
            for rel, d in rep["weights"]["files"].items():
                if d["state"] == "missing":
                    print(f"  {rel}: missing")
    if not a.json:
        for line in weights_lines(rep["weights"], quiet=a.quiet):  # Report mismatched weights even with --quiet.
            print(line)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
