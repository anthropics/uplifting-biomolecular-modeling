#!/usr/bin/env python3
"""Check an environment against the pins in stock/PINS.json.

Usage: check_pins.py [--py PYTHON] [--repo DIR] [--digest] [--json] [--quiet]

Version or XLA variable mismatches are reported but do not fail the check. The check fails if the
lock file, a working interpreter or any pinned upstream file is missing.
"""

import argparse
from urllib.parse import unquote
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


# Standard library only, so this runs without opt_core installed.
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pins():
    with open(os.path.join(HERE, "PINS.json"), encoding="utf-8") as f:
        return json.load(f)


def lock_path(pins):
    """Return the path of the requirements lock file named in PINS.json."""
    return os.path.join(os.path.dirname(HERE), pins["freeze"]["file"])


def freeze_versions(pins):
    out = {}
    with open(lock_path(pins), encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln.startswith(("#", "-")) or not ln:
                continue
            if " @ " in ln:  # Wheel pinned by URL, so take the version from its file name.
                name, url = (x.strip() for x in ln.split(" @ ", 1))
                out[name.lower().replace("_", "-")] = unquote(url.split("#", 1)[0].rsplit("/", 1)[-1]).split("-")[1]
            elif "==" in ln:
                name, ver = ln.split("==", 1)
                out[name.lower().replace("_", "-")] = ver
    return out


def check_files(pins):
    """Check that the lock file exists and whether the upstream archive is present.

    A missing archive is not an error, since unpack_src.sh can clone upstream instead.
    """
    res = {"ok": True, "files": {}}
    arc = pins["upstream"]["archive"]["file"]
    res["archive"] = "present" if os.path.isfile(os.path.join(HERE, arc)) else "absent"
    res["files"][arc] = (
        "ok"
        if res["archive"] == "present"
        else "absent (install clones upstream.repo at upstream.commit: stock/unpack_src.sh)"
    )
    ok = os.path.isfile(lock_path(pins))
    res["files"][pins["freeze"]["file"]] = "ok" if ok else "MISSING"
    res["ok"] &= ok
    return res


def interpreter_report(py, pins):
    if not py or not os.path.isfile(py):
        return {"ok": False, "python": py, "reason": "interpreter not found"}
    code = (
        "import json, sys, importlib.metadata as m\n"
        "names = json.loads(sys.argv[1])\n"
        "out = {}\n"
        "for n in names:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: out[n] = None\n"
        "print(json.dumps({'python': sys.version.split()[0], 'packages': out}))"
    )
    try:
        p = subprocess.run(
            [py, "-I", "-c", code, json.dumps(pins["check_packages"])], capture_output=True, text=True, timeout=120
        )
        got = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "python": py, "reason": f"{type(e).__name__}: {e}"}
    want = freeze_versions(pins)
    res = {"ok": True, "python": py, "python_version": got["python"], "packages": {}, "notes": [], "drift": []}
    exp_py = pins["image"]["python_version"]
    if got["python"] != exp_py:
        res["python_version_expected"] = exp_py
        if got["python"].split(".")[:2] != exp_py.split(".")[:2]:
            res["drift"].append(f"python={got['python']} (pinned {exp_py})")
        else:
            res["python_note"] = (
                f"python {got['python']} differs from the pinned {exp_py} in patch level only. Continuing."
            )
    for n in pins["check_packages"]:
        exp = want.get(n.lower().replace("_", "-"))
        entry = package_entry(n, exp, got["packages"].get(n))
        if entry.get("note"):
            res["notes"].append(entry["note"])
        if entry.get("drift"):
            res["drift"].append(entry["drift"])
        res["packages"][n] = entry
    res["met"] = not res["drift"]
    return res


# Packages whose build tag (such as +cpu) may differ from the lock's. Only the weights converter uses torch.
LOCAL_TAG_FREE = ("torch",)


def package_entry(name, expected, actual):
    """Compare one package's installed version with the lock's."""
    entry = {"expected": expected, "actual": actual, "met": actual == expected}
    if (
        not entry["met"]
        and name.lower() in LOCAL_TAG_FREE
        and expected
        and actual
        and actual.split("+", 1)[0] == expected.split("+", 1)[0]
    ):
        entry["met"] = True
        entry["note"] = (
            f"{name}={actual} is a different build of the pinned version ({expected}). It is only used to convert the "
            "weights, so results don't change."
        )
    elif not entry["met"]:
        entry["drift"] = f"{name}={actual or 'absent'} (pinned {expected})"
    return entry


MEMORY_POOL_VARS = ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_CLIENT_MEM_FRACTION")


def env_report(pins):
    """Compare the pinned XLA environment variables with the current environment."""
    res = {"ok": True, "vars": {}, "notes": [], "drift": []}
    for k, v in pins["image"]["env"].items():
        actual = os.environ.get(k)
        entry = {"expected": v, "actual": actual, "met": actual == v}
        if k in MEMORY_POOL_VARS and actual is not None and actual != v:
            entry["met"] = True
            entry["note"] = f"{k}={actual} differs from the default ({v}). This only affects memory use, not results."
            res["notes"].append(entry["note"])
        elif not entry["met"]:
            entry["drift"] = f"{k}={'unset' if actual is None else repr(actual)} (pinned {v!r})"
            res["drift"].append(entry["drift"])
        res["vars"][k] = entry
    res["met"] = not res["drift"]
    return res


def install_report(py, repo, pins):
    site = None
    if py and os.path.isfile(py):
        try:
            p = subprocess.run(
                [py, "-I", "-c", "import alphafold3, os; print(os.path.dirname(alphafold3.__file__))"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            site = p.stdout.strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else None
        except Exception:  # noqa: BLE001
            site = None
    res = {"repo": repo, "site": site, "files": {}}
    for rel in pins["stock_files"]:
        if rel.startswith("src/alphafold3/"):
            path = os.path.join(site, rel[len("src/alphafold3/") :]) if site else None
        else:
            path = os.path.join(repo, rel) if repo else None
        res["files"][rel] = "present" if path and os.path.isfile(path) else "missing"
    states = set(res["files"].values())
    res["install"] = states.pop() if len(states) == 1 else "mixed"
    return res


def digest_report(pins):
    root = os.environ.get("AF3_JAX_PARAMS_ROOT")
    res = {"root": root, "variants": {}}
    if not root:
        return res
    for v, spec in pins["variants"].items():
        p = os.path.join(root, v, spec["converted"]["file"])
        if not os.path.isfile(p):
            res["variants"][v] = {"present": False}
            continue
        s = sha256(p)
        res["variants"][v] = {
            "present": True,
            "sha256": s,
            "expected": spec["converted"]["sha256"],
            "ok": s == spec["converted"]["sha256"],
        }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Checks an environment against the tested versions in stock/PINS.json.")
    ap.add_argument("--py", default=None)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--digest", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--quiet", action="store_true", help="only print differences from the tested setup, unless the check fails"
    )
    a = ap.parse_args(argv)
    pins = load_pins()
    py = a.py or os.environ.get("AF3_JAX_PY") or pins["image"]["python"]
    repo = a.repo or os.environ.get("AF3_JAX_REPO") or pins["image"]["repo_dir"]
    rep = {
        "files": check_files(pins),
        "interpreter": interpreter_report(py, pins),
        "env": env_report(pins),
        "install": install_report(py, repo, pins),
    }
    if a.digest:
        rep["digest"] = digest_report(pins)
    ok = rep["files"]["ok"] and rep["interpreter"]["ok"] and rep["install"]["install"] == "present"
    drift = rep["interpreter"].get("drift", []) + rep["env"].get("drift", [])
    rep["ok"], rep["drift"], rep["met"] = ok, drift, bool(ok and not drift)
    if a.json:
        print(json.dumps(rep, indent=1, sort_keys=True))
    else:
        if rep["interpreter"].get("python_note"):
            print(f"[af3-jax-opt] NOTE {rep['interpreter']['python_note']}", file=sys.stderr)
        for note in rep["interpreter"].get("notes", []) + rep["env"].get("notes", []):
            print(f"[af3-jax-opt] NOTE {note}", file=sys.stderr)
        for d in drift:
            print(f"[af3-jax-opt] PINS drift {d} differs from the tested setup. Continuing anyway.", file=sys.stderr)
        if not (a.quiet and ok):
            print(
                f"[af3-jax-opt] PINS {'met' if rep['met'] else ('drift' if ok else 'NOT MET')} "
                f"files={'ok' if rep['files']['ok'] else 'MISSING'} interpreter="
                f"{('ok' if rep['interpreter'].get('met', True) else 'drift') if rep['interpreter']['ok'] else rep['interpreter'].get('reason') or 'unusable'} "
                f"env={'ok' if rep['env']['met'] else 'drift'} install={rep['install']['install']}"
            )
            if rep["files"]["archive"] == "absent":
                u = pins["upstream"]
                print(
                    f"[af3-jax-opt] PINS inventory upstream_archive=absent file=stock/{u['archive']['file']} "
                    f"source_route=clone repo={u['repo']} commit={u['commit'][:12]} (stock/unpack_src.sh)"
                )
            for n, d in rep["interpreter"].get("packages", {}).items():
                if not d["met"]:
                    print(f"  {n}: pinned {d['expected']} got {d['actual']}")
            for k, d in rep["env"]["vars"].items():
                if not d["met"]:
                    print(f"  {k}: pinned {d['expected']!r} got {d['actual']!r}")
            for rel, state in rep["install"]["files"].items():
                if state != "present":
                    print(f"  {rel}: {state} from the AlphaFold 3 installation")
            if a.digest:
                for v, d in rep["digest"]["variants"].items():
                    print(
                        f"  params {v}: "
                        f"{'ok' if d.get('ok') else ('absent' if not d.get('present') else 'differs ' + d['sha256'][:16])}"
                    )
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
