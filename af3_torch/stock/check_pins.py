#!/usr/bin/env python3
"""Check an environment against stock/PINS.json.

Checks package versions in the torch and JAX interpreters and, with --digest, the checkpoint in
$AF3_TORCH_PARAMS_DIR. A mismatched checkpoint still passes. Exits 0 on success, 3 otherwise.

Needs only the standard library.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pins():
    with open(os.path.join(HERE, "PINS.json"), encoding="utf-8") as f:
        return json.load(f)


def interpreter_report(py, packages, var):
    rep = {"python": py, "ok": True, "packages": {}}
    if not py:
        rep.update(ok=False, reason=f"{var} not set")
        return rep
    if not (os.path.isfile(py) and os.access(py, os.X_OK)):
        rep.update(ok=False, reason="not an executable interpreter")
        return rep
    code = (
        "import importlib.metadata as m, json, sys\n"
        "def v(n):\n"
        "    try: return m.version(n)\n"
        "    except m.PackageNotFoundError: return None\n"
        "print(json.dumps({'python': sys.version.split()[0], **{n: v(n) for n in sys.argv[1:]}}))"
    )
    try:
        out = subprocess.run([py, "-c", code, *packages], capture_output=True, text=True, timeout=120)
        got = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {}
        if out.returncode != 0:
            rep["reason"] = f"could not read package versions (exit code {out.returncode}): {out.stderr.strip()[-300:]}"
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        got = {}
        rep["reason"] = f"could not read package versions: {e}"
    rep["python_version"] = got.get("python")
    for n, want in packages.items():
        actual = got.get(n)
        ok = actual in (want, want + "+cu130")  # download.pytorch.org names the same build <version>+cu130.
        rep["packages"][n] = {"expected": want, "actual": actual, "ok": ok}
        rep["ok"] &= ok
    return rep


WEIGHT_SUFFIXES = (".bin.zst", ".bin")  # The af3_torch_opt package imports this script to find its checkpoint.


def resolve_checkpoint(root, pinned):
    """Return (path, error) for the checkpoint: the pinned file, else the first alphabetically."""
    if root and os.path.isfile(root):
        return root, None
    if not root or not os.path.isdir(root):
        return None, "missing"
    # Skip macOS ._ metadata files.
    cands = sorted(f for f in os.listdir(root) if f.endswith(WEIGHT_SUFFIXES) and not f.startswith("._"))
    if pinned in cands:
        return os.path.join(root, pinned), None
    if cands:
        return os.path.join(root, cands[0]), None
    return None, "missing"


def digest_report(pins):
    """Hash the checkpoint and classify it as pinned, unpinned or missing."""
    root = os.environ.get("AF3_TORCH_PARAMS_DIR")
    rep = {"params_dir": root, "variants": {}, "ok": True, "verdict": None, "sha256": None, "file": None}
    for v, spec in pins["variants"].items():
        path, none_verdict = resolve_checkpoint(root, spec["converted"]["file"])
        if path and not os.path.isfile(path):  # Treat a path that isn't a file, such as a broken symlink, as missing.
            path, none_verdict = None, "missing"
        got = sha256(path) if path else None
        nbytes = os.path.getsize(path) if path else None
        pinned = (
            got is not None and got == spec["converted"]["sha256"] and nbytes == spec["converted"].get("bytes", nbytes)
        )
        verdict = none_verdict or ("pinned" if pinned else "unpinned")
        rep["variants"][v] = {
            "file": path,
            "present": bool(path),
            "sha256": got,
            "bytes": nbytes,
            "expected": spec["converted"]["sha256"],
            "expected_bytes": spec["converted"].get("bytes"),
            "pinned": pinned,
            "verdict": verdict,
            "ok": verdict in ("pinned", "unpinned"),
        }
        rep["ok"] &= rep["variants"][v]["ok"]
        rep["verdict"], rep["sha256"], rep["file"] = verdict, got, path
    return rep


def digest_word(d):
    v = d["verdict"]
    return (
        f"{'pinned' if v == 'pinned' else 'UNPINNED'}:{d['sha256'][:12]}" if v in ("pinned", "unpinned") else v.upper()
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--torch-py", default=None)
    ap.add_argument("--jax-py", default=None)
    ap.add_argument("--digest", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    pins = load_pins()
    torch_py = a.torch_py or os.environ.get("AF3_TORCH_PY")
    jax_py = a.jax_py or os.environ.get("AF3_TORCH_JAX_PY")
    rep = {
        "interpreters": {
            "torch_python": interpreter_report(torch_py, pins["check_packages"]["torch_python"], "AF3_TORCH_PY"),
            "jax_python": interpreter_report(jax_py, pins["check_packages"]["jax_python"], "AF3_TORCH_JAX_PY"),
        }
    }
    ok = all(r["ok"] for r in rep["interpreters"].values())
    if a.digest:
        rep["digest"] = digest_report(pins)
        ok = ok and rep["digest"]["ok"]
    rep["ok"] = ok
    if a.digest and rep["digest"]["verdict"] == "unpinned":  # Use stderr under --json so the report stays parseable.
        print(
            f"[af3-torch-opt] weights sha256={rep['digest']['sha256'][:12]} UNPINNED — these weights can be used, but "
            "they are not the ones this package was tested with",
            file=sys.stderr if a.json else sys.stdout,
            flush=True,
        )
    if a.json:
        print(json.dumps(rep, indent=1, sort_keys=True))
    elif not (a.quiet and ok):
        I = rep["interpreters"]
        print(
            f"[af3-torch-opt] PINS {'ok' if ok else 'NOT MET'} "
            f"torch_py={'ok' if I['torch_python']['ok'] else I['torch_python'].get('reason') or 'MISMATCH'} "
            f"jax_py={'ok' if I['jax_python']['ok'] else I['jax_python'].get('reason') or 'MISMATCH'}"
            + (f" digest={digest_word(rep['digest'])}" if a.digest else "")
        )
        for which, r in I.items():
            for n, d in r.get("packages", {}).items():
                if not d["ok"]:
                    print(f"  {which} {n}: expected {d['expected']} got {d['actual']}")
        if a.digest:
            for v, d in rep["digest"]["variants"].items():
                print(
                    f"  params {v}: "
                    f"{'ok' if d['ok'] else ('absent' if not d['present'] else 'MISMATCH ' + d['sha256'][:16])}"
                )
        u = pins["upstream"]
        if not os.path.isfile(os.path.join(HERE, u["archive"]["file"])):
            print(
                f"[af3-torch-opt] PINS inventory upstream_archive=absent file=stock/{u['archive']['file']} (only "
                "`run.sh stock` needs it; `run.sh install` downloads it from "
                f"{u['repo']}/archive/{u['commit']}.tar.gz)"
            )
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
