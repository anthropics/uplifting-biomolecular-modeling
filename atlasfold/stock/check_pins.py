"""Check that the upstream source in stock/src matches its hash in PINS.json.

Usage:
    python stock/check_pins.py [--weights DIR]

Exits 1 on a source mismatch. Weight hashes are printed for information only.
"""

import hashlib, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
EXCLUDED_DIRS = {"__pycache__", "build", "dist", ".eggs"}


def _skip_dir(name):
    return name in EXCLUDED_DIRS or name.endswith(".egg-info")


def tree_digest(root):
    h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(root)):  # Walk order must match the one used for the pinned hash.
        rel_dir = os.path.relpath(dp, root)
        if rel_dir != "." and any(_skip_dir(part) for part in rel_dir.split(os.sep)):
            continue
        for f in sorted(fn):
            if f.endswith(".pyc"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            h.update(rel.encode())
            h.update(hashlib.sha256(open(p, "rb").read()).digest())
    return h.hexdigest()


def main(argv):
    pins = json.load(open(os.path.join(here, "PINS.json")))
    d = tree_digest(os.path.join(here, "src"))
    want = pins["upstream"]["stock_src_tree_sha256"]
    ok = d == want
    print(f"stock/src checksum (sha256) {'OK' if ok else 'MISMATCH'} {d[:16]} (expected {want[:16]})")
    if "--weights" in argv:
        root = argv[argv.index("--weights") + 1]
        import runpy

        can_change = runpy.run_path(
            os.path.realpath(__file__ + "/../../../common/opt_core/opt_core/weights_folder.py")
        )["can_change"]
        for w in pins["weights"]:
            if not w["file"].endswith(".pth"):
                continue
            p = os.path.join(root, w["repo"].split("/")[1], w["file"])
            if not os.path.isfile(p):
                print("WEIGHTS not found (informational only):", p)
                continue
            if can_change(p):
                print("WEIGHTS not checked (the file is a link that may point elsewhere):", p)
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            good = h.hexdigest() == w["sha256"]
            print(
                f"WEIGHTS {'match PINS.json' if good else 'do not match PINS.json (informational only)'}: "
                f"{p} {h.hexdigest()[:16]}"
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
