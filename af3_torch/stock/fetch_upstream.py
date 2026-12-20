#!/usr/bin/env python3
"""Fetch the pinned xfold upstream archive into stock/ and verify its layout.

Usage:
    fetch_upstream.py [--archive FILE]

With --archive, use a local copy instead of downloading.
"""

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "[af3-torch-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CLI_MEMBER = "run_alphafold.py"  # Keep in sync with ARCHIVE_MEMBER in af3_torch_opt/stock_cli.py.


def load_pins():
    with open(os.path.join(HERE, "PINS.json"), encoding="utf-8") as f:
        return json.load(f)


def archive_path(pins):
    return os.path.join(HERE, pins["upstream"]["archive"]["file"])


def source_url(pins):
    u = pins["upstream"]
    return f"{u['repo'].rstrip('/')}/archive/{u['commit']}.tar.gz"


def judge(path, pins):
    """Check that `path` has the expected archive layout and return (ok, message)."""
    u = pins["upstream"]
    root = f"{u['name']}-{u['commit']}"
    try:
        with tarfile.open(path, "r:gz") as t:
            names = t.getnames()
    except (tarfile.TarError, OSError, EOFError) as e:
        return False, f"not a valid .tar.gz file ({e.__class__.__name__}: {e})"
    roots = sorted({n.split("/", 1)[0] for n in names})
    if roots != [root]:
        return False, f"expected one top-level directory, {root}/, but found {roots[:3]}"
    if f"{root}/{CLI_MEMBER}" not in names:
        return False, f"the archive does not contain {root}/{CLI_MEMBER}"
    n, want = os.path.getsize(path), u["archive"].get("bytes")
    size = f"{n} bytes" + (
        ""
        if want is None
        else (" (as expected)" if n == want else f" (expected {want}, but the size can vary with compression)")
    )
    return True, f"members={len(names)} root={root}/ {size}"


def fetch(url, dest, opener=urllib.request.urlopen):
    """Download url to dest through a .part file that is renamed on success."""
    part = dest + ".part"
    with opener(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(part, dest)


def main(argv=None, opener=urllib.request.urlopen, out=sys.stdout):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--archive", default=None, help="use this local copy of the archive instead of downloading it")
    a = ap.parse_args(argv)
    pins = load_pins()
    dest, url, rel = archive_path(pins), source_url(pins), "stock/" + pins["upstream"]["archive"]["file"]
    if os.path.isfile(dest):
        ok, words = judge(dest, pins)
        print(
            f"{PREFIX} UPSTREAM ARCHIVE {'present' if ok else 'REFUSED'} file={rel} {words}"
            + (
                ""
                if ok
                else (
                    f". Delete the file, then run 'bash run.sh install' to download {url}, or use a local copy with "
                    "'python stock/fetch_upstream.py --archive FILE'."
                )
            ),
            file=out,
            flush=True,
        )
        return EXIT_OK if ok else EXIT_FAIL
    tmpdir = tempfile.mkdtemp(prefix=".fetch_upstream.", dir=HERE)
    try:
        tmp = os.path.join(tmpdir, os.path.basename(dest))
        if a.archive:
            if not os.path.isfile(a.archive):
                print(f"{PREFIX} UPSTREAM ARCHIVE REFUSED --archive {a.archive}: file not found", file=out, flush=True)
                return EXIT_FAIL
            shutil.copyfile(a.archive, tmp)
            route = f"placed from={os.path.abspath(a.archive)}"
        else:
            try:
                fetch(url, tmp, opener)
            except (OSError, urllib.error.URLError) as e:
                print(
                    f"{PREFIX} UPSTREAM ARCHIVE FETCH FAILED url={url} ({e.__class__.__name__}: {e}). Could not "
                    f"download {rel}. Try again with network access, or download it on another machine and run "
                    "'python stock/fetch_upstream.py --archive FILE'.",
                    file=out,
                    flush=True,
                )
                return EXIT_FAIL
            route = f"fetched url={url}"
        ok, words = judge(tmp, pins)
        if not ok:
            print(
                f"{PREFIX} UPSTREAM ARCHIVE REFUSED {route} {words}. The archive was not installed.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        os.replace(tmp, dest)
        print(f"{PREFIX} UPSTREAM ARCHIVE {route} file={rel} {words}", file=out, flush=True)
        return EXIT_OK
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
