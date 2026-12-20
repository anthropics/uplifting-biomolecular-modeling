#!/usr/bin/env python3
"""Install pinned upstream openfold3 and place its wheel and source tree in stock/.

Usage:
    python -I stock/install_upstream.py [--wheel FILE] [--src TARBALL] [--wheel-only]

The wheel is checked against stock/PINS.json and the source tree against the wheel. Pass --wheel and
--src on machines without network access.
"""

import argparse
import importlib.metadata as md
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("check_pins", os.path.join(HERE, "check_pins.py"))
CP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CP)

PREFIX = f"{CP.PREFIX[:-1]} install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def wheel_path(pins):
    return os.path.join(HERE, os.path.basename(pins["wheel"]["file"]))


def judge_wheel(path, pins):
    """Return (matches_pin, description) for a wheel file's sha256 and size."""
    want, size = pins["wheel"]["sha256"], pins["wheel"]["bytes"]
    got, n = CP.sha256_file(path), os.path.getsize(path)
    return (got == want and n == size), f"sha256 {got[:12]}…, {n} bytes"


def pip_download(requirement, dest):
    """Download one wheel from PyPI into `dest` and return its path."""
    r = subprocess.run(
        [
            sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary", ":all:", "--no-cache-dir", "-q",
            "-d", dest, requirement,
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"pip download {requirement} failed with exit code {r.returncode}: "
            f"{(r.stderr or r.stdout).strip().splitlines()[-1:]}"
        )
    got = [f for f in os.listdir(dest) if f.endswith(".whl")]
    if len(got) != 1:
        raise RuntimeError(
            f"pip download {requirement} produced {sorted(os.listdir(dest))}, expected exactly one wheel"
        )
    return os.path.join(dest, got[0])


def wheel(pins, source=None, download=pip_download, out=sys.stderr):
    """Place the pinned wheel in stock/ and return an exit code."""
    path, rel = wheel_path(pins), pins["wheel"]["file"]
    pinned = f"sha256 {pins['wheel']['sha256'][:12]}…, {pins['wheel']['bytes']} bytes, as listed in stock/PINS.json"
    if os.path.isfile(path):
        ok, seen = judge_wheel(path, pins)
        if ok:
            print(f"{PREFIX} WHEEL OK: {rel} is the expected wheel ({seen}), already present", file=out)
            return EXIT_OK
        print(
            f"{PREFIX} ERROR: {rel} does not match the expected wheel (found {seen}, expected "
            f"{pinned}). Remove it and re-run.",
            file=out,
        )
        return EXIT_FAIL
    tmp = tempfile.mkdtemp(prefix=".wheel-", dir=HERE)
    try:
        if source:
            if not os.path.isfile(source):
                print(f"{PREFIX} ERROR: --wheel file not found: {source}. Nothing was copied.", file=out)
                return EXIT_FAIL
            cand, how = source, f"copied from --wheel {source}"
        else:
            req = pins["wheel"]["pypi"]
            print(f"{PREFIX} fetching {rel} from PyPI ({req}) …", file=out)
            out.flush()
            try:
                cand = download(req, tmp)
            except Exception as e:  # noqa: BLE001
                print(
                    f"{PREFIX} FAILED: could not fetch {req} from PyPI ({type(e).__name__}: {e}). Without network "
                    f"access, fetch the wheel elsewhere ({pinned}) and run: run.sh install --wheel FILE",
                    file=out,
                )
                return EXIT_FAIL
            how = f"fetched from PyPI ({req})"
        ok, seen = judge_wheel(cand, pins)
        if not ok:
            print(
                f"{PREFIX} ERROR: {os.path.basename(cand)} ({how.split(' (')[0]}) does not match the expected wheel "
                f"(found {seen}, expected {pinned}). Nothing was copied.",
                file=out,
            )
            return EXIT_FAIL
        staged = os.path.join(tmp, os.path.basename(path) + ".staged")
        # Rename atomically to avoid leaving a partial wheel.
        shutil.copyfile(cand, staged)
        os.replace(staged, path)
        print(f"{PREFIX} WHEEL OK: {rel} is the expected wheel ({seen}), {how}", file=out)
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pip_install(path):
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", "-q", path],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"pip install --no-deps {os.path.basename(path)} failed with exit code {r.returncode}: "
            f"{(r.stderr or r.stdout).strip().splitlines()[-1:]}"
        )


def installed_version():
    try:
        return md.distribution("openfold3").version
    except md.PackageNotFoundError:
        return None


def distribution(pins, install=pip_install, version=installed_version, out=sys.stderr):
    """Install openfold3 from the pinned wheel unless it is already installed.

    An existing install is left for check_pins.py to verify.
    """
    have = version()
    if have is not None:
        print(f"{PREFIX} INSTALLED: openfold3 {have} is already installed, leaving it as is.", file=out)
        return EXIT_OK
    path = wheel_path(pins)
    print(f"{PREFIX} installing {pins['wheel']['file']} into this environment (pip install --no-deps) …", file=out)
    out.flush()
    try:
        install(path)
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {e}. The environment must have pip and be writable. See README.md.", file=out)
        return EXIT_FAIL
    have = version()
    if have != pins["openfold3_version"]:
        print(
            f"{PREFIX} FAILED: after pip install, found openfold3 {have!r}, expected {pins['openfold3_version']}",
            file=out,
        )
        return EXIT_FAIL
    print(f"{PREFIX} INSTALLED: openfold3 {have} from {pins['wheel']['file']}", file=out)
    return EXIT_OK


def archive_url(pins):
    return f"{pins['upstream']['repo'].rstrip('/')}/archive/{pins['upstream']['commit']}.tar.gz"


def url_download(url, dest):
    path = os.path.join(dest, "src.tar.gz")
    with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as fh:
        shutil.copyfileobj(r, fh, 1 << 20)
    return path


def extract_tree(tarball, dest):
    """Extract a tarball and rename its single top-level directory to `dest`.

    Raise if a member's path is outside that directory.
    """
    with tarfile.open(tarball, "r:*") as t:
        members = t.getmembers()
        tops = {m.name.split("/", 1)[0] for m in members if m.name not in ("", ".", "pax_global_header")}
        if len(tops) != 1:
            raise RuntimeError(
                f"{os.path.basename(tarball)} has {len(tops)} top-level entries "
                f"({sorted(tops)[:3]}), expected a single source directory"
            )
        top = tops.pop()
        root = os.path.realpath(os.path.join(dest, ".."))
        for m in members:
            if m.name == "pax_global_header":
                continue
            target = os.path.realpath(os.path.join(root, m.name))
            if not (
                target == os.path.realpath(os.path.join(root, top))
                or target.startswith(os.path.realpath(os.path.join(root, top)) + os.sep)
            ):
                raise RuntimeError(
                    f"{os.path.basename(tarball)} member {m.name!r} would extract outside the source directory"
                )
        kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        t.extractall(root, members=[m for m in members if m.name != "pax_global_header"], **kw)
    os.replace(os.path.join(root, top), dest)


def count_files(d):
    return sum(len(f) for _, _, f in os.walk(d))


def source(pins, tarball=None, download=url_download, out=sys.stderr):
    """Place upstream's source tree in stock/src, checked against the pinned wheel."""
    src, rel = os.path.join(HERE, "src"), pins["source"]["dir"]
    tag, commit = pins["upstream"]["tag"], pins["upstream"]["commit"]

    def checked():
        bad, d = CP.check_wheel_vs_source(pins)
        n = count_files(src)
        files = f"{n} files" + (
            ""
            if n == pins["source"].get("files")
            else f" (expected {pins['source'].get('files')} from stock/PINS.json)"
        )
        for b in bad:
            print(f"{PREFIX} NOT STOCK: {b}", file=out)
        return (not bad), f"{d['identical']}/{d['files']} packaged files identical to the expected wheel, {files}"

    if os.path.isdir(src):
        ok, seen = checked()
        if ok:
            print(
                f"{PREFIX} SOURCE OK: {rel} is the openfold3 source at tag {tag} (commit {commit[:8]}, "
                f"{seen}), already present",
                file=out,
            )
            return EXIT_OK
        print(
            f"{PREFIX} ERROR: {rel} does not match the expected source checkout ({seen}). Remove it and re-run.",
            file=out,
        )
        return EXIT_FAIL
    tmp = tempfile.mkdtemp(prefix=".src-", dir=HERE)
    try:
        if tarball:
            if not os.path.isfile(tarball):
                print(f"{PREFIX} ERROR: --src file not found: {tarball}. Nothing was extracted.", file=out)
                return EXIT_FAIL
            cand, how = tarball, f"extracted from --src {tarball}"
        else:
            url = archive_url(pins)
            print(f"{PREFIX} fetching {rel} from {url} …", file=out)
            out.flush()
            try:
                cand = download(url, tmp)
            except Exception as e:  # noqa: BLE001
                print(
                    f"{PREFIX} FAILED: could not fetch {url} ({type(e).__name__}: {e}). Without network access, fetch "
                    "it elsewhere and run: run.sh install --src TARBALL",
                    file=out,
                )
                return EXIT_FAIL
            how = f"fetched from {url}"
        staged = os.path.join(tmp, "src")
        try:
            extract_tree(cand, staged)
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED: could not extract {os.path.basename(cand)} ({type(e).__name__}: {e}). The "
                "source was not installed.",
                file=out,
            )
            return EXIT_FAIL
        os.replace(staged, src)  # The check reads stock/src, so move the extracted source there first.
        ok, seen = checked()
        if not ok:
            os.replace(src, staged)
            print(
                f"{PREFIX} ERROR: the {how.split(' ', 1)[0]} source does not match openfold3 at tag {tag} ({seen}). "
                "The source was not installed.",
                file=out,
            )
            return EXIT_FAIL
        print(
            f"{PREFIX} SOURCE OK: {rel} is the openfold3 source at tag {tag} (commit {commit[:8]}, {seen}), {how}",
            file=out,
        )
        return EXIT_OK
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None, out=sys.stderr):
    ap = argparse.ArgumentParser(prog="install_upstream.py", description=__doc__.splitlines()[0])
    ap.add_argument(
        "--wheel",
        default=None,
        metavar="FILE",
        help="Path to a local copy of the required openfold3 wheel, used instead of fetching it from PyPI.",
    )
    ap.add_argument(
        "--src",
        default=None,
        metavar="TARBALL",
        help=(
            "Path to a local copy of the openfold3 repository archive (.tar.gz) at the required commit, used instead "
            "of fetching it from the network."
        ),
    )
    ap.add_argument(
        "--wheel-only",
        action="store_true",
        help="Install the openfold3 wheel but not the source checkout in stock/src.",
    )
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_USAGE if e.code else EXIT_OK
    pins = CP.read_pins()
    for step in (
        lambda: wheel(pins, source=a.wheel, out=out),
        lambda: distribution(pins, out=out),
        None if a.wheel_only else (lambda: source(pins, tarball=a.src, out=out)),
    ):
        if step is None:
            continue
        rc = step()
        if rc != EXIT_OK:
            return rc
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
