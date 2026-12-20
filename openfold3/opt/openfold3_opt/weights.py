"""Download the pinned OpenFold3 checkpoint into DIR and verify its sha256.

Usage:
    python -m openfold3_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Callable, List, Optional, Tuple

PREFIX = "[openfold3-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def s3_bucket_key(url: str) -> Optional[Tuple[str, str]]:
    """Return (bucket, key) for a virtual-hosted S3 URL, else None."""
    from urllib.parse import urlparse

    u = urlparse(url)
    host = (u.hostname or "").lower()
    if u.scheme != "https" or not host.endswith(".amazonaws.com") or ".s3" not in host or not u.path.lstrip("/"):
        return None
    return host.split(".s3", 1)[0], u.path.lstrip("/")


def upstream_route(
    download_dir: str, s3_download=None, https_download=None
) -> Callable[[dict], Optional[Callable[[], object]]]:
    """Return a function that maps a pinned file entry to a download callable."""
    from pathlib import Path

    if s3_download is None:
        from openfold3.core.utils.s3 import download_s3_file as s3_download

    if https_download is None:

        def https_download(url: str, path: str) -> None:
            import shutil, urllib.request

            # Download to a temporary file, then rename it into place.
            with urllib.request.urlopen(url) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(path + ".part", path)

    def route(entry: dict):
        url = entry.get("url")
        target = os.path.join(download_dir, entry["local"])
        if not url:
            return None
        bk = s3_bucket_key(url)
        if bk is not None:
            return lambda: s3_download(bk[0], bk[1], Path(target))
        return lambda: https_download(url, target)

    return route


def pinned_matcher(home: Optional[str] = None) -> Callable[[str, List[dict]], dict]:
    """Return a function that hashes each pinned file and lists mismatches."""
    import time
    from . import stack

    def matcher(d: str, files: List[dict]) -> dict:
        t0 = time.time()
        unknown = []
        for f in files:
            rec = stack.weights_gate(os.path.join(d, f["local"]), home, hash_it=True, refresh=True)
            if not rec["is_pinned"]:
                unknown.append({"local": f["local"], "sha256": rec["sha256"] or "absent"})
        return {
            "status": "unknown" if unknown else "pinned",
            "files": len(files),
            "unknown": unknown,
            "seconds": round(time.time() - t0, 1),
        }

    return matcher


def pinned_files(home: Optional[str] = None) -> List[dict]:
    from . import env as _env

    w = _env.pins(home or _env.tree_home())["weights"]
    return [{"local": w["file"], "sha256": w["sha256"], "url": w.get("url")}]


def fetch(
    download_dir: str,
    files: Optional[List[dict]] = None,
    route: Optional[Callable[[str], Optional[Callable[[], object]]]] = None,
    matcher: Optional[Callable[[str, List[dict]], dict]] = None,
    out=None,
) -> int:
    """Download missing files, then verify every file's checksum."""
    out = out or sys.stdout
    if files is None:
        files = pinned_files()
    from opt_core import weights_folder

    download_dir = weights_folder.for_install(PREFIX, download_dir, [w["local"] for w in files])
    if matcher is None:
        matcher = pinned_matcher()
    try:
        if route is None:
            route = upstream_route(download_dir)
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
        return EXIT_FAIL
    for w in files:
        local = w["local"]
        target = os.path.join(download_dir, local)
        state = "present" if os.path.isfile(target) else "fetching"
        print(
            f"{PREFIX} {local}: {state}"
            + (f" from {w.get('url')} (using openfold3.core.utils.s3)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "present":
            continue
        call = route(w)
        if call is None:
            print(
                f"{PREFIX} FAILED: stock/PINS.json has no url for {local}, so it cannot be fetched",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            weights_folder.checked_download(PREFIX, target, w["sha256"], call)
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED fetching {local}: {type(e).__name__}: {e}. Any partial file was left in place.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(f"{PREFIX} FAILED: {local} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    wid = matcher(download_dir, files)
    for u in wid.get("unknown", []):
        print(f"{PREFIX} {u['local']}: checksum {u['sha256'][:16]}… does not match", file=out, flush=True)
    if wid.get("status") != "pinned":
        bad = [u["local"] for u in wid.get("unknown", [])]
        print(
            f"{PREFIX} ERROR: {len(bad)} of {wid.get('files', len(files))} files in {download_dir} do not match the "
            f"expected checksum (stock/PINS.json weights): {', '.join(bad)}. The files were left in place. Remove "
            "them and run this step again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    ckpt = os.path.join(download_dir, files[0]["local"]) if files else download_dir
    print(
        f"{PREFIX} WEIGHTS OK: {wid.get('files', len(files))}/{len(files)} files in {download_dir} match the expected "
        f"checksum (checked in {wid.get('seconds', '?')} s). Run: export OPENFOLD3_CKPT={shlex.quote(ckpt)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m openfold3_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
