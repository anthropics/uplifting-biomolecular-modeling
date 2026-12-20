"""Download Borzoi model weights into a directory and verify their SHA-256 hashes.

Usage:
    python -m borzoi_opt.weights DIR
"""

from __future__ import annotations

import http.client
import os
import shlex
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

from . import kit

TAG = "[borzoi-opt install]"


def wired(pins: Optional[dict] = None) -> Dict[str, dict]:
    """Return pinned weight entries that have a URL and SHA-256 hash, keyed by relative path."""
    table = (pins if pins is not None else kit.pins())["weights"]
    return {rel: dict(e) for rel, e in table.items() if isinstance(e, dict) and e.get("url") and e.get("sha256")}


def download(url: str, dest: str, *, timeout: float = 60.0) -> None:
    """Download `url` to `dest` through a temporary `.part` file."""
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    Path(part).unlink(missing_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(part, "xb") as out:
        shutil.copyfileobj(resp, out, length=1 << 22)
    os.replace(part, dest)


def through_proc(path: Path) -> bool:
    """Return whether resolving `path` follows a symlink in /proc."""
    links = [(part.parent.resolve(strict=True), part.readlink()) for part in (path, *path.parents) if part.is_symlink()]
    return any(folder.is_relative_to("/proc") or through_proc(folder / target) for folder, target in links)


def fetch(
    directory: str,
    *,
    files: Optional[Dict[str, dict]] = None,
    fetch_one: Callable[[str, str], None] = download,
    out=print,
) -> int:
    """Fetch missing weight files into `directory`, verify each hash, and return an exit code."""
    files = wired() if files is None else files
    directory = Path(directory).absolute()  # Don't normalize the path, so it resolves as it will at run time.
    os.makedirs(directory, exist_ok=True)
    bad = []
    for rel, e in sorted(files.items()):
        dest = os.path.join(directory, rel)
        if found := os.path.isfile(dest):
            out(f"{TAG} found {rel}")
        else:
            out(f"{TAG} downloading {rel} from {e['url']} ({e.get('size_bytes', '?')} bytes)")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                fetch_one(e["url"], dest)
            except (OSError, http.client.HTTPException) as x:
                bad.append(rel)
                out(f"{TAG} ERROR: could not download {rel}: {type(x).__name__}: {x}")
                continue
        digest = kit.sha256_file(dest)
        if digest != e["sha256"]:
            bad.append(rel)
            advice = f"Move or delete {dest}, and rerun to download it again."
            if not found:  # Rename a bad download so nothing loads it.
                os.replace(dest, dest + ".part")
                advice = f"The download was renamed to {dest}.part. Rerun to download it again."
            out(f"{TAG} ERROR: {rel} has the wrong checksum (sha256 {digest}, expected {e['sha256']}). {advice}")
        elif through_proc(Path(dest)):
            bad.append(rel)
            out(
                f"{TAG} ERROR: {rel}: {dest} links through /proc, which is not supported. Use a "
                "regular copy of the file."
            )
        else:
            out(f"{TAG} verified {rel} (sha256 {digest[:16]}…)")
    if bad:
        out(
            f"{TAG} WEIGHTS NOT READY: {len(bad)} of {len(files)} file(s) could not be downloaded or "
            f"verified: {', '.join(bad)}"
        )
        return 1
    out(
        f"{TAG} WEIGHTS OK: {len(files)}/{len(files)} file(s) verified in {directory}. Use "
        + ", ".join(shlex.quote(os.path.join(directory, rel)) for rel in sorted(files))
        + " as <model_file> for `run.sh sad`."
    )
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m borzoi_opt.weights DIR", file=sys.stderr)
        return 2
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
