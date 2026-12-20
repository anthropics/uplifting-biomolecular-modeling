"""Download the pinned RFdiffusion checkpoints into a directory and verify their SHA-256.

Files already present are kept and only checked. A mismatched download is discarded. A mismatched
existing file is reported, not deleted.

    bash run.sh install --weights DIR
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import pathlib
import shlex
import stat
import sys
import urllib.request
from typing import Callable, Dict, List, Optional

from .report import TAG

PREFIX = "[" + TAG + " install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
URL_KEY = "url_kit_installer"
PART_SUFFIX = ".part"


def pinned_files(pins: Optional[dict] = None) -> List[Dict[str, object]]:
    if pins is None:
        from . import stack

        pins = stack.pins()
    table = pins.get("weights") or {}
    return [
        {"name": name, "sha256": e["sha256"], "size_bytes": e.get("size_bytes"), "url": e.get(URL_KEY)}
        for name, e in table.items()
        if isinstance(e, dict) and e.get("sha256")
    ]


def transfer(url: str, dest: str, chunk: int = 1 << 20, sha256: Optional[str] = None) -> None:
    part, digest = f"{dest}.{os.urandom(4).hex()}{PART_SUFFIX}", hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "xb") as fh:
            for block in iter(lambda: r.read(chunk), b""):
                fh.write(block)
                digest.update(block)
        if sha256 and digest.hexdigest() != sha256:
            raise ValueError("the download does not match the expected checksum, so it was discarded. Try again.")
        os.replace(part, dest)
    finally:
        pathlib.Path(part).unlink(missing_ok=True)


def plain_links(path: str) -> bool:
    """Return whether every symlink along absolute `path` can be followed and none is in /proc."""
    parent = os.path.dirname(path)
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            folder = os.path.realpath(parent, strict=True)
            if (folder + "/").startswith("/proc/") or not plain_links(os.path.join(folder, os.readlink(path))):
                return False
        return parent == path or plain_links(parent)
    except (OSError, RecursionError):
        return False


def fetch(
    weights_dir: str,
    files: Optional[List[Dict[str, object]]] = None,
    fetcher: Optional[Callable[[str, str], None]] = None,
    hasher: Optional[Callable[[str], str]] = None,
    out=None,
) -> int:
    """Fetch missing checkpoints, then check each file's size and SHA-256 against the pins."""
    out = out or sys.stderr
    weights_dir = str(pathlib.Path(weights_dir).absolute())  # Unlike abspath, this keeps '..' components.
    if "${" in weights_dir:
        print(f"{PREFIX} FAILED: the path {weights_dir!r} must not contain '${{'.", file=out)
        return EXIT_FAIL
    os.makedirs(weights_dir, exist_ok=True)
    from . import stack

    files = pinned_files(stack.pins()) if files is None else files
    hasher = hasher or stack._check_pins_module().sha256_file
    if not files:
        print(f"{PREFIX} FAILED: stock/PINS.json lists no checkpoints.", file=out)
        return EXIT_FAIL
    for f in files:
        path = os.path.join(weights_dir, str(f["name"]))
        if os.path.isfile(path):
            print(f"{PREFIX} {f['name']}: present", file=out)
            continue
        if not f.get("url"):
            print(
                f"{PREFIX} FAILED: {f['name']} is not in {weights_dir}, and stock/PINS.json has no URL for it.",
                file=out,
            )
            return EXIT_FAIL
        print(
            f"{PREFIX} {f['name']}: "
            f"downloading{' (%d bytes)' % f['size_bytes'] if f.get('size_bytes') else ''} from {f['url']}",
            file=out,
        )
        out.flush()
        try:
            (fetcher or functools.partial(transfer, sha256=f["sha256"]))(str(f["url"]), path)
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED to download {f['name']}: {type(e).__name__}: {e}", file=out)
            return EXIT_FAIL
    files = files + [
        dict(name=name, sha256=digest)
        for name, digest in stack.pins()["other_weights"].items()
        if os.path.lexists(os.path.join(weights_dir, name))
    ]
    bad = []
    for f in files:
        path = os.path.join(weights_dir, str(f["name"]))
        if not os.path.isfile(path):
            bad.append(f"{f['name']} (missing, or not a regular file)")
            continue
        if not plain_links(path):
            bad.append(f"{f['name']} (its symbolic links go through /proc or can't be followed)")
            continue
        size = os.path.getsize(path)
        if f.get("size_bytes") and size != f["size_bytes"]:
            bad.append(f"{f['name']} ({size} bytes, expected {f['size_bytes']})")
            continue
        digest = hasher(path)
        if digest != f["sha256"]:
            bad.append(f"{f['name']} (sha256 {digest[:16]}..., expected {str(f['sha256'])[:16]}...)")
    for f in files:  # Mark the files that failed, so that later runs warn about them.
        with contextlib.suppress(OSError):
            mark = os.path.join(weights_dir, f"{f['name']}{stack.UNVERIFIED}")
            if any(b.startswith(f"{f['name']} (") for b in bad):
                open(mark, "x").close()
            elif not os.lstat(mark).st_size:
                os.remove(mark)
    if bad:
        print(
            f"{PREFIX} FAILED: {len(bad)} of {len(files)} checkpoints in {weights_dir} could not be verified: "
            f"{'; '.join(bad)}. Move them out of that directory and run this command again.",
            file=out,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} checkpoints verified "
        f"({', '.join(str(f['name']) for f in files)}). To use them, run: export WEIGHTS={shlex.quote(weights_dir)}",
        file=out,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    from ._core_gate import gate
    from .report import TAG as _TAG

    gate(__file__, tag=_TAG)  # Check the opt_core pin before importing opt_core.
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: bash run.sh install --weights DIR", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
