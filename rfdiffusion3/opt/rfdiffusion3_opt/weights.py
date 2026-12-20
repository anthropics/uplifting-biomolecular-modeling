"""Download the RFdiffusion3 checkpoint with upstream's installer and verify its sha256.

Usage:
    python -m rfdiffusion3_opt.weights DIR
"""

from __future__ import annotations

import functools
import os
import shlex
import sys
from typing import Callable, List, Optional, Tuple

from ._emit import emit

PREFIX = "[rfdiffusion3-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def upstream_installer(pin: dict) -> Callable[[str], None]:
    """Return a function that downloads the pinned checkpoint with upstream's installer."""
    from foundry.inference_engines.checkpoint_registry import REGISTERED_CHECKPOINTS
    from foundry_cli.download_checkpoints import install_model

    name = pin["registry_name"]
    entry = REGISTERED_CHECKPOINTS.get(name)
    if entry is None:
        raise RuntimeError(
            f"the installed foundry has no checkpoint named {name!r}. Install the version listed in STOCK.md"
        )
    if entry.filename != pin["filename"] or entry.url != pin["url"]:
        raise RuntimeError(
            f"the installed foundry would download {entry.filename} from {entry.url}, but the kit expects "
            f"{pin['filename']} from {pin['url']}. Install the version listed in STOCK.md"
        )

    def fetch_into(directory: str) -> None:
        from pathlib import Path

        install_model(name, Path(directory))

    return fetch_into


def fetch(
    directory: str,
    pin: Optional[dict] = None,
    installer: Optional[Callable[[str], None]] = None,
    digest: Optional[Callable[[str], Tuple[str, str]]] = None,
    out=None,
) -> int:
    """Download the checkpoint if absent, then check its size and sha256."""
    from opt_core.weights_folder import checked_download

    from . import registry

    as_typed, directory = directory, registry.absolute(directory)
    os.makedirs(directory, exist_ok=True)
    if pin is None:
        pin = registry.pins()["checkpoint"]
    if digest is None:
        digest = functools.partial(registry.checkpoint_sha256, fresh=True)
    target = os.path.join(directory, pin["filename"])
    for path in target, os.path.join(as_typed, pin["filename"]):
        if why := registry.unsteady(path):
            emit(f"{PREFIX} ERROR: {path} {why}. Try again with an empty directory that has a simple path.", stream=out)
            return EXIT_FAIL
    state = "present" if os.path.isfile(target) else "fetching"
    emit(
        f"{PREFIX} {pin['filename']}: {state}" + (f" ({pin.get('bytes', '?')} bytes)" if state == "fetching" else ""),
        stream=out,
    )
    if state == "fetching":
        try:
            if installer is None:
                installer = upstream_installer(pin)
            if not os.path.isfile(target):  # Another install may have created the file in the meantime.
                checked_download(PREFIX, target, pin["sha256"], installer, directory)
        except BaseException as e:  # noqa: BLE001
            if isinstance(e, KeyboardInterrupt):
                raise
            emit(f"{PREFIX} ERROR: couldn't download {pin['filename']} ({type(e).__name__}: {e}).", stream=out)
            return EXIT_FAIL
        if not os.path.isfile(target):
            emit(f"{PREFIX} ERROR: the download didn't produce a valid file at {target}.", stream=out)
            return EXIT_FAIL
    size = os.path.getsize(target)
    if pin.get("bytes") is not None and size != pin["bytes"]:
        emit(
            f"{PREFIX} ERROR: {target} is {size} bytes, but should be {pin['bytes']}. Move or delete it, "
            "then run this command again.",
            stream=out,
        )
        return EXIT_FAIL
    sha, _ = digest(target)
    if sha != pin["sha256"]:
        emit(
            f"{PREFIX} ERROR: {target} has the wrong checksum (SHA-256 {sha[:16]}..., expected "
            f"{pin['sha256'][:16]}...). Move or delete it, then run this command again.",
            stream=out,
        )
        return EXIT_FAIL
    emit(
        f"{PREFIX} WEIGHTS OK: {pin['filename']} has the expected checksum. To use it, run: export "
        f"RFD3_CKPT={shlex.quote(target)}",
        stream=out,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        emit("usage: python -m rfdiffusion3_opt.weights DIR   (run.sh install --weights DIR)")
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
