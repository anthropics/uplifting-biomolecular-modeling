"""Download Caliby weights with upstream's downloader and verify pinned sha256 hashes.

Usage:
    python -m caliby_opt.weights DIR
"""

from __future__ import annotations

import os
import re
import shlex
import stat
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PREFIX = "[caliby-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CKPT_DIR, PROTPARDELLE_DIR = "caliby/", "protpardelle-1c/"
COMPANION_DIRS = ("proteinmpnn",)  # Extra weight directories to fetch, with no pinned files.

Route = Callable[[str, dict], Optional[Callable[[], object]]]


def upstream_route(weights_dir: str, out=None) -> Tuple[Route, List[Tuple[str, Callable[[], object]]]]:
    """Build the download functions for the pinned files and `COMPANION_DIRS`.

    Sets `MODEL_PARAMS_DIR` and clears `HF_HUB_OFFLINE` before importing upstream's downloader.
    """
    out = out or sys.stdout
    os.environ["MODEL_PARAMS_DIR"] = weights_dir
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if os.environ.pop("HF_HUB_OFFLINE", None) not in (None, "", "0"):
        print(
            f'{PREFIX} HF_HUB_OFFLINE is ignored for this step, since it would block a download', file=out, flush=True
        )
    if os.environ.pop("TRANSFORMERS_OFFLINE", None) not in (None, "", "0"):
        print(
            f"{PREFIX} TRANSFORMERS_OFFLINE is ignored for this step, since it would block a download",
            file=out,
            flush=True,
        )
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None and getattr(hub, "HF_HUB_OFFLINE", False):
        raise RuntimeError(
            'huggingface_hub was already imported in offline mode. Download the weights in a new process: '
            'python -m caliby_opt.weights DIR'
        )
    from caliby import weights as up  # noqa: E402  # Import here so upstream sees the environment set above.

    def pinned(rel, info, download, *args):
        """Download `rel`, refetching the pinned revision on a hash mismatch."""
        from . import stack

        download(*args)
        if stack.sha256_file(os.path.join(weights_dir, rel)) != info["sha256"]:
            from huggingface_hub import hf_hub_download

            pins = stack.pins()["weights"]
            hf_hub_download(
                pins["hf_repo"], rel, revision=pins["hf_revision"], local_dir=weights_dir, force_download=True
            )

    def route(rel: str, info: dict):
        name = info.get("ckpt")
        if rel.startswith(CKPT_DIR) and name:
            if up.MODEL_REGISTRY.get(name) != rel:
                return None  # Upstream's registry does not map this name to this file.
            return lambda: pinned(rel, info, up.resolve_ckpt_path, name)
        if rel.startswith(PROTPARDELLE_DIR):
            return lambda: pinned(rel, info, up.ensure_dir, os.path.join(weights_dir, PROTPARDELLE_DIR.rstrip("/")))
        return None

    companions = [(d + "/", (lambda d=d: up.ensure_dir(os.path.join(weights_dir, d)))) for d in COMPANION_DIRS]
    return route, companions


def _links(path: Path) -> List[Path]:
    first = [
        part.parent.resolve(strict=True) / part.name
        for part in (path, *path.parents)
        if stat.S_ISLNK(part.lstat().st_mode)
    ]
    return first + [later for link in first for later in _links(link.parent / link.readlink())]


def _misleading(path: Path) -> Optional[str]:
    """Return why `path` is unsupported, or None."""
    try:
        links = _links(path)
        text = os.fsencode("/".join([str(path), *map(os.readlink, links)]))
    except OSError as error:
        return f"has symlinks that can't be resolved ({error.strerror})"
    if re.search(rb"\$[\w{]", text):
        return "has a '$' in its path or in a symlink's target"
    return (
        "goes through a symlink in /proc, which differs between processes"
        if any(link.is_relative_to("/proc") for link in links)
        else None
    )


def fetch(
    weights_dir: str,
    files: Optional[Dict[str, dict]] = None,
    route: Optional[Route] = None,
    companions: Optional[List[Tuple[str, Callable[[], object]]]] = None,
    hasher: Optional[Callable[[str], Optional[str]]] = None,
    out=None,
) -> int:
    """Fetch missing weights, then check the sha256 of every pinned file."""
    out = out or sys.stdout
    # Avoid abspath(), which mishandles '..' after a symlink.
    weights_dir = str(Path(os.path.expanduser(weights_dir)).absolute())
    os.makedirs(weights_dir, exist_ok=True)
    if files is None or hasher is None:
        from . import stack

        files = stack.pins()["weights"]["files"] if files is None else files
        hasher = stack.sha256_file if hasher is None else hasher
    try:
        if route is None:
            route, ups = upstream_route(weights_dir, out)
            companions = ups if companions is None else companions
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
        return EXIT_FAIL
    companions = companions or []
    for rel, info in files.items():
        target = os.path.join(weights_dir, rel)
        state = "present" if os.path.isfile(target) else "fetching"
        print(
            f"{PREFIX} {rel}: {state}"
            + (f" ({info.get('size_bytes', '?')} bytes, upstream's downloader)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "present":
            continue
        call = route(rel, info)
        if call is None:
            print(
                f'{PREFIX} FAILED: The installed Caliby cannot download {rel}, which is listed in stock/PINS.json. '
                'Check that you have the required version (see STOCK.md).',
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            call()
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED fetching {rel}: {type(e).__name__}: {e}", file=out, flush=True)
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(
                f'{PREFIX} FAILED: {target} is still missing after the download. Check your network '
                'connection and try again.',
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    for name, call in companions:
        d = os.path.join(weights_dir, name)
        state = "present" if os.path.isdir(d) else "fetching"
        print(f'{PREFIX} {name}: {state} (needed for ensemble32; its contents are not verified)', file=out, flush=True)
        if state == "present":
            continue
        try:
            call()
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED fetching {name}: {type(e).__name__}: {e}", file=out, flush=True)
            return EXIT_FAIL
        if not os.path.isdir(d):
            print(
                f'{PREFIX} FAILED: {d} is still missing after the download. Check your network '
                'connection and try again.',
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    bad = []
    for rel, info in files.items():
        if reason := _misleading(path := Path(weights_dir, rel)):
            print(
                f"{PREFIX} FAILED: {path} {reason}. A run could load a different file from the one checked here. Pass "
                "another directory to --weights, either empty or with real copies of the files.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        digest = hasher(os.path.join(weights_dir, rel)) or "absent"
        if digest != info["sha256"]:
            bad.append(rel)
            print(f"{PREFIX} {rel}: checksum {digest[:16]}…, expected {info['sha256'][:16]}…", file=out, flush=True)
    if bad:
        print(
            f"{PREFIX} FAILED: {len(bad)} of {len(files)} files in {weights_dir} do not match the checksums in "
            f"stock/PINS.json: {', '.join(bad)}. Delete them and run this command again to download new copies.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} files verified in {weights_dir} (other files there aren't "
        f"checked). To use them, run: export MODEL_PARAMS_DIR={shlex.quote(weights_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m caliby_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
