"""Download Chai-1 weights with upstream's downloader and verify their pinned sha256 hashes.

DIR is used as `CHAI_DOWNLOADS_DIR`. Existing files are verified but not downloaded again.

Usage:
    python -m chai1_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Callable, List, Optional

PREFIX = "[chai1-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def upstream_route(downloads_dir: str) -> Callable[[str], Optional[Callable[[], object]]]:
    """Return a lookup from a weight file's relative path to its upstream download call."""
    os.environ["CHAI_DOWNLOADS_DIR"] = downloads_dir
    # Import after setting CHAI_DOWNLOADS_DIR, which `paths` reads at import time.
    from chai_lab.utils import paths  # noqa: E402

    root = os.path.realpath(str(paths.downloads_path))
    if root != os.path.realpath(downloads_dir):
        raise RuntimeError(
            f"chai_lab.utils.paths was imported before CHAI_DOWNLOADS_DIR was set, so it uses {root} instead of "
            f"{downloads_dir}. Run this step in a fresh interpreter (python -m chai1_opt.weights DIR)"
        )

    def esm():
        from chai_lab.data.dataset.embeddings.esm import ESM_URL

        return paths.download_if_not_exists(ESM_URL, paths.downloads_path.joinpath("esm", os.path.basename(ESM_URL)))

    def route(local: str):
        if local == "conformers_v1.apkl":
            return paths.cached_conformers.get_path
        if local.startswith("models_v2/") and local.endswith(".pt"):
            return lambda: paths.chai1_component(local.split("/", 1)[1])
        if local.startswith("esm/"):
            return esm
        return None

    return route


def fetch(
    downloads_dir: str,
    files: Optional[List[dict]] = None,
    route: Optional[Callable[[str], Optional[Callable[[], object]]]] = None,
    matcher: Optional[Callable[[str], dict]] = None,
    out=None,
) -> int:
    """Download missing weight files, then check each file's sha256 against the pins."""
    out = out or sys.stdout
    if files is None:
        from . import stack

        files = stack.pins()["weights"]["files"]
    from opt_core import weights_folder

    downloads_dir = weights_folder.for_install(PREFIX, downloads_dir, [w["local"] for w in files])
    if matcher is None:
        from . import stack

        matcher = lambda d: stack.weights_match(d, afresh=True)  # noqa: E731
    try:
        if route is None:
            route = upstream_route(downloads_dir)
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
        return EXIT_FAIL
    for w in files:
        local = w["local"]
        target = os.path.join(downloads_dir, local)
        state = "present" if os.path.isfile(target) else "fetching"
        print(
            f"{PREFIX} {local}: {state}"
            + (f" ({w.get('bytes', '?')} bytes, using the original downloader)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "present":
            continue
        call = route(local)
        if call is None:
            print(
                f"{PREFIX} FAILED: chai_lab provides no download function for {local}, which is listed in "
                "stock/PINS.json weights.files",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            weights_folder.checked_download(PREFIX, target, w["sha256"], call)
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED fetching {local}: {type(e).__name__}: {e}. Any *.download_tmp_* file next "
                "to it was left in place.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(f"{PREFIX} FAILED: {local} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    wid = matcher(downloads_dir)
    for u in wid.get("unknown", []):
        print(f"{PREFIX} {u['local']}: checksum {u['sha256'][:16]}… does not match", file=out, flush=True)
    if wid.get("status") != "pinned":
        bad = [u["local"] for u in wid.get("unknown", [])]
        print(
            f"{PREFIX} ERROR: {len(bad)} of {wid.get('files', len(files))} files under {downloads_dir} have an "
            f"unexpected checksum: {', '.join(bad)}. Remove them and re-run this step to fetch them again",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {wid.get('files', len(files))}/{len(files)} files under {downloads_dir} match the "
        f"expected checksums (hashing took {wid.get('seconds', '?')} s). Run: export "
        f"CHAI_DOWNLOADS_DIR={shlex.quote(downloads_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print(f"usage: python -m chai1_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
