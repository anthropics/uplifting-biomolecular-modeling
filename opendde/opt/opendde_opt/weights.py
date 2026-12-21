"""Download the OpenDDE weights into DIR and check them against stock/PINS.json.

Usage:
    python -m opendde_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Callable, List, Optional

PREFIX = "[opendde-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CHECKPOINT = "checkpoint/opendde.pt"


def pinned_files(tree: str) -> List[dict]:
    """Return the pinned checkpoint and `common/` files as {local, sha256, bytes} dicts."""
    from . import stack

    p = stack.pins(tree)
    ck = p["checkpoint"]
    common = p["common"]
    assets = common["managed_assets"]
    out = [{"local": ck["file"], "sha256": ck["sha256"], "bytes": int(ck["bytes"])}]
    for name in common["files"]:
        out.append(
            {
                "local": common["dir"].rstrip("/") + "/" + name,
                "sha256": assets[name]["sha256"],
                "bytes": int(assets[name]["bytes"]),
            }
        )
    return out


def upstream_route() -> Callable[[str, str], Optional[Callable[[], object]]]:
    """Return a function that finds upstream's download call for a pinned file."""
    from urllib.parse import urlsplit
    from opendde.config import dependency_url as du
    from opendde.utils import download as dl

    by_name = {os.path.basename(urlsplit(u).path): key for key, u in du.URL.items() if key in du.MANAGED_ASSETS}
    fetch_one = dl._ensure_managed_asset  # noqa: SLF001

    def route(local: str, target: str):
        key = by_name.get(os.path.basename(local))
        return (lambda: fetch_one(key, target)) if key else None

    return route


def check(root: str, files: List[dict], tree: str) -> dict:
    """Compare each file's sha256 with its pin and collect mismatches."""
    import time
    from . import digest_memo, manifest

    t0 = time.time()
    unknown = []
    for f in files:
        p = os.path.join(root, f["local"])
        if f["local"] == CHECKPOINT:
            w = manifest.weights(root, tree, refresh=True)
            digest = w.get("checkpoint_sha256") or "absent"
        else:
            digest = digest_memo.sha256_file(p) if os.path.isfile(p) else "absent"
        if digest != f["sha256"]:
            unknown.append({"local": f["local"], "sha256": digest})
    return {
        "status": "unknown" if unknown else "pinned",
        "files": len(files),
        "unknown": unknown,
        "seconds": round(time.time() - t0, 1),
    }


def fetch(
    root: str,
    files: Optional[List[dict]] = None,
    route: Optional[Callable[[str, str], Optional[Callable[[], object]]]] = None,
    matcher: Optional[Callable[[str], dict]] = None,
    out=None,
) -> int:
    """Download missing files with upstream's downloader, then verify all sha256 hashes."""
    out = out or sys.stdout
    tree = None
    if files is None or matcher is None:
        from . import stack

        tree = stack.tree_root()
    if files is None:
        files = pinned_files(tree)
    from opt_core import weights_folder

    root = weights_folder.for_install(PREFIX, root, [w["local"] for w in files])
    if matcher is None:
        matcher = lambda d: check(d, files, tree)  # noqa: E731
    try:
        if route is None:
            route = upstream_route()
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
        return EXIT_FAIL
    for w in files:
        local = w["local"]
        target = os.path.join(root, local)
        state = "present" if os.path.isfile(target) else "fetching"
        print(
            f"{PREFIX} {local}: {state}"
            + (f" ({w.get('bytes', '?')} bytes, using the original downloader)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "present":
            continue
        call = route(local, target)
        if call is None:
            print(
                f"{PREFIX} FAILED: OpenDDE has no download entry for {local}, which is listed in stock/PINS.json",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            call()
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED fetching {local}: {type(e).__name__}: {e}. Any .{os.path.basename(local)}.*.part "
                "file next to it is left in place",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(f"{PREFIX} FAILED: {local} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    wid = matcher(root)
    for u in wid.get("unknown", []):
        print(f"{PREFIX} {u['local']}: checksum {u['sha256'][:16]}… does not match", file=out, flush=True)
    if wid.get("status") != "pinned":
        bad = [u["local"] for u in wid.get("unknown", [])]
        print(
            f"{PREFIX} ERROR: {len(bad)} of {wid.get('files', len(files))} files under {root} have an unexpected "
            f"checksum: {', '.join(bad)}. Remove them and re-run this step to fetch them again",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {wid.get('files', len(files))}/{len(files)} files under {root} match the expected "
        f"checksum (hashed in {wid.get('seconds', '?')} s). Run: export OPENDDE_ROOT_DIR={shlex.quote(root)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m opendde_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
