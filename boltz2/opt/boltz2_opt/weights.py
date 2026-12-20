"""Download the Boltz-2 weights into DIR and check them against stock/PINS.json.

Files that are already there are kept and only checked.

    python -m boltz2_opt.weights DIR
"""

from __future__ import annotations

import os
import re
import shlex
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

PREFIX = "[boltz2-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CCD_FILE = "ccd.pkl"  # Fetched from upstream's `CCD_URL`, not by `download_boltz2`.


def upstream_route(cache_dir: str) -> Callable[[str], Optional[Callable[[], object]]]:
    """Return a function that maps a cache entry name to its upstream download call."""
    from boltz import main as upstream  # noqa: E402

    cache = Path(cache_dir)

    def download_boltz2():
        return upstream.download_boltz2(cache)

    def ccd():
        # Download the CCD as in upstream's main.py download_boltz1.
        return urllib.request.urlretrieve(upstream.CCD_URL, str(cache / CCD_FILE))

    written_by_download_boltz2 = {"mols.tar", "mols", "boltz2_conf.ckpt", "boltz2_aff.ckpt"}

    def route(name: str):
        if name in written_by_download_boltz2:
            return download_boltz2
        if name == CCD_FILE:
            return ccd
        return None

    return route


def routes_gate(cache_dir: str) -> List[str]:
    from . import stack

    os.environ["BOLTZ_CACHE"] = cache_dir
    return stack.cache_check()


def other_pins(pins: dict, pinned_file: str) -> dict:
    """Return {entry: sha256} for pinned entries other than `pinned_file`."""
    files = (pins.get("weights") or {}).get("files") or {}
    return {
        name: e.get("sha256")
        for name, e in files.items()
        if name != pinned_file and isinstance(e, dict) and re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256") or ""))
    }


def diff_mols_against_archive(cache_dir: str) -> tuple:
    """Return (changed, extra, n_missing) for the files in mols/ versus mols.tar."""
    from opt_core import weights_folder

    left, changed, missing = {path.name: path for path in Path(cache_dir, "mols").iterdir()}, [], 0
    with tarfile.open(os.path.join(cache_dir, "mols.tar")) as archive:
        for member in filter(tarfile.TarInfo.isfile, archive):
            if not (path := left.pop(os.path.basename(member.name), None)):
                missing += 1
            elif (
                path.is_symlink()
                and weights_folder.can_change(str(path))
                or path.read_bytes() != archive.extractfile(member).read()
            ):
                changed.append(path.name)
    return changed, sorted(left), missing


def fetch(
    cache_dir: str,
    entries: Optional[List[str]] = None,
    route: Optional[Callable[[str], Optional[Callable[[], object]]]] = None,
    matcher: Optional[Callable[[str], dict]] = None,
    gate: Optional[Callable[[str], List[str]]] = None,
    pinned_file: Optional[str] = None,
    out=None,
    others: Optional[dict] = None,
) -> int:
    """Download missing cache entries, then check presence and pinned checksums."""
    out = out or sys.stdout
    from . import stack

    if entries is None or matcher is None or gate is None or pinned_file is None:
        entries = list(stack.CACHE_FILES) if entries is None else entries
        # Recompute checksums instead of trusting cached values.
        matcher = (lambda d: stack.weights_status(d, refresh=True)) if matcher is None else matcher  # noqa: E731
        gate = routes_gate if gate is None else gate
        pinned_file = stack.WEIGHTS_FILE if pinned_file is None else pinned_file
        others = other_pins(stack.load_pins(), pinned_file) if others is None else others
    others = {} if others is None else others
    from opt_core import weights_folder

    cache_dir = weights_folder.for_install(PREFIX, cache_dir, entries)
    try:
        if route is None:
            route = upstream_route(cache_dir)
    except Exception as e:  # noqa: BLE001
        print(
            f"{PREFIX} FAILED: could not import boltz for its downloader: {type(e).__name__}: {e}", file=out, flush=True
        )
        return EXIT_FAIL
    for name in entries:
        target = os.path.join(cache_dir, name)
        if os.path.exists(target):
            print(f"{PREFIX} {name}: present", file=out, flush=True)
            continue
        print(f"{PREFIX} {name}: not found, fetching it with the boltz downloader", file=out, flush=True)
        call = route(name)
        if call is None:
            print(
                f"{PREFIX} FAILED: boltz does not provide a download source for {name}, a required cache entry "
                "that this step cannot fetch",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            with weights_folder.checked_urlretrieve(other_pins(stack.load_pins(), pinned_file="")):
                call()
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED fetching {name}: {type(e).__name__}: {e}", file=out, flush=True)
            print(f"{PREFIX} If a file in {cache_dir} is damaged, install into an empty folder.", file=out, flush=True)
            return EXIT_FAIL
        if not os.path.exists(target):
            print(f"{PREFIX} FAILED: {name} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    missing = gate(cache_dir)
    if missing:
        print(f"{PREFIX} ERROR: {'; '.join(missing)}", file=out, flush=True)
        return EXIT_FAIL
    w = matcher(cache_dir)
    digest = str(w.get("sha256") or "absent")
    if w.get("status") != "pinned":
        print(
            f"{PREFIX} ERROR: {pinned_file} under {cache_dir} has the wrong sha256: expected "
            f"{str(w.get('pinned_sha256'))[:16]}… (stock/PINS.json), got {digest[:16]}…. The file was left in place. "
            "Remove it and run this step again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    from .digest_memo import sha256_file

    off = []
    for name, want in others.items():
        got = sha256_file(os.path.join(cache_dir, name))
        weights_folder.record_check(os.path.join(cache_dir, name), got == want)
        if got != want:
            off.append(name)
            print(
                f"{PREFIX} {name}: wrong sha256, expected {want} (stock/PINS.json), got {got}. "
                "The file was left in place",
                file=out,
                flush=True,
            )
        else:
            print(f"{PREFIX} {name}: sha256 {got[:16]}… matches the expected checksum", file=out, flush=True)
    if off:
        print(
            f"{PREFIX} ERROR: {len(off)} of {len(others)} other cache entries under {cache_dir} do not match their "
            f"expected checksums: {', '.join(off)}. The files were left in place. Remove them and run this step again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    changed, extra, lacking = diff_mols_against_archive(cache_dir) if "mols.tar" in others else ((), (), 0)
    weights_folder.record_check(os.path.join(cache_dir, "mols"), not changed)
    if changed:
        print(
            f"{PREFIX} ERROR: {len(changed)} file(s) in {cache_dir}/mols differ from those in mols.tar, such as "
            f"{changed[0]}. The files were left in place. Move that directory away and install again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    if lacking:
        print(
            f"{PREFIX} WARNING: {lacking} file(s) of mols.tar are missing from {cache_dir}/mols. To unpack them, move "
            "that directory away and install again",
            file=out,
            flush=True,
        )
    if extra:
        print(
            f"{PREFIX} WARNING: {len(extra)} file(s) in {cache_dir}/mols are not in mols.tar and were not checked, "
            f"such as {extra[0]!r}. Keep them only if you trust their source",
            file=out,
            flush=True,
        )
    note = f"; {w['memo_note']}" if w.get("memo_note") else ""
    more = f"; {len(others)} other entries match their checksums ({', '.join(others)})" if others else ""
    print(
        f"{PREFIX} WEIGHTS OK: {len(entries)}/{len(entries)} entries found under {cache_dir} ({', '.join(entries)}). "
        f"{pinned_file} sha256 {digest[:16]}… matches the expected checksum{more}{note}. To use this cache: export "
        f"BOLTZ_CACHE={shlex.quote(cache_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m boltz2_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
