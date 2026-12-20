"""Download PXDesign checkpoints and the CCD cache into DIR and check their pinned hashes.

Missing checkpoints are hashed before they are moved into place.

Usage:
    python -m pxdesign_opt.weights DIR
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import socket
import sys
import time
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

PREFIX = "[pxdesign-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CKPT_SUBDIR, CCD_SUBDIR = "checkpoint", "ccd_cache"  # Used as PXDESIGN_CKPT_DIR and PROTENIX_DATA_ROOT_DIR.


def pinned_files(pins: dict) -> List[dict]:
    """List the pinned files, their hashes and sizes, with paths relative to DIR."""
    w = pins["weights"]
    out = [
        {
            "local": os.path.join(CKPT_SUBDIR, w["checkpoint"]["file"]),
            "sha256": w["checkpoint"]["sha256"],
            "bytes": w["checkpoint"].get("bytes", "?"),
        }
    ]
    req = w.get("required_in_dir") or {}
    for name, digest in req.get("files", {}).items():
        out.append(
            {
                "local": os.path.join(CKPT_SUBDIR, name),
                "sha256": digest,
                "bytes": (req.get("bytes") or {}).get(name, "?"),
            }
        )
    for name, digest in pins["ccd_cache"]["files"].items():
        out.append({"local": os.path.join(CCD_SUBDIR, name), "sha256": digest, "bytes": "?"})
    return out


def upstream_fetcher(root: str, model_name: str) -> Callable[[], object]:
    """Return a callable that runs upstream's downloader into `root`.

    Sets PROTENIX_DATA_ROOT_DIR before importing pxdesign, which reads it at import.
    """
    ckpt_dir, ccd_dir = os.path.join(root, CKPT_SUBDIR), os.path.join(root, CCD_SUBDIR)
    os.environ["PROTENIX_DATA_ROOT_DIR"] = ccd_dir
    from ml_collections.config_dict import ConfigDict  # noqa: E402
    from pxdesign.configs.configs_data import data_configs  # noqa: E402
    from pxdesign.utils import infer as upstream  # noqa: E402

    bound = os.path.realpath(os.path.dirname(data_configs["ccd_components_file"]))
    if bound != os.path.realpath(ccd_dir):
        raise RuntimeError(
            f"pxdesign.configs.configs_data uses the CCD cache at {bound}, expected {ccd_dir}. The module was "
            "imported before PROTENIX_DATA_ROOT_DIR was set in this process. Run this step in a new Python process: "
            "python -m pxdesign_opt.weights DIR"
        )
    configs = ConfigDict({"data": dict(data_configs), "load_checkpoint_dir": ckpt_dir, "model_name": model_name})
    return lambda: upstream.download_inference_cache(configs)


def digest(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check(root: str, files: List[dict]) -> Tuple[List[dict], float]:
    """Compare each file under `root` with its pinned sha256."""
    t0 = time.time()
    rows = []
    for f in files:
        p = os.path.join(root, f["local"])
        found = digest(p) if os.path.isfile(p) else "absent"
        rows.append({"local": f["local"], "sha256": found, "pinned": found == f["sha256"]})
    return rows, round(time.time() - t0, 1)


def prefetch_checkpoints(
    root: str,
    files: List[dict],
    retrieve: Optional[Callable[[str, str], object]] = None,
    url_for: Optional[Callable[[str], str]] = None,
    out=None,
) -> Optional[str]:
    """Download and verify missing checkpoints.

    Return None on success, else an error message.
    """
    from opt_core import weights_folder

    out = out or sys.stdout
    for f in files:
        final = os.path.join(root, f["local"])
        if os.path.dirname(f["local"]) != CKPT_SUBDIR or os.path.isfile(final):
            continue
        if url_for is None:
            from pxdesign.utils.infer import URL

            url_for = URL.__getitem__
        name = os.path.basename(f["local"])
        url = url_for(name[:-3] if name.endswith(".pt") else name)
        print(f"{PREFIX} {f['local']}: fetching {url}", file=out, flush=True)
        # Another install may be fetching the same file.
        with weights_folder.download_folder(final) as folder:
            (retrieve or urllib.request.urlretrieve)(url, part := os.path.join(folder, name + ".part"))
            found = digest(part)
            if found != f["sha256"]:
                os.replace(part, final + ".part")
                return (
                    f"{f['local']}.part: checksum mismatch, got sha256 {found}, expected {f['sha256']}. The file from "
                    f"{url} was left at {final}.part and was not loaded. Remove it and run this step again."
                )
            os.replace(part, final)
        print(f"{PREFIX} {f['local']}: checksum verified (sha256 {found[:16]}…)", file=out, flush=True)
    return None


def fetch(
    root: str,
    files: Optional[List[dict]] = None,
    fetcher: Optional[Callable[[], object]] = None,
    out=None,
    prefetch: Optional[Callable[..., Optional[str]]] = None,
) -> int:
    """Download missing files, then check every file against its pinned sha256."""
    out = out or sys.stdout
    if files is None or fetcher is None:
        from .options import read_pins

        pins = read_pins()
        files = files if files is not None else pinned_files(pins)
    # Also check copies under the unversioned names.
    undated = [dict(f, local=re.sub(r"\.v\d+(?=\.cif)", "", f["local"])) for f in files]
    undated = [f for f in undated if f not in files and os.path.lexists(os.path.join(root, f["local"]))]
    if any(f["local"].endswith(".pkl") for f in undated):
        files = files + undated
    from opt_core import weights_folder

    root = weights_folder.for_install(PREFIX, root, [f["local"] for f in files])
    for d in (CKPT_SUBDIR, CCD_SUBDIR):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    absent = []
    for f in files:
        state = "present" if os.path.isfile(os.path.join(root, f["local"])) else "fetching"
        print(
            f"{PREFIX} {f['local']}: {state}"
            + (f" ({f.get('bytes', '?')} bytes, using the original downloader)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "fetching":
            absent.append(f["local"])
    if absent:
        socket.setdefaulttimeout(300)  # Don't wait forever on a stalled server.
        try:
            if fetcher is None:
                fetcher = upstream_fetcher(root, pins["weights"]["model_name"])
                prefetch = prefetch_checkpoints if prefetch is None else prefetch
            refused = prefetch(root, files, out=out) if prefetch is not None else None
            if refused:
                print(f"{PREFIX} ERROR: {refused}", file=out, flush=True)
                return EXIT_FAIL
            with weights_folder.checked_urlretrieve({f["local"]: f["sha256"] for f in files}):
                fetcher()
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED fetching {', '.join(absent)}: {type(e).__name__}: {e}", file=out, flush=True)
            return EXIT_FAIL
        still = [a for a in absent if not os.path.isfile(os.path.join(root, a))]
        if still:
            print(
                f"{PREFIX} FAILED: {', '.join(still)} not found under {root} after the fetch. The PXDesign downloader "
                "does not provide a file listed in stock/PINS.json.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    rows, seconds = check(root, files)
    for r in rows:
        weights_folder.record_check(os.path.join(root, r["local"]), r["pinned"])
    bad = [r for r in rows if not r["pinned"]]
    for r in bad:
        print(f"{PREFIX} {r['local']}: checksum {r['sha256'][:16]}… does not match", file=out, flush=True)
    if bad:
        print(
            f"{PREFIX} ERROR: {len(bad)} of {len(rows)} files under {root} do not match the expected checksums: "
            f"{', '.join(r['local'] for r in bad)}. They were left in place. Move them away and run the install again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {len(rows)}/{len(files)} files under {root} match the expected checksums. To use them: "
        f"export PXDESIGN_CKPT_DIR={shlex.quote(os.path.join(root, CKPT_SUBDIR))} "
        f"PROTENIX_DATA_ROOT_DIR={shlex.quote(os.path.join(root, CCD_SUBDIR))}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m pxdesign_opt.weights DIR   (run.sh install --weights DIR; fills "
            "DIR/checkpoint and DIR/ccd_cache)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
