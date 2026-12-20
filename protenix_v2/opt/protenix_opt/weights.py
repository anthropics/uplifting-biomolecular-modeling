"""Download Protenix data caches into DIR, then verify them and the checkpoint by checksum.

Usage:
    python -m protenix_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Callable, List, Optional

PREFIX = "[protenix-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
ROOT_ENV = "PROTENIX_ROOT_DIR"


def wanted(pins: dict) -> List[str]:
    return [pins["checkpoint"]["file"]] + list((pins.get("data_caches") or {}).get("files") or {})


def upstream_route(root: str) -> Callable[[], None]:
    """Return a callable that runs upstream's downloader for the data caches in `root`.

    Upstream's `configs` modules read PROTENIX_ROOT_DIR at import, so call this in a fresh interpreter.
    """
    os.environ[ROOT_ENV] = root
    from configs import configs_data, configs_inference

    for mod in (configs_data, configs_inference):
        if os.path.realpath(str(mod.PROTENIX_ROOT_DIR)) != os.path.realpath(root):
            raise RuntimeError(
                f"{mod.__name__} was already imported with {ROOT_ENV}={mod.PROTENIX_ROOT_DIR!r}, expected {root!r}. "
                "Run this step in a new Python process."
            )
    from ml_collections.config_dict import ConfigDict
    from runner.inference import download_inference_cache
    from .manifest import CHECKPOINT_NAME
    import tempfile

    # An empty placeholder keeps upstream's downloader from fetching the checkpoint.
    standin = tempfile.mkdtemp(prefix="protenix-opt-ckptdir-")
    open(os.path.join(standin, CHECKPOINT_NAME + ".pt"), "wb").close()
    configs = ConfigDict(
        {
            "data": configs_data.data_configs,
            "use_template": True,
            "load_checkpoint_dir": standin,
            "model_name": CHECKPOINT_NAME,
        }
    )
    return lambda: download_inference_cache(configs)


def fetch(root: str, pins: dict, route: Optional[Callable[[], None]] = None, log=print) -> List[str]:
    """Fetch absent data caches and return the files still missing."""
    os.makedirs(root, exist_ok=True)
    absent = []
    for rel in wanted(pins):
        if os.path.isfile(os.path.join(root, rel)):
            log(f"{PREFIX} {rel}: already exists, will be kept and verified")
        elif rel == pins["checkpoint"]["file"]:
            if os.access(root, os.W_OK):
                os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            log(
                f"{PREFIX} {rel}: not found. The install command does not download it. If you have the weights and "
                f"may use them, save them as {os.path.join(root, rel)}"
            )
        else:
            absent.append(rel)
            log(f"{PREFIX} {rel}: not found, will be fetched with the Protenix downloader")
    if absent:
        try:
            if route is None:
                route = upstream_route(root)
            from opt_core import weights_folder

            # Leave no partial file if a download is interrupted. Checksums are verified afterward.
            with weights_folder.checked_urlretrieve({}):
                route()
        except Exception as e:  # noqa: BLE001
            log(f"{PREFIX} Failed to download the Protenix data caches: {type(e).__name__}: {e}")
    return [rel for rel in wanted(pins) if not os.path.isfile(os.path.join(root, rel))]


def check(root: str, pins: dict, log=print) -> List[str]:
    """Check each file against its pinned sha256 and return the absent or mismatched ones."""
    # Import `_core` first so that `opt_core` can be imported when it is not installed.
    from . import _core  # noqa: F401
    from . import manifest
    from opt_core import gates

    bad = []
    ws = manifest.weights_status(pins["checkpoint"]["sha256"], root_dir=root, refresh=True)
    log(f"{PREFIX} {ws['line']}")
    if ws.get("digest") != "pinned":
        bad.append(pins["checkpoint"]["file"])
    files = (pins.get("data_caches") or {}).get("files") or {}
    g = gates.verify_sums(root, {rel: e["sha256"] for rel, e in files.items()}, name="data_caches")
    for rel in g.details.get("missing", []):
        log(f"{PREFIX} {rel}: not found")
        bad.append(rel)
    for rel, d in (g.details.get("mismatched") or {}).items():
        log(
            f"{PREFIX} {rel}: checksum mismatch, expected sha256 {d['expected']} (data_caches in stock/PINS.json), "
            f"got {d['found']}. The file was left in place."
        )
        bad.append(rel)
    if g.ok:
        log(
            f"{PREFIX} Data caches verified: {g.details['checked']}/{g.details['listed']} files in "
            f"{os.path.join(root, 'common')} match the checksums in stock/PINS.json."
        )
    return bad


def main(argv: Optional[List[str]] = None, route: Optional[Callable[[], None]] = None, log=print) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m protenix_opt.weights DIR (or run.sh install --weights DIR). Fetches the "
            "Protenix data caches into DIR and verifies them and your checkpoint against stock/PINS.json. "
            f"Afterward, set {ROOT_ENV} to DIR.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    from .stack import pins as read_pins

    pins = read_pins()
    from opt_core import weights_folder

    root = weights_folder.for_install(PREFIX, argv[0], wanted(pins))
    n = len(wanted(pins))
    log(
        f"{PREFIX} Weights directory {root}: expecting {n} files (the checkpoint and data caches "
        "listed in stock/PINS.json). Missing data caches will be fetched with the Protenix "
        "downloader, then all files will be verified."
    )
    missing = fetch(root, pins, route=route, log=log)
    bad = check(root, pins, log=log)
    if missing or bad:
        if missing:
            log(
                f"{PREFIX} FAILED: {len(missing)} of {n} files not found in {root}: {missing}. Add them manually and "
                "rerun this step. Existing files will be kept and verified. See README.md."
            )
        off = [rel for rel in bad if rel not in missing]
        if off:
            log(f"{PREFIX} ERROR: {len(off)} of {n} files in {root} do not match the expected checksums: {off}")
        return EXIT_FAIL
    log(
        f"{PREFIX} WEIGHTS OK: {n}/{n} files in {root} match the checksums in stock/PINS.json. To use them, run: "
        f"export {ROOT_ENV}={shlex.quote(root)}"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
