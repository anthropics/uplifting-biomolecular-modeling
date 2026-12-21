"""Install and verify the pinned checkpoint and Chemical Component Dictionary (CCD).

Without the full CCD, upstream uses the subset bundled with biotite. Files that fail verification
are not deleted.

Usage:
    python -m openfold3_ob0_opt.weights --ccd [FILE] | DIR
"""

from __future__ import annotations

import os
import shlex
import sys
from typing import Callable, Optional, Tuple

PREFIX = "[openfold3_ob0-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def upstream_ccd() -> Tuple[str, Callable[[], object]]:
    """Return biotite's CCD path and upstream's call that writes the full CCD there."""
    import biotite.setup_ccd
    from openfold3.setup_openfold import setup_biotite_ccd

    path = biotite.setup_ccd.OUTPUT_CCD
    return str(path), (lambda: setup_biotite_ccd(ccd_path=path, force_download=False))


def place_file(src: str, dst: str) -> None:
    """Copy `src` to `dst` atomically, creating the parent directory as upstream's download_s3_file does."""
    import shutil

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".part"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def ccd(home: Optional[str] = None, located=None, hasher=None, out=None, source: Optional[str] = None) -> int:
    """Install the pinned CCD if needed, then verify its SHA-256 and size.

    If `source` is given, verify and copy that file instead of downloading.
    """
    out = out or sys.stdout
    from . import env as _env, manifest as _manifest

    home = home or _env.tree_home()
    pin = _env.pins(home).get("ccd") or {}
    if not pin.get("sha256") or not pin.get("bytes"):
        print(f"{PREFIX} FAILED: stock/PINS.json has no ccd sha256 or bytes entry to check against", file=out)
        return EXIT_FAIL
    hasher = hasher or (lambda p: _manifest.sha256_file(p, strict=True, home=home))
    try:
        path, place = (located or upstream_ccd)()
    except Exception as e:  # noqa: BLE001
        print(
            f"{PREFIX} FAILED: could not load the OpenFold3 CCD setup ({type(e).__name__}: {e}). Install the required "
            "environment first (see README.md).",
            file=out,
        )
        return EXIT_FAIL
    pinned = f"sha256 {pin['sha256'][:12]}…, {pin['bytes']} bytes; stock/PINS.json ccd"

    def at_pin(p: str) -> Tuple[bool, str, Optional[str]]:
        if not os.path.isfile(p):
            return False, "absent", None
        size = os.path.getsize(p)
        digest = hasher(p)
        return (digest == pin["sha256"] and size == pin["bytes"]), f"sha256 {digest[:12]}…, {size} bytes", digest

    src = None
    if source is not None:
        src = os.path.abspath(source)
        ok_src, seen_src, digest_src = at_pin(src)
        if digest_src is None:
            print(f"{PREFIX} ERROR: --ccd {src} is not a file. Nothing was copied.", file=out)
            return EXIT_FAIL
        if not ok_src:
            print(
                f"{PREFIX} ERROR: --ccd {src} ({seen_src}) does not match the expected Chemical Component Dictionary "
                f"({pinned}). Nothing was copied.",
                file=out,
            )
            return EXIT_FAIL
    ok, seen, _ = at_pin(path)
    if ok:
        how = f"present, nothing fetched{f' (--ccd {src} matches it: nothing written)' if src else ''}"
        print(
            f"{PREFIX} CCD OK: {path} is the expected Chemical Component Dictionary ({seen}; "
            f"stock/PINS.json ccd): {how}",
            file=out,
        )
        return EXIT_OK
    if src:
        print(
            f"{PREFIX} CCD: {path} does not match the expected dictionary ({seen}). Copying --ccd {src} there "
            "instead of fetching it …",
            file=out,
        )
        out.flush()
        try:
            place_file(src, path)
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED: could not copy --ccd {src} to {path}: {type(e).__name__}: {e}", file=out)
            return EXIT_FAIL
        print(f"{PREFIX} CCD placed from --ccd {src} sha256={digest_src} (no fetch)", file=out)
        placed_by = f"placed from --ccd {src}"
    else:
        print(
            f"{PREFIX} CCD: {path} does not match the expected dictionary ({seen}). Running "
            "openfold3.setup_openfold.setup_biotite_ccd …",
            file=out,
        )
        out.flush()
        try:
            place()
        except Exception as e:  # noqa: BLE001
            local = isinstance(e, OSError) and not isinstance(e, (ConnectionError, TimeoutError))
            hint = (
                " (could not write to the biotite CCD path). To use a file fetched beforehand, run:"
                if local
                else (
                    " (if this machine has no network access, fetch the expected dictionary beforehand). To "
                    "use a fetched file, run:"
                )
            ) + " run.sh install --ccd FILE (its URL is under ccd in stock/PINS.json)"
            print(f"{PREFIX} FAILED: the CCD setup raised {type(e).__name__}: {e}{hint}", file=out)
            return EXIT_FAIL
        placed_by = "placed by the OpenFold3 setup"
    ok, seen, _ = at_pin(path)
    if ok:
        print(
            f"{PREFIX} CCD OK: {path} is the expected Chemical Component Dictionary ({seen}; "
            f"stock/PINS.json ccd): {placed_by}",
            file=out,
        )
        return EXIT_OK
    why = (
        f"after the copy from --ccd {src} does not match: {seen}, expected {pinned}. The copy is incomplete"
        if src
        else (
            f"after the OpenFold3 setup does not match: {seen}, expected {pinned}. The setup "
            "provided a different dictionary"
        )
    )
    print(f"{PREFIX} ERROR: {path} {why}. The file was left in place.", file=out)
    return EXIT_FAIL


def upstream_route(local: str) -> Optional[Callable[[str], object]]:
    """Return upstream's download call for checkpoint file `local`, or None if unregistered."""
    from openfold3.entry_points import parameters as P

    name = next((n for n, e in P.OPENFOLD_MODEL_CHECKPOINT_REGISTRY.items() if e.file_name == local), None)
    if name is None:
        return None
    return lambda d: P.download_model_parameters(d, name, force_download=False, skip_confirmation=True)


def warn_of_settings(folder: str, say: Callable[[str], object]) -> None:
    """Warn if `folder` has a runner.yml."""
    if os.path.lexists(path := os.path.join(folder, "runner.yml")):
        say(
            f"WARNING: {path} was not checked. OpenFold3 applies its settings, such as the MSA server. "
            "Read it first unless you trust its author."
        )


def fetch(weights_dir: str, home: Optional[str] = None, route=None, gate=None, out=None) -> int:
    """Download the pinned checkpoint into `weights_dir` if absent, then verify it."""
    out = out or sys.stdout
    from . import env as _env

    home = home or _env.tree_home()
    pin = _env.pins(home).get("weights") or {}
    local = pin.get("file")
    if not local or not pin.get("sha256"):
        print(f"{PREFIX} FAILED: stock/PINS.json has no weights file or sha256 entry to check against", file=out)
        return EXIT_FAIL
    from opt_core import weights_folder

    weights_dir = weights_folder.for_install(PREFIX, weights_dir, [local])
    path = os.path.join(weights_dir, local)
    if gate is None:
        from . import stack

        gate = lambda p: stack.weights_gate(p, home, hash_it=True, refresh=True)  # noqa: E731
    if os.path.isfile(path):
        print(f"{PREFIX} already present: {local}", file=out)
    else:
        try:
            call = (route or upstream_route)(local)
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED: could not load the OpenFold3 parameter download ({type(e).__name__}: {e}). Install "
                "the required environment first. See README.md.",
                file=out,
            )
            return EXIT_FAIL
        if call is None:
            print(
                f"{PREFIX} FAILED: {local} not found in the OpenFold3 checkpoint registry "
                f"(openfold3.entry_points.parameters). Place the file in {weights_dir} manually and run again.",
                file=out,
            )
            return EXIT_FAIL
        print(
            f"{PREFIX} fetching {local} into {weights_dir} with "
            "openfold3.entry_points.parameters.download_model_parameters …",
            file=out,
        )
        out.flush()
        try:
            weights_folder.checked_download(PREFIX, path, pin["sha256"], call, weights_dir)
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED: {local}: the download raised {type(e).__name__}: {e}", file=out)
            return EXIT_FAIL
        if not os.path.isfile(path):
            print(f"{PREFIX} FAILED: {local}: the download finished but {path} was not found", file=out)
            return EXIT_FAIL
    info = gate(path)
    if info.get("is_pinned"):
        warn_of_settings(weights_dir, lambda words: print(PREFIX, words, file=out))
        print(
            f"{PREFIX} WEIGHTS OK: 1/1 file in {weights_dir} matches stock/PINS.json ({local} sha256 "
            f"{info['sha256'][:12]}…, {info.get('bytes')} bytes). Run: export OPENFOLD3_OB0_CKPT={shlex.quote(path)}",
            file=out,
        )
        return EXIT_OK
    print(
        f"{PREFIX} ERROR: {path} (sha256 {str(info.get('sha256'))[:12]}…, {info.get('bytes')} bytes) does not match "
        f"the expected {info.get('pinned_file')} (sha256 {str(info.get('pinned_sha256'))[:12]}…, stock/PINS.json "
        "weights). The file was left in place. Remove it and run again to fetch it again.",
        file=out,
    )
    return EXIT_FAIL


USAGE = (
    "Usage: python -m openfold3_ob0_opt.weights --ccd [FILE] | DIR\n\n"
    "  --ccd [FILE]  Install the full OpenFold3 CCD into biotite, copied from FILE if given.\n"
    "  DIR           Install the checkpoint into DIR.\n\n"
    "Same as: run.sh install [--weights DIR] [--ccd FILE]"
)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--ccd"]:
        return ccd()
    if argv[:1] == ["--ccd"] and len(argv) == 2 and argv[1] and not argv[1].startswith("-"):
        return ccd(source=argv[1])
    if len(argv) == 1 and argv[0].startswith("--ccd=") and argv[0][len("--ccd=") :]:
        return ccd(source=argv[0][len("--ccd=") :])
    if len(argv) != 1 or argv[0].startswith("-"):
        print(USAGE, file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
