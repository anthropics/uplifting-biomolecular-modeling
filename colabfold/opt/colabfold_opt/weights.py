"""Download the AlphaFold2-Multimer v3 parameters and check their pinned SHA-256 hashes.

Usage:
    python -m colabfold_opt.weights DIR
"""

from __future__ import annotations

import contextlib
import os
import shlex
import sys
from pathlib import Path
from typing import Callable, Optional

PREFIX = "[colabfold-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def upstream_route(data_dir: str) -> Callable[[str], object]:
    """Return a function that downloads a model type's parameters into `data_dir/params`."""
    from colabfold.download import download_alphafold_params  # noqa: PLC0415

    return lambda model_type: download_alphafold_params(model_type, Path(data_dir))


def fetch(
    data_dir: str,
    pins: Optional[dict] = None,
    route: Optional[Callable[[str], object]] = None,
    checker: Optional[Callable[[str], tuple]] = None,
    out=None,
) -> int:
    """Download the parameters unless they are already there, then verify the pinned hashes."""
    out = out or sys.stdout
    data_dir = str(Path(data_dir).absolute())
    os.makedirs(data_dir, exist_ok=True)
    if pins is None or checker is None:
        from . import _package  # noqa: PLC0415

        _modes, stack = _package()
        pins = stack.pins() if pins is None else pins
        checker = (lambda d: stack.weights_check(d, refresh=True)) if checker is None else checker  # noqa: E731
    w = pins["weights"]
    files = list(w["files"])
    marker_rel = w["marker"]["file"]
    model_type = w["model_type"]
    marker = os.path.join(data_dir, marker_rel)
    for rel in files:
        print(
            f"{PREFIX} {rel}: {'present' if os.path.isfile(os.path.join(data_dir, rel)) else 'absent'}",
            file=out,
            flush=True,
        )
    with contextlib.suppress(OSError):  # Reuse a full set of parameters, such as an AlphaFold install's.
        if all(os.path.getsize(os.path.join(data_dir, rel)) == w["files"][rel]["bytes"] for rel in files):
            Path(marker).touch(exist_ok=False)
    if os.path.isfile(marker):
        print(
            f"{PREFIX} The parameters are already downloaded. Verifying the files.",
            file=out,
            flush=True,
        )
    else:
        total = sum(int(spec.get("bytes", 0)) for spec in w["files"].values())
        print(
            f"{PREFIX} Downloading the {model_type} parameters ({total / 1e9:.1f} GB) to "
            f"{os.path.join(data_dir, 'params')}. The archive also holds other AlphaFold2 parameters. "
            "Files with the same names are replaced.",
            file=out,
            flush=True,
        )
        try:
            if route is None:
                route = upstream_route(data_dir)
            route(model_type)
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED to download the {model_type} parameters: {type(e).__name__}: "
                f"{e}. Run this step again.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        if not os.path.isfile(marker):
            print(
                f"{PREFIX} FAILED: the download did not finish ({marker} was not created). Run this step again.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    reasons, rep = checker(data_dir)
    bad = []
    for rel in files:
        d = (rep.get("files") or {}).get(rel) or {}
        state = d.get("state", "missing")
        if state == "pinned":
            print(f"{PREFIX} {rel}: sha256 {d['sha256'][:16]}… (pinned)", file=out, flush=True)
        elif state == "missing":
            print(
                f"{PREFIX} {rel}: MISSING (to download it, delete {marker} and run this step again)",
                file=out,
                flush=True,
            )
            bad.append(rel)
        else:
            print(
                f"{PREFIX} {rel}: sha256 {str(d.get('sha256', '?'))[:16]}… does not match the expected checksum "
                f"({d.get('bytes', '?')} bytes)",
                file=out,
                flush=True,
            )
            bad.append(rel)
    if reasons or bad or rep.get("pinned") is not True:
        for r in reasons:
            print(f"{PREFIX} {r}", file=out, flush=True)
        print(
            f"{PREFIX} REFUSED: {len(bad)} of {len(files)} parameter files under {data_dir} are missing or have the "
            f"wrong checksum: {', '.join(bad) or '-'}. Nothing was deleted. To download them again, delete them and "
            f"{marker}, then run this step again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} Only these Multimer v3 files were checked. Other parameters, such as the "
        "single-chain models', weren't.",
        file=out,
    )
    print(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} parameter files under {data_dir} have the expected checksum. "
        f"To use them, run: export {w['env']}={shlex.quote(data_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m colabfold_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
