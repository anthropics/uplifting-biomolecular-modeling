"""Download Protenix weights and data files into DIR and check their pinned sha256 hashes.

Usage:
    python -m protenix_v1_opt.weights DIR
"""

from __future__ import annotations

import os
import shlex
import sys
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

PREFIX = "[protenix-v1-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2


def expected_files(stock: Optional[dict] = None) -> List[str]:
    """Return the checkpoint and data file paths, relative to the weights root."""
    if stock is None:
        from . import stack as S

        stock = S.pins()["stock"]
    files = [stock["checkpoint"]]
    for v in stock["data_files"].values():
        files += list(v) if isinstance(v, list) else [v]
    return files


def upstream_configs(root: str):
    """Return upstream's inference config rooted at `root`, with templates enabled.

    Run in a fresh interpreter, because the config modules read PROTENIX_ROOT_DIR at import.
    """
    os.environ["PROTENIX_ROOT_DIR"] = root
    # Keep the runner.inference import from loading the fast LayerNorm extension.
    os.environ["LAYERNORM_TYPE"] = "torch"
    from configs.configs_base import configs as configs_base  # noqa: E402
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from protenix.config.config import parse_configs

    configs = parse_configs(
        {**configs_base, "data": data_configs, **inference_configs},
        arg_str="--use_template true",
        fill_required_with_null=True,
    )
    bound = os.path.realpath(str(configs.load_checkpoint_dir))
    if bound != os.path.realpath(os.path.join(root, "checkpoint")):
        raise RuntimeError(
            f"the Protenix configs resolve the checkpoint directory to {bound}, not {root}/checkpoint, because "
            "configs.configs_inference was imported before PROTENIX_ROOT_DIR was set. Run this step in a fresh "
            "interpreter (python -m protenix_v1_opt.weights DIR)"
        )
    return configs


def upstream_fetch(root: str) -> None:
    configs = upstream_configs(root)
    from runner.inference import download_inference_cache

    download_inference_cache(configs)


def prefetch_checkpoint(
    root: str,
    stock: dict,
    retrieve: Optional[Callable[[str, str], object]] = None,
    url_for: Optional[Callable[[str], str]] = None,
    out=None,
) -> Optional[str]:
    """Download a missing checkpoint and check its sha256 before renaming it into place."""
    out = out or sys.stdout
    rel = stock["checkpoint"]
    final = os.path.join(root, rel)
    if os.path.isfile(final):
        return None
    if url_for is None:
        from protenix.web_service.dependency_url import URL

        url_for = URL.__getitem__
    url = url_for(stock["model_name"])
    part = final + ".part"
    os.makedirs(os.path.dirname(final), exist_ok=True)
    Path(part).unlink(missing_ok=True)
    print(
        f"{PREFIX} {rel}: fetching {url} to {rel}.part. Its checksum is verified before it is "
        "renamed to the checkpoint name.",
        file=out,
        flush=True,
    )
    (retrieve or urllib.request.urlretrieve)(url, part)
    from .digest_memo import sha256_file

    found = sha256_file(part)
    if found != stock["checkpoint_sha256"]:
        return (
            f"{rel}.part has sha256 {found}, expected {stock['checkpoint_sha256']}. The file fetched from {url} was "
            f"left at {part} and was not loaded. Remove it and rerun this step"
        )
    os.replace(part, final)
    print(f"{PREFIX} {rel}: sha256 {found[:12]} verified, checkpoint in place", file=out, flush=True)
    return None


def check_data_files(root: str, stock: dict, out=None) -> List[str]:
    """Return the data files whose sha256 does not match their pinned hash."""
    out = out or sys.stdout
    from .digest_memo import sha256_file

    sums = stock.get("data_files_sha256") or {}
    off = []
    for rel in expected_files(stock)[1:]:
        want = sums.get(rel)
        if not want:
            continue
        got = sha256_file(os.path.join(root, rel))
        if got != want:
            off.append(rel)
            print(f"{PREFIX} {rel}: sha256 {got}, expected {want}. The file was left in place.", file=out, flush=True)
        else:
            print(f"{PREFIX} {rel}: sha256 {got[:12]} verified", file=out, flush=True)
    return off


def populate(
    root: str,
    fetch: Optional[Callable[[str], None]] = None,
    gate: Optional[Callable[..., dict]] = None,
    stock: Optional[dict] = None,
    out=None,
    prefetch: Optional[Callable[..., Optional[str]]] = None,
) -> int:
    """Fetch missing files, then check the checkpoint and data files against pinned sha256 hashes."""
    out = out or sys.stdout
    if stock is None:
        from . import stack as S

        stock = S.pins()["stock"]
    files = expected_files(stock)
    from opt_core import weights_folder

    root = weights_folder.for_install(PREFIX, root, files)
    missing = [f for f in files if not os.path.isfile(os.path.join(root, f))]
    for f in files:
        print(
            f"{PREFIX} {f}: "
            f"{'fetching (Protenix' + chr(39) + 's download_inference_cache)' if f in missing else 'present'}",
            file=out,
            flush=True,
        )
    if missing:
        if prefetch is None and fetch is None:
            prefetch = prefetch_checkpoint
        try:
            refused = (
                prefetch(root, stock, out=out) if prefetch is not None and stock["checkpoint"] in missing else None
            )
            if refused:
                print(f"{PREFIX} ERROR: {refused}", file=out, flush=True)
                return EXIT_FAIL
            # Leave no partial file if a download is interrupted. Checksums are verified afterward.
            with weights_folder.checked_urlretrieve({}):
                (fetch or upstream_fetch)(root)
        except Exception as e:  # noqa: BLE001
            print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
            return EXIT_FAIL
        still = [f for f in missing if not os.path.isfile(os.path.join(root, f))]
        if still:
            print(
                f"{PREFIX} FAILED: not found after the Protenix download step: {', '.join(still)}", file=out, flush=True
            )
            return EXIT_FAIL
    if gate is None:
        from . import kit as K

        gate, refusal = K.frozen_weights_check, K.FrozenWeightsError
    else:
        refusal = RuntimeError
    try:
        w = gate(root, argv=[], announce=False, refresh=True)
    except refusal as e:
        print(f"{PREFIX} ERROR: {e}", file=out, flush=True)
        return EXIT_FAIL
    if not w["pinned"]:
        print(
            f"{PREFIX} ERROR: {w['checkpoint']} has sha256 {w['sha256']}, expected {stock['checkpoint_sha256']}. The "
            "file was left in place. Remove it and rerun this step to fetch it again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    off = check_data_files(root, stock, out=out)
    if off:
        print(
            f"{PREFIX} ERROR: {len(off)} of {len(files) - 1} data files under {root} do not match their "
            f"expected checksums: {', '.join(off)}. The files were left in place. Remove them and rerun this "
            "step to fetch them again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    pinned = sum(1 for rel in files[1:] if (stock.get("data_files_sha256") or {}).get(rel))
    how = (
        f"All {pinned} data files match their expected checksums"
        if pinned == len(files) - 1
        else (
            f"{pinned} of the {len(files) - 1} data files have an expected checksum and match it, and the others are "
            "checked only for presence"
        )
    )
    print(
        f"{PREFIX} WEIGHTS OK: {len(files)}/{len(files)} files under {root}. {os.path.basename(w['checkpoint'])} "
        f"sha256 {w['sha256'][:12]} (verified, {w['checkpoint_bytes']} bytes). {how}. Next, run: export "
        f"PROTENIX_ROOT_DIR={shlex.quote(root)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m protenix_v1_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return populate(argv[0])


if __name__ == "__main__":
    sys.exit(main())
