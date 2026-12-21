"""Download and verify a pinned Evo 2 checkpoint.

Usage:
    run.sh install --weights DIR [--model_name evo2_7b|evo2_40b|evo2_1b_base]
"""

import contextlib
import hashlib
import importlib.util
import os
import pathlib
import shlex
import sys
from typing import Callable, List, Optional

PREFIX = "[evo2-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
RETRY = "Delete it, and any copy in your Hugging Face cache, and run this again."
CHUNK = 8192 * 1024  # Matches upstream's merge chunk (evo2/models.py).


def sha256_file(path: str | int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def check_pins_module():
    from evo2_opt import pins

    p = os.path.join(pins.tree_root(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("evo2_check_pins", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hub_download(repo_id: str, filename: str, revision: str, local_dir: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=local_dir)


@contextlib.contextmanager
def new_file(path: str):
    unfinished = f"{path}.{os.urandom(4).hex()}.tmp"
    try:
        with open(unfinished, "xb") as file:
            yield file
        os.replace(unfinished, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(unfinished)


def fetch(
    weights_dir: str,
    model_name: str,
    pins: Optional[dict] = None,
    download: Optional[Callable[..., str]] = None,
    checker: Optional[Callable[[str, str, dict], List[str]]] = None,
    out=None,
) -> int:
    out = out or sys.stdout
    weights_dir = str(pathlib.Path(weights_dir).absolute())
    os.makedirs(weights_dir, exist_ok=True)
    if pins is None:
        from evo2_opt import pins as P

        pins = P.load()
    ck = (pins.get("checkpoints") or {}).get(model_name)
    if ck is None:
        print(
            f"{PREFIX} FAILED: Cannot download {model_name}. The model name should be one of: "
            f"{', '.join(sorted(pins.get('checkpoints') or {}))}.",
            file=out,
            flush=True,
        )
        return EXIT_USAGE
    checker = checker or check_pins_module().check_weights
    download = download or hub_download
    target = os.path.join(weights_dir, ck["file"])
    parts = list(ck.get("parts") or [])
    if already_there := os.path.isfile(target):
        print(f"{PREFIX} Found {ck['file']} ({os.path.getsize(target)} bytes), verifying it...", file=out, flush=True)
    else:
        names = [p["file"] for p in parts] or [ck["file"]]
        print(
            f"{PREFIX} Downloading {' + '.join(names)} ({ck.get('bytes', '?')} bytes) from {ck['hf_repo']}, revision "
            f"{ck['hf_commit'][:12]}, to {weights_dir}...",
            file=out,
            flush=True,
        )
        for name, pin in zip(names, parts or [ck]):
            if os.path.isfile(path := os.path.join(weights_dir, name)) and sha256_file(path) == pin["sha256"]:
                continue
            try:
                download(repo_id=ck["hf_repo"], filename=name, revision=ck["hf_commit"], local_dir=weights_dir)
            except Exception as e:  # noqa: BLE001
                print(
                    f"{PREFIX} FAILED: Could not download {name} ({type(e).__name__}: {e}). You can also put the file "
                    f"in {weights_dir} yourself and run this again.",
                    file=out,
                    flush=True,
                )
                return EXIT_FAIL
            if not os.path.isfile(os.path.join(weights_dir, name)):
                print(f"{PREFIX} FAILED: {name} is not in {weights_dir} after the download.", file=out, flush=True)
                return EXIT_FAIL
        if parts:
            with contextlib.ExitStack() as stack:  # Open each part once so the hashed files are the ones concatenated.
                sources = [
                    stack.enter_context(open(os.path.join(weights_dir, part["file"]), "rb", buffering=0))
                    for part in parts
                ]
                for part, src in zip(parts, sources):
                    digest = sha256_file(os.dup(src.fileno()))
                    if digest != part["sha256"]:
                        print(
                            f"{PREFIX} ERROR: {part['file']} has the wrong SHA-256 checksum (got {digest[:16]}..., "
                            f"expected {part['sha256'][:16]}...). {RETRY}",
                            file=out,
                            flush=True,
                        )
                        return EXIT_FAIL
                with new_file(target) as dst:
                    for src in sources:
                        src.seek(0)
                        for b in iter(lambda: src.read(CHUNK), b""):
                            dst.write(b)
    bad = checker(model_name, target, pins)
    with contextlib.suppress(OSError):  # Leave an empty file for run.sh score to warn about.
        if not os.path.isfile(marker := target + ".unverified"):
            if bad and already_there:
                with new_file(marker):
                    pass
        elif not bad and not os.path.getsize(marker):
            os.remove(marker)
    if bad:
        advice = f"To download a new copy, move {target} elsewhere and run this again, or choose another directory."
        if not already_there and os.path.isfile(target):  # Rename the bad download so that nothing loads it.
            os.replace(target, target + ".part")
            advice = f"The download was renamed to {target}.part. {RETRY}"
        for b in bad:
            print(f"{PREFIX} ERROR: {b}. {advice}", file=out, flush=True)
        return EXIT_FAIL
    # Don't delete parts that a symlinked target may point to.
    if (
        parts
        and not os.path.islink(target)
        and all(os.path.isfile(os.path.join(weights_dir, p["file"])) for p in parts)
    ):
        for part in parts:
            os.remove(os.path.join(weights_dir, part["file"]))
    print(
        f"{PREFIX} WEIGHTS OK: {ck['file']} in {weights_dir} has the expected checksum. To use it, run: export "
        f"EVO2_OPT_WEIGHTS={shlex.quote(weights_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    model_name = "evo2_7b"
    if "--model_name" in argv:
        i = argv.index("--model_name")
        if i + 1 >= len(argv):
            argv = []
        else:
            model_name = argv[i + 1]
            del argv[i : i + 2]
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m evo2_opt.weights DIR [--model_name evo2_7b|evo2_40b|evo2_1b_base]   "
            "(run.sh install --weights DIR)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return fetch(argv[0], model_name)


if __name__ == "__main__":
    sys.exit(main())
