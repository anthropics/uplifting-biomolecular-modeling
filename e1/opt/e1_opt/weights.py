"""Install the E1 checkpoints and RMSNorm kernel in a cache and verify their pinned hashes.

Files that fail the check are reported and left in place.

    python -m e1_opt.weights DIR
    python -m e1_opt.weights --kernels-cache DIR

The kernel's package directory ships in the tree (`stock/hub_kernel/triton_layer_norm`: the files of
`build/torch-universal/triton_layer_norm` at the pinned revision, `SOURCE.md` and `LICENSE` beside
them). It comes from `kernels-community/triton-layer-norm`.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Callable, List, Optional

from . import stack

PREFIX = "[e1-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
KERNEL_FILE = os.path.join("build", "torch-universal", "triton_layer_norm", "layer_norm.py")
# Bundled copy of the kernel's package directory.
VENDORED_KERNEL_RELDIR = os.path.join("stock", "hub_kernel", "triton_layer_norm")
OFFLINE_SWITCHES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")  # Unset so that this script can download files.


def bind_env(directory: str, kernels_cache: bool, out) -> None:
    """Point HF_HOME or KERNELS_CACHE at the directory and unset the offline flags.

    Call before importing huggingface_hub or kernels, which read these variables at import.
    """
    lifted = [k for k in OFFLINE_SWITCHES if os.environ.pop(k, None) not in (None, "", "0")]
    if lifted:
        print(f"{PREFIX} Ignoring {' and '.join(lifted)} for this download", file=out, flush=True)
    if kernels_cache:
        os.environ["KERNELS_CACHE"] = directory
        os.environ.pop("HF_KERNELS_CACHE", None)
    else:
        os.environ["HF_HOME"] = directory
        os.environ["HF_HUB_CACHE"] = os.path.join(directory, "hub")
        for k in stack.KERNEL_CACHE_ENVS:
            os.environ.pop(k, None)
    if "HF_HOME" in os.environ:
        guard_login(os.path.expanduser(os.environ["HF_HOME"]), out)


def guard_login(hf_home: str, out) -> None:
    token = os.path.join(hf_home, "token")
    if "HF_TOKEN_PATH" not in os.environ:
        os.environ["HF_TOKEN_PATH"] = os.devnull
        if os.path.lexists(token) or os.path.lexists(os.path.expandvars(token)):
            print(
                f"{PREFIX} WARNING: Ignoring the Hugging Face token in {token!a}. To log in, set HF_TOKEN. "
                "If you didn't create that file, use this HF_HOME only offline",
                file=out,
                flush=True,
            )


def kernel_repo_dir(cache_root: str, pins) -> str:
    return os.path.join(cache_root, "models--" + pins.KERNEL["repo"].replace("/", "--"))


def kernel_snapshot_dir(cache_root: str, pins) -> str:
    return os.path.join(kernel_repo_dir(cache_root, pins), "snapshots", pins.KERNEL["rev"])


def add_ref(repo, revision: str) -> None:
    ref = os.path.join(repo, "refs", "main")
    if not os.path.exists(ref):
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        with open(ref, "w", encoding="utf-8") as fh:
            fh.write(revision)


def kernel_digests() -> dict:
    return json.loads(Path(stack.pins_json_path()).read_text(encoding="utf-8"))["hub_kernel"]["files_sha256"]


def upstream_download():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import snapshot_download

    return snapshot_download


def upstream_install_kernel():
    from kernels import install_kernel

    return install_kernel


def fetch_checkpoints(hf_home: str, pins, download: Optional[Callable] = None, out=None) -> Optional[str]:
    """Fetch missing checkpoint snapshots. Return an error message, or None."""
    hub = os.path.join(hf_home, "hub")
    for size, w in pins.WEIGHTS.items():
        snap = pins.weights_snapshot(size, hf_home)
        target = os.path.join(snap, "model.safetensors")
        if os.path.isfile(target) and os.path.isfile(os.path.join(snap, "config.json")):
            print(
                f"{PREFIX} {size} {w['repo']}@{w['rev'][:8]} model.safetensors: already downloaded",
                file=out,
                flush=True,
            )
            continue
        print(
            f"{PREFIX} {size} {w['repo']}@{w['rev'][:8]} model.safetensors: downloading ({w['bytes']} bytes)",
            file=out,
            flush=True,
        )
        try:
            if download is None:
                download = upstream_download()
            download(repo_id=w["repo"], revision=w["rev"], cache_dir=os.path.realpath(hub))
        except Exception as e:  # noqa: BLE001
            return (
                f"FAILED to download {w['repo']}@{w['rev']}: {type(e).__name__}: {e}. Existing files in {hub} were kept"
            )
        if not os.path.isfile(target):
            return f"FAILED: {size}: no model.safetensors at {snap} after the download"
    return None


def name_checkpoints(hf_home: str, pins, out) -> None:
    """Create refs/main where missing so the pinned checkpoints load offline by repo ID."""
    for size, w in pins.WEIGHTS.items():
        snapshot = Path(pins.weights_snapshot(size, hf_home))
        ref = snapshot.parents[1] / "refs" / "main"
        with contextlib.suppress(OSError):
            add_ref(snapshot.parents[1], w["rev"])
            if ref.read_bytes() == w["rev"].encode():
                continue
        print(
            f"{PREFIX} {w['repo']} doesn't resolve to the expected revision in this cache. Pass "
            f"{snapshot} to from_pretrained.",
            file=out,
            flush=True,
        )


def vendored_kernel_dir() -> str:
    """Return the kernel package directory bundled in the kit.

    The file SOURCE.md beside it names its origin.
    """
    return os.path.join(stack.tree_home(), VENDORED_KERNEL_RELDIR)


def fetch_kernel(cache_root: str, pins, install: Optional[Callable] = None, out=None) -> Optional[str]:
    """Copy or download the pinned kernel snapshot and point refs/main at it.

    Return None or an error message.
    """
    k = pins.KERNEL
    snap = kernel_snapshot_dir(cache_root, pins)
    target = os.path.join(snap, KERNEL_FILE)
    vendored = vendored_kernel_dir()
    if os.path.isfile(target):
        print(f"{PREFIX} RMSNorm kernel {k['repo']}@{k['rev'][:8]}: already installed", file=out, flush=True)
    elif install is None and os.path.isfile(os.path.join(vendored, "layer_norm.py")):
        print(
            f"{PREFIX} RMSNorm kernel {k['repo']}@{k['rev'][:8]}: copying {VENDORED_KERNEL_RELDIR} to {snap}",
            file=out,
            flush=True,
        )
        try:
            for name in kernel_digests():
                (copy := Path(target).parent / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(vendored, name), copy)
        except OSError as e:
            return f"FAILED to copy the RMSNorm kernel {k['repo']}@{k['rev']} into {snap}: {type(e).__name__}: {e}"
    else:
        print(f"{PREFIX} RMSNorm kernel {k['repo']}@{k['rev'][:8]}: downloading", file=out, flush=True)
        try:
            if install is None:
                install = upstream_install_kernel()
            install(k["repo"], revision=k["rev"])
        except Exception as e:  # noqa: BLE001
            return f"FAILED to download the RMSNorm kernel {k['repo']}@{k['rev']}: {type(e).__name__}: {e}"
        if not os.path.isfile(target):
            return (
                f"FAILED: {KERNEL_FILE} is not at {snap} after the download, because the kernels package wasn't using "
                f"{cache_root}. Run 'python -m e1_opt.weights' in a new process"
            )
    ref = os.path.join(kernel_repo_dir(cache_root, pins), "refs", "main")
    have = stack.read_ref(cache_root, k["repo"])
    if have == k["rev"]:
        return None
    if have is not None:
        return (
            f"FAILED: {ref} points to revision {have}, but {k['rev']} is required. "
            f"Point it to the required revision, or use a separate cache directory"
        )
    add_ref(kernel_repo_dir(cache_root, pins), k["rev"])
    print(f"{PREFIX} RMSNorm kernel: refs/main now points to {k['rev'][:8]}", file=out, flush=True)
    return None


def mismatched_file(snapshot: str, pins) -> Optional[Path]:
    package = Path(snapshot, KERNEL_FILE).parent
    files = {package / name: digest for name, digest in kernel_digests().items()}
    try:
        return next((path for path in files if not (path.is_file() and pins.sha256_file(path) == files[path])), None)
    except OSError as error:
        return Path(error.filename or package)


def check(pins, kernel_snapshot: Callable[[], dict], sizes: List[str], out) -> tuple:
    """Verify checkpoint and kernel hashes and return (n_ok, n_files, failures)."""
    bad, n = [], 0
    for size in sizes:
        n += 1
        try:
            rec = stack.checked_weights(pins, size)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{size} model.safetensors ({e})")
            continue
        if rec.get("word") != pins.WEIGHTS_WORDS[0] and rec["sha256"] == rec["pinned_sha256"]:
            bad.append(f"{size} config.json")
            continue
        if rec.get("word") != pins.WEIGHTS_WORDS[0]:
            print(
                f"{PREFIX} {size} model.safetensors: wrong checksum {rec.get('sha256', '')[:16]}... "
                f"({rec.get('bytes')} bytes), expected {rec.get('pinned_sha256', '')[:16]}...",
                file=out,
                flush=True,
            )
            bad.append(f"{size} model.safetensors")
    n += 1
    kern = kernel_snapshot()
    if not kern.get("present"):
        bad.append(f"RMSNorm kernel revision {pins.KERNEL['rev'][:8]} (not found under {kern.get('searched')})")
    elif kern.get("layer_norm_py_sha256_ok") is not True:
        print(
            f"{PREFIX} RMSNorm kernel in {kern.get('dir')}: {KERNEL_FILE} has an unexpected checksum",
            file=out,
            flush=True,
        )
        bad.append(f"RMSNorm kernel {KERNEL_FILE}")
    elif path := mismatched_file(kern["dir"], pins):
        bad.append(f"RMSNorm kernel {path}")
    return n - len(bad), n, bad


def fetch(
    directory: str,
    kernels_cache: bool = False,
    pins=None,
    download: Optional[Callable] = None,
    install: Optional[Callable] = None,
    kernel_snapshot: Optional[Callable[[], dict]] = None,
    out=None,
) -> int:
    """Install missing pinned files, verify their hashes and return an exit code."""
    out = out or sys.stdout
    directory = str(Path(directory).absolute())
    os.makedirs(directory, exist_ok=True)
    bind_env(directory, kernels_cache, out)
    if pins is None:
        pins = stack.load_pins()
    if kernel_snapshot is None:
        kernel_snapshot = lambda: stack.kernel_snapshot(pins)  # noqa: E731
    cache_root = directory if kernels_cache else os.path.join(directory, "hub")
    why = None if kernels_cache else fetch_checkpoints(directory, pins, download, out)
    why = why or fetch_kernel(cache_root, pins, install, out)
    if why:
        print(f"{PREFIX} {why}", file=out, flush=True)
        return EXIT_FAIL
    ok, n, bad = check(pins, kernel_snapshot, [] if kernels_cache else list(pins.WEIGHTS), out)
    what, var = ("KERNEL", "KERNELS_CACHE") if kernels_cache else ("WEIGHTS", "HF_HOME")
    if bad:
        print(
            f"{PREFIX} FAILED: {len(bad)} of {n} downloads in {directory} don't match stock/PINS.json: "
            f"{', '.join(bad)}. They were left in place. To download them again, move their models--* folders out of "
            f"{cache_root} and rerun this step",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    if not kernels_cache:
        name_checkpoints(directory, pins, out)
    print(
        f"{PREFIX} {what} OK: {ok}/{n} downloads in {directory} match their checksums. To use them, run: export "
        f"{var}={shlex.quote(directory)}{'' if kernels_cache else ' HF_HUB_OFFLINE=1'}"
        f"{'' if kernels_cache or stack.trusts_login(directory) else ' HF_TOKEN_PATH=/proc/no-token'}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    kernels_cache = False
    if argv and argv[0] == "--kernels-cache":
        kernels_cache, argv = True, argv[1:]
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m e1_opt.weights [--kernels-cache] DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0], kernels_cache=kernels_cache)


if __name__ == "__main__":
    sys.exit(main())
