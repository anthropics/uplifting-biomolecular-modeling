"""Download Genie 3 weights as upstream's download.sh does, then check pinned sha256 hashes.

Files are downloaded at the pinned revision. Afterward, set GENIE3_WEIGHTS to DIR/pretrained/v1.
Nothing is fetched at run time.

Usage:
    python -m genie3_opt.weights DIR
"""

from __future__ import annotations

import os
import re
import shlex
import site
import subprocess
import sys
import sysconfig
from typing import Callable, List, Optional, Sequence, Tuple

from .digest_memo import sha256_file

PREFIX = "[genie3-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
DOWNLOADER = "src/scripts/setup/download.sh"  # Upstream's download script, relative to stock/.
LOCAL_SUBDIR = os.path.join("pretrained", "v1")  # Where the pinned files land under the download directory.


def upstream_constants(script_text: str) -> Tuple[str, str]:
    """Return (repo id, weights pattern) parsed from upstream's download.sh."""
    repo = re.search(r'^HF_REPO="([^"]+)"', script_text, re.M)
    pattern = re.search(r'if \$DO_WEIGHTS; then.*?hf_download "([^"]+)"', script_text, re.S)
    if not repo or not pattern:
        raise RuntimeError(
            f"Couldn't find the Hugging Face repository or the weights pattern in stock/{DOWNLOADER}. "
            "Restore the original file."
        )
    return repo.group(1), pattern.group(1)


def hf_command(repo: str, pattern: str, local_dir: str, exclude: Sequence[str] = ()) -> List[str]:
    """Build the `hf download` command, as in download.sh hf_download."""
    hf = os.path.join(sysconfig.get_path("scripts"), "hf")
    users_hf = os.path.join(sysconfig.get_path("scripts", "posix_user"), "hf")  # From `pip install --user`.
    if site.ENABLE_USER_SITE and not os.path.isfile(hf) and os.path.isfile(users_hf):
        hf = users_hf
    cmd = [hf, "download", repo, "--include", pattern]
    for rel in exclude:
        cmd += ["--exclude", rel]
    return cmd + ["--local-dir", local_dir]


def fetch(
    local_dir: str,
    runner: Optional[Callable[[List[str]], int]] = None,
    census: Optional[Callable[[str], dict]] = None,
    script_text: Optional[str] = None,
    out=None,
) -> int:
    """Download any missing pinned files, then verify each file's sha256 and return an exit code."""
    from . import stack

    out = out or sys.stdout
    local_dir = os.path.join(os.getcwd(), local_dir)
    weights_dir = os.path.join(local_dir, LOCAL_SUBDIR)
    if script_text is None:
        with open(os.path.join(stack.tree_root(), "stock", *DOWNLOADER.split("/")), encoding="utf-8") as fh:
            script_text = fh.read()
    if census is None:
        from . import manifest

        # Rehash files rather than trusting cached hashes.
        census = lambda d: manifest.weights_record(d, refresh=True)  # noqa: E731
    if runner is None:

        def runner(cmd):
            if not os.path.isfile(cmd[0]):
                raise FileNotFoundError(
                    f"{cmd[0]} not found. Install huggingface_hub in this environment (see "
                    "environment/requirements.lock for the version)."
                )
            return subprocess.call(cmd, env={"HF_HUB_DISABLE_TELEMETRY": "1", **os.environ})

    repo, pattern = upstream_constants(script_text)
    pins, needed = stack.pins()["weights"], [f"{LOCAL_SUBDIR}/{rel}" for rel in stack.WEIGHT_FILES]
    os.makedirs(local_dir, exist_ok=True)
    present = [rel for rel in stack.WEIGHT_FILES if os.path.isfile(os.path.join(weights_dir, *rel.split("/")))]
    for rel in stack.WEIGHT_FILES:
        print(
            f"{PREFIX} {LOCAL_SUBDIR}/{rel}: {'found' if rel in present else 'not found, will download'}",
            file=out,
            flush=True,
        )
    if len(present) == len(stack.WEIGHT_FILES):
        print(
            f"{PREFIX} The weights are already in {weights_dir}, so there is nothing to download.", file=out, flush=True
        )
    else:
        # List the required files last, since an older hf uses only the last --exclude.
        kept = [name for name in (*pins["other_files"], *needed) if os.path.isfile(os.path.join(local_dir, name))]
        cmd = hf_command(repo, pattern, local_dir, exclude=kept) + ["--revision", pins["revision"]]
        print(f"{PREFIX} Downloading the weights to {local_dir} with: {' '.join(cmd)}", file=out, flush=True)
        try:
            rc = runner(cmd)
        except OSError as e:
            print(
                f"{PREFIX} FAILED: Couldn't download or save the weights. {type(e).__name__}: {e}", file=out, flush=True
            )
            return EXIT_FAIL
        finally:
            for name, sha256 in pins["other_files"].items():
                path = os.path.join(local_dir, name)
                if name not in kept and os.path.isfile(path) and sha256_file(path) != sha256:
                    os.remove(path)
                    print(f"{PREFIX} WARNING: Discarded optional file {name} (wrong checksum).", file=out, flush=True)
        if rc != 0:
            print(
                f"{PREFIX} FAILED: The download exited with code {rc} (see above). Run this command again to retry.",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    rec = census(weights_dir)
    for line in rec.get("lines", []):
        print(f"{PREFIX} {line}", file=out, flush=True)
    missing = list(rec.get("missing", []))
    off = [rel for rel, f in rec.get("files", {}).items() if not f.get("missing") and not f.get("pinned")]
    if missing or off:
        found = [
            f"{rel} sha256={rec['files'][rel].get('sha256')} (pin {rec['files'][rel].get('pin_sha256')})" for rel in off
        ]
        print(
            f"{PREFIX} REFUSED: The weights in {weights_dir} failed verification. Missing: "
            f"{', '.join(missing) or 'none'}. Not verified (see above): {', '.join(found) or 'none'}. Delete any bad "
            "file, then run this command again.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {len(stack.WEIGHT_FILES)}/{len(stack.WEIGHT_FILES)} files verified. To use them, run: "
        f"export GENIE3_WEIGHTS={shlex.quote(weights_dir)}"
        + (" (optional, because this is the default location)" if _is_checkout(local_dir) else ""),
        file=out,
        flush=True,
    )
    return EXIT_OK


def _is_checkout(local_dir: str) -> bool:
    root = os.environ.get("GENIE3_ROOT")
    return bool(root) and os.path.realpath(root) == os.path.realpath(local_dir)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m genie3_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
