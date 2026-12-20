"""Download the ESM-IF1 checkpoint into a directory and verify its size and SHA-256.

    python -m esm_if1_opt.weights DIR
"""

import os
import shlex
import sys

from opt_core import gates, weights_folder

from . import stack
from .lines import PREFIX

PINS_REL = os.path.join("stock", "PINS.json")


def pin(tree=None):
    return gates.load_pins(os.path.join(tree or stack.tree_home(), PINS_REL))["weights"]


def hub_transfer(url, dst):
    from torch import hub

    hub.download_url_to_file(url, dst, hash_prefix=pin()["sha256"], progress=sys.stderr.isatty())


def digest_check(path, want):
    """Return (ok, message) from checking a file's size and SHA-256 against `want`."""
    if not os.path.isfile(path):
        return False, f"{path} is missing or is not a file"
    n = os.path.getsize(path)
    if n != int(want["bytes"]):
        return False, f"{path} has the wrong size ({n} bytes, expected {want['bytes']})"
    digest = gates.sha256_file(path)
    if digest != want["sha256"]:
        return False, f"{path} has the wrong SHA-256 checksum ({digest[:16]}..., expected {want['sha256'][:16]}...)"
    return True, f"{n} bytes, SHA-256 checksum matches"


def fetch(directory, want=None, transfer=hub_transfer):
    """Download the checkpoint into `directory` if missing, verify it, and return an exit code."""
    want = want or pin()
    directory = stack.absolute(directory)
    dst = os.path.join(directory, want["file"])
    if detour := stack.detour(dst):
        print(f"{PREFIX} WEIGHTS FAILED: {detour}", file=sys.stderr)
        return 1
    os.makedirs(directory, exist_ok=True)
    if os.path.isfile(dst):
        print(f"{PREFIX} weights: {want['file']} is already in {directory}. Skipping the download.", file=sys.stderr)
    elif os.path.islink(dst):
        print(
            f"{PREFIX} WEIGHTS FAILED: {dst} is a link to {os.readlink(dst)}, which is not a file. Make that file "
            "available, or delete the link",
            file=sys.stderr,
        )
        return 1
    else:
        print(f"{PREFIX} weights: downloading {want['source_url']} to {dst}", file=sys.stderr)
        try:
            transfer(want["source_url"], dst)
        except BaseException as e:  # noqa: BLE001
            print(
                f"{PREFIX} WEIGHTS FAILED: could not download {want['file']} to {directory} ({type(e).__name__}: "
                f"{e}). Run the command again to retry.",
                file=sys.stderr,
            )
            return 1
    ok, sentence = digest_check(dst, want)
    weights_folder.record_check(dst, ok)
    if not ok:
        print(
            f"{PREFIX} WEIGHTS FAILED: {sentence}. Move or delete it, then run the command "
            "again to download a new copy.",
            file=sys.stderr,
        )
        return 1
    print(f"{PREFIX} WEIGHTS OK: {dst} ({sentence})")
    print(f"{PREFIX} weights: to use this checkpoint, run: export ESM_IF1_WEIGHTS={shlex.quote(dst)}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m esm_if1_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return 2
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
