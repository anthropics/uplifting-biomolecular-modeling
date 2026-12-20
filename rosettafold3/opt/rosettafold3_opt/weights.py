"""Check the RF3 checkpoint against its pinned sha256, and fetch it on install.

At run time, a checkpoint with a different hash only triggers a warning.

Usage:
    python -m rosettafold3_opt.weights DIR
"""

import errno
import os
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Optional

from . import digest_memo as _memo
from . import manifest as _manifest
from . import report as _report

ENV_DIGEST_DIR = "ROSETTAFOLD3_OPT_DIGEST_DIR"
REFRESH_VERBS = ("check",)  # Subcommands that rehash the checkpoint and update the hash cache.


def memo_dir(environ=None) -> str:
    env = os.environ if environ is None else environ
    if env.get(ENV_DIGEST_DIR):
        return env[ENV_DIGEST_DIR]
    tc = env.get("TRITON_CACHE_DIR")
    if tc:
        return os.path.join(os.path.abspath(tc), "weights")
    return os.path.join(os.path.expanduser("~"), ".cache", "rosettafold3_opt", "weights")


def memo_write_error(mdir: str):
    """Return None if `mdir` is writable, else the errno name."""
    try:
        os.makedirs(mdir, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".w-", dir=mdir)
        os.close(fd)
        os.unlink(tmp)
        return None
    except OSError as e:
        return errno.errorcode.get(e.errno, type(e).__name__)


def digest(path: str, verb: str = "pred", environ=None):
    """Return (sha256, cached_utc, memo_state), using the cache unless `verb` forces a rehash."""
    mdir = memo_dir(environ)
    refresh = verb in REFRESH_VERBS
    os.stat(path)
    werr = memo_write_error(mdir)
    if werr is None:
        sha, cached_utc = _memo.digest(path, mdir, refresh=refresh)
        return sha, cached_utc, "ok"
    if not refresh:
        try:
            sha, cached_utc = _memo.rank_digest(path, mdir)
            return sha, cached_utc, f"read_only:{werr}"
        except RuntimeError:
            pass
    return _memo.sha256_file(_memo.real_path(path)), None, f"unwritable:{werr}"


def pin_status(path: str, pins: dict | None, verb: str = "pred", environ=None) -> dict:
    sha, cached_utc, memo_state = digest(path, verb=verb, environ=environ)
    info = _manifest.checkpoint_info(path, pins, sha=sha)
    info["digest_memo_state"] = memo_state
    info["status"] = "pinned" if info.get("sha256_matches_pin") else "unknown"
    info["status_word"] = _memo.word(info["status"], cached_utc)
    info["digest_cached_utc"] = cached_utc
    info["digest_memo"] = os.path.join(memo_dir(environ), _memo.MEMO_NAME)
    return info


def line(info: dict) -> str:
    sha = (info.get("sha256") or "")[:12]
    pin = (info.get("pinned_sha256") or "")[:12]
    head = (
        f"WEIGHTS checkpoint={info.get('status_word') or info['status']} sha256={sha} bytes={info.get('bytes')} "
        f"file={os.path.basename(info.get('path') or '')}"
    )
    st = info.get("digest_memo_state") or "ok"
    if st != "ok":
        head += f" memo={st}:{info.get('digest_memo')}" + (
            "" if st.startswith("read_only") else " (checksum computed, not cached)"
        )
    if info["status"] == "pinned":
        return f"{head} (expected checkpoint, as listed in stock/PINS.json)"
    return (
        f"{head} (does not match the expected checksum {pin or '(none listed)'}, so results may differ). "
        "Fast and big modes can be less accurate with other weights, so compare a few results with --mode off. "
        "Continuing with this checkpoint."
    )


def announce(path: str, pins: dict | None, verb: str = "pred", file=None, environ=None) -> dict:
    """Return the checkpoint info for `path`, printing the WEIGHTS line when needed."""
    info = pin_status(path, pins, verb=verb, environ=environ)
    if (
        info["status"] != "pinned"
        or info["digest_memo_state"].startswith("unwritable")
        or verb == "check"
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        print(f"{_report.PREFIX} {line(info)}", file=file or sys.stderr, flush=True)
    return info


PREFIX_INSTALL = _report.PREFIX + " install"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
UPSTREAM_MODEL = "rf3"


def upstream_fetch(directory: str, python: Optional[str] = None) -> int:
    """Download the checkpoint with upstream's foundry downloader and return its exit code.

    Uses `python -m` to avoid running a different foundry from PATH.
    """
    cmd = [
        python or sys.executable,
        "-m",
        "foundry_cli.download_checkpoints",
        "install",
        UPSTREAM_MODEL,
        "--checkpoint-dir",
        directory,
    ]
    return subprocess.run(cmd).returncode


def fetch(
    directory: str, *, pins: Optional[dict] = None, route: Optional[Callable[[str], int]] = None, out=None
) -> int:
    """Download the pinned checkpoint into `directory` if absent, then verify its sha256."""
    out = out or sys.stderr
    if pins is None:
        from . import stack as _stack

        pins = _stack.pins()
    w = ((pins or {}).get("weights") or {}).get(UPSTREAM_MODEL) or {}
    name, want = w.get("filename"), (w.get("sha256") or "").lower()
    if not name or not want:
        print(
            f'{PREFIX_INSTALL} FAILED: stock/PINS.json "weights"."{UPSTREAM_MODEL}" is missing a '
            'filename or sha256 checksum',
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    from opt_core import weights_folder

    directory = weights_folder.for_install(PREFIX_INSTALL, directory, [name])
    target = os.path.join(directory, name)
    if os.path.isfile(target):
        print(f"{PREFIX_INSTALL} {name} already exists in {directory}. Verifying its checksum", file=out, flush=True)
    else:
        print(
            f"{PREFIX_INSTALL} Fetching {name} ({w.get('bytes', '?')} bytes, "
            f"{w.get('url', 'the registry URL')}) into {directory} with the rc-foundry downloader (foundry "
            f"install {UPSTREAM_MODEL} --checkpoint-dir {directory})",
            file=out,
            flush=True,
        )
        rc = weights_folder.checked_download(PREFIX_INSTALL, target, want, route or upstream_fetch, directory)
        if rc != 0:
            print(f"{PREFIX_INSTALL} FAILED: the RoseTTAFold3 downloader exited with code {rc}", file=out, flush=True)
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(f"{PREFIX_INSTALL} FAILED: {name} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    t0 = time.time()
    sha = _memo.sha256_file(target)
    secs = time.time() - t0
    size = os.path.getsize(target)
    if sha != want:
        print(
            f"{PREFIX_INSTALL} ERROR: {target} has sha256 {sha[:16]}…, expected {want[:16]}… ({size} bytes, expected "
            f"{w.get('bytes', '?')}). The file was left in place. Remove it and run this step again to fetch it again",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX_INSTALL} WEIGHTS OK: {target} has the expected checksum sha256={sha[:12]} bytes={size} ({secs:.0f} "
        f"s to verify). Next: export ROSETTAFOLD3_OPT_CKPT={shlex.quote(target)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m rosettafold3_opt.weights DIR   (same as run.sh install --weights DIR: fetches the "
            "expected checkpoint into DIR and verifies its checksum)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
