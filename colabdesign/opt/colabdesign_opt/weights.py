"""Download AlphaFold-Multimer v3 parameters and check them against pinned SHA-256 hashes.

Usage:
    python -m colabdesign_opt.weights DIR
"""

import os
import shlex
import shutil
import sys
import tarfile
from urllib.request import urlopen

from . import cli, names

TAG = "[colabdesign-opt install]"
PARAMS_SUBDIR = "params"


def _say(out, msg):
    out.write(msg + "\n")
    out.flush()


def extract_members(source, params_dir, wanted, out=sys.stdout, opener=urlopen):
    """Extract members named in `wanted` from the streamed tar archive at `source`.

    Returns the set of names written.
    """
    remaining, written = set(wanted), set()
    if not remaining:
        return written
    with opener(source) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if name not in remaining or not member.isfile():
                continue
            dest = os.path.join(params_dir, name)
            tmp = dest + ".part"
            _say(out, f"{TAG} extracting {name} ({member.size / 2**20:.0f} MB) from the archive")
            src = tar.extractfile(member)
            try:
                if os.path.lexists(tmp):  # A leftover `.part` file may be a symlink.
                    os.unlink(tmp)
                with open(tmp, "xb") as fh:
                    shutil.copyfileobj(src, fh, length=1 << 20)
                os.replace(tmp, dest)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            written.add(name)
            remaining.discard(name)
            if not remaining:
                break
    return written


def fetch(directory, files=None, source=None, out=sys.stdout, opener=urlopen, matcher=None):
    """Fetch missing parameter files into <directory>/params/, then check every file's hash.

    Returns 0 if all files match their pinned hashes, else 1.
    """
    root = names.absolute(os.path.expanduser(directory))
    params = os.path.join(root, PARAMS_SUBDIR)
    os.makedirs(params, exist_ok=True)
    module = pins = None
    if files is None or source is None or matcher is None:
        module, pins = cli.check_pins_module()
    files = dict(pins["weights"]["files"]) if files is None else files
    source = pins["weights"]["source"] if source is None else source
    if matcher is None:
        matcher = lambda d: module.check_weights(pins, d)  # noqa: E731
    missing = []
    for name in files:
        if os.path.isfile(os.path.join(params, name)):
            _say(out, f"{TAG} present  {PARAMS_SUBDIR}/{name} (kept; checked below)")
        else:
            missing.append(name)
            _say(out, f"{TAG} missing  {PARAMS_SUBDIR}/{name}")
    if missing:
        _say(out, f"{TAG} fetching {len(missing)} file(s) from {source}")
        written = extract_members(source, params, missing, out=out, opener=opener)
        short = [n for n in missing if n not in written]
        if short:
            for n in short:
                _say(out, f"{TAG} FAILED  {PARAMS_SUBDIR}/{n}: not found in {source}")
            _say(
                out,
                f"{TAG} FAILED: {len(short)}/{len(files)} files could not be downloaded. Put them in {params} "
                "and run the install again.",
            )
            return 1
    bad, detail = matcher(root)
    off = []
    for name in files:
        d = detail.get(name)
        if isinstance(d, dict) and d.get("pinned"):
            continue
        off.append(name)
        if isinstance(d, dict):
            _say(
                out,
                f"{TAG} REFUSED {PARAMS_SUBDIR}/{name}: sha256 {d['sha256'][:16]} "
                f"({d['bytes']} bytes) does not match the expected {d['pinned_sha256'][:16]} ({d['pinned_bytes']} "
                "bytes). If it is a damaged download, delete it and run the install again.",
            )
        else:
            _say(out, f"{TAG} REFUSED {PARAMS_SUBDIR}/{name}: file not found after the download")
    if off:
        _say(out, f"{TAG} REFUSED: {len(off)}/{len(files)} files in {root} could not be verified: {', '.join(off)}")
        return 1
    _say(
        out,
        f"{TAG} WEIGHTS OK: {len(files)}/{len(files)} files verified in {root}. To use them, run: export "
        f"{cli.ENV_PARAMS}={shlex.quote(root)}",
    )
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        sys.stderr.write(
            "usage: python -m colabdesign_opt.weights DIR\n"
            f"Download the five AlphaFold-Multimer v3 weights files to DIR/{PARAMS_SUBDIR}/ and "
            "verify their checksums.\n"
        )
        return 2
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
