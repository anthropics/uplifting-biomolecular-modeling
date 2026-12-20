"""Check the converted OpenFold3-preview2 weights in DIR against their pinned SHA-256.

With --fetch, download and convert the checkpoint if DIR has none.

    python -m af3_torch_opt.weights DIR [--fetch]
"""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Callable, List, Optional

from . import stack

PREFIX = "[af3-torch-opt install]"
EXIT_OK, EXIT_MISSING, EXIT_USAGE = 0, 1, 2


def check(
    directory: str,
    pins: Optional[dict] = None,
    judge: Optional[Callable[[dict], dict]] = None,
    out=sys.stdout,
    fetch: bool = False,
    opener=urllib.request.urlopen,
) -> int:
    """Check the checkpoint under `directory` against the pinned hashes and print the result.

    Sets AF3_TORCH_PARAMS_DIR to `directory`, which the hash check reads to find the checkpoint.
    """
    pins = stack.pins() if pins is None else pins
    judge = stack.pins_tool().digest_report if judge is None else judge
    d = stack.absolute(directory)
    os.environ["AF3_TORCH_PARAMS_DIR"] = d
    rep = judge(pins)
    spec = pins["variants"]["p2"]
    pinned = spec["converted"]
    verdict = rep.get("verdict")
    if verdict == "pinned":
        print(f"{PREFIX} WEIGHTS OK: {rep['file']} is the expected {spec['name']} checkpoint (sha256 {rep['sha256'][:16]}…, {pinned['bytes']} bytes). "
              f"To use these weights, run: export AF3_TORCH_PARAMS_DIR={shlex.quote(d)}", file=out, flush=True)
        return EXIT_OK
    if verdict == "unpinned":
        print(f"{PREFIX} WEIGHTS UNPINNED: {rep['file']} (sha256 {rep['sha256'][:16]}…) does not match the expected {pinned['file']} ({pinned['sha256'][:16]}…, {pinned['bytes']} bytes); "
              f"{stack.UNPINNED_WORDS}. To use these weights, run: export AF3_TORCH_PARAMS_DIR={shlex.quote(d)}", file=out, flush=True)
        return EXIT_OK
    if fetch:
        rc = fetch_and_convert(d, pins, out=out, opener=opener)
        return rc if rc != EXIT_OK else check(d, pins, judge, out, fetch=False)
    ck = spec.get("checkpoint") or {}
    print(
        f"{PREFIX} WEIGHTS MISSING: no weights file (*.bin.zst or *.bin) found in {d}. Run `run.sh install --weights "
        f"{shlex.quote(d)} --fetch` to download the {spec['name']} "
        f"checkpoint{' (%d MB)' % (ck['bytes'] // 10**6) if ck.get('bytes') else ''} and convert it on the CPU, or "
        f"copy an already converted {pinned['file']} into that directory and try again.",
        file=out,
        flush=True,
    )
    return EXIT_MISSING


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_and_convert(d: str, pins: dict, out=sys.stdout, opener=urllib.request.urlopen, runner=subprocess.run) -> int:
    """Download the OpenFold3-preview2 checkpoint if needed and convert it into `d`.

    The converter runs on the JAX environment's Python.
    """
    spec = pins["variants"]["p2"]
    ck, cv, pinned = spec["checkpoint"], spec["converter"], spec["converted"]
    jax_py, repo = stack.jax_python(), stack.jax_repo()
    script = os.path.join(repo or "", cv["script"])
    if not (jax_py and os.path.isfile(jax_py) and os.access(jax_py, os.X_OK)):
        print(
            f"{PREFIX} WEIGHTS CONVERT FAILED: AF3_TORCH_JAX_PY ({jax_py or 'not set'}) is not an executable "
            f"interpreter. Set it to {stack.REQUIRED['AF3_TORCH_JAX_PY']}.",
            file=out,
            flush=True,
        )
        return EXIT_MISSING
    if not (repo and os.path.isfile(script)):
        print(
            f"{PREFIX} WEIGHTS CONVERT FAILED: {cv['script']} not found under AF3_TORCH_JAX_REPO "
            f"({repo or 'not set'}). Set that variable to {stack.REQUIRED['AF3_TORCH_JAX_REPO']}.",
            file=out,
            flush=True,
        )
        return EXIT_MISSING
    ckdir = os.path.join(d, "checkpoint")
    path = os.path.join(ckdir, ck["file"])
    for target in path + ".part", os.path.join(d, pinned["file"]):
        if os.path.islink(target) or os.path.isfile(target) and os.stat(target).st_nlink > 1:
            print(
                f"{PREFIX} WEIGHTS FETCH FAILED: {target} is a symbolic or hard link, so writing it would change "
                "another file. Remove it and try again.",
                file=out,
                flush=True,
            )
            return EXIT_MISSING
    os.makedirs(ckdir, exist_ok=True)
    if os.path.isfile(path) and _sha256(os.path.realpath(path, strict=True)) == ck["sha256"]:
        print(
            f"{PREFIX} FETCH kept file={path} sha256={ck['sha256'][:16]}… (already downloaded, checksum matches)",
            file=out,
            flush=True,
        )
    elif os.path.islink(ckdir) and os.path.lexists(path):
        print(
            f"{PREFIX} WEIGHTS FETCH FAILED: the download would overwrite {path}, in a linked folder. Move that file "
            "or remove the link, then try again.",
            file=out,
            flush=True,
        )
        return EXIT_MISSING
    else:
        t0 = time.time()
        part = path + ".part"
        try:
            with opener(ck["url"]) as r, open(part, "wb") as f:
                for chunk in iter(lambda: r.read(1 << 22), b""):
                    f.write(chunk)
        except (OSError, urllib.error.URLError) as e:
            print(
                f"{PREFIX} WEIGHTS FETCH FAILED url={ck['url']} ({e.__class__.__name__}: {e}). Check your network "
                f"connection, or download the file into {ckdir} yourself, then try again.",
                file=out,
                flush=True,
            )
            return EXIT_MISSING
        got = _sha256(part)
        if got != ck["sha256"]:
            print(
                f"{PREFIX} WEIGHTS FETCH FAILED url={ck['url']} sha256={got[:16]}… "
                f"does not match the expected checksum {ck['sha256'][:16]}… The download ({os.path.getsize(part)} "
                f"bytes) was not converted, and is kept as {part}",
                file=out,
                flush=True,
            )
            return EXIT_MISSING
        os.replace(part, path)
        print(
            f"{PREFIX} FETCH downloaded url={ck['url']} file={path} bytes={os.path.getsize(path)} sha256={got[:16]}… "
            f"(checksum matches) wall_s={time.time() - t0:.0f}",
            file=out,
            flush=True,
        )
    # Convert in a temporary subdirectory so a partial file is not taken for the weights.
    with tempfile.TemporaryDirectory(prefix=".converting-", dir=d) as tmp:
        # Resolve symlinks so the converter loads the file that was hashed.
        cmd = [jax_py, script, "--of3_checkpoint", os.path.realpath(path, strict=True), "--output_dir", tmp]
        t0 = time.time()
        print(f"{PREFIX} CONVERT running {' '.join(cmd)} (in {repo}, on the CPU)", file=out, flush=True)
        rc = runner(cmd, cwd=repo, env=stack.model_process_env(jax=True)).returncode
        if rc == 0 and os.path.isfile(converted := os.path.join(tmp, pinned["file"])):
            os.replace(converted, os.path.join(d, pinned["file"]))
    made = os.path.join(d, pinned["file"])
    if rc != 0 or not os.path.isfile(made):
        print(
            f"{PREFIX} WEIGHTS CONVERT FAILED rc={rc} — {cv['script']} could not create {made}. See its output above.",
            file=out,
            flush=True,
        )
        return EXIT_MISSING
    print(
        f"{PREFIX} CONVERT done file={made} bytes={os.path.getsize(made)} wall_s={time.time() - t0:.0f}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    fetch = "--fetch" in argv
    argv = [x for x in argv if x != "--fetch"]
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m af3_torch_opt.weights DIR [--fetch]   (run.sh install --weights DIR [--fetch])",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return check(argv[0], fetch=fetch)


if __name__ == "__main__":
    sys.exit(main())
