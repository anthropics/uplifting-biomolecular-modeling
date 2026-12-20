"""Fetch the OpenFold3-preview2 checkpoint and convert it to parameters for this model.

Used by `run.sh install`. Conversion runs the upstream converter script, which needs `torch` (CPU is
enough). The checkpoint and the converted parameters are checked against pinned sha256 hashes.
Existing parameters are not overwritten.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import List, Optional

from . import report as _report, stack, variants as _variants

CONVERTER = "convert_of3_weights.py"


@contextlib.contextmanager
def _new_file(out_dir: str, name: str):
    """Yield a temp file, then save it as `name` unless it is empty or `name` exists.

    Uses a directory descriptor because `out_dir` may change while the file is open.
    """
    folder, part = os.open(out_dir, os.O_DIRECTORY), os.urandom(8).hex() + ".part"
    try:
        with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=folder), "wb") as file:
            yield file
            size = file.seek(0, os.SEEK_END)
        if size and not os.access(name, os.F_OK, dir_fd=folder):
            os.replace(part, name, src_dir_fd=folder, dst_dir_fd=folder)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(part, dir_fd=folder)
        os.close(folder)


def fetch(variant: str, out_dir: str) -> dict:
    ck = _variants.info(variant)["checkpoint"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, ck["file"])
    res = {"variant": variant, "url": ck["url"], "path": path, "exit_code": 0}
    try:
        with urllib.request.urlopen(ck["url"]) as r, _new_file(out_dir, ck["file"]) as f:
            for chunk in iter(lambda: r.read(1 << 22), b""):
                f.write(chunk)
            if f.tell() < ck["bytes"]:
                raise OSError("the file is incomplete. Try again")
    except (OSError, urllib.error.URLError) as e:
        res.update(exit_code=1, ok=False, reason=f"download failed: {e}")
        return res
    res.update(check_checkpoint(path, variant))
    if not res["ok"]:
        res["reason"] = (
            f"the checkpoint's checksum or size doesn't match stock/PINS.json. If {path} is a "
            "damaged download, delete it"
        )
    return res


def check_checkpoint(path: str, variant: str) -> dict:
    ck = _variants.info(variant)["checkpoint"]
    size, digest = os.path.getsize(path), stack.sha256_file(path)
    return {
        "bytes": size,
        "sha256": digest,
        "expected_sha256": ck["sha256"],
        "expected_bytes": ck["bytes"],
        "ok": digest in (ck["sha256"], ck["registry_sha256"]),
    }


def converter_path(repo: Optional[str] = None) -> str:
    repo = repo or stack.repo_dir()
    conv = os.path.join(repo, CONVERTER)
    if not os.path.isfile(conv):
        raise FileNotFoundError(
            f"{CONVERTER} not found in {repo}. Set {stack.ENV_REPO} to your checkout of sokrypton/alphafold3 "
            "v3.1.4 (README.md, Setup)"
        )
    return conv


def convert(
    variant: str, checkpoint: str, out_dir: Optional[str] = None, repo: Optional[str] = None, py: Optional[str] = None
) -> dict:
    repo, py = repo or stack.repo_dir(), py or stack.venv_python()
    out_dir = out_dir or _variants.params_dir(variant)
    if not out_dir:
        raise ValueError(f"{stack.ENV_PARAMS_ROOT} is not set. Set it, or pass --output_dir")
    conv = converter_path(repo)
    res: dict = {"variant": variant, "checkpoint": os.path.abspath(checkpoint), "out_dir": out_dir, "converter": conv}
    os.makedirs(out_dir, exist_ok=True)
    stack.avoid_shared_tmpdir()
    t0, path_of = time.time(), lambda file: f"/proc/self/fd/{file.fileno()}"
    # Convert an unnamed copy so the checkpoint can't change after hashing.
    copy = (
        open(os.memfd_create("checkpoint"), "wb")
        if hasattr(os, "memfd_create")
        else tempfile.TemporaryFile(dir=os.path.realpath(out_dir))
    )
    with copy, _new_file(out_dir, _variants.PARAMS_FILE) as made, tempfile.TemporaryDirectory() as private:
        shutil.copyfile(checkpoint, path_of(copy))
        res["checkpoint_check"] = check_checkpoint(path_of(copy), variant)
        if not res["checkpoint_check"]["ok"]:
            res["status"] = "FAIL"
            res["reason"] = (
                f"the checkpoint's checksum or size doesn't match stock/PINS.json. If {checkpoint} is a "
                "damaged download, delete it"
            )
            return res
        os.symlink(path_of(made), os.path.join(private, _variants.PARAMS_FILE))
        cmd = [py, conv, "--of3_checkpoint", path_of(copy), "--output_dir", private]
        p = subprocess.run(
            cmd,
            cwd=repo,
            text=True,
            capture_output=True,
            env=stack.model_process_env(),
            pass_fds=[copy.fileno(), made.fileno()],
        )
        if p.returncode:
            made.truncate(0)
    sys.stderr.write((p.stdout[-3000:] + p.stderr[-2000:]).replace(private, out_dir))
    res.update(command=cmd, exit_code=p.returncode, wall_s=round(time.time() - t0, 1))
    res["params"] = _variants.check_params(variant, model_dir=out_dir, digest=True, refresh=True)
    res["status"] = (
        "PASS" if p.returncode == 0 and res["params"].get("present") and res["params"].get("matches_pin") else "FAIL"
    )
    if res["status"] == "FAIL":
        res["reason"] = (
            f"the converter exited with code {p.returncode}"
            if p.returncode
            else (
                res["params"].get("reason")
                or "the weights that would load from that folder don't match stock/PINS.json"
            )
        )
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m af3_jax_opt.convert",
        description="Downloads the OpenFold3 checkpoint and converts it to AlphaFold 3's format.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--variant", required=True, choices=_variants.VARIANTS)
    p.add_argument("out_dir")
    p = sub.add_parser("convert")
    p.add_argument("--variant", required=True, choices=_variants.VARIANTS)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", default=None)
    p = sub.add_parser("install")
    p.add_argument("--variant", action="append", choices=_variants.VARIANTS, default=None)
    p.add_argument(
        "--checkpoint_dir",
        default=None,
        help="directory for the checkpoint, which is downloaded if it isn't already there",
    )
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        r = fetch(a.variant, a.out_dir)
        _report.emit(
            _report.line(
                "FETCH",
                variant=a.variant,
                path=r.get("path"),
                sha256_ok=r.get("ok"),
                rc=r["exit_code"],
                reason=r.get("reason"),
            )
        )
        return 0 if r.get("ok") else 1
    if a.cmd == "convert":
        r = convert(a.variant, a.checkpoint, a.output_dir)
        _report.emit(
            _report.line(
                "CONVERT",
                variant=a.variant,
                status=r["status"],
                out_dir=r["out_dir"],
                sha256=(r.get("params") or {}).get("sha256"),
                matches_pin=(r.get("params") or {}).get("matches_pin"),
                reason=r.get("reason"),
            )
        )
        return 0 if r["status"] == "PASS" else 1
    if a.cmd == "install":
        rc = 0
        ck_dir = a.checkpoint_dir or os.path.join(stack.params_root() or ".", "checkpoints")
        for v in a.variant or list(_variants.VARIANTS):
            have = _variants.check_params(v, digest=True, refresh=True)
            if have.get("present") and have.get("matches_pin"):
                _report.emit(
                    _report.line(
                        "CONVERT",
                        variant=v,
                        status="PRESENT",
                        out_dir=_variants.params_dir(v),
                        sha256=have.get("sha256"),
                        matches_pin=True,
                    )
                )
                continue
            if have.get("present"):
                _report.emit(
                    _report.line(
                        "CONVERT",
                        variant=v,
                        status="FAIL",
                        out_dir=have["dir"],
                        sha256=have["sha256"],
                        matches_pin=False,
                        reason=(
                            f"{have['file']!r} doesn't match the default weights, and was left unchanged. To get the "
                            "default weights, move or delete it and install again"
                        ),
                    )
                )
                rc = 1
                continue
            path = os.path.join(ck_dir, _variants.info(v)["checkpoint"]["file"])
            if not os.path.isfile(path):
                r = fetch(v, ck_dir)
                _report.emit(
                    _report.line(
                        "FETCH",
                        variant=v,
                        path=r.get("path"),
                        sha256_ok=r.get("ok"),
                        rc=r["exit_code"],
                        reason=r.get("reason"),
                    )
                )
                if not r.get("ok"):
                    rc = 1
                    continue
            r = convert(v, path)
            _report.emit(
                _report.line(
                    "CONVERT",
                    variant=v,
                    status=r["status"],
                    out_dir=r["out_dir"],
                    sha256=(r.get("params") or {}).get("sha256"),
                    matches_pin=(r.get("params") or {}).get("matches_pin"),
                    reason=r.get("reason"),
                )
            )
            rc = rc or (0 if r["status"] == "PASS" else 1)
        return rc
    return 2


if __name__ == "__main__":
    sys.exit(main())
