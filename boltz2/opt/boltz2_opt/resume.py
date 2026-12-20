# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Skip inputs already finished by an identical job.

A marker file per input and seed stores the job's hash, ending in "?" while the job overwrites
another job's files. Markers are emptied, not deleted, because folder sync tools may not
propagate deletions.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import stat
import struct
import time
from pathlib import Path

from . import report, stack
from .settings import stock_defaults
from .sources import Refusal

# Settings left out of the job hash. They are tracked elsewhere or don't affect results beyond rounding.
IDLE = (
    "override", "given", "options", "run_off", "preprocessing_threads", "max_parallel_samples", "write_full_pae",
    "write_full_pde", "checkpoint", "affinity_checkpoint", "use_msa_server", "msa_server_url",
)


def _mark(out_dir: str, name: str, seed) -> Path:
    return Path(out_dir, f"boltz_results_{name}", "processed", f"job_s{seed}")


def _changed(path: str) -> int:
    return os.stat(path).st_mtime_ns if os.path.exists(path) else 0


def _files(name: str, settings: dict, affinity: bool) -> list:
    forms = [
        "{}.pdb" if settings["output_format"] == "pdb" else "{}.cif",
        "confidence_{}.json",
        "plddt_{}.npz",
        "pae_{}.npz",
        "pde_{}.npz",
    ]
    files = [form.format(f"{name}_model_{k}") for k in range(settings["diffusion_samples"]) for form in forms]
    return (
        files
        + [f"embeddings_{name}.npz"] * bool(settings["options"].get("write_embeddings"))
        + [f"affinity_{name}.json"] * affinity
    )


def _content(checkpoint: str) -> str:
    if not (os.path.isfile(checkpoint) and os.access(checkpoint, os.R_OK)):
        return ""
    with open(checkpoint, "rb") as file:
        is_zip, unread = file.read(2) == b"PK", file.seek(max(0, os.path.getsize(checkpoint) - (4 << 20)))
        # Hash the last 4 MiB, where zip files keep their checksums. Add the mtime for larger non-zip files.
        return f"{unread} {hashlib.sha256(file.read()).hexdigest()} {unread and not is_zip and _changed(checkpoint)}"


def _read(mark: Path) -> str:
    return mark.read_text() if mark.exists() else ""


def job_digests(items: list, settings: dict, with_affinity: set, how: list) -> dict:
    counted = (
        stock_defaults()
        | settings
        | settings["options"]
        | dict.fromkeys(IDLE)
        | {"num_workers": settings["num_workers"] == 0}
    )
    job = [how, counted, _content(settings["options"].get("checkpoint", ""))]
    affinity_weights = with_affinity and _content(
        settings["options"].get("affinity_checkpoint") or os.path.join(stack.cache_dir(), "boltz2_aff.ckpt")
    )
    text = lambda path: Path(path).read_bytes() if os.access(path, os.R_OK) else b""
    return {
        item["name"]: hashlib.sha256(
            json.dumps([job, item["name"] in with_affinity and affinity_weights], sort_keys=True).encode()
            + text(item["yaml"])
        ).hexdigest()
        for item in items
    }


def reserve(jobs: dict, seeds: list, out_dir: str):
    """Lock at most 1000 (input, seed) pairs, raising if a job with a different hash holds one.

    The returned file holds the locks, so keep it open.
    """
    starts = sorted(
        (int(hashlib.sha256(os.fsencode(f"{name}/{seed}")).hexdigest()[:10], 16) << 20, name)
        for name in jobs
        for seed in seeds
    )
    with contextlib.suppress(OSError):  # Read-only folder, or no file locking.
        os.makedirs(out_dir, exist_ok=True)
        file = open(os.path.join(out_dir, ".kit_locks"), "a+")
        locked = (
            lambda first, count: struct.unpack(
                "hhqqq", fcntl.fcntl(file, fcntl.F_GETLK, struct.pack("hhqqq", fcntl.F_WRLCK, 0, first, count, 0))
            )[0]
            != fcntl.F_UNLCK
        )
        for start, name in starts[:1000]:
            own = 1 + int(jobs[name][:4], 16)
            fcntl.lockf(file, fcntl.LOCK_SH | fcntl.LOCK_NB, 1, start + own)
            if locked(start, own) or locked(start + own + 1, 1 << 16):
                raise Refusal(
                    f"another call is already predicting an input named {name} in this --out_dir, with different "
                    "contents or options. Use a different --out_dir"
                )
        return file


@contextlib.contextmanager
def _no_setuid():
    """Stop shutil from copying the setuid and setgid bits, which would let others run a file as this user."""
    original, stat.S_IMODE = stat.S_IMODE, lambda mode: mode & 0o1777
    try:
        yield
    finally:
        stat.S_IMODE = original


@_no_setuid()
def keep_others_results(jobs: dict, seeds: list, out_dir: str, changed, settings: dict, with_affinity: set) -> None:
    found = []
    for name, digest in jobs.items():
        results = Path(out_dir, "by_seed", name)
        every_seed = sorted(folder for folder in results.glob("s*") if folder.name[1:].removeprefix("-").isdecimal())
        for folder in every_seed if name in changed else [results / f"s{seed}" for seed in seeds]:
            if any(folder.glob("[!.]*")) and (
                name in changed
                or _read(_mark(out_dir, name, folder.name[1:])) != digest
                or {*_files(name, settings, name in with_affinity)} - {*os.listdir(folder)}
            ):
                found.append(folder)
    if found:
        aside, places = f"replaced_{time.strftime('%Y%m%dT%H%M%S')}_{os.urandom(2).hex()}", set()
        for folder in found:
            # Results behind a symlink leading outside --out_dir stay there, so that no outside
            # files are moved into --out_dir.
            inside = folder.parent.resolve().is_relative_to(Path(out_dir).resolve())
            places.add(place := Path(out_dir if inside else folder.parent, aside))
            (place / folder.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.move(folder, place / folder.parent.name / folder.name)
        kept = ", ".join(sorted(map(str, places)))
        report.say(
            f"{report.PREFIX} NOTE: moved {len(found)} directories with unfinished results, results that a retry would "
            f"overwrite, or results of a different input, mode, option or version, to {kept}"
        )


def unfinished(items: list, seeds: list, out_dir: str, settings: dict, with_affinity: set, how: list) -> list:
    left = []
    for item, (name, digest) in zip(items, job_digests(items, settings, with_affinity, how).items()):
        affinity, finished = name in with_affinity, not settings["override"]
        (every := _mark(out_dir, name, "*")).parent.mkdir(parents=True, exist_ok=True)
        # Invalidate old results if the input needs reparsing, since its MSAs may change.
        if not (every.parent / "records" / f"{name}.json").exists():
            for mark in every.parent.glob(every.name):
                # Skip empty output folders, whose markers may belong to a running job.
                if stack.output_files(out_dir, name, mark.stem.removeprefix("job_s")):
                    mark.write_text("")
        for seed in seeds:
            mark, present = _mark(out_dir, name, seed), set(stack.output_files(out_dir, name, seed))
            if not present:
                mark.write_text(digest)
            elif _read(mark) != digest:
                mark.write_text(digest + "?")
            finished &= mark.read_text() == digest and present.issuperset(_files(name, settings, affinity))
        left += [item] * (not finished)
    return left


def remember(out_dir: str, jobs: dict, names, seeds: list) -> None:
    """Mark these inputs as finished unless another job has since claimed their folders."""
    for name in names:
        for mark in (_mark(out_dir, name, seed) for seed in seeds):
            if (there := _read(mark)) != jobs[name]:
                mark.write_text(jobs[name] if there == jobs[name] + "?" else "")


def forget(out_dir: str, units: list) -> None:
    for unit in units:
        _mark(out_dir, unit["name"], unit["seed"]).write_text("")
