"""Download BoltzGen weights and data files and check them against pinned sha256 hashes.

Usage:
    python -m boltzgen_opt.weights DIR
"""

from __future__ import annotations

import os
import re
import shlex
import sys
import tempfile
from typing import Callable, List, Optional

PREFIX = "[boltzgen-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
CACHE_PATH = re.compile(
    r"^(?P<kind>models|datasets)--(?P<org>[^/]+)--(?P<name>[^/]+)/snapshots/(?P<rev>[0-9a-f]{40})/(?P<filename>.+)$"
)
REPO_TYPES = {"models": "model", "datasets": "dataset"}


def parse_cache_path(rel: str) -> Optional[dict]:
    """Parse a Hugging Face cache path into repository fields, or return None."""
    m = CACHE_PATH.match(rel)
    if not m:
        return None
    return {
        "repo_id": f"{m['org']}/{m['name']}",
        "repo_type": REPO_TYPES[m["kind"]],
        "revision": m["rev"],
        "filename": m["filename"],
        "repo_dir": f"{m['kind']}--{m['org']}--{m['name']}",
    }


def upstream_route(
    cache_dir: str, download: Optional[Callable[..., object]] = None
) -> Callable[[str], Optional[Callable[[], object]]]:
    if download is None:
        # Use upstream's downloader, as in boltzgen.cli.boltzgen get_artifact_path.
        from huggingface_hub import hf_hub_download as download

    def route(rel: str):
        a = parse_cache_path(rel)
        if a is None:
            return None
        return lambda: download(
            a["repo_id"],
            a["filename"],
            repo_type=a["repo_type"],
            revision=a["revision"],
            library_name="boltzgen",
            cache_dir=cache_dir,
        )

    return route


def read_ref(ref: str) -> Optional[str]:
    try:
        with open(ref, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def point_refs(cache_dir: str, files: List[dict], out) -> List[str]:
    """Point each repository's refs/main at its pinned snapshot, for offline lookups."""
    seen = {}
    for w in files:
        a = parse_cache_path(w["file"])
        if a is not None:
            seen[a["repo_dir"]] = a["revision"]
    for repo_dir, rev in sorted(seen.items()):
        ref = os.path.join(cache_dir, repo_dir, "refs", "main")
        now = read_ref(ref)
        if now == rev:
            print(
                f"{PREFIX} {repo_dir}/refs/main: already points to the expected snapshot {rev[:12]}",
                file=out,
                flush=True,
            )
            continue
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(ref)) as new:  # Never leave the ref half written.
            with open(os.path.join(new, "main"), "w", encoding="utf-8") as fh:
                fh.write(rev)
            os.replace(fh.name, ref)
        print(
            f"{PREFIX} {repo_dir}/refs/main: "
            f"{'written' if now is None else 'was ' + repr(now[:12])[1:-1] + ', updated'}, now points to the "
            f"expected snapshot {rev[:12]}",
            file=out,
            flush=True,
        )
    # Return any refs that are still wrong.
    return [
        ref
        for repo_dir, rev in seen.items()
        if read_ref(ref := os.path.join(cache_dir, repo_dir, "refs", "main")) != rev
    ]


def check(cache_dir: str, files: List[dict], digest: Optional[Callable[[str], str]] = None) -> dict:
    import time
    from opt_core import weights_folder

    if digest is None:
        from opt_core.gates import sha256_file as digest
    t0 = time.time()
    unknown = []
    for w in files:
        p = os.path.join(cache_dir, w["file"])
        found = digest(p) if os.path.isfile(p) else None
        weights_folder.record_check(p, found == w["sha256"])
        if found != w["sha256"]:
            unknown.append({"file": w["file"], "sha256": found})
    return {
        "status": "unknown" if unknown else "pinned",
        "files": len(files),
        "unknown": unknown,
        "seconds": round(time.time() - t0, 1),
    }


def fetch(
    cache_dir: str,
    files: Optional[List[dict]] = None,
    route: Optional[Callable[[str], Optional[Callable[[], object]]]] = None,
    digest: Optional[Callable[[str], str]] = None,
    out=None,
) -> int:
    """Download missing files, update refs, and verify each file's sha256 against its pin."""
    out = out or sys.stdout
    if files is None:
        from . import stack

        files = stack.pins()["weights"]["files"]
    from opt_core import weights_folder

    cache_dir = weights_folder.for_install(PREFIX, cache_dir, [w["file"] for w in files], hub=True)
    try:
        if route is None:
            route = upstream_route(cache_dir)
    except Exception as e:  # noqa: BLE001
        print(f"{PREFIX} FAILED: {type(e).__name__}: {e}", file=out, flush=True)
        return EXIT_FAIL
    for w in files:
        rel = w["file"]
        target = os.path.join(cache_dir, rel)
        state = "present" if os.path.isfile(target) else "fetching"
        print(
            f"{PREFIX} {rel}: {state}"
            + (" (from Hugging Face at the required snapshot)" if state == "fetching" else ""),
            file=out,
            flush=True,
        )
        if state == "present":
            continue
        call = route(rel)
        if call is None:
            print(
                f"{PREFIX} FAILED: {rel} in stock/PINS.json is not a Hugging Face cache path "
                "(<models|datasets>--<org>--<name>/snapshots/<snapshot>/<file>)",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        try:
            call()
        except Exception as e:  # noqa: BLE001
            print(
                f"{PREFIX} FAILED fetching {rel}: {type(e).__name__}: {e}. Fix the issue, then re-run this step. Files "
                "already fetched are kept",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
        if not os.path.isfile(target):
            print(f"{PREFIX} FAILED: {rel} not found at {target} after the fetch", file=out, flush=True)
            return EXIT_FAIL
    if wrong := point_refs(cache_dir, files, out):
        print(
            f"{PREFIX} ERROR: {wrong[0]} does not point to the expected snapshot. "
            "Re-run this step with an empty directory",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    for name in (name for w in files for name in (w["file"], w["file"].split("/")[0] + "/refs/main")):
        if weights_folder.can_change(path := os.path.join(cache_dir, name)):
            print(
                f"{PREFIX} ERROR: the path {path} goes through a link, so a run could read a different file. "
                "Replace the link with a copy",
                file=out,
                flush=True,
            )
            return EXIT_FAIL
    wid = check(cache_dir, files, digest)
    for u in wid["unknown"]:
        print(f"{PREFIX} {u['file']}: checksum {(u['sha256'] or 'absent')[:16]}… does not match", file=out, flush=True)
    if wid["status"] != "pinned":
        bad = [u["file"] for u in wid["unknown"]]
        print(
            f"{PREFIX} ERROR: {len(bad)} of {wid['files']} files under {cache_dir} have an unexpected checksum: "
            f"{', '.join(bad)}. Re-run this step with an empty directory",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{PREFIX} WEIGHTS OK: {wid['files']}/{len(files)} files under {cache_dir} have the expected checksum. Run: "
        f"export BOLTZGEN_CACHE={shlex.quote(cache_dir)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print("usage: python -m boltzgen_opt.weights DIR   (run.sh install --weights DIR)", file=sys.stderr)
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
