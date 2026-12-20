"""Load Flashzoi replicates from the Hugging Face cache and check them against pinned hashes.

To download the pinned weights:
    python -m flashzoi_opt.weights DIR
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Callable, List, Optional

from . import report as _report
from . import settings as _settings

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
WEIGHTS_WORDS = ("pinned", "not pinned")
WEIGHTS_NOTICE = "differs from the original weights, which are the ones that were tested"


class WeightsError(RuntimeError):
    """Raised when a checkpoint has no pin or is missing from the offline cache."""


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pin_for(pins: dict, repo: str) -> dict:
    w = (pins.get("weights") or {}).get(repo)
    if not w or not w.get("revision") or not w.get("model.safetensors_sha256"):
        raise WeightsError(f"stock/PINS.json is missing the revision or checksum for {repo}")
    return w


def resolve_file(repo: str, filename: str, revision: str) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo, filename=filename, revision=revision)
    except Exception as e:  # noqa: BLE001
        raise WeightsError(
            f"{repo}@{revision[:12]} {filename} was not found in the Hugging Face cache. Download it with 'run.sh "
            f"install --weights DIR' and set FLASHZOI_WEIGHTS=DIR (HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE')!r}, "
            f"HF_HOME={os.environ.get('HF_HOME')!r}): {type(e).__name__}: {str(e)[:200]}"
        ) from e


def assert_pins(pins: dict, repo: str) -> dict:
    """Hash a checkpoint's cached files and compare them with the pinned hashes.

    A mismatch does not raise. The returned record lists each difference.
    """
    w = pin_for(pins, repo)
    rev = w["revision"]
    p = resolve_file(repo, WEIGHTS_FILE, rev)
    n = os.path.getsize(p)
    t0 = time.perf_counter()
    sha = sha256_file(p)
    rec = {
        "repo": repo,
        "revision": rev,
        "model.safetensors": os.path.realpath(p),
        "model.safetensors_sha256": sha,
        "pinned_sha256": w["model.safetensors_sha256"],
        "snapshot": os.path.dirname(p),
        "bytes": n,
        "hash_s": round(time.perf_counter() - t0, 3),
    }
    # Skip macOS ._ metadata files.
    differs = [
        f"{name}: unexpected file"
        for name in sorted(os.listdir(rec["snapshot"]))
        if name.endswith(".json") and name != CONFIG_FILE and not name.startswith("._")
    ]
    if w.get("bytes") is not None and int(w["bytes"]) != n:
        differs.append(f"{WEIGHTS_FILE}: {n} bytes, expected {w['bytes']}")
    if sha != w["model.safetensors_sha256"]:
        differs.append(f"{WEIGHTS_FILE}: sha256 {sha[:16]}, expected {w['model.safetensors_sha256'][:16]}")
    cfg_pin = pins.get("config_json_sha256")
    if cfg_pin:
        c = resolve_file(repo, CONFIG_FILE, rev)
        csha = sha256_file(c)
        rec["config.json_sha256"] = csha
        if csha != cfg_pin:
            differs.append(f"{CONFIG_FILE}: sha256 {csha[:16]}, expected {cfg_pin[:16]}")
    rec["differs"] = differs
    rec["word"] = WEIGHTS_WORDS[1] if differs else WEIGHTS_WORDS[0]
    return rec


def weights_words(rec: dict) -> str:
    """Format one checkpoint's pin status for logging."""
    s = str(rec.get("model.safetensors_sha256"))[:12]
    name = f"{rec.get('repo')}@{str(rec.get('revision'))[:12]}"
    if rec.get("word") == WEIGHTS_WORDS[0]:
        return f"loading {name} (checksum {s} OK)"
    return f"WARNING: checkpoint {s} {WEIGHTS_NOTICE} ({name}: " + "; ".join(rec.get("differs") or []) + ")"


def say_weights(rec: dict, stream=None) -> str:
    return _report.emit(f"{_report.PREFIX} {weights_words(rec)}", stream)


def load_replicate(pins: dict, k: int, device: str = "cuda") -> tuple:
    """Load one replicate at its pinned revision. Return (model, record)."""
    from borzoi_pytorch import Borzoi
    from huggingface_hub.constants import HF_HUB_CACHE

    repo = _settings.HF_REPO_FMT.format(k=k)
    rec = assert_pins(pins, repo)
    say_weights(rec)
    t0 = time.perf_counter()
    # Without cache_dir, TRANSFORMERS_CACHE would take priority.
    model = Borzoi.from_pretrained(repo, revision=rec["revision"], cache_dir=HF_HUB_CACHE).to(device).eval()
    rec["load_s"] = round(time.perf_counter() - t0, 3)
    rec["replicate"] = k
    return model, rec


def load_replicates(pins: dict, replicates=None, device: str = "cuda", after_each=None) -> tuple:
    """Load replicates in order, calling `after_each(model, record)` after each load."""
    reps = list(replicates if replicates is not None else _settings.DEFAULT.replicates)
    models: List = []
    records: List[dict] = []
    for k in reps:
        m, rec = load_replicate(pins, k, device)
        if after_each is not None:
            after_each(m, rec)
        models.append(m)
        records.append(rec)
    return models, records


INSTALL_PREFIX = "[flashzoi-opt install]"
EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2
FETCHED_FILES = (CONFIG_FILE, WEIGHTS_FILE)
_OFFLINE_TRUE = ("1", "ON", "YES", "TRUE")


def absolute(path) -> str:
    """Return the absolute form of `path`.

    Unlike os.path.abspath, resolve symlinks before any '..', as the OS does.
    """
    parts = os.fspath(path).split(os.sep)
    if os.pardir not in parts:
        return os.path.abspath(path)
    end = len(parts) - parts[::-1].index(os.pardir)
    try:
        return os.path.normpath(os.path.join(os.path.realpath(os.sep.join(parts[:end]), strict=True), *parts[end:]))
    except OSError as e:
        raise OSError(f"could not resolve {path} ({e.strerror}). Use a path without '..'") from None


def snapshot_file(hub_cache: str, repo: str, revision: str, filename: str) -> str:
    return os.path.join(hub_cache, "models--" + repo.replace("/", "--"), "snapshots", revision, filename)


def name_main(hub_cache: str, repo: str, revision: str) -> bool:
    """Write refs/main if the model has no refs, so offline from_pretrained loads `revision`."""
    refs = Path(hub_cache, "models--" + repo.replace("/", "--"), "refs")
    with suppress(OSError):
        refs.rmdir()  # An empty folder counts as no refs.
    try:
        refs.mkdir()
        with open(refs / "main", "wb") as fh:
            fh.write(revision.encode())
    except OSError:
        return False
    return True


def hub_downloader(hub_cache: str) -> Callable[[str, str, str], str]:
    """Return a function that downloads a file into `hub_cache`."""
    if (os.environ.get("HF_HUB_OFFLINE") or "").strip().upper() in _OFFLINE_TRUE:
        raise RuntimeError(
            f"HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']} is set, which blocks downloads. Unset it for this command"
        )
    from huggingface_hub import hf_hub_download

    def download(repo: str, filename: str, revision: str) -> str:
        return hf_hub_download(repo_id=repo, filename=filename, revision=revision, cache_dir=hub_cache)

    return download


def pin_checker() -> Callable[[dict, Optional[str]], tuple]:
    """Load `check_weights` from stock/check_pins.py in this kit."""
    import importlib.util
    from . import stack as _stack

    path = os.path.join(_stack.tree_home(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("flashzoi_stock_check_pins", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"stock/check_pins.py not found at {path} (set MODEL_OPT to the flashzoi/ directory)")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_weights


def fetch(
    hub_cache: str,
    pins: Optional[dict] = None,
    download: Optional[Callable[[str, str, str], str]] = None,
    checker: Optional[Callable[[dict, Optional[str]], tuple]] = None,
    out=None,
) -> int:
    """Download missing pinned files to `hub_cache` and check all replicates against the pins."""
    out = out or sys.stdout
    hub_cache = absolute(hub_cache)
    if re.search(r"\$[\w{]", hub_cache):  # huggingface_hub expands variables in HF_HUB_CACHE
        print(
            f"{INSTALL_PREFIX} FAILED: {ascii(hub_cache)} contains a '$'. Use a path without one.", file=out, flush=True
        )
        return EXIT_FAIL
    os.makedirs(hub_cache, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = hub_cache  # The pin check reads the cache location from here.
    if pins is None:
        from . import stack as _stack

        pins = _stack.read_pins()
    weights = pins.get("weights") or {}
    if not weights:
        print(f"{INSTALL_PREFIX} FAILED: stock/PINS.json does not list any weights", file=out, flush=True)
        return EXIT_FAIL
    for repo, w in weights.items():
        rev = pin_for(pins, repo)["revision"]
        for filename in FETCHED_FILES:
            target = snapshot_file(hub_cache, repo, rev, filename)
            state = "present" if os.path.isfile(target) else "fetching"
            size = f"{w.get('bytes', '?')} bytes " if filename == WEIGHTS_FILE else ""
            print(
                f"{INSTALL_PREFIX} {repo}@{rev[:12]} {filename}: {state}"
                + (f" {size}from Hugging Face" if state == "fetching" else ""),
                file=out,
                flush=True,
            )
            if state == "present":
                continue
            try:
                if download is None:
                    download = hub_downloader(hub_cache)
                download(repo, filename, rev)
            except Exception as e:  # noqa: BLE001
                print(
                    f"{INSTALL_PREFIX} FAILED fetching {repo}@{rev[:12]} {filename}: {type(e).__name__}: "
                    f"{str(e)[:400]}. Files that were already downloaded are kept.",
                    file=out,
                    flush=True,
                )
                return EXIT_FAIL
            if not os.path.isfile(target):
                print(
                    f"{INSTALL_PREFIX} FAILED: {filename} of {repo}@{rev[:12]} is missing from "
                    f"{target} after the download",
                    file=out,
                    flush=True,
                )
                return EXIT_FAIL
    if checker is None:
        checker = pin_checker()
    t0 = time.perf_counter()
    bad, detail = checker(pins, None)
    if not bad and any([name_main(hub_cache, repo, w["revision"]) for repo, w in weights.items()]):
        bad, detail = checker(pins, None)  # Check again, now that refs/main has been written.
    seconds = round(time.perf_counter() - t0, 1)
    for repo in weights:
        d = detail.get(repo) if isinstance(detail, dict) else None
        if isinstance(d, dict) and d.get("pinned"):
            print(f"{INSTALL_PREFIX} {repo}: OK ({d.get('snapshot')})", file=out, flush=True)
    for b in bad:
        print(f"{INSTALL_PREFIX} {b}", file=out, flush=True)
    if bad:
        print(
            f"{INSTALL_PREFIX} FAILED: {len(bad)} problem(s), listed above. "
            f"{sum(1 for r in weights if not (isinstance(detail.get(r), dict) and detail[r].get('pinned')))} of "
            f"{len(weights)} replicates under {hub_cache} do not match the original weights. Nothing was deleted. "
            "Move the listed files elsewhere, with any files that they link to, and run this command again, or "
            "choose another directory.",
            file=out,
            flush=True,
        )
        return EXIT_FAIL
    print(
        f"{INSTALL_PREFIX} WEIGHTS OK: {len(weights)}/{len(weights)} replicates ({len(weights) * len(FETCHED_FILES)} "
        f"files) under {hub_cache} match the original weights (checked in {seconds}s). Now run: export "
        f"FLASHZOI_WEIGHTS={shlex.quote(hub_cache)}",
        file=out,
        flush=True,
    )
    return EXIT_OK


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0].startswith("-"):
        print(
            "usage: python -m flashzoi_opt.weights DIR   (downloads the weights to DIR and checks them)",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return fetch(argv[0])


if __name__ == "__main__":
    sys.exit(main())
