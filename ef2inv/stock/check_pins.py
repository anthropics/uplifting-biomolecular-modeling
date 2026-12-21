#!/usr/bin/env python3
"""Check that the installed software and weights match stock/PINS.json.

Fails with exit code 3 if esm is not installed, the cookbook file or transformers install is missing
or differs, or weights are missing. Mismatches in flash-attn, transformer_engine or the weights only
produce warnings.

Usage:
    python -I stock/check_pins.py [--quiet] [--json] [--no-weights] [--checks software,weights]
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NOT_PINNED_NOTE = 'NOT PINNED — the published speed and accuracy apply only to the pinned weights'


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def direct_url(name):
    try:
        d = md.distribution(name)
        return d, json.loads(d.read_text("direct_url.json") or "null")
    except Exception:
        return None, None


# Cache of SHA-256 hashes of the weight files.
WEIGHTS_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "ef2inv_opt",
    "weights_sha256.json",
)


def sha256_cached(path, cache_path):
    """Return the sha256 of `path`, cached in `cache_path` by (path, size, mtime_ns, ctime_ns)."""
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}"
    try:
        with open(cache_path, encoding="utf-8") as fh:
            cache = json.load(fh)
    except (OSError, ValueError):
        cache = {}
    cache = cache if isinstance(cache, dict) else {}
    if isinstance(cache.get(key), str) and len(cache[key]) == 64:
        return cache[key]
    digest = sha256(path)
    cache[key] = digest
    try:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return digest


def repo_dir(hf, repo):
    return os.path.join(hf, "hub", "models--" + repo.replace("/", "--"))


def snapshot_dir(hf, repo, rec):
    return os.path.join(repo_dir(hf, repo), "snapshots", rec["snapshot_commit"])


def snapshot_found(hf, repo, rec):
    """Return (dir, commit) of the snapshot to check."""
    # Prefer a local ./<repo> folder, as transformers does. The exception is biohub/ESMFold2, whose
    # ccd.pkl is never read from there.
    if os.path.isdir(repo) and repo != "biohub/ESMFold2":
        return os.path.abspath(repo), "./" + os.path.dirname(repo)
    snaps = os.path.join(repo_dir(hf, repo), "snapshots")
    ref = os.path.join(repo_dir(hf, repo), "refs", "main")
    if os.path.isfile(ref):
        c = open(ref, encoding="utf-8").read().strip()
        if c and os.path.isdir(os.path.join(snaps, c)):
            return os.path.join(snaps, c), c
    d = snapshot_dir(hf, repo, rec)
    if os.path.isdir(d):
        return d, rec["snapshot_commit"]
    if os.path.isdir(snaps):
        cs = sorted(
            (c for c in os.listdir(snaps) if os.path.isdir(os.path.join(snaps, c))),
            key=lambda c: os.path.getmtime(os.path.join(snaps, c)),
            reverse=True,
        )
        if cs:
            return os.path.join(snaps, cs[0]), cs[0]
    return None, None


def weights_in(d):
    try:
        json.load(open(os.path.join(d, "config.json")))
        if os.path.isfile(os.path.join(d, "model.safetensors")):
            return ["model.safetensors"]
        return sorted(set(json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def files_to_check(d, found, rec):
    own = [] if "ccd.pkl" in rec["files"] else weights_in(d)
    if not own:
        return rec["files"]
    return {
        **dict.fromkeys(own, {"size_bytes": "the size of any pinned file"}),
        **{
            rel: fr
            for rel, fr in rec["files"].items()
            if found == rec["snapshot_commit"] or os.path.isfile(os.path.join(d, rel))
        },
    }


def unsteady(path):
    """Return True if `path` could resolve to a different file for another process."""
    at, todo = "/" if os.path.isabs(path) else os.getcwd(), path.split("/")
    for _ in range(256):
        if not todo:
            return False
        step = os.path.normpath(os.path.join(at, part := todo.pop(0)))
        if step == "/proc" or len(os.fsencode(step)) > 2048 or (part == ".." and not os.path.isdir(at)):
            break
        if os.path.islink(step):
            target = os.readlink(step)
            at, todo = "/" if os.path.isabs(target) else at, target.split("/") + todo
        else:
            at = step
    return True


def detours(hf, repo, commit, files):
    """Return paths that keep this snapshot's files from counting as pinned."""
    top = repo_dir(hf, repo)
    used = [repo, *(f"{top}/snapshots/{commit}/{rel}" for rel in files)]
    unwanted = [] if "model.safetensors" in files else [f"{top}/snapshots/{commit}/model.safetensors"]
    ref = f"{top}/refs/main"
    if os.path.isfile(ref) and open(ref, "rb").read(100) == commit.encode():
        used.append(ref)
    else:
        unwanted.append(ref)
    if "$" in top.replace("$/", "") or top.startswith("~"):
        unwanted.append(top)
    return [*filter(os.path.lexists, unwanted), *filter(unsteady, used + unwanted)]


def weights_gate(weights_pins, hf, hash_files=True, cache=None):
    """Check the weight snapshots against their pins.

    A mismatch alone is not a failure. Returns (failures, status, per-repo stats, log lines).
    """
    fails, status, census, lines = [], {}, {}, []
    for repo, rec in weights_pins.items():
        d, found = snapshot_found(hf, repo, rec)
        n = len(rec["files"])
        at = f"{repo}@{(found or rec['snapshot_commit'])[:10]}"
        if d is None:
            fails.append(f"weights {repo}: snapshot {rec['snapshot_commit']} missing under {hf}")
            status[repo] = "missing"
            census[repo] = {
                "word": "missing",
                "sha256": None,
                "checked": "sha256" if hash_files else "size",
                "snapshot_commit": rec["snapshot_commit"],
                "files": n,
                "ok": 0,
                "differs": [],
                "missing": ["<snapshot dir>"],
            }
            continue
        missing, differs, manifest, n_ok = [], [], [], 0
        if found != rec["snapshot_commit"]:  # A different revision is reported as unpinned, not as a failure.
            differs.append(f"revision {found[:10]} != pin {rec['snapshot_commit'][:10]}")
        else:
            differs += [
                f"{path} isn't accepted in a pinned cache"
                for path in detours(hf, repo, found, files_to_check(d, found, rec))[:1]
            ]
        ccd = os.environ.get("ESMCFOLD_CCD_PATH", "")
        if (
            hash_files
            and "ccd.pkl" in rec["files"]
            and os.path.exists(ccd)
            and (
                unsteady(ccd)
                or not os.path.isfile(ccd)
                or (sha256_cached(ccd, cache) if cache else sha256(ccd)) != rec["files"]["ccd.pkl"]["sha256"]
            )
        ):
            differs.append("ESMCFOLD_CCD_PATH is not the pinned ccd.pkl")
        for rel, fr in sorted(files_to_check(d, found, rec).items()):
            p = os.path.join(d, rel)
            if not os.path.isfile(p):
                missing.append(rel)
                fails.append(f"weights {repo}/{rel}: missing")
                continue
            size = os.path.getsize(p)
            got = (sha256_cached(p, cache) if cache else sha256(p)) if hash_files else None
            manifest.append(f"{got if hash_files else size}  {rel}")
            if size != fr["size_bytes"]:
                differs.append(f"{rel}: size {size} != {fr['size_bytes']}")
                continue
            if hash_files and got != fr["sha256"]:
                differs.append(f"{rel}: sha256 {got[:12]} != {fr['sha256'][:12]}")
                continue
            n_ok += 1
        if differs and "ccd.pkl" not in rec["files"] and not weights_in(d):
            fails.insert(
                0,
                f"weights {repo}: {d} needs a valid config.json, and its weights in model.safetensors or in "
                "the shards that model.safetensors.index.json lists",
            )
            missing = missing or ["config.json or weights"]
        digest = hashlib.sha256(("\n".join(manifest) + "\n").encode()).hexdigest() if manifest else None
        checked = "sha256" if hash_files else "size"
        if missing:
            word = "missing"
        elif differs:
            word = "unpinned"
        else:
            word = "pinned"
        census[repo] = {
            "word": word,
            "sha256": digest,
            "checked": checked,
            "snapshot_commit": rec["snapshot_commit"],
            "files": n,
            "ok": n_ok,
            "differs": differs,
            "missing": missing,
        }
        tag = (
            f"sha256={(digest or '-')[:12]}"
            if hash_files
            else f"sizes={digest[:12] if digest else '-'} (sha256 not computed: --no-weights)"
        )
        if word == "missing":
            status[repo] = f"missing {len(missing)}/{n} files: {', '.join(missing)}"
            lines.append(f"weights={at} MISSING {', '.join(missing)} — refused")
        elif word == "unpinned":
            status[repo] = f"{n_ok}/{n} files ok NOT PINNED {tag} ({'; '.join(differs)})"
            lines.append(f"weights={at} {tag} {NOT_PINNED_NOTE} ({len(differs)} file(s) differ: {'; '.join(differs)})")
        else:
            status[repo] = f"{n_ok}/{n} files ok (pinned) {tag}" + ("" if hash_files else " (size only)")
            lines.append(f"weights={at} {tag} (pinned{'' if hash_files else ' by presence and size'})")
    return [*map(plain, fails)], status, census, [*map(plain, lines)]


def plain(text):
    """Replace control characters, which names in a weights folder can contain."""
    return text.translate(dict.fromkeys([*range(32), *range(127, 160), *range(0xDC80, 0xDCA0)], "?"))


def dist_version(name):
    """Return a distribution's installed version, or None."""
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


# Distribution names for the checked `pinned_stack` keys.
DIST_PINS = {
    "flash_attn": ("flash-attn", "flash_attn"),
    "transformer_engine": ("transformer_engine", "transformer-engine"),
}


STACK_NOT_PINNED_NOTE = 'NOT PINNED — the published speed applies only to the pinned package versions'


def dist_pins_check(pins, facts, version_of=None):
    """Return warnings for flash-attn or transformer_engine versions that differ from the pins."""
    sor = pins.get("pinned_stack") or {}
    notes = []
    for key, names in DIST_PINS.items():
        want = sor.get(key)
        got = None
        for n in names:
            got = (version_of or dist_version)(n)
            if got:
                break
        facts[f"{key}_version"] = got
        if want and got != want:
            notes.append(f'stack {key}={got} (pinned {want}) {STACK_NOT_PINNED_NOTE} (see STOCK.md)')
    return notes


CHECK_GROUPS = ("software", "weights")  # Pin groups selectable with --checks.
CHECKS = CHECK_GROUPS


def check(pins, weights=True, hf_home=None, cookbook_path=None, cache=None):
    fails, facts = [], {}
    # esm: editable checkout and cookbook file.
    dist, du = direct_url("esm")
    facts["esm_version"] = dist.version if dist else None
    facts["esm_direct_url"] = du
    if dist is None:
        fails.append("esm: not installed")
    cb = cookbook_path or os.environ.get("EF2INV_COOKBOOK_STOCK")
    if not cb and du and du.get("url", "").startswith("file://"):
        cb = os.path.join(du["url"][len("file://") :], "cookbook", "tutorials", "binder_design.py")
    facts["cookbook_path"] = cb
    # Vendored copy of the upstream cookbook file.
    ref = os.path.join(HERE, "src", "cookbook", "tutorials", "binder_design.py")
    if not cb or not os.path.isfile(cb):
        fails.append(
            f'the original script, binder_design.py, was not found ({cb!r}). Set EF2INV_COOKBOOK_STOCK to its path'
        )
    else:
        got = sha256(cb)
        facts["cookbook_sha256"] = got
        want = sha256(ref)
        if got != want:
            fails.append(f'the original script is not the pinned version: {cb} has sha256 {got}, expected {want}')
    # transformers: fork commit and installed modeling files.
    tdist, tdu = direct_url("transformers")
    facts["transformers_version"] = tdist.version if tdist else None
    want_commit = pins["transformers_fork"]["commit"]
    got_commit = (tdu or {}).get("vcs_info", {}).get("commit_id") if tdu else None
    facts["transformers_commit"] = got_commit
    if tdist is None:
        fails.append("transformers: not installed")
    elif got_commit != want_commit:
        fails.append(f"transformers: installed commit {got_commit} != {want_commit} (direct_url.json)")
    if tdist is not None:
        try:
            import transformers

            root = os.path.dirname(os.path.dirname(transformers.__file__))
            for rel, want in pins["transformers_fork"]["installed_files_sha256"].items():
                p = os.path.join(root, rel.split("/", 1)[1]) if rel.startswith("src/") else os.path.join(root, rel)
                if not os.path.isfile(p):
                    fails.append(f"transformers file missing: {rel}")
                elif sha256(p) != want:
                    fails.append(f'transformers file differs from the pinned version: {rel}')
        except Exception as e:
            fails.append(f"transformers files: {e!r}")
    # flash-attn and transformer_engine version mismatches only warn.
    facts["stack_lines"] = dist_pins_check(pins, facts)
    if "weights" not in CHECKS:
        facts["hf_home"], facts["weights"], facts["weights_census"], facts["weights_lines"] = None, {}, {}, []
        return fails, facts
    # Weights: snapshots under HF_HOME.
    hf = hf_home or os.environ.get("HF_HOME")
    facts["hf_home"] = hf
    if not hf:
        fails.append("HF_HOME is not set. Set it to the weights folder that you gave to 'run.sh install --weights'")
        facts["weights"], facts["weights_census"], facts["weights_lines"] = {}, {}, []
        return fails, facts
    wfails, facts["weights"], facts["weights_census"], facts["weights_lines"] = weights_gate(
        pins["weights"], hf, hash_files=weights, cache=cache
    )
    fails.extend(wfails)
    return fails, facts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--no-weights",
        action="store_true",
        help='check only that the weight files exist and have the right size, without hashing them',
    )
    ap.add_argument(
        "--checks",
        default=",".join(CHECK_GROUPS),
        help=(
            'comma-separated groups to check: software (esm, its design script, the transformers fork, flash-attn '
            'and transformer-engine) and weights (the files in HF_HOME). Default: both'
        ),
    )
    ap.add_argument("--pins", default=os.path.join(HERE, "PINS.json"))
    ap.add_argument("--hf-home")
    ap.add_argument("--cookbook")
    ap.add_argument("--weights-cache", metavar="PATH", help='file that caches the checksums of unchanged weight files')
    a = ap.parse_args(argv)
    pins = json.load(open(a.pins))
    groups = [g.strip() for g in a.checks.split(",") if g.strip()]
    if not groups or [g for g in groups if g not in CHECK_GROUPS]:
        print(f"check_pins: invalid --checks {a.checks!r}. Choose from {', '.join(CHECK_GROUPS)}", file=sys.stderr)
        return 2
    global CHECKS
    CHECKS = tuple(g for g in CHECK_GROUPS if g in groups)
    fails, facts = check(
        pins,
        weights=not a.no_weights,
        hf_home=a.hf_home,
        cookbook_path=a.cookbook,
        **({"cache": a.weights_cache} if a.weights_cache else {}),
    )
    if a.json:
        print(json.dumps({"ok": not fails, "fails": fails, "facts": facts}, indent=1))
    elif not a.quiet:
        for line in facts.get("stack_lines", []) + facts.get("weights_lines", []):
            print("check_pins: " + line, file=sys.stderr)
        for f in fails:
            print("check_pins: " + f, file=sys.stderr)
        print("check_pins: " + ("OK" if not fails else f"FAIL ({len(fails)})"), file=sys.stderr)
    else:
        for line in facts.get("stack_lines", []) + facts.get("weights_lines", []):
            if NOT_PINNED_NOTE in line:
                print("check_pins: " + line, file=sys.stderr)  # --quiet still prints unpinned weights.
    return 0 if not fails else 3


if __name__ == "__main__":
    sys.exit(main())
