#!/usr/bin/env python3
"""Check that the installed colabdesign and its dependencies match stock/PINS.json.

Usage:
    python -I stock/check_pins.py [--quiet] [--no-stack] [--params-dir DIR] [--no-gpu] [--json]
    python -I stock/check_pins.py --fetch

Uses only the standard library and never imports colabdesign.
"""

import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
from urllib.request import urlopen

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = "colabdesign"
LEVER_FILES = ("colabdesign/af/prep.py", "colabdesign/af/model.py", "colabdesign/af/alphafold/model/modules.py")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


def installed(dist=DIST):
    """Return (version, direct_url dict, directory containing the package) without importing it."""
    try:
        d = md.distribution(dist)
    except md.PackageNotFoundError:
        return None, {}, None
    raw = d.read_text("direct_url.json")
    info = json.loads(raw) if raw else {}
    pkg_dir = None
    for f in d.files or []:
        if str(f).replace(os.sep, "/") == "colabdesign/__init__.py":
            pkg_dir = os.path.dirname(os.path.dirname(str(d.locate_file(f))))
            break
    return d.version, info, pkg_dir


def check_commit(pins):
    up = pins["upstream"][DIST]
    ver, du, pkg_dir = installed()
    detail = {
        "installed_version": ver,
        "direct_url": du,
        "package_dir": pkg_dir,
        "pinned_commit": up["commit"],
        "files": {},
    }
    bad = []
    if ver is None:
        return [f"{DIST}: not installed. Install it with: pip install --no-deps '{up['install']}'"], detail
    commit = (du.get("vcs_info") or {}).get("commit_id")
    detail["installed_commit"] = commit
    if commit:
        if commit != up["commit"]:
            bad.append(f"{DIST}: installed from commit {commit[:12]}, but commit {up['commit'][:12]} is required")
    elif ver != up["version"]:
        bad.append(f"{DIST}: {ver} is installed, but {up['version']} (commit {up['commit'][:12]}) is required")
    if pkg_dir:
        for rel in LEVER_FILES:
            p = os.path.join(pkg_dir, rel)
            want = (pins.get("source_sha256") or {}).get("src/" + rel)
            if not os.path.isfile(p):
                detail["files"][rel] = "missing"
                bad.append(f"{DIST}: {rel} is missing from the installed package at {pkg_dir}")
            elif want:
                got = sha256_file(p)
                detail["files"][rel] = "ok" if got == want else "differs"
                if got != want:
                    bad.append(
                        f"{DIST}: {rel} differs from the pinned commit (sha256 {got[:12]}, expected {want[:12]}). "
                        "Reinstall ColabDesign without local changes."
                    )
            else:
                detail["files"][rel] = "ok"
    return bad, detail


def base_version(v):
    return v.split("+", 1)[0] if isinstance(v, str) else v


def check_stack(pins):
    bad, detail = [], {}
    for name in pins.get("pins_asserted") or []:
        want = pins["pins"].get(name)
        if name == DIST:
            continue  # Handled by check_commit.
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            have = None
        ok = base_version(have) == base_version(want)
        detail[name] = {"installed": have, "pinned": want, "ok": ok}
        if not ok:
            bad.append(f"stack: {name} {have} != pinned {want} (PINS.json pins)")
    d = python_pin(pins)
    detail["python"] = d
    if d["status"] == "refused":
        bad.append(f"stack: python {d['installed']} is installed, but {_series(d['pinned'])} is required")
    return bad, detail


PY_NOT_PINNED_NOTE = "this Python version has not been tested"


def _series(v):
    return ".".join(str(v).split(".")[:2])


def python_pin(pins):
    """Compare the interpreter version with the `python` pin.

    A different patch release is accepted, with status `not_pinned`.
    """
    py, want = ".".join(str(x) for x in sys.version_info[:3]), pins.get("python")
    if not want:
        status = "unpinned"
    elif py == str(want):
        status = "pinned"
    elif _series(py) == _series(want):
        status = "not_pinned"
    else:
        status = "refused"
    return {"installed": py, "pinned": want, "status": status, "ok": status != "refused"}


def python_line(d):
    """Return the warning line for a `not_pinned` interpreter, else None."""
    if (d or {}).get("status") != "not_pinned":
        return None
    return f"python={d['installed']} NOT PINNED (pinned {d['pinned']}) — {PY_NOT_PINNED_NOTE}"


NOT_PINNED_NOTE = "these are not the weights that this package was tested with"
WEIGHTS_CACHE = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "colabdesign_opt",
    "weights_sha256.json",
)


def sha256_cached(path, cache_path):
    """Return the sha256 of `path`, cached in the JSON file `cache_path`.

    Entries are keyed by (abspath, size, mtime_ns, ctime_ns).
    """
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
    digest = sha256_file(path)
    cache[key] = digest
    try:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp = f"{cache_path}.{os.urandom(8).hex()}.tmp"
        with open(tmp, "x", encoding="utf-8") as fh:
            json.dump(cache, fh)
        os.replace(tmp, cache_path)
    except OSError:
        pass
    return digest


def check_weights(pins, params_dir, cache=None):
    """Hash each weights file and compare it with the pinned checksum.

    Only a missing file is a failure. A mismatch is reported as `not_pinned`.
    """
    bad, detail = [], {}
    for name, w in (pins.get("weights") or {}).get("files", {}).items():
        # Same search order as ColabDesign.
        paths = [os.path.join(params_dir, folder, name) for folder in ("params", "")]
        p = next(filter(os.path.isfile, paths), paths[0])
        if not os.path.isfile(p):
            detail[name] = "missing"
            bad.append(f"weights: {p} missing")
            continue
        size = os.path.getsize(p)
        got = sha256_cached(p, cache) if cache else sha256_file(p)
        pinned = got == w["sha256"] and (not w.get("bytes") or size == w["bytes"])
        detail[name] = {
            "sha256": got,
            "bytes": size,
            "pinned": pinned,
            "status": "pinned" if pinned else "not_pinned",
            "pinned_sha256": w["sha256"],
            "pinned_bytes": w.get("bytes"),
            "ok": True,
        }
    return bad, detail


def weights_lines(detail):
    """Return (report lines for matching files, warnings for the rest)."""
    cert, unc = [], []
    for name, d in (detail or {}).items():
        if d == "missing":
            unc.append(f"weights={name} ABSENT — file not found")
            continue
        if not isinstance(d, dict):
            continue
        if d["pinned"]:
            cert.append(f"weights={name} sha256={d['sha256'][:12]} (pinned)")
        else:
            unc.append(f"weights={name} sha256={d['sha256'][:12]} NOT PINNED — {NOT_PINNED_NOTE}")
    return cert, unc


def nvidia_smi():
    """Return name, memory and compute capability of GPU 0, or {} if none."""
    for fields in ("name,memory.total,compute_cap", "name,memory.total"):
        try:
            r = subprocess.run(
                ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            return {}
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return {
                "name": parts[0],
                "memory_mib": int(float(parts[1])) if parts[1][:1].isdigit() else None,
                "cc": (parts[2] or None) if len(parts) > 2 else None,
            }
    return {}


def _cc(v):
    """Parse '8.0' as (8, 0), or return None."""
    try:
        return tuple(int(x) for x in str(v).split(".")) if v not in (None, "") else None
    except ValueError:
        return None


def check_gpu(pins, tolerance=0.01):
    """Report GPU differences as notes, never as failures."""
    want = pins.get("gpu") or {}
    got = nvidia_smi()
    detail = {"expected": want, "got": got, "notes": []}
    if not got:
        detail["notes"].append("gpu: nvidia-smi found no GPU, so optimizations that need one will be skipped")
        return [], detail
    cc, cc_min = _cc(got.get("cc")), _cc(want.get("cc_min"))
    differs = []
    if want.get("name") and got["name"] != want["name"]:
        differs.append(f"card {got['name']!r} != {want['name']!r}")
    if (
        want.get("memory_mib")
        and got["memory_mib"]
        and abs(got["memory_mib"] - want["memory_mib"]) > tolerance * want["memory_mib"]
    ):
        differs.append(f"memory {got['memory_mib']} MiB outside {tolerance:.0%} of {want['memory_mib']} MiB")
    if cc_min is not None and cc is not None and cc < cc_min:
        differs.append(f"compute capability is {got['cc']}, but the Pallas kernels need {want['cc_min']} or higher")
    if differs:
        cap = (
            ""
            if (cc is not None and cc_min is not None and cc < cc_min)
            else (
                f"; compute capability {got['cc']} meets the Pallas kernels' minimum of {want['cc_min']}"
                if cc is not None and cc_min is not None
                else (
                    "; nvidia-smi did not report the compute capability (the Pallas kernels need "
                    f"{want.get('cc_min')} or higher)"
                )
            )
        )
        detail["notes"].append(f"gpu: not the reference GPU: {'; '.join(differs)}{cap}. Continuing.")
    return [], detail


def upstream_archives(pins, home=None):
    """Report which upstream source archives are bundled with the kit."""
    home = os.path.dirname(HERE) if home is None else home
    out = {}
    for name, up in (pins.get("upstream") or {}).items():
        rel = up.get("archive")
        if rel:
            out[name] = {"path": rel, "included": os.path.isfile(os.path.join(home, rel)), "install": up.get("install")}
    return out


def upstream_archive_lines(archives):
    lines = []
    for name, d in archives.items():
        if d["included"]:
            lines.append(f"upstream archive {d['path']}: included")
        elif str(d.get("install") or "").startswith("vendored"):
            lines.append(
                f"upstream archive {d['path']}: not included: using the copy in {str(d['install']).split()[1]}"
            )
        else:
            lines.append(
                f"upstream archive {d['path']}: not included: to install from GitHub, use pip install "
                f"--no-deps \"{d.get('install')}\""
            )
    return lines


FETCH_NOTE = "run `run.sh install` to download it"


def fetched_files(pins):
    """Return (path under stock/, pin) pairs for the files that `--fetch` downloads."""
    out = []
    for up in (pins.get("upstream") or {}).values():
        for key, rec in ((up.get("fetched") or {}).get("files") or {}).items():
            out.append((key, rec))
    return out


def check_fetched(pins, home=None):
    """Compare each downloaded file with its pin, for reporting only."""
    stock = HERE if home is None else os.path.join(home, "stock")
    detail = {}
    for key, rec in fetched_files(pins):
        p = os.path.join(stock, key)
        if not os.path.isfile(p):
            detail[key] = {"path": p, "status": "absent"}
            continue
        got, size = sha256_file(p), os.path.getsize(p)
        ok = got == rec["sha256"] and (not rec.get("bytes") or size == rec["bytes"])
        detail[key] = {
            "path": p,
            "status": "pinned" if ok else "not_pinned",
            "sha256": got,
            "bytes": size,
            "executable": os.access(p, os.X_OK),
            "pinned_sha256": rec["sha256"],
            "pinned_bytes": rec.get("bytes"),
        }
    return [], detail


def fetched_lines(detail):
    ok, notes = [], []
    for key, d in (detail or {}).items():
        rel = "stock/" + key
        if d["status"] == "pinned":
            ok.append(
                f"fetched file {rel}: sha256={d['sha256'][:12]} "
                f"(pinned){'' if d.get('executable') else ', NOT executable (run.sh install sets its mode)'}"
            )
        elif d["status"] == "absent":
            notes.append(f"{rel} not found. BindCraft needs it for its DSSP check, so {FETCH_NOTE}.")
        else:
            notes.append(
                f"{rel} sha256={d['sha256'][:12]} does not match the expected {d['pinned_sha256'][:12]}. Delete "
                f"the file and {FETCH_NOTE}."
            )
    return ok, notes


def fetch(pins, home=None, opener=urlopen, out=sys.stdout):
    """Download missing pinned files and return the exit code.

    A download is kept only if its sha256 and size match the pin. An existing file that doesn't
    match is left in place and counted as a failure.
    """
    stock = HERE if home is None else os.path.join(home, "stock")
    tag = f"[{pins.get('model', 'kit')}-opt install]"
    files = fetched_files(pins)
    bad = 0
    for key, rec in files:
        dest = os.path.join(stock, key)
        rel = "stock/" + key
        mode = int(str(rec.get("mode", "755")), 8)
        if os.path.isfile(dest):
            got, size = sha256_file(dest), os.path.getsize(dest)
            if got == rec["sha256"] and (not rec.get("bytes") or size == rec["bytes"]):
                if os.stat(dest).st_mode & 0o777 != mode:
                    os.chmod(dest, mode)
                print(
                    f"{tag} present  {rel}: sha256={got[:12]} (pinned; kept, mode {rec.get('mode', '755')})", file=out
                )
            else:
                bad += 1
                print(
                    f"{tag} REFUSED {rel}: sha256 {got[:16]} ({size} bytes) does not match the expected "
                    f"{rec['sha256'][:16]} ({rec.get('bytes')} bytes). Delete the file and run the install again to "
                    f"download it from {rec['url']}",
                    file=out,
                )
            continue
        tmp = f"{dest}.{os.urandom(8).hex()}.part"
        print(f"{tag} fetching {rel} from {rec['url']}", file=out)
        try:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with opener(rec["url"]) as resp, open(tmp, "xb") as fh:
                for part in iter(lambda: resp.read(1 << 20), b""):
                    fh.write(part)
        except (OSError, ValueError) as e:  # URLError and HTTPError are subclasses of OSError.
            bad += 1
            try:
                os.unlink(tmp)
            except OSError:
                pass
            print(
                f"{tag} FAILED  {rel}: the download failed ({type(e).__name__}: {e}). To install it manually, "
                f"download {rec['url']} (sha256 {rec['sha256']}), save it as {dest}, and run chmod "
                f"{rec.get('mode', '755')} on it.",
                file=out,
            )
            continue
        got, size = sha256_file(tmp), os.path.getsize(tmp)
        if got != rec["sha256"] or (rec.get("bytes") and size != rec["bytes"]):
            bad += 1
            os.unlink(tmp)
            print(
                f"{tag} REFUSED {rel}: the file from {rec['url']} has sha256 {got[:16]} ({size} bytes), "
                f"not the expected {rec['sha256'][:16]} ({rec.get('bytes')} bytes), so it was not installed.",
                file=out,
            )
            continue
        os.chmod(tmp, mode)
        os.replace(tmp, dest)
        print(f"{tag} placed   {rel}: sha256={got[:12]} (pinned), mode {rec.get('mode', '755')}", file=out)
    if bad:
        print(
            f"{tag} FETCH REFUSED: {bad}/{len(files)} file(s) could not be downloaded or "
            "verified. See the errors above.",
            file=out,
        )
        return 1
    if files:
        print(f"{tag} FETCH OK: {len(files)}/{len(files)} file(s) installed and verified", file=out)
    return 0


def check(pins, *, stack=True, params_dir=None, gpu=True):
    bad, detail = check_commit(pins)
    detail = {"commit": detail, "upstream_archives": upstream_archives(pins), "fetched": check_fetched(pins)[1]}
    if stack:
        b, d = check_stack(pins)
        bad += b
        detail["stack"] = d
    if params_dir:
        b, d = check_weights(pins, params_dir)
        bad += b
        detail["weights"] = d
    if gpu:
        b, d = check_gpu(pins)
        bad += b
        detail["gpu"] = d
    return bad, detail


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet, stack, gpu, as_json = "--quiet" in argv, "--no-stack" not in argv, "--no-gpu" not in argv, "--json" in argv
    params_dir = argv[argv.index("--params-dir") + 1] if "--params-dir" in argv else None
    pins = json.load(open(os.path.join(HERE, "PINS.json"), encoding="utf-8"))
    if "--fetch" in argv:
        sys.exit(fetch(pins))
    bad, detail = check(pins, stack=stack, params_dir=params_dir, gpu=gpu)
    if as_json:
        print(json.dumps({"ok": not bad, "findings": bad, "detail": detail}, indent=1, default=str))
    elif not quiet:
        c = detail["commit"]
        if c.get("installed_version"):
            print(
                f"{DIST} {c['installed_version']} @ "
                f"{c['installed_commit'][:12] if c.get('installed_commit') else 'no VCS record'}: pin "
                f"{c['pinned_commit'][:12]}"
                f"{' (' + ', '.join(f'{k} {v}' for k, v in c['files'].items()) + ')' if c['files'] else ''}"
            )
        for line in upstream_archive_lines(detail["upstream_archives"]):
            print(line)
        for line in fetched_lines(detail.get("fetched"))[0]:
            print(line)
        for name, d in (detail.get("stack") or {}).items():
            if d["ok"] and d.get("status", "pinned") == "pinned":
                print(f"{name} {d['installed']}: pinned stack")
        for line in weights_lines(detail.get("weights"))[0]:
            print(line)
        if detail.get("gpu", {}).get("got"):
            g = detail["gpu"]["got"]
            pinned = not any(x.startswith("gpu:") for x in bad) and not detail["gpu"].get("notes")
            print(
                f"gpu {g['name']} {g['memory_mib'] or '?'} MiB: "
                f"{'the pinned card' if pinned else 'not the pinned card'}"
            )
    for line in weights_lines(detail.get("weights"))[1]:  # These warnings print even with --quiet.
        print(f"check_pins: {line}", file=sys.stderr)
    line = python_line((detail.get("stack") or {}).get("python"))
    if line:
        print(f"check_pins: {line}", file=sys.stderr)
    for line in (detail.get("gpu") or {}).get("notes") or []:
        print(f"check_pins: NOTE {line}", file=sys.stderr)
    for line in fetched_lines(detail.get("fetched"))[1]:
        print(f"check_pins: NOTE {line}", file=sys.stderr)
    if bad:
        for b in bad:
            print(f"check_pins: {b}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
