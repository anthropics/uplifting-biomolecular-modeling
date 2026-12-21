# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Notice inputs whose files or MSA options have changed since an earlier call."""

import contextlib
import fcntl
import functools
import glob
import hashlib
import json
import os
import re
from pathlib import Path

from opt_core import servers

NOTED, PRIVATE = "sources.txt", "used_a_private_msa_server"
PUBLIC = "https://api.colabfold.com"
_AT_START = {}  # For each MSA server, each input's hash from when the call began.


class Refusal(Exception):
    """Raised to abort before deleting files or querying the MSA server."""


def _named(path: str) -> list:
    import yaml

    try:
        text = Path(path).read_text()
        if path.lower().endswith((".yaml", ".yml")):
            given = yaml.safe_load(text)
            return [one["protein"].get("msa") for one in given["sequences"] if "protein" in one] + [
                one.get("cif", one.get("pdb")) for one in given.get("templates", ())
            ]
        return re.findall(r"(?mi)^>[^|\n]*\|protein\|?(\S*)", text)
    except Exception as error:
        return [error]


def _files(path: str) -> dict:
    named = _named(path)
    return {
        key: file
        for key, file in [("", path), *zip(named, named)]
        if isinstance(file, str) and os.path.isfile(file) and os.access(file, os.R_OK)
    }


def _digest(path: str) -> str:
    with open(path, "rb") as file:
        return f"{os.path.getsize(path)} {hashlib.sha256(file.read(1 << 25)).hexdigest()}"


def _short(*values) -> str:
    """Return a short hash to store in place of values that may contain credentials."""
    return hashlib.sha256(repr(values).encode()).hexdigest()[:12]


def _now(files: dict, options: dict, earlier: dict, digest=_digest) -> dict:
    now = {
        f"--{name}": [_short(options.get(name))]
        for name in ["max_msa_seqs"] + ["msa_server_url", "msa_pairing_strategy"] * bool(options.get("use_msa_server"))
    }
    for key, file in files.items():
        stamp = [
            os.path.realpath(file),
            (stat := os.stat(file)).st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ]
        now[key] = earlier[key] if key and earlier.get(key, [])[1:] == stamp else [digest(file), *stamp]
    return now


def _theirs(record: Path) -> bool:
    # `sources.txt` describes only the input that the results folder is named after.
    noted, alone = record.parents[1] / NOTED, record.parents[2].name == f"boltz_results_{record.stem}"
    return record.exists() and not (
        alone
        and noted.exists()
        and os.path.getmtime(record) <= os.path.getmtime(noted)
        and '"--theirs"' not in noted.read_text()
    )


def _public(file: Path) -> bool:
    try:
        return Path(f"{file}.public").read_text() == str(file.stat().st_mtime_ns)
    except OSError:
        return False


def _others_inputs(out: Path, folders: str = "boltz_results_*") -> dict:
    """Map outputs possibly from a private MSA server to their input names."""
    parsed = {file: file.stem for file in out.glob(f"{folders}/processed/records/*.json") if _theirs(file)}
    # Skip the searches that `_ask` ran, which have a .query file or a hash in their name.
    searches = {
        search: found[1]
        for search in {file.parent for file in out.glob(f"{folders}/msa/*/*")}
        if (found := re.match(r".*/([^/]*)_(un)?paired_tmp(?!_[0-9a-f]{12}_)", str(search)))
        and not os.path.exists(found[0] + ".query")
    }
    return {file: name for file, name in (parsed | searches).items() if not _public(file)}


def _letters(text: bytes) -> bytes:
    """Return `text` without spaces, in the letters that an MSA server may answer with."""
    return b"".join(text.upper().split()).translate(bytes.maketrans(b"UOBZJ*-", b"XXDELXX"))


def _other_sequences(texts: dict, msas: Path):
    """Yield each input that has an MSA under its name for a sequence that its text lacks."""
    for msa in msas.glob("*.csv"):
        if (name := msa.stem.rpartition("_")[0]) in texts:
            with open(msa, "rb") as rows:
                query = (rows.readline(), rows.readline())[1].strip().rpartition(b",")[2]
            if _letters(query) not in texts[name]:
                yield name


@contextlib.contextmanager
def noting_public(data: Path, out: Path, given: dict):
    """Mark inputs first parsed by `--mode off` as public unless a private MSA server is set."""
    folder = glob.escape(f"boltz_results_{data.stem}")
    paths = {path.stem: path for path in (data.glob("*") if data.is_dir() else [data])}
    own = paths.keys() - _others_inputs(out, folder).values()
    texts = {}
    for name in own if given.get("use_msa_server") else ():
        with contextlib.suppress(OSError):
            texts[name] = _letters(paths[name].read_bytes())
    try:
        yield
    finally:
        if given.get("msa_server_url", PUBLIC).rstrip("/") == PUBLIC:
            with contextlib.suppress(OSError):
                found = _others_inputs(out, folder)
                # Without --use_msa_server, any fetched MSAs came from another call.
                if not given.get("use_msa_server"):
                    own -= {name for file, name in found.items() if file.suffix != ".json"}
                own -= set(_other_sequences(texts, out / f"boltz_results_{data.stem}" / "msa"))
                for file, name in found.items():
                    if name in own:
                        Path(f"{file}.public").write_text(str(file.stat().st_mtime_ns))


def keep_private(to_parse: list, out: Path, given: dict, by_boltz: bool = False) -> None:
    """Raise `Refusal` if a new MSA search omits a private server URL that may have been used."""
    # Mark every folder, since any one of them may be copied without the others.
    folders = [out, *(out / f"boltz_results_{name}" / part for name in to_parse for part in ("msa", "processed"))]
    markers = [folder / PRIVATE for folder in folders]
    if given.get("msa_server_url", PUBLIC).rstrip("/") != PUBLIC:
        for marker in markers:
            marker.parent.mkdir(parents=True, exist_ok=True), marker.touch()
    if (
        to_parse
        and given.get("use_msa_server")
        and "msa_server_url" not in given
        and (
            any(map(Path.exists, markers)) or not by_boltz and set(_others_inputs(out).values()).intersection(to_parse)
        )
    ):
        raise Refusal(
            "an earlier call in this --out_dir may have used a private MSA server, but this call does not set "
            f"--msa_server_url. Nothing was sent. Set --msa_server_url (the public server is {PUBLIC})"
        )
    if to_parse and given.get("use_msa_server") and "msa_server_url" not in given and os.path.isdir("boltz/data/msa"):
        if copy := servers.unused_edit(["boltz.main", "boltz.data.msa.mmseqs2"]):
            raise Refusal(
                f"{copy} seems to choose another MSA server, but this run doesn't use that file. Nothing was sent. "
                f"Set --msa_server_url (the public server is {PUBLIC})"
            )


def forget_changed(items: list, out_dir: str, given: dict, check=len) -> list:
    """Treat changed inputs as new, and return the lines to print.

    `given` must hold only user-set options, not defaults. With an MSA server, each item gets the
    `digest` that its file must still have when it is searched.
    """
    from . import settings

    options, digest, new, changed, unknown, moved, elsewhere, notes = (
        settings.stock_defaults() | given,
        functools.cache(_digest),
        [],
        {},
        [],
        [],
        [],
        {},
    )
    for item in items:
        name, folder = item["name"], Path(out_dir, f"boltz_results_{item['name']}", "processed")
        if not (record := folder / "records" / f"{name}.json").exists():
            new.append(name)
            continue
        files = _files(item["yaml"])
        try:
            earlier = json.loads((folder / NOTED).read_text())
        except (OSError, ValueError):
            if all(os.path.getmtime(file) <= os.path.getmtime(record) for file in files.values()):
                notes[folder / NOTED] = _now(files, options, {}, digest) | {"--theirs": True}
            elif all(one in (*files, "empty") if one else given.get("use_msa_server") for one in _named(item["yaml"])):
                # Reparse a modified input if its MSAs and templates are still available.
                changed[name] = record
                continue
            unknown.append(name)
            continue
        server = None if "msa_server_url" in given and options["override"] else earlier.pop("--msa_server_url", None)
        if any(earlier.get(key, now)[0] != now[0] for key, now in _now(files, options, earlier, digest).items()):
            changed[name] = record
        elif "--theirs" in earlier:
            unknown.append(name)
        elif server and server != [_short(options["msa_server_url"])]:
            (moved if "msa_server_url" in given else elsewhere).append(name)
    if given.get("use_msa_server"):
        hashes = {item["name"]: os.access(item["yaml"], os.R_OK) and digest(item["yaml"]) for item in items}
        at_start = _AT_START.setdefault(options["msa_server_url"], {})
        if not given.get("retrying"):
            # An input that keeps MSAs from another server or program gets no hash, so this call never sends it.
            at_start.update(hashes | dict.fromkeys(moved + elsewhere + unknown))
        elif edited := [name for name in (*new, *changed) if hashes[name] != at_start.get(name)]:
            raise Refusal(
                f"{len(items)} unfinished input(s) won't be retried, because input {edited[0]} was edited during this "
                "call. Running the command again predicts them, and sends any new sequences to the MSA server"
            )
        for item in items:
            item["digest"] = at_start.get(item["name"])
    keep_private([*new, *changed, *moved], Path(out_dir), given)
    check({*changed, *new})
    for name in [] if given.get("use_msa_server") else [*new, *changed]:
        record = Path(out_dir, f"boltz_results_{name}", "processed", "records", f"{name}.json")
        if _theirs(record) and not _public(record):
            # The record deleted below may be the only sign of a private MSA search.
            (record.parents[1] / PRIVATE).touch()
    for file, note in notes.items():
        file.write_text(json.dumps(note))
    for record in changed.values():
        record.unlink(missing_ok=True)
    said = (
        (
            "NOTE",
            changed,
            (
                "will be parsed again because their files or the MSA options have changed. Results not overwritten "
                "by this call are from before the change"
            ),
        ),
        (
            "WARNING",
            unknown,
            (
                "could not be checked for changes made after their first run in this --out_dir. If you have changed "
                "them or the MSA options, use a new --out_dir, or those changes may be ignored"
            ),
        ),
        (
            "WARNING",
            moved,
            (
                "were parsed with a different --msa_server_url and keep those MSAs. With --override this server is "
                "queried, but every input is also predicted again"
            ),
        ),
    )
    return [
        f"{kind}: {len(names)} input(s), the first being {next(iter(names))}, {words}"
        for kind, names, words in said
        if names
    ]


def _ask(theirs, sequences: list, prefix, **more):
    """Run an MSA query under a prefix unique to its sequences and server."""
    query, first = _short(sequences, more["host_url"]), Path(f"{prefix}.query")
    if not glob.glob(glob.escape(str(prefix)) + "_*"):
        first.write_text(query)
    return theirs(sequences, prefix if first.exists() and first.read_text() == query else f"{prefix}_{query}", **more)


def _search(theirs, path: str, digest, *args, **more):
    """Run the MSA search, unless the input has changed since the call began."""
    if _digest(path) != digest:
        raise Refusal(
            "it changed during this call, so it was not sent to the MSA server. Running the command again sends it"
        )
    return theirs(*args, **more)


def _begin(path: str, folder: Path, options: dict, digest) -> None:
    from boltz import main

    for file in folder.glob("msa/*"):  # Delete this input's stale or partial MSA files.
        if re.fullmatch(re.escape(Path(path).stem) + r"_\d+\.npz", file.name):
            file.unlink(missing_ok=True)
    main.run_mmseqs2 = functools.partial(_ask, main.run_mmseqs2)
    main.compute_msa = functools.partial(_search, main.compute_msa, path, digest)
    (folder / NOTED).write_text(json.dumps(_now(_files(path), options, {})))


@contextlib.contextmanager
def parsing(path: str, out_dir: str, options: dict, digest=None):
    (folder := Path(out_dir, "processed")).mkdir(parents=True, exist_ok=True)
    with open(folder / "lock", "a") as lock:
        with contextlib.suppress(OSError):  # Some file systems do not support locks.
            fcntl.lockf(lock, fcntl.LOCK_EX)
        if parses := not (folder / "records" / f"{Path(path).stem}.json").exists():
            _begin(path, folder, options, digest)
        elif (folder / NOTED).exists() and (noted := (folder / NOTED).read_text()) and _digest(path) not in noted:
            raise Refusal(
                "another call has just used this input's name in this --out_dir, or the input was edited during this "
                "call. Give it another name or --out_dir"
            )
        yield
        if parses:
            with contextlib.suppress(OSError):
                os.utime(folder / NOTED)  # Otherwise `_theirs` would treat this newer record as another program's.
