"""Read AlphaFold 3 fold-input JSON and prepare it for the MSA server."""

from __future__ import annotations

import atexit
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import report

DIALECT = "alphafold3"
POLYMER_KINDS = ("protein", "rna", "dna")


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def seeds_in(path_or_dir: str, num_seeds=None) -> int:
    """Return the total seed count, using `num_seeds` per job if given."""
    return sum(num_seeds or len(set(job.get("modelSeeds") or ())) or 1 for _, job in jobs(path_or_dir))


def with_absolute_paths(path: str, base: str = "") -> bytes:
    """Return the JSON text with relative paths made absolute.

    `path` must be absolute.
    """
    folder = json.dumps((base or os.path.dirname(path)) + "/")[1:-1].encode()
    with open(path, "rb") as f:
        return re.sub(
            rb'"(?:(?:un)?pairedMsa|mmcif|userCCD)Path"\s*:\s*"(?!"|\\?/|\w+:\\?/)',
            lambda found: found[0] + folder,
            f.read(),
        )


def files(path_or_dir: str) -> list:
    return (
        sorted(f.path for f in os.scandir(path_or_dir) if f.name.endswith(".json") and f.name[0] != "." and f.is_file())
        if os.path.isdir(path_or_dir)
        else [path_or_dir]
    )


def jobs(path_or_dir: str):
    """Yield (file name, job), skipping unparsable files, which upstream's loader reports."""
    for p in files(path_or_dir):
        try:
            fi = load(p)
        except ValueError:
            continue
        yield from (
            (os.path.basename(p), job) for job in (fi if isinstance(fi, list) else [fi]) if isinstance(job, dict)
        )


def lacks(chain: dict, msa: str) -> bool:
    return chain.get(msa) is None and not chain.get(msa + "Path")


def _with_only_unpaired_msa(job: dict) -> list:
    proteins = [
        entry["protein"]
        for entry in job.get("sequences") or ()
        if isinstance(entry, dict) and isinstance(entry.get("protein"), dict)
    ]
    searched = {chain.get("sequence") for chain in proteins if lacks(chain, "unpairedMsa")}
    return [chain for chain in proteins if lacks(chain, "pairedMsa") and chain.get("sequence") not in searched]


def for_msa_server(path_or_dir: str) -> str:
    found = {file: chains[0].get("id") for file, job in jobs(path_or_dir) if (chains := _with_only_unpaired_msa(job))}
    if not found:
        return path_or_dir
    report.emit(
        f'{report.PREFIX} NOTE proteins with only an "unpairedMsa", such as {found[min(found)]!r} in '
        f"{min(found)!r}, get no paired MSA."
    )
    atexit.register(shutil.rmtree, folder := tempfile.mkdtemp(), ignore_errors=True)
    for file in files(path_or_dir):
        copy, data = Path(folder, os.path.basename(file)), with_absolute_paths(file)
        # Copy files that had relative paths, which a symlink would break.
        if copy.name in found or len(data) > os.path.getsize(file):
            copy.write_bytes(data)
        else:
            copy.symlink_to(file)
        if copy.name in found and isinstance(job := load(copy), dict):
            for chain in _with_only_unpaired_msa(job):
                chain["pairedMsa"] = ""
            copy.write_text(json.dumps(job))
    return folder if os.path.isdir(path_or_dir) else str(copy)


def from_bucket(url: str, is_file: bool, python: str) -> str:
    """Copy JSON inputs from a bucket with the model's Python, and return their local path."""
    atexit.register(shutil.rmtree, folder := tempfile.mkdtemp(), ignore_errors=True)
    code = (
        "import sys; from etils.epath import Path; source = Path(sys.argv[1])\n"
        f"for file in [source] if {is_file} else source.glob('*.json'):\n"
        " Path(sys.argv[2], file.name).write_bytes(file.read_bytes())"
    )
    if subprocess.run([python, "-P", "-c", code, url if is_file else glob.escape(url), folder]).returncode:
        raise FileNotFoundError(f"can't read {url}. See the error above")
    if not os.listdir(folder):
        raise FileNotFoundError(f"no JSON input in {url}")
    for file in Path(folder).iterdir():
        file.write_bytes(with_absolute_paths(file, os.path.dirname(url) if is_file else url.rstrip("/")))
    return os.path.join(folder, os.path.basename(url)) if is_file else folder


def templates_declared(path_or_dir: str) -> int:
    """Count template entries over all polymer chains."""
    n = 0
    for _, job in jobs(path_or_dir):
        for ent in job.get("sequences", []) or []:
            for kind in POLYMER_KINDS:
                body = ent.get(kind) if isinstance(ent, dict) else None
                if isinstance(body, dict):
                    n += len(body.get("templates") or [])
    return n


LIGAND_CCD_TOKENS = 100  # Generous estimate per CCD code, since atom counts aren't known here.
_SMILES_ATOM_RX = None


def smiles_heavy_atoms(smiles: str) -> int:
    global _SMILES_ATOM_RX
    if _SMILES_ATOM_RX is None:
        _SMILES_ATOM_RX = re.compile(r"\[[^\]]*\]|Br|Cl|[BCNOPSFIbcnops]")
    n = 0
    for tok in _SMILES_ATOM_RX.findall(smiles or ""):
        if tok.startswith("["):
            n += 0 if re.fullmatch(r"\[\d*H\d*[+-]?\d*\]", tok) else 1
        else:
            n += 1
    return n


def token_estimate(path_or_dir: str) -> dict:
    """Estimate the token count of each input file.

    `n_est` is the largest estimate, or None if any input is unreadable.
    """
    files = (
        [os.path.join(path_or_dir, f) for f in sorted(os.listdir(path_or_dir)) if f.endswith(".json")]
        if os.path.isdir(path_or_dir)
        else [path_or_dir]
    )
    per, bad = {}, []
    for p in files:
        name = os.path.basename(p)
        try:
            fi = load(p)
            seqs = fi.get("sequences") if isinstance(fi, dict) else None
            if not isinstance(seqs, list) or not seqs:
                raise ValueError("no 'sequences' list at the top level of the file")
            n = 0
            for ent in seqs:
                if not isinstance(ent, dict) or len(ent) != 1:
                    raise ValueError(
                        f"each entry in 'sequences' must have exactly one key, but found {str(ent)[:60]!r}"
                    )
                kind, body = next(iter(ent.items()))
                ids = body.get("id") if isinstance(body, dict) else None
                copies = len(ids) if isinstance(ids, list) else 1
                if kind in POLYMER_KINDS:
                    n += len(str(body.get("sequence") or "")) * copies
                elif kind == "ligand":
                    if body.get("smiles"):
                        n += smiles_heavy_atoms(str(body["smiles"])) * copies
                    else:
                        n += LIGAND_CCD_TOKENS * max(1, len(body.get("ccdCodes") or [])) * copies
                else:
                    raise ValueError(f"unknown molecule type {kind!r}")
            per[name] = n
        except (OSError, ValueError, AttributeError, StopIteration, TypeError) as e:
            bad.append(f"{name}: {e}")
    n_est = None if (bad or not per) else max(per.values())
    return {"n_est": n_est, "files": len(files), "per_file": per, "unreadable": bad}
