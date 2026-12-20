"""Build the inputs of one ProteinMPNN design pass."""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
from pathlib import Path
from typing import List, Optional

PARSED = "parsed.jsonl"
UNASSIGNED = "unassigned.jsonl"
PDB_ASSIGNED = "pdb_chains.jsonl"


class InputError(ValueError):
    """Raised for an invalid or unusable design input."""


def absolute(path: str) -> str:
    """Return an absolute path without collapsing `..`, which may come after a symlink."""
    return str(Path(path).absolute())


def own_name(path: str) -> str:
    """Return a unique temporary path next to `path`.

    Concurrent runs may write to the same output folder.
    """
    return f"{path}.{os.urandom(8).hex()}.tmp"


def write_unassigned(path: str) -> str:
    """Write a `null` chain assignment so that every chain is designed.

    The worker reads it the same way protein_mpnn_run.py reads its --chain_id_jsonl, :69-73.
    """
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("null\n")
    return path


def pdb_chain_assignment(parsed_jsonl: str, designed: Optional[List[str]]) -> dict:
    """Return the chain assignment protein_mpnn_run.py builds for a `--pdb_path` input.

    Repeats upstream's statements for each parsed entry.
    """
    assignment = {}
    with open(parsed_jsonl, encoding="utf-8") as fh:
        for entry in map(json.loads, fh):
            name, chains = entry["name"], [key[-1] for key in entry if key.startswith("seq_chain")]
            wanted = designed or chains
            if absent := [chain for chain in wanted if chain not in chains]:
                raise InputError(
                    f"nothing designed: --pdb_path_chains includes chain {absent[0]}, but the chains of {name} "
                    f"are '{' '.join(chains)}'"
                )
            assignment[name] = [wanted, [chain for chain in chains if chain not in wanted]]
    return assignment


def write_pdb_assignment(parsed_jsonl: str, designed: Optional[List[str]], path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(pdb_chain_assignment(parsed_jsonl, designed)) + "\n")
    return path


def pdb_files(directory: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(directory, "*.pdb")))
    if not files:
        raise InputError(f"no *.pdb file in {directory}")
    return files


def lacks_pdb_extension(path: str) -> bool:
    """Return whether a file starts with a PDB record, such as ATOM, but isn't named like a PDB file."""
    if not os.path.isfile(path) or path.lower().endswith((".pdb", ".ent")):
        return False
    with open(path, "rb") as fh:
        start = fh.read(4)
    # NAME and NAME.pdb would share a result.
    return start.isalpha() and start.isupper() and not os.path.exists(path + ".pdb")


def classify(path: str) -> str:
    """Return 'dir', 'parsed' or 'pdb' for an `--input` path."""
    if os.path.isdir(path):
        return "dir"
    if os.path.isfile(path):
        # Upstream strips the last four characters, so other extensions could produce colliding outputs.
        if path.lower().endswith((".pdb", ".ent")):
            return "pdb"
        with open(path, "rb") as fh:
            start = fh.read(4)
        if path.endswith((".jsonl", ".json")) or start.startswith(b"{"):
            return "parsed"
    if not os.path.exists(path):
        raise InputError(f"input file or folder not found: {path}")
    raise InputError(f"unrecognized input: {path}. Use a .pdb file, a parsed .jsonl file or a folder of .pdb files")


def parse_count(parsed_jsonl: str, max_length: float = float("inf")) -> int:
    with open(parsed_jsonl, encoding="utf-8") as fh:
        seqs = (re.search(r'"seq"\s*:\s*"([^"]*)', line) for line in fh if line.strip())
        return sum(not seq or len(seq[1]) <= max_length for seq in seqs)


def _value(line: str, key: str) -> str:
    found = re.findall(rf'"{key}"\s*:\s*("[^"\\]*(?:\\.[^"\\]*)*")', line)
    return json.loads(found[0]) if len(found) == 1 else json.loads(line)[key]


def backbone_names(input_path: str) -> set:
    if (kind := classify(input_path)) != "parsed":
        return {name[:-4] for name in (os.listdir(input_path) if kind == "dir" else [Path(input_path).name])}
    with open(input_path, encoding="utf-8") as fh, contextlib.suppress(ValueError, KeyError, TypeError):
        return {_value(line, "name") for line in fh if line.strip()}
    return set()


def without_result(input_path: str, max_length: int) -> List[str]:
    names, written = [], set()
    with contextlib.suppress(ValueError, KeyError, TypeError):
        if classify(input_path) == "parsed":
            with open(input_path, encoding="utf-8") as fh:
                for line in fh:
                    name, seq = _value(line, "name"), _value(line, "seq")
                    if len(seq) > max_length:
                        continue
                    if name in written or set(seq) - set("ACDEFGHIKLMNPQRSTVWYX-"):
                        names.append(name)
                    else:
                        written.add(name)
    return names
