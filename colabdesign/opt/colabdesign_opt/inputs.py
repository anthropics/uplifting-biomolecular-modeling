"""Load a binder design target from a PDB file and build per-trajectory records."""

from __future__ import annotations

import os
import re
from typing import Dict, List, NamedTuple, Optional


class Target(NamedTuple):
    path: str
    chains: List[str]
    residues: Dict[str, int]  # Residues with a CA atom, per chain.
    sha256: str

    @property
    def target_res(self) -> int:
        return sum(self.residues.values())


from .names import absolute, sha256_file


def parse_chains(chains: str) -> List[str]:
    out = [c.strip() for c in str(chains).replace("+", ",").split(",") if c.strip()]
    if not out:
        raise ValueError(f"no chain ID found in {chains!r}")
    for c in out:
        if len(c) != 1:
            raise ValueError(f"chain IDs must be single characters; got {c!r}")
    return out


def ca_residues(path: str, chains: List[str]) -> Dict[str, int]:
    """Count residues with a CA atom in each chain, ignoring altlocs other than A."""
    seen = {c: set() for c in chains}
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM") or line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
                continue
            c = line[21]
            if c in seen:
                seen[c].add(line[22:27])
    return {c: len(seen[c]) for c in chains}


def target(path: str, chains: str) -> Target:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"target PDB not found: {path}")
    cl = parse_chains(chains)
    res = ca_residues(path, cl)
    empty = [c for c in cl if res[c] == 0]
    if empty:
        raise ValueError(f"chain(s) {','.join(empty)} have no CA atom in {path}")
    return Target(absolute(path), cl, res, sha256_file(path))


def misread(t: Target, hotspots: Optional[str]):
    """Yield warnings for target or hotspot input that may not be read as intended."""
    with open(t.path, "r", encoding="utf-8", errors="ignore") as fh:
        residues = [
            line for line in fh if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] in t.chains
        ]
    if coded := [line[21] + line[22:27].strip() for line in residues if line[26].isalpha()]:
        yield (
            f"the target has residues with insertion codes, such as {coded[0]}, and ColabDesign keeps only one "
            "residue for each number. Renumber the target, and your hotspots with it."
        )
    if unknown := {line[17:20] for line in residues} - set(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
    ):
        yield (
            f"ColabDesign reads the target's {', '.join(sorted(unknown))} as unknown residues. Give "
            "them their standard names."
        )
    last = t.chains[0]
    for part in (hotspots or "").replace(" ", "").split(","):
        if part[:1].isalpha():
            last = part[0]
        elif part and last != t.chains[0]:
            yield (
                f"hotspot {part} has no chain, so it is taken from chain {t.chains[0]}. If you meant chain "
                f"{last}, write {last}{part}."
            )
        if (ends := [*map(int, re.findall(r"\d+", part))]) != sorted(ends):
            yield f"the hotspot range {part} runs backwards, and is ignored. Write both ends in full, the smaller first."


def case(t: Target, binder_len: int, seed: int, mode: str, iterations: dict, hotspot: Optional[str] = None) -> dict:
    """Build the record for one design trajectory."""
    if int(binder_len) <= 0:
        raise ValueError(f"--binder-len must be positive; got {binder_len}")
    it = dict(iterations)
    return {
        "mode": mode,
        "target": t.path,
        "target_sha256": t.sha256,
        "chains": ",".join(t.chains),
        "residues_per_chain": dict(t.residues),
        "target_res": t.target_res,
        "binder_len": int(binder_len),
        "tokens": t.target_res + int(binder_len),
        "hotspot": hotspot or None,
        "seed": int(seed),
        "steps": int(it["soft"]) + int(it["temp"]) + int(it["hard"]),
        "greedy_rounds": int(it["greedy"]),
        "iterations": it,
    }
