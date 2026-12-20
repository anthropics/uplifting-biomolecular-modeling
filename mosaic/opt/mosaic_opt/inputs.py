"""Resolve design inputs and locate their cached features and XLA caches.

A `Shape` holds the target, binder length, target copies, MSA and epitope.
"""

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Optional

FETCH_RELPATH = os.path.join("tools", "fetch_public_inputs.py")
P1_DIRNAME = "xla_cache"  # XLA compilation cache directory of a shape.


@dataclass(frozen=True)
class Shape:
    """Inputs that determine a design's features and compiled executables."""

    binder_length: int
    target_copies: int
    target: Optional[str] = None
    target_fasta: Optional[str] = None
    target_length: Optional[int] = None
    msa: Optional[str] = None
    msa_sha8: Optional[str] = None
    first_record: bool = False
    fasta_records: Optional[int] = None
    epitope: Optional[str] = None

    @property
    def epitope_sha8(self) -> Optional[str]:
        return hashlib.sha256(self.epitope.encode()).hexdigest()[:8] if self.epitope else None

    @property
    def key(self) -> str:
        base = f"L{self.binder_length}_c{self.target_copies}"
        head = []
        if self.target is not None:
            head.append(f"{self.target}{'-msa' + self.msa_sha8 if self.msa_sha8 else ''}")
        if self.epitope:
            head.append(f"ep{self.epitope_sha8}")
        return "_".join(head + [base])

    @property
    def features_name(self) -> str:
        return f"features_{self.key}.npz"

    def tokens(self, public_target_length: int) -> int:
        return (
            self.target_length if self.target_length is not None else public_target_length
        ) * self.target_copies + self.binder_length

    def record(self) -> dict:
        return {
            "key": self.key,
            "binder_length": self.binder_length,
            "target_copies": self.target_copies,
            "target": self.target,
            "target_length": self.target_length,
            "msa": self.msa,
            "first_record": self.first_record,
            "fasta_records": self.fasta_records,
            "epitope": self.epitope,
        }

    def flags(self) -> list:
        out = ["--binder-length", str(self.binder_length), "--target-copies", str(self.target_copies)]
        if self.target_fasta:
            out += ["--target-fasta", self.target_fasta]
        if self.first_record:
            out += ["--first-record"]
        if self.msa:
            out += ["--msa", self.msa]
        if self.epitope:
            out += ["--epitope", self.epitope]
        return out


def shape_from_args(
    binder_length: Optional[int],
    target_copies: Optional[int],
    driver_defaults: dict,
    target_fasta: Optional[str] = None,
    msa: Optional[str] = None,
    kit_home: Optional[str] = None,
    first_record: bool = False,
    epitope: Optional[str] = None,
) -> Shape:
    """Build a Shape from command-line values, using the driver's defaults where unset."""
    L = int(binder_length) if binder_length is not None else int(driver_defaults["--binder-length"])
    N = int(target_copies) if target_copies is not None else int(driver_defaults["--target-copies"])
    if L < 1 or N < 1:
        raise ValueError(f"--binder-length and --target-copies must be at least 1 (got {L} and {N})")
    if target_fasta == "":
        raise ValueError(
            "--target-fasta was given an empty path. Name a FASTA file, or leave the option out to design "
            "against the example target"
        )
    from . import recipe

    M = recipe.module(kit_home)
    try:
        T = M.target(fasta=target_fasta or None, copies=N, msa=msa, first_record=bool(first_record))
        E = M.epitope(epitope, T) if epitope is not None else None
    except M.RecipeError as e:  # The CLI reports ValueError as a usage error.
        raise ValueError(str(e)) from e
    return shape_of(T, L, N, E)


def shape_of(target_rec: dict, binder_length: int, target_copies: int, epitope_rec: Optional[dict] = None) -> Shape:
    """Build a Shape from resolved target and epitope records."""
    ep = epitope_rec["spec"] if epitope_rec else None
    L, N = int(binder_length), int(target_copies)
    if target_rec["source"] == "public":
        return Shape(binder_length=L, target_copies=N, epitope=ep)
    return Shape(
        binder_length=L,
        target_copies=N,
        target=target_rec["id"],
        target_fasta=target_rec["fasta"],
        target_length=target_rec["length"],
        msa=target_rec["msa"],
        msa_sha8=(target_rec["msa_sha256"][:8] if target_rec["msa_sha256"] else None),
        first_record=bool(target_rec["first_record"]),
        fasta_records=target_rec["fasta_records"],
        epitope=ep,
    )


def public_target(kit_home: str) -> dict:
    """Read the default target, barstar (1BRS chain D), from tools/fetch_public_inputs.py."""
    path = os.path.join(kit_home, FETCH_RELPATH)
    src = open(path, "r", encoding="utf-8").read()

    def const(name):
        m = re.search(rf'^{name}\s*=\s*["\']([^"\']*)["\']', src, re.M)
        if not m:
            raise ValueError(f"{name} not found in {path}")
        return m.group(1)

    seq = const("BARSTAR_1BRS_D")
    if not re.fullmatch(r"[A-Z]+", seq):
        raise ValueError(f"BARSTAR_1BRS_D in {path} is not a plain sequence: {seq[:20]!r}")
    if not re.search(r"^BARSTAR_SHA256\s*=\s*hashlib\.sha256\(BARSTAR_1BRS_D\.encode\(\)\)\.hexdigest\(\)", src, re.M):
        raise ValueError(f"BARSTAR_SHA256 in {path} is not sha256(BARSTAR_1BRS_D) as expected")
    return {
        "pdb": const("PDB_ID"),
        "chain": "D",
        "sequence": seq,
        "length": len(seq),
        "sha256": hashlib.sha256(seq.encode()).hexdigest(),
        "pdb_sha256": const("PDB_SHA256"),
    }


def shape_dir(cache_root: str, shape: Shape) -> str:
    return os.path.join(cache_root, shape.key)


def features_path(cache_root: str, shape: Shape) -> str:
    return os.path.join(shape_dir(cache_root, shape), shape.features_name)


def p1_dir(cache_root: str, shape: Shape, mode: Optional[str] = None) -> str:
    """Return the shape's XLA cache directory, or a separate one when `mode` is given."""
    return os.path.join(shape_dir(cache_root, shape), P1_DIRNAME + (f"_{mode}" if mode else ""))


def sha256_file(path: str, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(block), b""):
            h.update(b)
    return h.hexdigest()


def features_state(path: Optional[str]) -> dict:
    if not path:
        return {"path": None, "present": False, "sha256": None}
    present = os.path.isfile(path)
    return {"path": path, "present": present, "sha256": sha256_file(path) if present else None}
