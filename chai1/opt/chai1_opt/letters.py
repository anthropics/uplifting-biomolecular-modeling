# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Map nonstandard RNA and DNA one-letter codes to PDB residues in `fast` and `big` modes.

Upstream maps these codes to X and DX, which are real, unrelated PDB residues, so outputs differ
from upstream's.
"""

from __future__ import annotations

import contextlib
import re
import string
import sys

from .report import PREFIX

CODES = {"RNA": ("ACGU", {"T": "U", "I": "I", "N": "N"}), "DNA": ("ACGT", {"U": "DU", "I": "DI", "N": "DN"})}
NAMES = {
    "U": "U",
    "DU": "deoxyuridine",
    "I": "inosine",
    "DI": "deoxyinosine",
    "N": "a nucleotide without a base",
    "DN": "a nucleotide without a base",
}


def mend(mode: str) -> None:
    """In `fast` and `big` modes, add nonstandard nucleotide codes to chai-lab's FASTA parser.

    Call after importing chai_lab.chai1.
    """
    if mode in ("fast", "big") and (fasta := sys.modules.get("chai_lab.data.parsing.fasta")):
        for kind, (_, codes) in CODES.items():
            for letter in string.ascii_uppercase:
                fasta.nucleic_acid_1_to_name.setdefault((letter, fasta.EntityType[kind]), codes.get(letter, codes["N"]))


def mended(chain) -> list:
    if chain.entity_type.name not in CODES:
        return []
    found = set(zip(re.findall(r"\(.*?\)|\S", chain.original_record.upper()), chain.full_sequence))
    return sorted(
        (letter, NAMES[code])
        for letter, code in found
        if len(letter) == 1 and letter not in CODES[chain.entity_type.name][0] and code in NAMES
    )


def warn(context) -> None:
    with contextlib.suppress(AttributeError, TypeError):  # Custom contexts may not describe their chains.
        for chain in (chain.entity_data for chain in context.chains):
            for letter, what in mended(chain):
                sys.stderr.write(
                    f"{PREFIX} WARNING: in {chain.entity_type.name} chain {chain.entity_name!r}, each "
                    f"{letter} is treated as {what}.\n"
                )
            for code, letters, what in (
                ("X", "A, C, G and U", "an unrelated residue of 47 atoms"),
                ("DX", "A, C, G and T", "an artificial base"),
            ):
                if count := chain.full_sequence.count(code):
                    sys.stderr.write(
                        f"{PREFIX} WARNING: in chain {chain.entity_name!r}, chai-lab treats each letter other "
                        f"than {letters} ({count} found) as {what} (PDB component {code}). Correct the sequence "
                        "and run the prediction again.\n"
                    )
