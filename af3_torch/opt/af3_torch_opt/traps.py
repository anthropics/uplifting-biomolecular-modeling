# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about inputs that AlphaFold 3 accepts but may handle unexpectedly."""

import collections
import contextlib

SAID = collections.Counter()
# The last letter of each alphabet is the unknown residue and must stay last.
LETTERS = {"protein": "ACDEFGHIKLMNPQRSTVWYX", "dna": "ACGTN", "rna": "ACGUN"}


def note(name, *forms):
    with contextlib.suppress(Exception):
        for sentence in dict.fromkeys(sentence for form in forms for sentence in of_input(form)):
            SAID[sentence] += 1
            if SAID[sentence] <= 3:
                print(
                    f'NOTE In input "{name}", as in the original code, {sentence}'
                    + " This note may not be repeated for later inputs." * (SAID[sentence] == 3),
                    flush=True,
                )


def of_input(fold_input):
    entries = [entry for chain in fold_input.chains for entry in chain.to_dict().items()]
    # `order` is upstream's chain sort key.
    proteins, order = (
        [chain for kind, chain in entries if kind == "protein"],
        lambda chain: (len(chain["id"]), chain["id"][::-1]),
    )
    for kind, chain in entries:
        if kind in LETTERS and set(chain["sequence"]) - set(LETTERS[kind]):
            yield (
                f"letters other than {LETTERS[kind]} in a {kind} sequence, lower case included, are "
                "read as unknown residues."
            )
        if (
            set(chain.get("ccdCodes") or "?") <= {"UNL", "UNK"}
            or kind in LETTERS
            and not chain.get("modifications")
            and set(chain["sequence"]).isdisjoint(LETTERS[kind][:-1])
        ):
            yield "a chain of only unknown residues, or a ligand named UNL or UNK, is left out of the prediction."
    polymers = {chain["id"] for kind, chain in entries if kind in LETTERS}
    if any(a[0] in polymers and b[0] in polymers for a, b in fold_input.bonded_atom_pairs or ()):
        yield "bondedAtomPairs between protein, DNA or RNA residues, such as disulfides and cyclizations, are ignored."
    templates = {chain["sequence"]: chain["templates"] or [] for chain in proteins}
    if any((chain["templates"] or []) != templates[chain["sequence"]] for chain in proteins):
        yield "copies of one protein all get the templates of the copy whose id sorts first."
    if any(
        order(chain) < order(protein)
        for kind, chain in entries
        if kind in ("dna", "rna") and chain["modifications"]
        for protein in proteins
        if protein["templates"]
    ):
        yield (
            "a modified base shifts the templates of proteins whose ids sort after its chain's. Give "
            "DNA and RNA the last ids."
        )
    if len(templates) > 1 and any(
        "\n>" in msa and "\n>tr|" not in msa and "\n>sp|" not in msa
        for msa in (chain["pairedMsa"] or "" for chain in proteins)
    ):
        yield "a pairedMsa isn't used, because its headers aren't UniProt's (such as sp|P69905|HBA_HUMAN)."
