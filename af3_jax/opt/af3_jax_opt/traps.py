# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about inputs that may not be read as intended."""

import collections

from . import inputs
from .report import PREFIX

# The last letter means unknown and must stay last.
LETTERS = {"protein": "ACDEFGHIKLMNPQRSTVWYX", "dna": "ACGTN", "rna": "ACGUN"}


def of_job(job: dict, msa_server: bool = False):
    entries = [
        (kind, chain, [chain["id"]] if isinstance(chain["id"], str) else chain["id"])
        for entry in job["sequences"]
        for kind, chain in entry.items()
    ]
    # Sort key for chain ids, in the order AlphaFold 3 uses.
    proteins, order = [chain for kind, chain, _ in entries if kind == "protein"], lambda id_: (len(id_), id_[::-1])
    for kind, chain, _ in entries:
        if kind in LETTERS and set(chain["sequence"]) - set(LETTERS[kind]):
            yield (
                f"letters other than {LETTERS[kind]} in a {kind} sequence, including lowercase letters, are "
                "read as unknown residues."
            )
        if (
            set(chain.get("ccdCodes") or "?") <= {"UNL", "UNK"}
            or kind in LETTERS
            and not chain.get("modifications")
            and set(chain["sequence"]).isdisjoint(LETTERS[kind][:-1])
        ):
            yield "a chain of only unknown residues, or a ligand named UNL or UNK, is left out of the prediction."
    polymers = {id_ for kind, _, ids in entries if kind in LETTERS for id_ in ids}
    if any(a[0] in polymers and b[0] in polymers for a, b in job.get("bondedAtomPairs") or ()):
        yield "bondedAtomPairs between protein, DNA or RNA residues, such as disulfides and cyclizations, are ignored."
    if any(a is not b and a["sequence"] == b["sequence"] and a.get("templates") for a in proteins for b in proteins):
        yield (
            "if copies of one protein have different templates, they all use the templates of the "
            "copy whose id sorts first."
        )
    modified = [
        order(id_)
        for kind, chain, ids in entries
        if kind in ("dna", "rna") and chain.get("modifications")
        for id_ in ids
    ]
    if any(
        first < order(id_) for first in modified for _, chain, ids in entries if chain.get("templates") for id_ in ids
    ):
        yield (
            "a modified base shifts the templates of proteins whose ids sort after that chain's id. To avoid this, "
            "give DNA and RNA chains the last ids."
        )
    if msa_server and len({chain["sequence"] for chain in proteins if inputs.lacks(chain, "pairedMsa")}) > 1:
        yield "the server's paired MSAs aren't used, because their headers don't include a species."


def warnings(path_or_dir: str, msa_server: bool = False) -> list:
    found = collections.defaultdict(dict)
    for file, job in inputs.jobs(path_or_dir):
        try:
            for sentence in of_job(job, msa_server):
                found[sentence][file] = None
        except (AttributeError, LookupError, TypeError, ValueError):
            # Skip jobs that are malformed or in AlphaFold Server format, which these checks can't read.
            pass
    return [
        f"{PREFIX} WARNING in {next(iter(files))!r}{f' and {len(files) - 1} more' * (len(files) > 1)}: as in the "
        f"original code, {sentence}"
        for sentence, files in found.items()
    ]
