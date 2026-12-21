# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about inputs that Boltz may misread."""

import contextlib
import os
from pathlib import Path

LETTERS = {"protein": "ACDEFGHIKLMNPQRSTVWYX", "dna": "ACGTNX", "rna": "ACGUNX"}


def sentences(given: dict):
    first, entries = {}, {}
    for kind, chain in (next(iter(one.items())) for one in given["sequences"] if next(iter(one)) in LETTERS):
        ids = "/".join(chain["id"]) if isinstance(chain["id"], list) else chain["id"]
        modified = {one["position"]: one["ccd"] for one in chain.get("modifications") or ()}
        if odd := {str(letter) for k, letter in enumerate(chain["sequence"], 1) if k not in modified} - set(
            LETTERS[kind]
        ):
            yield (
                f"chain {ids} contains the letter(s) {''.join(sorted(odd))!r}, which Boltz-2 treats as unknown residues"
            )
        name, form = first.setdefault(
            (kind, str(chain["sequence"])), (ids, own := (modified, bool(chain.get("cyclic"))))
        )
        if form != own:
            yield (
                f"chain {ids} has the same sequence as chain {name}, so Boltz-2 uses that chain's 'modifications' and "
                "'cyclic' settings instead of its own"
            )
    for one in given.get("templates") or ():
        entries.setdefault(Path(file := one.get("cif", one.get("pdb"))).stem, set()).add(
            (os.path.realpath(file), one["threshold"] if one.get("force") else None)
        )
    for name in (name for name, kinds in entries.items() if len(kinds) > 1):
        yield (
            f"the templates named {name} differ in file, force or threshold, but Boltz-2 may apply the last one's "
            "settings to all of them. Give their files different names"
        )
    if (
        len(forced := [name for name, kinds in entries.items() if any(threshold is not None for _, threshold in kinds)])
        > 1
    ):
        yield (
            f"several templates have force: true, but Boltz-2 enforces only the first ({forced[0]}). Force only the "
            "most important one, or use a single template file with all chains in place"
        )


def install() -> None:
    from boltz.data.parse import fasta, schema, yaml

    from . import stereo_marks

    def parse(name, given, *more):
        target = schema.parse_boltz_schema(name, given, *more)
        for found in stereo_marks.settle(given, target), sentences(given):
            with contextlib.suppress(Exception):  # These checks may raise on malformed fields that Boltz ignores.
                for words in found:
                    print(f"[boltz2-opt] WARNING: in {name}, {words}")
        return target

    fasta.parse_boltz_schema = yaml.parse_boltz_schema = parse
