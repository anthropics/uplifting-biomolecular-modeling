# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Pass ions to Protenix as ligands so later chains get correct MSAs."""

from __future__ import annotations

import functools
import itertools
import re
import sys

from . import autoload


def mended(entries: list) -> list | None:
    if all(
        "ion" in entry or "ligand" in entry for entry in itertools.dropwhile(lambda entry: "ion" not in entry, entries)
    ):
        return None
    as_ligand = lambda ion, **rest: {"ligand": {**rest, "ligand": "CCD_" + re.sub("^CCD_", "", ion)}}
    return [as_ligand(**entry["ion"]) if entry.keys() == {"ion"} else entry for entry in entries]


def install(package: str, tag: str) -> None:
    """Patch the inference dataset to treat ions as ligands.

    Call before forking feature workers.
    """
    say_once = functools.lru_cache(None)(
        lambda: print(
            f"[{tag}] NOTE ions listed before a chain are treated as ligands with the same atoms. In the original "
            "code, such a chain can get the wrong MSA and templates, or none",
            file=sys.stderr,
            flush=True,
        )
    )

    def wrapped(theirs):
        @functools.wraps(theirs)
        def process_one(self, single_sample_dict, *words, **named):
            if entries := mended(single_sample_dict["sequences"]):
                say_once()
                single_sample_dict = {**single_sample_dict, "sequences": entries}
            return theirs(self, single_sample_dict, *words, **named)

        return process_one

    autoload.patch_attr_at_import(
        f"{package}.data.inference.infer_dataloader",
        "InferenceDataset.process_one",
        wrapped,
        tag=tag,
        name="ion_entries",
        optional=True,
    )
