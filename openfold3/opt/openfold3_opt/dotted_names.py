# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Allow dots in query names. OpenFold3 0.4.1 reads everything after a file name's first dot as its format."""

import functools
from pathlib import Path

from opt_core import autoload


class _LastSuffix(type(Path())):
    suffixes = property(lambda self: Path(self).suffixes[-2 if self.suffix == ".gz" else -1 :])


def by_last_suffix(write):
    return functools.wraps(write)(
        lambda atom_array, output_path, *args, **keywords: write(
            atom_array, _LastSuffix(output_path), *args, **keywords
        )
    )


def install(tag: str) -> None:
    autoload.patch_attr_at_import(
        "openfold3.core.data.io.structure.cif", "write_structure", by_last_suffix, tag=tag, name="dotted_names"
    )
