# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Make upstream use coordinates from user template CIFs, or warn that it ignores them."""

import contextlib
import functools
import hashlib
from datetime import datetime
from pathlib import Path

from opt_core import autoload

from .templ_guard import _log

MODULE, MARK = "openfold3.core.data.pipelines.preprocessing.template", "named-"


def _findable(path: Path, config, mend: bool) -> Path:
    text, there = path.read_bytes(), config.structure_directory / f"{path.stem}.cif"
    # Upstream splits names at underscores, so a name containing one needs a symlink.
    if there.is_file() and there.read_bytes() == text and not (mend and set(path.stem) & set("_ ")):
        return path
    # If structures are cached, hash the contents too, so that an edited file is read again.
    version = text if config.precache_directory or config.structure_array_directory else b""
    link = there.with_stem(MARK + hashlib.sha256(bytes(path.resolve()) + version).hexdigest()[:16])
    if mend and path.suffix == ".cif" and config.structure_file_format == "cif":
        with contextlib.suppress(OSError):
            link.symlink_to(path.resolve())
        if link.exists() and link.samefile(path):
            return link
    _log(
        f"WARNING as in the original OpenFold3, the coordinates in {path} are not used, so this template may be "
        "skipped or wrong. Fast and big modes use the .cif file directly if they can write to structure_directory."
    )
    return path


def with_links(parse, mend: bool):
    @functools.wraps(parse)
    def parsed(self):
        findable = functools.cache(lambda path: _findable(path, self, mend) if path.is_file() else path)
        for query in self.input_set.queries.values():
            for chain in (x for x in query.chains if x.template_cif_paths):
                chain.template_cif_paths = [findable(Path(path)) for path in chain.template_cif_paths]
        parse(self)

    return parsed


def naming_the_unused(update):
    @functools.wraps(update)
    def updated(self):
        update(self)
        chains = [
            chain for query in self.input_set.queries.values() for chain in query.chains if chain.template_cif_paths
        ]
        unused = {
            path.resolve()
            for x in chains
            for path in x.template_cif_paths
            if path.stem not in (hit.rpartition("_")[0] for hit in x.template_entry_chain_ids or ())
        }
        for path in sorted(unused):
            _log(
                f"WARNING the template {path} is not used. A template file must match the chain, pass your template "
                "filters, and list its sequences the way RCSB files do (entity_poly, pdbx_poly_seq_scheme). If this "
                f"file does, delete the .npz files in {self.cache_directory}"
            )

    return updated


def or_today(date):
    """Use today's date when a template CIF has no release date.

    One undated file would otherwise make its chain lose all of its templates.
    """
    return functools.wraps(date)(
        lambda block: date(block) if "pdbx_audit_revision_history" in block else datetime.now()
    )


def by_names(key):
    """Add the CIF file names to upstream's content-based template cache key."""

    @functools.wraps(key)
    def named(**given):
        names = [Path(path).stem for path in given.get("cif_paths") or ()]
        return key(**given) + "-" + hashlib.sha256(repr(names).encode()).hexdigest()[:16] if names else key(**given)

    return named


def install(tag: str, mend: bool) -> None:
    wrappers = {
        "TemplatePreprocessor._parse_inference_query_set": functools.partial(with_links, mend=mend),
        "TemplatePreprocessor._update_inference_query_set": naming_the_unused,
    }
    for name, wrap in (
        wrappers | {"build_template_cache_key": by_names, "get_release_date": or_today} if mend else wrappers
    ).items():
        autoload.patch_attr_at_import(MODULE, name, wrap, tag=tag, name="named_cifs")
