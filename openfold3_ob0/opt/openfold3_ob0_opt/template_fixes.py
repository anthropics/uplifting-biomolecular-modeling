# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fix upstream template preprocessing in modes `fast` and `big`."""

import functools
import hashlib
import multiprocessing
import os
import re
import sys

from opt_core import autoload

from .own_folders import default_folder
from .templ_guard import _log

PARSERS = "openfold3.core.data.io.sequence.template"
FILTERS = (
    "max_sequences_parse", "max_seq_id", "min_align", "min_len", "max_release_date", "min_release_date_diff",
    "max_templates", "cif_direct_min_score",
)
_CACHE = []


def apart(key):
    """Key new A3M and Stockholm cache entries separately so `off` and `exact` don't reuse them."""

    @functools.wraps(key)
    def named(**given):
        name = key(**given)
        if not (_CACHE and str(given.get("aln_path")).endswith((".a3m", ".sto"))):
            return name
        if multiprocessing.get_start_method(allow_none=True) not in (None, "fork"):
            return name  # Workers not started by fork start fresh and use the plain key, so use it here too.
        ours, theirs = (os.path.exists(_CACHE[0] / f"{name}{ending}.npz") for ending in ("-reread", ""))
        # Reuse an existing plain entry, since it may be impossible to build again.
        return name if theirs and not ours else name + "-reread"

    return named


def by_filters(init):
    """Use a separate cache folder for non-default template filters.

    In the default cache, which all modes use, do the same for A3M and Stockholm alignments,
    since these fixes parse them differently.
    """

    @functools.wraps(init)
    def made(self, input_set, config):
        init(self, input_set, config)
        chains = [chain for query in getattr(input_set, "queries", {}).values() for chain in query.chains]
        usual = self.cache_directory.is_relative_to(default_folder().parent) and not config.structure_array_directory
        reread = usual and any(str(chain.template_alignment_file_path).endswith((".a3m", ".sto")) for chain in chains)
        if chosen := ({"reread": True} if reread else {}) | {
            name: getattr(config, name)
            for name in FILTERS
            if getattr(config, name) != type(config).model_fields[name].default
        }:
            folder = self.cache_directory / ("filters-" + hashlib.sha256(repr(chosen).encode()).hexdigest()[:16])
            try:
                if config.structure_array_directory and not (
                    config.fetch_missing_structures
                    or config.precache_directory
                    or folder.exists()
                    or any(config.structure_directory.iterdir())
                ):
                    raise OSError("there are no structures")
                folder.mkdir(parents=True, exist_ok=True)
                self.cache_directory = folder
            except OSError as e:
                _log(
                    f"WARNING can't remake the templates in {self.cache_directory} ({e}). As in the original, they "
                    "are used without applying your filters again."
                )
        if not _CACHE:  # Patch `build_template_cache_key` here, since `named_cifs` already patches it at import.
            up = sys.modules["openfold3.core.data.pipelines.preprocessing.template"]
            up.build_template_cache_key = apart(up.build_template_cache_key)
        _CACHE[:] = [self.cache_directory]

    return made


def from_the_start(stock):
    @functools.wraps(stock)
    def hits(self, query_seq_str, query_aln_str, template_alignments, headers, query_start_idx=1):
        if query_start_idx == 1:
            query_start_idx += max(0, query_seq_str.find("".join(filter(str.isalpha, query_aln_str)).upper()))
        return stock(self, query_seq_str, query_aln_str, template_alignments, headers, query_start_idx)

    return hits


def a3m_rows(read_a3m):
    def whole_rows(self, alignment_source, query_seq_str, realign=False):
        rows, names = sys.modules[PARSERS].parse_fasta(alignment_source)
        names = [re.match(r"[^_]*\S*", name)[0] for name in names]
        text = "".join(f">{name}\n{row.upper()}\n" for name, row in zip(names, rows))
        return read_a3m(self, text, query_seq_str, realign or len(set(map(len, rows))) > 1)

    return whole_rows


def sto_rows(read_rows):
    def with_spans(self, text):
        rows = read_rows(self, text)
        return {
            f"{x.id}/{x.start}-{x.end}": rows[x.id] for x in self._parse_headers(text).itertuples() if x.id in rows
        } | rows

    return with_spans


def where_found(match):
    """If template positions start at 1, shift them by the template's offset in its chain."""

    def placed(template, chain_id_seq_map):
        if (chain := match(template, chain_id_seq_map)) and template.aln_pos is not None and 1 in template.aln_pos:
            template.aln_pos[template.aln_pos > 0] += chain_id_seq_map[chain].find(template.seq)
        return chain

    return placed


def install(tag: str) -> None:
    for name, wrap in {
        "TemplatePreprocessor.__init__": by_filters,
        "match_template_seq_from_aln_to_struc": where_found,
    }.items():
        autoload.patch_attr_at_import(
            "openfold3.core.data.pipelines.preprocessing.template", name, wrap, tag=tag, name="template_fixes"
        )
    for name, wrap in {
        "TemplateParser._process_alignment_hits": from_the_start,
        "A3mParser.__call__": a3m_rows,
        "StoParser._parse_aln_rows": sto_rows,
    }.items():
        autoload.patch_attr_at_import(PARSERS, name, wrap, tag=tag, name="template_fixes")
