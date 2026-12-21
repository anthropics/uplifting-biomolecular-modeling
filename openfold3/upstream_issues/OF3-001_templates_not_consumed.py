"""Make OpenFold3 0.4.1 use preprocessed templates at inference.

Upstream passes `template_cache_directory=None` to `sample_templates`, so no templates are sampled.
`apply()` also patches the template pipeline and names cache entries by their contents, so that a
chain never gets another query's templates.
"""

from __future__ import annotations

import contextlib
import copy
import filecmp
import functools
import importlib
import re
import sys
import tempfile
import uuid

import numpy as np
from pathlib import Path
from unittest import mock

ID = "OF3-001"
SUMMARY = (
    "sample_templates uses the query's preprocessed template cache entries at inference (the original code passes "
    "template_cache_directory=None and gets {})"
)
STRUCT_MODULE = "openfold3.core.data.primitives.structure.template"
PIPELINE_MODULE = "openfold3.core.data.pipelines.sample_processing.template"
PARSERS = "openfold3.core.data.io.sequence.template"
CACHE_MODULE = "openfold3.core.data.pipelines.preprocessing.template"
# Placeholder path that upstream's inference branch never reads.
SENTINEL_CACHE_DIR = Path("/nonexistent/openfold3-opt/OF3-001/template-cache-sentinel")
# Parameters of upstream `sample_templates`, in order, per structure/template.py:126-135.
SAMPLE_PARAMS = (
    "assembly_data", "template_cache_directory", "n_templates", "take_top_k", "chain_id",
    "template_structure_array_directory", "template_file_format", "use_roda_monomer_format",
)
MARK = "_of3_upstream_fix"
CONSUMES_TEMPLATES = True
REQUIRES_USE_TEMPLATES = "requires --use-templates true"
GUARD_MARK = "_of3opt_guard"
TAG = "[openfold3-opt]"
GAP = -1


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", file=sys.stderr, flush=True)


def refuse(run: dict):
    """Return an error message if templates are not enabled, else None."""
    if str(run.get("use_templates", "")).strip().lower() != "true":
        return REQUIRES_USE_TEMPLATES
    return None


def templated_chain(chain_data) -> bool:
    return (
        bool(chain_data)
        and chain_data.get("cache_entry_file_path") is not None
        and bool(chain_data.get("template_ids"))
    )


def wrap(orig, log=None):
    """Wrap `sample_templates` to load a chain's cached templates at inference."""
    if getattr(orig, MARK, None) == ID:
        return orig
    log = log or _log

    def sample_templates(*args, **kwargs):
        bound = dict(zip(SAMPLE_PARAMS, args))
        bound.update(kwargs)
        cid = bound.get("chain_id")
        chain_data = (bound.get("assembly_data") or {}).get(cid, {}) if cid is not None else {}
        if not (templated_chain(chain_data) and bound.get("template_cache_directory") is None):
            return orig(*args, **kwargs)
        bound["template_cache_directory"] = SENTINEL_CACHE_DIR
        out = orig(**bound)
        gap_rows = drop_gap_rows(out)
        log(
            f"UPSTREAM-FIX {ID} chain={cid} template_ids={len(chain_data['template_ids'])} sampled={len(out or {})} "
            f"gap_rows_dropped={gap_rows}"
        )
        return out

    sample_templates.__wrapped__ = orig
    sample_templates.__name__ = getattr(orig, "__name__", "sample_templates")
    sample_templates.__doc__ = getattr(orig, "__doc__", None)
    setattr(sample_templates, MARK, ID)
    setattr(sample_templates, GUARD_MARK, True)
    return sample_templates


def drop_gap_rows(sampled) -> int:
    """Drop alignment gaps from `idx_map` so the featurizer doesn't skip gapped templates."""
    dropped = 0
    for tid in list(sampled or {}):
        entry = sampled[tid]
        idx_map = getattr(entry, "idx_map", None)
        if idx_map is None:
            continue
        rows = np.asarray(idx_map)
        if rows.ndim != 2 or rows.shape[-1] != 2 or rows.shape[0] == 0:
            continue
        keep = (rows[:, 0] != GAP) & (rows[:, 1] != GAP)
        n_gap = int((~keep).sum())
        if n_gap == 0:
            continue
        dropped += n_gap
        if keep.any():
            entry.idx_map = rows[keep]
        else:
            del sampled[tid]
    return dropped


@functools.cache
def key_the_cache(up) -> None:
    kind, digest = up.TemplatePreprocessor, up.get_sequence_hash
    parse, make, update = (
        kind._parse_inference_query_set,
        kind._preprocess_templates_for_query,
        kind._update_inference_query_set,
    )

    def name(self, sequence: str, path) -> str:
        if (
            path
            and Path(path).name.startswith(digest(sequence))
            and (kept := self.cache_directory / f"{Path(path).stem}.npz").is_file()
            and filecmp.cmp(path, kept)
        ):
            return kept.stem
        return digest(sequence) + "-" + self.call + digest(repr(path and Path(path).read_bytes()))[:16]

    def by_contents(new: Path) -> Path:
        kept = new.with_stem(new.stem.partition("-")[0] + "-" + digest(new.read_bytes().hex())[:16])
        with contextlib.suppress(OSError):
            # Don't overwrite an existing entry, which the user may have edited or another process may be reading.
            if not kept.exists():
                new.rename(kept)
            elif filecmp.cmp(new, kept, shallow=False):
                new.unlink()
        return new if new.exists() else kept

    @functools.wraps(parse)
    def parsed(self):
        parse(self)
        chains = [
            (x.sequence, x.template_alignment_file_path)
            for query in self.input_set.queries.values()
            for x in query.chains
            if x.molecule_type in self.moltypes
        ]
        self.call = uuid.uuid4().hex
        self.names = [name(self, *chain) for chain in chains]
        self.inputs = [
            up.TemplatePreprocessorInputInference(aln_path=path, query_seq_str=sequence)
            for sequence, path in dict(zip(self.names, chains)).values()
            if path
        ]

    def made(self, given):
        self.seq_hash_map = {}  # Otherwise upstream skips sequences it has already seen.
        with mock.patch.object(
            up, "get_sequence_hash", return_value=(key := name(self, given.query_seq_str, given.aln_path))
        ):
            make(self, given)
        folder, suffix = (
            (self.structure_array_directory, "")
            if self.structure_array_directory
            else (self.structure_directory, ".cif")
        )
        if not all(
            (folder / (hit.rpartition("_")[0] + suffix)).exists() for hit in self.hash_template_id_map.get(key, ())
        ):
            # Rerun without the caches to restore missing structures, unless the user chose their folder.
            default = up.TemplatePreprocessorSettings().output_directory
            if folder.is_relative_to(default.parent) and self.call in key:
                with tempfile.TemporaryDirectory() as empty:
                    vars(again := copy.copy(self)).update(
                        cache_directory=Path(empty),
                        precache_directory=None,
                        create_precache=False,
                        seq_hash_map={},
                        hash_template_id_map={},
                    )
                    make(again, given)

    @functools.wraps(update)
    def updated(self):
        # Upstream requests one hash per chain, in the same order as `self.names`.
        with mock.patch.object(up, "get_sequence_hash", side_effect=self.names):
            update(self)
        renamed = functools.cache(by_contents)  # Chains can share a cache entry, so rename each entry only once.
        for chain in (
            x
            for query in self.input_set.queries.values()
            for x in query.chains
            if self.call in str(x.template_alignment_file_path)
        ):
            chain.template_alignment_file_path = renamed(chain.template_alignment_file_path)

    kind._parse_inference_query_set, kind._preprocess_templates_for_query, kind._update_inference_query_set = (
        parsed,
        made,
        updated,
    )


@functools.cache
def find_the_start(parser) -> None:
    stock = parser._process_alignment_hits

    def hits(self, query_seq_str, query_aln_str, template_alignments, headers, query_start_idx=1):
        if query_start_idx == 1:
            query_start_idx += max(0, query_seq_str.find("".join(filter(str.isalpha, query_aln_str)).upper()))
        return stock(self, query_seq_str, query_aln_str, template_alignments, headers, query_start_idx)

    parser._process_alignment_hits = hits


@functools.cache
def read_whole_rows(up) -> None:
    """Patch the .a3m and .sto template parsers to keep insertions and spans."""
    read_a3m, read_rows = up.A3mParser.__call__, up.StoParser._parse_aln_rows

    def whole_rows(self, alignment_source, query_seq_str, realign=False):
        rows, names = up.parse_fasta(alignment_source)
        names = [re.match(r"[^_]*\S*", name)[0] for name in names]
        text = "".join(f">{name}\n{row.upper()}\n" for name, row in zip(names, rows))
        return read_a3m(self, text, query_seq_str, realign or len(set(map(len, rows))) > 1)

    def with_spans(self, text):
        rows = read_rows(self, text)
        return {
            f"{x.id}/{x.start}-{x.end}": rows[x.id] for x in self._parse_headers(text).itertuples() if x.id in rows
        } | rows

    up.A3mParser.__call__, up.StoParser._parse_aln_rows = whole_rows, with_spans


@functools.cache
def lay_where_found(up) -> None:
    """Patch template matching to offset rows with no start index by their position in the chain."""
    match = up.match_template_seq_from_aln_to_struc

    def placed(template, chain_id_seq_map):
        if (chain := match(template, chain_id_seq_map)) and template.aln_pos is not None and 1 in template.aln_pos:
            template.aln_pos[template.aln_pos > 0] += chain_id_seq_map[chain].find(template.seq)
        return chain

    up.match_template_seq_from_aln_to_struc = placed


@functools.cache
def skip_the_unreadable(struct) -> None:
    parse = struct.parse_template_structure

    def parsed(folder, folder_of_arrays, name, *args, **more):
        try:
            return parse(folder, folder_of_arrays, name, *args, **more)
        except (LookupError, ValueError) as e:
            _log(f"WARNING template {name} cannot be read, skipping it ({e!r})")

    struct.parse_template_structure = parsed


def apply(log=None) -> dict:
    """Patch upstream's template pipeline, raising if `sample_templates` is missing."""
    struct = importlib.import_module(STRUCT_MODULE)
    pipeline = importlib.import_module(PIPELINE_MODULE)
    for mod in (struct, pipeline):
        if not callable(getattr(mod, "sample_templates", None)):
            raise AttributeError(f"{ID}: {mod.__name__}.sample_templates not found. This fix requires openfold3 0.4.1.")
    fixed = wrap(struct.sample_templates, log)
    struct.sample_templates = fixed
    pipeline.sample_templates = fixed  # The pipeline module holds its own imported reference, so rebind it too.
    with contextlib.suppress(ImportError):
        key_the_cache(importlib.import_module(CACHE_MODULE))
        find_the_start(importlib.import_module(PARSERS).TemplateParser)
        read_whole_rows(sys.modules[PARSERS])
        lay_where_found(sys.modules[CACHE_MODULE])
        skip_the_unreadable(struct)
    return {
        "id": ID,
        "summary": SUMMARY,
        "targets": [f"{STRUCT_MODULE}.sample_templates", f"{PIPELINE_MODULE}.sample_templates"],
        "sentinel": str(SENTINEL_CACHE_DIR),
    }
