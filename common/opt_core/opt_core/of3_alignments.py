# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Give each chain its own MSA if directory or file names collide in OpenFold3 before 0.5.1.

`exact` mode only warns.
"""

import collections
import contextvars
import functools
import sys
import types

from . import autoload

_QUERY, _SAID = contextvars.ContextVar("query", default=None), collections.defaultdict(set)


def _say(text: str, *names) -> None:
    if names not in (said := _SAID[text]) and len(said) < 3:
        said.add(names)
        print(
            text.format(*names) + " Further such cases may not be shown." * (len(said) == 3),
            file=sys.stderr,
            flush=True,
        )


def checked(features, tag: str):
    @functools.wraps(features)
    def call(dataset, query, *args, **keywords):
        was = _QUERY.set(
            noted := types.SimpleNamespace(
                sequences={name: chain.sequence for chain in query.chains for name in chain.chain_ids}, maps=None
            )
        )
        try:
            made = features(dataset, query, *args, **keywords)
        finally:
            _QUERY.reset(was)
        for chain, name in noted.maps.chain_id_to_rep_id.items() if noted.maps and query.use_msas else ():
            pairs = [
                {a, b}
                for row in noted.maps.rep_id_to_query_seq.get(name, ())
                for a, b in zip(row.tolist(), noted.sequences[chain].upper())
            ]
            # Same threshold as OpenFold3 0.5.1.
            if sum(len(pair) > 1 and "X" not in pair and pair != {"T", "U"} for pair in pairs) > max(
                1, len(pairs) / 10
            ):
                _say(
                    f"[{tag}] WARNING chain {{}} of query {{}} differs from the first row of its MSA in over a "
                    "tenth of its residues. OpenFold3 matches MSA columns by position, so check that the MSA was "
                    "made for this exact sequence.",
                    chain,
                    query.query_name,
                )
        return made

    return call


def apart(create, tag: str, mend: bool):
    @functools.wraps(create)
    def call(parser, input):
        maps, chains, kinds, first = create(parser, input), input.msa_chain_data, {}, {}
        if not (noted := _QUERY.get()):
            return maps
        noted.maps = maps
        for chain, name in maps.chain_id_to_rep_id.items():
            files = frozenset(
                path.resolve() for path in chains[chain].main_msa_file_paths or chains[chain].paired_msa_file_paths
            )
            # Chains with the same `rep_id` and sequence share the first one's MSA files.
            kinds.setdefault((name, first.setdefault((name, noted.sequences[chain]), files)), {})[chain] = chains[chain]
        if len(kinds) == len({name for name, _ in kinds}):
            return maps
        fault = (
            "when MSAs of different chains are in directories with the same name (up to the last dot), "
            "the original OpenFold3 uses the first chain's MSA for all of them."
        )
        if not mend:
            _say(
                f"[{tag}] WARNING {fault} This mode does the same. In query {{}}, give each sequence's MSA directory "
                "a unique name without a dot.",
                input.query_name,
            )
            return maps
        _say(f"[{tag}] NOTE {fault} This mode uses each chain's own MSA.")
        tables = {table: {} for table in vars(maps) if table.startswith("rep_id_to_")}
        for k, ((name, _), some) in enumerate(kinds.items()):
            alone = create(parser, input.model_copy(update={"msa_chain_data": some}))
            maps.chain_id_to_rep_id.update(dict.fromkeys(some, new := f"{name}/{k}"))
            for table, rows in tables.items():
                rows.update({new: row for row in getattr(alone, table).values()})
        vars(maps).update(tables)
        return maps

    return call


def install(tag: str, mend: bool) -> None:
    patch = functools.partial(autoload.patch_attr_at_import, tag=tag, name="of3_alignments")
    patch(
        "openfold3.core.data.framework.single_datasets.inference",
        "InferenceDataset.create_msa_features",
        functools.partial(checked, tag=tag),
    )
    patch(
        "openfold3.core.data.io.sequence.msa",
        "MsaSampleParserInference.create_maps",
        functools.partial(apart, tag=tag, mend=mend),
    )
