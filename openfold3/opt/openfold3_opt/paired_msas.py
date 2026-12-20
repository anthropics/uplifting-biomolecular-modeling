# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Let OpenFold3 0.4.1 use the paired MSAs that it loads but ignores.

Paired rows are counted as OpenFold3 0.5.0 does.
"""

import functools
import os

from opt_core import autoload

from .templ_guard import _log

ENV = "OPENFOLD3_OPT_MSA_PAIRS"
USED = (
    "NOTE unlike the original OpenFold3 0.4.1, this mode uses a query's paired MSAs unless a warning says otherwise. "
    f"Set {ENV}=0 to drop them."
)
UNUSED = (
    "WARNING as in the original OpenFold3 0.4.1, paired MSAs (from the server or paired_msa_file_paths) are not "
    f"used, and their rows are removed from the main MSAs. Fast and big modes use them unless {ENV}=0."
)
_once = functools.cache(_log)


def saying(setup, line: str):
    @functools.wraps(setup)
    def call(data, *args, **keywords):
        if any(
            query.use_msas and query.use_paired_msas and chain.paired_msa_file_paths
            for query in data.inference_config.query_set.queries.values()
            for chain in query.chains
        ):
            _once(line)
        return setup(data, *args, **keywords)

    return call


def counted(create):
    @functools.wraps(create)
    def call(processor, input, msa_array_collection):
        # Set the row count only for supplied paired MSAs. Upstream counts rows it pairs itself.
        given = bool(msa_array_collection.rep_id_to_paired_msa)
        made = create(processor, input, msa_array_collection)
        depths = {len(one.msa) for one in made.values()}
        if given and (rows := max(depths, default=0)) > 1:
            # Paired MSAs deeper than half of `max_rows` could crowd out the main MSA rows.
            if len(depths) == 1 and rows <= processor.config.max_rows // 2:
                msa_array_collection.set_row_counts(n_rows_paired_subsampled=rows)
            else:
                _once(
                    f"WARNING as in the original OpenFold3, paired MSAs of query {input.query_name} are not used, and "
                    "their rows are removed from its main MSAs. "
                    + (
                        "Give every chain the same number of paired rows."
                        if len(depths) > 1
                        else "In the runner yaml, lower max_rows_paired to half of max_rows."
                    )
                )
        return made

    return call


def install(tag: str, mend: bool) -> None:
    mend = mend and os.environ.get(ENV) != "0"
    patch = functools.partial(autoload.patch_attr_at_import, tag=tag, name="paired_msas")
    patch(
        "openfold3.core.data.framework.data_module",
        "InferenceDataModule.setup",
        functools.partial(saying, line=USED if mend else UNUSED),
    )
    if mend:
        patch(
            "openfold3.core.data.pipelines.sample_processing.msa",
            "MsaSampleProcessorInference.create_paired_msa",
            counted,
        )
