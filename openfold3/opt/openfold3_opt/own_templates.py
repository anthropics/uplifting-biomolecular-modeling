# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Let `fast` and `big` modes use the templates that upstream ignores."""

import functools
from pathlib import Path
from unittest import mock

from opt_core import autoload

from . import templ_guard

SERVERS = (
    "NOTE unlike the original OpenFold3 0.4.1, this mode uses the templates from the MSA server instead of any given "
    "in the query. To disable this, pass --use-templates false."
)
_APPLIED = []


def _chains(data) -> list:
    return [chain for query in data.inference_config.query_set.queries.values() for chain in query.chains]


def _wanted(data) -> bool:
    import click
    import yaml

    flags = getattr(command := click.get_current_context(silent=True), "params", {})
    if flags.get("runner_yaml") and command.get_parameter_source("use_templates") is click.core.ParameterSource.DEFAULT:
        flags = (yaml.safe_load(Path(flags["runner_yaml"]).read_text()) or {}).get("experiment_settings") or {}
    return data.use_templates and flags.get("use_templates", True)


def read_once(stock, **given):
    """Run `stock` with template structure parsing cached."""
    from openfold3.core.data.primitives.structure import template as reading

    kept, parse = {}, reading.parse_template_structure

    def template(folder, folder_of_arrays, name: str, *args, **more):
        if (key := (name, more.get("cif_path"))) not in kept:
            kept[key] = parse(folder, folder_of_arrays, name, *args, **more)
        return kept[key]

    with mock.patch.multiple(
        reading, parse_template_structure=template, parse_mmcif=functools.lru_cache(8)(reading.parse_mmcif)
    ):
        return stock(**given)


def _read_once() -> None:
    """Parse each template file once, not once per copy of a chain."""
    from openfold3.core.data.framework.single_datasets import inference

    inference.process_template_structures_of3 = functools.partial(read_once, inference.process_template_structures_of3)


def with_templates(init):
    @functools.wraps(init)
    def made(data, *args, **keywords):
        init(data, *args, **keywords)
        if (
            _wanted(data)
            and (data.use_msa_server or any(chain.template_alignment_file_path for chain in _chains(data)))
            and templ_guard.policy()[0] != "consume"
        ):
            from . import cli

            if (records := cli.apply_upstream_fix(["OF3-001"], cli._home(), "for the query's templates:")) is None:
                raise SystemExit(cli.EXIT_NOT_ACTIVE)
            _APPLIED.append(records)
            _read_once()
        if _APPLIED and _wanted(data) and data.use_msa_server:
            templ_guard._log(SERVERS)

    return made


def only_where_wanted(prepare):
    """Clear template hits if templates are disabled for this data module.

    Needed because the template fix applied by `with_templates` stays installed.
    """

    @functools.wraps(prepare)
    def prepared(data):
        prepare(data)
        if _APPLIED and not _wanted(data):
            for chain in _chains(data):
                chain.template_entry_chain_ids = None

    return prepared


def install(tag: str) -> None:
    for name, wrap in (("__init__", with_templates), ("prepare_data", only_where_wanted)):
        autoload.patch_attr_at_import(
            "openfold3.core.data.framework.data_module",
            f"InferenceDataModule.{name}",
            wrap,
            tag=tag,
            name="own_templates",
        )
