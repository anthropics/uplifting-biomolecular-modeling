# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Manage a run's MSA and template folders."""

import contextlib
import functools
import os
import shutil
import sys
import tempfile
from pathlib import Path

RUNNER = "openfold3.entry_points.experiment_runner"
SUBFOLDERS = ("raw", "main", "paired", "template", "mappings")
ENV_KEEP_SEARCH = "MODEL_OPT_KEEP_SEARCH"  # Set if a later part of the same run may need a saved search.
_MADE = set()
_FOUND = set()
RECORDS = "_MADE", "_FOUND"  # A restart hands these over.


def _defaults(settings):
    return type(settings)()


def sparing(remove):
    @functools.wraps(remove)
    def call(runner, path):
        # Check the rank here, since upstream treats every tensor-parallel process as rank 0.
        if os.environ.get("OF3TP_RANK", "0") != "0":
            return
        settings = runner.experiment_config.template_preprocessor_settings
        # Keep subfolders that existed before the run or that hold a query's results.
        if path in _FOUND or any(path.glob("seed_*")):
            # Delete saved searches so later runs don't reuse them.
            if path.name == "raw" and not path.is_symlink() and ENV_KEEP_SEARCH not in os.environ:
                for search in path / "main", *path.glob("paired/" + "[0-9a-f]" * 64):
                    if not search.parent.is_symlink():
                        shutil.rmtree(search, ignore_errors=True)
        elif path == runner.experiment_config.msa_computation_settings.msa_output_directory and path not in _MADE:
            for name in SUBFOLDERS:
                if (inside := path / name).is_dir() and not inside.is_symlink():
                    call(runner, inside)
            with contextlib.suppress(OSError):
                path.rmdir()
        elif (
            not settings.structure_directory.absolute().is_relative_to(path.absolute())
            or path in _MADE
            or path == _defaults(settings).output_directory
        ):
            remove(runner, path)

    return call


def _renew(settings, default: Path) -> None:
    """Give this run its own folder in place of `default`, which a run deletes when it ends."""
    _MADE.add(own := Path(tempfile.mkdtemp(prefix=default.name + "-", dir=default.parent)))
    for name, path in list(settings):
        if isinstance(path, Path) and path.is_relative_to(default):
            setattr(settings, name, moved := own / path.relative_to(default))
            moved.mkdir(parents=True, exist_ok=True)


def apart(update):
    @functools.wraps(update)
    def call(runner, *args, **keywords):
        from openfold3.core.data.tools import colabfold_msa_server

        update(runner, *args, **keywords)
        config = runner.experiment_config
        uses, msas, templates = (
            config.experiment_settings,
            config.msa_computation_settings,
            config.template_preprocessor_settings,
        )
        # Like OpenFold3 0.5.1, skip renaming template chains if templates are off.
        server = vars(colabfold_msa_server)
        remap = server.setdefault("_stock_remap", server["remap_colabfold_template_chain_ids"])
        server["remap_colabfold_template_chain_ids"] = remap if uses.use_templates else lambda **_: {}
        if msas.msa_output_directory != _defaults(msas).msa_output_directory:
            _FOUND.update(filter(os.path.exists, map(Path(msas.msa_output_directory).joinpath, SUBFOLDERS)))
        # Don't create per-run folders in upstream's multi-GPU mode, where ranks must use the same paths.
        if (
            uses.use_msa_server
            and msas.cleanup_msa_dir
            and config.pl_trainer_args.devices == config.pl_trainer_args.num_nodes == 1
        ):
            if msas.msa_output_directory == _defaults(msas).msa_output_directory:
                _renew(msas, msas.msa_output_directory)
            if uses.use_templates and templates.structure_directory.parent == _defaults(templates).output_directory:
                _renew(templates, templates.structure_directory.parent)

    return call


def server_as_asked(update):
    @functools.wraps(update)
    def call(runner, *args, **keywords):
        import click

        uses, command = runner.experiment_config.experiment_settings, click.get_current_context(silent=True)
        by_yaml = uses.use_msa_server or "use_msa_server" not in uses.model_fields_set
        update(runner, *args, **keywords)
        if uses.use_msa_server and (source := command and command.get_parameter_source("use_msa_server")):
            who, uses.use_msa_server = (
                ("your runner yaml", by_yaml)
                if source.name == "DEFAULT"
                else ("--use-msa-server false", command.params["use_msa_server"] is not False)
            )
            if not uses.use_msa_server:
                print(
                    f"[openfold3-opt] WARNING the MSA server is disabled, as set by {who}, so chains without "
                    "an MSA are predicted without one. The original OpenFold3 0.4.1 would have sent your "
                    "sequences to the server anyway.",
                    file=sys.stderr,
                )

    return call


def giving_up(preprocess):
    @functools.wraps(preprocess)
    def call(preprocessor, input_data):
        from func_timeout import FunctionTimedOut

        try:
            preprocess(preprocessor, input_data)
        except FunctionTimedOut:
            print(
                "\n"
                "[openfold3-opt] WARNING skipping templates for the chain starting with "
                f"{input_data.query_seq_str[:20]}: fetching and reading them took more than 60 seconds.",
                file=sys.stderr,
            )

    return call


def install(tag: str) -> None:
    from opt_core import autoload

    autoload.patch_attr_at_import(
        RUNNER, "InferenceExperimentRunner._maybe_remove_dir", sparing, tag=tag, name="own_folders"
    )
    autoload.patch_attr_at_import(
        RUNNER,
        "InferenceExperimentRunner.update_config_with_cli_args",
        lambda update: apart(server_as_asked(update)),
        tag=tag,
        name="own_folders",
    )
    autoload.patch_attr_at_import(
        "openfold3.core.data.pipelines.preprocessing.template",
        "TemplatePreprocessor.preprocess_templates",
        giving_up,
        tag=tag,
        name="own_folders",
    )


def install_in_stock() -> None:
    """Patch the upstream classes directly, since mode `off` allows no import hook."""
    with contextlib.suppress(ModuleNotFoundError):
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner as Runner

        Runner._maybe_remove_dir = sparing(Runner._maybe_remove_dir)
        Runner.update_config_with_cli_args = apart(server_as_asked(Runner.update_config_with_cli_args))
        from openfold3.core.data.pipelines.preprocessing.template import TemplatePreprocessor

        TemplatePreprocessor.preprocess_templates = giving_up(TemplatePreprocessor.preprocess_templates)
