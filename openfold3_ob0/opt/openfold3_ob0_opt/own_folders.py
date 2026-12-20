# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Manage a run's template folders."""

import contextlib
import copy
import functools
import os
import sys
import tempfile
import zipfile
from pathlib import Path

RUNNER = "openfold3.entry_points.experiment_runner"
_MADE = set()
_SPARED = set()  # Structure folders that upstream would delete after the run, along with their caches.
RECORDS = ("_MADE",)  # A restart hands these over.


def default_folder() -> Path:
    """Return the default template folder. If a run gets its own instead, that is made beside it."""
    from openfold3.core.data.pipelines.preprocessing.template import TemplatePreprocessorSettings

    return TemplatePreprocessorSettings().output_directory


def sparing(remove):
    @functools.wraps(remove)
    def call(runner, path):
        # Upstream treats every tensor-parallel process as rank 0, so check the real rank.
        if os.environ.get("OF3TP_RANK", "0") != "0":
            return
        settings = runner.experiment_config.template_preprocessor_settings
        if (
            path != settings.structure_directory.parent
            or path in _MADE
            or path == settings.cache_directory.parent == default_folder()
        ):
            remove(runner, path)
        elif settings.cache_directory in _MADE:
            remove(runner, settings.cache_directory)
            if settings.structure_array_directory or settings.precache_directory:
                print(
                    f"[openfold3_ob0-opt] WARNING unlike the original OpenFold3, the kit keeps {path.resolve()}. After "
                    "changing a structure, delete its files in structure_array_directory and precache_directory.",
                    file=sys.stderr,
                )
        elif settings.cache_directory.is_relative_to(path):
            print(
                "[openfold3_ob0-opt] WARNING unlike the original OpenFold3, the kit does not delete "
                f"{path.resolve()}, so later runs can reuse its cached templates. After changing a template "
                f"filter, delete the .npz files under {settings.cache_directory.resolve()}. After changing a "
                "structure, empty cache_directory and delete that structure's files in "
                "structure_array_directory and precache_directory.",
                file=sys.stderr,
            )

    return call


def _renew(settings, default: Path) -> None:
    """Give this run its own folder in place of `default`, which a run deletes when it ends."""
    _MADE.add(own := Path(tempfile.mkdtemp(prefix=default.name + "-", dir=default.parent)))
    for name, path in list(settings):
        if isinstance(path, Path) and path.is_relative_to(default):
            setattr(settings, name, moved := own / path.relative_to(default))
            moved.mkdir(parents=True, exist_ok=True)


def _sources(self, entry: zipfile.ZipFile) -> bytes:
    """Return the sizes and dates of the structure files that a cache entry refers to, or nothing if any is missing."""
    with contextlib.suppress(OSError):
        files = [self.structure_directory / f"{hit.rpartition('_')[0]}.cif" for hit in entry.namelist()]
        return repr([(found.st_size, int(found.st_mtime)) for found in map(os.stat, files)]).encode()
    return b""


def _stale(self, entry: Path) -> bool:
    """Return whether the kit made `entry` from structures that have since changed. A user's own entry has no record."""
    with zipfile.ZipFile(entry) as file:
        return bool(file.comment) and _sources(self, file) not in (b"", file.comment)


def _build(preprocess, self, given, entry: Path, **changes) -> None:
    """Make a chain's cache entry so that another run sharing the cache never sees it half written."""
    with tempfile.TemporaryDirectory(dir=self.cache_directory) as new:
        vars(apart := copy.copy(self)).update(changes, cache_directory=Path(new))
        preprocess(apart, given)
        if (made := Path(new, entry.name)).exists():  # A chain without usable templates gets no entry.
            with zipfile.ZipFile(made, "a") as file:
                file.comment = _sources(self, file)
            made.replace(entry)


def whole_downloads(fetch):
    """Download structures so that another run never sees one half written."""

    @functools.wraps(fetch)
    def call(*args, target_path, **keywords):
        kept = Path(target_path, f"{keywords.get('pdb_ids')}.cif").exists()  # `fetch` keeps an existing file.
        if kept or not os.access(target_path, os.W_OK):
            return fetch(*args, target_path=target_path, **keywords)
        with tempfile.TemporaryDirectory(dir=target_path) as new:
            fetch(*args, target_path=new, **keywords)
            for name in os.listdir(new):
                Path(new, name).replace(Path(target_path, name))

    return call


def with_structures(preprocess):
    """Refetch cached templates' missing structures, unless the user chose their folder."""

    @functools.wraps(preprocess)
    def call(self, given):
        if not (entry := self.cache_directory / f"{given.cache_key}.npz").exists():
            if os.access(self.cache_directory, os.W_OK):
                _build(preprocess, self, given, entry)
        elif self.structure_directory in _SPARED and _stale(self, entry):
            try:
                _build(preprocess, self, given, entry, precache_directory=None, create_precache=False)
            except Exception as error:  # noqa: BLE001
                self.processed_cache_keys.pop(given.cache_key, None)
                print(
                    f"[openfold3_ob0-opt] WARNING using {entry} although its structures changed, since it can't be "
                    f"rebuilt: {error}",
                    file=sys.stderr,
                )
        preprocess(self, given)  # This does nothing after a successful `_build`.
        folder, suffix = (
            (self.structure_array_directory, "")
            if self.structure_array_directory
            else (self.structure_directory, ".cif")
        )
        entries = [hit.rpartition("_")[0] for hit in self.template_ids_by_cache_key.get(given.cache_key, ())]
        if not all((folder / (entry + suffix)).exists() for entry in entries) and folder.is_relative_to(
            default_folder().parent
        ):
            with tempfile.TemporaryDirectory() as empty:
                vars(again := copy.copy(self)).update(
                    cache_directory=Path(empty),
                    precache_directory=None,
                    create_precache=False,
                    processed_cache_keys={},
                    template_ids_by_cache_key={},
                )
                preprocess(again, given)

    return call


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
        # A rebuilt entry wouldn't match arrays that were made from the old structure.
        from_cifs = templates.structure_file_format == "cif" and not templates.structure_array_directory
        if uses.use_msa_server and msas.cleanup_msa_dir and from_cifs:
            if templates.cache_directory.is_relative_to(templates.structure_directory.parent):
                _SPARED.add(templates.structure_directory)
        # Lightning ranks must share template folders, so only single-device runs get their own.
        if (
            uses.use_msa_server
            and msas.cleanup_msa_dir
            and config.pl_trainer_args.devices == config.pl_trainer_args.num_nodes == 1
        ):
            if uses.use_templates and templates.structure_directory.parent == templates.cache_directory.parent == (
                default := default_folder()
            ):
                _renew(templates, default)
            elif (
                uses.use_templates
                and templates.cache_directory.is_relative_to(templates.structure_directory.parent)
                and not any(templates.cache_directory.glob("*"))
            ):
                templates.cache_directory = Path(tempfile.mkdtemp(prefix="template_cache-"))
                _MADE.add(templates.cache_directory)

    return call


def install(tag: str) -> None:
    from opt_core import autoload

    autoload.patch_attr_at_import(
        RUNNER, "InferenceExperimentRunner._maybe_remove_dir", sparing, tag=tag, name="own_folders"
    )
    autoload.patch_attr_at_import(
        RUNNER, "InferenceExperimentRunner.update_config_with_cli_args", apart, tag=tag, name="own_folders"
    )
    autoload.patch_attr_at_import(
        "openfold3.core.data.pipelines.preprocessing.template",
        "TemplatePreprocessor._preprocess_templates_for_query",
        with_structures,
        tag=tag,
        name="own_folders",
    )
    autoload.patch_attr_at_import(
        "openfold3.core.data.pipelines.preprocessing.template", "fetch", whole_downloads, tag=tag, name="own_folders"
    )


def install_in_stock() -> None:
    """Apply the patches directly, since mode `off` allows no import hook."""
    with contextlib.suppress(ModuleNotFoundError):
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner as Runner

        Runner._maybe_remove_dir = sparing(Runner._maybe_remove_dir)
        Runner.update_config_with_cli_args = apart(Runner.update_config_with_cli_args)
        from openfold3.core.data.pipelines.preprocessing.template import TemplatePreprocessor

        TemplatePreprocessor._preprocess_templates_for_query = with_structures(
            TemplatePreprocessor._preprocess_templates_for_query
        )
        module = sys.modules[TemplatePreprocessor.__module__]
        module.fetch = whole_downloads(module.fetch)
