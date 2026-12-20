# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Wrap upstream's input handling with extra checks."""

import atexit
import contextlib
import functools
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import TAG, guard, stack
from .host import _ALONE, _FAILED, _rebind

_NAMED = {}
_CONVERTED = {}


@functools.cache
def _job_folder(out_dir) -> Path:
    (folder := Path(out_dir, ".job_" + os.urandom(4).hex()).absolute()).mkdir()
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _read_input(stock, input_path, out_dir=None):
    _NAMED.clear()
    if _ALONE:  # Reset saved tasks, since a script may run the command several times.
        _ALONE.update(tasks=[]), _job_folder.cache_clear()
    return stock(input_path, out_dir)


def _map_paths(value, folder, change):
    """Return `value` with `change` applied to any path in `folder`."""
    if isinstance(value, dict):
        return {key: _map_paths(item, folder, change) for key, item in value.items()}
    return str(change(Path(value))) if isinstance(value, str) and Path(value).parent == Path(folder) else value


def _apart(stock, input_dict, out_dir):
    """Prepare a task in a subfolder, since jobs in a job array may use the same file names in `out_dir`."""
    with tempfile.TemporaryDirectory(prefix=".", dir=out_dir) as folder:
        result = stock(input_dict, folder)
        own = _map_paths(input_dict, folder, lambda path: shutil.copyfile(path, _job_folder(out_dir) / path.name))
        for name in os.listdir(folder):
            if (file := Path(out_dir, name)).exists() and not os.access(file, os.W_OK):
                raise PermissionError(f"{file} is read-only")
            os.replace(Path(folder, name), file)
    _ALONE["tasks"].append(json.dumps(own))
    input_dict.update(_map_paths(input_dict, folder, lambda path: Path(out_dir, path.name)))
    return result


def _convert(stock, input_dict, out_dir=None):
    """Store different targets that share a name in separate folders, except in `exact` mode."""
    _CONVERTED.clear()  # Avoid a duplicate warning from `_warn_of_one_name`.
    source = Path(input_dict.get("condition", {}).get("structure_file", ""))
    content = source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest()
    if content and out_dir and _NAMED.setdefault((out_dir, source.stem), content) != content:
        if stack.status().get("mode") == "exact":
            print(
                f"[{TAG}] WARNING: {source} and another target are both named '{source.stem}'. In exact and off "
                "modes, tasks that use this name can get the wrong one. Rename them or use fast or big mode.",
                file=sys.stderr,
                flush=True,
            )
        else:
            os.makedirs(out_dir := os.path.join(out_dir, "target_" + content[:12]), exist_ok=True)
            print(
                f"[{TAG}] NOTE {source} gets its own folder, {out_dir}, because another target has the same name",
                file=sys.stderr,
                flush=True,
            )
    return _apart(stock, input_dict, out_dir) if _ALONE and out_dir else stock(input_dict, out_dir)


def _warn_of_one_name(stock, *args, **kwargs):
    """Warn when a target replaces a different one with the same name.

    Wrap the parser rather than the converter, since user code may already have imported the converter.
    """
    caller = sys._getframe(2)
    if (caller.f_globals.get("__name__"), caller.f_code.co_name) == (
        "pxdesign.utils.infer",
        "convert_to_bioassembly_dict",
    ):
        source = Path(caller.f_locals["str_file"])
        stored = Path(caller.f_locals["out_dir"]).resolve() / source.stem
        if source.is_file() and _CONVERTED.setdefault(stored, mark := hash(source.read_bytes())) != mark:
            print(
                f"[{TAG}] WARNING: {source} replaces a different target with the same name. Tasks that use this name "
                "get the new one. If this is not intended, rename one of the targets.",
                file=sys.stderr,
                flush=True,
            )
    return stock(*args, **kwargs)


def _predict(stock, *args, **kwargs):
    _CONVERTED.clear()  # The user's code may replace its target after a prediction.
    return stock(*args, **kwargs)


def _note_failure(stock, msg, *args, stacklevel=1, **kwargs):
    """Record failed tasks, since upstream's runner only logs them with a traceback."""
    if isinstance(msg, str) and "Traceback (most recent call last)" in msg:
        _FAILED.append(msg.splitlines()[0].rstrip(":"))
    return stock(msg, *args, stacklevel=stacklevel + 2, **kwargs)


def _own_tasks(stock, dataset, *args, **kwargs):
    """Use this job's own tasks, so that a job array can share an output folder."""
    if not _ALONE.get("tasks"):
        return stock(dataset, *args, **kwargs)
    with contextlib.suppress(ValueError):  # Another job may be writing the task list.
        stock(dataset, *args, **kwargs)
    dataset.inputs = [*map(json.loads, _ALONE["tasks"])]


def _name_binder(stock, dataset, atom_array, task):
    """Skip upstream's `change_fake_sequence_to_mask` outside `exact`.

    With over 26 chains, it can mark target residues as binder.
    """
    if stack.status().get("mode") != "exact":
        return atom_array
    before, atom_array = atom_array.res_name.copy(), stock(dataset, atom_array, task)
    if wrong := ", ".join(sorted(set(atom_array.chain_id[atom_array.res_name != before]))):
        print(
            f"[{TAG}] WARNING: {task['name']} has more than 26 chains, so the original PXDesign treats "
            f"residues of target chain {wrong} as part of the binder. Exact mode does the same. Use fast "
            "or big mode to avoid this.",
            file=sys.stderr,
            flush=True,
        )
    return atom_array


CHECKS = {"process_input_file": _read_input, "convert_to_bioassembly_dict": _convert}


def _wrap(module) -> None:
    for name in CHECKS.keys() & dir(module):
        setattr(module, name, functools.partial(CHECKS[name], getattr(module, name)))


def install(runner) -> None:
    """Install the input checks on upstream's inference and pipeline runners.

    The pipeline module may not be imported yet, so wrap it when `DesignPipeline` is defined.
    """

    def subclassed(made, **more):
        super(runner, made).__init_subclass__(**more)
        if made.__name__ == "DesignPipeline":
            _wrap(sys.modules.get(made.__module__))

    _rebind(logging.getLogger(stack.RUNNER_MODULE), "info", "failures", _note_failure)
    if parser := getattr(sys.modules.get("pxdesign.utils.infer"), "DistillationMMCIFParser", None):
        _rebind(parser, "get_structure_dict", "names", _warn_of_one_name), _rebind(runner, "predict", "names", _predict)
    for command in "inference", "pipeline":
        _wrap(sys.modules.get("pxdesign.runner." + command))
    runner.__init_subclass__ = classmethod(subclassed)
    if data := sys.modules.get("pxdesign.data.infer_data_pipeline"):
        for name, new in ("__init__", _own_tasks), ("change_fake_sequence_to_mask", _name_binder):
            # Keep a method that the user's own code has already replaced.
            if not guard.wrapped(getattr(data.InferenceDataset, name)):
                _rebind(data.InferenceDataset, name, "inputs", new)
