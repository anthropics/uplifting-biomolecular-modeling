# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Rerun batches that a killed job left partly written, without overwriting finished designs.

Upstream skips any batch with an output file, so a batch gets a hidden marker file until it is complete.
"""

import contextlib
import functools
import gzip
import json
import os
import sys
import threading
import zlib
from pathlib import Path
from unittest.mock import patch

from ._emit import emit
from .report import PREFIX

_LOCK = threading.RLock()  # Serialize `_run_multi` calls, since the kit's caches are process-wide.


def install(engine_class) -> None:
    _follow(sys.modules.get("atomworks.io.transforms.atom_array"), "keep_last_residue", _insertion_codes)
    _follow(sys.modules.get("rfd3.inference.input_parsing"), "inference_load_", _chain_copies)
    _follow(engine_class, "__init__", _other_weights)
    _follow(engine_class, "initialize", _edited_code)
    _follow(engine_class, "initialize", _lock_network)
    _lock(engine_class, "initialize")
    _follow(engine_class, "_multiply_specifications", drop_finished)
    _follow(engine_class, "_multiply_specifications", add_to)
    _follow(engine_class, "_multiply_specifications", _repeated_seed)
    _follow(engine_class, "_multiply_specifications", _short_batches)
    if upstream := getattr(engine_class, "_run_multi", None):

        @functools.wraps(upstream)
        def run_multi(engine, *args, **kwargs):
            with _LOCK, marking(engine) if engine.out_dir else contextlib.nullcontext():
                return upstream(engine, *args, **kwargs)

        engine_class._run_multi = run_multi


def _follow(owner, name: str, check) -> None:
    if upstream := getattr(owner, name, None):

        @functools.wraps(upstream)
        def followed(*args, **kwargs):
            result = upstream(*args, **kwargs)
            with contextlib.suppress(Exception):  # A failed check must not break the wrapped call.
                check(result, *args, **kwargs)
            return result

        setattr(owner, name, followed)


@functools.cache
def _lock(owner, name: str, lock=_LOCK) -> None:
    if upstream := getattr(owner, name, None):

        @functools.wraps(upstream)
        def locked(*args, **kwargs):
            with lock:
                return upstream(*args, **kwargs)

        setattr(owner, name, locked)


def _lock_network(*_, **__) -> None:
    _lock(sys.modules["rfd3.model.RFD3"].RFD3, "forward")
    turn = sys.modules["rfd3.model.cudagraph_sampler"].TURN
    _lock(sys.modules["rfd3.model.layers.encoders"].TokenInitializer, "forward", turn)


def drop_finished(to_do, engine, *_, **__) -> None:
    """Skip finished batches."""
    if engine.skip_existing and engine.out_dir:
        if found := to_do.keys() & {
            name.rpartition("_model_")[0] for name in os.listdir(engine.out_dir) if name.endswith((".cif", ".cif.gz"))
        }:
            for batch in found:
                del to_do[batch]
            emit(
                f"{PREFIX} NOTE: skipping {len(found)} batches that are already in out_dir. To overwrite them, "
                "pass skip_existing=false."
            )


def _mark(batch: str, state: str = "unfinished") -> str:
    return f".batch-{batch}.{state}"


def _unmark(engine, batches) -> None:
    for mark in [_mark(batch, state) for batch in batches for state in ("unfinished", "written")]:
        with contextlib.suppress(OSError):
            Path(engine.out_dir, mark).unlink()


def _cut_short(file: Path) -> bool:
    try:
        return not (gzip.decompress(file.read_bytes()) if file.suffix == ".gz" else file.stat().st_size)
    except (EOFError, OSError, zlib.error) as error:
        return isinstance(error, EOFError)


def _missing(engine, batch: str) -> set:
    files = [
        name
        for name in os.listdir(engine.out_dir)
        if name.startswith(f"{batch}_model_") and not _cut_short(Path(engine.out_dir, name))
    ]
    designs = (f"{batch}_model_{k}" for k in range(engine.transform_overrides["diffusion_batch_size"]))
    return {design for design in designs if not any(name.startswith(f"{design}.") for name in files)}


@contextlib.contextmanager
def marking(engine):
    upstream, marked, added = engine._model_forward, [], getattr(engine, "_added", ())

    def forward(example):
        for batch in marked:  # This is written by now, though a power failure could still cut its files short.
            with contextlib.suppress(OSError):
                Path(engine.out_dir, _mark(batch)).replace(Path(engine.out_dir, _mark(batch, "written")))
        batch, outputs = example["example_id"], upstream(example)
        marked.append(batch)
        with contextlib.suppress(OSError):
            Path(engine.out_dir, _mark(batch)).touch()
        _unmark(engine, marked[:-1])
        del marked[:-1]
        if batch not in added:
            return outputs
        # Recheck missing designs, since the earlier job may still be running.
        if missing := _missing(engine, batch):
            emit(
                f"{PREFIX} NOTE: an earlier run stopped while writing {batch}. Adding {len(missing)} missing design(s)."
            )
        return [output for output in outputs if output.example_id in missing]

    try:
        with patch.object(engine, "_model_forward", forward):
            yield
    except BaseException:
        with contextlib.suppress(Exception):
            _unmark(engine, [batch for batch in marked if not _missing(engine, batch)])
        raise
    _unmark(engine, marked)


def add_to(to_do, engine, inputs, n_batches=None) -> None:
    engine._added = set()
    batches = (
        {f"{entry}_{k}": spec for entry, spec in inputs.items() for k in range(n_batches)}
        if n_batches is not None
        else inputs
    )
    if len(to_do) < len(batches):
        files = set(os.listdir(engine.out_dir))
        for batch in [name for name in batches if name not in to_do and {_mark(name), _mark(name, "written")} & files]:
            own = (Path(engine.out_dir, name) for name in files if name.startswith(f"{batch}_model_"))
            if (_mark(batch) in files or any(map(_cut_short, own))) and _missing(engine, batch):
                engine._added.add(batch)
                to_do[batch] = batches[batch]
            else:
                _unmark(engine, [batch])


def _repeated_seed(to_do, engine, inputs, n_batches=None) -> None:
    if engine.seed is None or not to_do or hasattr(engine, "_has_drawn"):
        return
    engine._has_drawn = True
    if (n_batches or 1) == 1:
        return
    devices, nodes = (engine.overrides["trainer"][key] for key in ("devices_per_node", "num_nodes"))
    if nodes > 1 or (len(devices) if isinstance(devices, list) else devices) != 1:
        _warn(
            f"every GPU starts from seed={engine.seed}, so the GPUs can repeat each other's designs. Remove seed=, "
            "or start a separate run on each GPU with its own seed and out_dir."
        )
    for entry in inputs:
        batches = [f"{entry}_{k}" for k in range(n_batches)]
        begun = [name for name in batches if name not in to_do or name in getattr(engine, "_added", ())]
        if begun and any(name in to_do for name in batches):
            seeds = {seed for name in begun for seed in _seed_of(engine.out_dir, name)}
            if engine.seed in seeds or not seeds:
                _warn(
                    f"this run continues an earlier one. If that run also used seed={engine.seed}, this one can "
                    "repeat its designs under new names. Use a different seed."
                )


def _seed_of(out_dir, batch: str) -> list:
    try:
        return [json.loads(Path(out_dir, f"{batch}_model_0.json").read_text())["seed"]]
    except (KeyError, OSError, ValueError):
        return []


def _short_batches(to_do, engine, inputs, n_batches=None) -> None:
    batches = [f"{entry}_{k}" for entry in inputs for k in range(n_batches)] if n_batches is not None else inputs
    if skipped := [name for name in batches if name not in to_do]:
        designs, size = (
            {file.rpartition(".cif")[0] for file in os.listdir(engine.out_dir)},
            engine.transform_overrides["diffusion_batch_size"],
        )
        if short := [name for name in skipped if any(f"{name}_model_{k}" not in designs for k in range(size))]:
            _warn(
                f"these batches have fewer than {size} designs, but will be skipped because they already have output "
                f"files: {' '.join(short[:10])}{' ...' * (len(short) > 10)}. If a run was interrupted, move their "
                "files elsewhere and run again with a new seed or no seed."
            )


def _edited_code(_, engine, *__, **___) -> None:
    from . import census, edits, stack

    if not stack.status()["active"]:
        return
    net = census.locate_net(engine)
    found = edits.reached(edits.entry_points(net))
    if found or edits._AS_ENABLED:
        edits.bypass_kernels(net.diffusion_module)
    if found:
        _warn(
            f"RFdiffusion3's code has been edited or replaced ({', '.join(found)}). The kit's kernels and CUDA graph "
            "can skip such changes. To be sure that they apply, stay in this environment and run without the kit: "
            "unset RFDIFFUSION3_OPT, and use plain 'rfd3 design' or a script that doesn't call enable()."
        )
    sampler = net.inference_sampler.graph_sampler
    if found or getattr(sampler, "edited", False):
        sampler.entry, sampler.edited = None, bool(found)  # The kept graph may hold other code or values.


def _other_weights(_, engine, *, ckpt_path, **settings) -> None:
    if (
        ckpt_path == "rfd3"
        and (named := os.environ.get("RFD3_CKPT"))
        and os.path.realpath(named) != os.path.realpath(engine.ckpt_path)
    ):
        _warn(
            f"loading {engine.ckpt_path} instead of RFD3_CKPT ({named}). To use that file without "
            "run.sh, pass it as ckpt_path."
        )


def _insertion_codes(kept, atom_array) -> None:
    if (atom_array.ins_code != "").any():
        before, after = (set(zip(atoms.chain_id, atoms.res_id, atoms.ins_code)) for atoms in (atom_array, kept))
        if dropped := [f"{chain}{number}{code}" for chain, number, code in sorted(before - after)]:
            _warn(
                f"an input structure has insertion codes, and RFdiffusion3 dropped {len(dropped)} of its residues "
                f"({' '.join(dropped[:10])}{' ...' * (len(dropped) > 10)}). To keep them, give every residue its own "
                "number, and update the residue numbers in your design specification."
            )


def _chain_copies(loaded, file, **_) -> None:
    atoms = loaded["atom_array"]
    copies = set(zip(atoms.chain_id[atoms.is_polymer].tolist(), atoms.transformation_id[atoms.is_polymer].tolist()))
    if len(copies) > len(dict(copies)):
        _warn(
            f"the assembly in {file} has several copies of a chain, which RFdiffusion3 treats as one chain. Partial "
            "diffusion may join them end to end, and a contig that uses that chain will fail. Save the structure "
            "with a separate chain ID for each copy that you want."
        )


@functools.cache
def _warn(text: str) -> None:
    emit(f"{PREFIX} WARNING: {text}")
