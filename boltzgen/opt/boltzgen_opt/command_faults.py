# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
"""Fixes and backups for repeated or resumed jobs."""

import contextlib
import os
import random
import shutil
import stat
import sys
import time
import zipfile
from pathlib import Path

from . import TAG, print_fresh
from .spec_faults import _wrap


@contextlib.contextmanager
def _no_setuid():
    """Stop shutil from copying the setuid and setgid bits, which would let others run a file as this user."""
    original, stat.S_IMODE = stat.S_IMODE, lambda mode: mode & 0o1777
    try:
        yield
    finally:
        stat.S_IMODE = original


@_no_setuid()
def save_results(run_dir, only=None, off: bool = False) -> None:
    """Back up existing designs that filtering or --reuse would destroy.

    `off` means that the steps run without the kit's fixes.
    """
    import yaml

    configs, now = {}, time.strftime("%Y%m%d-%H%M%S-") + os.urandom(4).hex()
    with contextlib.suppress(OSError, LookupError, TypeError, yaml.YAMLError):
        steps = yaml.safe_load(Path(run_dir, "steps.yaml").read_bytes())["steps"]
        configs = {
            step["name"]: {**yaml.safe_load(Path(run_dir, step["config_file"]).read_bytes())}
            for step in steps
            if not only or step["name"] in only
        }
    with contextlib.suppress(KeyError, FileNotFoundError):
        above = Path(str(configs["filtering"]["outdir"]))
        ranking, kept = above / "final_ranked_designs", above / f"previous-ranking-{now}"
        if ranking.is_symlink():
            ranking.rename(kept)
        else:
            shutil.copytree(ranking, kept, symlinks=True)
        print_fresh(
            f"[{TAG}] NOTE: filtering deletes everything in final_ranked_designs, so the existing directory was "
            f"saved as {kept}"
        )
    for name, config in configs.items():
        if not (config.get("output") and isinstance(data := config.get("data"), dict)):
            continue
        folder, cfg = Path(config["output"]), data.get("cfg", {})
        sequences = (
            off
            and name == "inverse_folding"
            and data.get("skip_existing")
            and cfg["multiplicity"] > 1
            and any(folder.glob("*.cif"))
        )
        single = (
            cfg.get("skip_existing")
            and cfg["multiplicity"] == config.get("diffusion_samples", 1) == 1
            and any(Path(folder, Path(spec).stem + ".cif").exists() for spec in cfg["yaml_path"])
        )
        if (sequences or single) and not folder.is_symlink():
            kept = shutil.copytree(
                folder,
                Path(run_dir, f"previous-{name}-{now}"),
                symlinks=True,
                ignore=lambda at, names: [n for n in names if "." not in n],
            )
            lost = "a design if only one is requested" if single else "finished sequences in off mode"
            print_fresh(
                f"[{TAG}] WARNING: despite --reuse, BoltzGen overwrites {lost}, so earlier scores may no longer "
                "match. To avoid this, use a new output directory. The existing files, other than links, were copied "
                f"to {kept}"
            )
        # Without fold_out_npz, --reuse refolds every design.
        skips = cfg.get("skip_existing") or data.get("skip_existing") and (folder / "fold_out_npz").exists()
        if sequences or single or not skips:
            # Give this run its own copies of the files from `boltzgen merge`.
            for file in [f for f in folder.rglob("*.*") if f.suffix in (".cif", ".npz") and f.lstat().st_nlink > 1]:
                os.replace(shutil.copy2(file, f"{file}.{now}.part", follow_symlinks=False), file)


def _execute(inner, args, *more, **kwargs):
    save_results(args.output, getattr(args, "steps", None))
    return inner(args, *more, **kwargs)


def _reseed(kept: int) -> None:
    """Reseed torch so that --reuse does not regenerate the existing results."""
    import torch

    torch.manual_seed(random.Random(f"{torch.initial_seed()} {kept}").randrange(2**32))
    if "PL_GLOBAL_SEED" in os.environ:  # With several GPUs, Lightning reseeds from this variable.
        os.environ["PL_GLOBAL_SEED"] = str(torch.initial_seed())


def _further_designs(inner, self, cfg, *args, **kwargs):
    inner(self, cfg, *args, **kwargs)
    # A single-design run writes an unnumbered file, which `skip_offset` does not count.
    if cfg.skip_existing and (
        cfg.skip_offset
        or cfg.multiplicity * cfg.diffusion_samples > 1
        and cfg.output_dir
        and any(Path(cfg.output_dir).glob("*.cif"))
    ):
        _reseed(cfg.skip_offset * getattr(cfg, "diffusion_samples", 1))
        # With no workers, this process samples design lengths and scaffolds, so reseed it. Debug mode turns
        # the workers off later, so also do this in every pipeline step.
        if getattr(self, "num_workers", 1) == 0 or "BOLTZGEN_PIPELINE_STEP" in os.environ:
            import numpy as np
            import torch

            random.seed(torch.initial_seed())
            np.random.seed(torch.initial_seed())


def _missing_sequences(inner, self, *args, **kwargs):
    """Under --reuse, predict only sequences whose outputs are missing."""
    inner(self, *args, **kwargs)
    if self.skip_existing and self.skip_existing_kind == "inverse_fold" and (each := self.cfg.multiplicity) > 1:
        import torch

        # Match the dataset's index order, which Subset relies on.
        names = [
            f"{design.stem}_{k:0{len(str(each - 1))}d}"
            for k in range(each)
            for design in self.predict_set.generated_paths
        ]
        missing = [
            at
            for at, name in enumerate(names)
            if not ((self.output_dir / f"{name}.cif").exists() and zipfile.is_zipfile(self.output_dir / f"{name}.npz"))
        ]
        if kept := len(names) - len(missing):
            self.predict_set = torch.utils.data.Subset(self.predict_set, missing)
            _reseed(kept)
            print_fresh(
                f"[{TAG}] UPSTREAM-FIX reuse applied: kept {kept} existing sequence(s) that the original BoltzGen "
                "would overwrite despite --reuse"
            )


def install() -> None:
    from boltzgen.task.predict.data_from_generated import FromGeneratedDataModule
    from boltzgen.task.predict.data_from_yaml import FromYamlDataModule

    _wrap(FromGeneratedDataModule, "init_dataset", _missing_sequences)
    _wrap(FromYamlDataModule, "__init__", _further_designs)
    if sys.argv and Path(sys.argv[0]).name == "boltzgen":
        from boltzgen.cli import boltzgen as commands

        _wrap(commands, "execute_command", _execute)
