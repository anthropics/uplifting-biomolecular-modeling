# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Rename half-written results so that upstream's --reuse does not skip them."""

import collections
import contextlib
import time
import zipfile
from pathlib import Path

from . import TAG, print_fresh, upstream_edited
from .spec_faults import _wrap

NEWEST = 2000
WRITING = ".writing"
FEW = 8  # If more files or batches than this are missing, assume they were deleted on purpose.
# Each pair is (a result's files in write order, files that later steps make from them).
DESIGN = ("{}.cif", "{}.npz"), ("fold_out_npz/*.npz", "../*_inverse_folded/*.cif")
SEQUENCE, ANALYSED = (DESIGN[0], DESIGN[1][:1]), ("metrics_tmp/metrics_*.npz",)
ANALYSIS = [((form,), ()) for form in ("metrics_tmp/{}.npz", "des_pdbs/{}.cif", "des_refold_pdbs/{}.cif")]
BY_STEP = {
    # The analysis step is not patched, so its outputs are checked here too.
    "folded": [(("fold_out_npz/{}.npz", "refold_cif/{}.cif"), ANALYSED), *ANALYSIS],
    "design_folded": [(("fold_out_design_npz/{}.npz", "refold_design_cif/{}.cif"), ANALYSED)],
    "affinity": [(("affinity_out_npz/{}.npz",), ANALYSED)],
}


def _results(folder: Path, form: str) -> list:
    return [file for file in folder.glob(form.format("*")) if not file.stem.endswith(("_native", "_gen"))]


def _cut(files: list):
    """Yield files that are empty or look truncated.

    Upstream writes each structure in one write(), so killing the process truncates it at a page boundary.
    """
    stats = {}
    for file in files:
        with contextlib.suppress(OSError):  # Another process may have just renamed it.
            stats[file] = file.stat()
    for k, file in enumerate(sorted(stats, key=lambda file: -stats[file].st_mtime)):
        if stats[file].st_size % 4096 == 0 or file.suffix == ".npz" and k < NEWEST:
            with contextlib.suppress(OSError), open(file, "rb") as opened:
                if not (zipfile.is_zipfile(opened) if file.suffix == ".npz" else opened.read().endswith(b"\n")):
                    yield file


def set_aside(folder: Path, forms: tuple, later: tuple) -> None:
    """Rename half-written results unless a later step has used them."""
    found = [_results(folder, form) for form in forms]
    used = {
        name
        for pattern in later
        for file in folder.glob(pattern)
        for name in (file.stem, file.stem.removeprefix("metrics_"), file.stem.rpartition("_")[0])
    }
    broken = {file.stem for file in _cut([file for files in found for file in files if file.stem not in used])}
    if len(lacking := {file.stem for file in found[0]} - {file.stem for file in found[-1]} - used - broken) <= FEW:
        broken |= lacking
    for file in (folder / form.format(name) for name in broken for form in forms):
        with contextlib.suppress(FileNotFoundError):
            file.replace(f"{file}.{int(time.time())}.unfinished")
    if broken:
        print_fresh(
            f"[{TAG}] NOTE: an earlier run left {len(broken)} result(s) partially written, such as "
            f"{folder / forms[0].format(min(broken))}. They were renamed to *.unfinished and are treated as missing"
        )


def _reuses(settings) -> bool:
    """Return whether --reuse is on and upstream's data modules and writer are unedited.

    Edited code may write other files.
    """
    return getattr(settings, "skip_existing", False) and not any(
        upstream_edited(f"task/predict/{name}.py") for name in ("data_from_generated", "data_from_yaml", "writer")
    )


def _from_specs(inner, self, *args, **keywords):
    if not _reuses(cfg := args[0] if args else keywords.get("cfg")) or cfg.output_dir is None:
        return inner(self, *args, **keywords)
    set_aside(folder := Path(cfg.output_dir), *DESIGN)
    inner(self, *args, **keywords)
    made = collections.Counter(file.stem.rpartition("_")[0] for file in _results(folder, "{}.cif"))
    fewest = min(
        made[Path(spec).stem] for spec in ([cfg.yaml_path] if isinstance(cfg.yaml_path, str) else cfg.yaml_path)
    )
    missing = min(cfg.skip_offset, cfg.multiplicity) * cfg.diffusion_samples - fewest
    most = max(FEW, cfg.multiplicity // 20)  # Long multi-GPU runs leave more gaps.
    marks = list(folder.glob(WRITING + ".*"))
    if 0 < (more := -(-missing // cfg.diffusion_samples)) <= most and (marks or cfg.skip_offset != cfg.multiplicity):
        print_fresh(f"[{TAG}] NOTE: adding {more} batch(es) to make up for designs that are missing from {folder}")
        cfg.multiplicity = max(cfg.multiplicity, cfg.skip_offset) + more
        inner(self, *args, **keywords)
    elif missing > 0:
        print_fresh(
            f"[{TAG}] WARNING: --reuse only continues after the last batch in {folder}, so {missing} design(s) of a "
            "spec will remain missing. To generate them, run in a new directory with a different seed and combine "
            "the results with 'boltzgen merge'"
        )
    else:
        for mark in marks:
            with contextlib.suppress(OSError):
                mark.unlink()


def set_mark(folder, trainer, writing: bool) -> None:
    """Create or remove this GPU's marker file, which tells --reuse that missing designs were lost, not deleted."""
    mark = Path(folder, f"{WRITING}.{getattr(trainer, 'global_rank', 0)}")
    with contextlib.suppress(OSError):
        mark.open("x").close() if writing else mark.unlink()


def _from_designs(inner, self, *args, **keywords):
    kind = _reuses(self) and self.skip_existing_kind
    if kind == "inverse_fold" and self.output_dir:
        set_aside(self.output_dir, *SEQUENCE)
    for result in BY_STEP.get(kind, ()):
        set_aside(Path(args[0] if args else keywords["design_dir"]), *result)
    return inner(self, *args, **keywords)


def install() -> None:
    from boltzgen.task.predict import data_from_generated, data_from_yaml

    for owner, name, around in (
        (data_from_yaml.FromYamlDataModule, "__init__", _from_specs),
        (data_from_generated.FromGeneratedDataModule, "init_dataset", _from_designs),
    ):
        if name in vars(owner):
            _wrap(owner, name, around)
