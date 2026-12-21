"""Keep every diffusion sample's files and the MSA plot, in upstream's layout.

The MSA and template folders that upstream downloaded are kept too.
"""

from __future__ import annotations

import os
import shutil
from typing import List


UPSTREAM_SIDE_FILES = ("msa_depth.pdf",)


def upstream_names(k: int) -> List[str]:
    return [f"pred.model_idx_{k}.cif", f"scores.model_idx_{k}.npz"]


def n_samples(cand) -> int:
    return int(cand.pae.shape[0])


def keep_extra_samples(cand, od, sd) -> List[str]:
    """Copy files for all samples but the first from `od` to `sd`, in upstream's layout."""
    kept = []
    for cif in list(cand.cif_paths)[1:]:
        src_dir = os.path.dirname(str(cif))
        sub = os.path.relpath(src_dir, str(od))
        k = int(os.path.basename(str(cif))[len("pred.model_idx_") : -len(".cif")])
        dst_dir = os.path.normpath(os.path.join(str(sd), sub))
        os.makedirs(dst_dir, exist_ok=True)
        for name in upstream_names(k):
            src = os.path.join(src_dir, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(dst_dir, name))
                kept.append(name if sub == "." else f"{sub}/{name}")
    return kept


def _copy_folder(src: str, dst: str) -> None:
    """Copy a folder with shutil.copyfile, like the other outputs."""
    os.makedirs(dst, exist_ok=True)
    for entry in list(os.scandir(src)):
        copy = _copy_folder if entry.is_dir() else shutil.copyfile
        copy(entry.path, os.path.join(dst, entry.name))


def keep_side_files(cand, od, sd) -> List[str]:
    """Copy MSA coverage plots and downloaded MSAs and templates from `od` to `sd`."""
    kept = [name for name in ("msas", "templates") if os.path.isdir(os.path.join(od, name))]
    for name in kept:
        _copy_folder(os.path.join(od, name), os.path.join(sd, name))
    dirs = []
    for cif in list(cand.cif_paths):
        d = os.path.dirname(str(cif))
        if d not in dirs:
            dirs.append(d)
    for src_dir in dirs:
        sub = os.path.relpath(src_dir, str(od))
        for name in UPSTREAM_SIDE_FILES:
            src = os.path.join(src_dir, name)
            if os.path.isfile(src):
                dst_dir = os.path.normpath(os.path.join(str(sd), sub))
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copyfile(src, os.path.join(dst_dir, name))
                kept.append(name if sub == "." else f"{sub}/{name}")
    return kept


def install_extra_samples_hook(chai_proto) -> None:
    """Wrap `chai_proto.save_seed_outputs` to also copy every sample's files and the MSA plot."""
    orig, renames = chai_proto.save_seed_outputs, True
    if getattr(orig, "_chai1_opt_hook", False):
        return

    def keep(cand, od, sd):
        row = orig(cand, od, sd)
        extra = keep_extra_samples(cand, od, sd)
        if extra:
            row["n_samples"] = n_samples(cand)
            row["extra_sample_files"] = extra
        side = keep_side_files(cand, od, sd)
        if side:
            row["side_files"] = side
        return row

    def save_seed_outputs(cand, od, sd):
        """Write `sd` atomically when possible, since reruns skip non-empty seed directories."""
        nonlocal renames
        if renames:
            row = keep(cand, od, whole := f"{od}.whole")
            try:
                os.replace(whole, sd)
                return row
            except OSError:  # `sd` already has files, or renaming is unsupported.
                if os.path.isdir(sd) and os.listdir(sd):
                    raise FileExistsError(
                        f"another run has written to {sd}, so this prediction is not saved. Use "
                        "another --tag or --out_dir."
                    ) from None
                renames = os.path.isdir(sd)
        return keep(cand, od, sd)

    save_seed_outputs._chai1_opt_hook = True
    save_seed_outputs._chai1_opt_orig = orig
    chai_proto.save_seed_outputs = save_seed_outputs
