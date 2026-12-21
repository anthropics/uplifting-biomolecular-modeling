# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Gather whole pair tensors on rank 0 in multi-GPU OF3 runs."""

from __future__ import annotations

import contextlib
import math
import re
import shutil
import sys
from pathlib import Path

from .mem.rowpair import dist, structure_first
from .mem.rowpair._torch import torch
from .mem.torch_hostpair import host_mem_available_bytes

TEMPLATES = ("template_distogram", "template_unit_vector")
RESERVE = 512  # Bytes per token pair left for the prediction and its other files.
_FIRST_FREE = {}


def _host_free() -> int:
    free = host_mem_available_bytes()
    with contextlib.suppress(OSError):
        for _, kinds, group in (line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()):
            limit, used = ("memory.limit_in_bytes", "total_rss|total_shmem") if kinds else ("memory.max", "anon|shmem")
            for folder in (Path(f"/sys/fs/cgroup/{kinds}{name}") for name in (group, *Path(group).parents)):
                with contextlib.suppress(OSError, ValueError):
                    sizes = re.findall(rf"(?m)^(?:{used}) (\d+)", (folder / "memory.stat").read_text())
                    free = min(free, int((folder / limit).read_text()) - sum(map(int, sizes)))
    return free


def _room(folder) -> int:
    """Return how many bytes may be saved, leaving room for later structures.

    Only half the free host memory is used, since the writer copies the tensors in memory.
    """
    disk = shutil.disk_usage(folder).free
    return min(_host_free() // 2, disk - _FIRST_FREE.setdefault(folder, disk) // 2)


class SavedTensors:
    """Pair tensors that the writer saves, gathered on rank 0's host.

    Every rank must make the same calls.
    """

    def __init__(self, heads, batch, z, samples: int, layout, template_rows):
        """Gather all saved tensors except the PAE and PDE logits.

        `z` is this rank's rows of the trunk's output, still on the GPU.
        """
        self.heads, self.layout, self.shapes, self.whole = heads, layout, {}, {}
        writer, n = structure_first.STATE["writer"], layout.N
        if getattr(writer, "write_latent_outputs", False):
            self.shapes["zij_trunk"] = 1, 1, n, n, z.shape[-1]
            for name, count in ("distogram", 1), ("pae", samples), ("pde", samples):
                if name != "pae" or heads.config.pae.enabled:
                    self.shapes[name + "_logits"] = 1, count, n, n, getattr(heads, name).c_out
        if getattr(writer, "write_features", False):
            self.shapes.update({name: (*batch[name].shape[:-3], n, n, batch[name].shape[-1]) for name in TEMPLATES})
        if self.shapes and layout.rank == 0:
            room = _room(writer.output_dir) - RESERVE * n * n
            for name, shape in self.shapes.items():
                dtype = z.dtype if name == "zij_trunk" else torch.float32
                if math.prod(shape) * dtype.itemsize <= room:
                    self.whole[name] = torch.zeros(shape, dtype=dtype)
                    room -= self.whole[name].nbytes
                else:
                    sys.stderr.write(
                        f"[opt_core] WARNING {name} won't be saved for {batch['query_id'][0]}, seed {batch['seed'][0]},"
                        " since this run would need over half of the free host memory or disk space\n"
                    )
        self.kept = dist.comm().broadcast_obj(list(self.whole)) if self.shapes else []

        self._gather("zij_trunk", lambda i, j: z[..., i:j, :, :])
        self._gather("distogram_logits", lambda i, j: heads.distogram.linear(z[..., i:j, :, :]), symmetric=True)
        for name in TEMPLATES:
            if name in self.kept and (source := template_rows(batch, layout)).mode != "lazy_dummy":
                self._gather(name, lambda i, j: source.rows(name, range(source.n_slots), i, j))

    def add_logits(self, z, first: int) -> None:
        """Gather the PAE and PDE logits of the samples from `first` on.

        `z` holds their confidence pair rows.
        """
        pae, pde = getattr(self.heads, "pae", None), self.heads.pde
        self._gather("pae_logits", lambda i, j: pae.linear(pae.layer_norm(z[:, i:j])), first)
        self._gather("pde_logits", lambda i, j: pde.linear(pde.layer_norm(z[:, i:j])), first, symmetric=True)

    def hand_over(self, batch, output) -> None:
        """Replace the placeholders with the whole tensors, or remove them if those didn't fit."""
        for name in self.shapes:
            saved = batch if name in TEMPLATES else output
            saved.pop(name, None)
            if name in self.whole:
                saved[name] = self.whole.pop(name)

    def _gather(self, name: str, rows, first: int = 0, symmetric: bool = False) -> None:
        if name not in self.kept:
            return
        layout, step = self.layout, 32 // self.layout.P
        for start in range(0, layout.Rmax, step):
            counts = [len(range(r0, r1)[start : start + step]) for r0, r1 in layout.bounds]
            own = rows(min(start, layout.R), min(start + step, layout.R)).flatten(0, -4)
            block = dist.gather_cat_to_rank0(own.transpose(0, 1), counts)
            if layout.rank == 0:
                whole = self.whole[name].flatten(0, -4)[first : first + len(own)]
                for (r0, _), part in zip(layout.bounds, block.cpu().split(counts)):
                    for axis in (1, 2) if symmetric else (1,):  # Symmetric logits also add their transpose.
                        whole.movedim(axis, 0)[r0 + start : r0 + start + len(part)].add_(part)
