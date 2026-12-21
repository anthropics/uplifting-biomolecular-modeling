# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
"""Rename old checkpoint keys when BoltzGen switches checkpoints during a run.

Results intentionally differ from upstream, which renames keys only on the first load.
Boltz.load_checkpoint_weights uses strict=False, so it would skip tensors stored under old names
without an error.
"""

import re
from pathlib import Path

from . import TAG, print_fresh
from .spec_faults import _wrap

# Key rename as in Boltz.on_load_checkpoint, BoltzGen 0.3.2.
OLD, NEW = ".token_transformer_layers.0.", ".token_transformer."


def _load_checkpoint_weights(inner, self, *args, **kwargs):
    def load_state_dict(state_dict, *a, **kw):
        # Map plain key names to the `_orig_mod` names that torch.compile adds.
        own = {k.replace("._orig_mod.", "."): k for k in self.state_dict()}
        named = {own.get(new := k.replace(OLD, NEW), new): v for k, v in state_dict.items()}
        return type(self).load_state_dict(self, named, *a, **kw)

    self.load_state_dict = load_state_dict
    try:
        return inner(self, *args, **kwargs)
    finally:
        del self.load_state_dict


def _asks_for_bonds(model) -> bool:
    specs = map(Path, getattr(getattr(model.trainer.datamodule, "predict_set", None), "yaml_paths", ()))
    return any(re.search(rb"(?m)^[^#\n]*\bbond['\"]? *:", spec.read_bytes()) for spec in specs if spec.is_file())


def _setup(inner, self, *args, **kwargs):
    """Convert the switch points to this GPU's batch count.

    Upstream computes them from the batches of all GPUs.
    """
    inner(self, *args, **kwargs)
    switches = getattr(self, "checkpoint_paths", None) and self.switch_points[0] < self.total_samples
    if switches and self.trainer.global_rank == 0 and _asks_for_bonds(self):
        print_fresh(
            f"[{TAG}] WARNING: fast and big mode may form the bonds in your spec less often than the original "
            "BoltzGen. Check the bonds in your designs, or use exact mode"
        )
    for kind in ("", "step_scale_", "noise_scale_"):
        if points := getattr(self, kind + "switch_points", None):
            values = getattr(self, kind + "values" if kind else "checkpoint_paths")
            first = 1 if kind else 0  # Scale schedules start at values[0], and upstream skips their second point.
            mine, last = {}, -1
            for point, value in zip(points[:1] + points[1 + first :], values[first:]):
                if point == last:  # Upstream switches once per batch, so it never gets past two equal points.
                    break
                # If several switches come before the same batch of this GPU, the last one wins.
                mine[len(range(self.trainer.global_rank, last := point, self.trainer.world_size))] = value
            points[:], values[first:] = [*mine][:first] + [*mine], mine.values()
            setattr(self, f"next_{kind}switch_point", next(iter(mine), None))


def _warn_of_setup(inner, self, *args, **kwargs):
    inner(self, *args, **kwargs)
    scheduled = any(getattr(self, kind + "switch_points", None) for kind in ("", "step_scale_", "noise_scale_"))
    if scheduled and getattr(self.trainer, "global_rank", 0) == 1:  # Warn once, and only if there is a second GPU.
        print_fresh(
            f"[{TAG}] WARNING: like the original BoltzGen, on several GPUs this mode skips the later checkpoints "
            "and sampling settings. Use one GPU, or fast or big mode, to avoid this"
        )


def install(fix: bool = True) -> None:
    from boltzgen.model.models.boltz import Boltz

    if fix:
        _wrap(Boltz, "load_checkpoint_weights", _load_checkpoint_weights)
    if "setup" in vars(Boltz):
        _wrap(Boltz, "setup", _setup if fix else _warn_of_setup)
