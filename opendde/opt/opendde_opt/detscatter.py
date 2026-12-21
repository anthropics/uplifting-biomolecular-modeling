# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Make upstream's GPU scatter_sum calls add in a fixed order.

Some calls enable torch's deterministic algorithms. The setting is process-wide and can make ops in
other threads raise errors.
"""

from opt_core import autoload

from . import stepgraph

MOST_ATOMS = 32  # Maximum atoms per token. segment_sum loops over them, so larger groups go to torch.
_LAST = [(None, None, None)]  # (key, table, index). Holding `index` keeps its address from being reused.


def _table(index, n_token):
    import torch

    version = object() if index.is_inference() else index._version
    key = index.data_ptr(), index.shape, index.stride(), version, n_token, torch.is_inference_mode_enabled()
    if (last := _LAST[0])[0] != key:
        last = _LAST[0] = key, stepgraph.segment_table(index, n_token), index
    return last[1]


def make_scatter_sum(orig):
    def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
        import torch

        if (
            not (src.is_cuda and src.is_floating_point())
            or torch.are_deterministic_algorithms_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig(src, index, dim, out, dim_size)
        # segment_sum sums atoms into tokens faster than torch's deterministic scatter, with the same result.
        if out is None and dim_size and dim % src.dim() == max(src.dim() - 2, 0) and index.shape == (src.shape[dim],):
            if (table := _table(index, int(dim_size))) and table[2] <= MOST_ATOMS:
                atoms, present, _ = table
                return (
                    stepgraph.segment_sum(src, *table)
                    if src.dim() > 1
                    else src[atoms].where(present, 0).sum(-1, dtype=src.dtype)
                )
        torch.use_deterministic_algorithms(True)
        try:
            return orig(src, index, dim, out, dim_size)
        finally:
            torch.use_deterministic_algorithms(False)

    return scatter_sum


def install() -> None:
    autoload.patch_attr_at_import(
        "opendde.utils.scatter_utils", "scatter_sum", make_scatter_sum, tag="opendde-opt", name="det_scatter"
    )
