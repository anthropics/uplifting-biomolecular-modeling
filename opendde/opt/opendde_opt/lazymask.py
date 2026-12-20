# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""A `bond_mask` that takes almost no memory until a script reads its values."""

import torch
from torch import Tensor
from torch.utils._pytree import tree_map_only

# These need no values.
QUERIES = [getattr(Tensor, name).__get__ for name in ("shape", "ndim", "dtype", "device", "is_cuda", "requires_grad")]
QUERIES += [Tensor.size, Tensor.dim, Tensor.numel, Tensor.is_floating_point, torch.is_floating_point]
COPIES = [Tensor.to, Tensor.cuda, Tensor.cpu, Tensor.clone, Tensor.detach, Tensor.__deepcopy__]


class BondMask(Tensor):
    def __new__(cls, atoms: int, bonds):
        """`bonds` holds the two atom indices of each bond."""
        self = Tensor._make_wrapper_subclass(cls, (atoms, atoms), dtype=bonds.dtype, device=bonds.device)
        self.atoms, self.bonds, self.full = atoms, bonds, None
        return self

    def built(self):
        if self.full is None:
            self.full, (i, j) = self.bonds.new_zeros(self.atoms, self.atoms), self.bonds.T
            self.full[i, j] = self.full[j, i] = 1
        return self.full

    def __reduce_ex__(self, protocol):
        if self.full is None and torch.utils.data.get_worker_info():
            return BondMask, (self.atoms, self.bonds)
        return self.built().__reduce_ex__(protocol)  # A saved file holds a plain tensor.

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        args, kwargs = tree_map_only(cls, cls.built, (args, kwargs or {}))
        return func(*args, **kwargs)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func in QUERIES:
            return super().__torch_function__(func, types, args, kwargs)
        if func in COPIES and type(args[0]) is cls and args[0].full is None:
            if (bonds := func(args[0].bonds, *args[1:], **kwargs or {})).dtype == torch.int64:
                return cls(args[0].atoms, bonds)
        return cls.__torch_dispatch__(func, types, args, kwargs)
