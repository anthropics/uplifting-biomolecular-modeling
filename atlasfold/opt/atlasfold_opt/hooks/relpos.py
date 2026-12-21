"""Compute relative-position features on demand instead of storing them in the batch.

Each consumer recomputes the features from the saved inputs.
"""

from __future__ import annotations

import contextlib
import copy
import functools

import torch

from opt_core.counters import Ledger

from . import Installed

NAME = "LOCAL.atlasfold.relpos_lazy"


def _take(held):  # A named function, since lambdas don't pickle and torch.compile can't trace itemgetter.
    return held["kept"]


class LazyFeat:
    """Batch entry that recomputes a tensor under the autocast state captured at creation.

    The atom relative-position encoding uses a matmul, so recomputing under the caller's autocast
    state can change the result.
    """

    __slots__ = ("fn", "nbytes_hint", "ac")

    def __init__(self, fn, nbytes_hint=0, device_type="cuda"):
        self.fn, self.nbytes_hint = fn, nbytes_hint
        try:
            enabled = torch.is_autocast_enabled(device_type)
            dtype = torch.get_autocast_dtype(device_type)
        except TypeError:  # older torch signatures
            enabled = torch.is_autocast_enabled() if device_type == "cuda" else torch.is_autocast_cpu_enabled()
            dtype = torch.get_autocast_gpu_dtype() if device_type == "cuda" else torch.get_autocast_cpu_dtype()
        self.ac = (device_type, enabled, dtype)

    def materialize(self) -> torch.Tensor:
        dev, enabled, dtype = self.ac
        with torch.autocast(dev, dtype=dtype, enabled=enabled):
            return self.fn()

    def clone(self):
        new = copy.copy(self)
        new.fn = functools.partial(self.fn.func, {name: x.clone() for name, x in self.fn.args[0].items()})
        return new

    def unsqueeze(self, dim):  # Don't cache here, or normal inference would keep the tensor in memory.
        return self.materialize().unsqueeze(dim)

    def _kept(self) -> torch.Tensor:
        """Materialize the tensor and cache it, since the caller may modify it in place."""
        # Autograd rejects inference-mode tensors.
        with contextlib.nullcontext() if torch.compiler.is_compiling() else torch.inference_mode(False):
            self.fn = functools.partial(_take, {"kept": self.materialize()})
        return self.fn()

    def __getattr__(self, name):
        if name[0] == "_" or not hasattr(torch.Tensor, name):
            raise AttributeError(name)
        return getattr(self._kept(), name)

    @classmethod
    def __torch_function__(cls, function, types, args=(), kwargs=None):
        args, kwargs = torch.utils._pytree.tree_map_only(cls, cls._kept, (args, kwargs or {}))
        return function(*args, **kwargs)


for _name in (
    "getitem setitem len neg abs add sub mul truediv matmul radd rsub rmul rtruediv iadd isub imul "
    "itruediv eq ne lt le gt ge"
).split():
    setattr(LazyFeat, f"__{_name}__", lambda self, *args, name=f"__{_name}__": getattr(self._kept(), name)(*args))


def install(mode: str, tag: str, ctx: dict):
    from atlasfold.model import model as M
    from atlasfold.model.network import diffusion_transformer as DT
    from atlasfold.model.network import atom_attention as AA
    from atlasfold.model.network.primitives import linear as LIN

    try:
        from atlasfold.model import model_multimer as MM
    except Exception:  # noqa: BLE001
        MM = None
    ledger = Ledger(NAME, impl="producer-replay", origin="kit")
    restores = []

    def make_compute(cls):
        stock = cls.compute_rel_pos_encoding

        def compute_rel_pos_encoding(self, batch):
            enc_s, enc_a = self.seq_rel_pos_encoding, self.atom_rel_pos_encoding
            keys_s = {k: batch[k].clone() for k in ("res_idx", "asym_id", "entity_id", "sym_id") if k in batch}
            keys_a = {k: batch[k].clone() for k in ("res_idx", "asym_id", "seq_mask", "aatype") if k in batch}
            dev = batch["res_idx"].device.type
            batch["seq_rel_pos"] = LazyFeat(functools.partial(enc_s, keys_s), device_type=dev)
            batch["atom_rel_pos"] = LazyFeat(functools.partial(enc_a, keys_a), device_type=dev)
            ledger.serve("L%d" % int(batch["res_idx"].shape[-1]))

        compute_rel_pos_encoding.__wrapped_stock__ = stock
        cls.compute_rel_pos_encoding = compute_rel_pos_encoding
        restores.append(lambda: setattr(cls, "compute_rel_pos_encoding", stock))

    make_compute(M.AtlasFold)
    if (
        MM is not None
        and hasattr(MM, "AtlasFold_Multimer")
        and hasattr(MM.AtlasFold_Multimer, "compute_rel_pos_encoding")
    ):
        make_compute(MM.AtlasFold_Multimer)

    lin_cls = LIN.LinearNoBias
    stock_lin = lin_cls.forward

    def lin_forward(self, input, *a, **k):
        if isinstance(input, LazyFeat):
            input = input.materialize()
        return (stock_lin if own else LIN.Linear.forward)(self, input, *a, **k)

    lin_forward.__wrapped_stock__ = stock_lin
    own = "forward" in lin_cls.__dict__
    lin_cls.forward = lin_forward
    restores.append((lambda: setattr(lin_cls, "forward", stock_lin)) if own else (lambda: delattr(lin_cls, "forward")))

    stock_pc = DT.PairConditioning.forward

    def pc_forward(self, batch, z, *a, **k):
        v = batch.get("seq_rel_pos")
        if isinstance(v, LazyFeat):
            b = dict(batch)
            b["seq_rel_pos"] = v.materialize()
            return stock_pc(self, b, z, *a, **k)
        return stock_pc(self, batch, z, *a, **k)

    pc_forward.__wrapped_stock__ = stock_pc
    DT.PairConditioning.forward = pc_forward
    restores.append(lambda: setattr(DT.PairConditioning, "forward", stock_pc))
    # AtomAttentionStack calls `unsqueeze` on the lazy entry, so it needs no patch.
    return Installed(
        "relpos_lazy", True, lines=[lambda: ledger.line(tag)], gates=[ledger.gate], facts={"restores": len(restores)}
    )
