"""Compute confidence-head logits lazily, per row block, to avoid materializing them.

Patches the forward of `openfold3.core.model.heads.prediction_heads.PredictedAlignedErrorHead` /
`PredictedDistanceErrorHead` to return `RowBlockLogits`, which applies the head's LayerNorm and
Linear to each requested row block. PAE follows the upstream function `_compute_logits`, and PDE
follows upstream's formula (f(z) + f(z)ᵀ, the block of it). Requires the chunked confidence scorer
(`OF3O_CONF_MODE=chunked`). Results can differ slightly from upstream.

The code per (i, j) is upstream's (a LayerNorm over C and a C -> 64 GEMM per pair; the PDE add in
upstream's operand order).
"""

from __future__ import annotations

import copy
import sys
import threading
from typing import Any, Optional, Sequence, Tuple

import torch
from torch.utils._pytree import tree_map_only

STATE: dict = {
    "installed": False,
    "blocks": 0,
    "rows_max": 0,
    "objects": 0,
    "released": 0,
    "dtype_out": None,
    "autocast": None,
    "errors": [],
}
_LOCK = threading.Lock()
_ORIG: dict = {}


MARKER = "[openfold3-opt/confhead]"


def _log(msg: str) -> None:
    sys.stderr.write(f"{MARKER} {msg}\n")
    sys.stderr.flush()


class _NotByRows(RuntimeError):
    """The operation needs more than row blocks of the logits."""


def _on_whole_logits(error: _NotByRows, func, args, kwargs):
    """For a script, compute the logits in full and call `func` on them. Otherwise raise `error`."""
    from opt_core.of3_scripts import in_a_script, tell

    # A write would only reach the temporary copy.
    name = getattr(func, "__name__", "").split(".")[0]
    in_place = kwargs.get("inplace") or name.startswith("__set") or name.endswith("_") and not name.endswith("__")
    if not in_a_script() or isinstance(args[0] if in_place else kwargs.get("out"), RowBlockLogits):
        raise error
    tell("big mode's row-by-row logits", "your code reads them in full, so each read makes a copy, and writes are lost")
    args, kwargs = tree_map_only(RowBlockLogits, RowBlockLogits.whole, (args, kwargs))
    return func(*args, **kwargs)


class RowBlockLogits(torch.Tensor):
    """Lazy logits [*, S, N, N, C_out], computed per row block from the pair representation.

    Supports leading-dim indexing and reshapes, row slices and casts.
    In a script, other reads compute the logits in full.
    """

    @staticmethod
    def __new__(cls, box, head, symmetric: bool, name: str, autocast, dtype, device, z_view, released_ok: bool = False):
        n = int(z_view.shape[-2])
        c_out = int(head.c_out)
        shape = (*tuple(int(s) for s in z_view.shape[:-3]), n, n, c_out)
        r = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=device, requires_grad=False)
        r._box = box
        r._z = z_view  # Pair representation for this view, [*lead, N, N, C_z].
        r.head = head
        r.symmetric = bool(symmetric)
        r._name = name
        r._autocast = autocast
        r._out_device = torch.device(device)
        return r

    @classmethod
    def of(cls, zij, head, symmetric: bool, name: str, autocast=None, dtype=None):
        ac = (
            autocast
            if autocast is not None
            else (
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else None,
            )
        )
        box = {"zij": zij, "released": False}
        obj = cls(box, head, symmetric, name, ac, dtype if dtype is not None else zij.dtype, zij.device, zij)
        with _LOCK:
            STATE["objects"] += 1
            STATE["autocast"] = [bool(ac[0]), str(ac[1])]
        return obj

    def _view(self, z_view=None, dtype=None, device=None):
        return RowBlockLogits(
            self._box,
            self.head,
            self.symmetric,
            self._name,
            self._autocast,
            dtype if dtype is not None else self.dtype,
            device if device is not None else self._out_device,
            z_view if z_view is not None else self._z,
        )

    @property
    def zij(self):
        return self._box["zij"]

    @property
    def _released(self) -> bool:
        return bool(self._box["released"])

    @property
    def c_out(self) -> int:
        return int(self.head.c_out)

    @property
    def lead(self):
        return tuple(int(s) for s in self._z.shape[:-3])

    def release(self) -> None:
        self._box["zij"] = None
        self._box["released"] = True
        with _LOCK:
            STATE["released"] += 1

    def __repr__(self) -> str:
        return (
            f"RowBlockLogits({self._name}, shape={tuple(self.shape)}, dtype={self.dtype}, symmetric={self.symmetric}, "
            f"released={self._released})"
        )

    __str__ = __repr__

    def block(self, i0: int, i1: int):
        """Compute logits[..., i0:i1, :, :] for this view as [*lead, r, N, C_out].

        Uses the recorded autocast state, dtype and device. PDE adds the transposed column block in
        upstream's operand order.
        """
        if self._released or self._z is None or self._box["zij"] is None:
            raise RuntimeError(
                f"{self._name}: RowBlockLogits was released after the confidence scorer ran, so no more "
                "row blocks can be computed"
            )
        z = self._z
        n = int(z.shape[-2])
        lead = self.lead
        zf = z.reshape(-1, n, n, z.shape[-1]) if len(lead) != 1 else z
        head = self.head
        enabled, ac_dtype = self._autocast
        ctx = (
            torch.autocast("cuda", dtype=ac_dtype, enabled=bool(enabled))
            if (zf.is_cuda and ac_dtype is not None)
            else torch.autocast("cuda", enabled=False)
        )
        with torch.no_grad(), ctx:
            rows = zf[:, i0:i1]  # [prod(lead), r, N, C_z]
            out = head.linear(head.layer_norm(rows))  # Same as upstream's `_compute_logits` on the block.
            if self.symmetric:
                cols = zf[:, :, i0:i1]  # [prod(lead), N, r, C_z]
                # This block of upstream's logits + logits.transpose(-2, -3).
                out = out + head.linear(head.layer_norm(cols)).transpose(-2, -3)
        out = out.to(dtype=self.dtype)
        if out.device != self._out_device:
            out = out.to(device=self._out_device)
        out = out.reshape(*lead, i1 - i0, n, self.c_out)
        with _LOCK:
            STATE["blocks"] += 1
            STATE["rows_max"] = max(STATE["rows_max"], int(i1 - i0))
        return out

    def whole(self):
        n, out = self.shape[-3], torch.empty(self.shape, dtype=self.dtype, device=self.device)
        for i in range(0, n, 128):
            out[..., i : i + 128, :, :] = self.block(i, min(i + 128, n))
        return out

    def _refuse(self, what: str):
        raise _NotByRows(f"{self._name}: RowBlockLogits: {what}. Only row blocks of the logits can be read.")

    def _n_lead(self) -> int:
        return self.ndim - 3

    def _select(self, dim: int, index: int):
        nd = self.ndim
        dim = dim + nd if dim < 0 else dim
        size = int(self.shape[dim]) if 0 <= dim < nd else 0
        if not 0 <= dim < nd:
            self._refuse(f"select on dim {dim} of a {nd}-dim object")
        index = int(index)
        index = index + size if index < 0 else index
        if not 0 <= index < size:
            raise IndexError(f"{self._name}: RowBlockLogits index {index} out of range for dim {dim} of size {size}")
        n_lead = self._n_lead()
        if dim < n_lead:
            return self._view(self._z.select(dim, index))
        if dim == n_lead:
            return self.block(index, index + 1).select(n_lead, 0)
        self._refuse(f"select on dim {dim} (a pair-column / bin axis)")

    def _slice(self, dim: int, start, end, step=1):
        """Return a lazy view when slicing a leading dim, or computed logits when slicing rows."""
        nd = self.ndim
        dim = dim + nd if dim < 0 else dim
        if not 0 <= dim < nd:
            self._refuse(f"slice on dim {dim} of a {nd}-dim object")
        if step is not None and int(step) != 1:
            self._refuse(f"slice with step {step} on dim {dim}")
        size = int(self.shape[dim])
        s0, s1, _ = slice(None if start is None else int(start), None if end is None else int(end)).indices(size)
        n_lead = self._n_lead()
        if dim < n_lead:
            return self._view(self._z.narrow(dim, s0, max(0, s1 - s0)))
        if dim == n_lead:
            return self.block(s0, max(s0, s1))
        if s0 == 0 and s1 == size:
            return self._view()
        self._refuse(f"slice [{s0}:{s1}] on dim {dim} (a pair-column / bin axis)")

    def _regroup(self, shape):
        """Reshape only the leading dims, returning a lazy view."""
        shape = [int(s) for s in shape]
        n = int(self.shape[-2])
        c = self.c_out
        if len(shape) < 3 or shape[-3] != n or shape[-2] != n or shape[-1] not in (-1, c):
            self._refuse(f"reshape{tuple(shape)}: only regrouping the leading dims of [*, {n}, {n}, {c}] is supported")
        lead_new = shape[:-3]
        numel = 1
        for s in self.lead:
            numel *= s
        if lead_new.count(-1) > 1:
            self._refuse(f"reshape{tuple(shape)}: at most one leading dim can be inferred")
        if -1 in lead_new:
            known = 1
            for s in lead_new:
                if s != -1:
                    known *= s
            lead_new[lead_new.index(-1)] = numel // max(1, known)
        prod = 1
        for s in lead_new:
            prod *= s
        if prod != numel:
            self._refuse(f"reshape{tuple(shape)}: leading dims {lead_new} do not match {numel} elements")
        return self._view(self._z.reshape(*lead_new, n, n, self._z.shape[-1]))

    def _cast(self, *args, **kwargs):
        """Record a dtype or device cast to apply to each block."""
        dtype, device = kwargs.get("dtype"), kwargs.get("device")
        for a in args:
            if isinstance(a, torch.dtype):
                dtype = a
            elif isinstance(a, (str, torch.device)):
                device = a
            elif isinstance(a, torch.Tensor) and not isinstance(a, RowBlockLogits):
                dtype, device = a.dtype, a.device
            elif isinstance(a, bool):
                pass
            else:
                self._refuse(f".to({type(a).__name__} argument)")
        return self._view(dtype=dtype, device=torch.device(device) if device is not None else None)

    def __getitem__(self, idx):
        try:
            return self._index(idx)
        except _NotByRows as e:
            return _on_whole_logits(e, torch.Tensor.__getitem__, (self, idx), {})

    def _index(self, idx):
        """Handle indexing in Python, independent of how torch lowers it."""
        if not isinstance(idx, tuple):
            idx = (idx,)
        for i in idx:
            if (
                i is None
                or isinstance(i, (bool, list, torch.Tensor))
                or getattr(i, "ndim", 0)
                or not (i is Ellipsis or isinstance(i, (int, slice)) or hasattr(i, "__index__"))
            ):
                self._refuse(f"index of type {type(i).__name__}")
        nd = self.ndim
        if idx.count(Ellipsis) > 1:
            self._refuse("more than one Ellipsis in an index")
        if Ellipsis in idx:
            p = idx.index(Ellipsis)
            idx = idx[:p] + (slice(None),) * (nd - (len(idx) - 1)) + idx[p + 1 :]
        if len(idx) > nd:
            self._refuse(f"{len(idx)} indices for a {nd}-dim object")
        idx = idx + (slice(None),) * (nd - len(idx))
        n_lead = nd - 3
        cur, d = self, 0
        for i in idx[:n_lead]:
            if isinstance(i, slice):
                cur = cur._slice(d, i.start, i.stop, i.step)
                d += 1
            else:
                cur = cur._select(d, int(i))
        for k, i in enumerate(idx[n_lead + 1 :]):
            size = int(self.shape[n_lead + 1 + k])
            if not (
                isinstance(i, slice)
                and (i.step is None or int(i.step) == 1)
                and slice(i.start, i.stop).indices(size)[:2] == (0, size)
            ):
                cur._refuse(f"index {i!r} on dim {n_lead + 1 + k} (a pair-column / bin axis)")
        i = idx[n_lead]
        row_dim = cur.ndim - 3
        if isinstance(i, slice):
            if (
                (i.step is None or int(i.step) == 1)
                and slice(i.start, i.stop).indices(int(cur.shape[row_dim]))[:2] == (0, int(cur.shape[row_dim]))
                and (i.start is None and i.stop is None)
            ):
                return cur  # Keep a bare `:` on the row dim lazy instead of computing every row.
            return cur._slice(row_dim, i.start, i.stop, i.step)
        return cur._select(row_dim, int(i))

    _TF_META = (
        "shape", "dtype", "device", "ndim", "is_cuda", "layout", "requires_grad", "is_sparse", "is_meta",
        "is_quantized", "is_leaf", "grad_fn",
    )
    _TF_META_METHODS = (
        "size", "dim", "ndimension", "numel", "nelement", "__len__", "is_floating_point", "is_complex", "get_device",
        "element_size", "is_contiguous", "type",
    )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        try:
            return cls._by_rows(func, args, kwargs or {})
        except _NotByRows as e:
            return _on_whole_logits(e, func, args, kwargs or {})

    @classmethod
    def _by_rows(cls, func, args, kwargs):
        flat = [a for a in args if isinstance(a, RowBlockLogits)] + [
            b for a in args if isinstance(a, (list, tuple)) for b in a if isinstance(b, RowBlockLogits)
        ]
        self = flat[0] if flat else next((v for v in kwargs.values() if isinstance(v, RowBlockLogits)), None)
        qual = getattr(func, "__qualname__", None) or getattr(func, "__name__", None) or repr(func)
        if self is None:
            raise RuntimeError(
                f"RowBlockLogits: {qual} reached RowBlockLogits.__torch_function__ without a RowBlockLogits argument"
            )
        if any(
            func == getattr(torch.Tensor, p).__get__ for p in cls._TF_META if hasattr(torch.Tensor, p)
        ) or func in tuple(getattr(torch.Tensor, m) for m in cls._TF_META_METHODS if hasattr(torch.Tensor, m)):
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)
        if func is torch.Tensor.__getitem__:
            return args[0].__getitem__(args[1])
        if func in (torch.Tensor.reshape, torch.Tensor.view, torch.reshape):
            shape = args[1:] if func is not torch.reshape else (args[1],)
            if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
                shape = tuple(shape[0])
            if "shape" in kwargs:
                shape = tuple(kwargs["shape"])
            return self._regroup(shape)
        if func is torch.Tensor.to:
            return self._cast(*args[1:], **{k: v for k, v in kwargs.items() if k in ("dtype", "device")})
        if func in (torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16, torch.Tensor.double):
            return self._cast(
                {
                    torch.Tensor.float: torch.float32,
                    torch.Tensor.half: torch.float16,
                    torch.Tensor.bfloat16: torch.bfloat16,
                    torch.Tensor.double: torch.float64,
                }[func]
            )
        if func is torch.Tensor.cpu:
            return self._cast(torch.device("cpu"))
        if func is torch.Tensor.cuda:
            dev = kwargs.get("device", args[1] if len(args) > 1 else None)
            return self._cast(
                torch.device("cuda")
                if dev is None
                else (torch.device("cuda", dev) if isinstance(dev, int) else torch.device(dev))
            )
        if func in (torch.Tensor.detach, torch.Tensor.clone, torch.Tensor.contiguous, torch.clone, torch.detach):
            return self._view()
        # Upstream's writer squeezes the logits to save them, so materialize them on the host.
        if func is torch.Tensor.squeeze:
            return func(
                torch.cat([self[..., i : i + 128, :, :].cpu() for i in range(0, self.shape[-3], 128)], -3),
                *args[1:],
                **kwargs,
            )
        self._refuse(f"unsupported op {qual}")

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return _on_whole_logits(_NotByRows(f"RowBlockLogits: unsupported op {func}"), func, args, kwargs or {})


def _forward_factory(symmetric: bool, name: str):
    def forward(self, zij, apply_per_sample: bool = False):
        from opt_core.of3_scripts import CALL, in_a_script

        if not CALL.fused:
            return _ORIG[name](self, zij, apply_per_sample)
        return RowBlockLogits.of(
            zij,
            copy.deepcopy(self) if in_a_script() else self,  # A script may read the logits after changing the model.
            symmetric=symmetric,
            name=name,
            autocast=(
                torch.is_autocast_enabled(),
                torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else None,
            ),
        )

    forward.__name__ = f"{name}_rowblock_forward"
    forward._of3_confhead = True
    return forward


def install() -> dict:
    """Patch both heads' forward methods. Idempotent."""
    from openfold3.core.model.heads import prediction_heads as PH

    with _LOCK:
        if STATE["installed"]:
            return dict(STATE)
        _ORIG["pae"] = PH.PredictedAlignedErrorHead.forward
        _ORIG["pde"] = PH.PredictedDistanceErrorHead.forward
        PH.PredictedAlignedErrorHead.forward = _forward_factory(False, "pae")
        PH.PredictedDistanceErrorHead.forward = _forward_factory(True, "pde")
        STATE["installed"] = True
        STATE["sites"] = [
            "openfold3.core.model.heads.prediction_heads.PredictedAlignedErrorHead.forward",
            "openfold3.core.model.heads.prediction_heads.PredictedDistanceErrorHead.forward",
        ]
    _log(
        "installed: PredictedAlignedErrorHead.forward and PredictedDistanceErrorHead.forward return RowBlockLogits "
        "(logits computed per row block)"
    )
    return dict(STATE)


def installed() -> Optional[bool]:
    """Return whether the heads are patched, or None before they are imported."""
    PH = sys.modules.get("openfold3.core.model.heads.prediction_heads")
    if PH is None:
        return None
    return bool(
        getattr(PH.PredictedAlignedErrorHead.forward, "_of3_confhead", False)
        and getattr(PH.PredictedDistanceErrorHead.forward, "_of3_confhead", False)
    )


def release_outputs(outputs: dict) -> int:
    """After scoring, release the lazy logits in `outputs` and return their count."""
    k = 0
    for key in ("pae_logits", "pde_logits"):
        v = outputs.get(key)
        if isinstance(v, RowBlockLogits):
            v.release()
            k += 1
    return k


def census() -> dict:
    with _LOCK:
        return dict(STATE)
