"""Run the diffusion sampler under float16 autocast instead of upstream's float32.

Batches with non-finite outputs are rerun in float32. A user's own weights use bfloat16, which has a
wider range but less precision, if their sizes are unusual or once they have overflowed.
"""

import contextlib
import functools
import hashlib
from unittest import mock

from . import Installed, dit_apb, rebind, step_aside

# `_checksum` of the AtlasFold monomer and multimer sampler weights.
ORIGINAL_WEIGHTS = ("40bfa83ec027ad7d", "2884cccbcdc77faf")


def _finite(out) -> bool:
    return (
        all(_finite(out[k]) for k in out.keys() & {"sample_coords", "plddt", "ptm"})
        if isinstance(out, dict)
        else bool(out.isfinite().all())
    )


def _checksum(head) -> str:
    import torch

    sums = torch.stack([w.float().view(torch.int32).sum() for w in head.parameters()])
    return hashlib.sha256(str(sums.tolist()).encode()).hexdigest()[:16]


def _usual_sizes(head) -> bool:
    """Return whether each weight's largest value is within a factor of three of the originals' range."""
    return all((0.2 if w.dim() > 1 else 0.02) < w.abs().max() < 64 for w in head.parameters())


@contextlib.contextmanager
def _float32_sums():
    from torch.backends.cuda import matmul

    if was := getattr(matmul, "allow_fp16_accumulation", False):
        matmul.allow_fp16_accumulation = False
    try:
        yield
    finally:
        if was:
            matmul.allow_fp16_accumulation = True


def install_fp16(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib
    import torch
    from atlasfold.model import AtlasFold, AtlasFold_Multimer
    from opt_core.counters import Ledger
    from ..guard import _note
    from . import atom_bf16

    try:
        dh = importlib.import_module("atlasfold.model.network.diffusion_head")
    except Exception as e:  # noqa: BLE001
        return Installed("diffusion_fp16", False, reason=f"import:diffusion_head:{type(e).__name__}")
    cls = dh.DiffusionHead
    stock = cls.sample
    ledger = Ledger(
        "LOCAL.atlasfold.diffusion_fp16",
        impl="torch.autocast(fp16)",
        origin="kit",
        expected=("cpu", "beyond_float16"),
    )
    half = None  # None outside `checked()`, True on the 16-bit pass, False on the float32 retry.
    fits = dict.fromkeys(ORIGINAL_WEIGHTS, True)  # Whether the weights with each checksum use float16.

    def sample(self, *args, **kwargs):
        dev = next(self.parameters()).device
        if dev.type != "cuda":
            ledger.fallback("cpu")
            return stock(self, *args, **kwargs)
        if (weights := _checksum(self)) not in ORIGINAL_WEIGHTS:
            _note(
                "fast and big modes can be less accurate with a checkpoint other than the released one, so compare "
                "a few results with --mode off"
            )
            fits[weights] = half is not False and (fits[weights] if weights in fits else _usual_sizes(self))
        dtype = torch.float16 if fits[weights] else torch.bfloat16
        if half and dtype == torch.bfloat16:
            _note(
                "the sampler's weights may not fit float16, so it runs in bfloat16, which makes bond lengths less "
                "accurate and clashes more common. To avoid that, add diffusion_fp16 to MODEL_OPT_LEVERS_OFF"
            )
        # Float32 runs use SDPA, since opt_core's float32 kernels may round q, k and v to 16 bits.
        attention = mock.patch.dict(dit_apb._STATE, {} if half else {"override": "sdpa"})
        # Older GPUs have no fused attention in bfloat16.
        fused = dtype == torch.float16 or torch.cuda.get_device_capability(dev) >= (8, 0)
        atoms = mock.patch.dict(atom_bf16._STATE, dtype=dtype if half and fused else None)
        # Disable the autocast cache, which may hold the caller's bfloat16 weights.
        with attention, atoms, _float32_sums(), torch.autocast("cuda", dtype, enabled=bool(half), cache_enabled=False):
            out = stock(self, *args, **kwargs)
        ledger.serve("sample" if dtype == torch.float16 else "sample_bf16")
        return out.float() if hasattr(out, "float") else out

    sample.__qualname__ = "DiffusionHead.sample[atlasfold_opt:diffusion_fp16]"
    rebind(cls, "sample", sample, stock)

    def checked(beneath):
        @functools.wraps(beneath)
        def call(*args, **kwargs):
            nonlocal half
            if half is not None or not torch.cuda.is_initialized():
                return beneath(*args, **kwargs)
            try:
                half, state = True, torch.cuda.get_rng_state()
                out = beneath(*args, **kwargs)
                if _finite(out):
                    return out
                step_aside(
                    ledger, tag, "beyond_float16", "its result was not finite, so the batch is run again in float32"
                )
                torch.cuda.set_rng_state(state)
                half, out = False, None
                if not _finite(out := beneath(*args, **kwargs)):
                    raise FloatingPointError(
                        "the coordinates or confidences aren't finite, even in float32. Check the "
                        "weights, or try mode off"
                    )
                return out
            finally:
                half = None

        return call

    for model in (AtlasFold, AtlasFold_Multimer):
        rebind(model, "inference", checked(model.inference), model.inference)
    return Installed(
        "diffusion_fp16", True, lines=[lambda: ledger.line(tag)], gates=[ledger.gate], facts={"checked": checked}
    )
