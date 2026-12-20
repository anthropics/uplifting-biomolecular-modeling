# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep the pair tensor z in float16, and MSA logits in float32, in a bfloat16 trunk.

Each pair layer still computes in bfloat16, which is too coarse for the sum of their updates.
"""

import contextvars
import functools
import os
import sys

import torch
from opt_core.of3_trunk import trunk_graph

ON = os.environ.get("MODEL_OPT_PLAIN_SUMS", "") in ("", "0")
DTYPE = torch.float16
_IN_TRUNK = contextvars.ContextVar("in_trunk", default=False)


def takes(z, inplace_safe: bool) -> bool:
    return (
        ON
        and inplace_safe
        and z.is_cuda
        and z.dtype == torch.bfloat16
        and z.dim() == 4
        and len(z) == 1
        and torch.is_autocast_enabled()
        and not torch.is_grad_enabled()
        and "of3_offload" not in sys.modules
    )


def widen(z):
    """Return z converted to DTYPE and marked as widened.

    The mark tells it apart from a caller's own pair tensor of the same dtype.
    """
    z = z.to(DTYPE, memory_format=torch.contiguous_format)
    z._widened = True
    return z


def widened(z) -> bool:
    return hasattr(z, "_widened")


def overflowed(z) -> bool:
    """Return whether z overflowed float16, and if so switch to float32.

    The check waits for the GPU, so the trunk runs it only once, at its end.
    """
    global DTYPE
    if DTYPE != torch.float16 or _IN_TRUNK.get() or torch.cuda.is_current_stream_capturing():
        return False
    if z.sum(dtype=torch.float32).isfinite():
        return False
    print(
        "[openfold3-opt] NOTE the pair tensor was not finite in float16. Continuing in float32, which is slower.",
        file=sys.stderr,
        flush=True,
    )
    DTYPE = torch.float32
    trunk_graph.release()  # CUDA graphs were recorded in float16.
    return True


def run_widened(stack, other, z):
    """Run `stack(other, z)` with z widened, possibly retrying in float32 on non-finite output."""
    # Keep `other` intact for the retry, since the stack modifies it in place.
    new, out = stack(other if _IN_TRUNK.get() else other.clone(), widen(z))
    if overflowed(out):
        del new, out
        new, out = stack(other, widen(z))
    return new, out.bfloat16()


def checked_at_end(trunk):
    @functools.wraps(trunk)
    def run_trunk(self, *args, **keywords):
        draws = torch.cuda.is_initialized() and torch.cuda.get_rng_state()
        was = _IN_TRUNK.set(True)
        try:
            out = trunk(self, *args, **keywords)
        finally:
            _IN_TRUNK.reset(was)
        if takes(out[-1], True) and overflowed(out[-1]):
            del out
            torch.cuda.set_rng_state(draws)  # Replay the same random numbers.
            out = trunk(self, *args, **keywords)
        return out

    return run_trunk


def in_bfloat16(layers):
    """Wrap a PairBlock method to accept a widened z.

    If the method returns None for float16=True, or z is float32, it gets a bfloat16 copy and adds
    its updates to z, passed as `wide`.
    """

    @functools.wraps(layers)
    def call(self, z, *args, **keywords):
        if not widened(z):
            return layers(self, z, *args, **keywords)
        if z.dtype == torch.float16 and (out := layers(self, z, *args, float16=True, **keywords)) is not None:
            return widen(out)
        # Copy even if the result is already z, since a fallback to upstream layers returns a new tensor.
        return z.copy_(layers(self, z.bfloat16(), *args, wide=z, **keywords))

    return call


def install() -> None:
    from openfold3.core.model.latent.base_stacks import MSAStack
    from openfold3.core.model.latent.msa_module import MSAModuleStack
    from openfold3.core.model.latent.pairformer import PairFormerStack
    from openfold3.core.model.layers.msa import MSAPairWeightedAveraging

    msa, msa_blocks_of = MSAStack.forward, MSAStack._prep_blocks
    blocks_of, logits_of = PairFormerStack._prep_blocks, MSAPairWeightedAveraging._prep_inputs

    @functools.wraps(msa)
    def forward(self, m, z, *args, **keywords):
        if not (isinstance(self, MSAModuleStack) and takes(z, keywords.get("inplace_safe"))):
            return msa(self, m, z, *args, **keywords)
        return run_widened(lambda m, z: (None, msa(self, m, z, *args, **keywords)), m, z)[1]

    @functools.wraps(msa_blocks_of)
    def msa_blocks(self, m, z, *args, **keywords):
        # Use bfloat16 for chunk size tuning, which clones z and would lose the `_widened` attribute.
        return msa_blocks_of(self, m, z.bfloat16() if widened(z) else z, *args, **keywords)

    def in_turn(blocks, s, z):
        for block in blocks:
            s, z = block(s, z)
        return s, z

    @functools.wraps(blocks_of)
    def _prep_blocks(self, s, z, *args, **keywords):
        blocks = blocks_of(self, s, z, *args, **keywords)
        if not takes(z, keywords.get("inplace_safe")):
            return blocks
        return [functools.partial(run_widened, functools.partial(in_turn, blocks))]

    @functools.wraps(logits_of)
    def _prep_inputs(self, z, mask=None):
        if not widened(z) or self.linear_z.weight.dtype != torch.float32:
            return logits_of(self, z, mask)
        with torch.autocast("cuda", enabled=False):
            return logits_of(self, z.float(), mask)

    MSAStack.forward, MSAStack._prep_blocks = forward, msa_blocks
    PairFormerStack._prep_blocks, MSAPairWeightedAveraging._prep_inputs = _prep_blocks, _prep_inputs
    trunk_graph.REDO = lambda z: takes(z, True) and overflowed(z)
    if model := sys.modules.get("openfold3.projects.of3_all_atom.model"):
        model.OpenFold3.run_trunk = checked_at_end(model.OpenFold3.run_trunk)


def install_without_kernels() -> None:
    """Do the same with upstream's pair layers, which accept a float16 z but don't keep its mark."""
    from openfold3.core.model.latent.base_blocks import PairBlock

    layers = PairBlock.forward

    @functools.wraps(layers)
    def forward(self, z, *args, **keywords):
        out = layers(self, z, *args, **keywords)
        return widen(out) if widened(z) else out

    PairBlock.forward = forward
    install()
