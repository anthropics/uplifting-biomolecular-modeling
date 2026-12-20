# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep the sampler's caches and CUDA graph while user code changes only positions and noise."""

from __future__ import annotations

import functools
import re
import sys

from .. import changes, of3_guard, of3_scripts, of3_users_code
from ..gates import part_in_turn
from ..precision.policy import numerics_signature
from . import rollout_memo

EACH_STEP, MASKS, OF_TRUNK = ("xl_noisy", "t"), ("token_mask", "atom_mask"), ("si_input", "si_trunk", "zij_trunk")
UNREAD = ("msa", "template", "has_deletion", "deletion_value")
OTHER_PACKAGE = re.compile(r"-packages/(?!(openfold3|openfold3\w*_opt|opt_core|torch|deepspeed|cuequivariance\w*)/)")


def _usual(module, given: dict) -> bool:
    import torch

    batch, x, t, hooks = *map(given.get, ("batch", *EACH_STEP)), torch.nn.modules.module
    return (
        type(batch) is dict
        and type(x) is type(t) is torch.Tensor
        and (x.dim(), x.dtype, t.dim(), t.device) == (4, torch.float32, 0, x.device)
        and all(given.get(name) is batch[name] for name in MASKS)
        and all(one.layout == torch.strided for one in filter(torch.is_tensor, batch.values()))
        and not any(torch.is_tensor(given[name]) for name in given.keys() - {*EACH_STEP, *MASKS, *OF_TRUNK})
        and not (torch.is_grad_enabled() or module.training)
        and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.float32)
        and not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks)
        and not (torch._C._len_torch_function_stack() or torch._C._len_torch_dispatch_stack())
    )


def _runs_no_other_code(forward, module) -> bool:
    import torch

    if any(callable(x) or torch.is_tensor(x) for name, x in vars(module).items() if "forward" not in name):
        return False
    if not of3_users_code.own(forward, seen := set()) or of3_users_code.changed(*module.children(), seen=seen):
        return False
    return not any(map(OTHER_PACKAGE.search, {function.__code__.co_filename for function in seen}))


@functools.lru_cache(None)
def _warn_once() -> None:
    print(
        "[opt_core] WARNING: your code runs between sampler steps. If it patches a function between steps, the patch "
        "may be ignored. Use off mode in that case.",
        file=sys.stderr,
        flush=True,
    )


class Steps:
    """Run the diffusion steps of one sampler call, reusing work between steps."""

    def __init__(self, sampler):
        self.sampler, self.epoch, self.state, self.run = sampler, None, None, None
        self.caches = list(filter(None, (rollout_memo, sys.modules.get("of3t_paircache"))))

    def begin(self, forward, module) -> None:
        import torch

        _warn_once()
        layers = self.layers = of3_users_code.layers_of(module)
        of3_scripts.renew(layers)
        of3_guard._release(*of3_guard.OF_SAMPLER)
        self.weights = [*module.parameters(), *module.buffers()]
        self.kept, self.run = {}, functools.partial(forward, module)
        of3_guard._hold_random_state(self.weights[0].device)
        rollout_memo._on_first_sampler_call()
        for cache, args in zip(self.caches, ([self.sampler], [])):
            # Set up each cache here, since a user's own sampling loop does not.
            cache._enter_rollout(*args), cache._exit_rollout()
            cache._EPOCH["n"] += 1
        if rollout_memo.graphs_active() and torch.cuda.get_allocator_backend() != "cudaMallocAsync":
            # Give GraphedStep the module's attributes without the module, so its hooks do not run.
            vars(self.run).update(module._modules, parameters=module.parameters, buffers=module.buffers)
            graphed = sys.modules["of3_graphs"].GraphedStep(self.run)
            # DeepSpeed kernels can't be captured, and replays overwrite the output.
            self.run = lambda token_mask, atom_mask, **given: graphed(
                **{**given, "use_deepspeed_evo_attention": False}
            ).clone()

    def end(self) -> None:
        if self.run:
            self.run = self.kept = self.inputs = self.snapshot = None
            of3_guard._release(*of3_guard.OF_SAMPLER)
        self.state = None

    def __call__(self, forward, module, given: dict):
        """Return the step's output, or None if it must run in full."""
        import torch

        first, self.epoch = self.epoch != rollout_memo.epoch(), rollout_memo.epoch()
        if not ((first or self.state) and module is self.sampler.diffusion_module and _usual(module, given)):
            return self.end()
        inputs = {name: x for name, x in given["batch"].items() if torch.is_tensor(x) and not name.startswith(UNREAD)}
        inputs.update({name: x for name, x in given.items() if name not in ("batch", *EACH_STEP)})
        if first:
            if not _runs_no_other_code(forward, module):
                return self.end()
            self.begin(forward, module)
        elif not (of3_users_code.same([*inputs.values()], self.inputs) and self.snapshot.holds()):
            return self.end()
        # Checksum inputs to detect in-place changes, in chunks to avoid copying the whole pair tensor at once.
        pieces = [piece for x in filter(torch.is_tensor, inputs.values()) for piece in x.reshape(-1).split(1 << 24)]
        state = [
            id(module),
            changes.sums(self.weights + pieces),
            [w.data_ptr() for w in self.weights],
            given["xl_noisy"].shape,
            numerics_signature(torch),
            torch.is_inference_mode_enabled(),
            [*inputs],
        ]
        if not first and state != self.state:
            return self.end()
        # Clear state first, as a failed step can leave caches partly filled.
        self.epoch, self.state = rollout_memo.epoch(), None
        for cache in self.caches:
            cache._EPOCH["depth"] += 1
        try:
            with of3_users_code.marked(False, self.kept), of3_scripts.marked(fused=True, passed=True):
                made = self.run(**given)
            if first:  # Take the snapshot after the first step, which adds the kit's own caches to the layers.
                self.inputs, self.snapshot = [*inputs.values()], of3_users_code.Snapshot(self.layers)
            self.state = state
            return made
        finally:
            for cache in self.caches:
                cache._EPOCH["depth"] -= 1


def install(sampler_class, module_class) -> None:
    inherited = lambda sampler, /, *args, **keywords: super(sampler_class, sampler).__call__(*args, **keywords)
    call, forward, steps = vars(sampler_class).get("__call__", inherited), module_class.forward, None

    def sample(sampler, /, *args, **keywords):
        nonlocal steps
        if steps or not rollout_memo.users_on():
            return call(sampler, *args, **keywords)
        mine = steps = Steps(sampler)
        try:
            return call(sampler, *args, **keywords)
        finally:
            steps = None
            mine.end()

    @functools.wraps(forward)
    def step(module, *args, **given):
        if steps and of3_users_code.steered() and not args:
            if (made := steps(forward, module, given)) is not None:
                return made
        elif steps:
            steps.end()  # Later rollouts without user code must not replay the captured CUDA graph.
        return forward(module, *args, **given)

    sampler_class.__call__, module_class.forward = part_in_turn(sample), part_in_turn(step)
