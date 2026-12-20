# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Compute gradients by rerunning upstream, as the optimized kernels have no backward pass."""

import torch

from . import _changes

ADVICE = "Call requires_grad_() on the model's input, so that the original code runs the call from the start."


def _weights(runner, name: str) -> list:
    if name != "forward":
        unused = {id(p) for p in runner.model.final_joined_convs.parameters()}
        return [p for p in runner.watch.tensors if p.requires_grad and id(p) not in unused]
    heads = filter(None, map(runner.model._modules.get, ("human_head", "mouse_head")))
    return [p for p in (*runner.watch.tensors, *(p for head in heads for p in head.parameters())) if p.requires_grad]


def possible(runner, name: str) -> bool:
    """Return whether the method has trainable weights and no hook expects gradients in backward."""
    return bool(_weights(runner, name)) and not any(
        p._backward_hooks or p._post_accumulate_grad_hooks for p in _weights(runner, "forward")
    )


def _tuple(out) -> tuple:
    return out if isinstance(out, tuple) else (out,)


def _samples(out) -> list:
    return [y.detach()[:, ::13, ::61].to(torch.float32, copy=True) for y in _tuple(out)]


class _Later(torch.autograd.Function):
    @staticmethod
    def forward(ctx, outputs, again, *weights):
        ctx.again = again
        ctx.set_materialize_grads(False)
        return outputs.pop()

    @staticmethod
    def backward(ctx, *grads):
        if torch.is_grad_enabled() or not torch.autograd._is_checkpoint_valid() or _changes.intercepted():
            raise RuntimeError(f"flashzoi-opt only supports a plain backward() after an optimized call. {ADVICE}")
        # Rerun upstream after this backward pass ends, as the pass may need the float16 weights.
        torch.autograd.Variable._execution_engine.queue_callback(lambda: ctx.again(grads))
        return (None,) * len(ctx.needs_input_grad)


def with_gradients(runner, name: str, x, options: dict, out):
    """Attach `out` to the model's weights in the autograd graph."""
    from borzoi_pytorch import Borzoi

    model, x, samples = runner.model, x.clone(), _samples(out)
    weights = _weights(runner, name)

    def state():
        return [(id(p), p._version) for p in _weights(runner, name)]

    def again(grads):
        with _changes.LOCK:
            same = not model.training and state() == before and (runner.closed or runner.paused or runner.watch.holds())
            for attached in filter(None, [vars(model).get("_flashzoi_kit_runner")]):
                attached.close()
            if "_flashzoi_original" not in vars(model):
                _changes.leave(model, "a backward pass needs the weights' gradients")
        for p in model.parameters():
            if p.grad is not None:
                p.grad = p.grad.to(p.dtype)
        if same:
            with torch.enable_grad(), torch.autocast("cuda", torch.float16, cache_enabled=False):
                ys = _tuple(getattr(Borzoi, name)(model, x, **options))
            same = all(
                a.shape == b.shape and not (a - b).norm() > 0.01 * b.norm() for a, b in zip(_samples(ys), samples)
            )
        if not same:
            raise RuntimeError(f"The model changed between an optimized call and its backward pass. {ADVICE}")
        if pairs := [(y, g) for y, g in zip(ys, grads) if g is not None and y.requires_grad]:
            torch.autograd.backward(*zip(*pairs))

    before = state()
    out = _Later.apply([out], again, *weights)
    if isinstance(out, tuple) and not any(p.requires_grad for p in runner.watch.tensors):
        return out[0], out[1].detach()  # Only a head is trainable, and the embeddings don't depend on it.
    return out
