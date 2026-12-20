"""Run the ESMFold2-Experimental confidence head under bf16 autocast.

Floating outputs are cast back to float32. Use only in `fast` or `big` modes.
"""

from __future__ import annotations

import types

import torch


def _cast_back(out):
    if torch.is_tensor(out):
        return out.float() if out.is_floating_point() and out.dtype != torch.float32 else out
    if isinstance(out, dict):
        return {k: _cast_back(v) for k, v in out.items()}
    if isinstance(out, (list, tuple)):
        return type(out)(_cast_back(v) for v in out)
    return out


def _bf16_forward(self, *args, **kw):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = self._bc_orig_forward(*args, **kw)
    return _cast_back(out)


def enable(model) -> bool:
    head = getattr(model, "confidence_head", None)
    if head is None:
        return False
    if not hasattr(head, "_bc_orig_forward"):
        head._bc_orig_forward = head.forward
        head.forward = types.MethodType(_bf16_forward, head)
    return True


def disable(model) -> None:
    head = getattr(model, "confidence_head", None)
    if head is None:
        return
    if hasattr(head, "_bc_orig_forward"):
        if vars(head).get("forward") is not None and getattr(head.forward, "__func__", None) is not _bf16_forward:
            raise RuntimeError(
                'ef2_bf16_confidence.disable: another optimization wrapped confidence_head.forward after '
                'enable(). Disable that one first'
            )
        del head.forward  # Restore the class's forward.
        del head._bc_orig_forward
