# Restates code from vortex's model.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): pipelines the blocks across two GPUs.
"""Two-GPU pipelined forward for Evo 2 40B across vortex's layer split."""

from __future__ import annotations


def make_pipelined_forward_windows(m):
    """Build a forward that pipelines single-sequence micro-batches across two GPUs.

    The forward returns a list of per-sequence [1, L, V] logits on the first GPU. Callers must pass
    `n_chunks == ids.shape[0]` so that each chunk holds one sequence.
    """
    import torch

    devs = sorted({str(d) for d in m.block_idx_to_device.values()}, key=lambda d: torch.device(d).index)
    assert len(devs) == 2, f"pipelining requires exactly two GPUs, got {devs}"
    stages = [[i for i in range(len(m.blocks)) if str(m.block_idx_to_device[i]) == d] for d in devs]
    assert (
        stages[0] == list(range(0, 25))
        and stages[1] == list(range(25, 50))
        and str(m.block_idx_to_device[0]) == devs[0]
    ), stages
    d0, d1 = torch.device(devs[0]), torch.device(devs[1])
    s0, s1, s0h = torch.cuda.Stream(device=d0), torch.cuda.Stream(device=d1), torch.cuda.Stream(device=d0)

    def fwd(ids, n_chunks):
        chunks = ids.chunk(n_chunks, dim=0)
        outs = []
        c0, c1 = torch.cuda.current_stream(d0), torch.cuda.current_stream(d1)
        # Order our streams after the caller's pending work, including its writes to `ids`.
        s0.wait_stream(c0)
        s0h.wait_stream(c0)
        s1.wait_stream(c1)
        with torch.inference_mode():
            with torch.cuda.stream(s0), torch.cuda.stream(s1):
                for c in chunks:
                    with torch.cuda.device(d0):
                        x = m.embedding_layer(c)
                        for bi in stages[0]:
                            x, _ = m.blocks[bi](x, inference_params=None, padding_mask=None)
                    with torch.cuda.device(d1):
                        x = x.to(d1, non_blocking=True)
                        for bi in stages[1]:
                            x, _ = m.blocks[bi](x, inference_params=None, padding_mask=None)
                    # Use a separate stream so that copying back doesn't stall the first stage.
                    with torch.cuda.device(d0), torch.cuda.stream(s0h):
                        x = x.to(d0, non_blocking=True)
                        x = m.norm(x)
                        x = m.unembed(x)
                        outs.append(x)
            torch.cuda.synchronize(d0)
        return outs

    info = {
        "devices": devs,
        "stages": {d: [st[0], st[-1], len(st)] for d, st in zip(devs, stages)},
        "streams": {"stage0": f"{devs[0]} s0", "stage1": f"{devs[1]} s1", "head": f"{devs[0]} s0h"},
        "form": "windows (per-window outputs, no cat)",
    }
    return fwd, info
