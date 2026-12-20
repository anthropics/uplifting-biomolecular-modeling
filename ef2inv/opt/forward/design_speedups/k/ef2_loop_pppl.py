# Parts are from cookbook/tutorials/binder_design.py in Biohub's esm.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): the loss makes fewer host syncs.
"""ESMC pseudo-perplexity loss with fewer host synchronizations.

Follows the upstream cookbook (binder_design.py `compute_esmc_pseudoperplexity_nll`, l.853-947,
Algorithm 14). Aims for outputs and random numbers identical to upstream's.

The score mask is cached once per design, in `build_gradient_mask`. A script's changed mask is read
again. Under the kit's command it raises an error, which on CUDA is deferred to the next call.

The ESMC transformer / lm_head calls are the cookbook's own lines.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_ATTR = "_ef2_loop_pppl"


class _PPPL:
    def __init__(self, BD):
        self.BD = BD
        self.orig = BD.compute_esmc_pseudoperplexity_nll
        self.orig_bgm = BD.build_gradient_mask
        tok = BD.ESMCTokenizer()
        self.cls_id, self.eos_id = int(tok.cls_token_id), int(tok.eos_token_id)
        self.memo = {}  # (B, L, device) -> score mask, per-row positions and counts.
        self.check = None  # (pinned flag, event) from the previous call's mask check.
        self.flag_host = None
        self.stats = dict(served=0, first_read=0, checked=0, designs=0)

    def build_gradient_mask(self, *args, **kw):
        gm = self.orig_bgm(*args, **kw)
        if torch.is_tensor(gm) and gm.dim() >= 2:
            self._memoise(gm.sum(dim=-1) > 0)  # Score mask, as computed in upstream's run_step l.1085.
            self.stats["designs"] += 1
        return gm

    def _memoise(self, score_mask):
        sm = score_mask.to(dtype=torch.bool)
        if sm.ndim == 1:
            sm = sm.unsqueeze(0)
        host = sm.cpu()  # Blocks until the stream drains.
        pos = [row.nonzero(as_tuple=False).flatten() for row in host]
        ent = dict(mask=sm.clone(), pos=[p.to(sm.device) for p in pos], n=[int(p.numel()) for p in pos])
        self.memo[(sm.shape[0], sm.shape[1], sm.device)] = ent
        return ent

    def _read_check(self):
        if self.check is None:
            return
        flag, ev = self.check
        self.check = None
        ev.synchronize()
        self.stats["checked"] += 1
        if int(flag.item()) != 0:
            raise RuntimeError(
                'ef2_loop_pppl: the score mask changed during the design, and the previous call used the old one. '
                'Add ef2_loop_pppl to MODEL_OPT_LEVERS_OFF'
            )

    def __call__(self, esmc_model, binder_design, score_mask, batch_size: int = 4, n_passes: int = 4):
        BD = self.BD
        self._read_check()
        device = binder_design.device
        lm_vocab_size = esmc_model.config.vocab_size
        model_dtype = esmc_model.esmc.embed.weight.dtype

        target_esm = binder_design @ BD._folding_trunk_to_lm_aa_vocab_matrix(device)
        input_esm = BD._straight_through(BD._one_hot_from_probs(target_esm), target_esm)
        input_ids = torch.zeros(
            (binder_design.size(0), binder_design.size(1) + 2, lm_vocab_size), dtype=model_dtype, device=device
        )
        input_ids[:, 0, self.cls_id] = 1
        input_ids[:, -1, self.eos_id] = 1
        input_ids[:, 1:-1, 4:24] = input_esm.to(model_dtype)

        if score_mask.ndim == 1:
            score_mask = score_mask.unsqueeze(0).expand(binder_design.size(0), -1)
        elif score_mask.shape != binder_design.shape[:2]:
            raise ValueError(
                f"Expected score_mask with shape {(binder_design.size(0), binder_design.size(1))}, got "
                f"{tuple(score_mask.shape)}"
            )
        score_mask = score_mask.to(device=device, dtype=torch.bool)
        ent = self.memo.get((score_mask.shape[0], score_mask.shape[1], score_mask.device))
        if ent is None or not (getattr(BD, "_FROM_COMMAND", False) or torch.equal(score_mask, ent["mask"])):
            self.stats["first_read"] += 1
            ent = self._memoise(score_mask)

        mask_token = torch.zeros(lm_vocab_size, dtype=model_dtype, device=device)
        mask_token[esmc_model.config.mask_token_id] = 1
        esmc = esmc_model.esmc

        all_masked_sequences, all_gathers = [], []
        rows = torch.arange(n_passes, device=device)[:, None]
        for batch_idx in range(binder_design.size(0)):
            position_indices, num_positions = ent["pos"][batch_idx], ent["n"][batch_idx]
            if num_positions == 0:
                raise ValueError("ESMC pseudoperplexity score mask selected zero positions.")
            num_masked = max(1, math.ceil(BD.ESMC_MASK_FRACTION * num_positions))
            # Same shape as upstream, so the same random numbers are drawn.
            random_scores = torch.rand((n_passes, num_positions), device=device)
            masked_offsets = random_scores.topk(num_masked, dim=-1, largest=False).indices
            cols = position_indices[masked_offsets]  # [n_passes, num_masked]
            pass_masks = torch.zeros((n_passes, binder_design.size(1)), dtype=torch.bool, device=device)
            pass_masks[rows, cols] = True
            masked_sequences = input_ids[batch_idx : batch_idx + 1].repeat(n_passes, 1, 1)
            # Same result as upstream's in-place mask_token assignment.
            masked_sequences = torch.where(F.pad(pass_masks, (1, 1))[:, :, None], mask_token, masked_sequences)
            all_masked_sequences.append(masked_sequences)
            # Sort columns so `nlls[r, c]` matches the order of upstream's `nlls[pass_masks]`.
            all_gathers.append((rows, cols.sort(dim=-1).values))

        logit_chunks = []
        masked_sequence_rows = torch.cat(all_masked_sequences, dim=0)
        for start in range(0, masked_sequence_rows.size(0), batch_size):
            chunk = masked_sequence_rows[start : start + batch_size]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hidden, *_ = esmc.transformer(
                    chunk @ esmc.embed.weight.to(chunk.dtype),
                    sequence_id=None,
                    layers_to_collect=[],
                    output_attentions=False,
                )
                logit_chunks.append(esmc_model.lm_head(hidden))
        logits = torch.cat(logit_chunks, dim=0)

        losses = []
        for batch_idx, (r, c) in enumerate(all_gathers):
            start = batch_idx * n_passes
            stop = start + n_passes
            target_weights = target_esm[batch_idx]
            log_probs = logits[start:stop].log_softmax(dim=-1)[:, 1:-1, 4:24]
            nlls = -(log_probs * target_weights.to(log_probs.dtype).unsqueeze(0)).sum(dim=-1)
            losses.append(nlls[r, c].reshape(-1).mean())
        out = torch.stack(losses, dim=0)

        # Compare the caller's mask with the memoized mask without blocking.
        flag = (score_mask != ent["mask"]).any().to(torch.int32)
        if self.flag_host is None:
            self.flag_host = torch.empty((), dtype=torch.int32, pin_memory=device.type == "cuda")
        self.flag_host.copy_(flag, non_blocking=True)
        ev = torch.cuda.Event() if device.type == "cuda" else None
        if ev is not None:
            ev.record()
            self.check = (self.flag_host, ev)
        elif int(self.flag_host.item()) != 0:
            raise RuntimeError('ef2_loop_pppl: the score mask changed during the design')
        self.stats["served"] += 1
        return out


def enable(BD) -> _PPPL:
    cur = getattr(BD, _ATTR, None)
    if cur is not None:
        return cur
    lever = _PPPL(BD)
    setattr(BD, _ATTR, lever)
    BD.compute_esmc_pseudoperplexity_nll = lever
    BD.build_gradient_mask = lever.build_gradient_mask
    return lever


def disable(BD) -> None:
    lever = getattr(BD, _ATTR, None)
    if lever is None:
        return
    if BD.compute_esmc_pseudoperplexity_nll is lever:
        BD.compute_esmc_pseudoperplexity_nll = lever.orig
    if getattr(BD.build_gradient_mask, "__self__", None) is lever:
        BD.build_gradient_mask = lever.orig_bgm
    lever._read_check()
    delattr(BD, _ATTR)


def stats(BD) -> dict:
    lever = getattr(BD, _ATTR, None)
    if lever is None:
        return dict(served=0, first_read=0, checked=0, designs=0)
    lever._read_check()
    return dict(lever.stats)
