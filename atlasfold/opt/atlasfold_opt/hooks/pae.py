"""Compute PAE and pTM one sample at a time in the AtlasFold monomer confidence head.

Upstream keeps fp32 PAE logits for all samples at once. This patch reduces each sample's logits
right away with upstream compute_pae and compute_ptm, so values are identical. The multimer head
is unchanged.
"""

from __future__ import annotations

import torch

from opt_core.counters import Ledger

from . import Installed

NAME = "LOCAL.atlasfold.pae_stream"


class StreamedPAE:
    """Placeholder for PAE logits that holds the already reduced PAE and pTM."""

    __slots__ = ("pae", "ptm", "mask_shape", "ndim", "shape")

    def __init__(self, pae: torch.Tensor, ptm: torch.Tensor, mask_shape):
        self.pae, self.ptm, self.mask_shape = pae, ptm, tuple(mask_shape)
        self.ndim = pae.dim() + 1  # Rank of the original PAE logits.
        self.shape = tuple(pae.shape) + (0,)

    def squeeze(self, dim):
        return self


def install(mode: str, tag: str, settings: dict):
    from atlasfold.model.network import confidence_head as CH
    from atlasfold.model.utils import confidence_metrics as CM
    from atlasfold.model.network.confidence_head import get_bin_centers, get_distogram
    from atlasfold.utils.torch_utils import get_context_dtype

    ledger = Ledger(NAME, impl="per-sample(compute_pae,compute_ptm)", origin="kit")
    stock_forward = CH.ConfidenceHead_Monomer.forward
    stock_compute_pae, stock_compute_ptm = CM.compute_pae, CM.compute_ptm

    def forward(self, batch, s, z, x_pred, kernel_backend="torch"):
        B, N, L, _, _ = x_pred.shape
        device = s.device
        dtype = get_context_dtype(device.type)
        s, z = s.to(dtype), z.to(dtype)
        aa_emb = self.embed_aa(batch["aatype"])
        z = z + aa_emb[:, :, None, :] + aa_emb[:, None, :, :]
        mask = batch["seq_mask"]
        distogram_boundaries = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1, device=device)
        pae_bin_centers = get_bin_centers(0.0, self.max_pae_error, self.num_pae_bins, device=device)
        mask_pred = mask.unsqueeze(1)  # Matches the mask that AtlasFold.inference builds from seq_mask.

        def single(coords):  # Same as upstream compute_confidences_single (confidence_head.py:277-304).
            s1 = s.clone()
            distogram = get_distogram(coords, batch["pseudo_beta"], distogram_boundaries)
            z1 = z + self.linear_distogram(distogram.to(z.dtype))
            _s, _ = self.single_stack(s1, z1.clone(), mask, kernel_backend)
            _, _z = self.pair_stack(None, z1.clone(), mask, kernel_backend)
            s2, z2 = _s.float(), _z.float()
            del _s, _z
            with torch.autocast(device.type, enabled=False):
                return {
                    "plddt": self.plddt_head(s2),
                    "experimentally_resolved": self.experimentally_resolved_head(s2),
                    "pae": self.pae_head(z2),
                }

        plddt_logits = torch.zeros(B, N, L, self.num_plddt_bins, device=device)
        exp_resolved_logits = torch.zeros(B, N, L, 37, device=device)
        pae = torch.zeros(B, N, L, L, device=device, dtype=torch.float32)
        ptm = torch.zeros(B, N, device=device, dtype=torch.float32)
        for i in range(N):
            logits = single(x_pred[:, i])
            if N == 1:  # Like upstream, skip the copy for a single sample.
                plddt_logits, exp_resolved_logits = (
                    logits["plddt"].unsqueeze(1),
                    logits["experimentally_resolved"].unsqueeze(1),
                )
            else:
                plddt_logits[:, i] = logits["plddt"]
                exp_resolved_logits[:, i] = logits["experimentally_resolved"]
            lg = logits.pop("pae").unsqueeze(1)  # [B, 1, L, L, bins] fp32
            with torch.autocast(device.type, enabled=False):
                pae[:, i : i + 1] = stock_compute_pae(lg, pae_bin_centers, mask_pred)
                ptm[:, i : i + 1] = stock_compute_ptm(lg, pae_bin_centers, mask_pred)
            del lg, logits
            ledger.serve("N%dxL%d" % (N, L))
        out = {
            "experimentally_resolved": {"logits": exp_resolved_logits},
            "plddt": {
                "logits": plddt_logits,
                "bin_centers": get_bin_centers(0.0, 1.0, self.num_plddt_bins, device=device),
            },
            "pae": {"logits": StreamedPAE(pae, ptm, mask_pred.shape), "bin_centers": pae_bin_centers},
        }
        return out

    def compute_pae(logits, bin_centers, mask, *a, **k):
        if isinstance(logits, StreamedPAE):
            if tuple(mask.shape) != logits.mask_shape:
                raise ValueError(
                    f"Mask shape {tuple(mask.shape)} does not match the streamed PAE mask {logits.mask_shape}."
                )
            return logits.pae
        return stock_compute_pae(logits, bin_centers, mask, *a, **k)

    def compute_ptm(logits, bin_centers, mask, *a, **k):
        if isinstance(logits, StreamedPAE):
            if tuple(mask.shape) != logits.mask_shape:
                raise ValueError(
                    f"Mask shape {tuple(mask.shape)} does not match the streamed PAE mask {logits.mask_shape}."
                )
            return logits.ptm
        return stock_compute_ptm(logits, bin_centers, mask, *a, **k)

    forward.__wrapped_stock__ = stock_forward
    CH.ConfidenceHead_Monomer.forward = forward
    CM.compute_pae, CM.compute_ptm = compute_pae, compute_ptm
    multimer_calls = [0]
    stock_multimer = getattr(getattr(CH, "ConfidenceHead_Multimer", None), "forward", None)
    if stock_multimer is not None:  # Wrap the multimer head only to count its calls.

        def forward_multimer(self, *a, **k):
            multimer_calls[0] += 1
            return stock_multimer(self, *a, **k)

        forward_multimer.__wrapped_stock__ = stock_multimer
        forward_multimer.__qualname__ = "ConfidenceHead_Multimer.forward[atlasfold_opt:pae_stream:passthrough]"
        CH.ConfidenceHead_Multimer.forward = forward_multimer

    def line():
        f = ledger.fields() if hasattr(ledger, "fields") else {}
        if multimer_calls[0] and not (f.get("served") or 0):
            return ledger.line(
                tag, state="skipped", reason=f"n/a:monomer_only(ConfidenceHead_Multimer_unchanged_x{multimer_calls[0]})"
            )
        return ledger.line(tag)

    def _restore():
        CH.ConfidenceHead_Monomer.forward = stock_forward
        CM.compute_pae, CM.compute_ptm = stock_compute_pae, stock_compute_ptm
        if stock_multimer is not None:
            CH.ConfidenceHead_Multimer.forward = stock_multimer

    return Installed(
        "pae_stream",
        True,
        lines=[line],
        gates=[ledger.gate],
        facts={"scope": "monomer-only", "multimer_calls": multimer_calls},
    )
