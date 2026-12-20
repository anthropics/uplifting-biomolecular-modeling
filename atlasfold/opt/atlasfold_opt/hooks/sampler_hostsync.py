# Parts are from AtlasFold's diffusion_head.py and random_augment.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): avoids per-step host syncs.
"""Run DiffusionHead.sample without its per-step host syncs.

The `sample` below is `atlasfold.model.network.diffusion_head:DiffusionHead.sample`
(diffusion_head.py L283-373), restated with only two changes. Upstream reads `mask.any()` on the
host in do_centering (utils/geometry/random_augment.py L91) and get_center (L47), called each step
from random_augmentation (diffusion_head.py L382, also restated here), though the mask from L317 is
constant. It also uploads a c_noise scalar each step in run_step (L340). Here `mask.any()` is read
once per call and used inside do_centering / get_center (otherwise copied verbatim), and all c_noise
values are uploaded at once as a table. Outputs are bit-identical to upstream under `--det 1`.

This must be the innermost patch of DiffusionHead.sample.
"""

from __future__ import annotations

import math
import os
from typing import Dict

import torch

from opt_core.counters import Ledger

from . import Installed, rebind

NAME = "LOCAL.atlasfold.sampler_hostsync"
IMPL = "schedule-table+mask-once"
ENV_SWITCH = "AFO_SAMPLER_HOSTSYNC"
EXPECTED = ("disabled",)
T_HEAD = "atlasfold.model.network.diffusion_head"
T_RA = "atlasfold.utils.geometry.random_augment"
SOURCE_SHA256 = {  # Expected SHA-256 hashes of the upstream source restated below (atlasfold v1.0.0, in stock/src).
    "DiffusionHead.sample": ("3ed3e7037c73d38f7791898487555ecc0ccadb042441817b6815b6b0b6e375b0",),
    "DiffusionHead.random_augmentation": ("4e966d08000b18b603160566033fcf26e25ff046de6cf3d63d32781245522737",),
    "do_centering": ("26fb8eb0d2fb48c2c7b818be5cfcbd0cfbcf87473297e9cf86dc9c7188098034",),
    "get_center": ("6db549d460bc2ea0f4a30d5bea791f4b5156627eb555c65cacb3926d2bd789ab",),
}
STOCK_SYNCS_PER_STEP = 3


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_SWITCH, "1")).strip() not in ("0", "off", "false", "no")


def _get_center(coords: torch.Tensor, mask: torch.Tensor, any_mask: bool) -> torch.Tensor:
    """Compute random_augment.get_center (torch branch, L32-68) with a precomputed `mask.any()`."""
    if not any_mask:
        raise ValueError("Mask has no True values; cannot compute center.")
    assert isinstance(mask, torch.Tensor)
    assert coords.dtype == torch.float32
    # Sanitize coords
    safe_coords = coords.masked_fill(~mask[..., None], 0.0)
    total_mass = mask.sum(-1, keepdim=True).clamp(1)
    center = torch.sum(safe_coords, dim=-2, keepdim=True) / total_mass[..., None]
    return center


def _do_centering(coords: torch.Tensor, mask: torch.Tensor, any_mask: bool, mask_to_zero: bool = True) -> torch.Tensor:
    """Apply random_augment.do_centering (L70-102) with a precomputed `mask.any()`."""
    assert coords.ndim == mask.ndim + 1
    assert coords.ndim >= 2
    if not any_mask:
        # If no positions are masked, return coords as is
        return coords
    center_pos = _get_center(coords, mask, any_mask)  # shape (*, 1, 3)
    centered_coords = coords - center_pos
    if mask_to_zero:
        centered_coords[~mask] = 0.0
    return centered_coords


def _random_augmentation(coords: torch.Tensor, mask: torch.Tensor, any_mask: bool) -> torch.Tensor:
    """Apply DiffusionHead.random_augmentation (diffusion_head.py L375-391) verbatim, but with a
    precomputed `mask.any()`.
    """
    from atlasfold.utils.geometry.random_augment import random_rotations_torch

    B, N, L, _, _ = coords.shape
    coords = coords.view(B, N, L * 14, 3)
    mask = mask.view(B, -1, L * 14)

    with torch.autocast(coords.device.type, enabled=False):
        coords = _do_centering(coords, mask, any_mask, mask_to_zero=False)

        R = random_rotations_torch((N,), coords.device)  # [N, 3, 3]
        coords = coords @ R.unsqueeze(0)  # [B, N, L*14, 3]

        noise = torch.randn((1, N, 1, 3), device=coords.device)  # [1, N, 1, 3]
        coords.add_(noise)

        # Mask out
        coords.masked_fill_(~mask[..., None], 0.0)
    return coords.view(B, N, L, 14, 3)


def schedule(config) -> Dict[str, list]:
    """Return sigmas and per-step t_hat as computed in diffusion_head.py L356-359."""
    sigmas = config.get_sigmas()
    t_hats = []
    for step in range(1, config.num_steps + 1):
        sigma_tm, sigma_t = sigmas[step - 1], sigmas[step]
        gamma = config.gamma_0 * (sigma_t > config.gamma_min)
        t_hat: float = sigma_tm * (1 + gamma)
        t_hats.append(t_hat)
    return {"sigmas": sigmas, "t_hats": t_hats}


# Below is the roll-out, restated from diffusion_head.py.
def make_sample(stock_sample, ledger: Ledger):
    from atlasfold.model.network.diffusion_head import SamplingConfig

    def sample(self, batch, s, z, num_samples: int = 1, config=None):
        """Run DiffusionHead.sample (diffusion_head.py L283-373) with host syncs hoisted out of the loop."""
        if not enabled():
            ledger.fallback("disabled")
            ledger.count("rollouts")
            return stock_sample(self, batch, s, z, num_samples, config)
        config = SamplingConfig() if config is None else config
        device = s.device

        B, L = batch["aatype_int"].shape
        N = num_samples
        mask = batch["atom14_mask"].unsqueeze(1)  # (B, 1, L, 14)

        def sample_noise() -> torch.Tensor:
            """Sample noise with synchronized randomness across different inputs.
            This ensures that the resulting coordinates are the same regardless of
            batch size.
            """
            return torch.randn(
                size=(1, N, L, 14, 3), device=device, dtype=torch.float32
            ).expand(B, -1, -1, -1, -1)  # (B, N, L, 14, 3)

        # Get noise schedule
        sched = schedule(config)
        sigmas: list[float] = sched["sigmas"]
        sigma_0 = sigmas[0]

        x = sigma_0 * sample_noise()  # (B, N, L, 14, 3)
        x.masked_fill_(~mask[..., None], 0.0)  # apply atom mask

        # Compute time-independent variables
        # Algorithm 20 Line 1: DiffusionConditioning
        pair_bias = self.pair_conditioning(batch, z)
        del z

        # Upload all c_noise values at once, with the same fp32 rounding as upstream.
        # [steps, 1, 1]
        c_noise_table = torch.tensor([self.c_noise(t_hat) for t_hat in sched["t_hats"]], device=device).view(-1, 1, 1)
        # The mask is constant across steps, so read `mask.any()` once.
        any_mask = bool(mask.view(B, -1, L * 14).any())
        ledger.count("host_syncs", 1)

        def run_step(x_noisy: torch.Tensor, t_hat: float, k: int) -> torch.Tensor:
            c_noise = c_noise_table[k]  # Upstream uploads this value each step (diffusion_head.py L340).
            # Algorithm 20 Line 1: DiffusionConditioning
            single_cond = self.single_conditioning(batch, s, c_noise)
            return self.inference_step(
                batch,
                x_noisy,
                t_hat,
                single_cond,
                pair_bias,
                chunk_size=config.chunk_size,
            )

        # Gradually denoise
        for step in range(1, config.num_steps + 1):
            # Apply centering and random augmentation.
            x = _random_augmentation(x, mask, any_mask)
            sigma_tm, sigma_t = sigmas[step - 1], sigmas[step]

            gamma = config.gamma_0 * (sigma_t > config.gamma_min)
            t_hat: float = sigma_tm * (1 + gamma)

            # Add noise
            noise_var: float = config.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            eps = math.sqrt(noise_var) * sample_noise()  # (B, N, L, 14, 3)
            eps.masked_fill_(~mask[..., None], 0.0)  # apply atom mask
            x_noisy = x + eps

            # Denoise
            x_denoised = run_step(x_noisy, t_hat, step - 1)

            delta = (x_noisy - x_denoised) / t_hat
            dt = sigma_t - t_hat
            x = x_noisy + config.step_scale * dt * delta
        ledger.count("rollouts")
        ledger.count("steps", config.num_steps)
        ledger.count("host_syncs_avoided", STOCK_SYNCS_PER_STEP * config.num_steps - 1)
        ledger.serve(f"L{L}xB{B}")
        return x

    sample.__qualname__ = "DiffusionHead.sample[atlasfold_opt:sampler_hostsync]"
    return sample


def source_check() -> Dict[str, str]:
    """Return {name: hash} for restated functions whose upstream source hash is unexpected."""
    import importlib
    from opt_core.diffusion_loop.source_guard import source_sha256

    H = importlib.import_module(T_HEAD)
    RA = importlib.import_module(T_RA)
    funcs = {
        "DiffusionHead.sample": H.DiffusionHead.sample,
        "DiffusionHead.random_augmentation": H.DiffusionHead.random_augmentation,
        "do_centering": RA.do_centering,
        "get_center": RA.get_center,
    }
    bad = {}
    for fn, f in funcs.items():
        while hasattr(f, "__wrapped_stock__"):
            f = f.__wrapped_stock__
        try:
            d = source_sha256(f)
        except Exception as e:  # noqa: BLE001
            d = f"unreadable:{type(e).__name__}"
        if d not in SOURCE_SHA256[fn]:
            bad[fn] = d
    return bad


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        H = importlib.import_module(T_HEAD)
    except Exception as e:  # noqa: BLE001
        return Installed("sampler_hostsync", False, reason=f"import:{type(e).__name__}")
    head_cls = H.DiffusionHead
    cur = head_cls.sample
    if hasattr(cur, "__wrapped_stock__") or getattr(cur, "__qualname__", "") != "DiffusionHead.sample":
        return Installed(
            "sampler_hostsync", False, reason=f"not_innermost:{getattr(cur, '__qualname__', type(cur).__name__)}"
        )
    bad = source_check()
    if bad:
        return Installed("sampler_hostsync", False, reason="source:" + "+".join(sorted(bad)), facts={"digests": bad})
    ledger = Ledger(NAME, impl=IMPL, origin="kit", expected=EXPECTED)
    for k in ("rollouts", "steps", "host_syncs", "host_syncs_avoided"):
        ledger.set(k, 0)
    ledger.set("stock_syncs_per_step", STOCK_SYNCS_PER_STEP)
    stock_sample = cur
    rebind(head_cls, "sample", make_sample(stock_sample, ledger), stock_sample)

    def restore() -> None:
        if getattr(head_cls.sample, "__wrapped_stock__", None) is stock_sample:
            head_cls.sample = stock_sample

    def line():
        ev = {}
        if not enabled():
            ev["switch"] = f"{ENV_SWITCH}=0"
        return ledger.line(tag, **ev)

    def gate():
        return ledger.gate(require_served=False) if not enabled() else ledger.gate()

    return Installed(
        "sampler_hostsync", True, lines=[line], gates=[gate], facts={"impl": IMPL, "ledger": ledger, "restore": restore}
    )
