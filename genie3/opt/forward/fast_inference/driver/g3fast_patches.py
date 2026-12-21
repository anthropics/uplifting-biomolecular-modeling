# Parts are from Genie 3's tensor_utils.py, encode_utils.py, affine_utils.py and geo_utils.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): four functions
# are changed to avoid host syncs.
"""Replacements for parts of the Genie 3 denoiser that avoid host syncs.

Replaces `batched_gather`, `sinusoidal_encoding`, `quat_to_rot`, `_compute_frenet_frames` and the
pair embedder's `cond_group.max()` loop bound. Outputs match upstream for valid tokens.
"""

from __future__ import annotations

import inspect
import textwrap

import torch
import torch.nn.functional as F


def _batched_gather(data: torch.Tensor, inds: torch.Tensor, dim: int = 0, no_batch_dims: int = 0) -> torch.Tensor:
    ranges = []
    for i, s in enumerate(data.shape[:no_batch_dims]):
        r = torch.arange(s, device=inds.device)
        r = r.view(*(*((1,) * i), -1, *((1,) * (len(inds.shape) - i - 1))))
        ranges.append(r)
    remaining_dims = [slice(None) for _ in range(len(data.shape) - no_batch_dims)]
    remaining_dims[dim - no_batch_dims if dim >= 0 else dim] = inds
    ranges.extend(remaining_dims)
    return data[tuple(ranges)]


def _sinusoidal_encoding(v: torch.Tensor, N: int, D: int) -> torch.Tensor:
    import math

    k = torch.arange(1, D + 1, device=v.device)
    sin_div_term = N ** (2 * k / D)
    sin_div_term = sin_div_term.view(*((1,) * len(v.shape) + (len(sin_div_term),)))
    sin_enc = torch.sin(v.unsqueeze(-1) * math.pi / sin_div_term)
    cos_div_term = N ** (2 * (k - 1) / D)
    cos_div_term = cos_div_term.view(*((1,) * len(v.shape) + (len(cos_div_term),)))
    cos_enc = torch.cos(v.unsqueeze(-1) * math.pi / cos_div_term)
    enc = torch.zeros_like(sin_enc)
    enc[..., 0::2] = cos_enc[..., 0::2]
    enc[..., 1::2] = sin_enc[..., 1::2]
    return enc


_QTR_CACHE = {}


def _quat_to_rot(quat: torch.Tensor) -> torch.Tensor:
    from genie3.generation.utils import affine_utils as au

    key = (quat.device, quat.dtype)
    m = _QTR_CACHE.get(key)
    if m is None:
        m = au._qtr_mat.to(device=quat.device)
        _QTR_CACHE[key] = m
    quat = quat[..., None] * quat[..., None, :]
    shaped_qtr_mat = m.view((1,) * len(quat.shape[:-2]) + (4, 4, 3, 3))
    quat = quat[..., None, None] * shaped_qtr_mat
    return torch.sum(quat, dim=(-3, -4))


def _compute_frenet_frames(
    token_mask,
    trans_mask,
    rot_mask,
    trans_atom_positions,
    rot_catom_positions,
    rot_latom_positions,
    rot_ratom_positions,
    legacy: bool = False,
):
    """Compute Frenet frames for all tokens, zeroing rotations past each sample's token count.

    Assumes valid tokens form a prefix of `token_mask`.
    """
    from genie3.generation.utils.geo_utils import _compute_frenet_rotations
    from genie3.generation.utils.affine_utils import T

    n_token = token_mask.shape[1]
    l = torch.sum(token_mask, dim=1).long()
    prefix = (torch.arange(n_token, device=token_mask.device)[None, :] < l[:, None]).to(rot_catom_positions.dtype)
    rots = _compute_frenet_rotations(
        catom=rot_catom_positions, latom=rot_latom_positions, ratom=rot_ratom_positions, legacy=legacy
    )
    rots = rots * prefix[..., None, None]
    trans = trans_atom_positions * trans_mask[..., None]
    rots = rots * rot_mask[..., None, None]
    return T(rots, trans)


def _cond_group_max(batch):
    v = batch.get("_g3fast_cond_group_max", None)
    if v is not None:
        return v
    return batch["cond_group"].max()


def apply(verbose: bool = True):
    """Monkeypatch the loaded genie3 modules. Idempotent."""
    from genie3.generation.utils import tensor_utils, geo_utils, encode_utils, affine_utils
    from genie3.generation.model.embedder.single import v1 as single_v1
    from genie3.generation.model.embedder.pair import v1 as pair_v1
    from genie3.generation.model.module import backbone_update

    tensor_utils.batched_gather = _batched_gather
    geo_utils.batched_gather = _batched_gather
    encode_utils.sinusoidal_encoding = _sinusoidal_encoding
    single_v1.sinusoidal_encoding = _sinusoidal_encoding
    affine_utils.quat_to_rot = _quat_to_rot
    backbone_update.quat_to_rot = _quat_to_rot
    geo_utils._compute_frenet_frames = _compute_frenet_frames

    # Patch the source of the pair embedder: replace the host-synchronising `.max()` loop bound;
    # everything else verbatim.
    cls = pair_v1.V1PairFeatureNet
    if not getattr(cls, "_g3fast_patched", False):
        src = textwrap.dedent(inspect.getsource(cls.forward))
        needle = 'batch["cond_group"].max()'
        assert needle in src, "V1PairFeatureNet.forward changed upstream; update g3fast_patches"
        src = src.replace(needle, "_cond_group_max(batch)")
        ns = dict(pair_v1.__dict__)
        ns["_cond_group_max"] = _cond_group_max
        exec(compile(src, "<g3fast_patched_V1PairFeatureNet.forward>", "exec"), ns)
        cls.forward = ns["forward"]
        cls._g3fast_patched = True
    if verbose:
        print(
            "[g3fast_patches] applied: batched_gather, sinusoidal_encoding, quat_to_rot, "
            "_compute_frenet_frames, pair cond_group.max"
        )


def add_static_ints(batch: dict) -> dict:
    """Cache `cond_group.max()` in the batch so the pair embedder skips a host sync."""
    batch["_g3fast_cond_group_max"] = int(batch["cond_group"].max().item())
    return batch
