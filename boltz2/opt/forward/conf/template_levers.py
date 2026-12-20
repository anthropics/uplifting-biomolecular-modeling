# Parts are from Boltz's trunkv2.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): reuses the template features across
# recycles, and skips the template module when there is no template.
"""Optimizations for the Boltz-2 TemplateV2Module in stock/src/boltz/model/modules/trunkv2.py:361-509.

`tfeat` reuses the recycle-invariant template features within one Boltz2.forward. `tdummy` skips the
module when every template slot is masked out, since its output is then zero. The skip still
generates the dropout random numbers, as in dropout.py:30 and pairformer.py:242-260, so later random
numbers are unchanged.

The featurization statements below are boltz 2.2.1's own (MIT), transcribed statement for statement.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
from torch.nn.functional import one_hot

LEVERS = ("tfeat", "tdummy")
STATS: Dict[str, int] = {
    "calls": 0,
    "featurize_computed": 0,
    "featurize_reused": 0,
    "elided": 0,
    "live": 0,
    "forwards": 0,
}
_STATE: Dict[str, Any] = {"installed": (), "orig_forward": None, "orig_model_forward": None, "gen": 0}
_CACHE_ATTR = "_conf_template_cache"


def _cnt(k: str, n: int = 1) -> None:
    STATS[k] = STATS.get(k, 0) + n


# Compute recycle-invariant template features, following trunkv2.py:436-493 statement for statement.
def featurize(self, feats: dict, pair_mask: torch.Tensor) -> dict:
    res_type = feats["template_restype"]
    frame_rot = feats["template_frame_rot"]
    frame_t = feats["template_frame_t"]
    frame_mask = feats["template_mask_frame"]
    cb_coords = feats["template_cb"]
    ca_coords = feats["template_ca"]
    cb_mask = feats["template_mask_cb"]
    visibility_ids = feats["visibility_ids"]
    template_mask = feats["template_mask"].any(dim=2).float()
    num_templates = template_mask.sum(dim=1)
    num_templates = num_templates.clamp(min=1)

    # Compute pairwise masks
    b_cb_mask = cb_mask[:, :, :, None] * cb_mask[:, :, None, :]
    b_frame_mask = frame_mask[:, :, :, None] * frame_mask[:, :, None, :]

    b_cb_mask = b_cb_mask[..., None]
    b_frame_mask = b_frame_mask[..., None]

    # Compute asym mask, template features only attend within the same chain
    B, T = res_type.shape[:2]  # noqa: N806
    tmlp_pair_mask = (
        visibility_ids[:, :, :, None] == visibility_ids[:, :, None, :]
    ).float()

    # Compute template features
    with torch.autocast(device_type="cuda", enabled=False):
        # Compute distogram
        cb_dists = torch.cdist(cb_coords, cb_coords)
        boundaries = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1)
        boundaries = boundaries.to(cb_dists.device)
        distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
        distogram = one_hot(distogram, num_classes=self.num_bins)

        # Compute unit vector in each frame
        frame_rot = frame_rot.unsqueeze(2).transpose(-1, -2)
        frame_t = frame_t.unsqueeze(2).unsqueeze(-1)
        ca_coords = ca_coords.unsqueeze(3).unsqueeze(-1)
        vector = torch.matmul(frame_rot, (ca_coords - frame_t))
        norm = torch.norm(vector, dim=-1, keepdim=True)
        unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
        unit_vector = unit_vector.squeeze(-1)

        # Concatenate input features
        a_tij = [distogram, b_cb_mask, unit_vector, b_frame_mask]
        a_tij = torch.cat(a_tij, dim=-1)
        a_tij = a_tij * tmlp_pair_mask.unsqueeze(-1)

        res_type_i = res_type[:, :, :, None]
        res_type_j = res_type[:, :, None, :]
        res_type_i = res_type_i.expand(-1, -1, -1, res_type.size(2), -1)
        res_type_j = res_type_j.expand(-1, -1, res_type.size(2), -1, -1)
        a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
        a_tij = self.a_proj(a_tij)

    # Expand mask
    pair_mask = pair_mask[:, None].expand(-1, T, -1, -1)
    pair_mask = pair_mask.reshape(B * T, *pair_mask.shape[2:])
    return {
        "a_tij": a_tij,
        "pair_mask": pair_mask,
        "template_mask": template_mask,
        "num_templates": num_templates,
        "B": B,
        "T": T,
    }


def _tail(self, z, c: dict, use_kernels: bool):
    """Apply upstream's code from trunkv2.py:495-509 to the features `c`."""
    B, T = c["B"], c["T"]
    # Compute input projections
    v = self.z_proj(self.z_norm(z[:, None])) + c["a_tij"]
    v = v.view(B * T, *v.shape[2:])
    v = v + self.pairformer(v, c["pair_mask"], use_kernels=use_kernels)
    v = self.v_norm(v)
    v = v.view(B, T, *v.shape[1:])

    # Aggregate templates
    template_mask = c["template_mask"][:, :, None, None, None]
    num_templates = c["num_templates"][:, None, None, None]
    u = (v * template_mask).sum(dim=1) / num_templates.to(v)

    # Compute output projection
    u = self.u_proj(self.relu(u))
    return u


def _cached(self, feats, pair_mask, want_live: bool) -> dict:
    """Return the feature cache for this forward, creating it on first use."""
    key = (_STATE["gen"], id(feats), pair_mask.data_ptr(), tuple(pair_mask.shape))
    c = self.__dict__.get(_CACHE_ATTR)
    if c is not None and c["key"] == key:
        _cnt("featurize_reused")
        return c
    c = {"key": key}
    if want_live:
        c["live"] = bool(feats["template_mask"].any().item())
    self.__dict__[_CACHE_ATTR] = c
    return c


def _replay_dropout_draws(self, BT: int, N: int, device) -> None:
    """Generate the random numbers used by dropout in the skipped pairformer, as in
    pairformer.py:242-260 via dropout.py:30.
    """
    for _layer in self.pairformer.layers:
        # Match upstream's order per layer: three row-wise dropouts, then one column-wise.
        for columnwise in (False, False, False, True):
            shape = (BT, 1, N, 1) if columnwise else (BT, N, 1, 1)
            torch.rand(shape, dtype=torch.float32, device=device)
    _cnt("rng_draws_replayed", 4 * len(self.pairformer.layers))


def _u_dtype(self) -> torch.dtype:
    """Return the dtype that upstream `u_proj` would produce."""
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return self.u_proj.weight.dtype


def forward_conf(self, z, feats, pair_mask, use_kernels: bool = False):
    """Run TemplateV2Module.forward with the installed template optimizations."""
    levers = _STATE["installed"]
    if self.training or not levers:
        return _STATE["orig_forward"](self, z, feats, pair_mask, use_kernels)
    _cnt("calls")
    tdummy = "tdummy" in levers
    tfeat = "tfeat" in levers
    c = _cached(self, feats, pair_mask, want_live=tdummy)
    if tdummy and not c["live"]:
        B, T = feats["template_restype"].shape[:2]
        N = z.shape[1]
        _replay_dropout_draws(self, B * T, N, z.device)
        _cnt("elided")
        return torch.zeros((B, N, z.shape[2], self.u_proj.out_features), dtype=_u_dtype(self), device=z.device)
    if tdummy:
        _cnt("live")
    if tfeat:
        if "a_tij" not in c:
            c.update(featurize(self, feats, pair_mask))
            _cnt("featurize_computed")
        return _tail(self, z, c, use_kernels)
    fresh = featurize(self, feats, pair_mask)
    _cnt("featurize_computed")
    return _tail(self, z, fresh, use_kernels)


def begin_forward() -> int:
    _STATE["gen"] += 1
    _cnt("forwards")
    return _STATE["gen"]


def end_forward(model) -> None:
    tm = getattr(model, "template_module", None)
    if tm is not None:
        getattr(tm, "_orig_mod", tm).__dict__.pop(_CACHE_ATTR, None)


def _model_forward(self, feats, *args, **kwargs):
    """Wrap Boltz2.forward so the template cache lasts for one call."""
    begin_forward()
    try:
        return _STATE["orig_model_forward"](self, feats, *args, **kwargs)
    finally:
        end_forward(self)


def install(levers, model_hook: bool = True) -> tuple:
    """Install the named template optimizations and return the installed set.

    With `model_hook=False`, the caller must call begin_forward and end_forward around each forward.
    """
    want = tuple(l for l in LEVERS if l in set(levers))
    if not want:
        return _STATE["installed"]
    from boltz.model.modules import trunkv2 as T2

    if _STATE["orig_forward"] is None:
        _STATE["orig_forward"] = T2.TemplateV2Module.forward
        T2.TemplateV2Module.forward = forward_conf
    if model_hook and _STATE["orig_model_forward"] is None:
        from boltz.model.models import boltz2 as B2

        _STATE["orig_model_forward"] = B2.Boltz2.forward
        B2.Boltz2.forward = _model_forward
    _STATE["installed"] = tuple(l for l in LEVERS if l in set(_STATE["installed"]) | set(want))
    return _STATE["installed"]


def uninstall() -> None:
    from boltz.model.modules import trunkv2 as T2

    if _STATE["orig_forward"] is not None:
        T2.TemplateV2Module.forward = _STATE["orig_forward"]
        _STATE["orig_forward"] = None
    if _STATE["orig_model_forward"] is not None:
        from boltz.model.models import boltz2 as B2

        B2.Boltz2.forward = _STATE["orig_model_forward"]
        _STATE["orig_model_forward"] = None
    _STATE["installed"] = ()


def report() -> Dict[str, Any]:
    return {"installed": list(_STATE["installed"]), "stats": dict(STATS)}
