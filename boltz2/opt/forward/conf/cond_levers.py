"""Fused pair-bias projections for Boltz-2's DiffusionConditioning.

The Sequential(LayerNorm, Linear) layers in each ModuleList share an input, so we normalize it once
and fold their parameters into a single linear layer. Results are close to upstream's but not
bit-identical.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F

LEVERS = ("condproj",)
STATS: Dict[str, int] = {"calls": 0, "token_lists_fused": 0, "atom_lists_fused": 0, "layers_folded": 0}
_STATE: Dict[str, Any] = {"installed": (), "orig_forward": None}
_FOLD_ATTR = "_conf_condproj_folded"


def _cnt(k: str, n: int = 1) -> None:
    STATS[k] = STATS.get(k, 0) + n


def check_list(layers) -> str | None:
    """Return None if `layers` can be folded, else the reason."""
    if len(layers) == 0:
        return "empty ModuleList"
    C = H = eps = None
    for i, seq in enumerate(layers):
        if not isinstance(seq, torch.nn.Sequential) or len(seq) != 2:
            return f"layer {i}: not Sequential(LayerNorm, Linear)"
        ln, lin = seq[0], seq[1]
        if not isinstance(ln, torch.nn.LayerNorm) or not isinstance(lin, torch.nn.Linear):
            return f"layer {i}: expected LayerNorm, Linear, got {type(ln).__name__}, {type(lin).__name__}"
        if not ln.elementwise_affine or ln.weight is None or ln.bias is None or len(ln.normalized_shape) != 1:
            return f"layer {i}: LayerNorm must be affine over the last dim"
        if lin.bias is not None:
            return f"layer {i}: Linear has a bias, expected bias=False"
        c, h = lin.in_features, lin.out_features
        if ln.normalized_shape[0] != c:
            return f"layer {i}: LayerNorm width {ln.normalized_shape[0]} != Linear in_features {c}"
        if C is None:
            C, H, eps = c, h, ln.eps
        elif (c, h, ln.eps) != (C, H, eps):
            return f"layer {i}: (C,H,eps)=({c},{h},{ln.eps}) != ({C},{H},{eps})"
    return None


def fold(layers) -> dict:
    """Fold the LayerNorm and Linear parameters of all layers into one weight and bias.

    The caller caches the result and assumes the parameters do not change.
    """
    with torch.no_grad():
        Ws, bs = [], []
        for seq in layers:
            ln, lin = seq[0], seq[1]
            W = lin.weight.detach().float()
            Ws.append(W * ln.weight.detach().float()[None, :])
            bs.append(W @ ln.bias.detach().float())
        Wf = torch.cat(Ws, dim=0).contiguous()
        bf = torch.cat(bs, dim=0).contiguous()
    _cnt("layers_folded", len(layers))
    return {
        "W32": Wf,
        "b32": bf,
        ("W", torch.bfloat16): Wf.to(torch.bfloat16),
        ("b", torch.bfloat16): bf.to(torch.bfloat16),
        "eps": layers[0][0].eps,
        "C": layers[0][1].in_features,
        "L": len(layers),
        "H": layers[0][1].out_features,
    }


def _folded(self, name: str) -> dict:
    cache = self.__dict__.setdefault(_FOLD_ATTR, {})
    f = cache.get(name)
    layers = getattr(self, name)
    dev = layers[0][1].weight.device
    if f is None or f["W32"].device != dev:
        f = fold(layers)
        cache[name] = f
    return f


def fused_projection(x: torch.Tensor, f: dict) -> torch.Tensor:
    """Compute the concatenated projections with one normalization and one GEMM."""
    C = f["C"]
    lowp = None
    if (
        x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
    ):
        lowp = torch.get_autocast_dtype("cuda")
    with torch.autocast(device_type="cuda" if x.is_cuda else "cpu", enabled=False):
        if lowp is not None:
            W, b = f.get(("W", lowp)), f.get(("b", lowp))
            if W is None:
                W = f[("W", lowp)] = f["W32"].to(lowp)
                b = f[("b", lowp)] = f["b32"].to(lowp)
            if x.dtype == lowp:
                xhat = F.layer_norm(x, (C,), None, None, f["eps"])
            else:
                xhat = F.layer_norm(x.float(), (C,), None, None, f["eps"]).to(lowp)
            return F.linear(xhat, W, b)
        xhat = F.layer_norm(x.float(), (C,), None, None, f["eps"])
        return F.linear(xhat, f["W32"], f["b32"]).to(x.dtype if x.is_floating_point() else torch.float32)


def forward_condproj(self, s_trunk, z_trunk, relative_position_encoding, feats):
    """Run DiffusionConditioning.forward (diffusion_conditioning.py:83-116), fusing projections."""
    if self.training or "condproj" not in _STATE["installed"]:
        return _STATE["orig_forward"](self, s_trunk, z_trunk, relative_position_encoding, feats)
    _cnt("calls")
    z = self.pairwise_conditioner(z_trunk, relative_position_encoding)
    q, c, p, to_keys = self.atom_encoder(feats=feats, s_trunk=s_trunk, z=z)
    atom_enc_bias = fused_projection(p, _folded(self, "atom_enc_proj_z"))
    _cnt("atom_lists_fused")
    atom_dec_bias = fused_projection(p, _folded(self, "atom_dec_proj_z"))
    _cnt("atom_lists_fused")
    token_trans_bias = fused_projection(z, _folded(self, "token_trans_proj_z"))
    _cnt("token_lists_fused")
    return q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias


def install(levers, model_hook: bool = True) -> tuple:
    """Patch DiffusionConditioning.forward to use the fused projections.

    Each instance's layer structure is checked on its first call.
    """
    want = tuple(l for l in LEVERS if l in set(levers))
    if not want:
        return _STATE["installed"]
    from boltz.model.modules import diffusion_conditioning as DC

    if _STATE["orig_forward"] is None:
        _STATE["orig_forward"] = DC.DiffusionConditioning.forward
        DC.DiffusionConditioning.forward = _checked_forward
    _STATE["installed"] = tuple(l for l in LEVERS if l in set(_STATE["installed"]) | set(want))
    return _STATE["installed"]


def _checked_forward(self, s_trunk, z_trunk, relative_position_encoding, feats):
    if not self.__dict__.get("_conf_condproj_checked"):
        for name in ("atom_enc_proj_z", "atom_dec_proj_z", "token_trans_proj_z"):
            why = check_list(getattr(self, name, ()))
            if why is not None:
                raise RuntimeError(
                    f"[boltz2-opt] conf.condproj does not support the structure of DiffusionConditioning.{name}: {why}"
                )
        self.__dict__["_conf_condproj_checked"] = True
    return forward_condproj(self, s_trunk, z_trunk, relative_position_encoding, feats)


def uninstall() -> None:
    from boltz.model.modules import diffusion_conditioning as DC

    if _STATE["orig_forward"] is not None:
        DC.DiffusionConditioning.forward = _STATE["orig_forward"]
        _STATE["orig_forward"] = None
    _STATE["installed"] = ()


def report() -> Dict[str, Any]:
    return {"installed": list(_STATE["installed"]), "stats": dict(STATS)}
