# Dense, destination-major SE(3) layer for RFdiffusion's Str2Str, with no DGL graph.
#
# Edge tensors are indexed [destination, source]. Reductions run in a different order, so results
# can differ slightly from upstream's.
#
# VENDORED_FROM: the control flow of Str2Str.forward is transcribed from RosettaCommons/RFdiffusion
# rfdiffusion/Track_module.py @ 86507b6538f51fce57b5a72477165f03999ed7ae (BSD-3-Clause), and SE(3)
# layer semantics from NVIDIA SE3Transformer (MIT) as vendored in the same repository
# (env/SE3Transformer).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): uses dense tensors, not a DGL graph.
#
# See LICENSES.md and NOTICE beside this package.
from typing import Dict, Optional
import math
import torch
from torch import Tensor

import rfdiffusion.Track_module as TM  # Functions are looked up at call time so that patched versions are used.
from se3_transformer.model.basis import get_basis, update_basis_with_fused

STATS = dict(dense_full_calls=0, dense_topk_calls=0, fallback_calls=0)


def topk_mask_dst_major(xyz_ca: Tensor, idx: Tensor, top_k: int = 64, kmin: int = 32, eps: float = 1e-6) -> Tensor:
    """Return the (L, L) bool mask M[d, s] of top-k and sequence-neighbor edges from s to d.

    Uses the same arithmetic as rfdiffusion.util_module.make_topk_graph for B == 1, without a host sync.
    """
    B, L = xyz_ca.shape[:2]
    device = xyz_ca.device
    D = torch.cdist(xyz_ca, xyz_ca) + torch.eye(L, device=device).unsqueeze(0) * 999.9
    sep = idx[:, None, :] - idx[:, :, None]
    sep = sep.abs() + torch.eye(L, device=device).unsqueeze(0) * 999.9
    D = D + sep * eps
    D_neigh, E_idx = torch.topk(D, min(top_k, L), largest=False)
    topk_matrix = torch.zeros((B, L, L), device=device)
    topk_matrix.scatter_(2, E_idx, 1.0)
    cond = torch.logical_or(topk_matrix > 0.0, sep < kmin)
    return cond[0].transpose(0, 1).contiguous()


def full_mask(idx: Tensor) -> Tensor:
    # Masking the diagonal is not enough, since overlapping contigs repeat residue indices.
    return idx != idx.T


def dense_edge_inputs(pair: Tensor, xyz: Tensor):
    """Return edge features ED (L*L, Ce), CA-CA vectors rel (L*L, 3) and CA-to-atom vectors l1 (L, 3, 3)."""
    L = pair.shape[1]
    ED = pair[0].transpose(0, 1).reshape(L * L, -1)
    ca = xyz[0, :, 1, :]
    rel = (ca[:, None, :] - ca[None, :, :]).reshape(L * L, 3)
    l1 = (xyz - xyz[:, :, 1, :].unsqueeze(2)).reshape(L, -1, 3)
    return ED, rel, l1


def se3_dense_forward(se3, node0: Tensor, node1: Tensor, ED: Tensor, rel: Tensor, mask: Tensor) -> Dict[str, Tensor]:
    """Run se3_transformer.model.SE3Transformer on dense edge tensors, reusing its submodules.

    Assumes num_layers=1 and max_degree=1, as in RFdiffusion.
    """
    L = node0.shape[0]
    E = L * L
    gm = se3.graph_modules
    ab, norm, fc = gm[0], gm[1], gm[2]
    basis = get_basis(
        rel,
        max_degree=se3.max_degree,
        compute_gradients=False,
        use_pad_trick=se3.tensor_cores and not se3.low_memory,
        amp=torch.is_autocast_enabled(),
    )
    basis = update_basis_with_fused(
        basis,
        se3.max_degree,
        use_pad_trick=se3.tensor_cores and not se3.low_memory,
        fully_fused=se3.tensor_cores and not se3.low_memory,
    )
    r = rel.norm(dim=-1, keepdim=True)
    inv = torch.cat([ED, r], dim=1)
    maskf = mask.to(node0.dtype)
    kv_conv = ab.to_key_value
    f0 = node0.unsqueeze(0).expand(L, L, *node0.shape[1:]).reshape(E, *node0.shape[1:])
    f1 = node1.unsqueeze(0).expand(L, L, *node1.shape[1:]).reshape(E, *node1.shape[1:])
    kv = kv_conv.conv_in['0'](f0, inv, basis['in0_fused']) + kv_conv.conv_in['1'](f1, inv, basis['in1_fused'])
    key, value = ab._get_key_value_from_fused(kv)
    query = ab.to_query({'0': node0, '1': node1})
    att = ab.attention
    H = att.num_heads
    keyh = key.reshape(E, H, -1)
    q = torch.cat([query[str(d)] for d in att.key_fiber.degrees], dim=-1)
    q = q.reshape(L, H, -1)
    # Dot each edge's key with the query of its destination.
    logits = (keyh.view(L, L, H, -1) * q.view(L, 1, H, -1)).sum(-1)
    logits = logits / math.sqrt(att.key_fiber.num_features)
    logits = logits.masked_fill(~mask.unsqueeze(-1), float('-inf'))
    w = torch.softmax(logits, dim=1)
    v = value.view(L, L, H, -1, value.shape[-1])
    z = torch.einsum('dsh,dshck->dhck', w, v)
    z = z.reshape(L, -1, value.shape[-1])
    zs = z.split([2 * d + 1 for d in att.value_fiber.degrees], dim=-1)
    z = {str(d): t for d, t in zip(att.value_fiber.degrees, zs)}
    z_cat = {k: torch.cat([z[k], {'0': node0, '1': node1}[k]], dim=1) for k in z}
    x = ab.project(z_cat)
    x = norm(x)
    xf = torch.cat([x['0'], x['1']], dim=-1)
    fs = xf.unsqueeze(0).expand(L, L, *xf.shape[1:]).reshape(E, *xf.shape[1:])
    out = {}
    deg = maskf.sum(1)
    for d_out in fc.fiber_out.degrees:
        o = fc.conv_out[str(d_out)](fs, inv, basis[f'out{d_out}_fused'])
        o = (o.view(L, L, *o.shape[1:]) * maskf.view(L, L, 1, 1)).sum(1)
        if fc.self_interaction and str(d_out) in fc.to_kernel_self:
            # Upstream adds the self-interaction term to every incoming edge before pooling.
            o = o + deg.view(L, 1, 1) * (fc.to_kernel_self[str(d_out)] @ x[str(d_out)])
        out[str(d_out)] = o
    return out


def _packed_radial_params(se3):
    """Stack and cache the radial MLP weights, which must not change afterward."""
    # Cache on the module, not by id(se3), because object ids can be reused.
    p = getattr(se3, "_rfd_se3fast_pack", None)
    if p is not None:
        return p
    ab, fc = se3.graph_modules[0], se3.graph_modules[2]
    convs = [ab.to_key_value.conv_in['0'], ab.to_key_value.conv_in['1'], fc.conv_out['0'], fc.conv_out['1']]
    nets = [c.radial_func.net for c in convs]
    st = lambda i, a: torch.stack([getattr(n[i], a).detach() for n in nets]).contiguous().float()
    p = dict(
        W1=st(0, 'weight'),
        B1=st(0, 'bias'),
        G1=st(1, 'weight'),
        BE1=st(1, 'bias'),
        W2=st(3, 'weight'),
        B2=st(3, 'bias'),
        G2=st(4, 'weight'),
        BE2=st(4, 'bias'),
        W3=[n[6].weight.detach().contiguous().float() for n in nets],
        eps=float(nets[0][1].eps),
        meta=[(c.channels_in, c.channels_out, c.freq_sum) for c in convs],
    )
    assert all(abs(n[1].eps - p['eps']) < 1e-12 and abs(n[4].eps - p['eps']) < 1e-12 for n in nets)
    se3._rfd_se3fast_pack = p
    return p


def se3_dense_forward_triton(
    se3, node0: Tensor, node1: Tensor, ED: Tensor, rel: Tensor, mask: Tensor
) -> Dict[str, Tensor]:
    """Run se3_dense_forward with the radial MLPs in fused Triton kernels."""
    from . import kernels as KR

    L = node0.shape[0]
    E = L * L
    gm = se3.graph_modules
    ab, norm, fc = gm[0], gm[1], gm[2]
    P = _packed_radial_params(se3)
    basis = get_basis(
        rel,
        max_degree=se3.max_degree,
        compute_gradients=False,
        use_pad_trick=se3.tensor_cores and not se3.low_memory,
        amp=torch.is_autocast_enabled(),
    )
    basis = update_basis_with_fused(
        basis,
        se3.max_degree,
        use_pad_trick=se3.tensor_cores and not se3.low_memory,
        fully_fused=se3.tensor_cores and not se3.low_memory,
    )
    r = rel.norm(dim=-1, keepdim=True)
    inv = torch.cat([ED, r], dim=1).contiguous()
    # Hidden features of the four radial MLPs, (4, E, 32).
    hid = KR.radial_trunk(inv, P['W1'], P['B1'], P['G1'], P['BE1'], P['W2'], P['B2'], P['G2'], P['BE2'], eps=P['eps'])
    maskf = mask.to(node0.dtype)

    def conv(g, features, basis_t, fuse_full):
        """Compute upstream VersatileConvSE3.forward with the last radial MLP layer in a fused kernel."""
        c_in, c_out, J = P['meta'][g]
        in_dim = features.shape[2]
        out_dim = basis_t.shape[-1]
        if not fuse_full:
            out_dim += out_dim % 2 - 1
        tmp = (features @ basis_t.view(E, in_dim, -1)).view(E, -1, basis_t.shape[-1]).contiguous()
        out = KR.radial_conv(hid[g], P['W3'][g], tmp, CO=c_out, J=c_in * J, K=basis_t.shape[-1])
        return out[:, :, :out_dim]

    f0 = node0.unsqueeze(0).expand(L, L, *node0.shape[1:]).reshape(E, *node0.shape[1:])
    f1 = node1.unsqueeze(0).expand(L, L, *node1.shape[1:]).reshape(E, *node1.shape[1:])
    kv = conv(0, f0, basis['in0_fused'], True) + conv(1, f1, basis['in1_fused'], True)
    key, value = ab._get_key_value_from_fused(kv)
    query = ab.to_query({'0': node0, '1': node1})
    att = ab.attention
    H = att.num_heads
    keyh = key.reshape(E, H, -1)
    q = torch.cat([query[str(d)] for d in att.key_fiber.degrees], dim=-1).reshape(L, H, -1)
    logits = (keyh.view(L, L, H, -1) * q.view(L, 1, H, -1)).sum(-1) / math.sqrt(att.key_fiber.num_features)
    logits = logits.masked_fill(~mask.unsqueeze(-1), float('-inf'))
    w = torch.softmax(logits, dim=1).masked_fill(~mask.unsqueeze(-1), 0)  # Avoid NaN for residues without edges.
    v = value.view(L, L, H, -1, value.shape[-1])
    z = torch.einsum('dsh,dshck->dhck', w, v).reshape(L, -1, value.shape[-1])
    zs = z.split([2 * d + 1 for d in att.value_fiber.degrees], dim=-1)
    z = {str(d): t for d, t in zip(att.value_fiber.degrees, zs)}
    nf = {'0': node0, '1': node1}
    z_cat = {k: torch.cat([z[k], nf[k]], dim=1) for k in z}
    x = ab.project(z_cat)
    x = norm(x)
    xf = torch.cat([x['0'], x['1']], dim=-1)
    fs = xf.unsqueeze(0).expand(L, L, *xf.shape[1:]).reshape(E, *xf.shape[1:])
    out = {}
    deg = maskf.sum(1)
    for gi, d_out in enumerate(fc.fiber_out.degrees):
        o = conv(2 + gi, fs, basis[f'out{d_out}_fused'], False)
        o = (o.reshape(L, L, *o.shape[1:]) * maskf.view(L, L, 1, 1)).sum(1)
        if fc.self_interaction and str(d_out) in fc.to_kernel_self:
            o = o + deg.view(L, 1, 1) * (fc.to_kernel_self[str(d_out)] @ x[str(d_out)])
        out[str(d_out)] = o
    return out


def str2str_forward_dense(
    self, msa, pair, R_in, T_in, xyz, state, idx, motif_mask, top_k=64, eps=1e-5, cyclic_reses=None, se3_fn=None
):
    """Compute rfdiffusion.Track_module.Str2Str.forward with a dense SE(3) call, for B == 1.

    Everything except the graph/SE(3) call is upstream's code.
    """
    B, N, L = msa.shape[:3]
    if motif_mask is None:
        motif_mask = torch.zeros(L).bool()
    node = self.norm_msa(msa[:, 0])
    pair = self.norm_pair(pair)
    state = self.norm_state(state)
    node = torch.cat((node, state), dim=-1)
    node = self.norm_node(self.embed_x(node))
    pair = self.norm_edge1(self.embed_e1(pair))
    neighbor = TM.get_seqsep(idx, cyclic_reses)
    rbf_feat = TM.rbf(torch.cdist(xyz[:, :, 1], xyz[:, :, 1]))
    pair = torch.cat((pair, rbf_feat, neighbor), dim=-1)
    pair = self.norm_edge2(self.embed_e2(pair))
    if top_k != 0:
        mask = topk_mask_dst_major(xyz[:, :, 1, :], idx, top_k=top_k)
        STATS['dense_topk_calls'] += 1
    else:
        mask = full_mask(idx)
        STATS['dense_full_calls'] += 1
    ED, rel, l1 = dense_edge_inputs(pair, xyz)
    node0 = node.reshape(B * L, -1, 1)
    fn = se3_fn or se3_dense_forward
    shift = fn(self.se3.se3, node0, l1, ED, rel, mask)
    state = shift['0'].reshape(B, L, -1)
    offset = shift['1'].reshape(B, L, 2, 3)
    offset[:, motif_mask, ...] = 0
    delTi = offset[:, :, 0, :] / 10.0
    R = offset[:, :, 1, :] / 100.0
    Qnorm = torch.sqrt(1 + torch.sum(R * R, dim=-1))
    qA, qB, qC, qD = 1 / Qnorm, R[:, :, 0] / Qnorm, R[:, :, 1] / Qnorm, R[:, :, 2] / Qnorm
    delRi = torch.zeros((B, L, 3, 3), device=xyz.device)
    delRi[:, :, 0, 0] = qA * qA + qB * qB - qC * qC - qD * qD
    delRi[:, :, 0, 1] = 2 * qB * qC - 2 * qA * qD
    delRi[:, :, 0, 2] = 2 * qB * qD + 2 * qA * qC
    delRi[:, :, 1, 0] = 2 * qB * qC + 2 * qA * qD
    delRi[:, :, 1, 1] = qA * qA - qB * qB + qC * qC - qD * qD
    delRi[:, :, 1, 2] = 2 * qC * qD - 2 * qA * qB
    delRi[:, :, 2, 0] = 2 * qB * qD - 2 * qA * qC
    delRi[:, :, 2, 1] = 2 * qC * qD + 2 * qA * qB
    delRi[:, :, 2, 2] = qA * qA - qB * qB - qC * qC + qD * qD
    Ri = TM.einsum('bnij,bnjk->bnik', delRi, R_in)
    Ti = delTi + T_in
    alpha = self.sc_predictor(msa[:, 0], state)
    return Ri, Ti, state, alpha
