"""Synthetic AF3-like model in plain torch for testing row-sharded execution."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    N: int = 37
    c_z: int = 16
    c_m: int = 8
    c_s: int = 12
    c_s_in: int = 10
    c_t: int = 8
    T: int = 2
    S_full: int = 7
    S: int = 5
    f_msa: int = 6
    n_cycles: int = 2
    n_templ_blocks: int = 2
    n_msa_blocks: int = 2
    n_pair_blocks: int = 4
    n_conf_blocks: int = 2
    n_dit_blocks: int = 2
    n_steps: int = 3
    n_samples: int = 2
    relpos_k: int = 4  # Offsets are clipped to [-k, k], plus one bin for other chains.
    n_dgram_templ: int = 8
    n_dist_bins: int = 64
    n_contact_bins: int = 20
    n_pae_bins: int = 64
    n_plddt_bins: int = 10
    n_conf_dbins: int = 8
    H_tri: int = 2
    c_tri: int = 8
    c_mul: int = 16
    H_apb: int = 2
    c_apb: int = 6
    c_opm: int = 4
    H_pwa: int = 2
    c_pwa: int = 4
    c_a: int = 12
    H_dit: int = 2
    c_fourier: int = 8
    sigma_data: float = 16.0
    n_chains: int = 2
    eps: float = 1e-8
    inf: float = 1e9


def make_features(cfg: Config, seed: int) -> Dict[str, torch.Tensor]:
    """Return a dict of synthetic input features."""
    g = torch.Generator().manual_seed(int(seed))
    N = cfg.N
    sizes = [N // cfg.n_chains + (1 if i < N % cfg.n_chains else 0) for i in range(cfg.n_chains)]
    asym_id = torch.cat([torch.full((s,), i, dtype=torch.long) for i, s in enumerate(sizes)])
    residue_index = torch.cat([torch.arange(s) for s in sizes]).long()
    bonds = (torch.rand((N, N), generator=g) > 0.9).float()
    bonds = ((bonds + bonds.t()) > 0).float()
    feats = {
        "asym_id": asym_id,
        "residue_index": residue_index,
        "token_mask": torch.ones(N),
        "token_bonds": bonds,
        "s_input_feat": torch.randn((N, cfg.c_s_in), generator=g),
        "msa_feat": torch.randn((cfg.S_full, N, cfg.f_msa), generator=g),
        "msa_mask_full": (torch.rand((cfg.S_full, N), generator=g) > 0.1).float(),
        "templ_xyz": torch.randn((cfg.T, N, 3), generator=g) * 6.0,
        "templ_mask": (torch.rand((cfg.T, N), generator=g) > 0.2).float(),
        "templ_restype": torch.randn((cfg.T, N, 5), generator=g),
        "has_frame": (torch.rand((N,), generator=g) > 0.2),
        "x_init_noise_seed": torch.tensor(int(seed) * 7919 + 13),  # Seed for MSA sampling and diffusion noise.
    }
    return feats


def binned_one_hot(x: torch.Tensor, boundaries: torch.Tensor) -> torch.Tensor:
    """Return the one-hot bin index of x over len(boundaries) + 1 bins."""
    idx = (x.unsqueeze(-1) > boundaries).sum(-1)
    return F.one_hot(idx, num_classes=int(boundaries.numel()) + 1).to(torch.float32)


class Transition(nn.Module):
    def __init__(self, c: int, n: int = 4):
        super().__init__()
        self.layer_norm = nn.LayerNorm(c)
        self.linear_1 = nn.Linear(c, n * c, bias=False)
        self.linear_2 = nn.Linear(c, n * c, bias=False)
        self.linear_out = nn.Linear(n * c, c, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.layer_norm(x)
        h = self.linear_out(F.silu(self.linear_1(h)) * self.linear_2(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        return h


class TriangleMultiplication(nn.Module):
    def __init__(self, c_z: int, c: int, outgoing: bool):
        super().__init__()
        self.outgoing = outgoing
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.linear_a_p = nn.Linear(c_z, c)
        self.linear_a_g = nn.Linear(c_z, c)
        self.linear_b_p = nn.Linear(c_z, c)
        self.linear_b_g = nn.Linear(c_z, c)
        self.layer_norm_out = nn.LayerNorm(c)
        self.linear_z = nn.Linear(c, c_z)
        self.linear_g = nn.Linear(c_z, c_z)

    def projections(self, z_rows: torch.Tensor, mask_rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.layer_norm_in(z_rows)
        m = mask_rows.unsqueeze(-1)
        a = torch.sigmoid(self.linear_a_g(h)) * self.linear_a_p(h) * m
        b = torch.sigmoid(self.linear_b_g(h)) * self.linear_b_p(h) * m
        return a, b

    def epilogue(self, x_rows: torch.Tensor, z_rows: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.linear_g(self.layer_norm_in(z_rows)))
        return g * self.linear_z(self.layer_norm_out(x_rows))

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a, b = self.projections(z, mask)
        if self.outgoing:
            x = torch.einsum("ikc,jkc->ijc", a, b)
        else:
            x = torch.einsum("kic,kjc->ijc", a, b)
        return self.epilogue(x, z)


def attention_core(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, biases: List[torch.Tensor]) -> torch.Tensor:
    """Return softmax(q k^T + sum(biases)) v over the last axis.

    Callers must pass q already scaled by 1/sqrt(c).
    """
    logits = torch.matmul(q, k.transpose(-1, -2))
    for b in biases:
        logits = logits + b
    w = torch.softmax(logits, dim=-1)
    return torch.matmul(w, v)


class TriangleAttention(nn.Module):
    def __init__(self, c_z: int, c: int, H: int, inf: float):
        super().__init__()
        self.c, self.H, self.inf = c, H, inf
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_z = nn.Linear(c_z, H, bias=False)
        self.linear_q = nn.Linear(c_z, H * c, bias=False)
        self.linear_k = nn.Linear(c_z, H * c, bias=False)
        self.linear_v = nn.Linear(c_z, H * c, bias=False)
        self.linear_g = nn.Linear(c_z, H * c)
        self.linear_o = nn.Linear(H * c, c_z)

    def bias_rows(self, x_ln_rows: torch.Tensor) -> torch.Tensor:
        return self.linear_z(x_ln_rows)

    def attn_rows(self, x_ln_rows: torch.Tensor, mask_rows: torch.Tensor, tb_full: torch.Tensor) -> torch.Tensor:
        r, N = int(x_ln_rows.shape[0]), int(x_ln_rows.shape[1])
        H, c = self.H, self.c

        def heads(t):
            return t.view(r, N, H, c).transpose(-2, -3)

        q = heads(self.linear_q(x_ln_rows)) * (1.0 / math.sqrt(c))
        k = heads(self.linear_k(x_ln_rows))
        v = heads(self.linear_v(x_ln_rows))
        mask_bias = (self.inf * (mask_rows - 1.0))[:, None, None, :]
        triangle_bias = tb_full.permute(2, 0, 1).unsqueeze(0)
        o = attention_core(q, k, v, [mask_bias, triangle_bias])
        o = o.transpose(-2, -3).reshape(r, N, H * c)
        o = torch.sigmoid(self.linear_g(x_ln_rows)) * o
        return self.linear_o(o)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_ln = self.layer_norm(x)
        tb = self.bias_rows(x_ln)
        return self.attn_rows(x_ln, mask, tb)


class PairBlock(nn.Module):
    def __init__(self, c_z: int, cfg: Config):
        super().__init__()
        self.tri_mul_out = TriangleMultiplication(c_z, cfg.c_mul, outgoing=True)
        self.tri_mul_in = TriangleMultiplication(c_z, cfg.c_mul, outgoing=False)
        self.tri_att_start = TriangleAttention(c_z, cfg.c_tri, cfg.H_tri, cfg.inf)
        self.tri_att_end = TriangleAttention(c_z, cfg.c_tri, cfg.H_tri, cfg.inf)
        self.pair_transition = Transition(c_z)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = z + self.tri_mul_out(z, mask)
        z = z + self.tri_mul_in(z, mask)
        z = z + self.tri_att_start(z, mask)
        zT = z.transpose(0, 1).contiguous()
        zT = zT + self.tri_att_end(zT, mask.transpose(0, 1))
        z = zT.transpose(0, 1).contiguous()
        z = z + self.pair_transition(z, mask)
        return z


class AdaLN(nn.Module):
    def __init__(self, c_a: int, c_s: int):
        super().__init__()
        self.ln_a = nn.LayerNorm(c_a, elementwise_affine=False)
        self.ln_s = nn.LayerNorm(c_s, bias=False)
        self.linear_s = nn.Linear(c_s, c_a)
        self.linear_b = nn.Linear(c_s, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s = self.ln_s(s)
        return torch.sigmoid(self.linear_s(s)) * self.ln_a(a) + self.linear_b(s)


class AttentionPairBias(nn.Module):
    def __init__(self, c_a: int, c_z: int, H: int, c: int, inf: float, c_s: Optional[int] = None):
        super().__init__()
        self.H, self.c, self.inf, self.ada = H, c, inf, c_s is not None
        self.layer_norm_a = AdaLN(c_a, c_s) if self.ada else nn.LayerNorm(c_a)
        self.layer_norm_z = nn.LayerNorm(c_z)
        self.linear_z = nn.Linear(c_z, H, bias=False)
        self.linear_q = nn.Linear(c_a, H * c)
        self.linear_k = nn.Linear(c_a, H * c, bias=False)
        self.linear_v = nn.Linear(c_a, H * c, bias=False)
        self.linear_g = nn.Linear(c_a, H * c, bias=False)
        self.linear_o = nn.Linear(H * c, c_a, bias=False)
        if self.ada:
            self.linear_ada_out = nn.Linear(c_s, c_a)
            with torch.no_grad():
                self.linear_ada_out.bias.fill_(-2.0)

    def prep(self, a: torch.Tensor, s: Optional[torch.Tensor] = None):
        a_ln = self.layer_norm_a(a, s) if self.ada else self.layer_norm_a(a)
        N = int(a_ln.shape[0])

        def heads(t):
            return t.view(N, self.H, self.c).transpose(0, 1)

        q = heads(self.linear_q(a_ln)) * (1.0 / math.sqrt(self.c))
        k = heads(self.linear_k(a_ln))
        v = heads(self.linear_v(a_ln))
        return a_ln, q, k, v

    def bias_rows(self, z_rows: torch.Tensor) -> torch.Tensor:
        return self.linear_z(self.layer_norm_z(z_rows)).permute(2, 0, 1)

    def core_rows(
        self, q_rows: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias_rows: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        mask_bias = (self.inf * (mask - 1.0))[None, None, :]
        o = attention_core(q_rows, k, v, [mask_bias, bias_rows])
        r = int(q_rows.shape[1])
        return o.transpose(0, 1).reshape(r, self.H * self.c)

    def wrap_up(self, o: torch.Tensor, a_ln: torch.Tensor, s: Optional[torch.Tensor] = None) -> torch.Tensor:
        o = self.linear_o(torch.sigmoid(self.linear_g(a_ln)) * o)
        if self.ada:
            o = torch.sigmoid(self.linear_ada_out(s)) * o
        return o

    def forward(
        self, a: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, s: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        a_ln, q, k, v = self.prep(a, s)
        o = self.core_rows(q, k, v, self.bias_rows(z), mask)
        return self.wrap_up(o, a_ln, s)


class PairformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.pair = PairBlock(cfg.c_z, cfg)
        self.attn_pair_bias = AttentionPairBias(cfg.c_s, cfg.c_z, cfg.H_apb, cfg.c_apb, cfg.inf)
        self.single_transition = Transition(cfg.c_s)

    def forward(self, s, z, single_mask, pair_mask):
        z = self.pair(z, pair_mask)
        s = s + self.attn_pair_bias(s, z, single_mask)
        s = s + self.single_transition(s, single_mask)
        return s, z


class PairInit(nn.Module):
    """Build the initial pair representation, whole or by row block."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.k = cfg.relpos_k
        self.linear_s_in = nn.Linear(cfg.c_s_in, cfg.c_s_in)
        self.linear_s = nn.Linear(cfg.c_s_in, cfg.c_s)
        self.linear_z_i = nn.Linear(cfg.c_s_in, cfg.c_z)
        self.linear_z_j = nn.Linear(cfg.c_s_in, cfg.c_z)
        self.linear_relpos = nn.Linear((2 * cfg.relpos_k + 2) + 1, cfg.c_z)
        self.linear_bonds = nn.Linear(1, cfg.c_z)

    def single(self, feats):
        s_input = torch.relu(self.linear_s_in(feats["s_input_feat"]))
        return s_input, self.linear_s(s_input), self.linear_z_i(s_input), self.linear_z_j(s_input)

    def relpos_rows(self, feats, g0: int, g1: int) -> torch.Tensor:
        res, asym = feats["residue_index"], feats["asym_id"]
        same_chain = asym[g0:g1, None] == asym[None, :]
        offset = res[g0:g1, None] - res[None, :]
        clipped = torch.clamp(offset + self.k, min=0, max=2 * self.k)
        final = torch.where(same_chain, clipped, (2 * self.k + 1) * torch.ones_like(clipped))
        boundaries = torch.arange(0, 2 * self.k + 1, device=res.device)
        rel_pos = binned_one_hot(final, boundaries)
        return torch.cat([rel_pos, same_chain[..., None].to(rel_pos.dtype)], dim=-1)

    def rows(self, feats, emb_i, emb_j, g0: int, g1: int) -> torch.Tensor:
        bonds_emb = self.linear_bonds(feats["token_bonds"][g0:g1, :].unsqueeze(-1))
        z = emb_i[g0:g1, :].unsqueeze(-2) + emb_j.unsqueeze(-3)
        z = z + self.linear_relpos(self.relpos_rows(feats, g0, g1))
        z = z + bonds_emb
        return z

    def dense(self, feats):
        s_input, s, emb_i, emb_j = self.single(feats)
        return s_input, s, self.rows(feats, emb_i, emb_j, 0, int(emb_i.shape[0]))


class TemplateEmbedder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        f_t = cfg.n_dgram_templ + 1 + 2 * 5
        self.layer_norm_z = nn.LayerNorm(cfg.c_z)
        self.linear_z = nn.Linear(cfg.c_z, cfg.c_t, bias=False)
        self.linear_a = nn.Linear(f_t, cfg.c_t)
        self.pair_stack = nn.ModuleList([PairBlock(cfg.c_t, cfg) for _ in range(cfg.n_templ_blocks)])
        self.layer_norm_out = nn.LayerNorm(cfg.c_t)
        self.linear_t = nn.Linear(cfg.c_t, cfg.c_z)
        lower = torch.linspace(2.0, 12.0, cfg.n_dgram_templ - 1)
        self.register_buffer("dgram_bounds", lower**2, persistent=False)

    def feat_rows(self, feats, slots: List[int], g0: int, g1: int) -> torch.Tensor:
        xyz = feats["templ_xyz"][slots]
        diff = xyz[:, g0:g1, None, :] - xyz[:, None, :, :]
        d2 = (diff**2).sum(-1)
        dgram = binned_one_hot(d2, self.dgram_bounds)
        tm = feats["templ_mask"][slots]
        pair_mask = (tm[:, g0:g1, None] * tm[:, None, :])[..., None]
        same_chain = (feats["asym_id"][g0:g1, None] == feats["asym_id"][None, :])[None, :, :, None].to(dgram.dtype)
        rt = feats["templ_restype"][slots]
        rt_i = rt[:, g0:g1, None, :].expand(-1, -1, int(rt.shape[1]), -1)
        rt_j = rt[:, None, :, :].expand(-1, g1 - g0, -1, -1)
        return torch.cat([dgram * pair_mask * same_chain, pair_mask, rt_i, rt_j], dim=-1)

    def u_rows(self, feats, z_rows: torch.Tensor, slots: List[int], g0: int, g1: int) -> torch.Tensor:
        """Embed rows g0:g1 of the given templates, following Alg.16 lines 1-5 + 8."""
        return self.linear_z(self.layer_norm_z(z_rows)).unsqueeze(0) + self.linear_a(
            self.feat_rows(feats, slots, g0, g1)
        )

    def closing_rows(self, u_rows_all_slots: torch.Tensor) -> torch.Tensor:
        t = torch.sum(u_rows_all_slots, dim=0) / self.cfg.T
        return self.linear_t(torch.relu(t))

    def forward(self, feats, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        N = int(z.shape[0])
        us = []
        for t in range(self.cfg.T):
            u = self.u_rows(feats, z, [t], 0, N)[0]
            for blk in self.pair_stack:
                u = blk(u, pair_mask)
            us.append(self.layer_norm_out(u))
        return self.closing_rows(torch.stack(us, dim=0))


class MSAEmbedder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.linear_m = nn.Linear(cfg.f_msa, cfg.c_m)
        self.linear_s = nn.Linear(cfg.c_s_in, cfg.c_m)

    def forward(self, feats, s_input, gen: torch.Generator):
        idx = torch.randperm(self.cfg.S_full, generator=gen)[: self.cfg.S]
        m = self.linear_m(feats["msa_feat"][idx]) + self.linear_s(s_input).unsqueeze(0)
        return m, feats["msa_mask_full"][idx]


class OuterProductMean(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.eps = 1e-3
        self.layer_norm = nn.LayerNorm(cfg.c_m)
        self.linear_1 = nn.Linear(cfg.c_m, cfg.c_opm)
        self.linear_2 = nn.Linear(cfg.c_m, cfg.c_opm)
        self.linear_out = nn.Linear(cfg.c_opm * cfg.c_opm, cfg.c_z)

    def operands(self, m, msa_mask):
        ln = self.layer_norm(m)
        mk = msa_mask.unsqueeze(-1)
        return self.linear_1(ln) * mk, self.linear_2(ln) * mk

    def norm_rows(self, msa_mask, g0: int, g1: int):
        return torch.einsum("si,sj->ij", msa_mask[:, g0:g1], msa_mask).unsqueeze(-1)

    def outer_rows(self, a_rows, b, norm_rows):
        outer = torch.einsum("sic,sjd->ijcd", a_rows, b)
        outer = self.linear_out(outer.reshape(outer.shape[0], outer.shape[1], -1))
        return outer / (norm_rows + self.eps)

    def forward(self, m, msa_mask):
        a, b = self.operands(m, msa_mask)
        return self.outer_rows(a, b, self.norm_rows(msa_mask, 0, int(m.shape[1])))


class MSAPairWeightedAveraging(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.H, self.c, self.inf = cfg.H_pwa, cfg.c_pwa, cfg.inf
        self.layer_norm_m = nn.LayerNorm(cfg.c_m)
        self.layer_norm_z = nn.LayerNorm(cfg.c_z)
        self.linear_z = nn.Linear(cfg.c_z, cfg.H_pwa, bias=False)
        self.linear_v = nn.Linear(cfg.c_m, cfg.H_pwa * cfg.c_pwa, bias=False)
        self.linear_g = nn.Linear(cfg.c_m, cfg.H_pwa * cfg.c_pwa, bias=False)
        self.linear_o = nn.Linear(cfg.H_pwa * cfg.c_pwa, cfg.c_m, bias=False)

    def rows_fn(self, m, z_rows, g0: int, g1: int, pair_mask):
        S, N = int(m.shape[0]), int(m.shape[1])
        m_ln = self.layer_norm_m(m)
        v = self.linear_v(m_ln).view(S, N, self.H, self.c).permute(2, 0, 1, 3)
        b = self.linear_z(self.layer_norm_z(z_rows)).permute(2, 0, 1)
        b = b + (self.inf * (pair_mask[g0:g1] - 1.0))[None]
        w = torch.softmax(b, dim=-1)
        o = torch.einsum("hij,hsjc->sihc", w, v)
        g = torch.sigmoid(self.linear_g(m_ln)).view(S, N, self.H, self.c)[:, g0:g1]
        return (o * g).reshape(S, g1 - g0, self.H * self.c)

    def forward(self, m, z, pair_mask):
        return self.linear_o(self.rows_fn(m, z, 0, int(m.shape[1]), pair_mask))


class MSABlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.outer_product_mean = OuterProductMean(cfg)
        self.msa_att_row = MSAPairWeightedAveraging(cfg)
        self.msa_transition = Transition(cfg.c_m)
        self.pair = PairBlock(cfg.c_z, cfg)

    def forward(self, m, z, msa_mask, pair_mask):
        z = z + self.outer_product_mean(m, msa_mask)
        m = m + self.msa_att_row(m, z, pair_mask)
        m = m + self.msa_transition(m, msa_mask)
        z = self.pair(z, pair_mask)
        return m, z


class DistogramHead(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.linear = nn.Linear(cfg.c_z, cfg.n_dist_bins)

    def forward(self, z):
        logits = self.linear(z)
        return logits + logits.transpose(0, 1)

    def contact_from_logits(self, logits_rows):
        return torch.softmax(logits_rows, dim=-1)[..., : self.cfg.n_contact_bins].sum(-1)


class ConfidenceHead(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.linear_i = nn.Linear(cfg.c_s_in, cfg.c_z, bias=False)
        self.linear_j = nn.Linear(cfg.c_s_in, cfg.c_z, bias=False)
        self.linear_d = nn.Linear(cfg.n_conf_dbins, cfg.c_z, bias=False)
        self.linear_s = nn.Linear(cfg.c_s_in, cfg.c_s)
        self.blocks = nn.ModuleList([PairformerBlock(cfg) for _ in range(cfg.n_conf_blocks)])
        self.linear_pae = nn.Linear(cfg.c_z, cfg.n_pae_bins)
        self.linear_pde = nn.Linear(cfg.c_z, cfg.n_pae_bins)
        self.linear_plddt = nn.Linear(cfg.c_s, cfg.n_plddt_bins)
        self.register_buffer("d_bounds", torch.linspace(3.0, 60.0, cfg.n_conf_dbins - 1), persistent=False)

    def embed_rows(self, s_input, z_rows, x, g0: int, g1: int):
        d = torch.sqrt(((x[g0:g1, None, :] - x[None, :, :]) ** 2).sum(-1) + self.cfg.eps)
        z = z_rows + self.linear_i(s_input)[g0:g1, None, :] + self.linear_j(s_input)[None, :, :]
        return z + self.linear_d(binned_one_hot(d, self.d_bounds))

    def single(self, s_input, s_trunk):
        return s_trunk + self.linear_s(s_input)

    def pae_rows(self, z_rows):
        return self.linear_pae(z_rows)

    def pde_rows(self, z_rows, zT_rows):
        return self.linear_pde(z_rows) + self.linear_pde(zT_rows)

    def forward(self, s_input, s_trunk, z_trunk, x, single_mask, pair_mask):
        N = int(z_trunk.shape[0])
        z = self.embed_rows(s_input, z_trunk, x, 0, N)
        s = self.single(s_input, s_trunk)
        for blk in self.blocks:
            s, z = blk(s, z, single_mask, pair_mask)
        return self.pae_rows(z), self.pde_rows(z, z.transpose(0, 1)), self.linear_plddt(s)


def tm_bin_centers(min_bin: float, max_bin: float, no_bins: int) -> torch.Tensor:
    width = (max_bin - min_bin) / no_bins
    return torch.arange(min_bin + 0.5 * width, max_bin, width)


def summaries_dense(pae_logits, pde_logits, contact, asym_id, has_frame, eps=1e-8) -> Dict[str, torch.Tensor]:
    """Compute AF3 confidence summaries and the expected PAE matrix on full tensors."""
    from tests.test_rowpair_logic import _dense_confidence_reference

    out = _dense_confidence_reference(
        pae_logits,
        pde_logits,
        contact,
        asym_id.long(),
        has_frame.bool(),
        torch.zeros_like(asym_id, dtype=torch.bool),
        eps=eps,
    )
    out["token_pair_pde"] = out.pop("token_pair_pde_f32")[0]
    centers = tm_bin_centers(0.0, 32.0, int(pae_logits.shape[-1])).to(pae_logits.device)
    out["token_pair_pae"] = (torch.softmax(pae_logits.unsqueeze(0), -1) @ centers)[0]
    return out


class DiffusionConditioning(nn.Module):
    def __init__(self, cfg: Config, pair_init: PairInit):
        super().__init__()
        self.cfg = cfg
        self._relpos = pair_init
        f_rel = (2 * cfg.relpos_k + 2) + 1
        self.layer_norm_z = nn.LayerNorm(cfg.c_z + f_rel)
        self.linear_z = nn.Linear(cfg.c_z + f_rel, cfg.c_z, bias=False)
        self.trans_z = nn.ModuleList([Transition(cfg.c_z, 2), Transition(cfg.c_z, 2)])
        self.layer_norm_s = nn.LayerNorm(cfg.c_s + cfg.c_s_in)
        self.linear_s = nn.Linear(cfg.c_s + cfg.c_s_in, cfg.c_s, bias=False)
        self.register_buffer("fourier_w", torch.randn(cfg.c_fourier) * 2.0, persistent=True)
        self.register_buffer("fourier_b", torch.rand(cfg.c_fourier), persistent=True)
        self.layer_norm_n = nn.LayerNorm(cfg.c_fourier)
        self.linear_n = nn.Linear(cfg.c_fourier, cfg.c_s, bias=False)
        self.trans_s = Transition(cfg.c_s, 2)

    def pair_rows(self, feats, z_rows, g0: int, g1: int):
        rel = self._relpos.relpos_rows(feats, g0, g1)
        z = self.linear_z(self.layer_norm_z(torch.cat([z_rows, rel], dim=-1)))
        for tr in self.trans_z:
            z = z + tr(z)
        return z

    def single(self, feats, s_trunk, s_input, t_hat: torch.Tensor):
        s = self.linear_s(self.layer_norm_s(torch.cat([s_trunk, s_input], dim=-1)))
        c_noise = 0.25 * torch.log(t_hat / self.cfg.sigma_data)
        n = torch.cos(2.0 * math.pi * (c_noise * self.fourier_w + self.fourier_b))
        s = s + self.linear_n(self.layer_norm_n(n)).unsqueeze(0)
        return s + self.trans_s(s)


class DiffusionTransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn = AttentionPairBias(cfg.c_a, cfg.c_z, cfg.H_dit, cfg.c_apb, cfg.inf, c_s=cfg.c_s)
        self.ada_ln = AdaLN(cfg.c_a, cfg.c_s)
        self.transition = Transition(cfg.c_a, 2)
        self.linear_ada_out = nn.Linear(cfg.c_s, cfg.c_a)

    def transition_rows(self, a_rows, s_rows):
        h = self.ada_ln(a_rows, s_rows)
        h = self.transition.linear_out(F.silu(self.transition.linear_1(h)) * self.transition.linear_2(h))
        return torch.sigmoid(self.linear_ada_out(s_rows)) * h

    def forward(self, a, s, z, mask):
        a = a + self.attn(a, z, mask, s)
        return a + self.transition_rows(a, s)


class DiffusionModule(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.linear_x = nn.Linear(3, cfg.c_a)
        self.linear_s = nn.Linear(cfg.c_s, cfg.c_a, bias=False)
        self.layer_norm_s = nn.LayerNorm(cfg.c_s)
        self.blocks = nn.ModuleList([DiffusionTransformerBlock(cfg) for _ in range(cfg.n_dit_blocks)])
        self.layer_norm_out = nn.LayerNorm(cfg.c_a)
        self.linear_out = nn.Linear(cfg.c_a, 3, bias=False)

    def token_act(self, x_noisy, t_hat, s_cond):
        sd = self.cfg.sigma_data
        r = x_noisy / torch.sqrt(t_hat**2 + sd**2)
        return self.linear_x(r) + self.linear_s(self.layer_norm_s(s_cond))

    def finish(self, a, x_noisy, t_hat):
        sd = self.cfg.sigma_data
        upd = self.linear_out(self.layer_norm_out(a))
        return (sd**2 / (sd**2 + t_hat**2)) * x_noisy + (sd * t_hat / torch.sqrt(sd**2 + t_hat**2)) * upd

    def forward(self, x_noisy, t_hat, s_cond, z_cond, mask):
        a = self.token_act(x_noisy, t_hat, s_cond)
        for blk in self.blocks:
            a = blk(a, s_cond, z_cond, mask)
        return self.finish(a, x_noisy, t_hat)


def noise_schedule(cfg: Config) -> torch.Tensor:
    smax, smin, rho = 3.0, 4e-4, 7.0
    t = torch.linspace(0, 1, cfg.n_steps + 1)
    return cfg.sigma_data * (smax ** (1 / rho) + t * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho


def sampler_dense(
    cfg: Config, dmod: DiffusionModule, cond: DiffusionConditioning, feats, s_input, s_trunk, z_trunk, mask, gen
):
    """Sample coordinates with AF3 Alg. 18, without augmentation.

    Returns [n_samples, N, 3].
    """
    sig = noise_schedule(cfg)
    N = int(s_trunk.shape[0])
    z_cond = cond.pair_rows(feats, z_trunk, 0, N)
    xs = []
    for _ in range(cfg.n_samples):
        x = sig[0] * torch.randn((N, 3), generator=gen)
        for i in range(1, cfg.n_steps + 1):
            c_prev, c = sig[i - 1], sig[i]
            gamma = 0.4 if c > 1.0 else 0.0
            t_hat = c_prev * (gamma + 1.0)
            eps = 1.003 * torch.sqrt((t_hat**2 - c_prev**2).clamp(min=0)) * torch.randn((N, 3), generator=gen)
            x_noisy = x + eps
            s_cond = cond.single(feats, s_trunk, s_input, t_hat)
            x_den = dmod(x_noisy, t_hat, s_cond, z_cond, mask)
            delta = (x_noisy - x_den) / t_hat
            x = x_noisy + 1.5 * (c - t_hat) * delta
        xs.append(x)
    return torch.stack(xs, 0)


class SyntheticAF3(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.pair_init = PairInit(cfg)
        self.layer_norm_z = nn.LayerNorm(cfg.c_z)
        self.linear_z = nn.Linear(cfg.c_z, cfg.c_z)
        self.layer_norm_s = nn.LayerNorm(cfg.c_s)
        self.linear_s = nn.Linear(cfg.c_s, cfg.c_s)
        self.template_embedder = TemplateEmbedder(cfg)
        self.msa_embedder = MSAEmbedder(cfg)
        self.msa_blocks = nn.ModuleList([MSABlock(cfg) for _ in range(cfg.n_msa_blocks)])
        self.pairformer = nn.ModuleList([PairformerBlock(cfg) for _ in range(cfg.n_pair_blocks)])
        self.distogram = DistogramHead(cfg)
        self.confidence = ConfidenceHead(cfg)
        self.cond = DiffusionConditioning(cfg, self.pair_init)
        self.diffusion = DiffusionModule(cfg)

    def recycle(self, z_prev_rows):
        return self.linear_z(self.layer_norm_z(z_prev_rows))


def build_model(cfg: Config, seed: int) -> SyntheticAF3:
    torch.manual_seed(int(seed))
    model = SyntheticAF3(cfg)
    g = torch.Generator().manual_seed(int(seed) + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn(p.shape, generator=g))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def rng(feats) -> torch.Generator:
    return torch.Generator().manual_seed(int(feats["x_init_noise_seed"]))


@torch.no_grad()
def forward_dense(model: SyntheticAF3, feats) -> Dict[str, torch.Tensor]:
    """Run the whole model on one device as the reference."""
    cfg = model.cfg
    gen = rng(feats)
    N = cfg.N
    token_mask = feats["token_mask"]
    pair_mask = token_mask[:, None] * token_mask[None, :]
    s_input, s_init, z_init = model.pair_init.dense(feats)
    s = torch.zeros_like(s_init)
    z = torch.zeros_like(z_init)
    for _cycle in range(cfg.n_cycles):
        z = z_init + model.recycle(z)
        z = z + model.template_embedder(feats, z, pair_mask)
        m, msa_mask = model.msa_embedder(feats, s_input, gen)
        for blk in model.msa_blocks:
            m, z = blk(m, z, msa_mask, pair_mask)
        s = s_init + model.linear_s(model.layer_norm_s(s))
        for blk in model.pairformer:
            s, z = blk(s, z, token_mask, pair_mask)
    out = {"s_trunk": s, "z_trunk": z}
    dist_logits = model.distogram(z)
    contact = model.distogram.contact_from_logits(dist_logits)
    out["distogram_logits"], out["contact_probs"] = dist_logits, contact
    x = sampler_dense(cfg, model.diffusion, model.cond, feats, s_input, s, z, token_mask, gen)
    out["coords"] = x
    for si in range(cfg.n_samples):
        pae, pde, plddt = model.confidence(s_input, s, z, x[si], token_mask, pair_mask)
        summ = summaries_dense(pae, pde, contact, feats["asym_id"], feats["has_frame"])
        out[f"plddt_logits.{si}"] = plddt
        out[f"pae_logits.{si}"] = pae
        for k, v in summ.items():
            out[f"{k}.{si}"] = v
    return out


if __name__ == "__main__":
    cfg = Config()
    model = build_model(cfg, 0)
    feats = make_features(cfg, 0)
    out = forward_dense(model, feats)
    for k, v in out.items():
        print(k, tuple(v.shape), float(v.float().abs().mean()))
