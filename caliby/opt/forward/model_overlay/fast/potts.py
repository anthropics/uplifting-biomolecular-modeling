# Copyright Generate Biomedicines, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified by Richard Shuai (2025).
#
# From Caliby's caliby/model/seq_denoiser/denoisers/seq_design/potts.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): adds a faster
# sampler, which uses CUDA graphs and sparse couplings, and can sample several sequences at once.

"""Layers for building Potts models.

This module contains layers for parameterizing Potts models from
graph embeddings.

Adapted from Chroma by Richard Shuai.
"""

from typing import Callable, Literal, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

import caliby.data.const as const
from caliby.model.seq_denoiser.denoisers.seq_design.potts_state_space import (
    map_potts_indices_to_af3,
    normalize_potts_inputs,
)
from chroma.layers import graph


class GraphPotts(nn.Module):
    """Conditional Random Field (conditional Potts model) layer on a graph.

    Arguments:
        dim_nodes (int): Hidden dimension of node tensor.
        dim_edges (int): Hidden dimension of edge tensor.
        num_states (int): Size of the vocabulary.
        parameterization (str): Parameterization choice in
            `{'linear', 'factor', 'score', 'score_zsum', 'score_scale'}`, or
            any of those suffixed with `_beta`, which will add in a globally
            learnable temperature scaling parameter.
        symmetric_J (bool): If True enforce symmetry of Potts model i.e.
            `J_ij(s_i, s_j) = J_ji(s_j, s_i)`.
        init_scale (float): Scale factor for the weights and couplings at
            initialization.
        dropout (float): Probability of per-dimension dropout on `[0,1]`.
        num_factors (int): Number of factors to use for the `factor`
            parameterization mode.
        beta_init (float): Initial temperature scaling factor for parameterizations
            with the `_beta` suffix.

    Inputs:
        node_h (torch.Tensor): Node features with shape
            `(num_batch, num_nodes, dim_nodes)`.
        edge_h (torch.Tensor): Edge features with shape
            `(num_batch, num_nodes, num_neighbors, dim_edges)`.
        edge_idx (torch.LongTensor): Edge indices with shape
            `(num_batch, num_nodes, num_neighbors)`.
        mask_i (torch.Tensor): Node mask with shape `(num_batch, num_nodes)`
        mask_ij (torch.Tensor): Edge mask with shape
             `(num_batch, num_nodes, num_neighbors)`

    Outputs:
        h (torch.Tensor): Potts model fields :math:`h_i(s_i)` with shape
            `(num_batch, num_nodes, num_states)`.
        J (Tensor): Potts model couplings :math:`J_{ij}(s_i, s_j)` with shape
            `(num_batch, num_nodes, num_neighbors, num_states, num_states)`.
    """

    def __init__(
        self,
        dim_nodes: int,
        dim_edges: int,
        num_states: int,
        parameterization: str = "score",
        symmetric_J: bool = True,
        init_scale: float = 0.1,
        dropout: float = 0.0,
        num_factors: Optional[int] = None,
        beta_init: float = 10.0,
    ):
        super(GraphPotts, self).__init__()
        self.dim_nodes = dim_nodes
        self.dim_edges = dim_edges
        self.num_states = num_states

        # Beta parameterization support temperature learning
        self.scale_beta = False
        if parameterization.endswith("_beta"):
            parameterization = parameterization.split("_beta")[0]
            self.scale_beta = True
            self.log_beta = nn.Parameter(np.log(beta_init) * torch.ones(1))

        self.init_scale = init_scale
        self.parameterization = parameterization
        self.symmetric_J = symmetric_J
        if self.parameterization == "linear":
            self.log_scale = nn.Parameter(np.log(init_scale) * torch.ones(1))
            self.W_h = nn.Linear(self.dim_nodes, self.num_states, bias=True)
            self.W_J = nn.Linear(self.dim_edges, self.num_states**2, bias=True)
        elif self.parameterization == "factor":
            self.log_scale = nn.Parameter(np.log(init_scale) * torch.ones(1))
            self.W_h = nn.Linear(self.dim_nodes, self.num_states, bias=True)
            self.W_J_left = nn.Linear(self.dim_edges, self.num_states**2, bias=True)
            self.W_J_right = nn.Linear(self.dim_edges, self.num_states**2, bias=True)
        elif self.parameterization == "score":
            if num_factors is None:
                num_factors = dim_edges
            self.num_factors = num_factors
            self.log_scale = nn.Parameter(np.log(init_scale) * torch.ones(1))
            self.W_h_bg = nn.Linear(self.dim_nodes, 1)
            self.W_J_bg = nn.Linear(self.dim_edges, 1)
            self.W_h = nn.Linear(self.dim_nodes, self.num_states, bias=True)
            self.W_J_left = nn.Linear(self.dim_edges, self.num_states * num_factors, bias=True)
            self.W_J_right = nn.Linear(self.dim_edges, self.num_states * num_factors, bias=True)
        elif self.parameterization == "score_zsum":
            if num_factors is None:
                num_factors = dim_edges
            self.num_factors = num_factors
            self.log_scale = nn.Parameter(np.log(init_scale) * torch.ones(1))
            self.W_h = nn.Linear(self.dim_nodes, self.num_states, bias=True)
            self.W_J_left = nn.Linear(self.dim_edges, self.num_states * num_factors, bias=True)
            self.W_J_right = nn.Linear(self.dim_edges, self.num_states * num_factors, bias=True)
        elif self.parameterization == "score_scale":
            if num_factors is None:
                num_factors = dim_edges
            self.num_factors = num_factors
            self.W_h_bg = nn.Linear(self.dim_nodes, 1)
            self.W_J_bg = nn.Linear(self.dim_edges, 1)
            self.W_h_log_scale = nn.Linear(self.dim_nodes, 1)
            self.W_J_log_scale = nn.Linear(self.dim_edges, 1)
            self.W_h = nn.Linear(self.dim_nodes, self.num_states)
            self.W_J_left = nn.Linear(self.dim_edges, self.num_states * num_factors)
            self.W_J_right = nn.Linear(self.dim_edges, self.num_states * num_factors)
        else:
            print(f"Unknown potts parameterization: {parameterization}")
            raise NotImplementedError
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_h: torch.Tensor,
        edge_h: torch.Tensor,
        edge_idx: torch.LongTensor,
        mask_i: torch.Tensor,
        mask_ij: torch.Tensor,
    ):
        mask_J = _mask_J(edge_idx, mask_i, mask_ij)

        if self.parameterization == "linear":
            # Compute site params (h) from node embeddings
            # Compute coupling params (J) from edge embeddings
            scale = torch.exp(self.log_scale)
            h = scale * mask_i.unsqueeze(-1) * self.W_h(node_h)
            J = scale * mask_J.unsqueeze(-1) * self.W_J(edge_h)
            J = J.view(list(edge_h.size())[:3] + ([self.num_states] * 2))
        elif self.parameterization == "factor":
            scale = torch.exp(self.log_scale)
            h = scale * mask_i.unsqueeze(-1) * self.W_h(node_h)
            mask_J = scale * mask_J.unsqueeze(-1)
            shape_J = list(edge_h.size())[:3] + ([self.num_states] * 2)
            J_left = (mask_J * self.W_J_left(edge_h)).view(shape_J)
            J_right = (mask_J * self.W_J_right(edge_h)).view(shape_J)
            J = torch.matmul(J_left, J_right)
            J = self.dropout(J)
            # Zero-sum gauge
            h = h - h.mean(-1, keepdim=True)
            J = J - J.mean(-1, keepdim=True) - J.mean(-2, keepdim=True) + J.mean(dim=[-1, -2], keepdim=True)
        elif self.parameterization == "score":
            node_h = self.dropout(node_h)
            edge_h = self.dropout(edge_h)

            scale = torch.exp(self.log_scale)
            mask_h = scale * mask_i.unsqueeze(-1)
            mask_J = scale * mask_J.unsqueeze(-1)
            h = mask_h * self.W_h(node_h)

            shape_J_prefix = list(edge_h.size())[:3]
            J_left = (mask_J * self.W_J_left(edge_h)).view(shape_J_prefix + [self.num_states, self.num_factors])
            J_right = (mask_J * self.W_J_right(edge_h)).view(shape_J_prefix + [self.num_factors, self.num_states])
            J = torch.matmul(J_left, J_right)

            # Zero-sum gauge
            h = h - h.mean(-1, keepdim=True)
            J = J - J.mean(-1, keepdim=True) - J.mean(-2, keepdim=True) + J.mean(dim=[-1, -2], keepdim=True)

            # Background components
            h = h + mask_h * self.W_h_bg(node_h)
            J = J + (mask_J * self.W_J_bg(edge_h)).unsqueeze(-1)
        elif self.parameterization == "score_zsum":
            node_h = self.dropout(node_h)
            edge_h = self.dropout(edge_h)

            scale = torch.exp(self.log_scale)
            mask_h_scale = scale * mask_i.unsqueeze(-1)
            mask_J_scale = scale * mask_J.unsqueeze(-1)
            h = mask_h_scale * self.W_h(node_h)

            shape_J_prefix = list(edge_h.size())[:3]
            J_left = (mask_J_scale * self.W_J_left(edge_h)).view(shape_J_prefix + [self.num_states, self.num_factors])
            J_right = (mask_J_scale * self.W_J_right(edge_h)).view(shape_J_prefix + [self.num_factors, self.num_states])
            J = torch.matmul(J_left, J_right)
            J = self.dropout(J)

            # Zero-sum gauge
            J = J - J.mean(-1, keepdim=True) - J.mean(-2, keepdim=True) + J.mean(dim=[-1, -2], keepdim=True)

            # Subtract off J background average
            mask_J = mask_J.view(list(mask_J.size()) + [1, 1])
            J_i_avg = J.sum(dim=[1, 2], keepdim=True) / mask_J.sum([1, 2], keepdim=True)
            J = mask_J * (J - J_i_avg)
        elif self.parameterization == "score_scale":
            node_h = self.dropout(node_h)
            edge_h = self.dropout(edge_h)

            mask_h = mask_i.unsqueeze(-1)
            mask_J = mask_J.unsqueeze(-1)
            h = mask_h * self.W_h(node_h)

            shape_J_prefix = list(edge_h.size())[:3]
            J_left = (mask_J * self.W_J_left(edge_h)).view(shape_J_prefix + [self.num_states, self.num_factors])
            J_right = (mask_J * self.W_J_right(edge_h)).view(shape_J_prefix + [self.num_factors, self.num_states])
            J = torch.matmul(J_left, J_right)

            # Zero-sum gauge
            h = h - h.mean(-1, keepdim=True)
            J = J - J.mean(-1, keepdim=True) - J.mean(-2, keepdim=True) + J.mean(dim=[-1, -2], keepdim=True)

            # Background components
            log_scale = np.log(self.init_scale)
            h_scale = torch.exp(self.W_h_log_scale(node_h) + log_scale)
            J_scale = torch.exp(self.W_J_log_scale(edge_h) + 2 * log_scale).unsqueeze(-1)
            h_bg = mask_h * self.W_h_bg(node_h)
            J_bg = (mask_J * self.W_J_bg(edge_h)).unsqueeze(-1)
            h = h_scale * (h + h_bg)
            J = J_scale * (J + J_bg)

        if self.symmetric_J:
            J = self._symmetrize_J(J, edge_idx, mask_ij)

        if self.scale_beta:
            beta = torch.exp(self.log_beta)
            h = beta * h
            J = beta * J
        return h, J

    def _symmetrize_J_serial(self, J, edge_idx, mask_ij):
        """Enforce symmetry of J matrices, serial version."""
        num_batch, num_residues, num_k, num_states, _ = list(J.size())

        # Symmetrization based on raw indexing - extremely slow; for debugging
        import time

        _start = time.time()
        J_symm = torch.zeros_like(J)
        for b in range(J.size(0)):
            for i in range(J.size(1)):
                for k_i in range(J.size(2)):
                    for k_j in range(J.size(2)):
                        j = edge_idx[b, i, k_i]
                        if edge_idx[b, j, k_j] == i:
                            J_symm[b, i, k_i, :, :] = (J[b, i, k_i, :, :] + J[b, j, k_j, :, :].transpose(-1, -2)) / 2.0
        speed = J.size(0) * J.size(1) / (time.time() - _start)
        print(f"symmetrized at {speed} residue/s")
        return J_symm

    def _symmetrize_J(self, J, edge_idx, mask_ij):
        """Enforce symmetry of J matrices via adding J_ij + J_ji^T"""
        num_batch, num_residues, num_k, num_states, _ = list(J.size())

        # Flatten and gather J_ji matrices using transpose indexing
        J_flat = J.view(num_batch, num_residues, num_k, -1)
        J_flat_transpose, mask_ji = graph.collect_edges_transpose(J_flat, edge_idx, mask_ij)
        J_transpose = J_flat_transpose.view(num_batch, num_residues, num_k, num_states, num_states)
        # Transpose J_ji matrices to symmetrize as (J_ij + J_ji^T)/2
        J_transpose = J_transpose.transpose(-2, -1)
        mask_ji = (0.5 * mask_ji).view(num_batch, num_residues, num_k, 1, 1)
        J_symm = mask_ji * (J + J_transpose)
        return J_symm

    def energy(
        self,
        S: torch.LongTensor,
        h: torch.Tensor,
        J: torch.Tensor,
        edge_idx: torch.LongTensor,
    ) -> torch.Tensor:
        """Compute Potts model energy from sequence.

        Inputs:
            S (torch.LongTensor): AF3-indexed sequence with shape `(num_batch, num_nodes)`.
            h (torch.Tensor): Potts model fields :math:`h_i(s_i)` with shape
                `(num_batch, num_nodes, num_states)`.
            J (Tensor): Potts model couplings :math:`J_{ij}(s_i, s_j)` with shape
                `(num_batch, num_nodes, num_neighbors, num_states, num_states)`.
            edge_idx (torch.LongTensor): Edge indices with shape
                `(num_batch, num_nodes, num_neighbors)`.

        Outputs:
            U (torch.Tensor): Potts total energies with shape `(num_batch)`.
                Lower energies are more favorable.
        """
        U, _ = compute_potts_energy(S=S, h=h, J=J, edge_idx=edge_idx, mask_i=None, mask_ij=None)
        return U

    def pseudolikelihood(
        self,
        S: torch.LongTensor,
        h: torch.Tensor,
        J: torch.Tensor,
        edge_idx: torch.LongTensor,
    ) -> torch.Tensor:
        """Compute Potts pseudolikelihood from sequence

        Inputs:
            S (torch.LongTensor): AF3-indexed sequence with shape `(num_batch, num_nodes)`.
            h (torch.Tensor): Potts model fields :math:`h_i(s_i)` with shape
                `(num_batch, num_nodes, num_states)`.
            J (Tensor): Potts model couplings :math:`J_{ij}(s_i, s_j)` with shape
                `(num_batch, num_nodes, num_neighbors, num_states, num_states)`.
            edge_idx (torch.LongTensor): Edge indices with shape
                `(num_batch, num_nodes, num_neighbors)`.

        Outputs:
            log_probs (torch.Tensor): Potts log-pseudolihoods with shape
                `(num_batch, num_nodes, len(const.POTTS_TOKENS))`.
        """
        S_reduced, h, J, _ = normalize_potts_inputs(S=S, h=h, J=J, mask_i=None)

        # Gather J [Batch,i,j,A_i,A_j] => J_ij(:,A_j) [Batch,i,j,A_i]
        S_j = graph.collect_neighbors(S_reduced.unsqueeze(-1), edge_idx)
        S_j = S_j.unsqueeze(-1).expand(-1, -1, -1, h.shape[-1], -1)
        J_ij = torch.gather(J, -1, S_j).squeeze(-1)

        # Sum out J contributions
        J_i = J_ij.sum(2)

        logits = h + J_i
        log_probs = F.log_softmax(-logits, dim=-1)
        return log_probs

    def sample(
        self,
        h: torch.Tensor,
        J: torch.Tensor,
        edge_idx: torch.LongTensor,
        mask_i: torch.Tensor,
        mask_ij: torch.Tensor,
        S: Optional[torch.LongTensor] = None,
        mask_sample: Optional[torch.Tensor] = None,
        num_sweeps: int = 100,
        temperature: float = 0.1,
        temperature_init: float = 1.0,
        penalty_func: Optional[Callable[[torch.LongTensor], torch.Tensor]] = None,
        differentiable_penalty: bool = True,
        rejection_step: bool = False,
        proposal: Literal["dlmc", "chromatic"] = "dlmc",
        verbose: bool = False,
        edge_idx_coloring: Optional[torch.LongTensor] = None,
        mask_ij_coloring: Optional[torch.Tensor] = None,
    ) -> tuple[torch.LongTensor, torch.Tensor]:
        """Sample from Potts model with Chromatic Gibbs sampling.

        Args:
            h: Potts model fields :math:`h_i(s_i)` with shape
                `(num_batch, num_nodes, num_states)`.
            J: Potts model couplings :math:`J_{ij}(s_i, s_j)` with shape
                `(num_batch, num_nodes, num_neighbors, num_states, num_states)`.
            edge_idx (torch.LongTensor): Edge indices with shape
                `(num_batch, num_nodes, num_neighbors)`.
            mask_i (torch.Tensor): Node mask with shape `(num_batch, num_nodes)`.
            mask_ij (torch.Tensor): Edge mask with shape
                `(num_batch, num_nodes, num_neighbors)`.
            S (torch.LongTensor, optional): Sequence for initialization with
                shape `(num_batch, num_nodes)`.
            mask_sample (torch.Tensor, optional): Binary sampling mask indicating
                positions which are free to change with shape
                `(num_batch, num_nodes)` or which tokens are acceptable at each position
                with shape `(num_batch, num_nodes, alphabet)`.
            num_sweeps (int): Number of sweeps of Chromatic Gibbs to perform,
                i.e. the depth of sampling as measured by the number of times
                every position has had an opportunity to update.
            temperature (float): Final sampling temperature.
            temperature_init (float): Initial sampling temperature, which will
                be linearly interpolated to `temperature` over the course of
                the burn in phase.
            penalty_func (Callable, optional): An optional penalty function which
                takes a sequence `S` and outputes a `(num_batch)` shaped tensor
                of energy adjustments, for example as regularization.
            differentiable_penalty (bool): If True, gradients of penalty function
                will be used to adjust the proposals.
            rejection_step (bool): If True, perform a Metropolis-Hastings
                rejection step.
            proposal (str): MCMC proposal for Potts sampling. Currently implemented
                proposals are `dlmc` for Discrete Langevin Monte Carlo [1] or `chromatic`
                for Gibbs sampling with graph coloring.
                [1] Sun et al. Discrete Langevin Sampler via Wasserstein Gradient Flow (2023).
            verbose (bool): If True print verbose output during sampling.
            edge_idx_coloring (torch.LongerTensor, optional): Alternative
                graph dependency structure that can be provided for the
                Chromatic Gibbs algorithm when it performs initial graph
                coloring. Has shape
                    `(num_batch, num_nodes, num_neighbors_coloring)`.
            mask_ij_coloring (torch.Tensor): Edge mask for the alternative dependency
                structure with shape `(num_batch, num_nodes, num_neighbors_coloring)`.

        Returns:
            S (torch.LongTensor): Sampled AF3-indexed sequences with
                shape `(num_batch, num_nodes)`.
            U (torch.Tensor): Sampled energies with shape `(num_batch)`. Lower
                is more favorable.
        """
        S_sample, U_sample = sample_potts(
            h,
            J,
            edge_idx,
            mask_i,
            mask_ij,
            S=S,
            mask_sample=mask_sample,
            num_sweeps=num_sweeps,
            temperature=temperature,
            temperature_init=temperature_init,
            penalty_func=penalty_func,
            differentiable_penalty=differentiable_penalty,
            rejection_step=rejection_step,
            proposal=proposal,
            verbose=verbose,
            edge_idx_coloring=edge_idx_coloring,
            mask_ij_coloring=mask_ij_coloring,
        )

        return S_sample, U_sample

    def sample_multiseq(self, n_seqs: int, *args, **kwargs):
        """Return `n_seqs` (S, U) pairs, matching `n_seqs` calls to `sample()`."""
        kwargs.setdefault("temperature", 0.1)  # Use the defaults of `sample()`, not those of `sample_potts()`.
        kwargs.setdefault("verbose", False)
        return sample_potts_multiseq(n_seqs, *args, **kwargs)


def compute_potts_energy(
    *,
    S: torch.LongTensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor | None,
    mask_ij: torch.Tensor | None,
    return_energy_components: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Potts energies for an AF3-indexed sequence.

    Args:
        S (torch.LongTensor): AF3-indexed sequence with shape `(num_batch, num_nodes)`.
        h (torch.Tensor): Field tensor with shape `(num_batch, num_nodes, C)`,
            where `C` is either `const.AF3_ENCODING.n_tokens` or
            `len(const.POTTS_TOKENS)`.
        J (Tensor): Coupling tensor with shape
            `(num_batch, num_nodes, num_neighbors, C, C)` using the same state
            dimension as `h`.
        mask_i (torch.Tensor): Optional node mask with shape `(num_batch, num_nodes)`.
        mask_ij (torch.Tensor): Optional edge mask with shape
            `(num_batch, num_nodes, num_neighbors)`.
        edge_idx (torch.LongTensor): Edge indices with shape
            `(num_batch, num_nodes, num_neighbors)`.
        return_energy_components (bool): If True, also return the field and
            coupling contributions to the total energy.

    Returns:
        U (torch.Tensor): Potts total energies with shape `(num_batch)`.
            Lower energies are more favorable.
        U_i (torch.Tensor): Potts local conditional energies in `const.POTTS_TOKENS`
            order with shape `(num_batch, num_nodes, len(const.POTTS_TOKENS))`.
        E_field (torch.Tensor, optional): Field energy contributions with shape `(num_batch)`.
            Only returned if `return_energy_components=True`.
        E_coupling (torch.Tensor, optional): Coupling energy contributions with shape `(num_batch)`.
            Only returned if `return_energy_components=True`.
    """
    S_reduced, h, J, _ = normalize_potts_inputs(S=S, h=h, J=J, mask_i=mask_i)
    return _compute_potts_energy_reduced(
        S=S_reduced,
        h=h,
        J=J,
        edge_idx=edge_idx,
        mask_i=mask_i,
        mask_ij=mask_ij,
        return_energy_components=return_energy_components,
    )


def _compute_potts_energy_reduced(
    *,
    S: torch.LongTensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor | None,
    mask_ij: torch.Tensor | None,
    return_energy_components: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Potts energies for reduced-state inputs.

    Args:
        S: Sequence tensor with shape `(num_batch, num_nodes)` indexed by
            `const.POTTS_TOKENS`.
        h: Field tensor with shape `(num_batch, num_nodes, len(const.POTTS_TOKENS))`.
        J: Coupling tensor with shape
            `(num_batch, num_nodes, num_neighbors, len(const.POTTS_TOKENS), len(const.POTTS_TOKENS))`.
        edge_idx: Edge indices with shape `(num_batch, num_nodes, num_neighbors)`.
        mask_i: Optional node mask with shape `(num_batch, num_nodes)`.
        mask_ij: Optional edge mask with shape `(num_batch, num_nodes, num_neighbors)`.
        return_energy_components: If `True`, also return the field and coupling
            contributions to the total energy.
    """

    # Mask out nodes and edges that are not present.
    if mask_i is not None:
        h = h * mask_i[..., None]
    if mask_ij is not None:
        J = J * mask_ij[..., None, None]

    S_j = graph.collect_neighbors(S.unsqueeze(-1), edge_idx)
    S_j = S_j.unsqueeze(-1).expand(-1, -1, -1, h.shape[-1], -1)
    J_ij = torch.gather(J, -1, S_j).squeeze(-1)

    # Sum out J contributions to yield local conditionals
    J_i = J_ij.sum(2)
    U_i = h + J_i

    # Correct for double counting in total energy
    U = (torch.gather(U_i, -1, S[..., None]) - 0.5 * torch.gather(J_i, -1, S[..., None])).sum((1, 2))

    if return_energy_components:
        # Field energy: contribution from fields h_i(s_i)
        U_field = torch.gather(h, -1, S[..., None]).sum((1, 2))
        # Coupling energy: contribution from couplings J_ij(s_i, s_j), with 0.5 factor to correct for double counting
        U_coupling = 0.5 * torch.gather(J_i, -1, S[..., None]).sum((1, 2))
        return U, U_i, U_field, U_coupling

    return U, U_i


@torch.no_grad()
def _color_graph(edge_idx, mask_ij, max_iter=100):
    """Stochastic graph coloring."""
    # Randomly assign initial colors
    B, N, K = edge_idx.shape
    # By Brooks we only need K + 1, but one extra color aids convergence
    num_colors = K + 2
    S = torch.randint(0, num_colors, (B, N), device=edge_idx.device)

    # Ignore self-attachement
    ix = torch.arange(edge_idx.shape[1], device=edge_idx.device)[None, ..., None]
    mask_ij = (mask_ij * torch.ne(edge_idx, ix).float())[..., None]

    # Iteratively replace clashing sites with an available color
    i = 0
    total_clashes = 1
    while total_clashes > 0 and i < max_iter:
        # Tabulate available colors in neighborhood
        O_i = F.one_hot(S, num_colors).float()
        N_i = (mask_ij * graph.collect_neighbors(O_i, edge_idx)).sum(2)
        clashes = (O_i * N_i).sum(-1)
        N_i = torch.where(N_i > 0, -float("inf") * torch.ones_like(N_i), N_i)

        # Resample from this distribution where clashing
        S_new = torch.distributions.categorical.Categorical(logits=N_i).sample()
        S = torch.where(clashes > 0, S_new, S)
        i += 1
        total_clashes = clashes.sum().item()
    return S


@torch.no_grad()
def sample_potts(
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor,
    mask_ij: torch.Tensor,
    S: Optional[torch.LongTensor] = None,
    mask_sample: Optional[torch.Tensor] = None,
    num_sweeps: int = 100,
    temperature: float = 1.0,
    temperature_init: float = 1.0,
    annealing_fraction: float = 0.8,
    penalty_func: Optional[Callable[[torch.LongTensor], torch.Tensor]] = None,
    differentiable_penalty: bool = True,
    rejection_step: bool = False,
    proposal: Literal["dlmc", "chromatic"] = "dlmc",
    verbose: bool = True,
    return_trajectory: bool = False,
    thin_sweeps: int = 3,
    edge_idx_coloring: Optional[torch.LongTensor] = None,
    mask_ij_coloring: Optional[torch.Tensor] = None,
) -> Union[
    tuple[torch.LongTensor, torch.Tensor],
    tuple[torch.LongTensor, torch.Tensor, list[torch.LongTensor], list[torch.Tensor]],
]:
    """Sample from a Potts model.

    Args:
        h (torch.Tensor): Field tensor with shape `(num_batch, num_nodes, C)`,
            where `C` is either `const.AF3_ENCODING.n_tokens` or
            `len(const.POTTS_TOKENS)`.
        J (Tensor): Coupling tensor with shape
            `(num_batch, num_nodes, num_neighbors, C, C)` using the same state
            dimension as `h`.
        edge_idx (torch.LongTensor): Edge indices with shape
            `(num_batch, num_nodes, num_neighbors)`.
        mask_i (torch.Tensor): Node mask with shape `(num_batch, num_nodes)`.
        mask_ij (torch.Tensor): Edge mask with shape
            `(num_batch, num_nodes, num_neighbors)`.
        S (torch.LongTensor, optional): AF3-indexed sequence for initialization
            with shape `(num_batch, num_nodes)`.
        mask_sample (torch.Tensor, optional): Binary sampling mask indicating
            positions which are free to change with shape
            `(num_batch, num_nodes)` or which tokens are acceptable at each position
            with shape `(num_batch, num_nodes, alphabet)`. A 3D mask may use the
            AF3 token axis or the reduced Potts token axis.
        num_sweeps (int): Number of sweeps of Chromatic Gibbs to perform,
            i.e. the depth of sampling as measured by the number of times
            every position has had an opportunity to update.
        temperature (float): Final sampling temperature.
        temperature_init (float): Initial sampling temperature, which will
            be linearly interpolated to `temperature` over the course of
            the burn in phase.
        annealing_fraction (float): Fraction of the total sampling run during
            which temperature annealing occurs.
        penalty_func (Callable, optional): An optional penalty function which
            takes a sequence `S` and outputes a `(num_batch)` shaped tensor
            of energy adjustments, for example as regularization.
        differentiable_penalty (bool): If True, gradients of penalty function
            will be used to adjust the proposals.
        rejection_step (bool): If True, perform a Metropolis-Hastings
            rejection step.
        proposal (str): MCMC proposal for Potts sampling. Currently implemented
                proposals are `dlmc` for Discrete Langevin Monte Carlo [1] or `chromatic`
                for Gibbs sampling with graph coloring.
                [1] Sun et al. Discrete Langevin Sampler via Wasserstein Gradient Flow (2023).
        verbose (bool): If True print verbose output during sampling.
        return_trajectory (bool): If True, also output the sampling trajectories
            of `S` and `U`.
        thin_sweeps (int): When returning trajectories, only save every `thin_sweeps`
            state to reduce memory usage.
        edge_idx_coloring (torch.LongerTensor, optional): Alternative
            graph dependency structure that can be provided for the
            Chromatic Gibbs algorithm when it performs initial graph
            coloring. Has shape
                `(num_batch, num_nodes, num_neighbors_coloring)`.
        mask_ij_coloring (torch.Tensor): Edge mask for the alternative dependency
            structure with shape `(num_batch, num_nodes, num_neighbors_coloring)`.

    Returns:
        S (torch.LongTensor): Sampled AF3-indexed sequences with
            shape `(num_batch, num_nodes)`.
        U (torch.Tensor): Sampled energies with shape `(num_batch)`. Lower is more
            favorable.
        S_trajectory (list[torch.LongTensor]): List of sampled sequences through
            time, each AF3-indexed with shape `(num_batch, num_nodes)`.
        U_trajectory (list[torch.Tensor]): List of sampled energies through time
            each with shape `(num_batch)`.
    """
    _lvl = _fast_sampler_level()
    if _lvl > 0 and not _x_fs.is_patched():
        _why = _x_fs.refusal(proposal, rejection_step, differentiable_penalty, bool(h.is_cuda), return_trajectory)  # Reason this call can't use the fast sampler, or None.
        if _why is None:
            with torch.cuda.device_of(h), _x_fs.gpu_lock(h.device):  # Capture CUDA graphs on the device that holds h.
                return _sample_potts_fast(
                    h, J, edge_idx, mask_i, mask_ij, S, mask_sample, num_sweeps, temperature, temperature_init,
                    annealing_fraction, penalty_func, verbose, _lvl,
                )
        _x_fs.note_stock(_why)  # Fall back to upstream's sampler and log the reason.

    S_reduced, h, J, mask_sample_reduced = normalize_potts_inputs(
        S=S,
        h=h,
        J=J,
        mask_i=mask_i,
        mask_S=mask_sample,
    )

    # Initialize masked proposals and mask h
    mask_S, mask_mutatable, S_reduced = init_sampling_masks(-h, mask_sample_reduced, S_reduced)
    h_numerical_zero = h.max() + 1e3 * max(1.0, temperature)
    h = torch.where(mask_S > 0, h, h_numerical_zero * torch.ones_like(h))

    # Block update schedule
    if proposal == "chromatic":
        if edge_idx_coloring is None:
            edge_idx_coloring = edge_idx
        if mask_ij_coloring is None:
            mask_ij_coloring = mask_ij
        schedule = _color_graph(edge_idx_coloring, mask_ij_coloring)
        num_colors = schedule.max() + 1
        num_iterations = num_colors * num_sweeps
    else:
        num_iterations = num_sweeps

    num_iterations_annealing = int(annealing_fraction * num_iterations)
    temperatures = np.linspace(temperature_init, temperature, num_iterations_annealing).tolist() + [temperature] * (
        num_iterations - num_iterations_annealing
    )

    if proposal == "chromatic":
        _energy_proposal = lambda _S, _T: _potts_proposal_gibbs(
            _S,
            h,
            J,
            edge_idx,
            mask_i,
            mask_ij,
            T=_T,
            penalty_func=penalty_func,
            differentiable_penalty=differentiable_penalty,
        )
    elif proposal == "dlmc":
        _energy_proposal = lambda _S, _T: _potts_proposal_dlmc(
            _S,
            h,
            J,
            edge_idx,
            mask_i,
            mask_ij,
            T=_T,
            penalty_func=penalty_func,
            differentiable_penalty=differentiable_penalty,
        )
    else:
        raise NotImplementedError

    cumulative_sweeps = 0
    if return_trajectory:
        S_trajectory = []
        U_trajectory = []
    for i, T_i in enumerate(tqdm(temperatures, desc="Potts Sampling", leave=False)):
        # Cycle through Gibbs updates random sites to the update with fixed prob
        if proposal == "chromatic":
            mask_update = schedule.eq(i % num_colors)
        else:
            mask_update = torch.ones_like(S_reduced) > 0
        if mask_mutatable is not None:
            mask_update = mask_update * (mask_mutatable > 0)

        # Compute current energy and local conditionals
        U, logp = _energy_proposal(S_reduced, T_i)

        # Propose
        S_new = torch.distributions.categorical.Categorical(logits=logp).sample()
        S_new = torch.where(mask_update, S_new, S_reduced)

        # Metropolis-Hastings adjusment
        if rejection_step:

            def _flux(_U, _logp, _S):
                logp_transition = torch.gather(_logp, -1, _S[..., None])
                _logp_ij = (mask_update.float() * logp_transition[..., 0]).sum(1)
                flux = -_U / T_i + _logp_ij
                return flux

            U_new, logp_new = _energy_proposal(S_new, T_i)

            _flux_backward = _flux(U_new, logp_new, S_reduced)
            _flux_forward = _flux(U, logp, S_new)
            acc_ratio = torch.exp((_flux_backward - _flux_forward)).clamp(max=1.0)
            if verbose:  # and i % 100 == 0:
                print(
                    f"{(U_new - U).mean().item():0.2f}"
                    f"\t{(_flux_backward - _flux_forward).mean().item():0.2f}"
                    f"\t{acc_ratio.mean().item():0.2f}"
                )
            u = torch.bernoulli(acc_ratio)[..., None]
            S_reduced = torch.where(u > 0, S_new, S_reduced)
            cumulative_sweeps += (u * mask_update).sum(1).mean().item() / S_reduced.shape[1]
        else:
            S_reduced = S_new
            cumulative_sweeps += (mask_update).float().sum(1).mean().item() / S_reduced.shape[1]

        if return_trajectory and i % (thin_sweeps) == 0:
            S_trajectory.append(S_reduced)
            U_trajectory.append(U)

        U, _ = _compute_potts_energy_reduced(
            S=S_reduced, h=h, J=J, edge_idx=edge_idx, mask_i=mask_i, mask_ij=mask_ij
        )

    if verbose:
        print(f"Effective number of sweeps: {cumulative_sweeps}")
    S = map_potts_indices_to_af3(S_reduced)
    if return_trajectory:
        S_trajectory = [map_potts_indices_to_af3(S_i) for S_i in S_trajectory]
    if return_trajectory:
        return S, U, S_trajectory, U_trajectory
    else:
        return S, U


# Fast sampler, enabled by CALIBY_FAST_SAMPLER.
#
# Level 1 avoids per-sweep host syncs but keeps upstream's ops and random draws. Level 2 also
# captures one sweep as a CUDA graph and replays it. Used only for the dlmc proposal on CUDA with
# `differentiable_penalty=True` and no rejection step or trajectory.
import os as _os

import caliby_opt.fast_sampler as _x_fs


def _fast_sampler_level() -> int:
    try:
        return int(_os.environ.get("CALIBY_FAST_SAMPLER", "0"))
    except ValueError:
        return 0


def _categorical_sample_nocheck(logits_in: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Replicate torch.distributions.Categorical(logits=logits_in).sample() bit for bit.

    Skips the validity checks, which sync with the host. `generator=None` uses the device default.
    """
    B, N, C = logits_in.shape
    logits = logits_in - logits_in.logsumexp(dim=-1, keepdim=True)   # Categorical.__init__
    probs = F.softmax(logits, dim=-1)                                 # Categorical.probs
    probs_2d = probs.reshape(-1, C)                                   # Categorical.sample
    # Exponential draws, as in the multinomial fast path (Distributions.cpp).
    q = torch.empty_like(probs_2d).exponential_(1, generator=generator)
    q = probs_2d / q
    S = q.argmax(dim=-1, keepdim=True)                                # argmax_out(result, q, -1, keepdim=True)
    return S.T.reshape(B, N)



# KIT: modified (2026-08-23) to add an exact energy for sparse J. Enabled by
# CALIBY_X_SPARSE_EXACT.
#
# With sparse J, the fast sampler rebuilds the J_ij of upstream's dense path and sums it the same
# way. Used only when each edge_idx row has distinct, in-range indices.


def _x_sparse_exact_level() -> int:
    try:
        return int(_os.environ.get("CALIBY_X_SPARSE_EXACT", "0"))
    except ValueError:
        return 0


class _XSparseExactEnergy:
    """Compute upstream's dense Potts energy bit for bit from sparse [B, N, K, C, C] couplings."""

    def __init__(self, J, edge_idx, mask_i, mask_ij, level):
        B, N, K, C, C2 = J.shape
        assert C == C2 and edge_idx.shape == (B, N, K)
        dev = J.device
        self.B, self.N, self.K, self.C, self.level = B, N, K, C, level
        ei = edge_idx.long()
        # Require in-range, distinct neighbors, since upstream sums duplicates when building dense J.
        in_range = bool(((ei >= 0) & (ei < N)).all().item())
        srt = ei.sort(dim=-1).values
        distinct = bool((srt[..., 1:] != srt[..., :-1]).all().item()) if K > 1 else True
        self.ok = in_range and distinct
        if not self.ok:
            return
        # Build masks exactly as _fold_symmetry_pos builds them for the dense tensor.
        mi = mask_i
        mi_j = torch.gather(mi, 1, ei.reshape(B, N * K)).reshape(B, N, K)
        m = (mask_ij > 0) * (mi[:, :, None] * mi_j)
        J_m = (J.new_zeros(()) + J) * m[..., None, None]  # Adding 0.0 matches upstream's zeros.index_add_(J).
        # Per-edge lookup table, transposed so that the neighbor's state s_j selects a row.
        self.T = J_m.transpose(-1, -2).contiguous().view(B * N * K, C, C)
        b_ar = torch.arange(B, device=dev)[:, None, None]
        i_ar = torch.arange(N, device=dev)[None, :, None]
        self.lin = ((b_ar * N + i_ar) * N + ei).reshape(-1)  # Row index into the buffer viewed as [B*N*N, C].
        self.jflat = (b_ar * N + ei).reshape(-1)  # Index into S.view(-1) giving s_j for each edge.
        self.e_ar = torch.arange(B * N * K, device=dev)
        self.buf = torch.zeros(B, N, N, C, device=dev, dtype=J.dtype) if level >= 2 else None

    def fork(self):
        """Return a copy that shares the lookup tables but has its own energy buffer."""
        import copy as _copy
        o = _copy.copy(self)
        o.buf = torch.zeros_like(self.buf) if self.buf is not None else None
        return o

    def energy(self, S, h_m):
        """Return the same (U, U_i) as _compute_potts_energy_reduced on the dense couplings."""
        B, N, K, C = self.B, self.N, self.K, self.C
        s_j = S.reshape(-1)[self.jflat]  # [B*N*K]
        vals = self.T[self.e_ar, s_j]  # [B*N*K, C]
        if self.buf is None:
            J_ij = torch.zeros(B, N, N, C, device=S.device, dtype=vals.dtype)
        else:
            J_ij = self.buf
            J_ij.zero_()
        J_ij.view(B * N * N, C).index_copy_(0, self.lin, vals)  # Slots without an edge stay +0.0.
        # Below are upstream's lines, verbatim, to keep the same reduction order.
        J_i = J_ij.sum(2)
        U_i = h_m + J_i
        U = (torch.gather(U_i, -1, S[..., None]) - 0.5 * torch.gather(J_i, -1, S[..., None])).sum((1, 2))
        return U, U_i


def _x_sparse_try_build(J, edge_idx, mask_i, mask_ij):
    lvl = _x_sparse_exact_level()
    if lvl <= 0 or J.dim() != 5 or J.shape[2] == J.shape[1] or not J.is_cuda or mask_i is None or mask_ij is None:
        return None
    if _x_fs.by_neighbor():
        return None
    if _x_fs.too_large("CALIBY_X_SPARSE_EXACT", J):
        return None
    xe = _XSparseExactEnergy(J, edge_idx, mask_i, mask_ij, lvl)
    if not xe.ok:
        _x_fs.report.lose("edge_idx has a duplicate or out-of-range neighbor. With constraints, rounding may then differ from the original's", "CALIBY_X_SPARSE_EXACT")
        return None
    return xe


def _anneal_schedule(num_sweeps, temperature, temperature_init, annealing_fraction):
    """The temperature schedule of upstream's sample_potts, with the same code."""
    num_iterations = num_sweeps
    num_iterations_annealing = int(annealing_fraction * num_iterations)
    temperatures = np.linspace(temperature_init, temperature, num_iterations_annealing).tolist() + [temperature] * (
        num_iterations - num_iterations_annealing
    )
    return temperatures


def _mask_h(h, mask_S, temperature):
    """The h masking of upstream's sample_potts, with the same code."""
    h_numerical_zero = h.max() + 1e3 * max(1.0, temperature)
    return torch.where(mask_S > 0, h, h_numerical_zero * torch.ones_like(h))


def _require_finite(h, J, temperatures):
    """Raise if probabilities could be non-finite, as the fast sampler skips Categorical's check."""
    if not torch.isfinite(h.abs().max() / min(map(abs, temperatures)) + J.sum()):
        raise RuntimeError(f"Can't sample because the probabilities are not finite. Either the temperature ({temperatures[-1]}) is 0 or extreme, "
                           "or the model's weights are damaged. The default temperature is 0.01.")


def _hoisted_constants(h, J, mask_i, mask_ij, _xe, S_reduced, mask_mutatable):
    """Return h_m, J_m and mask_update, which upstream recomputes every sweep."""
    h_m = h * mask_i[..., None] if mask_i is not None else h
    if _xe is None:
        J_m = J * mask_ij[..., None, None] if mask_ij is not None else J
    else:
        J_m = None  # KIT: J_m is not needed, since _xe masks J itself.
    mask_update = torch.ones_like(S_reduced) > 0
    if mask_mutatable is not None:
        mask_update = mask_update * (mask_mutatable > 0)
    return h_m, J_m, mask_update


def _make_sweep(h_m, J_m, _xe, edge_idx, mask_update, penalty_func, C, generator=None):
    """Build one DLMC sweep matching _potts_proposal_dlmc followed by a categorical draw.

    `generator` is the Philox generator for the draw, or None for the device default.
    """
    dt = 0.1

    def sweep(S_cur, T_scalar, invT_tensor):
        if _xe is None:
            U, U_i = _compute_potts_energy_reduced(S=S_cur, h=h_m, J=J_m, edge_idx=edge_idx, mask_i=None, mask_ij=None)
        else:
            U, U_i = _xe.energy(S_cur, h_m)  # KIT: exact sparse energy.
        if penalty_func is not None:
            O = F.one_hot(S_cur, C).float()
            with torch.enable_grad():
                O.requires_grad = True
                U_penalty = penalty_func(O)
                U_i_adjustment = torch.autograd.grad(U_penalty.sum(), [O])[0].detach()
                U_penalty = U_penalty.detach()
                U_i_adjustment = U_i_adjustment - torch.gather(U_i_adjustment, -1, S_cur[..., None])
            U_i = U_i + U_i_adjustment
            U = U + U_penalty
        if invT_tensor is None:
            logP_j = F.log_softmax(-U_i / T_scalar, dim=-1)
        else:
            # CUDA's tensor/cpu-scalar true division computes a * (1/b) in float32 (BinaryDivTrueKernel.cu); replicate it
            # with a device-resident reciprocal so the graph has no host scalar.
            logP_j = F.log_softmax((-U_i) * invT_tensor, dim=-1)
        O = F.one_hot(S_cur, C).float()
        logP_i = torch.gather(logP_j, -1, S_cur[..., None])
        log_Q_ij = F.logsigmoid(logP_j - logP_i)
        rate = torch.exp(log_Q_ij - logP_j)
        logP_ij = logP_j + (-(-dt * rate).expm1()).log()
        p_flip = ((1.0 - O) * logP_ij.exp()).sum(-1, keepdim=True)
        logP_ii = (1.0 - p_flip).clamp(1e-5).log()
        logP_ij = (1.0 - O) * logP_ij + O * logP_ii
        S_new = _categorical_sample_nocheck(logP_ij, generator)
        return torch.where(mask_update, S_new, S_cur)

    return sweep


def _final_energy(S_reduced, h_m, J_m, _xe, edge_idx):
    if _xe is None:
        U, _ = _compute_potts_energy_reduced(S=S_reduced, h=h_m, J=J_m, edge_idx=edge_idx, mask_i=None, mask_ij=None)
    else:
        U, _ = _xe.energy(S_reduced, h_m)  # KIT: exact sparse energy.
    return U


def _sample_potts_fast(
    h, J, edge_idx, mask_i, mask_ij, S, mask_sample, num_sweeps, temperature, temperature_init, annealing_fraction,
    penalty_func, verbose, level,
):
    S_reduced, h, J, mask_sample_reduced = normalize_potts_inputs(S=S, h=h, J=J, mask_i=mask_i, mask_S=mask_sample)
    # KIT: None unless CALIBY_X_SPARSE_EXACT is set and J is sparse.
    _xe = _x_sparse_try_build(J, edge_idx, mask_i, mask_ij)
    mask_S, mask_mutatable, S_reduced = init_sampling_masks(-h, mask_sample_reduced, S_reduced)
    h = _mask_h(h, mask_S, temperature)

    temperatures = _anneal_schedule(num_sweeps, temperature, temperature_init, annealing_fraction)
    _require_finite(h, J, temperatures)
    num_iterations = num_sweeps

    h_m, J_m, mask_update = _hoisted_constants(h, J, mask_i, mask_ij, _xe, S_reduced, mask_mutatable)
    B, N, C = h.shape
    sweep = _make_sweep(h_m, J_m, _xe, edge_idx, mask_update, penalty_func, C)

    if level >= 2 and S_reduced.is_cuda and _x_fs.may_capture(penalty_func):
        dev = S_reduced.device
        S_static = S_reduced.clone()
        invT_static = torch.empty((), dtype=torch.float32, device=dev)
        invT_sched = torch.tensor(
            [float(np.float32(1.0) / np.float32(T_i)) for T_i in temperatures], dtype=torch.float32, device=dev
        )
        # Warm up on a side stream before capture, then restore the RNG state.
        rng_state = torch.cuda.get_rng_state(dev)
        s = _x_fs.own_stream(dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            invT_static.copy_(invT_sched[0])
            for _ in range(2):
                sweep(S_static, None, invT_static)
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        torch.cuda.set_rng_state(rng_state, dev)
        g = torch.cuda.CUDAGraph()
        with _x_fs.capture(g, stream=s):
            S_out = sweep(S_static, None, invT_static)
            S_static.copy_(S_out)
        for i in range(num_iterations):
            invT_static.copy_(invT_sched[i])
            g.replay()
        S_reduced = S_static
    else:
        for T_i in temperatures:
            S_reduced = sweep(S_reduced, T_i, None)

    U = _final_energy(S_reduced, h_m, J_m, _xe, edge_idx)
    if verbose:
        eff = num_iterations * float(mask_update.float().sum(1).mean().item()) / S_reduced.shape[1]
        print(f"Effective number of sweeps: {eff}")
    S = map_potts_indices_to_af3(S_reduced)
    return S, U


# Concurrent multi-sequence sampling, enabled by CALIBY_X_MULTISEQ.
#
# Runs `n_seqs` chains on separate CUDA streams in one CUDA graph, replayed once per sweep. Each
# chain's random draws match those of the corresponding serial `sample_potts` call. Calls outside
# the fast sampler's CUDA graph path run serially.
import caliby_opt.multiseq as _x_ms


def _x_multiseq_level() -> int:
    return _x_ms.level()


def _x_multiseq_refusal(h, n_seqs, proposal, rejection_step, differentiable_penalty, return_trajectory=False) -> Optional[str]:
    """Return why the device or sampler settings rule out concurrent sampling, or None."""
    return _x_ms.refusal(_fast_sampler_level(), proposal, rejection_step, differentiable_penalty, bool(h.is_cuda), return_trajectory)


def sample_potts_multiseq(
    n_seqs: int,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor,
    mask_ij: torch.Tensor,
    S: Optional[torch.LongTensor] = None,
    mask_sample: Optional[torch.Tensor] = None,
    num_sweeps: int = 100,
    temperature: float = 1.0,
    temperature_init: float = 1.0,
    annealing_fraction: float = 0.8,
    penalty_func: Optional[Callable[[torch.LongTensor], torch.Tensor]] = None,
    differentiable_penalty: bool = True,
    rejection_step: bool = False,
    proposal: Literal["dlmc", "chromatic"] = "dlmc",
    verbose: bool = False,
    edge_idx_coloring: Optional[torch.LongTensor] = None,
    mask_ij_coloring: Optional[torch.Tensor] = None,
):
    """Return the same (S, U) pairs as `n_seqs` serial calls to `sample_potts()`."""
    reason = _x_multiseq_refusal(h, n_seqs, proposal, rejection_step, differentiable_penalty)
    if reason is not None or n_seqs < 2 or _x_fs.is_patched() or not _x_fs.may_capture(penalty_func):
        if reason is not None:
            _x_ms.note_serial(reason)
        return [
            sample_potts(h, J, edge_idx, mask_i, mask_ij, S=S, mask_sample=mask_sample, num_sweeps=num_sweeps,
                         temperature=temperature, temperature_init=temperature_init, annealing_fraction=annealing_fraction,
                         penalty_func=penalty_func, differentiable_penalty=differentiable_penalty,
                         rejection_step=rejection_step, proposal=proposal, verbose=verbose,
                         edge_idx_coloring=edge_idx_coloring, mask_ij_coloring=mask_ij_coloring)
            for _ in range(n_seqs)
        ]
    with torch.cuda.device_of(h), _x_fs.gpu_lock(h.device):  # A CUDA graph belongs to the current device, so switch to the device holding h.
        return [
            draw
            for n in _x_fs.groups_that_fit(J, n_seqs)
            for draw in _sample_potts_multiseq(n, h, J, edge_idx, mask_i, mask_ij, S, mask_sample, num_sweeps, temperature,
                                               temperature_init, annealing_fraction, penalty_func, verbose)
        ]


def _sample_potts_multiseq(n_seqs, h, J, edge_idx, mask_i, mask_ij, S, mask_sample, num_sweeps, temperature,
                           temperature_init, annealing_fraction, penalty_func, verbose):
    from opt_core.diffusion_loop import rng as _rng

    dev = h.device
    S_given, h, J, mask_sample_reduced = normalize_potts_inputs(S=S, h=h, J=J, mask_i=mask_i, mask_S=mask_sample)
    # KIT: None unless CALIBY_X_SPARSE_EXACT is set and J is sparse.
    xe0 = _x_sparse_try_build(J, edge_idx, mask_i, mask_ij)
    B, N, C = h.shape

    # Each serial call draws once for its initial sequence and once per sweep.
    g0 = _rng.default_generator(dev)
    seed, base = int(g0.initial_seed()), int(g0.get_offset())
    inc = _rng.philox_increment(lambda g: torch.empty(B * N, C, device=dev, dtype=h.dtype).exponential_(1, generator=g), dev, seed)
    unit = (1 + num_sweeps) * inc
    items = []
    mask_S = mask_mutatable = None
    for s in range(n_seqs):
        g0.set_offset(base + s * unit)  # Skip the draws reserved for earlier sequences.
        mask_S, mask_mutatable, S_s = init_sampling_masks(-h, mask_sample_reduced, S_given)
        # Sweep draws start right after the initial-sequence draw.
        gen = _rng.positioned_generator(dev, seed, base + s * unit + inc)
        items.append((S_s, gen))
    g0.set_offset(base + n_seqs * unit)  # Leave the default generator where the serial loop would.
    rng_record = {"seed": seed, "base": base, "increment": inc, "unit": unit, "after": base + n_seqs * unit}

    h = _mask_h(h, mask_S, temperature)  # mask_S does not depend on the random draws, so every sequence shares it.
    temperatures = _anneal_schedule(num_sweeps, temperature, temperature_init, annealing_fraction)
    _require_finite(h, J, temperatures)
    invT_sched = torch.tensor([float(np.float32(1.0) / np.float32(T_i)) for T_i in temperatures], dtype=torch.float32, device=dev)
    invT_static = torch.empty((), dtype=torch.float32, device=dev)  # Inverse temperature, updated before each replay.

    cur = torch.cuda.current_stream(dev)
    chains = []  # Per sequence: (sweep, S_static, stream, xe, h_m, J_m, mask_update, generator).
    for s, (S_s, gen) in enumerate(items):
        # Give each sequence its own energy buffer but share the lookup tables.
        xe = xe0 if s == 0 else (xe0.fork() if xe0 is not None else None)
        h_m, J_m, mask_update = _hoisted_constants(h, J, mask_i, mask_ij, xe, S_s, mask_mutatable)
        sweep = _make_sweep(h_m, J_m, xe, edge_idx, mask_update, penalty_func, C, generator=gen)
        S_static = S_s.clone()
        # Warm up on a side stream before capture, then restore the generator.
        with _rng.generator_checkpoint([gen], dev):
            side = _x_fs.own_stream(dev)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                invT_static.copy_(invT_sched[0])
                for _ in range(2):
                    sweep(S_static, None, invT_static)
            cur.wait_stream(side)
            torch.cuda.synchronize(dev)
        chains.append((sweep, S_static, _x_fs.own_stream(dev), xe, h_m, J_m, mask_update, gen))

    # Capture one sweep of every sequence in a single graph, each on its own stream. Registered
    # generators advance on each replay, as in eager mode.
    graph = torch.cuda.CUDAGraph()
    _rng.register_generators(graph, [c[7] for c in chains], dev)
    with _x_fs.capture(graph, stream=side):
        cap = torch.cuda.current_stream(dev)
        for c in chains:
            c[2].wait_stream(cap)
        try:
            for sweep, S_static, st, *_ in chains:
                with torch.cuda.stream(st):
                    S_out = sweep(S_static, None, invT_static)
                    S_static.copy_(S_out)
        finally:  # Stream capture can't end until all forked streams rejoin it.
            for c in chains:
                cap.wait_stream(c[2])
    torch.cuda.synchronize(dev)
    for i in range(num_sweeps):
        invT_static.copy_(invT_sched[i])
        graph.replay()

    out = []
    for sweep, S_static, st, xe, h_m, J_m, mask_update, gen in chains:
        U = _final_energy(S_static, h_m, J_m, xe, edge_idx)
        if verbose:
            eff = num_sweeps * float(mask_update.float().sum(1).mean().item()) / S_static.shape[1]
            print(f"Effective number of sweeps: {eff}")
        out.append((map_potts_indices_to_af3(S_static), U))
    _x_ms.note_served(n_seqs, rng_record)
    del chains, graph
    return out

def init_sampling_masks(
    logits_init: torch.Tensor,
    mask_sample: Optional[torch.Tensor] = None,
    S: Optional[torch.LongTensor] = None,
    ban_S: Optional[list[int]] = None,
    pos_restrict_aatype: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Parse sampling masks and an initial sequence.

    Args:
        logits_init (torch.Tensor): Logits for sequence initialization with shape
            `(num_batch, num_nodes, alphabet)`.
        mask_sample (torch.Tensor, optional): Binary sampling mask indicating which
            positions are free to change with shape `(num_batch, num_nodes)` or which
            tokens are valid at each position with shape
            `(num_batch, num_nodes, alphabet)`. In the latter case, `mask_sample` will
            take priority over `S` except for positions in which `mask_sample` is
            all zero.
        S (torch.LongTensor optional): Initial sequence with shape
            `(num_batch, num_nodes)`.
        ban_S (list of int, optional): Optional list of alphabet indices to ban from
            all positions during sampling.
        pos_restrict_aatype (tuple of torch.Tensor, optional): Tuple of two tensors with shape
            `(num_batch, num_nodes)` and `(num_batch, num_nodes, alphabet)`, respectively,
            indicating which positions are restricted to certain aatypes and which aatypes
            are allowed at each position.

    Returns:
        mask_sample (torch.Tensor): Finalized position specific mask with shape
            `(num_batch, num_nodes, alphabet)`.
        S (torch.Tensor): Self-consistent initial `S` with shape
            `(num_batch, num_nodes)`.
    """

    if S is None and mask_sample is not None:
        raise Exception("To use masked sampling, please provide an initial S")

    if mask_sample is None:
        mask_S = torch.ones_like(logits_init)
    elif mask_sample.dim() == 2:
        # Position-restricted sampling
        mask_sample_expand = mask_sample[..., None].expand(logits_init.shape)
        O_init = F.one_hot(S, logits_init.shape[-1]).float()
        mask_S = mask_sample_expand + (1 - mask_sample_expand) * O_init
    elif mask_sample.dim() == 3:
        O_init = F.one_hot(S, logits_init.shape[-1]).float()
        # Mutation-restricted sampling
        mask_zero = (mask_sample.sum(-1, keepdim=True) == 0).float()
        mask_S = ((mask_zero * O_init + mask_sample) > 0).float()
    else:
        raise NotImplementedError

    # Handle aatype restrictions.
    if ban_S is not None:
        # Ban certain aatypes
        mask_S[:, :, ban_S] = 0.0

    if pos_restrict_aatype is not None:
        # Restrict to certain aatypes at certain positions.
        restrict_pos_mask, allowed_aatype_mask = pos_restrict_aatype  # (B, N), (B, N, K)
        mask_S[restrict_pos_mask.bool()] = allowed_aatype_mask[restrict_pos_mask.bool()]

    mask_S_1D = (mask_S.sum(-1) > 1).float()  # check where we can sample

    logits_init_masked = 1000 * mask_S + logits_init
    S_init = torch.distributions.categorical.Categorical(logits=logits_init_masked).sample()
    S = torch.where(mask_S_1D.bool(), S_init, S)  # where we can sample, set S to S_init
    S = torch.where(
        mask_S.sum(-1) == 1, mask_S.argmax(-1), S
    )  # where there is only one possible aatype, set S to the aatype
    return mask_S, mask_S_1D, S


def _potts_proposal_gibbs(S, h, J, edge_idx, mask_i, mask_ij, T=1.0, penalty_func=None, differentiable_penalty=True):
    U, U_i = _compute_potts_energy_reduced(S=S, h=h, J=J, edge_idx=edge_idx, mask_i=mask_i, mask_ij=mask_ij)

    if penalty_func is not None:
        if differentiable_penalty:
            with torch.enable_grad():
                S_onehot = F.one_hot(S, h.shape[0 - 1]).float()
                S_onehot.requires_grad = True
                U_penalty = penalty_func(S_onehot)
                U_i_adjustment = torch.autograd.grad(U_penalty.sum(), [S_onehot])[0].detach()
                U_penalty = U_penalty.detach()
            U_i = U_i + 0.5 * U_i_adjustment
        else:
            U_penalty = penalty_func(S_onehot)
        U = U + U_penalty

    logp_i = F.log_softmax(-U_i / T, dim=-1)
    return U, logp_i


def _potts_proposal_dlmc(
    S,
    h,
    J,
    edge_idx,
    mask_i,
    mask_ij,
    T=1.0,
    penalty_func=None,
    differentiable_penalty=True,
    dt=0.1,
    autoscale=True,
    balancing_func="sigmoid",
):
    # Compute energy gap
    U, U_i = _compute_potts_energy_reduced(S=S, h=h, J=J, edge_idx=edge_idx, mask_i=mask_i, mask_ij=mask_ij)
    # print(U)
    U_i = U_i
    if penalty_func is not None:
        O = F.one_hot(S, h.shape[0 - 1]).float()
        if differentiable_penalty:
            with torch.enable_grad():
                O.requires_grad = True
                U_penalty = penalty_func(O)
                U_i_adjustment = torch.autograd.grad(U_penalty.sum(), [O])[0].detach()
                U_penalty = U_penalty.detach()
                U_i_adjustment = U_i_adjustment - torch.gather(U_i_adjustment, -1, S[..., None])

            U_i_mutate = U_i - torch.gather(U_i, -1, S[..., None])
            U_i = U_i + U_i_adjustment
        else:
            U_penalty = penalty_func(O)
        U = U + U_penalty

    # Compute local equilibrium distribution
    logP_j = F.log_softmax(-U_i / T, dim=-1)

    # Compute transition log probabilities
    O = F.one_hot(S, h.shape[0 - 1]).float()
    logP_i = torch.gather(logP_j, -1, S[..., None])
    if balancing_func == "sqrt":
        log_Q_ij = 0.5 * (logP_j - logP_i)
    elif balancing_func == "sigmoid":
        log_Q_ij = F.logsigmoid(logP_j - logP_i)
    else:
        raise NotImplementedError

    rate = torch.exp(log_Q_ij - logP_j)

    # Compute transition probability
    logP_ij = logP_j + (-(-dt * rate).expm1()).log()
    p_flip = ((1.0 - O) * logP_ij.exp()).sum(-1, keepdim=True)

    # DEBUG:
    # flux = ((1. - O) * torch.exp(log_Q_ij)).mean([1,2], keepdim=True)
    # print(f" ->Flux is {flux.item():0.2f}, FlipProb is {p_flip.mean():0.2f}")

    logP_ii = (1.0 - p_flip).clamp(1e-5).log()
    logP_ij = (1.0 - O) * logP_ij + O * logP_ii
    return U, logP_ij


def _mask_J(edge_idx, mask_i, mask_ij):
    # Remove self edges
    device = edge_idx.device
    ii = torch.arange(edge_idx.shape[1]).view((1, -1, 1)).to(device)
    not_self = torch.ne(edge_idx, ii).type(torch.float32)

    # Remove missing edges
    self_present = mask_i.unsqueeze(-1)
    neighbor_present = graph.collect_neighbors(self_present, edge_idx)
    neighbor_present = neighbor_present.squeeze(-1)

    mask_J = not_self * self_present * neighbor_present
    if mask_ij is not None:
        mask_J = mask_ij * mask_J
    return mask_J


def log_composite_likelihood(
    S: torch.LongTensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor,
    mask_ij: torch.Tensor,
    smoothing_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Potts pairwise composite likelihoods from an AF3-indexed sequence.

    Inputs:
        S (torch.LongTensor): AF3-indexed sequence with shape `(num_batch, num_nodes)`.
        h (torch.Tensor): Field tensor with shape `(num_batch, num_nodes, C)`,
            where `C` is either `const.AF3_ENCODING.n_tokens` or
            `len(const.POTTS_TOKENS)`.
        J (Tensor): Coupling tensor with shape
            `(num_batch, num_nodes, num_neighbors, C, C)` using the same state
            dimension as `h`.
        edge_idx (torch.LongTensor): Edge indices with shape
            `(num_batch, num_nodes, num_neighbors)`.
        mask_i (torch.Tensor): Node mask with shape `(num_batch, num_nodes)`
        mask_ij (torch.Tensor): Edge mask with shape
            `(num_batch, num_nodes, num_neighbors)`.
        smoothing_alpha (float): Label smoothing probability on `(0,1)`.

    Outputs:
        logp_ij (torch.Tensor): Potts pairwise composite likelihoods evaluated
            for the current sequence with shape
            `(num_batch, num_nodes, num_neighbors)`.
        mask_p_ij (torch.Tensor): Edge mask with shape
            `(num_batch, num_nodes, num_neighbors)`.
    """
    S_reduced, h, J, _ = normalize_potts_inputs(S=S, h=h, J=J, mask_i=mask_i)
    return _log_composite_likelihood_reduced(
        S=S_reduced,
        h=h,
        J=J,
        edge_idx=edge_idx,
        mask_i=mask_i,
        mask_ij=mask_ij,
        smoothing_alpha=smoothing_alpha,
    )


def _log_composite_likelihood_reduced(
    *,
    S: torch.LongTensor,
    h: torch.Tensor,
    J: torch.Tensor,
    edge_idx: torch.LongTensor,
    mask_i: torch.Tensor,
    mask_ij: torch.Tensor,
    smoothing_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute composite likelihood for reduced-state inputs.

    Args:
        S: Sequence tensor with shape `(num_batch, num_nodes)` indexed by
            `const.POTTS_TOKENS`.
        h: Field tensor with shape `(num_batch, num_nodes, len(const.POTTS_TOKENS))`.
        J: Coupling tensor with shape
            `(num_batch, num_nodes, num_neighbors, len(const.POTTS_TOKENS), len(const.POTTS_TOKENS))`.
        edge_idx: Edge indices with shape `(num_batch, num_nodes, num_neighbors)`.
        mask_i: Node mask with shape `(num_batch, num_nodes)`.
        mask_ij: Edge mask with shape `(num_batch, num_nodes, num_neighbors)`.
        smoothing_alpha: Label smoothing probability.
    """
    num_batch, num_residues, num_k, num_states, _ = list(J.size())

    # Gather J clamped at j
    # [Batch,i,j,A_i,A_j] => J_ij(:,A_j) [Batch,i,j,A_i]
    S_j = graph.collect_neighbors(S.unsqueeze(-1), edge_idx)
    S_j = S_j.unsqueeze(-1).expand(-1, -1, -1, num_states, -1)
    # (B,i,j,A_i)
    J_clamp_j = torch.gather(J, -1, S_j).squeeze(-1)

    # Gather J clamped at i
    S_i = S.view(num_batch, num_residues, 1, 1, 1)
    S_i = S_i.expand(-1, -1, num_k, num_states, num_states)
    # (B,i,j,1,A_j)
    J_clamp_i = torch.gather(J, -2, S_i)

    # Compute background per-site contributions that sum out J
    # (B,i,j,A_i) => (B,i,A_i)
    r_i = h + J_clamp_j.sum(2)
    r_j = graph.collect_neighbors(r_i, edge_idx)

    # Remove J_ij from the i contributions
    # (B,i,A_i) => (B,i,:,A_i,:)
    r_i = r_i.view([num_batch, num_residues, 1, num_states, 1])
    r_i_minus_ij = r_i - J_clamp_j.unsqueeze(-1)

    # Remove J_ji from the j contributions
    # (B,j,A_j) => (B,:,j,:,A_j)
    r_j = r_j.view([num_batch, num_residues, num_k, 1, num_states])
    r_j_minus_ji = r_j - J_clamp_i

    # Composite likelihood (B,i,j,A_i,A_j)
    logits_ij = r_i_minus_ij + r_j_minus_ji + J
    logits_ij = logits_ij.view([num_batch, num_residues, num_k, -1])
    logp = F.log_softmax(-logits_ij, dim=-1)
    logp = logp.view([num_batch, num_residues, num_k, num_states, num_states])

    # Score the current sequence under
    # (B,i,j,A_i,A_j) => (B,i,j,A_i) => (B,i,j)
    logp_j = torch.gather(logp, -1, S_j).squeeze(-1)
    S_i = S.view(num_batch, num_residues, 1, 1).expand(-1, -1, num_k, -1)
    logp_ij = torch.gather(logp_j, -1, S_i).squeeze(-1)

    # Optional label smoothing (scaled assuming per-token smoothing )
    if smoothing_alpha > 0.0:
        # Foreground probability
        num_bins = num_states**2
        prob_no_smooth = (1.0 - smoothing_alpha) ** 2
        prob_background = (1.0 - prob_no_smooth) / float(num_bins - 1)
        # The second term corrects for double counting in background sum
        p_foreground = prob_no_smooth - prob_background
        logp_ij = p_foreground * logp_ij + prob_background * logp.sum([-2, -1])

    mask_p_ij = _mask_J(edge_idx, mask_i, mask_ij)
    logp_ij = mask_p_ij * logp_ij
    return logp_ij, mask_p_ij
