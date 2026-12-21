# Copyright 2026 Anthropic, PBC. Restates DiffusionHead._pair_conditioning of xfold/nn/diffusion_head.py (Copyright 2024 xfold authors; Copyright 2024 DeepMind Technologies Limited) in row chunks.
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
#
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10):
# the restated xfold code works on blocks of rows, to use less memory.
"""Row-chunked restatement of `DiffusionHead._pair_conditioning` to reduce peak memory.

All operations are per token pair, so blocks of rows are computed separately. Results are close to
the unchunked version but may not be bitwise identical.
"""

import torch


def _one_hot_as(v: torch.Tensor, num_classes: int, dtype: torch.dtype) -> torch.Tensor:
  """Return a one-hot of `v` in `dtype` without an int64 intermediate."""
  cls = torch.arange(num_classes, device=v.device, dtype=v.dtype)
  return (v[..., None] == cls).to(dtype=dtype)


def relative_encoding_rows(seq_features, r0: int, r1: int, max_relative_idx: int, max_relative_chain: int,
                           dtype: torch.dtype) -> torch.Tensor:
  """Return rows r0:r1 of `featurization.py` `create_relative_encoding`.

  This is upstream's code with every left operand sliced to those rows. Shape [r1 - r0, N, 139].
  """
  token_index = seq_features.token_index
  residue_index = seq_features.residue_index
  asym_id = seq_features.asym_id
  entity_id = seq_features.entity_id
  sym_id = seq_features.sym_id

  left_asym_id, right_asym_id = asym_id[r0:r1, None], asym_id[None, :]
  left_residue_index, right_residue_index = residue_index[r0:r1, None], residue_index[None, :]
  left_token_index, right_token_index = token_index[r0:r1, None], token_index[None, :]
  left_entity_id, right_entity_id = entity_id[r0:r1, None], entity_id[None, :]
  left_sym_id, right_sym_id = sym_id[r0:r1, None], sym_id[None, :]

  rel_feats = []
  offset = left_residue_index - right_residue_index
  clipped_offset = torch.clip(offset + max_relative_idx, min=0, max=2 * max_relative_idx)
  asym_id_same = left_asym_id == right_asym_id
  final_offset = torch.where(asym_id_same, clipped_offset, (2 * max_relative_idx + 1) * torch.ones_like(clipped_offset))
  rel_feats.append(_one_hot_as(final_offset, 2 * max_relative_idx + 2, dtype))

  token_offset = left_token_index - right_token_index
  clipped_token_offset = torch.clip(token_offset + max_relative_idx, min=0, max=2 * max_relative_idx)
  residue_same = (left_asym_id == right_asym_id) & (left_residue_index == right_residue_index)
  final_token_offset = torch.where(residue_same, clipped_token_offset,
                                   (2 * max_relative_idx + 1) * torch.ones_like(clipped_token_offset))
  rel_feats.append(_one_hot_as(final_token_offset, 2 * max_relative_idx + 2, dtype))

  entity_id_same = left_entity_id == right_entity_id
  rel_feats.append(entity_id_same.to(dtype=dtype)[..., None])

  rel_sym_id = left_sym_id - right_sym_id
  clipped_rel_chain = torch.clip(rel_sym_id + max_relative_chain, min=0, max=2 * max_relative_chain)
  final_rel_chain = torch.where(entity_id_same, clipped_rel_chain,
                                (2 * max_relative_chain + 1) * torch.ones_like(clipped_rel_chain))
  rel_feats.append(_one_hot_as(final_rel_chain, 2 * max_relative_chain + 2, dtype))

  return torch.concatenate(rel_feats, dim=-1)


def pair_conditioning_rows(head, batch, embeddings, use_conditioning: bool, rows: int) -> torch.Tensor:
  """Evaluate `DiffusionHead._pair_conditioning(batch, embeddings, use_conditioning)` by row blocks.

  Adds the number of blocks evaluated to `head._paircond_blocks`.
  """
  pair = embeddings['pair']
  n = int(pair.shape[0])
  rows = max(1, int(rows))
  out = None
  blocks = 0
  for r0 in range(0, n, rows):
    r1 = min(r0 + rows, n)
    if use_conditioning is True:  # Skip the multiply to avoid copying the block.
      pair_embedding = pair[r0:r1]
    else:
      pair_embedding = use_conditioning * pair[r0:r1]
    rel_features = relative_encoding_rows(batch.token_features, r0, r1, max_relative_idx=32, max_relative_chain=2,
                                          dtype=pair_embedding.dtype)
    features_2d = torch.concatenate([pair_embedding, rel_features], dim=-1)
    del pair_embedding, rel_features
    pair_cond = head.pair_cond_initial_projection(head.pair_cond_initial_norm(features_2d))
    del features_2d
    pair_cond += head.pair_transition_0(pair_cond)
    pair_cond += head.pair_transition_1(pair_cond)
    if out is None:
      out = torch.empty((n, n) + tuple(pair_cond.shape[2:]), dtype=pair_cond.dtype, device=pair_cond.device)
    out[r0:r1].copy_(pair_cond)
    del pair_cond
    blocks += 1
  head._paircond_blocks = int(getattr(head, "_paircond_blocks", 0) or 0) + blocks
  return out
