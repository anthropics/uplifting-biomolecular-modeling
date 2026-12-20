"""Protenix relative-position pair features for token rows [g0, g1) against all columns.

Follows `RelativePositionEncoding.generate_relp` (`protenix/model/modules/embedders.py`, AF3 Alg. 3).
"""

from typing import Any, Dict

import torch

from opt_core.mem.rowpair import trunk as T

__all__ = ["relp_rows", "relp_dim", "INDEX_KEYS"]

# Index features, as in RelativePositionEncoding.input_feature.
INDEX_KEYS = ("asym_id", "residue_index", "entity_id", "token_index", "sym_id")


def relp_dim(r_max: int, s_max: int) -> int:
    return 4 * int(r_max) + 2 * int(s_max) + 7


def relp_rows(feats: Dict[str, Any], g0: int, g1: int, r_max: int, s_max: int, dtype=torch.float32):
    asym, res, ent, tok, sym = (feats[k] for k in INDEX_KEYS)
    same_chain, same_res, same_ent = T.same_rows(asym, g0, g1), T.same_rows(res, g0, g1), T.same_rows(ent, g0, g1)
    a_pos = T.relpos_onehot_rows(res, g0, g1, r_max, condition=same_chain, dtype=dtype)
    a_tok = T.relpos_onehot_rows(tok, g0, g1, r_max, condition=same_chain & same_res, dtype=dtype)
    a_chain = T.relpos_onehot_rows(sym, g0, g1, s_max, condition=same_ent, dtype=dtype)
    return torch.cat([a_pos, a_tok, same_ent.to(dtype).unsqueeze(-1), a_chain], dim=-1)
