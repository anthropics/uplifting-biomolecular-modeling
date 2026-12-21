"""Row-blocked confidence head for multi-GPU inference.

Patches the source of `rowpair_heads.confidence_forward_rows_batched` to run the heads and
reductions per row block, avoiding full fp32 copies of this rank's pair rows. The `bf16_pair` option
changes numerics, and `pde_skip` omits the PDE outputs.
"""

import ast
import inspect
import sys
import textwrap

STATS = {
    "calls": 0,
    "head_calls": 0,
    "head_chunked": 0,
    "tm_calls": 0,
    "tm_chunked": 0,
    "add_calls": 0,
    "add_chunked": 0,
    "stock": 0,
    "row_blocks": 0,
    "rows": None,
    "R": None,
    "N": None,
    "prologue_calls": 0,
    "prologue_blocks": 0,
    "prologue_dtype": None,
    "embed_calls": 0,
    "embed_blocks": 0,
    "pde_skipped": 0,
    "wein_calls": 0,
    "wein_blocks": 0,
    "wein_peak_expand_GiB": 0.0,
    "rap_calls": 0,
    "rap_blocks": 0,
    "pair_dtype": None,
    "floor_skips": 0,
    "dispatched_blocked": 0,
}
_CFG = {
    "mb": 512.0,  # Target MiB per row block.
    "rows": 0,
    "min_N": 1024,  # Below this many tokens the unpatched function runs.
    "bf16_pair": False,
    "pde_skip": False,
    "confmem": False,
    "wein_budget": 256 * 2**20,
}
_ORIG = {}
_FEATURES = []


def plain(source: str) -> str:
    """Normalize source layout and strip comments so that anchors match regardless of formatting."""
    indent = source[: len(source) - len(source.lstrip(" "))]
    return textwrap.indent(ast.unparse(ast.parse(textwrap.dedent(source))), indent) + "\n"


ANCHOR_HEADS = plain("""    pae_logits = head.pae_head(head.pae_ln(pair))
    pae_rows = _categorical_mean(pae_logits, start=0.0, end=32.0).detach()
    pde_logits = head.pde_head(head.pde_ln(pair))
    pde_rows = _categorical_mean(pde_logits, start=0.0, end=32.0).detach()
""")
REPL_HEADS = """    pae_logits, pae_rows = _RC_CONF_HEAD_ROWS(head.pae_ln, head.pae_head, pair, _categorical_mean, torch, which="pae")
    pde_logits, pde_rows = _RC_CONF_HEAD_ROWS(head.pde_ln, head.pde_head, pair, _categorical_mean, torch, which="pde")
"""

PROLOGUE_FIRST = plain("    z_base = head.z_norm(z)")
PROLOGUE_LAST = plain("    del z_base\n")
REPL_PROLOGUE = """    pair = _RC_CONF_PROLOGUE(head, z, relative_position_encoding, token_bonds_encoding, s_inputs_normed, r0, r1, num_diffusion_samples, torch)
"""

ANCHOR_EMBED_FIRST = plain("    pair = add_embed_rows_(pair, head.dist_bin_pairwise_embed, distogram_bins)")
REPL_EMBED = """    pair = _RC_CONF_EMBED_ROWS(pair, head.dist_bin_pairwise_embed, distogram_bins)
    del distogram_bins
"""

# The trunk (`FoldingTrunk.forward`, modeling_esmfold2_common.py:2704-2719) gets a clone, since with
# a bf16 `pair` and the fused trimul backend it updates `pair` in place and `pair.add_(pair_delta)`
# would double it.
ANCHOR_TRUNK = plain("""        pair_delta = run_trunk(head.folding_trunk, pair, pair_mask)
""")
REPL_TRUNK = """        pair_delta = _RC_CONF_TRUNK(run_trunk, head.folding_trunk, pair, pair_mask)
"""

ANCHOR_RAP = plain("""    scores = rap.attn_proj(pair).squeeze(-1)
    scores = scores.masked_fill(~mask[:, None, :].bool().expand_as(scores), float("-inf")) if _rap_masks_keys(rap) else scores
    single_rows = _rap_rows(rap, pair, mask, scores)
""")
REPL_RAP = """    scores = None
    single_rows = _RC_CONF_RAP_ROWS(rap, pair, mask, torch)
"""

ANCHOR_WPLDDT = plain("""    w_plddt = head.plddt_weight[intra_idx]
    plddt_logits = torch.einsum("...c,...cb->...b", s_at_atoms_ln, w_plddt)
""")
REPL_WPLDDT = """    plddt_logits = _RC_CONF_WEIN(s_at_atoms_ln, head.plddt_weight, intra_idx, torch)
"""
ANCHOR_WRES = plain("""    w_res = head.resolved_weight[intra_idx]
    resolved_logits = torch.einsum("...c,...cb->...b", s_at_atoms_res, w_res)
""")
REPL_WRES = """    resolved_logits = _RC_CONF_WEIN(s_at_atoms_res, head.resolved_weight, intra_idx, torch)
"""
ANCHOR_ADD = plain("""    pair.add_(pair_delta.float())
""")
REPL_ADD = """    _RC_CONF_ADD_ROWS(pair, pair_delta)
"""
ANCHOR_TM = plain("""    pae_probs = F.softmax(pae_logits, dim=-1)
    tm_rows = (pae_probs * tm_per_bin[:, None, None, :]).sum(dim=-1)                                                    # rows of tm_expected [Bm, R, N]
    del pae_probs
""")
REPL_TM = """    tm_rows = _RC_CONF_TM_ROWS(pae_logits, tm_per_bin, F, torch)
"""


class ConfRowsRefused(RuntimeError):
    pass


def _on_device(t) -> bool:
    return bool(getattr(t, "is_cuda", False))


def confidence_forward_rows_batched(head, lay, run_trunk, s_inputs, z, x_pred, *args, **kwargs):
    """Run the row-blocked function for GPU inputs with at least `min_N` tokens, else the original."""
    n = getattr(lay, "N", None)
    N = int(n) if n is not None else int(z.shape[-2])
    if N < int(_CFG["min_N"]) or not _on_device(z):
        STATS["floor_skips"] += 1
        return _ORIG["fn"](head, lay, run_trunk, s_inputs, z, x_pred, *args, **kwargs)
    STATS["dispatched_blocked"] += 1
    return _ORIG["patched"](head, lay, run_trunk, s_inputs, z, x_pred, *args, **kwargs)


confidence_forward_rows_batched.__confrows__ = True


def _rows_for(R, N, C, elt):
    if _CFG["rows"] > 0:
        return max(1, min(int(_CFG["rows"]), R))
    return max(1, min(R, int(_CFG["mb"] * (1 << 20)) // max(1, N * C * elt)))


def conf_head_rows(ln, lin, pair, categorical_mean, torch, start=0.0, end=32.0, which=None):
    """Compute `lin(ln(pair))` and its categorical mean per row block.

    Returns `(None, None)` for the PDE head when `pde_skip` is set.
    """
    STATS["head_calls"] += 1
    STATS["pair_dtype"] = str(pair.dtype).replace("torch.", "")
    if which == "pde" and _CFG["pde_skip"]:
        STATS["pde_skipped"] += 1
        return None, None
    Bm, R, N, C = int(pair.shape[0]), int(pair.shape[-3]), int(pair.shape[-2]), int(pair.shape[-1])
    if N < _CFG["min_N"] or not pair.is_cuda:
        STATS["stock"] += 1
        lg = lin(ln(pair))
        return lg, categorical_mean(lg, start=start, end=end).detach()
    rows = _rows_for(R, N, C, 4)
    STATS.update(rows=rows, R=R, N=N)
    logits = mean = None
    for s in range(0, R, rows):
        e = min(s + rows, R)
        lg = lin(ln(pair[..., s:e, :, :].float()))
        cm = categorical_mean(lg, start=start, end=end).detach()
        if logits is None:
            logits = torch.empty((Bm, R, N, int(lg.shape[-1])), dtype=lg.dtype, device=lg.device)
            mean = torch.empty((Bm, R, N), dtype=cm.dtype, device=cm.device)
        logits[..., s:e, :, :] = lg
        mean[..., s:e, :] = cm
        del lg, cm
        STATS["row_blocks"] += 1
    STATS["head_chunked"] += 1
    return logits, mean


def conf_tm_rows(pae_logits, tm_per_bin, F, torch):
    """Compute `(softmax(pae_logits) * tm_per_bin).sum(-1)` per row block."""
    STATS["tm_calls"] += 1
    Bm, R, N = int(pae_logits.shape[0]), int(pae_logits.shape[-3]), int(pae_logits.shape[-2])
    if N < _CFG["min_N"] or not pae_logits.is_cuda:
        STATS["stock"] += 1
        p = F.softmax(pae_logits, dim=-1)
        return (p * tm_per_bin[:, None, None, :]).sum(dim=-1)
    rows = _rows_for(R, N, int(pae_logits.shape[-1]), pae_logits.element_size())
    out = torch.empty((Bm, R, N), dtype=pae_logits.dtype, device=pae_logits.device)
    for s in range(0, R, rows):
        e = min(s + rows, R)
        p = F.softmax(pae_logits[..., s:e, :, :], dim=-1)
        out[..., s:e, :] = (p * tm_per_bin[:, None, None, :]).sum(dim=-1)
        del p
        STATS["row_blocks"] += 1
    STATS["tm_chunked"] += 1
    return out


def conf_add_rows(pair, pair_delta):
    """Add `pair_delta` into `pair` in place, per row block."""
    STATS["add_calls"] += 1
    R, N, C = int(pair.shape[-3]), int(pair.shape[-2]), int(pair.shape[-1])
    if N < _CFG["min_N"] or not pair.is_cuda:
        STATS["stock"] += 1
        pair.add_(pair_delta.to(pair.dtype))
        return
    rows = _rows_for(R, N, C, 4)
    for s in range(0, R, rows):
        e = min(s + rows, R)
        pair[..., s:e, :, :].add_(pair_delta[..., s:e, :, :].to(pair.dtype))
        STATS["row_blocks"] += 1
    STATS["add_chunked"] += 1


def conf_prologue_rows(head, z, relpos, bonds, sn, r0, r1, S, torch):
    """Build the confidence head's initial pair tensor per row block into a preallocated buffer.

    The buffer is bf16 under `bf16_pair`. The `s_to_z_prod_out` matmul uses different row blocks
    than the unpatched code, so results are not bitwise identical.
    """
    STATS["prologue_calls"] += 1
    B, R, N, C = int(z.shape[0]), int(z.shape[-3]), int(z.shape[-2]), int(z.shape[-1])
    dt = torch.bfloat16 if _CFG["bf16_pair"] else torch.float32
    STATS["prologue_dtype"] = str(dt).replace("torch.", "")
    a = head.s_to_z(sn)[:, r0:r1].unsqueeze(2)  # [B, R, 1, C]
    b = head.s_to_z_transpose(sn).unsqueeze(1)  # [B, 1, N, C]
    in1 = head.s_to_z_prod_in1(sn)[:, r0:r1]
    in2 = head.s_to_z_prod_in2(sn)
    out = torch.empty((B, R, N, C), dtype=dt, device=z.device)
    rows = _rows_for(R, N, C, 4)
    for s in range(0, R, rows):
        e = min(s + rows, R)
        zb = head.z_norm(z[..., s:e, :, :].float())
        if relpos is not None:
            zb = zb + relpos[..., s:e, :, :]
        if bonds is not None:
            zb = zb + bonds[..., s:e, :, :]
        zb = zb + a[..., s:e, :, :]
        zb = zb + b
        zb = zb + head.s_to_z_prod_out(in1[:, s:e, None, :] * in2[:, None, :, :])
        out[..., s:e, :, :].copy_(zb)
        del zb
        STATS["prologue_blocks"] += 1
    return head._repeat_batch(out, S)


def conf_trunk(run_trunk, trunk, pair, pair_mask):
    """Run the trunk, cloning `pair` first unless it is fp32, and raise if the result aliases `pair`."""
    STATS["trunk_calls"] = STATS.get("trunk_calls", 0) + 1
    import torch

    arg = pair
    if pair.dtype is not torch.float32:
        arg = pair.clone()
        STATS["trunk_clones"] = STATS.get("trunk_clones", 0) + 1
    out = run_trunk(trunk, arg, pair_mask)
    if out is pair or (hasattr(out, "data_ptr") and out.data_ptr() == pair.data_ptr()):
        raise ConfRowsRefused("confrows: the confidence trunk output must not alias the input `pair`")
    return out


def conf_embed_rows(pair, embed, bins):
    """Add `embed(bins)` into `pair` in place, per row block."""
    STATS["embed_calls"] += 1
    R, N, C = int(pair.shape[-3]), int(pair.shape[-2]), int(pair.shape[-1])
    rows = _rows_for(R, N, C, 4)
    for s in range(0, R, rows):
        e = min(s + rows, R)
        pair[..., s:e, :, :].add_(embed(bins[..., s:e, :]).to(pair.dtype))
        STATS["embed_blocks"] += 1
    return pair


def conf_rap_rows(rap, pair, mask, torch):
    """Run row attention pooling per row block on an fp32 upcast of each block."""
    STATS["rap_calls"] += 1
    R, N, C = int(pair.shape[-3]), int(pair.shape[-2]), int(pair.shape[-1])
    rows = _rows_for(R, N, C, 4)
    outs = []
    for s in range(0, R, rows):
        e = min(s + rows, R)
        outs.append(rap(pair[..., s:e, :, :].float(), mask))
        STATS["rap_blocks"] += 1
    return torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]


def conf_wein(x, W, idx, torch):
    """Compute `einsum("...c,...cb->...b", x, W[idx])` in atom blocks under a byte budget."""
    STATS["wein_calls"] += 1
    B, A, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    Bn = int(W.shape[-1])
    per_atom = C * Bn * W.element_size() * B
    r = max(256, min(A, _CFG["wein_budget"] // max(1, per_atom)))
    if r >= A:
        return torch.einsum("...c,...cb->...b", x, W[idx])
    out = torch.empty((B, A, Bn), dtype=x.dtype, device=x.device)
    for s in range(0, A, r):
        e = min(s + r, A)
        w = W[idx[:, s:e]]
        out[:, s:e] = torch.einsum("...c,...cb->...b", x[:, s:e], w)
        del w
        STATS["wein_blocks"] += 1
    STATS["wein_peak_expand_GiB"] = round(max(STATS["wein_peak_expand_GiB"], r * per_atom / 2**30), 4)
    return out


def _span_replace(src, first, last, repl, what):
    if src.count(first) != 1 or src.count(last) != 1:
        raise ConfRowsRefused(
            "confrows: expected each %s span marker exactly once in confidence_forward_rows_batched (first=%d, "
            "last=%d)" % (what, src.count(first), src.count(last))
        )
    i = src.index(first)
    j = src.index(last) + len(last)
    if j <= i:
        raise ConfRowsRefused("confrows: the %s span markers are out of order" % what)
    return src[:i] + repl + src[j:]


def apply(mb=None, rows=None, min_N=None, bf16_pair=None, pde_skip=None, confmem=None):
    import esmfold2_opt.rowpair_heads as H

    for k, v in (
        ("mb", mb),
        ("rows", rows),
        ("min_N", min_N),
        ("bf16_pair", bf16_pair),
        ("pde_skip", pde_skip),
        ("confmem", confmem),
    ):
        if v is not None:
            _CFG[k] = v
    if "fn" in _ORIG:
        return {"already": True, "features": list(_FEATURES)}
    fn = H.confidence_forward_rows_batched
    src = plain(inspect.getsource(fn))
    for name, anc in (("heads", ANCHOR_HEADS), ("tm", ANCHOR_TM), ("add", ANCHOR_ADD)):
        if src.count(anc) != 1:
            raise ConfRowsRefused(
                "confrows: expected exactly one %s anchor in confidence_forward_rows_batched, found %d"
                % (name, src.count(anc))
            )
    new_src = src.replace(ANCHOR_HEADS, REPL_HEADS).replace(ANCHOR_TM, REPL_TM).replace(ANCHOR_ADD, REPL_ADD)
    _FEATURES[:] = ["confrows"]
    if _CFG["pde_skip"]:
        _FEATURES.append("pdeskip")
    if _CFG["bf16_pair"]:
        new_src = _span_replace(new_src, PROLOGUE_FIRST, PROLOGUE_LAST, REPL_PROLOGUE, "prologue")
        if new_src.count(ANCHOR_TRUNK) != 1:
            raise ConfRowsRefused(
                "confrows: expected exactly one trunk anchor in confidence_forward_rows_batched, found %d"
                % new_src.count(ANCHOR_TRUNK)
            )
        new_src = new_src.replace(ANCHOR_TRUNK, REPL_TRUNK)
        _FEATURES.append("confbf16")
    if _CFG["bf16_pair"] or _CFG["confmem"]:
        # Needed for a bf16 pair, where `add_embed_rows_` falls back to a full fp32 copy.
        new_src = _span_replace(new_src, ANCHOR_EMBED_FIRST, ANCHOR_EMBED_FIRST, REPL_EMBED, "embed")
        if "embed" not in _FEATURES:
            _FEATURES.append("embed_rows+del_bins")
    if _CFG["confmem"]:
        for name, anc, rep in (
            ("rap", ANCHOR_RAP, REPL_RAP),
            ("w_plddt", ANCHOR_WPLDDT, REPL_WPLDDT),
            ("w_res", ANCHOR_WRES, REPL_WRES),
        ):
            if new_src.count(anc) != 1:
                raise ConfRowsRefused(
                    "confrows: expected exactly one %s anchor in confidence_forward_rows_batched, found %d"
                    % (name, new_src.count(anc))
                )
            new_src = new_src.replace(anc, rep)
        _FEATURES.append("confmem")
    g = H.__dict__
    g["_RC_CONF_HEAD_ROWS"] = conf_head_rows
    g["_RC_CONF_TM_ROWS"] = conf_tm_rows
    g["_RC_CONF_ADD_ROWS"] = conf_add_rows
    g["_RC_CONF_PROLOGUE"] = conf_prologue_rows
    g["_RC_CONF_EMBED_ROWS"] = conf_embed_rows
    g["_RC_CONF_RAP_ROWS"] = conf_rap_rows
    g["_RC_CONF_WEIN"] = conf_wein
    g["_RC_CONF_TRUNK"] = conf_trunk
    ns = {}
    exec(compile(new_src, "<confrows:%s>" % H.__file__, "exec"), g, ns)
    new_fn = ns["confidence_forward_rows_batched"]
    new_fn.__confrows__ = True
    _ORIG["fn"] = fn
    _ORIG["patched"] = new_fn
    H.confidence_forward_rows_batched = confidence_forward_rows_batched
    return {
        "version": "2.0",
        "rebound": "esmfold2_opt.rowpair_heads.confidence_forward_rows_batched",
        "features": list(_FEATURES),
        "src_lines": src.count("\n"),
        "new_src_lines": new_src.count("\n"),
        "mb": _CFG["mb"],
        "rows": _CFG["rows"],
        "min_N": _CFG["min_N"],
        "bf16_pair": _CFG["bf16_pair"],
        "pde_skip": _CFG["pde_skip"],
        "confmem": _CFG["confmem"],
        "wein_budget_MiB": _CFG["wein_budget"] // 2**20,
    }


def unapply():
    import esmfold2_opt.rowpair_heads as H

    _ORIG.pop("patched", None)
    if "fn" in _ORIG:
        H.confidence_forward_rows_batched = _ORIG.pop("fn")


def stats():
    return dict(STATS)
