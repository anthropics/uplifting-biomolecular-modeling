"""Memory-saving optimizations for RoseTTAFold3.

They compute every value with upstream's arithmetic, applied to subsets of the full tensors. The
methods restated here include upstream's `AtomAttentionEncoderPairformer.forward` and
`OuterProductMean_AF3.forward`. The window geometry is that of upstream's atom transformer
(`atom_attention`). Confidence outputs from offloaded logits are computed per sample, and the
full-batch `plddt` is rebuilt with upstream's own `unbin_logits` expression.
"""

from __future__ import annotations

from dataclasses import replace as _dc_replace
import contextlib
import inspect
import sys
import textwrap
import traceback
from typing import Optional

from . import _core
from . import modes as _modes
from .changes import CALL, FAILED
from .scripts import from_script

registry = _core.load("mem.registry")
register, refuse, Applied, RefusalError = registry.register, registry.refuse, registry.Applied, registry.RefusalError
_offload = _core.load("mem.offload")


def _park_settings(ctx, **overrides):
    """Return offload settings with this kit's defaults and any overrides applied."""
    kit = {"pin_max_gb": float(PIN_MAX_GB_DEFAULT), "min_tokens": int(MIN_TOKENS_DEFAULT)}
    kit.update(ctx.settings.get(_offload.LEVER) or {})
    ctx.settings[_offload.LEVER] = kit
    s = _offload.Settings.from_ctx(ctx)
    return _dc_replace(s, **overrides) if overrides else s


def _chunker():
    return _core.load("mem.chunk")


CHUNK_ENTRIES_KEPT = 64

QBATCH, KBATCH = 32, 128  # Atom transformer window sizes (atom_attention defaults).
OPM_ROWS_RANGE = (16, 65536)
COND_ROWS_RANGE = (16, 65536)
OPM_BAND_REASON = (
    "row blocks may select a different GEMM kernel for the einsum, so results may differ slightly from "
    "the unchunked computation"
)
TRANS_BAND_REASON = (
    "row blocks may select a different GEMM kernel for the linears, so results may differ slightly from "
    "the unchunked computation"
)
COND_BAND_REASON = (
    "row blocks may select a different GEMM kernel for the linears, so results may differ slightly from "
    "the unchunked computation"
)

L_ATOM_PAIR, L_OPM, L_COND, L_CONF = "atom_pair_local", "opm_chunk", "cond_chunk", "confidence_offload"
UNIT_STEM = "fold"

STATE: dict = {"ctx": None, "orig": {}, "chunk_entries": [], "chunk_calls": 0, "offload": None}


def chunk_record(lever: str, site: str, exact: str, reason: str, **details) -> dict:
    """Record one chunked call, keeping the last CHUNK_ENTRIES_KEPT entries."""
    entry = {"lever": lever, "site": site, "exact": exact, "reason": reason}
    entry.update(details)
    STATE["chunk_calls"] += 1
    STATE["chunk_entries"].append(entry)
    del STATE["chunk_entries"][:-CHUNK_ENTRIES_KEPT]
    return entry


def _torch():
    t = sys.modules.get("torch")
    if t is None:
        raise RefusalError(refuse("big", "torch", "torch is not imported in this process"))
    return t


def _rec():
    ctx = STATE["ctx"]
    return ctx.record if ctx is not None else None


def _unit() -> str:
    """Return the unit name for the current fold, or `process` outside a fold."""
    return STATE.get("unit") or _core.load("mem.record").PROCESS_UNIT


def mark(lever: str, detail: Optional[str] = None) -> None:
    r = _rec()
    if r is not None:
        r.mark(lever, detail=detail, unit=_unit())


def fallback(lever: str, reason: str) -> None:
    r = _rec()
    if r is not None:
        r.fallback(lever, reason, unit=_unit())


def windows(L: int, device, qbatch: int = QBATCH, kbatch: int = KBATCH):
    """Return the clamped window indices `(indicesQ [nq, qbatch], indicesK [nq, kbatch])`."""
    torch = _torch()
    nqbatch = (L + qbatch - 1) // qbatch
    Cs = torch.arange(nqbatch, device=device) * qbatch + qbatch // 2
    patchq = torch.arange(qbatch, device=device) - qbatch // 2
    patchk = torch.arange(kbatch, device=device) - kbatch // 2
    indicesQ = torch.clamp(Cs[:, None] + patchq[None, :], 0, L - 1)
    indicesK = torch.clamp(Cs[:, None] + patchk[None, :], 0, L - 1)
    return indicesQ, indicesK


DERIVED_ATTR = "__big_derived__"


def _derive(cls, method: str, old: str, new: str, module) -> object:
    """Return `method` recompiled from its source with `old` replaced by `new`.

    Raises RefusalError if `old` does not occur exactly once.
    """
    fn = getattr(cls, method)
    # A derived function has no source file, so it cannot be derived again.
    if getattr(fn, DERIVED_ATTR, None) is not None:
        d = getattr(fn, DERIVED_ATTR)
        raise RefusalError(
            refuse(
                "big",
                f"source.{cls.__name__}.{method}",
                f"{cls.__name__}.{method} is already patched in this process (replaced {d['old'].strip()!r} with "
                f"{d['new'].strip()!r}); optimizations can be applied only once per process",
            )
        )
    try:
        src = inspect.getsource(fn)
    except OSError as e:
        raise RefusalError(
            refuse("big", f"source.{cls.__name__}.{method}", f"cannot read the source of {cls.__name__}.{method} ({e})")
        ) from e
    n = src.count(old)
    if n != 1:
        raise RefusalError(
            refuse(
                "big",
                f"source.{cls.__name__}.{method}",
                (
                    f"the code to patch was not found in {cls.__name__}.{method} (the RF3 source differs from the "
                    f"expected code): {old.strip()!r}"
                )
                if n == 0
                else f"the code to patch occurs {n} times in {cls.__name__}.{method}, expected once: {old.strip()!r}",
            )
        )
    src = textwrap.dedent(src.replace(old, new))
    ns = dict(vars(module))
    exec(compile(src, f"<big:{cls.__name__}.{method}>", "exec"), ns)
    derived = ns[method]
    setattr(derived, DERIVED_ATTR, {"cls": cls.__name__, "method": method, "old": old, "new": new})
    return derived


def _atom_pair_applies(ctx):
    h = ctx.require(L_ATOM_PAIR, "encoder_diffusion", "encoder_pairformer", "attention", "graph_flags")
    gf = h["graph_flags"]
    if not getattr(gf, "HOIST", False):
        return refuse(L_ATOM_PAIR, "hoist", "RF3_HOIST is off, so the patched hoisted prefix never runs")
    if not hasattr(h["encoder_diffusion"], "_forward_hoisted"):
        return refuse(
            L_ATOM_PAIR,
            "kit_bytes",
            "AtomAttentionEncoderDiffusion has no _forward_hoisted; the RF3 checkout is missing the kit's patches",
        )
    if not hasattr(h["attention"], "atom_attention"):
        return refuse(L_ATOM_PAIR, "upstream_bytes", "AttentionPairBiasDiffusion has no atom_attention")
    return None


_OLD_BLOCAL = (
    "        B_local = GF.hoist_get(\n            (id(self), \"B_local\"),\n"
    "            lambda: self.to_b(self.ln_0(Z_II[:, indicesQ[:, :, None], indicesK[:, None, :]])),\n        )\n"
)
_NEW_BLOCAL = "        B_local = _BIG_B_LOCAL(self, Z_II, indicesQ, indicesK, nqbatch, qbatch, kbatch)\n"
_OLD_PREFIX = "        C_L0, C_L, P_LL = GF.hoist_get((id(self), \"prefix\"), _prefix)\n"
_NEW_PREFIX = (
    "        C_L0, C_L, P_LL = GF.hoist_get((id(self), \"prefix\"), lambda: _BIG_PREFIX(self, f, S_trunk_I, Z_II, "
    "tok_idx, L, I, _prefix))\n"
)


def b_local(self, Z_II, indicesQ, indicesK, nqbatch, qbatch, kbatch):
    """Compute the local attention bias from windowed or dense atom-pair features."""
    GF = sys.modules["rf3.graph_flags"]
    if Z_II.dim() == 5 and tuple(Z_II.shape[1:4]) == (nqbatch, qbatch, kbatch):  # [1, nq, qbatch, kbatch, c]
        mark(L_ATOM_PAIR, "atom_attention:window")
        return GF.hoist_get((id(self), "B_local"), lambda: self.to_b(self.ln_0(Z_II)))
    if Z_II.dim() == 4:
        fallback(
            L_ATOM_PAIR,
            f"atom_attention: dense pair {tuple(Z_II.shape)} in the windowed code path, used the original gather",
        )
        return GF.hoist_get(
            (id(self), "B_local"), lambda: self.to_b(self.ln_0(Z_II[:, indicesQ[:, :, None], indicesK[:, None, :]]))
        )
    raise RuntimeError(
        f"big {L_ATOM_PAIR}: atom_attention got a pair of shape {tuple(Z_II.shape)}, expected dense [1, L, L, c] or "
        f"windowed [1, {nqbatch}, {qbatch}, {kbatch}, c]"
    )


def pair_windows_dense(process_z, Z_II, tq, tk):
    """Gather `process_z(Z_II)` into attention windows of shape `[nq, q, k, c_atompair]`."""
    return process_z(Z_II)[tq[:, :, None], tk[:, None, :], :]


PAIR_WINDOWS = pair_windows_dense  # Rebound by `rowpair` when running on several GPUs.


def prefix_windowed(self, f, S_trunk_I, Z_II, tok_idx, L, I, stock_prefix):
    """Compute the diffusion encoder's atom conditioning and windowed atom-pair features."""
    torch = _torch()
    DT = sys.modules["rf3.model.layers.af3_diffusion_transformer"]
    GF = sys.modules["rf3.graph_flags"]
    ref, uid = f["ref_pos"], f["ref_space_uid"]
    if (
        ref.dim() != 2
        or uid.dim() != 1
        or Z_II.dim() != 3
        or S_trunk_I.dim() != 2
        or getattr(self, "broadcast_trunk_feats_on_1dim_old", False)
    ):
        fallback(
            L_ATOM_PAIR,
            f"diffusion prefix: layout ref_pos{tuple(ref.shape)} Z{tuple(Z_II.shape)} S{tuple(S_trunk_I.shape)} "
            f"old_broadcast={getattr(self, 'broadcast_trunk_feats_on_1dim_old', None)} not supported in windowed "
            "form, used the dense prefix",
        )
        return stock_prefix()
    iQ, iK = windows(L, ref.device)
    C_L0 = self.process_input_features(
        torch.cat(tuple(DT.collapse(f[name], L) for name in self.atom_1d_features), dim=-1)
    )
    if self.use_atom_level_embedding:
        assert "atom_level_embedding" in f
        C_L0 = C_L0 + self.process_atom_level_embedding(f["atom_level_embedding"])
    D_w = ref[iQ][:, :, None, :] - ref[iK][:, None, :, :]  # [nq, q, k, 3]
    V_w = (uid[iQ][:, :, None] == uid[iK][:, None, :]).unsqueeze(-1)
    P = self.process_d(D_w) * V_w
    if GF.GRAPH_SAFE_OPS:
        Vf = V_w[..., 0:1]
        if self.use_inv_dist_squared:
            inv = 1 / (1 + torch.sum(D_w * D_w, dim=-1, keepdim=True))
        else:
            inv = 1 / (1 + torch.linalg.norm(D_w, dim=-1, keepdim=True))
        upd = self.process_inverse_dist(inv)
        P = torch.where(Vf, P + upd, P)
        vm = self.process_valid_mask(Vf.to(P.dtype))
        P = torch.where(Vf, P + vm, P)
    else:
        m = V_w[..., 0]
        if self.use_inv_dist_squared:
            P[m] += self.process_inverse_dist(1 / (1 + torch.sum(D_w[m] * D_w[m], dim=-1, keepdim=True)))
        else:
            P[m] += self.process_inverse_dist(1 / (1 + torch.linalg.norm(D_w[m], dim=-1, keepdim=True)))
        P[m] += self.process_valid_mask(V_w[m].to(P.dtype))
    S_trunk_embed_L = self.process_s_trunk(S_trunk_I)[..., tok_idx, :]
    C_L = C_L0 + S_trunk_embed_L
    tq, tk = tok_idx[iQ], tok_idx[iK]
    P = P + PAIR_WINDOWS(self.process_z, Z_II, tq, tk)
    sl, sm = self.process_single_l(C_L), self.process_single_m(C_L)
    P = P + (sl[iQ][:, :, None, :] + sm[iK][:, None, :, :])
    P = P + self.pair_mlp(P)
    mark(L_ATOM_PAIR, "diffusion_prefix:window")
    return C_L0, C_L, P


def pairformer_forward_windowed(self, f, R_L, S_trunk_I, Z_II):
    """Run `AtomAttentionEncoderPairformer.forward` with windowed atom-pair features.

    It follows upstream's arithmetic otherwise (its `embed_features` body, the same statements in
    the same order).
    """
    if CALL.skips(self) or self._forward_hooks:
        return STATE["orig"]["pairformer_forward"](self, f, R_L, S_trunk_I, Z_II)
    torch = _torch()
    PL = sys.modules["rf3.model.layers.pairformer_layers"]
    assert R_L is None
    assert S_trunk_I is None
    assert Z_II is None
    tok_idx = f["atom_to_token_map"]
    L = len(tok_idx)
    I = tok_idx.max() + 1
    f["ref_atom_name_chars"] = f["ref_atom_name_chars"].reshape(L, -1)
    C_L = self.process_input_features(
        torch.cat(tuple(PL.collapse(f[feature_name], L) for feature_name in self.atom_1d_features), dim=-1)
    )
    if self.use_atom_level_embedding:
        assert "atom_level_embedding" in f
        C_L = C_L + self.process_atom_level_embedding(f["atom_level_embedding"])
    ref, uid = f["ref_pos"], f["ref_space_uid"]
    if ref.dim() != 2 or uid.dim() != 1:
        fallback(
            L_ATOM_PAIR,
            f"pairformer encoder: layout ref_pos{tuple(ref.shape)} uid{tuple(uid.shape)} not supported in windowed "
            "form, used the original dense forward",
        )
        return STATE["orig"]["pairformer_forward"](self, f, R_L, S_trunk_I, Z_II)
    iQ, iK = windows(L, ref.device)
    D_w = ref[iQ][:, :, None, :] - ref[iK][:, None, :, :]
    V_w = (uid[iQ][:, :, None] == uid[iK][:, None, :]).unsqueeze(-1)

    @PL.activation_checkpointing
    def embed_features(C_L, D_w, V_w):
        P = self.process_d(D_w) * V_w
        if self.use_inv_dist_squared:
            P += self.process_inverse_dist(1 / (1 + torch.sum(D_w * D_w, dim=-1, keepdim=True))) * V_w
        else:
            P = P + self.process_inverse_dist(1 / (1 + torch.linalg.norm(D_w, dim=-1, keepdim=True))) * V_w
        P = P + self.process_valid_mask(V_w.to(P.dtype)) * V_w
        Q_L = C_L
        sl, sm = self.process_single_l(C_L), self.process_single_m(C_L)
        P = P + (sl[iQ][:, :, None, :] + sm[iK][:, None, :, :])
        P = P + self.pair_mlp(P)
        Q_L = self.atom_transformer(Q_L, C_L, P)
        A_I_shape = Q_L.shape[:-2] + (I, self.c_token)
        processed_Q_L = self.process_q(Q_L)
        processed_Q_L = processed_Q_L.to(Q_L.dtype)
        A_I = PL.scatter_mean(
            torch.zeros(A_I_shape, device=Q_L.device, dtype=Q_L.dtype), -2, f["atom_to_token_map"].long(), processed_Q_L
        )
        return A_I, Q_L, C_L, P

    mark(L_ATOM_PAIR, "pairformer_encoder:window")
    return embed_features(C_L, D_w, V_w)


@register(
    L_ATOM_PAIR,
    family="chunk",
    exact="measured",
    exact_reason=(
        "not guaranteed to match exactly: the channel linears may use a different GEMM kernel on the windowed pair"
    ),
    applies=_atom_pair_applies,
    description=(
        "builds the atom-pair conditioning P_LL in the atom transformer's windowed form instead of "
        "the dense [L, L, c] tensor"
    ),
    preconditions=(
        "hooks.encoder_diffusion",
        "hooks.encoder_pairformer",
        "hooks.attention",
        "hooks.graph_flags",
        "hoist",
        "kit_bytes",
        "upstream_bytes",
        "source.AttentionPairBiasDiffusion.atom_attention",
        "source.AtomAttentionEncoderDiffusion._forward_hoisted",
    ),
    settings=(),
)
def atom_pair_local(ctx) -> Applied:
    h = ctx.require(L_ATOM_PAIR, "encoder_diffusion", "encoder_pairformer", "attention")
    DT = sys.modules["rf3.model.layers.af3_diffusion_transformer"]
    att, enc_d, enc_p = h["attention"], h["encoder_diffusion"], h["encoder_pairformer"]
    DT._BIG_B_LOCAL = b_local
    DT._BIG_PREFIX = prefix_windowed
    orig = {
        "atom_attention": att.atom_attention,
        "_forward_hoisted": enc_d._forward_hoisted,
        "pairformer_forward": enc_p.forward,
    }
    STATE["orig"].update(orig)
    if not any(map(from_script, orig.values())):  # Leave user-defined methods in place.
        att.atom_attention, enc_d._forward_hoisted = (
            _derive(att, "atom_attention", _OLD_BLOCAL, _NEW_BLOCAL, DT),
            _derive(enc_d, "_forward_hoisted", _OLD_PREFIX, _NEW_PREFIX, DT),
        )
        enc_p.forward = pairformer_forward_windowed

    def undo():
        att.atom_attention = orig["atom_attention"]
        enc_d._forward_hoisted = orig["_forward_hoisted"]
        enc_p.forward = orig["pairformer_forward"]

    return Applied(
        lever=L_ATOM_PAIR,
        settings={"qbatch": QBATCH, "kbatch": KBATCH, "form": "[nq, qbatch, kbatch, c_atompair]"},
        sites=(
            "AttentionPairBiasDiffusion.atom_attention",
            "AtomAttentionEncoderDiffusion._forward_hoisted",
            "AtomAttentionEncoderPairformer.forward",
        ),
        undo=undo,
    )


def _rows(ctx, lever, default, rng):
    rows = ctx.setting(lever, "rows", default, cast=int)
    if not (rng[0] <= rows <= rng[1]):
        raise RefusalError(refuse(lever, "rows", f"rows must be within {rng}, got {rows}"))
    return rows


def _opm_applies(ctx):
    h = ctx.require(L_OPM, "module")
    if not hasattr(h["module"], "forward"):
        return refuse(L_OPM, "upstream_bytes", "OuterProductMean_AF3 has no forward")
    _rows(ctx, L_OPM, 256, OPM_ROWS_RANGE)
    return None


def opm_forward_chunked(self, msa):
    """Run `OuterProductMean_AF3.forward` with the einsum and `proj_out` in row blocks.

    Each block repeats upstream's code.
    """
    torch = _torch()
    rows = STATE["opm_rows"]
    B, N, L = msa.shape[:3]
    msa = self.norm(msa)
    left = self.proj_left(msa)
    right = self.proj_right(msa)
    right = right / float(N)

    def block(lb):
        return self.proj_out(torch.einsum("bsli,bsmj->blmij", lb, right).reshape(B, lb.shape[2], L, -1))

    # Transpose `left` because chunk_rows expects input and output rows on the same axis.
    out = _chunker().chunk_rows(
        lambda lb: block(lb.transpose(1, 2)),
        left.transpose(1, 2),
        1,
        rows,
        exact="band",
        reason=OPM_BAND_REASON,
        record=chunk_record,
        lever=L_OPM,
        site="outer_product_mean",
    )
    mark(L_OPM, f"rows={rows}")
    return out


@register(
    L_OPM,
    family="chunk",
    exact="measured",
    exact_reason="not guaranteed to match exactly: row blocks change the GEMM size, but not its per-element reduction",
    applies=_opm_applies,
    description=(
        "runs OuterProductMean_AF3 over row blocks so the full [N, N, c_outer^2] einsum output is never allocated"
    ),
    preconditions=("hooks.module", "upstream_bytes", "rows"),
    settings=("rows",),
)
def opm_chunk(ctx) -> Applied:
    OP = sys.modules["rf3.model.layers.outer_product"]
    cls = ctx.require(L_OPM, "module")["module"]
    rows = _rows(ctx, L_OPM, 256, OPM_ROWS_RANGE)
    STATE["opm_rows"] = rows
    orig = cls.forward
    STATE["orig"]["opm_forward"] = orig
    deco = getattr(OP, "activation_checkpointing", None)
    cls.forward = deco(opm_forward_chunked) if deco is not None else opm_forward_chunked

    def undo():
        cls.forward = orig

    return Applied(lever=L_OPM, settings={"rows": rows}, sites=("OuterProductMean_AF3.forward",), undo=undo)


_OLD_PAIR = "        Z_II = GF.hoist_get((id(self), \"Z_II\"), _pair)\n"
_NEW_PAIR = "        Z_II = GF.hoist_get((id(self), \"Z_II\"), lambda: _BIG_PAIR(self, f, Z_trunk_II, _pair))\n"


def _cond_applies(ctx):
    h = ctx.require(L_COND, "module", "graph_flags")
    if not getattr(h["graph_flags"], "HOIST", False):
        return refuse(L_COND, "hoist", "RF3_HOIST is off, so the patched forward_hoisted never runs")
    if not hasattr(h["module"], "forward_hoisted"):
        return refuse(
            L_COND,
            "kit_bytes",
            "DiffusionConditioning has no forward_hoisted; the RF3 checkout is missing the kit's patches",
        )
    _rows(ctx, L_COND, 512, COND_ROWS_RANGE)
    return None


def pair_chunked(self, f, Z_trunk_II, stock_pair):
    """Compute the `_pair` conditioning in row blocks.

    Each block repeats upstream's code. Batched trunk pairs fall back to the unchunked `_pair`.
    """
    torch = _torch()
    rows = STATE["cond_rows"]
    if Z_trunk_II.dim() != 3:
        fallback(
            L_COND,
            f"pair conditioning: Z_trunk{tuple(Z_trunk_II.shape)} is not [I, I, c], used the "
            "original whole-pair code path",
        )
        return stock_pair()
    relpos = self.relative_position_encoding(f)

    def block(zb, i0, i1):
        z = torch.cat([zb.float(), relpos[i0:i1]], dim=-1)
        z = self.to_zii(z)
        for b in range(2):
            z = z + self.transition_1[b](z)
        return z

    out = _chunker().chunk_rows(
        block,
        Z_trunk_II,
        0,
        rows,
        exact="band",
        with_offsets=True,
        reason=COND_BAND_REASON,
        record=chunk_record,
        lever=L_COND,
        site="diffusion_pair_conditioning",
    )
    mark(L_COND, f"rows={rows}")
    return out


@register(
    L_COND,
    family="chunk",
    exact="measured",
    exact_reason="not guaranteed to match exactly: row blocks change the GEMM size",
    applies=_cond_applies,
    description=(
        "runs the DiffusionConditioning pair path over row blocks so the [N, N, 2 c_z] fp32 intermediates "
        "are never allocated in full"
    ),
    preconditions=(
        "hooks.module",
        "hooks.graph_flags",
        "hoist",
        "kit_bytes",
        "rows",
        "source.DiffusionConditioning.forward_hoisted",
    ),
    settings=("rows",),
)
def cond_chunk(ctx) -> Applied:
    RS = sys.modules["rf3.model.RF3_structure"]
    cls = ctx.require(L_COND, "module")["module"]
    rows = _rows(ctx, L_COND, 512, COND_ROWS_RANGE)
    STATE["cond_rows"] = rows
    RS._BIG_PAIR = pair_chunked
    new = _derive(cls, "forward_hoisted", _OLD_PAIR, _NEW_PAIR, RS)
    orig = cls.forward_hoisted
    STATE["orig"]["forward_hoisted"] = orig
    cls.forward_hoisted = new

    def undo():
        cls.forward_hoisted = orig

    return Applied(lever=L_COND, settings={"rows": rows}, sites=("DiffusionConditioning.forward_hoisted",), undo=undo)


PIN_MAX_GB_DEFAULT = 48.0  # Pinned memory budget shared by confidence_offload and feature_park.
MIN_TOKENS_DEFAULT = 1000  # Minimum token count for offloading confidence logits.


def _conf_applies(ctx):
    h = ctx.require(L_CONF, "model", "head", "predicted_error", "metrics")
    for name, mod, attr in (
        ("predicted_error", h["predicted_error"], "compile_af3_style_confidence_outputs"),
        ("metrics", h["metrics"], "compute_ptm"),
    ):
        if not hasattr(mod, attr):
            return refuse(L_CONF, "upstream_bytes", f"rf3 {name} module has no {attr}")
    if not hasattr(h["head"], "forward"):
        return refuse(L_CONF, "upstream_bytes", "ConfidenceHead has no forward")
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return refuse(L_CONF, "cuda", "no CUDA device, nothing to offload")
    try:
        _park_settings(ctx)
    except _offload.OffloadRefusal as e:
        return refuse(L_CONF, "settings", str(e))
    return None


class _Staging:
    """Pinned staging and per-sample GPU fetch for offloaded confidence logits."""

    def __init__(self, settings):
        self.s = settings
        self.pool = _offload.PinPool(settings)
        self.staging = {}
        self.cache = {}
        self.n_offloaded = 0
        self.n_fetched = 0
        self.n_compile = 0
        self.n_ptm = 0
        self.n_compile_device = 0
        self.unit_offloaded = False  # Whether the last prediction's logits were offloaded.
        self.n_device_after_offload = 0
        self.bytes_d2h = 0
        self.bytes_h2d = 0
        self.below_gate = 0

    def offload(self, key, t):
        torch = _torch()
        sig = (key, tuple(t.shape), t.dtype)
        buf = self.staging.get(sig)
        if buf is None:
            for k in [k for k in self.staging if k[0] == key]:
                self.pool.release(self.staging.pop(k))
            buf = self.pool.alloc(tuple(t.shape), t.dtype, tag=f"{L_CONF}:{key}")
            self.staging[sig] = buf
        buf.copy_(t, non_blocking=False)
        self.bytes_d2h += t.numel() * t.element_size()
        self.n_offloaded += 1
        self.cache.pop(key, None)
        return buf.clone()  # Return a pageable copy because the staging buffer is reused.

    def fetch(self, key, stack, i, dev):
        c = self.cache.get(key)
        if c is not None and c[0] is stack and c[1] == i:
            return c[2]
        g = stack[i : i + 1].to(dev, non_blocking=False)
        self.bytes_h2d += g.numel() * g.element_size()
        self.n_fetched += 1
        self.cache[key] = (stack, i, g)
        return g

    def counters(self):
        return {
            "n_offloaded": self.n_offloaded,
            "n_fetched": self.n_fetched,
            "n_compile": self.n_compile,
            "n_ptm": self.n_ptm,
            "n_compile_device": self.n_compile_device,
            "n_device_after_offload": self.n_device_after_offload,
            "below_gate": self.below_gate,
            "bytes_d2h": self.bytes_d2h,
            "bytes_h2d": self.bytes_h2d,
            "pinned_peak_gb": round(self.pool.bytes_peak / 2**30, 3),
            "pinned_now_gb": round(self.pool.bytes_now / 2**30, 3),
            "settings": self.s.as_dict(),
        }


def head_forward_offload(self, *a, **k):
    out = STATE["orig"]["head_forward"](self, *a, **k)
    st = STATE["offload"]
    if FAILED:
        st.unit_offloaded = False
        return out
    moved = []
    for key in ("pae_logits", "pde_logits"):
        t = out.get(key) if isinstance(out, dict) else None
        if t is None or t.device.type != "cuda":
            continue
        n_tokens = int(t.shape[-2])
        if n_tokens < st.s.min_tokens:
            st.below_gate += 1
            st.unit_offloaded = False
            mark(L_CONF, f"head:below_gate:N={n_tokens}")
            return out
        try:
            out[key] = st.offload(key, t)
        except _offload.OffloadRefusal as e:
            raise RuntimeError(f"big {L_CONF}: {e}") from e
        moved.append(key)
    st.unit_offloaded = bool(moved)
    if moved:
        mark(L_CONF, "head:" + ",".join(moved))
    else:
        fallback(L_CONF, "confidence head returned no pae/pde logits on the GPU to offload")
    return out


def device_logits_seen(st, consumer: str) -> None:
    if st is None or not st.unit_offloaded:
        if st is not None:
            st.n_compile_device += 1
        return
    st.n_device_after_offload += 1
    r = _rec()
    if r is not None:
        r.note(
            f"{L_CONF}: {consumer}: pae logits were on the GPU although the last prediction was offloaded, ran the "
            f"original whole-batch call (n_device_after_offload={st.n_device_after_offload})"
        )


def compile_offload(plddt_logits, pae_logits, pde_logits, *a, batch_idx=0, **k):
    """Run `compile_af3_style_confidence_outputs` on one sample from the host copy."""
    orig = STATE["orig"]["compile"]
    if pae_logits.device.type != "cpu":  # Logits below the token threshold stayed on the GPU.
        device_logits_seen(STATE["offload"], "compile")
        return orig(plddt_logits, pae_logits, pde_logits, *a, batch_idx=batch_idx, **k)
    PE = sys.modules["rf3.utils.predicted_error"]
    st = STATE["offload"]
    dev = plddt_logits.device
    res = orig(
        plddt_logits[batch_idx : batch_idx + 1],
        st.fetch("pae_logits", pae_logits, batch_idx, dev),
        st.fetch("pde_logits", pde_logits, batch_idx, dev),
        *a,
        batch_idx=0,
        **k,
    )
    cfg = k["confidence_loss_cfg"] if "confidence_loss_cfg" in k else a[3]
    res["plddt"] = PE.unbin_logits(
        plddt_logits.reshape(-1, plddt_logits.shape[1], PE.NHEAVY, cfg.plddt.n_bins).permute(0, 3, 1, 2).float(),
        cfg.plddt.max_value,
        cfg.plddt.n_bins,
    )
    st.n_compile += 1
    return res


def ptm_offload(pae, to_calculate=None, *a, **k):
    """Run `compute_ptm` per sample from the host copy and concatenate."""
    torch = _torch()
    orig = STATE["orig"]["compute_ptm"]
    st = STATE["offload"]
    if pae.device.type != "cpu":
        device_logits_seen(st, "compute_ptm")
        return orig(pae, to_calculate, *a, **k)
    dev = torch.device("cuda", torch.cuda.current_device())
    tc = to_calculate.to(dev) if hasattr(to_calculate, "to") else to_calculate
    parts = [orig(st.fetch("pae_logits", pae, i, dev), tc, *a, **k) for i in range(pae.shape[0])]
    st.n_ptm += 1
    return torch.cat(parts, dim=0)


@register(
    L_CONF,
    family="offload",
    exact="measured",
    exact_reason="host copies plus the original per-sample computations, expected but not guaranteed to match bitwise",
    applies=_conf_applies,
    description=(
        "moves pae/pde logits to host memory through a pinned staging buffer and processes them one "
        "sample at a time on the GPU"
    ),
    preconditions=(
        "hooks.model",
        "hooks.head",
        "hooks.predicted_error",
        "hooks.metrics",
        "upstream_bytes",
        "cuda",
        "settings",
    ),
    settings=(),
)
def confidence_offload(ctx) -> Applied:
    h = ctx.require(L_CONF, "head", "predicted_error", "metrics")
    head, PE, ME = h["head"], h["predicted_error"], h["metrics"]
    engine = ctx.hook(L_CONF, "engine")
    settings = _park_settings(ctx)
    STATE["offload"] = _Staging(settings)
    orig = {
        "head_forward": head.forward,
        "compile": PE.compile_af3_style_confidence_outputs,
        "compute_ptm": ME.compute_ptm,
    }
    STATE["orig"].update(orig)
    head_forward_offload.__wrapped__, compile_offload.__wrapped__, ptm_offload.__wrapped__ = orig.values()
    head.forward = head_forward_offload
    PE.compile_af3_style_confidence_outputs = compile_offload
    ME.compute_ptm = ptm_offload
    sites = [
        "ConfidenceHead.forward",
        "rf3.utils.predicted_error.compile_af3_style_confidence_outputs",
        "rf3.metrics.predicted_error.compute_ptm",
    ]
    rebound = False
    if engine is not None and getattr(engine, "compile_af3_style_confidence_outputs", None) is orig["compile"]:
        engine.compile_af3_style_confidence_outputs = compile_offload
        rebound = True
        sites.append("rf3.inference_engines.rf3.compile_af3_style_confidence_outputs")

    def undo():
        head.forward = orig["head_forward"]
        PE.compile_af3_style_confidence_outputs = orig["compile"]
        ME.compute_ptm = orig["compute_ptm"]
        if rebound:
            engine.compile_af3_style_confidence_outputs = orig["compile"]

    return Applied(
        lever=L_CONF,
        settings={
            "pin_max_gb": settings.pin_max_gb,
            "min_tokens": settings.min_tokens,
            "host_reserve_gb": settings.host_reserve_gb,
            "staging": "pinned (opt_core.mem.offload.PinPool)",
            "engine_rebound": rebound,
        },
        sites=tuple(sites),
        undo=undo,
    )


def offload_counters() -> Optional[dict]:
    st = STATE["offload"]
    return st.counters() if st is not None else None


L_TRI = "triatt_chunk"
TRI_ROWS_RANGE = (64, 8192)  # Query rows per block.


def _arm_engages(ctx, tokens):
    """Return the first `fpf_arm` component that is in `tokens`, or None."""
    arm = (ctx.extra or {}).get("fpf_arm") or ""
    parts = [p.partition(".")[0] for p in arm.partition("@")[0].split("+")]
    return next((p for p in parts if p in tokens), None)


TRI_GATE_RANGE = (0, 65536)  # Range of `gate`, the token limit for fused triangle attention (0 disables that kernel).


def _tri_gate(ctx):
    gate = ctx.setting(L_TRI, "gate", 0, cast=int)
    if not (TRI_GATE_RANGE[0] <= int(gate) <= TRI_GATE_RANGE[1]):
        raise RefusalError(refuse(L_TRI, "gate", f"gate must be within {TRI_GATE_RANGE}, got {gate}"))
    return int(gate)


def _tri_applies(ctx):
    """Return a `Refusal` if TriangleAttention cannot be patched, else None."""
    h = ctx.require(L_TRI, "module")
    owner = _arm_engages(ctx, _modes.FPF_TAKES_CUEQ["cueq_triattn"])
    _tri_gate(ctx)
    for name in ("forward", "_forward_cuequivariance"):
        if not callable(getattr(h["module"], name, None)):
            return refuse(L_TRI, "upstream_bytes", f"TriangleAttention has no {name}")
    _rows(ctx, L_TRI, 512, TRI_ROWS_RANGE)
    return None


def _tri_stock_forward(orig):
    """Return upstream's TriangleAttention.forward, even if the FPF adapter replaced it."""
    adp = sys.modules.get("fpf_rf3_adapter")
    fn = (getattr(adp, "_ORIG", None) or {}).get("tri_forward") if adp is not None else None
    return fn or orig


def _tri_attention_rows(self, x_rows, bias_full, starting):
    """Run upstream's `_forward_cuequivariance` attention on a block of query rows.

    It repeats the casts, projections and rearranges of upstream's attention.py. `x_rows` is
    [B, R, J, C] and the bias covers the full pair. For the ending node, the bias is transposed back
    to upstream's layout.
    """
    torch = _torch()
    from einops import rearrange

    A = sys.modules["rf3.model.layers.attention"]
    bias = bias_full if starting else bias_full.transpose(-2, -3)
    if torch.is_autocast_enabled():
        dtype = torch.get_autocast_dtype(x_rows.device.type)
        x_rows = x_rows.to(dtype=dtype)
        bias = bias.to(dtype=dtype)
    gate = torch.sigmoid(self.to_g(x_rows))
    query = rearrange(self.to_q(x_rows), "b i j (h d) -> b i h j d", h=self.h)
    key = rearrange(self.to_k(x_rows), "b i k (h d) -> b i h k d", h=self.h)
    value = rearrange(self.to_v(x_rows), "b i k (h d) -> b i h k d", h=self.h)
    bias_cueq = rearrange(bias, "b i j h -> b 1 h i j")
    out = A.cuet.triangle_attention(query, key, value, bias=bias_cueq, scale=self.scaling)
    out = rearrange(out, "b i h j d -> b i j (h d)")
    return gate * out


def tri_forward_chunked(self, pair):
    """Run TriangleAttention.forward in query-row blocks.

    Small or non-4D pairs, and calls without cuEquivariance, are not chunked.
    """
    A = sys.modules["rf3.model.layers.attention"]
    orig = STATE["orig"]["tri_forward"]
    rows = STATE["tri_rows"]
    gate = int(STATE.get("tri_gate") or 0)
    owner = bool(STATE.get("tri_owner"))  # True if `orig` is the fused triangle attention kernel.
    if owner and gate and pair.dim() == 4 and pair.shape[-3] <= gate:
        mark(L_TRI, f"gflash:N<={gate}")
        return orig(self, pair)
    if owner:
        mark(L_TRI, f"gate:N={pair.shape[-3] if pair.dim() == 4 else 'na'}>{gate}:gflash-steps-aside")
        orig = _tri_stock_forward(orig)
    # Same cuEquivariance condition as upstream's attention.py forward.
    cueq = bool(self.use_cuequivariance and A.SHOULD_USE_CUEQUIVARIANCE)
    if pair.dim() != 4 or not cueq:
        fallback(L_TRI, f"triangle attention: pair{tuple(pair.shape)} cuequivariance={cueq}, used the original forward")
        return orig(self, pair)
    if pair.shape[-3] <= rows:
        mark(L_TRI, f"whole:N={pair.shape[-3]}<=rows")
        return orig(self, pair)
    starting = bool(self.start_node)
    ch = _chunker()
    parts = ch.TriAttnParts(
        layer_norm=self.norm,
        bias=self.to_b,
        attention=lambda xr, bias_full, mr: _tri_attention_rows(self, xr, bias_full, starting),
    )
    out = ch.triangle_attention_chunked(
        pair, None, parts, chunk=rows, starting=starting, record=chunk_record, lever=L_TRI
    )
    mark(L_TRI, f"{'start' if starting else 'end'}:rows={rows}")
    return self.to_out(out)


@register(
    L_TRI,
    family="chunk",
    exact="measured",
    exact_reason=(
        "not guaranteed to match exactly: the projection GEMMs run on row blocks and may use different kernels"
    ),
    applies=_tri_applies,
    description=(
        "runs the trunk's triangle attention in query-row blocks; when the fused gflash kernel is enabled, pairs of "
        "at most `gate` tokens use the kernel and larger pairs use row blocks"
    ),
    preconditions=("hooks.module", "site_owned", "upstream_bytes", "rows", "gate"),
    settings=("rows", "gate"),
)
def _tri_apply(ctx):
    cls = ctx.hooks[L_TRI]["module"]
    STATE["tri_rows"] = _rows(ctx, L_TRI, 512, TRI_ROWS_RANGE)
    owner = _arm_engages(ctx, _modes.FPF_TAKES_CUEQ["cueq_triattn"])
    STATE["tri_gate"] = _tri_gate(ctx) if owner else 0
    STATE["tri_owner"] = bool(_arm_engages(ctx, _modes.FPF_TAKES_CUEQ["cueq_triattn"]))
    STATE["orig"]["tri_forward"] = cls.forward
    cls.forward = tri_forward_chunked

    def undo():
        cls.forward = STATE["orig"]["tri_forward"]

    settings = {"rows": STATE["tri_rows"]}
    if owner:
        settings.update(gate=STATE["tri_gate"], below_gate=owner)
    return Applied(lever=L_TRI, settings=settings, sites=("TriangleAttention.forward",), undo=undo)


L_TRANS = "transition_chunk"
TRANS_ROWS_RANGE = (16, 65536)  # Rows per block.


def _trans_applies(ctx):
    """Return a `Refusal` if a fused kernel handles Transition or it cannot be patched."""
    h = ctx.require(L_TRANS, "module")
    owner = _arm_engages(ctx, ("ttr",))
    if owner:
        return refuse(
            L_TRANS,
            "site_owned",
            f"not supported with FPF configuration {ctx.extra['fpf_arm']!r}, which enables the "
            f"fused transition ({owner})",
        )
    for name in ("forward", "layer_norm_1", "linear_1", "linear_2", "linear_3"):
        if not hasattr(h["module"], name) and name == "forward":
            return refuse(L_TRANS, "upstream_bytes", f"Transition has no {name}")
    _rows(ctx, L_TRANS, 256, TRANS_ROWS_RANGE)
    return None


@register(
    L_TRANS,
    family="chunk",
    exact="measured",
    exact_reason="not guaranteed to match exactly: row blocks change the GEMM size",
    applies=_trans_applies,
    description="runs the original Transition (pair, MSA or single) in row blocks of the leading dim",
    preconditions=("hooks.module", "site_owned", "upstream_bytes", "rows"),
    settings=("rows",),
)
def _trans_apply(ctx):
    cls = ctx.hooks[L_TRANS]["module"]
    STATE["trans_rows"] = _rows(ctx, L_TRANS, 256, TRANS_ROWS_RANGE)
    STATE["orig"]["trans_forward"] = cls.forward
    cls.forward = transition_forward_chunked

    def undo():
        cls.forward = STATE["orig"]["trans_forward"]

    return Applied(lever=L_TRANS, settings={"rows": STATE["trans_rows"]}, sites=("Transition.forward",), undo=undo)


def transition_forward_chunked(self, X):
    """Run upstream's `Transition.forward` (`layer_utils.py`) in row blocks along dim 0.

    Batched [B, I, J, c] inputs are chunked along dim 1.
    """
    orig = STATE["orig"]["trans_forward"]
    rows = STATE["trans_rows"]
    if X.dim() < 3:
        mark(L_TRANS, f"whole:dim={X.dim()}")
        return orig(self, X)
    dim = 1 if X.dim() == 4 else 0
    if X.shape[dim] <= rows:
        mark(L_TRANS, f"whole:n={X.shape[dim]}<=rows")
        return orig(self, X)

    def block(xb):
        return orig(self, xb)

    out = _chunker().chunk_rows(
        block,
        X,
        dim,
        rows,
        exact="band",
        reason=TRANS_BAND_REASON,
        record=chunk_record,
        lever=L_TRANS,
        site="transition",
    )
    mark(L_TRANS, f"rows={rows}")
    return out


L_FP = "feature_park"
# Features that RF3.forward casts to the autocast dtype (RF3.py:154-164 / :394-404).
FP_CAST_KEYS = ("msa_stack", "profile", "template_distogram", "template_restype", "template_unit_vector")
FP_STEP_KEYS = ("distogram_condition",)  # Features kept on the host between recycling steps.
# Moved to host memory after the trunk. `msa` is a view of `msa_stack`, so both must be moved to free its storage.
FP_POST_KEYS = FP_CAST_KEYS + ("msa", "has_distogram_condition", "distogram_condition_noise_scale")
FP_MIN_BYTES = 64 << 20  # Smaller tensors stay on the device.


def _fp_applies(ctx):
    h = ctx.require(L_FP, "model", "trunk")
    for cls, meth in ((h["model"], "forward"), (h["trunk"], "trunk_forward_with_recycling")):
        if not callable(getattr(cls, meth, None)):
            return refuse(L_FP, "upstream_bytes", f"{cls.__name__} has no {meth}")
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return refuse(L_FP, "cuda", "no CUDA device, nothing to move to host memory")
    try:
        _park_settings(ctx, cols="rowloop")
    except _offload.OffloadRefusal as e:
        return refuse(L_FP, "settings", str(e))
    return None


@register(
    L_FP,
    family="offload",
    exact="measured",
    exact_reason=(
        "copies only: offloaded tensors come back unchanged and the cast is the same as in RF3.forward, done earlier"
    ),
    applies=_fp_applies,
    description=(
        "moves trunk-only input features (msa_stack, template conditioning and their fp32 originals) to pinned host "
        "memory between uses and after the trunk, sharing the pinned-memory budget with confidence_offload"
    ),
    preconditions=("hooks.model", "hooks.trunk", "upstream_bytes", "cuda", "settings"),
    settings=("pin_max_gb",),
)
def _fp_apply(ctx):
    model_cls, trunk_cls = ctx.hooks[L_FP]["model"], ctx.hooks[L_FP]["trunk"]
    staging = STATE.get("offload")
    settings = staging.s if staging is not None else _park_settings(ctx, cols="rowloop")
    STATE["fp_settings"] = settings
    # Share one pinned budget with confidence_offload.
    STATE["fp_pool"] = staging.pool if staging is not None else _offload.PinPool(settings)
    STATE["fp"] = None
    STATE["fp_counters"] = {
        "items": 0,
        "orig_parked": 0,
        "orig_dropped": 0,
        "step_parks": 0,
        "post_parks": 0,
        "unparks": 0,
        "refused": 0,
        "h2d_gb": 0.0,
        "d2h_gb": 0.0,
        "steps": 0,
    }
    STATE["orig"]["fp_forward"] = model_cls.forward
    STATE["orig"]["fp_trunk"] = trunk_cls.trunk_forward_with_recycling
    model_cls.forward = fp_forward
    trunk_cls.trunk_forward_with_recycling = fp_trunk

    def undo():
        model_cls.forward = STATE["orig"]["fp_forward"]
        trunk_cls.trunk_forward_with_recycling = STATE["orig"]["fp_trunk"]

    return Applied(
        lever=L_FP,
        settings={
            "pin_max_gb": settings.pin_max_gb,
            "host_reserve_gb": settings.host_reserve_gb,
            "min_bytes": FP_MIN_BYTES,
            "budget": "the PinPool shared with confidence_offload"
            if staging is not None
            else "own PinPool (confidence_offload not applied)",
            "keys": {"cast": FP_CAST_KEYS, "step": FP_STEP_KEYS, "post": FP_POST_KEYS},
        },
        sites=(f"{model_cls.__name__}.forward", f"{trunk_cls.__name__}.trunk_forward_with_recycling"),
        undo=undo,
    )


def _fp_device_type():
    return STATE["fp_settings"].device.split(":")[0]


def _fp_candidate(t):
    torch = _torch()
    return torch.is_tensor(t) and t.device.type == _fp_device_type() and t.numel() * t.element_size() >= FP_MIN_BYTES


def _fp_park(park, name, t, kind):
    """Offload `t` to pinned host memory in place by setting `t.data`."""
    c = STATE["fp_counters"]
    try:
        ht = park.park(name, t)
    except _offload.OffloadRefusal as e:
        c["refused"] += 1
        fallback(
            L_FP,
            f"failed to move {name} ({kind}) to host memory: {e.name}: {e.reason} (the tensor stayed on the device)",
        )
        return False
    t.data = ht.host
    STATE["fp"]["parked"][name] = t
    c[kind] += 1
    return True


def _fp_unpark(park, name, t):
    """Move `t` back to the device in place."""
    t.data = park.unpark(name)
    STATE["fp_counters"]["unparks"] += 1


def fp_forward(self, input, *a, **k):
    """Run the model forward with large input features offloaded to the host between uses."""
    torch = _torch()
    orig = STATE["orig"]["fp_forward"]
    f = input.get("f") if isinstance(input, dict) else None
    if not isinstance(f, dict) or STATE["fp"] is not None:
        fallback(L_FP, "forward: no input['f'] dict or a nested forward, used the original forward")
        return orig(self, input, *a, **k)
    park = _offload.HostPark(STATE["fp_settings"], tag=L_FP)
    park.pool = STATE["fp_pool"]
    try:
        park.check()
    except _offload.OffloadRefusal as e:
        fallback(L_FP, f"HostPark.check: {e.name}: {e.reason}, used the original forward")
        return orig(self, input, *a, **k)
    st = STATE["fp"] = {"park": park, "steps": 0, "parked": {}}
    c = STATE["fp_counters"]
    c["items"] += 1
    if c["items"] == 1:
        c["feature_census"] = {
            k: [list(v.shape), str(v.dtype).replace("torch.", ""), round(v.numel() * v.element_size() / 1e9, 3)]
            for k, v in f.items()
            if _fp_candidate(v)
        }
    try:
        dev_type = next(self.parameters()).device.type
        if torch.is_autocast_enabled(dev_type):
            dt = torch.get_autocast_dtype(dev_type)
            for x in FP_CAST_KEYS:
                t = f.get(x)
                if _fp_candidate(t) and t.dtype != dt:
                    f[x] = t.to(dt)  # Apply upstream's cast from RF3.forward ahead of time.
                    if sys.getrefcount(t) > 2:  # Extra references mean the caller still holds the fp32 original.
                        _fp_park(park, f"{x}.orig", t, "orig_parked")
                    else:
                        c["orig_dropped"] += 1
                    del t
        out = orig(self, input, *a, **k)
        if not any(
            frame.f_globals.get("__name__") == "rf3.inference_engines.rf3"
            for frame, _ in traceback.walk_stack(sys._getframe())
        ):
            with contextlib.suppress(torch.OutOfMemoryError):
                for name in list(park.tensors):  # Move inputs back to the GPU for reuse by user code.
                    _fp_unpark(park, name, st["parked"][name])
        mark(
            L_FP,
            f"steps={st['steps']} step_parks={c['step_parks']} post_parks={c['post_parks']} "
            f"orig_parked={c['orig_parked']} orig_dropped={c['orig_dropped']} d2h_gb={round(park.d2h_bytes / 1e9, 2)} "
            f"h2d_gb={round(park.h2d_bytes / 1e9, 2)}",
        )
        return out
    except BaseException:
        with contextlib.suppress(torch.OutOfMemoryError):
            for name in list(park.tensors):  # Move inputs back to the device, since a fallback may reuse them.
                _fp_unpark(park, name, st["parked"][name])
        raise
    finally:
        c["steps"] += st["steps"]
        c["h2d_gb"] = round(c["h2d_gb"] + park.h2d_bytes / 1e9, 3)
        c["d2h_gb"] = round(c["d2h_gb"] + park.d2h_bytes / 1e9, 3)
        from opt_core.oom import is_oom

        try:
            park.close()
        except Exception as e:  # noqa: BLE001
            # Record close errors rather than mask the forward's exception. OOM still propagates.
            if is_oom(e):
                raise
            STATE["fp_counters"]["close_error"] = repr(e)[:160]
        STATE["fp"] = None


def fp_trunk(self, f, *args, **kwargs):
    """Wrap the recycling generator, offloading per-recycle features to the host between steps."""
    orig = STATE["orig"]["fp_trunk"]
    st = STATE["fp"]
    if st is None:
        yield from orig(self, f, *args, **kwargs)
        return
    park = st["park"]
    step_keys = [x for x in FP_STEP_KEYS if _fp_candidate(f.get(x))]
    gen = orig(self, f, *args, **kwargs)
    while True:
        for x in step_keys:
            if x in park.tensors:
                _fp_unpark(park, x, f[x])
        try:
            out = next(gen)
        except StopIteration:
            break
        st["steps"] += 1
        for x in step_keys:
            _fp_park(park, x, f[x], "step_parks")
        yield out
    for x in FP_STEP_KEYS + FP_POST_KEYS:  # Include step keys, which the last loop iteration moved back to the device.
        t = f.get(x)
        if _fp_candidate(t) and x not in park.tensors:
            _fp_park(park, x, t, "post_parks")


def feature_park_counters() -> Optional[dict]:
    return dict(STATE["fp_counters"]) if STATE.get("fp_counters") else None


def _noting_early_stops(forward, record):
    def noted(self, *a, **k):
        try:
            made = forward(self, *a, **k)
        except BaseException:
            for lever in record.levers:
                record.skip(lever, "fold_raised")
            raise
        if isinstance(made, dict) and made.get("early_stopped") and L_COND in record.levers:
            record.skip(L_COND, "early_stopped")
        return made

    return noted


def install_units(ctx) -> None:
    """Wrap the model's forward to record which optimizations ran in each call."""
    from . import big as _big

    STATE["ctx"] = ctx
    model = ctx.hook(L_CONF, "model")
    if model is None:
        m = sys.modules.get("rf3.model.RF3")
        model = getattr(m, "RF3WithConfidence", None)
    if model is None:
        ctx.record.note(
            "units: rf3.model.RF3.RF3WithConfidence not found, recording all events under the `process` unit"
        )
        return
    STATE["orig"]["model_forward"] = model.forward
    orig = _noting_early_stops(model.forward, ctx.record)

    def forward(self, *a, **k):
        _big.STATE["units"] += 1
        unit = f"{UNIT_STEM}{_big.STATE['units']}"
        if _big.STATE["units"] == 1:
            late_bind(ctx)
        ctx.record.unit_begin(unit)
        STATE["unit"] = unit
        try:
            return orig(self, *a, **k)
        finally:
            STATE["unit"] = None
            ctx.record.unit_end(unit)

    model.forward = forward


def chunk_summary() -> dict:
    ent = STATE["chunk_entries"]
    if not ent:
        return {"calls": STATE["chunk_calls"], "kept": 0, "summary": {}}
    return {"calls": STATE["chunk_calls"], "kept": len(ent), "summary": _chunker().summary(ent), "last": ent[-1]}


def late_bind(ctx) -> None:
    """Point rf3.inference_engines.rf3 at `compile_offload` if it still uses upstream's function."""
    if "compile" not in STATE["orig"]:
        return
    engine = sys.modules.get("rf3.inference_engines.rf3")
    if engine is None:
        ctx.record.note(
            "confidence_offload: rf3.inference_engines.rf3 not imported by the first prediction, nothing to rebind"
        )
        return
    cur = getattr(engine, "compile_af3_style_confidence_outputs", None)
    if cur is STATE["orig"]["compile"]:
        engine.compile_af3_style_confidence_outputs = compile_offload
        ctx.record.note(
            "confidence_offload: rf3.inference_engines.rf3.compile_af3_style_confidence_outputs now "
            "uses the offload wrapper"
        )
    elif cur is compile_offload:
        ctx.record.note("confidence_offload: the RF3 inference engine already uses the offload wrapper")
    else:
        ctx.record.note(
            f"confidence_offload: the RF3 inference engine uses {cur!r} for compile_af3_style_confidence_outputs, not "
            "the original function or the offload wrapper, so per-sample compile will not be used"
        )
