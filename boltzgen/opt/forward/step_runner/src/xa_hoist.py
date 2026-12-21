# Hoist BoltzGen's step-invariant attention-mask construction out of the diffusion sampling loop.
#
# Masks are built once per batch with upstream's ops in upstream's order, and are spot-checked
# against upstream on first use outside a CUDA graph.
import os, sys, threading
import torch
from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom
from boltzgen_opt import print_if_shown as print

STATS = {
    "enabled": os.environ.get("XA_HOIST", "1") == "1",
    "builds": 0,
    "refresh_in_place": 0,
    "uses": 0,
    "capture_uses": 0,
    "capture_stock_fallback": 0,
    "selfchecks": 0,
    "selfcheck_fail": 0,
    "shared": 0,
    "atom_layers": 0,
    "atom_uses": 0,
    "disabled_reason": None,
}
_CTX = threading.local()
_KEY = "_xa_hoist_tt"
MASK_ALIGN = 16  # Pad the shared batch-1 mask's last dim to a multiple of this for SDPA's stride alignment.


def _log(m):
    print("[xa_hoist] " + m, file=sys.stderr, flush=True)


def _disable(reason):
    STATS["enabled"] = False
    STATS["disabled_reason"] = reason
    # Start on a fresh line so the message isn't hidden behind a progress bar.
    print(file=sys.stderr)
    _log("DISABLED: " + reason)


def _shared(feats):
    """Return True if the trunk batch size is 1, so all samples share one mask."""
    return int(feats["token_pad_mask"].shape[0]) == 1


def _build_masks(score_model, feats, dc, multiplicity, into=None):
    """Build each token-transformer layer's attn_mask once.

    Follows diffusion.py DiffusionModule.forward -> transformers.py DiffusionTransformer.forward ->
    attention.py AttentionPairBias.forward.

    Each mask is [1, heads, N, N] if the trunk batch size is 1, else [B*multiplicity, heads, N, N].
    """
    tt = score_model.token_transformer
    layers = tt.layers
    shared = _shared(feats)
    mask = feats["token_pad_mask"] if shared else feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    mask = mask.float()
    bias = dc["token_trans_bias"].float()
    B, N, M, D = bias.shape
    L = len(layers)
    bias = bias.view(B, N, M, L, D // L)
    out = []
    for i, layer in enumerate(layers):
        apb = layer.pair_bias_attn
        bias_l = bias[:, :, :, i]
        b = apb.proj_z(bias_l)
        if not shared:
            b = b.repeat_interleave(multiplicity, 0)
        attn_mask = (1 - mask[:, None, None].float()) * -apb.inf
        attn_mask = attn_mask + b.float()
        if into is not None:
            into[i].copy_(attn_mask)
        elif shared:
            npad = -(-attn_mask.shape[-1] // MASK_ALIGN) * MASK_ALIGN
            buf = torch.empty(attn_mask.shape[:-1] + (npad,), dtype=attn_mask.dtype, device=attn_mask.device)
            view = buf[..., : attn_mask.shape[-1]]
            view.copy_(attn_mask)
            out.append(view)
        else:
            out.append(attn_mask)
    return into if into is not None else out


def _atom_transformers(score_model):
    """List (AtomTransformer, bias key, mask getter) for the atom encoder and decoder."""
    enc = getattr(getattr(score_model, "atom_attention_encoder", None), "atom_encoder", None)
    dec = getattr(getattr(score_model, "atom_attention_decoder", None), "atom_decoder", None)
    if enc is None or dec is None:
        return []
    return [
        (enc, "atom_enc_bias", lambda f: f["atom_pad_mask"].bool()),
        (dec, "atom_dec_bias", lambda f: f["atom_pad_mask"]),
    ]


def _build_atom_masks(score_model, feats, dc, into=None):
    """Build each atom-transformer layer's attn_mask.

    Follows encoders.py AtomAttention{En,De}coder.forward -> transformers.py AtomTransformer.forward
    -> DiffusionTransformer.forward -> DiffusionTransformerLayer.forward -> attention.py
    AttentionPairBias.forward, without repeating over the diffusion batch. Returns
    [B*NW, heads, W, H] fp32 masks, encoder layers first. Fills `into` if given.
    """
    to_keys = dc["to_keys"]
    out = []
    k = 0
    for tfm, key, mask_of in _atom_transformers(score_model):
        W, H = tfm.attn_window_queries, tfm.attn_window_keys
        mask = mask_of(feats)
        bias = dc[key].float()
        B, N = mask.shape[0], mask.shape[1]
        NW = N // W
        mask = mask.view(B * NW, W)
        bias = bias.repeat_interleave(1, 0)
        bias = bias.view((bias.shape[0] * NW, W, H, -1))
        to_keys_new = lambda x, B=B, NW=NW, W=W, H=H: to_keys(x.view(B, NW * W, -1)).view(B * NW, H, -1)
        mask = mask.float()
        layers = tfm.diffusion_transformer.layers
        L = len(layers)
        Bq, Nq, M, D = bias.shape
        bias = bias.view(Bq, Nq, M, L, D // L)
        maskk = to_keys_new(mask.unsqueeze(-1)).squeeze(-1)
        for i, layer in enumerate(layers):
            apb = layer.pair_bias_attn
            b = apb.proj_z(bias[:, :, :, i])
            b = b.repeat_interleave(1, 0)
            attn_mask = (1 - maskk[:, None, None].float()) * -apb.inf
            attn_mask = attn_mask + b.float()
            if into is not None:
                into[k].copy_(attn_mask)
            else:
                out.append(attn_mask.contiguous())
            k += 1
    return into if into is not None else out


def _atom_versions(feats, dc):
    parts = []
    for key in ("atom_enc_bias", "atom_dec_bias"):
        t = dc.get(key)
        parts += [id(t), _ver(t), tuple(t.shape)] if t is not None else [None]
    am = feats.get("atom_pad_mask")
    parts += [id(am), _ver(am), tuple(am.shape)] if am is not None else [None]
    parts.append(id(dc.get("to_keys")))
    return tuple(parts)


def _ver(t):
    # Inference-mode tensors have no version counter, so treat them as unchanged.
    try:
        return t._version
    except Exception:
        return -1


def _versions(feats, dc, multiplicity):
    tb = dc["token_trans_bias"]
    tm = feats["token_pad_mask"]
    return (id(tb), _ver(tb), tuple(tb.shape), id(tm), _ver(tm), tuple(tm.shape), int(multiplicity)) + _atom_versions(
        feats, dc
    )


def _get_entry(score_model, feats, dc, multiplicity):
    """Return the mask entry cached in `dc`, building or refreshing it if needed.

    Nothing is built during CUDA graph capture.
    """
    capturing = torch.cuda.is_current_stream_capturing()
    ent = dc.get(_KEY)
    if ent is not None and ent.get("owner") != id(dc):
        ent = None  # Ignore an entry that the graph sampler copied from another dict.
        if not capturing:
            dc.pop(_KEY, None)
    if ent is not None and ent["model"] == id(score_model):
        shapes_ok = (
            ent["mult"] == int(multiplicity)
            and tuple(ent["src_shape"]) == tuple(dc["token_trans_bias"].shape)
            and tuple(ent["mask_shape"]) == tuple(feats["token_pad_mask"].shape)
            and ent["atom_shapes"] == _atom_shapes(feats, dc)
        )
        if capturing:
            if shapes_ok:
                STATS["capture_uses"] += 1
                return ent
            STATS["capture_stock_fallback"] += 1
            return None
        if ent["ver"] == _versions(feats, dc, multiplicity):
            return ent
        try:
            if shapes_ok:
                _build_masks(score_model, feats, dc, multiplicity, into=ent["masks"])
                _build_atom_masks(score_model, feats, dc, into=ent["amasks"])
                STATS["refresh_in_place"] += 1
            else:
                ent["masks"] = _build_masks(score_model, feats, dc, multiplicity)
                ent["amasks"] = _build_atom_masks(score_model, feats, dc)
                STATS["builds"] += 1
            ent["ver"] = _versions(feats, dc, multiplicity)
            ent["mult"] = int(multiplicity)
            ent["src_shape"] = tuple(dc["token_trans_bias"].shape)
            ent["mask_shape"] = tuple(feats["token_pad_mask"].shape)
            ent["atom_shapes"] = _atom_shapes(feats, dc)
            ent["checked"] = set()
            return ent
        except Exception as e:
            if is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _disable("refresh failed: %r" % e)
            return None
    if capturing:
        STATS["capture_stock_fallback"] += 1  # Fall back to upstream on a cache miss during capture.
        return None
    masks = _build_masks(score_model, feats, dc, multiplicity)
    amasks = _build_atom_masks(score_model, feats, dc)
    STATS["builds"] += 1
    by_apb = {id(layer.pair_bias_attn): i for i, layer in enumerate(score_model.token_transformer.layers)}
    k = 0
    for tfm, _key, _m in _atom_transformers(score_model):
        for layer in tfm.diffusion_transformer.layers:
            by_apb[id(layer.pair_bias_attn)] = ("a", k)
            k += 1
    STATS["atom_layers"] = len(amasks)
    ent = {
        "ver": _versions(feats, dc, multiplicity),
        "masks": masks,
        "amasks": amasks,
        "model": id(score_model),
        "mult": int(multiplicity),
        "src_shape": tuple(dc["token_trans_bias"].shape),
        "mask_shape": tuple(feats["token_pad_mask"].shape),
        "atom_shapes": _atom_shapes(feats, dc),
        "checked": set(),
        "owner": id(dc),
        "by_apb": by_apb,
    }
    dc[_KEY] = ent
    return ent


def _atom_shapes(feats, dc):
    return tuple(tuple(dc[k].shape) if k in dc else None for k in ("atom_enc_bias", "atom_dec_bias")) + (
        tuple(feats["atom_pad_mask"].shape) if "atom_pad_mask" in feats else None,
    )


EXACT = os.environ.get("FL_COND_DEDUP") != "1"


def look_for_compiled(sampler):
    """In exact mode, stop hoisting for a sampler with a compiled part, since hoisting would change its results."""
    if not EXACT or hasattr(sampler.score_model, "_xa_compiled"):
        return
    for name, m in sampler.named_modules():
        if ".token_transformer.layers" in name:  # A compiled token layer already skips hoisting.
            continue
        methods = m.forward, vars(m).get("preconditioned_network_forward"), m._compiled_call_impl
        if any(hasattr(method, "_torchdynamo_orig_callable") for method in methods) or "_orig_mod" in m._modules:
            sampler.score_model._xa_compiled = True
            sys.modules["bg_graph_patch"].forget(sampler)  # A cached graph would replay stale hoisted masks.
            print(file=sys.stderr)
            _log(
                "WARNING: with compile_structure=true or torch.compile, exact mode doesn't reuse attention masks, "
                "because that would change the results. The run may be faster without compiling."
            )
            return


def install():
    import boltzgen.model.modules.diffusion as D
    from boltzgen.model.layers.attention import AttentionPairBias

    if getattr(D.DiffusionModule.forward, "_xa_hoist", False):
        return
    _stock_dm_forward = D.DiffusionModule.forward
    _stock_apb_forward = AttentionPairBias.forward

    def dm_forward(self, s_inputs, s_trunk, r_noisy, times, feats, diffusion_conditioning, multiplicity=1):
        if hasattr(self, "_xa_compiled"):
            return _stock_dm_forward(
                self, s_inputs, s_trunk, r_noisy, times, feats, diffusion_conditioning, multiplicity=multiplicity
            )
        ent = None
        if STATS["enabled"] and not self.training and not torch.is_grad_enabled():
            try:
                ent = _get_entry(self, feats, diffusion_conditioning, multiplicity)
            except Exception as e:
                if is_oom(e):
                    raise
                raise_if_from_a_signal(e)
                _disable("build failed: %r" % e)
                ent = None
        prev = getattr(_CTX, "ent", None)
        _CTX.ent = ent
        try:
            return _stock_dm_forward(
                self, s_inputs, s_trunk, r_noisy, times, feats, diffusion_conditioning, multiplicity=multiplicity
            )
        finally:
            _CTX.ent = prev

    dm_forward._xa_hoist = True
    D.DiffusionModule.forward = dm_forward

    def _atom_apb_forward(self, s, z, mask, k_in, multiplicity, ent, k):
        """Run a windowed atom layer with the hoisted mask.

        This is upstream's AttentionPairBias.forward for a windowed atom layer with `bias =
        proj_z(z); attn_mask = (1 - mask)*-inf + bias` replaced by the design's hoisted (B*NW,
        heads, W, H) tensor, expanded over the diffusion batch.
        """
        am = ent["amasks"][k]
        Bw = s.shape[0]
        BNW = am.shape[0]
        mult = max(1, Bw // BNW)
        B_ = ent["mask_shape"][0]
        NW = BNW // B_

        def stock_call():
            zz = (
                z
                if z.shape[0] == Bw
                else z.view(B_, 1, NW, *z.shape[1:]).expand(B_, mult, NW, *z.shape[1:]).reshape(Bw, *z.shape[1:])
            )
            return _stock_apb_forward(self, s, zz, mask, k_in, multiplicity=multiplicity)

        if Bw != BNW * mult or not STATS["enabled"]:
            return stock_call()
        q = self.proj_q(s).view(Bw, -1, self.num_heads, self.head_dim)
        kk = self.proj_k(k_in).view(Bw, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(Bw, -1, self.num_heads, self.head_dim)
        if self.use_qk_norm:
            q = self.q_norm(q)
            kk = self.k_norm(kk)
        q = q.transpose(1, 2)
        kk = kk.transpose(1, 2)
        v = v.transpose(1, 2)
        if mult == 1:
            attn_mask = am
        else:
            attn_mask = am.view(B_, 1, NW, *am.shape[1:]).expand(B_, mult, NW, *am.shape[1:]).reshape(Bw, *am.shape[1:])
        if ("a", k) not in ent["checked"] and not torch.cuda.is_current_stream_capturing():
            STATS["selfchecks"] += 1  # Check the first and last rows against upstream's expression.
            same = attn_mask.dtype == torch.float32 and tuple(attn_mask.shape) == (Bw, self.num_heads) + tuple(
                am.shape[2:]
            )
            for r in sorted({0, Bw - 1}):
                # Map row r of the repeated batch to its row in the unrepeated bias.
                zr = r if z.shape[0] == Bw else (r // (mult * NW)) * NW + r % NW
                ref = self.proj_z(z[zr : zr + 1])
                ref = (1 - mask[r : r + 1, None, None].float()) * -self.inf + ref.float()
                same = same and torch.equal(ref, attn_mask[r : r + 1])
            if not same:
                STATS["selfcheck_fail"] += 1
                _disable(
                    "self-check mismatch at atom layer %d (rows 0 and %d of %d vs hoisted %s)"
                    % (k, Bw - 1, Bw, tuple(am.shape))
                )
                return stock_call()
            ent["checked"].add(("a", k))
        STATS["atom_uses"] += 1
        g = self.proj_g(s)
        g.sigmoid_()
        with torch.autocast("cuda", enabled=False):
            o = torch.nn.functional.scaled_dot_product_attention(q.float(), kk.float(), v.float(), attn_mask=attn_mask)
        o = o.permute(0, 2, 1, 3).reshape(Bw, -1, self.c_s)
        o = o * g
        o = self.proj_o(o)
        return o

    def apb_forward(self, s, z, mask, k_in, multiplicity=1):
        # Atom layers, where `k_in` is not `s`, skip this fallback since their bias from at_forward
        # may not fit upstream's forward.
        if EXACT and k_in is s and torch.compiler.is_compiling():
            return _stock_apb_forward(self, s, z, mask, k_in, multiplicity=multiplicity)
        ent = getattr(_CTX, "ent", None)
        li = None if ent is None else ent["by_apb"].get(id(self))
        if li is None:
            return _stock_apb_forward(self, s, z, mask, k_in, multiplicity=multiplicity)
        if isinstance(li, tuple):  # Atom-transformer layer, keyed as ("a", k).
            return _atom_apb_forward(self, s, z, mask, k_in, multiplicity, ent, li[1])
        # This is upstream's AttentionPairBias.forward with the two bias/attn_mask statements
        # replaced by the hoisted tensor.
        B = s.shape[0]
        q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = ent["masks"][li]  # (1, H, N, N) slice that SDPA broadcasts, or the full mask.
        if (
            li in (0, len(ent["masks"]) - 1)
            and li not in ent["checked"]
            and not torch.cuda.is_current_stream_capturing()
        ):
            STATS["selfchecks"] += 1  # On first use, check the first and last layers against upstream's expression.
            Bm = int(mask.shape[0])
            shared = attn_mask.shape[0] == 1
            if shared:
                bias1 = self.proj_z(z)
                same = attn_mask.dtype == torch.float32
                for r in sorted({0, Bm - 1}):
                    ref = (1 - mask[r : r + 1, None, None].float()) * -self.inf
                    ref = ref + bias1[r // int(multiplicity) : r // int(multiplicity) + 1].float()
                    same = same and ref.shape == attn_mask.shape and torch.equal(ref, attn_mask)
                what = "rows 0 and %d of %d" % (Bm - 1, Bm)
            else:
                bias = self.proj_z(z)
                bias = bias.repeat_interleave(multiplicity, 0)
                ref = (1 - mask[:, None, None].float()) * -self.inf
                ref = ref + bias.float()
                same = (
                    ref.shape == attn_mask.shape
                    and ref.dtype == attn_mask.dtype
                    and ref.stride() == attn_mask.stride()
                    and torch.equal(ref, attn_mask)
                )
                what = "tensor %s" % (tuple(ref.shape),)
            if not same:
                STATS["selfcheck_fail"] += 1
                _disable("self-check mismatch at layer %d (%s vs hoisted %s)" % (li, what, tuple(attn_mask.shape)))
                bias = self.proj_z(z)
                bias = bias.repeat_interleave(multiplicity, 0)
                attn_mask = (1 - mask[:, None, None].float()) * -self.inf
                attn_mask = attn_mask + bias.float()
            else:
                ent["checked"].add(li)
                if shared and li == 0:
                    STATS["shared"] += 1
        STATS["uses"] += 1
        g = self.proj_g(s)
        g.sigmoid_()
        with torch.autocast("cuda", enabled=False):
            o = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=attn_mask)
        o = o.permute(0, 2, 1, 3).reshape(B, -1, self.c_s)
        o = o * g
        o = self.proj_o(o)
        return o

    apb_forward._xa_hoist = True
    AttentionPairBias.forward = apb_forward

    # Patch transformers.py AtomTransformer.forward to skip repeating the atom pair bias over the
    # diffusion batch, since the layers read the hoisted masks instead.
    #
    # The rest is upstream's code, in upstream's order.
    import boltzgen.model.modules.transformers as T

    _stock_at_forward = T.AtomTransformer.forward

    def at_forward(self, q, c, bias, to_keys, mask, multiplicity=1):
        ent = getattr(_CTX, "ent", None)
        if ent is None or not STATS["enabled"] or not ent.get("amasks") or multiplicity == 1:
            return _stock_at_forward(self, q, c, bias, to_keys, mask, multiplicity=multiplicity)
        W = self.attn_window_queries
        H = self.attn_window_keys
        B, N, D = q.shape
        NW = N // W
        q = q.view((B * NW, W, -1))
        c = c.view((B * NW, W, -1))
        mask = mask.view(B * NW, W)
        bias = bias.view((bias.shape[0] * NW, W, H, -1))  # Not repeated over the diffusion batch.
        to_keys_new = lambda x: to_keys(x.view(B, NW * W, -1)).view(B * NW, H, -1)
        q = self.diffusion_transformer(a=q, s=c, bias=bias, mask=mask.float(), multiplicity=1, to_keys=to_keys_new)
        q = q.view((B, NW * W, D))
        return q

    at_forward._xa_hoist = True
    T.AtomTransformer.forward = at_forward

    # CUDA graphs read fixed addresses, so give each graph its own masks and refill them in place for every batch.
    try:
        import bg_graph_patch as G

        if not getattr(G._get_step_graph, "_xa_hoist", False):
            _orig_body = G._StepGraph.body

            def body(self):
                sdc = self.static.get("dc")
                if STATS["enabled"] and isinstance(sdc, dict):
                    ent = sdc.get(_KEY)
                    if ent is not None and ent.get("owner") != id(sdc):
                        del sdc[_KEY]  # Drop an entry that was copied from another dict.
                return _orig_body(self)

            G._StepGraph.body = body
            _orig_gsg = G._get_step_graph

            def _get_step_graph(diff, x, R, tr, eps, atom_mask, multiplicity, nck):
                if STATS["disabled_reason"]:  # A cached graph would replay stale hoisted masks.
                    return None
                SG = _orig_gsg(diff, x, R, tr, eps, atom_mask, multiplicity, nck)
                if SG is None or not STATS["enabled"] or hasattr(diff.score_model, "_xa_compiled"):
                    return SG
                try:
                    st = SG.static
                    sdc = st["dc"]
                    ent = sdc.get(_KEY)
                    if ent is None or ent.get("owner") != id(sdc):
                        _disable(
                            "no hoist entry found for the graph after capture, falling back to the "
                            "original code for new graphs"
                        )
                        return SG
                    _build_masks(diff.score_model, st["feats"], sdc, st["multiplicity"], into=ent["masks"])
                    _build_atom_masks(diff.score_model, st["feats"], sdc, into=ent["amasks"])
                    ent["ver"] = _versions(st["feats"], sdc, st["multiplicity"])
                    STATS["refresh_in_place"] += 1
                except Exception as e:
                    if is_oom(e):
                        raise
                    raise_if_from_a_signal(e)
                    _disable("refresh after graph bind failed: %r" % e)
                    return None  # The graph would replay stale masks.
                return SG

            _get_step_graph._xa_hoist = True
            G._get_step_graph = _get_step_graph
            _log("installed (with graph-sampler integration)")
        else:
            _log("installed")
    except ImportError:
        _log("installed (without graph-sampler integration, bg_graph_patch not found on path)")


if STATS["enabled"]:
    try:
        install()
    except Exception as e:
        _disable("not installed: %r" % e)
