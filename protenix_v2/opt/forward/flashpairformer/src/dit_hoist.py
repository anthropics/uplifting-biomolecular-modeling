"""Cache step-invariant tensors of the Protenix diffusion module across sampler steps.

Mode `record` runs upstream's ops and copies the outputs into static buffers, `hit` returns the
buffers, and `recheck` recomputes and requires an exact match. Buffers keep fixed addresses because
captured CUDA graphs read them on replay.
"""

from __future__ import annotations
import inspect, os, sys, time, hashlib
from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F

STATS = {
    "records": 0,
    "hits": 0,
    "rechecks": 0,
    "verify_checks": 0,
    "verify_fail": 0,
    "bypass": 0,
    "sampler_calls": 0,
    "denoiser_calls": 0,
    "poison": [],
    "events": [],
}


def _big_znorm(ln_forward, z):
    """Return LayerNorm(z) in channel-major layout if `big` mode handles this input, else None."""
    B = sys.modules.get("protenix_opt.big")
    fn = getattr(B, "znorm_permuted_rows", None) if B is not None else None
    return fn(ln_forward, z) if fn is not None else None


class Slot:
    __slots__ = ("name", "buf", "n_rec")

    def __init__(self, name):
        self.name = name
        self.buf = None
        self.n_rec = 0


class DitHoist:
    PARTS_ALL = ("tok", "cond", "enc", "atom")

    def __init__(self):
        self.mode = "off"  # off | record | hit | recheck
        self.cur: Optional[Dict[str, Any]] = None
        self.entries: Dict[Any, Dict[str, Any]] = {}
        self.installed = False
        self.parts = tuple(p for p in os.environ.get("DIT_HOIST_PARTS", ",".join(self.PARTS_ALL)).split(",") if p)
        self.report: Dict[str, Any] = {"parts": self.parts}
        self.in_sampler = False
        self.step = -1
        self._x_shape = None
        self.n_token_blocks = 0
        self.max_entries = max(1, int(os.environ.get("DIT_HOIST_MAX_ENTRIES", "2")))
        self.release_on_exit = os.environ.get("DIT_HOIST_RELEASE", "0") == "1"
        self.align = os.environ.get("DIT_HOIST_ALIGN", "1") == "1"
        self.glue = os.environ.get("DIT_HOIST_GLUE", "1") == "1"
        self.report["align"] = self.align
        self.report["glue"] = self.glue
        # Padding-bias cache for rearrange_to_dense_trunk.
        self._padbias = {}
        self._glue_on = True
        self._g1_ok = True
        self._g1_version = {}

    # Eager mode keeps at most DIT_HOIST_MAX_ENTRIES entries and frees evicted buffers.
    # In graphed mode, the buffers are stored in the caller's graph cache entry.
    def bind(self, ent: Dict[str, Any]):
        self.cur = ent.setdefault("dit_hoist", {"slots": {}, "allocated_at": time.time()})

    def _bind_eager(self, key):
        ent = self.entries.pop(key, None)
        if ent is None:
            ent = {}
        self.entries[key] = ent
        while len(self.entries) > self.max_entries:
            k_old = next(iter(self.entries))
            if k_old == key:
                break
            self.release(self.entries.pop(k_old))
            STATS["evictions"] = STATS.get("evictions", 0) + 1
        self.bind(ent)

    def release(self, ent: Optional[Dict[str, Any]] = None):
        ents = [ent] if ent is not None else list(self.entries.values())
        for e in ents:
            dh = e.get("dit_hoist") if isinstance(e, dict) else None
            if not dh:
                continue
            for slot in dh["slots"].values():
                slot.buf = None
            dh["slots"].clear()
        if ent is None:
            self.entries.clear()
            self.cur = None

    def static_bytes(self) -> int:
        n = 0
        for e in self.entries.values():
            dh = e.get("dit_hoist") or {}
            n += sum(
                sl.buf.numel() * sl.buf.element_size() for sl in dh.get("slots", {}).values() if sl.buf is not None
            )
        return n

    def set_mode(self, mode: str):
        assert mode in ("off", "record", "hit", "recheck"), mode
        self.mode = mode

    def _slot(self, name) -> Slot:
        s = self.cur["slots"].get(name)
        if s is None:
            s = Slot(name)
            self.cur["slots"][name] = s
        return s

    def cached(self, name: str, producer, active: bool = True):
        """Return producer()'s output through a static buffer, according to the current mode."""
        if self.mode == "off" or self.cur is None or not active:
            STATS["bypass"] += 1
            return producer()
        slot = self._slot(name)
        if self.mode == "hit":
            if slot.buf is None:
                raise RuntimeError(f"dit_hoist: cached tensor {name} was requested before it was recorded")
            STATS["hits"] += 1
            return slot.buf
        out = producer()
        if not torch.is_tensor(out) or not out.is_cuda and torch.cuda.is_available():
            # Non-tensor outputs are returned uncached.
            if not torch.is_tensor(out):
                return out
        if self.mode == "record":
            STATS["records"] += 1
            if name == "glue.pair_z_clone":
                self._g1_version.clear()
            if (
                slot.buf is None
                or slot.buf.shape != out.shape
                or slot.buf.dtype != out.dtype
                or slot.buf.device != out.device
            ):
                if (
                    self.align
                    and name.startswith("tok.bias")
                    and out.dim() >= 2
                    and out.shape[-1] % 8 != 0
                    and out.stride(-1) == 1
                ):
                    # Memory-efficient SDPA copies a bias whose strides are not multiples of 8, as
                    # in aten/native/transformers/attention.cpp: aligned_tensor<8> / pad_bias<8>.
                    # Padding the row stride to a multiple of 8 gives the same strides as PyTorch's
                    # own pad and slice, and avoids that copy.
                    padded = list(out.shape)
                    padded[-1] = (padded[-1] + 7) // 8 * 8
                    slot.buf = torch.empty(padded, dtype=out.dtype, device=out.device)[..., : out.shape[-1]]
                    STATS["aligned_slots"] = STATS.get("aligned_slots", 0) + 1
                else:
                    # Keep upstream's strides, which decide PyTorch's attention kernel for single-token inputs.
                    slot.buf = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype, device=out.device)
            slot.buf.copy_(out)
            self._g1_resync(name, slot)
            slot.n_rec += 1
            return slot.buf
        # recheck: recompute and require an exact match.
        STATS["rechecks"] += 1
        ok = slot.buf is not None and slot.buf.shape == out.shape and bool(torch.equal(out, slot.buf))
        self.report.setdefault("recheck", []).append((name, self.step, ok))
        if not ok:
            STATS["verify_fail"] += 1
            md = (
                "n/a"
                if slot.buf is None or slot.buf.shape != out.shape
                else float((out.float() - slot.buf.float()).abs().max())
            )
            raise RuntimeError(
                f"dit_hoist RECHECK FAILED: {name} at step {self.step} differs from the static buffer (max|d|={md})"
            )
        return slot.buf

    # Fill the buffers with noise to confirm that graph replays read them.
    def poison(self, scale: float = 8.0):
        backup = {}
        for name, slot in self.cur["slots"].items():
            if slot.buf is None:
                continue
            backup[name] = slot.buf.clone()
            gen = torch.Generator(device=slot.buf.device)
            gen.manual_seed(20260823)
            slot.buf.copy_(
                (torch.randn(slot.buf.shape, device=slot.buf.device, dtype=torch.float32, generator=gen) * scale).to(
                    slot.buf.dtype
                )
            )
            self._g1_resync(name, slot)  # Record the new version so this write does not trip the pair_z version check.
        return backup

    def unpoison(self, backup):
        for name, t in backup.items():
            self.cur["slots"][name].buf.copy_(t)
            self._g1_resync(name, self.cur["slots"][name])

    def _g1_resync(self, name, slot):
        if name == "glue.pair_z_clone" and slot.buf is not None and id(slot.buf) in self._g1_version:
            try:
                self._g1_version[id(slot.buf)] = slot.buf._version
            except Exception:
                pass

    def summary(self):
        n_slots = len(self.cur["slots"]) if self.cur else 0
        mb = (
            sum(
                s.buf.numel() * s.buf.element_size()
                for s in (self.cur["slots"].values() if self.cur else [])
                if s.buf is not None
            )
            / 2**20
        )
        v = self.report.get("recheck", [])
        return dict(
            STATS,
            n_slots=n_slots,
            static_MB=round(mb, 1),
            static_MB_all_entries=round(self.static_bytes() / 2**20, 1),
            parts=self.parts,
            rechecks_ok=all(x[2] for x in v) if v else None,
            entries=len(self.entries),
            max_entries=self.max_entries,
        )

    def install(self, model, sampler=None, wrap_eager_sampler: bool = True):
        from protenix.model.modules import diffusion as D
        from protenix.model.modules import transformer as T
        from protenix.model.modules import primitives as P
        from protenix.model.utils import permute_final_dims

        if self.installed:
            if sampler is not None:
                sampler.biascache = self
            return self
        H = self
        dms = [m for m in model.modules() if isinstance(m, D.DiffusionModule)]
        assert len(dms) == 1, f"expected one DiffusionModule, found {len(dms)}"
        dm = dms[0]
        src_ff = inspect.getsource(D.DiffusionModule.f_forward)
        assert src_ff.count("self.normalize(") == 1 and "permute_final_dims(z, [2, 0, 1]).contiguous()" in src_ff, (
            "Cannot install dit_hoist: the normalize/permute code in DiffusionModule.f_forward has changed"
        )
        src_sma = inspect.getsource(T.AttentionPairBias.standard_multihead_attention)
        assert (
            "bias = F.conv2d(z, weight)" in src_sma
            and "self.attention(q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=inplace_safe)" in src_sma
        ), "Cannot install dit_hoist: the source of standard_multihead_attention has changed"
        src_lma = inspect.getsource(T.AttentionPairBias.local_multihead_attention)
        assert (
            "self.linear_nobias_z(\n            self.layernorm_z(z)\n        )" in src_lma
            or "self.linear_nobias_z(self.layernorm_z(z))" in src_lma.replace("\n", " ").replace("  ", " ")
        ), "Cannot install dit_hoist: the bias code in local_multihead_attention has changed"
        src_apbf = inspect.getsource(T.AttentionPairBias.forward)
        assert "torch.sigmoid(self.linear_a_last(s))" in src_apbf, (
            "Cannot install dit_hoist: the gating code in AttentionPairBias.forward has changed"
        )
        src_ada = inspect.getsource(P.AdaptiveLayerNorm.forward)
        assert "a = torch.sigmoid(self.linear_s(s)) * a + self.linear_nobias_s(s)" in src_ada, (
            "Cannot install dit_hoist: the source of AdaptiveLayerNorm.forward has changed"
        )
        src_ctb = inspect.getsource(T.ConditionedTransitionBlock.forward)
        assert "a = torch.sigmoid(self.linear_s(s)) * self.linear_nobias_b(b)" in src_ctb, (
            "Cannot install dit_hoist: the source of ConditionedTransitionBlock.forward has changed"
        )
        src_cond = inspect.getsource(D.DiffusionConditioning.forward)
        assert (
            "self.linear_no_bias_s(\n                self.layernorm_s(single_s)" in src_cond
            or "self.linear_no_bias_s(self.layernorm_s(single_s))" in " ".join(src_cond.split())
        ), "Cannot install dit_hoist: the single representation code in DiffusionConditioning.forward has changed"
        src_enc = inspect.getsource(T.AtomAttentionEncoder.forward)
        assert (
            "x_token=self.linear_no_bias_s(self.layernorm_s(s))" in src_enc
            and "p_lm = p_lm + self.small_mlp(p_lm)" in src_enc
        ), "Cannot install dit_hoist: the source of AtomAttentionEncoder.forward has changed"
        self.report["source_sha"] = {
            k: hashlib.sha256(v.encode()).hexdigest()[:12]
            for k, v in dict(
                f_forward=src_ff,
                sma=src_sma,
                lma=src_lma,
                apb_forward=src_apbf,
                adaln=src_ada,
                ctb=src_ctb,
                cond=src_cond,
                enc=src_enc,
            ).items()
        }

        parts = set(self.parts)
        # tok: normalized pair tensor and token attention pair biases.
        if "tok" in parts:
            ln = dm.normalize
            o_norm = ln.forward

            def norm_fwd(z, _o=o_norm):
                # Cache normalized z in channel-major layout and return a view in upstream's layout.
                def producer():
                    lean = _big_znorm(_o, z)
                    if lean is not None:
                        return lean
                    out = _o(z)
                    d = out.dim()
                    return out.permute(*range(d - 3), d - 1, d - 3, d - 2).contiguous()

                permc = H.cached("tok.znorm", producer)
                d = permc.dim()
                return permc.permute(*range(d - 3), d - 2, d - 1, d - 3)

            ln.forward = norm_fwd
            for i, b in enumerate(dm.diffusion_transformer.blocks):
                apb = b.attention_pair_bias

                def sma(q, kv, z, inplace_safe=False, enable_efficient_fusion=False, _apb=apb, _i=i):
                    def producer():
                        if enable_efficient_fusion:
                            weight = (_apb.linear_nobias_z.weight * _apb.layernorm_z.weight[None, :])[:, :, None, None]
                            return F.conv2d(z, weight)
                        bias = _apb.linear_nobias_z(_apb.layernorm_z(z))
                        return permute_final_dims(bias, [2, 0, 1])

                    bias = H.cached(f"tok.bias{_i}", producer)
                    return _apb.attention(q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=inplace_safe)

                apb.standard_multihead_attention = sma
        if "cond" in parts:
            cond = dm.diffusion_conditioning
            o_lns = cond.layernorm_s.forward
            o_lin = cond.linear_no_bias_s.forward

            # In hit mode layernorm_s returns a sentinel, so the LayerNorm is skipped.
            class _Skip:
                pass

            def lns_fwd(x, _o=o_lns):
                if H.mode == "hit" and H.cur is not None and "cond.single" in H.cur["slots"]:
                    return _Skip
                return _o(x)

            def lin_fwd(x, _o=o_lin):
                return H.cached(
                    "cond.single",
                    (lambda: _o(x))
                    if x is not _Skip
                    else (
                        lambda: (_ for _ in ()).throw(
                            RuntimeError("Unexpected attempt to recompute cond.single on a cache hit")
                        )
                    ),
                )

            cond.layernorm_s.forward = lns_fwd
            cond.linear_no_bias_s.forward = lin_fwd
        enc = dm.atom_attention_encoder
        dec = dm.atom_attention_decoder
        if "enc" in parts:
            o_elns = enc.layernorm_s.forward
            o_elin = enc.linear_no_bias_s.forward

            class _Skip2:
                pass

            def elns_fwd(x, _o=o_elns):
                if H.mode == "hit" and H.cur is not None and "enc.cl_s" in H.cur["slots"]:
                    return _Skip2
                return _o(x)

            def elin_fwd(x, _o=o_elin):
                return H.cached(
                    "enc.cl_s",
                    (lambda: _o(x))
                    if x is not _Skip2
                    else (
                        lambda: (_ for _ in ()).throw(
                            RuntimeError("Unexpected attempt to recompute enc.cl_s on a cache hit")
                        )
                    ),
                )

            enc.layernorm_s.forward = elns_fwd
            enc.linear_no_bias_s.forward = elin_fwd
            # Cache the three terms added to the atom pair features (p_lm).
            o_cl = enc.linear_no_bias_cl.forward
            o_cm = enc.linear_no_bias_cm.forward
            o_mlp = enc.small_mlp.forward
            enc.linear_no_bias_cl.forward = lambda x, _o=o_cl: H.cached("enc.p_cl", lambda: _o(x))
            enc.linear_no_bias_cm.forward = lambda x, _o=o_cm: H.cached("enc.p_cm", lambda: _o(x))
            enc.small_mlp.forward = lambda x, _o=o_mlp: H.cached("enc.p_mlp", lambda: _o(x))
        # atom: AdaLN terms, local pair bias and gates of each atom block.
        if "atom" in parts:

            def hook_atom_block(b, pfx):
                apb = b.attention_pair_bias
                for lnname in ("layernorm_a", "layernorm_kv"):
                    ada = getattr(apb, lnname, None)
                    if ada is None:
                        continue

                    def ada_fwd(a, s, _ada=ada, _n=f"{pfx}.{lnname}"):
                        a = _ada.layernorm_a(a)
                        memo = {}

                        def s_norm():
                            if "s" not in memo:
                                memo["s"] = _ada.layernorm_s(s)
                            return memo["s"]

                        g = H.cached(_n + ".sig", lambda: torch.sigmoid(_ada.linear_s(s_norm())))
                        b_ = H.cached(_n + ".lin", lambda: _ada.linear_nobias_s(s_norm()))
                        return g * a + b_

                    ada.forward = ada_fwd
                o_lz = apb.layernorm_z.forward
                o_lnz = apb.linear_nobias_z.forward

                class _SkipZ:
                    pass

                def lz_fwd(z, _o=o_lz, _n=f"{pfx}.locbias"):
                    if H.mode == "hit" and H.cur is not None and _n in H.cur["slots"]:
                        return _SkipZ
                    return _o(z)

                def lnz_fwd(x, _o=o_lnz, _n=f"{pfx}.locbias"):
                    # Cache the bias before upstream's permute.
                    return H.cached(
                        _n,
                        (lambda: _o(x))
                        if x is not _SkipZ
                        else (
                            lambda: (_ for _ in ()).throw(
                                RuntimeError("Unexpected attempt to recompute locbias on a cache hit")
                            )
                        ),
                    )

                apb.layernorm_z.forward = lz_fwd
                apb.linear_nobias_z.forward = lnz_fwd
                # Cache the output gate before upstream's sigmoid.
                o_gl = apb.linear_a_last.forward
                apb.linear_a_last.forward = lambda s, _o=o_gl, _n=f"{pfx}.gate_lin": H.cached(_n, lambda: _o(s))
                ctb = b.conditioned_transition_block
                ada = ctb.adaln

                def cada_fwd(a, s, _ada=ada, _n=f"{pfx}.ctb.adaln"):
                    a = _ada.layernorm_a(a)
                    memo = {}

                    def s_norm():
                        if "s" not in memo:
                            memo["s"] = _ada.layernorm_s(s)
                        return memo["s"]

                    g = H.cached(_n + ".sig", lambda: torch.sigmoid(_ada.linear_s(s_norm())))
                    b_ = H.cached(_n + ".lin", lambda: _ada.linear_nobias_s(s_norm()))
                    return g * a + b_

                ada.forward = cada_fwd
                o_cl = ctb.linear_s.forward
                ctb.linear_s.forward = lambda s, _o=o_cl, _n=f"{pfx}.ctb.gate_lin": H.cached(_n, lambda: _o(s))

            for j, b in enumerate(enc.atom_transformer.diffusion_transformer.blocks):
                hook_atom_block(b, f"atomenc{j}")
            for j, b in enumerate(dec.atom_transformer.diffusion_transformer.blocks):
                hook_atom_block(b, f"atomdec{j}")

        if self.glue:
            import protenix.model.modules.primitives as PR

            # Reuse one static copy of pair_z instead of cloning it per call, since nothing
            # downstream writes to it. Passing inplace_safe=False skips upstream's clone without
            # changing results.
            cond = dm.diffusion_conditioning
            src_cf = inspect.getsource(type(cond).forward)
            ok_src = (
                "pair_z_clone = pair_z.clone()" in src_cf
                and "single_s += self.transition_s1(single_s)" in src_cf
                and "single_s = single_s + self.transition_s1(single_s)" in src_cf
                and src_cf.count("inplace_safe") <= 8
            )
            assert ok_src, (
                "Cannot install the dit_hoist pair_z cache: the source of DiffusionConditioning.forward has changed"
            )
            H.report.setdefault("source_sha", {})["cond_forward"] = hashlib.sha256(src_cf.encode()).hexdigest()[:12]
            o_condf = cond.forward

            def cond_forward(
                t_hat_noise_level,
                relp_feature,
                s_inputs,
                s_trunk,
                z_trunk,
                pair_z=None,
                inplace_safe=False,
                use_conditioning=True,
                _o=o_condf,
            ):
                if (
                    H._glue_on
                    and inplace_safe
                    and pair_z is not None
                    and H.mode != "off"
                    and H.cur is not None
                    and H._g1_ok
                ):
                    pz = H.cached("glue.pair_z_clone", lambda: pair_z.clone().requires_grad_(False))
                    # Raise if the cached pair_z copy was modified in place since it was recorded.
                    # Tensors without a version counter fall back to upstream's clone.
                    try:
                        ver = pz._version
                    except Exception:
                        H._g1_ok = False
                        STATS["glue_clone_unverifiable"] = STATS.get("glue_clone_unverifiable", 0) + 1
                        return _o(
                            t_hat_noise_level=t_hat_noise_level,
                            relp_feature=relp_feature,
                            s_inputs=s_inputs,
                            s_trunk=s_trunk,
                            z_trunk=z_trunk,
                            pair_z=pair_z,
                            inplace_safe=inplace_safe,
                            use_conditioning=use_conditioning,
                        )
                    rec = H._g1_version.get(id(pz))
                    if rec is None:
                        H._g1_version[id(pz)] = ver
                    elif ver != rec:
                        STATS["verify_fail"] += 1
                        raise RuntimeError(
                            "dit_hoist: cannot continue because the cached pair_z tensor was modified in place "
                            f"(version changed from {rec} to {ver}). Run with DIT_HOIST_GLUE=0."
                        )
                    STATS["glue_clone_served"] = STATS.get("glue_clone_served", 0) + 1
                    return _o(
                        t_hat_noise_level=t_hat_noise_level,
                        relp_feature=relp_feature,
                        s_inputs=s_inputs,
                        s_trunk=s_trunk,
                        z_trunk=z_trunk,
                        pair_z=pz,
                        inplace_safe=False,
                        use_conditioning=use_conditioning,
                    )
                return _o(
                    t_hat_noise_level=t_hat_noise_level,
                    relp_feature=relp_feature,
                    s_inputs=s_inputs,
                    s_trunk=s_trunk,
                    z_trunk=z_trunk,
                    pair_z=pair_z,
                    inplace_safe=inplace_safe,
                    use_conditioning=use_conditioning,
                )

            cond.forward = cond_forward
            H.report["glue_G1"] = True
            # Cache the local-attention padding bias, which depends only on shapes, `inf`, dtype and
            # device. Downstream code treats it as read-only.
            src_r2 = inspect.getsource(PR.rearrange_to_dense_trunk)
            h_r2 = hashlib.sha256(src_r2.encode()).hexdigest()[:12]
            H.report.setdefault("source_sha", {})["r2dt"] = h_r2
            assert (
                "concat_split_data = optimized_concat_split(attn_bias, n_queries)" in src_r2
                and "attn_bias[..., n::, :] = -inf" in src_r2
            ), "Cannot install the dit_hoist padding bias cache: the source of rearrange_to_dense_trunk has changed"
            o_r2dt = PR.rearrange_to_dense_trunk

            def r2dt(q, k, v, n_queries, n_keys, attn_bias=None, inf=1e10, _o=o_r2dt):
                if attn_bias is not None or H.mode == "off" or not H._glue_on:
                    return _o(q, k, v, n_queries, n_keys, attn_bias=attn_bias, inf=inf)
                key = (int(q.shape[-2]), len(q.shape), int(n_queries), int(n_keys), float(inf), q.dtype, str(q.device))
                ent = H._padbias.get(key)
                if ent is None:
                    q_t, k_t, v_t, bias_t, q_pad = _o(q, k, v, n_queries, n_keys, attn_bias=None, inf=inf)
                    if len(H._padbias) >= 8:
                        H._padbias.pop(next(iter(H._padbias)))
                    H._padbias[key] = (bias_t, q_pad)
                    STATS["glue_padbias_builds"] = STATS.get("glue_padbias_builds", 0) + 1
                    return q_t, k_t, v_t, bias_t, q_pad
                bias_t, q_pad = ent
                q_t, kv_t, _pi = PR.rearrange_qk_to_dense_trunk(
                    q=q, k=[k, v], dim_q=-2, dim_k=[-2, -2], n_queries=n_queries, n_keys=n_keys, compute_mask=False
                )
                assert _pi["q_pad"] == q_pad
                STATS["glue_padbias_hits"] = STATS.get("glue_padbias_hits", 0) + 1
                if H.mode == "recheck":
                    ref = _o(q, k, v, n_queries, n_keys, attn_bias=None, inf=inf)[3]
                    ok = ref.shape == bias_t.shape and bool(torch.equal(ref, bias_t))
                    STATS["verify_checks"] += 1
                    H.report.setdefault("recheck", []).append(("glue.padbias", H.step, ok))
                    if not ok:
                        STATS["verify_fail"] += 1
                        raise RuntimeError("dit_hoist RECHECK FAILED: glue.padbias")
                return q_t, kv_t[0], kv_t[1], bias_t, q_pad

            PR.rearrange_to_dense_trunk = r2dt
            # _local_attention looks up rearrange_to_dense_trunk at call time, so the patch above takes effect.
            H.report["glue_G2"] = True
        o_dmf = dm.forward

        def dm_forward(*a, **k):
            if H.in_sampler:
                H.step += 1
                STATS["denoiser_calls"] += 1
                x_noisy = k.get("x_noisy", a[0] if a else None)
                sig = (tuple(x_noisy.shape), str(x_noisy.dtype)) if torch.is_tensor(x_noisy) else None
                if H._eager_driving:
                    if sig != H._x_shape:  # New chunk shape, so record again.
                        H._x_shape = sig
                        H.step = 0
                        H._bind_eager(("eager", sig))
                        H.set_mode("record")
                    else:
                        H.set_mode("hit")
            out = o_dmf(*a, **k)
            if H._g1_version and H.cur is not None:
                sl = H.cur["slots"].get("glue.pair_z_clone")
                if sl is not None and sl.buf is not None:
                    rec = H._g1_version.get(id(sl.buf))
                    if rec is not None and sl.buf._version != rec:
                        STATS["verify_fail"] += 1
                        raise RuntimeError(
                            "dit_hoist: cannot continue because the cached pair_z tensor was modified in place "
                            "during the denoiser call. Set DIT_HOIST_GLUE=0."
                        )
            return out

        dm.forward = dm_forward
        self._eager_driving = False
        if wrap_eager_sampler:
            import protenix.model.protenix as PM

            o_sd = PM.Protenix.sample_diffusion

            def sd(model_self, *a, **k):
                STATS["sampler_calls"] += 1
                H.in_sampler = True
                H.step = -1
                H._x_shape = None
                H._eager_driving = sampler is None
                try:
                    return o_sd(model_self, *a, **k)
                finally:
                    H.in_sampler = False
                    H._eager_driving = False
                    if sampler is None:
                        H.set_mode("off")
                        if H.release_on_exit:
                            H.release()

            PM.Protenix.sample_diffusion = sd
        if sampler is not None:
            sampler.biascache = self
        self.installed = True
        self.report["installed"] = True
        self.report["n_tok_blocks"] = len(dm.diffusion_transformer.blocks)
        self.n_token_blocks = len(dm.diffusion_transformer.blocks)
        self.report["n_atom_blocks"] = (
            len(enc.atom_transformer.diffusion_transformer.blocks),
            len(dec.atom_transformer.diffusion_transformer.blocks),
        )
        return self


HOIST = DitHoist()


def install(model, sampler=None, wrap_eager_sampler=True) -> DitHoist:
    return HOIST.install(model, sampler=sampler, wrap_eager_sampler=wrap_eager_sampler)
