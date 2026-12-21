"""Exact diffusion-sampler optimizations for OpenDDE 1.x, installed as monkeypatches.

`dit_hoist` caches step-invariant denoiser tensors at the first denoiser call of a
sample_diffusion() call and reuses them on later steps. `dit_align` pads the rows of the cached
token pair bias to a multiple of 8 so that SDPA does not copy it.
"""

from __future__ import annotations
from opt_core.oom import is_oom
import os, sys, time, json, collections
from typing import Any, Dict, Optional
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _log(*a):
    if os.environ.get("ODDE_ADDON_QUIET", "0") != "1":
        print("[odde_addon]", *a, flush=True)


STATS: Dict[str, Any] = {
    "records": 0,
    "hits": 0,
    "crosschecks": 0,
    "crosscheck_checks": 0,
    "crosscheck_fail": 0,
    "bypass": 0,
    "sampler_calls": 0,
    "denoiser_calls": 0,
    "entries_created": 0,
    "evictions": 0,
    "released": 0,
    "aligned_slots": 0,
    "events": [],
}


class _Slot:
    __slots__ = ("name", "buf", "n_rec")

    def __init__(self, name):
        self.name = name
        self.buf = None
        self.n_rec = 0


class DitHoist:
    PARTS_ALL = ("tok", "cond", "enc", "atom")

    def __init__(self, align: bool = False):
        self.mode = "off"
        self.cur = None
        self.entries = collections.OrderedDict()
        self.installed = False
        self.parts = tuple(p for p in os.environ.get("DIT_HOIST_PARTS", ",".join(self.PARTS_ALL)).split(",") if p)
        self.crosscheck_steps = tuple(
            int(x) for x in os.environ.get("DIT_HOIST_CROSSCHECK", "").split(",") if x.strip()
        )
        self.max_entries = max(1, int(os.environ.get("DIT_HOIST_MAX_ENTRIES", "3")))
        self.align = bool(align)
        self.step = -1
        self._orig = {}
        self.model = None
        self.report = {"parts": self.parts, "crosscheck_steps": self.crosscheck_steps, "align": self.align}

    def _slot(self, name):
        s = self.cur["slots"].get(name)
        if s is None:
            s = _Slot(name)
            self.cur["slots"][name] = s
        return s

    def cached(self, name, producer, active=True, align_last=False):
        if self.mode == "off" or self.cur is None or not active or torch.is_grad_enabled():
            STATS["bypass"] += 1
            return producer()
        slot = self._slot(name)
        if self.mode == "hit":
            if slot.buf is None:
                raise RuntimeError(f"dit_hoist: cached value for {name} was read before it was recorded")
            STATS["hits"] += 1
            return slot.buf
        out = producer()
        if not torch.is_tensor(out):
            STATS["bypass"] += 1
            return out
        if self.mode == "record":
            if (
                slot.buf is None
                or slot.buf.shape != out.shape
                or slot.buf.dtype != out.dtype
                or slot.buf.device != out.device
            ):
                if align_last and self.align and out.dim() >= 2 and out.shape[-1] % 8 != 0 and out.is_contiguous():
                    N = out.shape[-1]
                    pitch = (N + 7) // 8 * 8
                    # Pad with zeros, as SDPA does internally.
                    base = torch.zeros(*out.shape[:-1], pitch, dtype=out.dtype, device=out.device)
                    slot.buf = base[..., :N]
                    STATS["aligned_slots"] += 1
                else:
                    # Keep the strides of `out`, since a different layout can change SDPA results.
                    slot.buf = torch.empty_like(out)
                    if slot.buf.stride() != out.stride():
                        try:
                            slot.buf = torch.empty_strided(out.shape, out.stride(), dtype=out.dtype, device=out.device)
                        except Exception as _e:
                            if is_oom(_e):
                                raise
                            pass
                    if slot.buf.stride() != out.stride():
                        STATS["events"].append(
                            {"stride_mismatch_slot": name, "out": list(out.stride()), "buf": list(slot.buf.stride())}
                        )
            slot.buf.copy_(out)
            slot.n_rec += 1
            STATS["records"] += 1
            return slot.buf
        if self.mode == "cross-check":
            STATS["crosschecks"] += 1
            STATS["crosscheck_checks"] += 1
            if slot.buf is None or not torch.equal(slot.buf, out):
                STATS["crosscheck_fail"] += 1
                raise RuntimeError(
                    f"dit_hoist CROSSCHECK FAIL: {name} at denoiser call {self.step} differs from the recorded buffer"
                )
            return out
        raise AssertionError(self.mode)

    def _bind(self, key):
        ent = self.entries.pop(key, None)
        if ent is None:
            ent = {"slots": {}, "t": time.time()}
            STATS["entries_created"] += 1
        self.entries[key] = ent
        while len(self.entries) > self.max_entries:
            k_old = next(iter(self.entries))
            if k_old == key:
                break
            old = self.entries.pop(k_old)
            for s in old["slots"].values():
                s.buf = None
            old["slots"].clear()
            STATS["evictions"] += 1
        self.cur = ent

    def _release(self, key):
        """Drop an entry and free its buffers, which live for one sampler call only."""
        ent = self.entries.pop(key, None)
        if ent is None:
            return
        for s in ent["slots"].values():
            s.buf = None
        ent["slots"].clear()
        STATS["released"] += 1

    def static_bytes(self):
        n = 0
        for e in self.entries.values():
            for s in e["slots"].values():
                if s.buf is not None:
                    b = s.buf._base if s.buf._base is not None else s.buf
                    n += b.numel() * b.element_size()
        return n

    def install(self, model):
        from opendde.model.modules import transformer as TR, diffusion as DF, primitives as PR
        import opendde.model.opendde as OM

        self.model = model
        dm = model.diffusion_module
        H = self
        assert isinstance(dm, DF.DiffusionModule)
        tok_blocks = list(dm.diffusion_transformer.blocks)
        atom_blocks = [
            ("enc", j, b) for j, b in enumerate(dm.atom_attention_encoder.atom_transformer.diffusion_transformer.blocks)
        ] + [
            ("dec", j, b) for j, b in enumerate(dm.atom_attention_decoder.atom_transformer.diffusion_transformer.blocks)
        ]
        self.report["n_tok_blocks"] = len(tok_blocks)
        self.report["n_atom_blocks"] = len(atom_blocks)

        # Wrap the sampler with a cache entry that lives for one call.
        stock_sd = OM.sample_diffusion
        self._orig["OM.sample_diffusion"] = stock_sd

        def sample_diffusion_hoisted(*args, **kw):
            denoise_net = kw.get("denoise_net", args[0] if args else None)
            if (
                args
                or denoise_net is not dm
                or kw.get("pair_z") is None
                or kw.get("p_lm") is None
                or kw.get("c_l") is None
                or kw.get("pair_z_spec") is not None
                or kw.get("z_trunk") is not None
                or torch.is_grad_enabled()
                or kw.get("atom_window_spec") is not None
                or kw.get("foldcp_attention_bias") is not None
                or kw.get("foldcp_group") is not None
            ):
                if (
                    kw.get("atom_window_spec") is not None
                    or kw.get("foldcp_attention_bias") is not None
                    or kw.get("foldcp_group") is not None
                ):
                    STATS["bypass_foldcp_args"] = STATS.get("bypass_foldcp_args", 0) + 1
                # Unhandled calls, e.g. with grad enabled or Fold-CP arguments, run upstream uncached.
                STATS["bypass"] += 1
                H.mode = "off"
                return stock_sd(*args, **kw)
            ifd = kw["input_feature_dict"]
            s_inputs = kw["s_inputs"]
            N_sample = int(kw.get("N_sample", 1))
            dcs = kw.get("diffusion_chunk_size")
            chunk_n = N_sample if dcs is None else min(N_sample, max(1, int(dcs)))
            key = (
                int(s_inputs.shape[-2]),
                int(ifd["atom_to_token_idx"].shape[-1]),
                tuple(kw["pair_z"].shape),
                tuple(kw["p_lm"].shape),
                str(s_inputs.dtype),
                chunk_n,
                bool(kw.get("inplace_safe", False)),
                bool(kw.get("enable_efficient_fusion", False)),
                kw.get("attn_chunk_size"),
            )
            H._bind(key)
            STATS["sampler_calls"] += 1
            try:
                H.mode = "record"
                H.step = -1
                return stock_sd(**kw)
            finally:
                H._release(key)
                H.mode = "off"
                H.cur = None

        OM.sample_diffusion = sample_diffusion_hoisted

        # Count denoiser calls to choose `record`, `hit` or `cross-check` mode.
        orig_dm_forward = dm.forward
        self._orig["dm.forward"] = orig_dm_forward

        def dm_forward_counted(*a, **k):
            if torch.is_grad_enabled():  # Grad-enabled calls run uncached, without recording or reading cached values.
                return orig_dm_forward(*a, **k)
            if H.mode != "off" and H.step < 10**6:
                H.step += 1
                STATS["denoiser_calls"] += 1
                if H.step == 0:
                    H.mode = "record"
                elif H.step in H.crosscheck_steps:
                    H.mode = "cross-check"
                else:
                    H.mode = "hit"
            elif H.mode != "off":
                STATS["denoiser_calls"] += 1
            return orig_dm_forward(*a, **k)

        dm.forward = dm_forward_counted

        if "tok" in self.parts:
            norm = dm.normalize
            orig_norm = norm.forward
            self._orig["normalize.forward"] = (norm, orig_norm)

            def norm_fwd(x):
                return H.cached("tok.znorm", lambda: orig_norm(x))

            norm.forward = norm_fwd
            dt = dm.diffusion_transformer
            orig_dt = dt.forward
            self._orig["dt.forward"] = (dt, orig_dt)

            def dt_fwd(a, s, z, **k):
                # Cache the pair input z, which is the same at every step.
                z2 = H.cached("tok.zperm", lambda: z)
                return orig_dt(a, s, z2, **k)

            dt.forward = dt_fwd
            for i, blk in enumerate(tok_blocks):
                apb = blk.attention_pair_bias
                orig_sma = apb.standard_multihead_attention
                self._orig[f"tok{i}.sma"] = (apb, orig_sma)

                def make(apb, orig_sma, i):
                    def sma(q, kv, z, extra_attn_bias=None, inplace_safe=False, enable_efficient_fusion=False):
                        if (
                            H.mode == "off"
                            or torch.is_grad_enabled()
                            or apb._foldcp_diffusion_bias_row_chunk_size() > 0
                        ):
                            return orig_sma(
                                q,
                                kv,
                                z,
                                extra_attn_bias=extra_attn_bias,
                                inplace_safe=inplace_safe,
                                enable_efficient_fusion=enable_efficient_fusion,
                            )

                        def producer():
                            # Upstream's bias construction, verbatim (transformer.py
                            # AttentionPairBias.standard_multihead_attention).
                            if enable_efficient_fusion:
                                w = (apb.linear_nobias_z.weight * apb.layernorm_z.weight[None, :])[:, :, None, None]
                                bias = F.conv2d(z, w)
                            else:
                                bias = apb.linear_nobias_z(apb.layernorm_z(z))
                                bias = TR.permute_final_dims(bias, [2, 0, 1])
                            eb = extra_attn_bias
                            if eb is not None:
                                while len(eb.shape) < len(bias.shape) - 1:
                                    eb = eb.unsqueeze(dim=0)
                                if len(eb.shape) == len(bias.shape) - 1:
                                    eb = eb.unsqueeze(dim=-3)
                                bias = bias + eb.to(dtype=bias.dtype, device=bias.device)
                            return apb._align_bias_to_query(bias, q, n_pair_dims=2)

                        bias = H.cached(f"tok.bias.{i}", producer, align_last=True)
                        return apb.attention(q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=inplace_safe)

                    return sma

                apb.standard_multihead_attention = make(apb, orig_sma, i)

        if "cond" in self.parts:
            dc = dm.diffusion_conditioning
            orig_lns = dc.linear_no_bias_s.forward
            self._orig["cond.lin_s"] = (dc.linear_no_bias_s, orig_lns)
            orig_ln = dc.layernorm_s.forward
            self._orig["cond.ln_s"] = (dc.layernorm_s, orig_ln)
            dc.layernorm_s.forward = lambda x: H.cached("cond.ln_s", lambda: orig_ln(x))
            dc.linear_no_bias_s.forward = lambda x: H.cached("cond.s", lambda: orig_lns(x))

        if "enc" in self.parts:
            enc = dm.atom_attention_encoder
            orig_els = enc.linear_no_bias_s.forward
            orig_eln = enc.layernorm_s.forward
            self._orig["enc.lin_s"] = (enc.linear_no_bias_s, orig_els)
            self._orig["enc.ln_s"] = (enc.layernorm_s, orig_eln)
            enc.layernorm_s.forward = lambda x: H.cached("enc.ln_s", lambda: orig_eln(x))
            enc.linear_no_bias_s.forward = lambda x: H.cached("enc.cl_s", lambda: orig_els(x))
            orig_mlp = enc._add_atom_single_context_and_mlp
            self._orig["enc.mlp"] = (enc, orig_mlp)

            def mlp(p_lm, c_l_q, c_l_k, inplace_safe=False):
                # Upstream writes into `p_lm`. A hit returns the recorded result and leaves `p_lm` untouched.
                return H.cached("enc.p_lm", lambda: orig_mlp(p_lm, c_l_q, c_l_k, inplace_safe=inplace_safe))

            enc._add_atom_single_context_and_mlp = mlp

        if "atom" in self.parts:
            for where, j, blk in atom_blocks:
                apb = blk.attention_pair_bias
                ctb = blk.conditioned_transition_block
                tag = f"atom.{where}{j}"
                for nm, aln in (("ln_a", apb.layernorm_a),) + (
                    (("ln_kv", apb.layernorm_kv),)
                    if getattr(apb, "cross_attention_mode", False) and hasattr(apb, "layernorm_kv")
                    else ()
                ):
                    if not isinstance(aln, PR.AdaptiveLayerNorm):
                        continue
                    o_ls, o_lns, o_lnS = aln.linear_s.forward, aln.linear_nobias_s.forward, aln.layernorm_s.forward
                    self._orig[f"{tag}.{nm}"] = (aln, o_ls, o_lns, o_lnS)

                    def mk(aln, o_ls, o_lns, o_lnS, key):
                        aln.layernorm_s.forward = lambda s: H.cached(key + ".lns", lambda: o_lnS(s))
                        aln.linear_s.forward = lambda s: H.cached(key + ".lin_s", lambda: o_ls(s))
                        aln.linear_nobias_s.forward = lambda s: H.cached(key + ".lin_nb_s", lambda: o_lns(s))

                    mk(aln, o_ls, o_lns, o_lnS, f"{tag}.{nm}")
                # For the output gate sigmoid(linear_a_last(s)), cache only the linear output,
                # keeping upstream's op order.
                if getattr(apb, "has_s", False):
                    o = apb.linear_a_last.forward
                    self._orig[f"{tag}.gate"] = (apb.linear_a_last, o)
                    apb.linear_a_last.forward = (lambda o, key: (lambda s: H.cached(key, lambda: o(s))))(
                        o, f"{tag}.gate"
                    )
                o_lz, o_lnz = apb.linear_nobias_z.forward, apb.layernorm_z.forward
                self._orig[f"{tag}.z"] = (apb, o_lz, o_lnz)
                apb.layernorm_z.forward = (lambda o, key: (lambda p: H.cached(key, lambda: o(p))))(o_lnz, f"{tag}.lnz")
                apb.linear_nobias_z.forward = (lambda o, key: (lambda p: H.cached(key, lambda: o(p))))(
                    o_lz, f"{tag}.linz"
                )
                # Transition block: AdaLN affine and gate.
                aln = ctb.adaln
                o_ls, o_lns, o_lnS = aln.linear_s.forward, aln.linear_nobias_s.forward, aln.layernorm_s.forward
                self._orig[f"{tag}.ctb.adaln"] = (aln, o_ls, o_lns, o_lnS)
                aln.layernorm_s.forward = (lambda o, key: (lambda s: H.cached(key, lambda: o(s))))(
                    o_lnS, f"{tag}.ctb.lns"
                )
                aln.linear_s.forward = (lambda o, key: (lambda s: H.cached(key, lambda: o(s))))(
                    o_ls, f"{tag}.ctb.lin_s"
                )
                aln.linear_nobias_s.forward = (lambda o, key: (lambda s: H.cached(key, lambda: o(s))))(
                    o_lns, f"{tag}.ctb.lin_nb_s"
                )
                o = ctb.linear_s.forward
                self._orig[f"{tag}.ctb.gate"] = (ctb.linear_s, o)
                ctb.linear_s.forward = (lambda o, key: (lambda s: H.cached(key, lambda: o(s))))(o, f"{tag}.ctb.gate")
        self.installed = True
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log("dit_hoist installed:", json.dumps(self.report))
        return self.report

    def remove(self):
        if not self.installed:
            return
        import opendde.model.opendde as OM

        dm = self.model.diffusion_module
        OM.sample_diffusion = self._orig.pop("OM.sample_diffusion")
        dm.forward = self._orig.pop("dm.forward")
        # Restore the original methods.
        for k, v in list(self._orig.items()):
            if k == "normalize.forward":
                v[0].forward = v[1]
            elif k == "dt.forward":
                v[0].forward = v[1]
            elif k.endswith(".sma"):
                v[0].standard_multihead_attention = v[1]
            elif k in ("cond.lin_s", "cond.ln_s", "enc.lin_s", "enc.ln_s"):
                v[0].forward = v[1]
            elif k == "enc.mlp":
                v[0]._add_atom_single_context_and_mlp = v[1]
            elif k.endswith(".ln_a") or k.endswith(".ln_kv") or k.endswith(".ctb.adaln"):
                aln, o_ls, o_lns, o_lnS = v
                aln.linear_s.forward = o_ls
                aln.linear_nobias_s.forward = o_lns
                aln.layernorm_s.forward = o_lnS
            elif k.endswith(".gate") or k.endswith(".ctb.gate"):
                v[0].forward = v[1]
            elif k.endswith(".z"):
                apb, o_lz, o_lnz = v
                apb.linear_nobias_z.forward = o_lz
                apb.layernorm_z.forward = o_lnz
            self._orig.pop(k, None)
        for e in self.entries.values():
            for s in e["slots"].values():
                s.buf = None
        self.entries.clear()
        self.cur = None
        self.mode = "off"
        self.installed = False
        _log("dit_hoist removed")


_ACTIVE: Dict[str, Any] = {}


def install(model, levers, ckpt_path=None):
    """Install the named optimizations (`dit_hoist`, `dit_align`) and return info for each."""
    info = {}
    levers = list(levers)
    if "dit_align" in levers and "dit_hoist" not in levers:
        levers.insert(0, "dit_hoist")  # `dit_align` changes the hoisted buffers, so it needs `dit_hoist`.
    if "dit_hoist" in levers:
        H = DitHoist(align=("dit_align" in levers))
        info["dit_hoist"] = H.install(model)
        _ACTIVE["dit_hoist"] = H
        info["dit_align"] = H.align
    return info


def remove(model):
    if "dit_hoist" in _ACTIVE:
        _ACTIVE.pop("dit_hoist").remove()


def stats():
    out = dict(STATS)
    out["events"] = out["events"][-20:]
    H = _ACTIVE.get("dit_hoist")
    if H is not None:
        out["static_bytes"] = H.static_bytes()
        out["n_entries"] = len(H.entries)
        out["slots_per_entry"] = [len(e["slots"]) for e in H.entries.values()]
    return out
