"""Cache step-invariant pair tensors across one OpenFold3 diffusion rollout.

The conditioning zij and each transformer block's pair bias do not depend on t or the noisy
coordinates, so they are computed once per rollout and reused. Biases are stored head-major with
rows padded to multiples of 8.
"""

import os, sys, weakref
import torch

from opt_core import of3_users_code

ENABLED = os.environ.get("OF3T_PAIRCACHE") == "1"
# Cache size cap in GB, not applied to CUDA-graph static buffers. Tensors that would exceed it are
# recomputed every step.
MAX_GB = 4.0
STATS = {
    "rollouts": 0,
    "outside_calls": 0,
    "zij_fills": 0,
    "zij_hits": 0,
    "bias_fills": 0,
    "bias_hits": 0,
    "bytes": 0,
    "cap_skips": 0,
    "static_refresh": 0,
}


def fallbacks():
    """Return nonzero counts of calls that used the upstream computation."""
    c = {
        "paircache:cap": STATS.get("cap_skips", 0),
        "paircache:outside_rollout": STATS.get("outside_calls", 0),
        "paircache:shape_mismatch": STATS.get("shape_mismatch_calls", 0),
    }
    return {k: v for k, v in c.items() if v}


def _census(d):
    return ",".join(f"{k}={v}" for k, v in sorted(d.items())) if d else "none"


_SEEN = set()


def _log(msg, once_key=None):
    if once_key is not None:
        if once_key in _SEEN:
            return
        _SEEN.add(once_key)
    sys.stderr.write(f"[of3t_paircache] {msg}\n")
    sys.stderr.flush()


def _ceil8(n):
    return (int(n) + 7) // 8 * 8


def _head_major(pb):
    """Copy pb [*, H, N, N] into a head-major buffer, rows padded to multiples of 8."""
    n = int(pb.shape[-1])
    buf = torch.empty(tuple(pb.shape[:-1]) + (_ceil8(n),), dtype=pb.dtype, device=pb.device)
    out = buf[..., :n]
    out.copy_(pb)
    return out


def _head_major_bytes(pb):
    return pb.numel() // int(pb.shape[-1]) * _ceil8(pb.shape[-1]) * pb.element_size()


class _Rollout:
    """Pair cache for one rollout, scoped to a SampleDiffusion call.

    Tensor identity alone cannot tell rollouts apart, since a new zij_trunk may reuse a freed one's
    id and memory.
    """

    __slots__ = ("key", "ref", "zij", "bias", "step", "nbytes", "static", "epoch")

    def __init__(self, key, ref=None, epoch=-1):
        self.key = key
        self.ref = ref
        self.zij = None
        self.bias = {}
        self.step = 0
        self.nbytes = 0
        self.static = False
        self.epoch = epoch

    def matches(self, key, zij_trunk, epoch):
        return self.epoch == epoch and self.key == key and self.ref is not None and self.ref() is zij_trunk


_CUR = {"r": None}
_STATIC = {}
_EPOCH = {"n": 0, "depth": 0, "static_done": -1}


def _key_of(zij_trunk, batch):
    try:
        ver = zij_trunk._version if not zij_trunk.is_inference() else -1
    except Exception:
        ver = -1
    return (
        zij_trunk.data_ptr(),
        tuple(zij_trunk.shape),
        zij_trunk.dtype,
        str(zij_trunk.device),
        ver,
        int(batch["token_mask"].shape[-1]),
    )


def _enter_rollout():
    """Enter a rollout call. Nested calls count as one rollout."""
    if _EPOCH["depth"] == 0:
        _EPOCH["n"] += 1
        STATS["rollouts"] += 1
        r = _CUR["r"]
        if r is not None and not r.static:
            _CUR["r"] = None
    _EPOCH["depth"] += 1


def _exit_rollout():
    _EPOCH["depth"] -= 1
    if _EPOCH["depth"] == 0:
        r = _CUR["r"]
        if r is not None and not r.static:
            _CUR["r"] = None


def release():
    """Drop all cached pair tensors and return the bytes freed."""
    nb = sum(int(getattr(r, "nbytes", 0) or 0) for r in _STATIC.values())
    _STATIC.clear()
    r = _CUR["r"]
    if r is not None and not getattr(r, "static", False):
        nb += int(getattr(r, "nbytes", 0) or 0)
    _CUR["r"] = None
    _EPOCH["static_done"] = -1
    STATS["releases"] = STATS.get("releases", 0) + 1
    return nb


def _inside():
    return _EPOCH["depth"] > 0 and not of3_users_code.steered()


def install():
    if not ENABLED:
        return
    from openfold3.core.model.layers.diffusion_conditioning import DiffusionConditioning
    from openfold3.core.model.layers.attention_pair_bias import AttentionPairBias
    from openfold3.core.model.layers.diffusion_transformer import DiffusionTransformer

    # Scope the cache to rollout calls, since zij_trunk differs between seeds.
    from openfold3.core.model.structure.diffusion_module import SampleDiffusion

    def _wrap_boundary(cls, name):
        fn = getattr(cls, name, None)
        if fn is None or getattr(fn, "_of3t_boundary", False) or not of3_users_code.own(fn, set()):
            return False

        def bounded(self, *a, **kw):
            _enter_rollout()
            try:
                return fn(self, *a, **kw)
            finally:
                _exit_rollout()

        bounded._of3t_boundary = True
        bounded.__wrapped__ = fn
        bounded.__name__ = name
        setattr(cls, name, bounded)
        return True

    nb = [n for n in ("forward", "_sample_rollout") if _wrap_boundary(SampleDiffusion, n)]
    try:
        from openfold3.projects.of3_all_atom.model import OpenFold3 as _OF3

        _orig_model_forward = _OF3.forward

        def _late_wrap(self, batch):
            # Rewrap here, after other hooks have rebound the SampleDiffusion methods.
            if not getattr(_OF3, "_of3t_boundaries_done", False):
                got = [n for n in ("forward", "_sample_rollout") if _wrap_boundary(SampleDiffusion, n)]
                _OF3._of3t_boundaries_done = True
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log(f"rollout boundaries wrapped at first model call: {got}")
            return _orig_model_forward(self, batch)

        _OF3.forward = _late_wrap
    except Exception as e:
        _log(f"failed to wrap rollout boundaries at first model call: {e}")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"rollout call boundaries installed at import: {nb}")

    _orig_embed = DiffusionConditioning._embed_trunk_inputs
    _orig_forward = DiffusionConditioning.forward

    def forward(self, batch, t, si_input, si_trunk, zij_trunk, use_conditioning, chunk_size=None):
        if not use_conditioning or torch.is_grad_enabled():
            return _orig_forward(
                self,
                batch=batch,
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
            )
        if not _inside():  # Outside a rollout call, run upstream to avoid a stale cache.
            STATS["outside_calls"] = STATS.get("outside_calls", 0) + 1
            return _orig_forward(
                self,
                batch=batch,
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
            )
        key = _key_of(zij_trunk, batch)
        r = _CUR["r"]
        if r is None or not r.matches(key, zij_trunk, _EPOCH["n"]):
            _CUR["r"] = r = _Rollout(key, weakref.ref(zij_trunk), _EPOCH["n"])
        r.step += 1
        if r.zij is None:
            si, zij = _orig_forward(
                self,
                batch=batch,
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
            )
            nb = zij.numel() * zij.element_size()
            if (r.nbytes + nb) / 2**30 <= MAX_GB:
                r.zij = zij
                r.nbytes += nb
                STATS["zij_fills"] += 1
                STATS["bytes"] = max(STATS["bytes"], r.nbytes)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log(
                        f"rollout cache: zij {tuple(zij.shape)} {zij.dtype} = {nb / 2**20:.0f} MiB (N_token={key[-1]})",
                        once_key=("zij", key[1], key[-1]),
                    )
            else:
                STATS["cap_skips"] += 1
                _log(f"zij not cached: cap {MAX_GB} GB reached", once_key="capz")
            return si, zij
        # Cache hit: reuse zij and run only upstream's code path for si.
        STATS["zij_hits"] += 1
        si = _si_conditioning(self, batch, t, si_input, si_trunk, r.zij, chunk_size)
        return si, r.zij

    DiffusionConditioning.forward = forward

    def _si_conditioning(self, batch, t, si_input, si_trunk, zij, chunk_size):
        """Compute si given a cached zij with transition_z already applied.

        This computes the single embedding exactly as _embed_trunk_inputs computes it (same ops,
        same order), then runs _forward or _chunk_forward with transition_z emptied.
        """
        si = torch.cat([si_trunk, si_input], dim=-1)
        si = self.linear_s(self.layer_norm_s(si))
        n = 0.25 * torch.log(t / self.sigma_data)
        n = self.fourier_emb(n.unsqueeze(-1))
        si = si + self.linear_n(self.layer_norm_n(n)).unsqueeze(-2)
        token_mask = batch["token_mask"]
        # Shadow transition_z so upstream's _forward and _chunk_forward leave zij unchanged.
        self.__dict__["transition_z"] = ()
        try:
            if chunk_size is not None:
                si, _ = self._chunk_forward(si=si, zij=zij, token_mask=token_mask, chunk_size=chunk_size)
            else:
                si, _ = self._forward(si=si, zij=zij, token_mask=token_mask)
        finally:
            del self.__dict__["transition_z"]
        return si

    _orig_prep = AttentionPairBias._prep_bias

    def _prep_bias(self, a, z, mask):
        r = _CUR["r"] if _inside() else None
        if r is None or r.zij is None or z is not r.zij or torch.is_grad_enabled():
            return _orig_prep(self, a=a, z=z, mask=mask)
        bid = id(self)
        ent = r.bias.get(bid)
        if ent is None:
            biases = _orig_prep(self, a=a, z=z, mask=mask)
            pb = biases[1]
            nb = _head_major_bytes(pb)
            if (r.nbytes + nb) / 2**30 <= MAX_GB:
                ent = _head_major(pb)
                r.bias[bid] = ent
                r.nbytes += nb
                STATS["bias_fills"] += 1
                STATS["bytes"] = max(STATS["bytes"], r.nbytes)
                if len(r.bias) == 1:
                    _log(
                        f"rollout cache: per-block pair bias {tuple(pb.shape)} {pb.dtype} head-major = "
                        f"{nb / 2**20:.0f} MiB x n_blocks",
                        once_key=("pb", tuple(pb.shape)),
                    )
                return [biases[0], ent]
            STATS["cap_skips"] += 1
            _log(
                f"pair bias not cached for some blocks: cap {MAX_GB} GB reached (total would be "
                f"{(r.nbytes + nb) / 2**30:.2f} GB)",
                once_key="capb",
            )
            return biases
        STATS["bias_hits"] += 1
        # Recompute the mask bias exactly as upstream does, since it is cheap.
        if mask is None:
            mask = a.new_ones(a.shape[:-1])
        batch_dims = a.shape[:-2]
        mask = mask.expand((*batch_dims, -1))
        mask_bias = (self.inf * (mask - 1))[..., None, None, :]
        return [mask_bias, ent]

    AttentionPairBias._prep_bias = _prep_bias

    # openfold3 0.5.0+: cache the shared layer_norm_z(z) and each block's pair bias.
    try:
        from openfold3.core.model.layers.attention_pair_bias import DiffusionAttentionPairBias as _DAPB
    except Exception:
        _DAPB = None
    if _DAPB is not None and hasattr(DiffusionTransformer, "forward") and hasattr(DiffusionTransformer, "__init__"):
        _orig_dt_forward = DiffusionTransformer.forward

        def dt_forward(self, a, s, z, *args, **kw):
            r = _CUR["r"] if _inside() else None
            ln = getattr(self, "layer_norm_z", None)
            if r is None or r.zij is None or z is not r.zij or ln is None or torch.is_grad_enabled():
                return _orig_dt_forward(self, a, s, z, *args, **kw)
            ent = r.bias.get(("lnz", id(self)))
            if ent is None:
                zn = ln(z)
                nb = zn.numel() * zn.element_size()
                if (r.nbytes + nb) / 2**30 <= MAX_GB:
                    r.bias[("lnz", id(self))] = zn
                    r.nbytes += nb
                    STATS["bias_fills"] += 1
                    STATS["bytes"] = max(STATS["bytes"], r.nbytes)
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _log(
                            f"rollout cache (0.5.x): shared DiT layer_norm_z(z) {tuple(zn.shape)} "
                            f"= {nb / 2**20:.0f} MiB",
                            once_key=("lnz", tuple(zn.shape)),
                        )
                else:
                    STATS["cap_skips"] += 1
                    return _orig_dt_forward(self, a, s, z, *args, **kw)
                ent = zn
            else:
                STATS["bias_hits"] += 1
            self.__dict__["layer_norm_z"] = (lambda _zn: (lambda _z: _zn))(ent)
            try:
                return _orig_dt_forward(self, a, s, z, *args, **kw)
            finally:
                del self.__dict__["layer_norm_z"]

        DiffusionTransformer.forward = dt_forward

        _orig_dprep = _DAPB._prep_bias

        def _dprep_bias(self, a, z, mask):
            r = _CUR["r"] if _inside() else None
            if (
                r is None
                or torch.is_grad_enabled()
                or not any((k[0] == "lnz" and v is z) for k, v in r.bias.items() if isinstance(k, tuple))
            ):
                return _orig_dprep(self, a=a, z=z, mask=mask)
            bid = ("dapb", id(self))
            ent = r.bias.get(bid)
            if ent is None:
                biases = _orig_dprep(self, a=a, z=z, mask=mask)
                pb = biases[1]
                nb = _head_major_bytes(pb)
                if (r.nbytes + nb) / 2**30 <= MAX_GB:
                    ent = _head_major(pb)
                    r.bias[bid] = ent
                    r.nbytes += nb
                    STATS["bias_fills"] += 1
                    STATS["bytes"] = max(STATS["bytes"], r.nbytes)
                    return [biases[0], ent]
                STATS["cap_skips"] += 1
                return biases
            STATS["bias_hits"] += 1
            if mask is None:
                mask = a.new_ones(a.shape[:-1])
            mask = mask.expand((*a.shape[:-2], -1))
            mask_bias = (self.inf * (mask - 1))[..., None, None, :]
            return [mask_bias, ent]

        _DAPB._prep_bias = _dprep_bias
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                "openfold3 0.5.x diffusion-transformer classes detected: shared layer_norm_z + "
                "DiffusionAttentionPairBias caching enabled"
            )

    if _DAPB is None:
        _orig_dprep = None
    # CUDA graphs: refresh static buffers in place at the start of each rollout.
    if os.environ.get("OF3_CUDA_GRAPHS") == "1":
        try:
            import of3_graphs as G
        except Exception as e:
            _log(
                f"OF3_CUDA_GRAPHS=1 but of3_graphs could not be imported ({e}). The pair cache "
                "will run in eager mode only."
            )
            G = None
        if G is not None and hasattr(G, "GraphedStep"):
            _orig_call = G.GraphedStep.__call__

            def _refresh_static(step_obj, batch, t, si_input, si_trunk, zij_trunk, kw):
                """Recompute this rollout's pair tensors into static graph buffers."""
                dm = step_obj.module
                dc = dm.diffusion_conditioning
                dt_ = dm.diffusion_transformer
                skey = (
                    tuple(zij_trunk.shape),
                    zij_trunk.dtype,
                    str(zij_trunk.device),
                    int(batch["token_mask"].shape[-1]),
                )
                r = _STATIC.get(skey)
                with torch.no_grad():
                    _CUR["r"] = None
                    si_ref, zij_new = _orig_forward(
                        dc,
                        batch=batch,
                        t=t,
                        si_input=si_input,
                        si_trunk=si_trunk,
                        zij_trunk=zij_trunk,
                        use_conditioning=kw.get("use_conditioning", True),
                        chunk_size=kw.get("chunk_size"),
                    )
                    if r is None:
                        # Keep static buffers for only one shape.
                        _STATIC.clear()
                        r = _Rollout(("static",) + skey)
                        r.static = True
                        r.zij = zij_new.clone()
                        r.nbytes = r.zij.numel() * r.zij.element_size()
                        _STATIC[skey] = r
                        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                            _log(
                                f"static pair buffers for graphs: zij {tuple(r.zij.shape)} allocated",
                                once_key=("szij", skey),
                            )
                    else:
                        r.zij.copy_(zij_new)
                    STATS["static_refresh"] += 1
                    token_mask = batch["token_mask"]
                    ln_shared = getattr(dt_, "layer_norm_z", None) if _DAPB is not None else None
                    zsrc = r.zij
                    if ln_shared is not None:
                        zn = ln_shared(r.zij)
                        k = ("lnz", id(dt_))
                        ent = r.bias.get(k)
                        if ent is None:
                            r.bias[k] = zn.clone()
                            r.nbytes += zn.numel() * zn.element_size()
                        else:
                            ent.copy_(zn)
                        zsrc = r.bias[k]
                    for blk in dt_.blocks:
                        apb = blk.attention_pair_bias
                        if _DAPB is not None and isinstance(apb, _DAPB):
                            pb = _orig_dprep(apb, a=si_ref, z=zsrc, mask=token_mask)[1]
                            key_ = ("dapb", id(apb))
                        else:
                            pb = _orig_prep(apb, a=si_ref, z=r.zij, mask=token_mask)[1]
                            key_ = id(apb)
                        ent = r.bias.get(key_)
                        if ent is None:
                            ent = _head_major(pb)
                            r.bias[key_] = ent
                            r.nbytes += _head_major_bytes(pb)
                        else:
                            ent.copy_(pb)
                    STATS["bytes"] = max(STATS["bytes"], r.nbytes)
                _CUR["r"] = r
                r.step = 0
                return r

            def __call__(self, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, **kw):
                if not _inside():
                    # Buffers may be stale outside a rollout, so refresh every step.
                    STATS["outside_calls"] = STATS.get("outside_calls", 0) + 1
                    _log(
                        "WARNING: graphed diffusion step called outside a rollout boundary. Refreshing static pair "
                        "buffers at every step, which is slow. Results are still correct.",
                        once_key="outside",
                    )
                    _refresh_static(self, batch, t, si_input, si_trunk, zij_trunk, kw)
                elif (
                    _EPOCH["static_done"] != _EPOCH["n"]
                    or _CUR["r"] is None
                    or not _CUR["r"].static
                    or (_CUR["r"].ref is not None and _CUR["r"].ref() is not zij_trunk)
                ):
                    r = _refresh_static(self, batch, t, si_input, si_trunk, zij_trunk, kw)
                    r.ref = weakref.ref(zij_trunk)
                    r.epoch = _EPOCH["n"]
                    _EPOCH["static_done"] = _EPOCH["n"]
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _log(
                            f"graphs mode: static pair buffers refreshed at rollout epoch {_EPOCH['n']} "
                            f"({r.nbytes / 2**30:.2f} GB)",
                            once_key="gmode",
                        )
                _CUR["r"].step += 1
                return _orig_call(self, batch, xl_noisy, t, si_input, si_trunk, zij_trunk, **kw)

            G.GraphedStep.__call__ = __call__

            def forward_static(self, batch, t, si_input, si_trunk, zij_trunk, use_conditioning, chunk_size=None):
                r = _CUR["r"]
                if r is None or not r.static or not _inside() or not use_conditioning or torch.is_grad_enabled():
                    return _orig_forward(
                        self,
                        batch=batch,
                        t=t,
                        si_input=si_input,
                        si_trunk=si_trunk,
                        zij_trunk=zij_trunk,
                        use_conditioning=use_conditioning,
                        chunk_size=chunk_size,
                    )
                STATS["zij_hits"] += 1
                return _si_conditioning(self, batch, t, si_input, si_trunk, r.zij, chunk_size), r.zij

            DiffusionConditioning.forward = forward_static
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    "CUDA-graph cooperation enabled (static pair buffers refreshed per rollout before capture/replay)"
                    + ("; 0.5.x shared-LN path active" if _DAPB is not None else "")
                )

    import atexit

    def _report():
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(f"stats {STATS}  (peak cache {STATS['bytes'] / 2**30:.2f} GB)")
        if fallbacks() or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log("fallbacks=" + _census(fallbacks()))

    atexit.register(_report)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(f"installed (scope=full, cap={MAX_GB} GB)")
