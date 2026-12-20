# Optimizations for the BoltzGen diffusion sampler in `fast` mode.
#
# They apply only to sampler denoiser calls with a batch-1 trunk and one sigma for the whole batch,
# where the conditioning is the same for every sample. The patched DiffusionTransformer layers
# restate upstream's code. Results are close to upstream's, not bit-identical.
import atexit, json, os, sys, threading
import torch
import torch.nn.functional as F
from torch import sigmoid
from opt_core import report as core_report
from opt_core.attn.sdpa_bias import Refused as SdpaRefused, sdpa_bias
from opt_core.attn.size_gate import SizeGate
from opt_core.capture.hoist import RowDedup
from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom
from boltzgen_opt import print_if_shown as print

TAG = "fl_levers"
ATTN_STRATEGY = "F5.flash_attn_dense"
ATTN_BACKEND = os.environ.get("FL_ATTN_BACKEND") or "efficient"  # SDPA backend for `attn_bf16`.
DIT_STRATEGY = "LOCAL.dit_fused_kernels"
DIT_KERNEL = "dtk_kernels"  # Fused kernel module from opt_core.
DIT_MAX_WIDTH = 8192  # Inputs with more channels than this skip the fused kernels.
STATS = {
    "dedup_enabled": False,
    "dedup_sites": None,
    "sampling_calls": 0,
    "max_rows": 0,
    "graph_integration": False,
    "context_by": {"sampling": 0, "training_path": 0, "trunk_batch_gt1": 0, "small_refold": 0, "sigma_per_row": 0},
    "sigma_by": {"float": 0, "scalar": 0, "expanded": 0, "graph_static": 0},
    "inline_by": {"not_sampling": 0, "rows_real": 0},
    "attn_enabled": False,
    "attn_site": None,
    "attn_calls": 0,
    "attn_windowed_calls": 0,
    "attn_eligible": 0,
    "attn_backend": ATTN_BACKEND,
    "attn_event": None,
    "passthrough_by": {"not_sampling": 0, "no_float_mask": 0, "other": 0, "reentrant": 0},
    "attn_disabled_reason": None,
    "dit_enabled": False,
    "dit_active": False,
    "dit_site": None,
    "dit_layers_served": 0,
    "dit_eligible": 0,
    "dit_kernel_file": None,
    "dit_wcat_bytes": 0,
    "dit_passthrough_by": {
        "not_sampling": 0,
        "rows_real": 0,
        "to_keys": 0,
        "dtype": 0,
        "layout": 0,
        "width": 0,
        "device": 0,
    },
    "dit_disabled_reason": None,
    "gate_problems": [],
}
_INSTALLED = False
_CTX = threading.local()  # Per-thread sampler state: `sampling`, `rows`, `graph_sigma`, `in_core`.
SITE_NAMES = ("cond", "adaln", "layer_gate", "transition_gate", "attn_mask")
MASK_SITES = ("attn_mask",)
SITES = {}
ATTN_GATE = None
DIT_GATE = None
K = None
T = None  # boltzgen.model.modules.transformers, set by install().
MASK_ALIGN = 16  # Bias row alignment in elements, so the memory-efficient SDPA kernel needs no padding copy.


def _log(msg):
    print(f"[{TAG}] {msg}", file=sys.stderr, flush=True)


def _require(cls, attr, where):
    if not hasattr(cls, attr):
        raise AttributeError(f"{TAG}: {where} has no attribute {attr!r}. Version or shape mismatch, cannot patch.")


def _sampling() -> bool:
    return getattr(_CTX, "sampling", False)


def _dedupable(s) -> bool:
    """Return True if `s` is a stride-0 broadcast inside the sampler context."""
    if not _sampling():
        STATS["inline_by"]["not_sampling"] += 1
        return False
    if s.dim() < 2 or s.shape[0] < 2 or s.stride(0) != 0:
        STATS["inline_by"]["rows_real"] += 1
        return False
    return True


def _apply(site, fn, x, dim=0):
    """Run `fn` on one row of `x` and broadcast the result, assuming all rows are equal."""
    return SITES[site].apply(fn, x, dim, trusted=True)


def _sigma_class(sigma):
    """Return the kind of sigma, or None if it may vary across the batch.

    Does not read device values, so it works during CUDA graph capture.
    """
    if isinstance(sigma, (float, int)) and not isinstance(sigma, bool):
        return "float"
    if torch.is_tensor(sigma):
        if sigma.numel() == 1:
            return "scalar"
        if sigma.dim() == 1 and sigma.stride(0) == 0:
            return "expanded"
        if sigma is getattr(_CTX, "graph_sigma", None):
            return "graph_static"
    return None


def _pnf_wrapper(_stock_pnf):
    def preconditioned_network_forward(self, noised_atom_coords, sigma, network_condition_kwargs, training=True):
        nck = network_condition_kwargs
        st = nck.get("s_trunk") if isinstance(nck, dict) else None
        sig = None
        if training or self.training:
            reason = "training_path"
        elif not (torch.is_tensor(st) and st.shape[0] == 1):
            reason = "trunk_batch_gt1"
        elif (
            os.environ.get("BOLTZGEN_PIPELINE_STEP") in ("folding", "design_folding")
            and st.shape[1] <= 384
            and nck.get("multiplicity", 1) <= 5
        ):
            reason = "small_refold"  # Refolding runs without CUDA graphs, so upstream is faster on small inputs.
        else:
            sig = _sigma_class(sigma)
            reason = "sampling" if sig is not None else "sigma_per_row"
        STATS["context_by"][reason] += 1
        if STATS["dit_active"] and sig == "graph_static" and torch.cuda.get_allocator_backend() == "cudaMallocAsync":
            STATS["dit_active"] = False  # Triton rejects cudaMallocAsync memory inside a CUDA graph.
            _log(
                "WARNING: the fused kernels don't work with PyTorch's cudaMallocAsync allocator, so this "
                "run is slower. To avoid this, remove backend:cudaMallocAsync from "
                "PYTORCH_CUDA_ALLOC_CONF or PYTORCH_ALLOC_CONF."
            )
        prev, prev_rows = getattr(_CTX, "sampling", False), getattr(_CTX, "rows", None)
        _CTX.sampling = reason == "sampling"
        in_step = "BOLTZGEN_PIPELINE_STEP" in os.environ or "".join(sys.argv[:1]).endswith("resources/main.py")
        _CTX.float32 = (
            in_step
            and nck["diffusion_conditioning"]["token_trans_bias"].itemsize > 2
            and torch.get_float32_matmul_precision() == "highest"
        )
        if _CTX.sampling:
            STATS["sampling_calls"] += 1
            STATS["sigma_by"][sig] += 1
            _CTX.rows = int(nck.get("multiplicity", 1) or 1)  # Number of samples in this call.
        try:
            out = _stock_pnf(self, noised_atom_coords, sigma, network_condition_kwargs, training=training)
            if _CTX.sampling:  # Count only finished calls, or gate() would fail after an interrupted first one.
                STATS["max_rows"] = max(STATS["max_rows"], _CTX.rows)
            return out
        finally:
            _CTX.sampling, _CTX.rows = prev, prev_rows

    preconditioned_network_forward._fl_levers = True
    return preconditioned_network_forward


def _graph_body_marked(_body):
    """Mark the graph's static sigma buffer as batch-uniform while the step body runs."""

    def body(self):
        prev = getattr(_CTX, "graph_sigma", None)
        _CTX.graph_sigma = self.static.get("sigma") if isinstance(getattr(self, "static", None), dict) else None
        try:
            return _body(self)
        finally:
            _CTX.graph_sigma = prev

    body._fl_levers = True
    return body


def _sc_wrapper(_stock_sc):
    def single_conditioning_forward(self, times, s_trunk, s_inputs):
        if not _sampling():
            STATS["inline_by"]["not_sampling"] += 1
            return _stock_sc(self, times, s_trunk, s_inputs)
        fn = lambda xs: _stock_sc(self, *xs)
        return _apply("cond", fn, (times, s_trunk, s_inputs), 0)

    single_conditioning_forward._fl_levers = True
    return single_conditioning_forward


def _adaln_scale_bias(m, s):
    s = m.s_norm(s)  # Follows the conditioning path of upstream's AdaLN.forward l.30-31.
    return torch.cat((sigmoid(m.s_scale(s)), m.s_bias(s)), dim=-1)


def _dit_eligible(a, s, to_keys=None) -> bool:
    """Return True if a layer call can use the fused kernels."""
    if not (STATS["dit_enabled"] and STATS["dit_active"]):
        return False
    by = STATS["dit_passthrough_by"]
    if not _sampling():
        by["not_sampling"] += 1
        return False
    if s.dim() < 2 or s.shape[0] < 2 or s.stride(0) != 0:
        by["rows_real"] += 1
        return False
    if to_keys is not None:
        by["to_keys"] += 1
        return False
    if a.dtype != torch.float32:
        by["dtype"] += 1
        return False
    if not a.is_cuda:
        by["device"] += 1
        return False
    if a.dim() != 3 or s.dim() != 3 or a.shape[:2] != s.shape[:2] or not a.is_contiguous():
        by["layout"] += 1
        return False
    if a.shape[-1] > DIT_MAX_WIDTH:
        by["width"] += 1
        return False
    return True


def _block(x):
    """Return the shared [N, C] slice of a tensor broadcast to [B, N, C]."""
    return x[0]


def _adaln_fused(m, a, s):
    """Run AdaLN.forward with LayerNorm and modulation fused into one kernel."""
    B, N, C = a.shape
    sb = _block(_apply("adaln", lambda x: _adaln_scale_bias(m, x), s, 0))  # [N, 2C]: sigmoid(scale) | shift
    y = K.ln_modulate(
        a.view(B * N, C), scale=sb[:, :C], shift=sb[:, C:], eps=m.a_norm.eps, sigmoid_scale=False, mod_period=N
    )
    return y.view(B, N, C)


def adaln_forward(self, a, s):
    if _dit_eligible(a, s):
        return _adaln_fused(self, a, s)
    a = self.a_norm(a)
    if _dedupable(s):
        sb = _apply("adaln", lambda x: _adaln_scale_bias(self, x), s, 0)
        d = sb.shape[-1] // 2
        return sb[..., :d] * a + sb[..., d:]
    s = self.s_norm(s)
    a = T.sigmoid(self.s_scale(s)) * a + self.s_bias(s)
    return a


adaln_forward._fl_levers = True


def _wcat(t):
    """Return the concatenated `swish_gate` and `a_to_b` weights, cached on the module.

    Assumes that neither layer has a bias.
    """
    w1, w2 = t.swish_gate[0].weight, t.a_to_b.weight
    c = getattr(t, "_fl_wcat", None)
    if c is None or c[0] is not w1 or c[1] is not w2 or c[2].device != w1.device:
        w = torch.cat((w1.detach(), w2.detach()), 0).contiguous()
        t._fl_wcat = c = (w1, w2, w)
        STATS["dit_wcat_bytes"] += w.numel() * w.element_size()
    return c[2]


def rewrite_wcat(model):
    with torch.inference_mode():
        for w1, w2, w in (m._fl_wcat for m in model.modules() if "_fl_wcat" in vars(m)):
            w.copy_(torch.cat((w1, w2), 0))


def _rewriting_wcat(inner):
    """Wrap load_state_dict to refresh the `_wcat` cache in place, so CUDA graphs stay valid."""

    def load_state_dict(self, *args, **kwargs):
        out = inner(self, *args, **kwargs)
        rewrite_wcat(self)
        return out

    return load_state_dict


def _layer_fused(self, a, s, bias, mask, multiplicity):
    """Run DiffusionTransformerLayer.forward with fused elementwise kernels around the GEMMs.

    For the token transformer only.
    """
    B, N, C = a.shape
    b = _adaln_fused(self.adaln, a, s)
    b = self.pair_bias_attn(s=b, z=bias, mask=mask, multiplicity=multiplicity, k_in=b)
    g = _block(_apply("layer_gate", self.output_projection, s, 0))
    a1 = K.gate_residual(b.reshape(B * N, C), gate=g, res=a.view(B * N, C), gate_period=N, sigmoid_gate=False)
    t = self.transition
    x = _adaln_fused(t.adaln, a1.view(B, N, C), s).view(B * N, C)
    h = F.linear(x, _wcat(t))  # [B*N, 3*inner]: swish_gate | a_to_b
    inner = t.a_to_b.weight.shape[0]
    # SwiGLU as in utils.SwiGLU, times `a_to_b(x)`.
    bb = K.swiglu(h[:, : 2 * inner], a_first_silu=False, c=h[:, 2 * inner :])
    tg = _block(_apply("transition_gate", t.output_projection, s, 0))
    # a1 + tg * b_to_a(bb)
    a2 = K.gate_residual(F.linear(bb, t.b_to_a.weight), gate=tg, res=a1, gate_period=N, sigmoid_gate=False)
    return self.post_lnorm(a2.view(B, N, C))


def _dit_disable(word, detail):
    """Disable dit_fused for the rest of the process and log why."""
    STATS["dit_active"] = False
    STATS["dit_disabled_reason"] = f"{word}: {str(detail).splitlines()[0][:200]}" if str(detail or "") else word
    _log(f"dit_fused DISABLED reason={STATS['dit_disabled_reason']}")


def transition_forward(self, a, s):
    a = self.adaln(a, s)
    b = self.swish_gate(a) * self.a_to_b(a)
    g = _apply("transition_gate", self.output_projection, s, 0) if _dedupable(s) else self.output_projection(s)
    a = g * self.b_to_a(b)
    return a


transition_forward._fl_levers = True


def layer_forward(self, a, s, bias=None, mask=None, to_keys=None, multiplicity=1):
    if _dit_eligible(a, s, to_keys):
        STATS["dit_eligible"] += 1
        d = DIT_GATE.decide(int(a.shape[0]) * int(a.shape[1]))
        if d.served:
            try:
                out = _layer_fused(self, a, s, bias, mask, multiplicity)
                STATS["dit_layers_served"] += 1
                return out
            except Exception as e:
                if is_oom(e):
                    raise
                raise_if_from_a_signal(e)
                DIT_GATE.fallback("error:" + type(e).__name__)
                _dit_disable(type(e).__name__, e)
    b = self.adaln(a, s)
    k_in = b
    if to_keys is not None:
        k_in = to_keys(b)
        mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
    b = self.pair_bias_attn(s=b, z=bias, mask=mask, multiplicity=multiplicity, k_in=k_in)
    g = _apply("layer_gate", self.output_projection, s, 0) if _dedupable(s) else self.output_projection(s)
    b = g * b
    a = a + b
    a = a + self.transition(a, s)
    a = self.post_lnorm(a)
    return a


layer_forward._fl_levers = True


def _token_mask(m, half):
    """Return `m` in float16 if `half`, else bfloat16, with its row stride rounded up to a multiple of MASK_ALIGN."""
    n = m.shape[-1]
    npad = -(-n // MASK_ALIGN) * MASK_ALIGN
    buf = torch.empty(m.shape[:-1] + (npad,), dtype=torch.float16 if half else torch.bfloat16, device=m.device)
    out = buf[..., :n]
    out.copy_(m)  # In float16, upstream's mask value of -1e6 becomes -inf.
    return out


def _attn_disable(word, detail):
    """Disable attn_bf16 for the rest of the process and log why."""
    STATS["attn_enabled"] = False
    STATS["attn_disabled_reason"] = f"{word}: {str(detail).splitlines()[0][:200]}" if str(detail or "") else word
    _log(f"attn_bf16 DISABLED reason={STATS['attn_disabled_reason']}")


def _sdpa_wrapper(_stock_sdpa):
    def scaled_dot_product_attention(
        query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *args, **kwargs
    ):
        if getattr(_CTX, "in_core", False):  # Calls from inside sdpa_bias re-enter this wrapper.
            STATS["passthrough_by"]["reentrant"] += 1
        elif not _sampling():
            STATS["passthrough_by"]["not_sampling"] += 1
        elif (
            attn_mask is None
            or not torch.is_tensor(attn_mask)
            or attn_mask.dtype != torch.float32
            or attn_mask.dim() != 4
            or is_causal
            or dropout_p
        ):
            STATS["passthrough_by"]["no_float_mask"] += 1
        elif query.dtype != torch.float32 or query.dim() != 4 or args or kwargs or getattr(_CTX, "float32", False):
            # Keep float32 attention when the pipeline step runs in float32 without TF32.
            STATS["passthrough_by"]["other"] += 1
        else:
            STATS["attn_eligible"] += 1
            if STATS["attn_enabled"]:
                d = ATTN_GATE.decide(int(query.shape[-2]))
                if d.served:
                    # Atom attention masks differ per window, so they can't be deduplicated.
                    windowed = query.shape[-2] != key.shape[-2]
                    # Token attention in bfloat16 would make designs' bond lengths less accurate.
                    half = not windowed and os.environ.get("BOLTZGEN_PIPELINE_STEP", "design") == "design"
                    try:
                        if windowed:
                            m = attn_mask.to(torch.bfloat16)
                        else:
                            m = _apply("attn_mask", lambda mask: _token_mask(mask, half), attn_mask, 0)
                        _CTX.in_core = True
                        try:
                            o, ev = sdpa_bias(
                                query,
                                key,
                                value,
                                bias=m,
                                layout="bhld",
                                bias_layout="bhqk",
                                compute_dtype="fp16" if half else "bf16",
                                out_dtype=query.dtype,
                                backend=STATS["attn_backend"],
                            )
                        finally:
                            _CTX.in_core = False
                        STATS["attn_calls"] += 1
                        STATS["attn_windowed_calls"] += int(windowed)
                        STATS["attn_event"] = ev
                        return o
                    except SdpaRefused as e:
                        ATTN_GATE.fallback(e.event)
                        _attn_disable(e.event, e.reason)
                    except Exception as e:
                        if is_oom(e):
                            raise
                        raise_if_from_a_signal(e)
                        ATTN_GATE.fallback("error:" + type(e).__name__)
                        _attn_disable(type(e).__name__, e)
        return _stock_sdpa(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, *args, **kwargs
        )

    scaled_dot_product_attention._fl_levers = True
    scaled_dot_product_attention.__wrapped__ = _stock_sdpa
    return scaled_dot_product_attention


def install():
    """Patch BoltzGen and torch SDPA for the optimizations the environment enables.

    Idempotent. Patched methods include AdaLN.forward / ConditionedTransitionBlock.forward /
    DiffusionTransformerLayer.forward, whose replacements repeat upstream's code with the statements
    on `s` run through RowDedup.
    """
    global _INSTALLED, ATTN_GATE, DIT_GATE, K, T
    if _INSTALLED:
        return
    dedup = os.environ.get("FL_COND_DEDUP", "0") == "1"
    attn = os.environ.get("FL_ATTN_BF16", "0") == "1"
    dit = os.environ.get("FL_DIT_FUSED", "0") == "1"
    if dit and not dedup:
        raise RuntimeError(
            f"{TAG}: dit_fused cannot be enabled, reason=requires_cond_dedup (FL_DIT_FUSED=1 requires FL_COND_DEDUP=1)"
        )
    if not (dedup or attn):
        _INSTALLED = True
        return
    import boltzgen.model.modules.diffusion as D

    _require(D.AtomDiffusion, "preconditioned_network_forward", "boltzgen.model.modules.diffusion.AtomDiffusion")
    if not getattr(D.AtomDiffusion.preconditioned_network_forward, "_fl_levers", False):
        D.AtomDiffusion.preconditioned_network_forward = _pnf_wrapper(D.AtomDiffusion.preconditioned_network_forward)
    try:
        import bg_graph_patch as G
    except ImportError:
        G = None
    if G is not None:
        _require(G, "_StepGraph", "bg_graph_patch")
        _require(G._StepGraph, "body", "bg_graph_patch._StepGraph")
        if not getattr(G._StepGraph.body, "_fl_levers", False):
            G._StepGraph.body = _graph_body_marked(G._StepGraph.body)
        STATS["graph_integration"] = True
    for name in SITE_NAMES:
        # Row count can change kernel choice, so results may not be bit-identical.
        SITES.setdefault(name, RowDedup(name, klass="tolerance"))
    if dedup:
        import boltzgen.model.modules.encoders as E
        import boltzgen.model.modules.transformers as T

        _require(E.SingleConditioning, "forward", "boltzgen.model.modules.encoders.SingleConditioning")
        for cls in (T.AdaLN, T.ConditionedTransitionBlock, T.DiffusionTransformerLayer):
            _require(cls, "forward", f"boltzgen.model.modules.transformers.{cls.__name__}")
        for cls, attrs in (
            (T.AdaLN, ("a_norm", "s_norm", "s_scale", "s_bias")),
            (T.ConditionedTransitionBlock, ("adaln", "swish_gate", "a_to_b", "b_to_a", "output_projection")),
            (T.DiffusionTransformerLayer, ("adaln", "pair_bias_attn", "output_projection", "transition", "post_lnorm")),
        ):
            probe = cls.__init__.__code__.co_names + cls.forward.__code__.co_names
            missing = [x for x in attrs if x not in probe]
            if missing:
                raise AttributeError(
                    f"{TAG}: {cls.__name__} no longer uses {missing}. BoltzGen version mismatch, cannot patch."
                )
        E.SingleConditioning.forward = _sc_wrapper(E.SingleConditioning.forward)
        T.AdaLN.forward = adaln_forward
        T.ConditionedTransitionBlock.forward = transition_forward
        T.DiffusionTransformerLayer.forward = layer_forward
        STATS["dedup_enabled"] = True
        STATS["dedup_sites"] = (
            "encoders.SingleConditioning.forward transformers.AdaLN.forward "
            "transformers.ConditionedTransitionBlock.forward transformers.DiffusionTransformerLayer.forward"
        )
        print(
            f"[{TAG}] cond_dedup installed sites={','.join(n for n in SITE_NAMES if n not in MASK_SITES)} "
            f"strategy=F7.row_dedup class=tolerance graph_integration={int(STATS['graph_integration'])}",
            flush=True,
        )
        if dit:
            for cls, attrs in (
                (T.ConditionedTransitionBlock, ("swish_gate", "a_to_b", "b_to_a", "output_projection", "adaln")),
                (T.AdaLN, ("a_norm",)),
            ):
                missing = [x for x in attrs if x not in cls.__init__.__code__.co_names]
                if missing:
                    raise AttributeError(
                        f"{TAG}: dit_fused: {cls.__name__} no longer uses {missing}. BoltzGen "
                        "version mismatch, cannot patch."
                    )
            from opt_core.kernels import route, route_check

            DIT_GATE = SizeGate(name="dit_fused", source="kit:every-sampler-shape")
            from boltzgen.model.models.boltz import Boltz

            Boltz.load_state_dict = _rewriting_wcat(Boltz.load_state_dict)
            STATS["dit_enabled"] = True
            STATS["dit_site"] = (
                "transformers.DiffusionTransformerLayer.forward + transformers.AdaLN.forward (token layers of the "
                "sampler, cond_dedup-served calls)"
            )
            route(DIT_KERNEL)
            g = route_check(DIT_KERNEL)
            if not g.ok:  # If opt_core rejects the kernel, use the unfused path.
                DIT_GATE.fallback("route_refused", rebook=False)
                _dit_disable("route", g.reason)
            else:
                try:
                    import dtk_kernels as _K

                    K = _K
                    STATS["dit_kernel_file"] = getattr(_K, "__file__", None)
                    STATS["dit_active"] = True
                except Exception as e:
                    if is_oom(e):
                        raise
                    DIT_GATE.fallback("import:" + type(e).__name__, rebook=False)
                    _dit_disable("import:" + type(e).__name__, e)
            print(
                f"[{TAG}] dit_fused installed core=opt_core.kernels:{DIT_KERNEL} strategy={DIT_STRATEGY} "
                f"class=tolerance state={'on' if STATS['dit_active'] else 'disabled'} "
                f"sites=adaln,layer_gate_residual,transition gate={DIT_GATE.bounds_word()}",
                flush=True,
            )
    if attn:
        F = torch.nn.functional
        _require(F, "scaled_dot_product_attention", "torch.nn.functional")
        ATTN_GATE = SizeGate(name="attn_bf16", source="kit:every-sampler-shape")
        if not getattr(F.scaled_dot_product_attention, "_fl_levers", False):
            F.scaled_dot_product_attention = _sdpa_wrapper(F.scaled_dot_product_attention)
        STATS["attn_enabled"] = True
        STATS["attn_site"] = (
            "torch.nn.functional.scaled_dot_product_attention (AttentionPairBias.forward's call, token and "
            "atom layers of the sampler)"
        )
        print(
            f"[{TAG}] attn_bf16 installed core=opt_core.attn.sdpa_bias strategy={ATTN_STRATEGY} compute=bf16 "
            f"backend={ATTN_BACKEND} mask_align={MASK_ALIGN} gate={ATTN_GATE.bounds_word()}",
            flush=True,
        )
    atexit.register(report_lines)
    _INSTALLED = True


def gate() -> list:
    """Return error messages for enabled optimizations that did not run as expected."""
    problems = []
    if STATS["dedup_enabled"] and STATS["max_rows"] > 1:
        for name in SITE_NAMES:
            if name in MASK_SITES:
                continue
            problems += [f"{name}: {p}" for p in SITES[name].gate(require_served=True)]
            st = SITES[name].stats()
            if st["bypassed"]:
                problems.append(
                    f"{name}: bypassed={st['bypassed']} calls were not deduplicated inside a CUDA graph capture"
                )
    if STATS["dedup_enabled"] and STATS["context_by"]["sigma_per_row"] and STATS["sampling_calls"] == 0:
        problems.append(
            f"cond_dedup: not applied to any call ({STATS['context_by']['sigma_per_row']} denoiser call(s) had a "
            "per-row sigma, which is not supported)"
        )
    if STATS["dit_site"] is not None:
        if STATS["dit_disabled_reason"]:
            problems.append(f"dit_fused disabled: {STATS['dit_disabled_reason']}")
        if DIT_GATE is not None:
            problems += [
                f"dit_fused: {p}"
                for p in DIT_GATE.problems(expect_served_min=1 if STATS["dit_eligible"] else None, allow_fallback=False)
            ]
        if STATS["max_rows"] > 1 and STATS["dit_eligible"] == 0 and STATS["dit_active"]:
            problems.append(
                "dit_fused: no token-transformer layer call was eligible in multi-row sampler calls "
                "(see dit_passthrough_by)"
            )
    if STATS["attn_site"] is not None:
        if STATS["attn_disabled_reason"]:
            problems.append(f"attn_bf16 disabled: {STATS['attn_disabled_reason']}")
        if ATTN_GATE is not None:
            problems += [
                f"attn_bf16: {p}"
                for p in ATTN_GATE.problems(
                    expect_served_min=1 if STATS["attn_eligible"] else None, allow_fallback=False
                )
            ]
        if STATS["max_rows"] > 1 and "attn_mask" in SITES:
            stm = SITES["attn_mask"].stats()
            problems += [
                f"attn_mask: {p}"
                for p in SITES["attn_mask"].gate(
                    require_served=STATS["attn_calls"] > 0 and stm["calls"] > stm["single"]
                )
            ]
            st = SITES["attn_mask"].stats()
            if st["bypassed"]:
                problems.append(
                    f"attn_mask: bypassed={st['bypassed']} mask conversions ran on every row "
                    "inside a CUDA graph capture"
                )
    return problems


def report() -> dict:
    out = dict(STATS)
    out["sites"] = {n: SITES[n].stats() for n in SITES}
    out["attn_gate"] = ATTN_GATE.census() if ATTN_GATE is not None else None
    out["dit_gate"] = DIT_GATE.census() if DIT_GATE is not None else None
    return out


def dit_evidence_line() -> str:
    pairs = (
        [("sites", "adaln,layer_gate_residual,transition")]
        + list(DIT_GATE.lever_evidence())
        + [("layers", STATS["dit_layers_served"]), ("eligible", STATS["dit_eligible"])]
    )
    if STATS["dit_disabled_reason"]:
        return core_report.lever_line(
            TAG,
            f"{TAG}.dit_fused",
            "skipped",
            *pairs,
            reason=STATS["dit_disabled_reason"].split(":")[0].replace(" ", "_")[:120],
            impl=f"opt_core.kernels:{DIT_KERNEL}",
            origin="core",
            strategy=DIT_STRATEGY,
        )
    return core_report.lever_line(
        TAG,
        f"{TAG}.dit_fused",
        "on",
        *pairs,
        impl=f"opt_core.kernels:{DIT_KERNEL}",
        origin="core",
        strategy=DIT_STRATEGY,
    )


def attn_evidence_line() -> str:
    pairs = (
        [("compute", "bf16"), ("backend", STATS["attn_backend"]), ("event", STATS["attn_event"] or "none")]
        + list(ATTN_GATE.lever_evidence())
        + [("eligible", STATS["attn_eligible"])]
    )
    if STATS["attn_disabled_reason"]:
        return core_report.lever_line(
            TAG,
            f"{TAG}.attn_bf16",
            "skipped",
            *pairs,
            reason=STATS["attn_disabled_reason"].split(":")[0].replace(" ", "_")[:120],
            impl="opt_core.attn.sdpa_bias",
            origin="core",
            strategy=ATTN_STRATEGY,
        )
    return core_report.lever_line(
        TAG, f"{TAG}.attn_bf16", "on", *pairs, impl="opt_core.attn.sdpa_bias", origin="core", strategy=ATTN_STRATEGY
    )


def _census_word(name, gate_obj, disabled_reason):
    """Return a short status string for one optimization."""
    ev = dict(gate_obj.lever_evidence()) if gate_obj is not None else {}
    served, stock = int(ev.get("served", 0) or 0), int(ev.get("fallback", 0) or 0)
    if disabled_reason and not served:
        return f"off:{name}({str(disabled_reason).split(':')[0].replace(' ', '_')[:60]})"
    if stock or disabled_reason:
        by = str(ev.get("fallback_by", disabled_reason or "?")).replace(" ", "")[:120]
        return f"partial:{name}(stock={stock},stock_by={by})[served={served}]"
    return f"engaged:{name}[served={served}]"


def report_lines():
    """Print statistics and any failed checks at interpreter exit."""
    try:
        for n in SITES:
            print(SITES[n].evidence_line(TAG), flush=True)
        if ATTN_GATE is not None:
            print(attn_evidence_line(), flush=True)
        if DIT_GATE is not None:
            print(dit_evidence_line(), flush=True)
        words = []
        if STATS["dit_site"] is not None:
            words.append(_census_word("dit_fused", DIT_GATE, STATS["dit_disabled_reason"]))
        if STATS["attn_site"] is not None:
            words.append(
                _census_word("attn_bf16", ATTN_GATE, STATS["attn_disabled_reason"]) + f":{STATS['attn_backend']}"
            )
        if words:
            print(f"[{TAG}] CENSUS {' '.join(words)}", flush=True)
        rep = report()
        probs = gate()
        STATS["gate_problems"] = probs
        if STATS["dedup_sites"] is not None:
            d = {
                k: rep[k]
                for k in ("sampling_calls", "max_rows", "context_by", "sigma_by", "inline_by", "graph_integration")
            }
            d["sites"] = {n: rep["sites"][n] for n in SITE_NAMES if n not in MASK_SITES and n in rep["sites"]}
            print(f"[{TAG}] cond_dedup stats: {json.dumps(d, sort_keys=True)}", flush=True)
            bad = [p for p in probs if not p.startswith(("attn", "dit"))]
            if bad:
                print(f"[{TAG}] cond_dedup GATE-FAIL {' | '.join(bad)}", flush=True)
        if STATS["dit_site"] is not None:
            d = {
                k: rep[k]
                for k in (
                    "dit_layers_served", "dit_eligible", "dit_passthrough_by", "dit_disabled_reason", "dit_kernel_file",
                    "dit_wcat_bytes", "max_rows", "dit_gate",
                )
            }
            print(f"[{TAG}] dit_fused stats: {json.dumps(d, sort_keys=True)}", flush=True)
            bad = [p for p in probs if p.startswith("dit")]
            if bad:
                print(f"[{TAG}] dit_fused GATE-FAIL {' | '.join(bad)}", flush=True)
        if STATS["attn_site"] is not None:
            d = {
                k: rep[k]
                for k in (
                    "attn_calls", "attn_eligible", "attn_event", "passthrough_by", "attn_disabled_reason",
                    "attn_backend", "max_rows", "attn_gate",
                )
            }
            d["sites"] = {"attn_mask": rep["sites"].get("attn_mask")}
            print(f"[{TAG}] attn_bf16 stats: {json.dumps(d, sort_keys=True)}", flush=True)
            bad = [p for p in probs if p.startswith("attn")]
            if bad:
                print(f"[{TAG}] attn_bf16 GATE-FAIL {' | '.join(bad)}", flush=True)
    except Exception as e:
        print(f"[{TAG}] stats: census-failed:{type(e).__name__}:{e}", flush=True)


# Install on import. This module is imported after xa_hoist, so where both patch a class, these wrappers go on top.
install()
