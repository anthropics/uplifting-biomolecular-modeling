"""Trunk optimizations for OpenDDE, applied as runtime monkeypatches.

ODDE_ARM_U=1 runs the pair stacks under bf16 autocast, which changes numerics. Inputs below
ODDE_ARM_T_MIN_TOKENS tokens keep upstream triangle attention and TriMul kernels.
"""

from __future__ import annotations
from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom
import atexit, json, os, sys, threading, time
import collections
import weakref

__version__ = "0.3"
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_TP = os.path.join(_ROOT, "third_party")


def _env():
    return dict(
        MIN_TOKENS=int(os.environ.get("ODDE_ARM_T_MIN_TOKENS", "300") or 0),
        TRIMUL_MODE=os.environ.get("ODDE_ARM_T_TRIMUL", "fast"),
        SCOPE=os.environ.get("ODDE_ARM_T_SCOPE", "trunk"),
        U2_TRIMUL=os.environ.get("ODDE_ARM_U2_TRIMUL", "0") not in ("", "0"),
        ZT=os.environ.get("ODDE_ARM_ZT", "1") not in ("", "0"),  # Transpose-free pair update, on by default.
        Z_ALONE=os.environ.get("ODDE_ARM_Z", "0") not in ("", "0"),
        U3=os.environ.get("ODDE_ARM_U3", "1") not in ("", "0"),
        U_TRANSITION=os.environ.get("ODDE_U_TRANSITION", "1") not in ("", "0"),
        VERBOSE=os.environ.get("ODDE_ARM_T_VERBOSE", "0") not in ("", "0"),
    )


CFG = _env()
_read_cfg = _env
SCOPE = CFG["SCOPE"]
U2_TRIMUL = CFG["U2_TRIMUL"]
ZT = CFG["ZT"]


def arch_key(device=None):
    """Return the compute capability as a string like 'sm_90', or None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    mj, mn = torch.cuda.get_device_capability(0 if device is None else device)
    return "sm_%d%d" % (mj, mn)


# n_token: token count of the current prediction, checked against MIN_TOKENS.
# in_conf: nesting depth inside the confidence head's pair stack.
STATE = {"n_token": None, "in_scope": 0, "in_conf": 0}
COUNTS = {
    "version": __version__,
    "installed": False,
    "arm": None,
    "min_tokens": CFG["MIN_TOKENS"],
    "att_mode": None,
    "trimul_mode": CFG["TRIMUL_MODE"],
    "scope": CFG["SCOPE"],
    "u2_trimul": CFG["U2_TRIMUL"],
    "u2_mode": "provider",
    "zt": CFG["ZT"],
    "u3": CFG["U3"],
    "trimul_bf16_calls": 0,
    "zt_block_calls": 0,
    "zt_block_reached": 0,
    "castonce_calls": 0,
    "castonce_stock_calls": 0,
    "fpf_transition": None,
    "att_prov_calls": 0,
    "att_conf_calls": 0,
    "att_conf_prov_calls": 0,
    "trimul_prov_calls": 0,
    "trimul_prov_asides": {},
    "att_stock_calls": 0,
    "att_stock_reasons": {},
    "att_dtypes": {},
    "trimul_fast_calls": 0,
    "trimul_stock_calls": 0,
    "trimul_stock_reasons": {},
    "trimul_admission": {"checked": 0, "refused": 0, "first_refusal": None, "max_needed_gib": 0.0},
    "bf16_stack_calls": 0,
    "inputs_seen": {},
    "errors": {},
    "device": None,
}
_LOCK = threading.Lock()
_ORIG = {}  # Patched attributes: {key: (owner, attr, original value)}.
_ZT_IDS = set()
_FAILED = collections.Counter()  # Failures by kernel, shape and dtype. After three, that call isn't tried again.
_U3_TR = weakref.WeakSet()
_TB = {"mod": False}
_TMB = {"mod": False}


def _trimul_bind():
    """Return odde_trimul_bind if ODDE_TRIMUL enables it and it is active, else None."""
    if _TMB["mod"] is False:
        _TMB["mod"] = None
        if os.environ.get("ODDE_TRIMUL", "").strip().lower() not in ("", "0", "off", "none", "stock"):
            import importlib

            m = importlib.import_module("odde_trimul_bind")
            _TMB["mod"] = m if m.active() else None
            COUNTS["trimul_word"] = getattr(m, "WORD", None)
    return _TMB["mod"]


def _triattn_bind():
    """Return odde_triattn_bind if ODDE_TRIATTN enables it and it is active, else None."""
    if _TB["mod"] is False:
        _TB["mod"] = None
        if os.environ.get("ODDE_TRIATTN", "").strip().lower() not in ("", "0", "off", "none", "stock"):
            import importlib

            m = importlib.import_module("odde_triattn_bind")
            _TB["mod"] = m if m.active() else None
            COUNTS["triattn_word"] = getattr(m, "WORD", None)
    return _TB["mod"]


def _log(msg):
    print(f"[odde_arm_t] {msg}", file=sys.stderr, flush=True)


def _below_floor():
    """Return whether the input is too small to optimize."""
    floor = sys.modules.get("opendde_opt.smalln")
    return floor is not None and floor.below_now()


def _bump(key, reason=None, n=1):
    with _LOCK:
        if reason is None:
            COUNTS[key] += n
        else:
            d = COUNTS[key]
            d[reason] = d.get(reason, 0) + n


DEGRADED_TRIMUL_REASONS = ("exception", "planes_exceed_free_memory", "free_memory_probe_unavailable")
ADMISSION_TRIMUL_REASONS = ("planes_exceed_free_memory", "free_memory_probe_unavailable")
FALLBACK_TRIMUL_REASONS = ("exception",)
# Compute capabilities that install() accepts without a warning.
TESTED_CC = {(9, 0): "H100 80GB HBM3", (8, 0): "A100-SXM4-80GB"}


def warn_trimul_exception_once(e):
    with _LOCK:
        if STATE.get("trimul_exception_warned"):
            return False
        STATE["trimul_exception_warned"] = True
    _log(trimul_exception_line(e))
    return True


def trimul_exception_line(e):
    msg = " ".join(str(e).split())[:200]
    return (
        f"TRIMUL-EXCEPTION {type(e).__name__}: {msg}. Falling back to the original TriMul for this and any later "
        "failing calls (shown once, counted under trimul_stock_reasons.exception)"
    )


def degraded_trimul():
    with _LOCK:
        d = dict(COUNTS.get("trimul_stock_reasons") or {})
    return {r: int(d[r]) for r in DEGRADED_TRIMUL_REASONS if d.get(r)}


def admission_asides():
    with _LOCK:
        d = dict(COUNTS.get("trimul_stock_reasons") or {})
    return {r: int(d[r]) for r in ADMISSION_TRIMUL_REASONS if d.get(r)}


def _sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def make_attn(orig, min_tokens=None, att_mode=None, gate_input=True):
    """Wrap cuequivariance_triangular_attn to call opt_core where supported.

    If gate_input is set, inputs below min_tokens and modules outside ODDE_ARM_T_SCOPE fall back
    to upstream.
    """
    import torch

    TB = _triattn_bind()
    min_tokens = CFG["MIN_TOKENS"] if min_tokens is None else int(min_tokens)

    def _stock5(q_, k_, v_, b_, mask=None, scale=None):
        r = orig(q_, k_, v_, b_, mask, scale)
        return r[0] if isinstance(r, tuple) else r

    verbose = CFG["VERBOSE"]

    def _stock(reason, q, k, v, bias, mask, scale):
        _bump("att_stock_calls")
        _bump("att_stock_reasons", reason)
        return orig(q, k, v, bias, mask, scale)

    def cuequivariance_triangular_attn(q, k, v, bias, mask, scale):
        # Shapes: q, k, v [*, N, H, S, D], bias [*, 1, H, S, S], mask [*, N, 1, 1, S].
        try:
            SQ, D = int(q.shape[-2]), int(q.shape[-1])
            nt = STATE["n_token"]
            if gate_input and (nt is None or nt < min_tokens):
                return _stock(
                    f"input_below_gate_{min_tokens}" if nt is not None else "no_input_context",
                    q,
                    k,
                    v,
                    bias,
                    mask,
                    scale,
                )
            if STATE["in_conf"] > 0 and TB is not None and TB.CONF == "stock":
                _bump("att_conf_calls")
                TB.note_aside("conf_stock")
                return _stock("conf_stock", q, k, v, bias, mask, scale)
            if gate_input and SCOPE != "all" and STATE["in_scope"] <= 0:
                return _stock("out_of_scope_module", q, k, v, bias, mask, scale)
            if TB is None:
                return _stock("no_provider_word", q, k, v, bias, mask, scale)
            if D not in (16, 32, 64, 128) or not q.is_cuda:
                return _stock(f"cell_D{D}_cuda{int(q.is_cuda)}", q, k, v, bias, mask, scale)
            if q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                return _stock(f"dtype_{q.dtype}", q, k, v, bias, mask, scale)
            if q.dim() == 4:
                q5, k5, v5 = q[None], k[None], v[None]
                b5 = bias.reshape((1,) * (5 - bias.dim()) + tuple(bias.shape)) if bias.dim() < 5 else bias
                m5 = (
                    None
                    if mask is None
                    else (mask.reshape((1,) * (5 - mask.dim()) + tuple(mask.shape)) if mask.dim() < 5 else mask)
                )
            elif q.dim() == 5:
                q5, k5, v5, b5, m5 = q, k, v, bias, mask
            else:
                return _stock(f"rank_{q.dim()}", q, k, v, bias, mask, scale)
            if b5.dim() != 5 or (m5 is not None and m5.dim() != 5):
                return _stock("bias_or_mask_rank", q, k, v, bias, mask, scale)
            if _FAILED and _FAILED["att", q.shape, q.dtype] >= 3:
                return _stock("exception", q, k, v, bias, mask, scale)
            in_dt = q5.dtype
            ac_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
            # behave exactly like cuEq under autocast (cast to the autocast dtype)
            if ac_dt is not None and ac_dt != torch.float32:
                cdt = ac_dt
                odt = cdt
            else:  # Without low-precision autocast, keep the input dtype.
                # For fp32 inputs, tl.dot uses TF32 precision, as cuEquivariance does.
                cdt = in_dt
                odt = in_dt
            _bump(
                "att_dtypes",
                f"{str(in_dt).replace('torch.', '')}->{str(cdt).replace('torch.', '')}->"
                f"{str(odt).replace('torch.', '')}",
            )
            if q5.dtype != cdt:
                q5 = q5.to(cdt)
                k5 = k5.to(cdt)
                v5 = v5.to(cdt)
            if b5.dtype != torch.float32:
                b5 = b5.float()
            try:
                with torch.autocast("cuda", enabled=False):
                    in_conf = STATE["in_conf"] > 0
                    if in_conf:
                        _bump("att_conf_calls")
                    if q5.dtype == torch.float32 and TB.WORD != "exact" and not torch.backends.cuda.matmul.allow_tf32:
                        raise TB.Aside("tf32_off")  # Non-exact kernels ignore allow_tf32, unlike upstream.
                    o = TB.serve(q5, k5, v5, b5, m5, scale, stock5=_stock5)
                    if in_conf:
                        _bump("att_conf_prov_calls")
            except TB.Aside as a:
                TB.note_aside(a.reason)
                return _stock(f"prov_{a.reason}", q, k, v, bias, mask, scale)
            if q.dim() == 4:
                o = o[0]
            _bump("att_prov_calls")
            return (o,)
        except Exception as e:  # noqa: BLE001  # Fall back to upstream on any error except OOM or a time limit.
            if is_oom(e):
                raise
            raise_if_from_a_signal(e)
            COUNTS["errors"]["att_last"] = repr(e)[:300]
            _FAILED["att", q.shape, q.dtype] += 1
            if verbose:
                _log("attention kernel failed, falling back to the original op: " + repr(e)[:300])
            return _stock("exception", q, k, v, bias, mask, scale)

    cuequivariance_triangular_attn._odde_arm_t = True
    cuequivariance_triangular_attn._orig = orig
    return cuequivariance_triangular_attn


def make_trimul_forward(orig_forward, min_tokens=None, gate_input=True, u2=None):
    """Wrap TriangleMultiplicativeUpdate.forward to use opt_core's TriMul for eligible calls."""
    u2_fixed = u2
    min_tokens = CFG["MIN_TOKENS"] if min_tokens is None else int(min_tokens)
    verbose = CFG["VERBOSE"]
    TB = _trimul_bind()
    COUNTS["trimul_bind"] = None if TB is None else TB.WORD

    def forward(
        self,
        z,
        mask=None,
        inplace_safe=False,
        _add_with_inplace=False,
        _inplace_chunk_size=256,
        triangle_multiplicative="torch",
    ):
        def stock(reason, add=_add_with_inplace):
            _bump("trimul_stock_calls")
            _bump("trimul_stock_reasons", reason)
            return orig_forward(
                self,
                z,
                mask=mask,
                inplace_safe=inplace_safe,
                _add_with_inplace=add,
                _inplace_chunk_size=_inplace_chunk_size,
                triangle_multiplicative=triangle_multiplicative,
            )

        try:
            N = int(z.shape[-2])
            if triangle_multiplicative != "cuequivariance" or self.c_z != self.c_hidden:
                return stock("torch_path_or_c_ne_c_hidden")
            nt = STATE["n_token"]
            if gate_input and (nt is None or nt < min_tokens):
                return stock(f"input_below_gate_{min_tokens}" if nt is not None else "no_input_context")
            if gate_input and SCOPE != "all" and STATE["in_scope"] <= 0:
                return stock("out_of_scope_module")
            if N <= 100:
                return stock("rows_le_100_cueq_torch_regime")
            if _FAILED and _FAILED["trimul", z.shape, z.dtype] >= 3:
                return stock("exception")
            u2 = CFG["U2_TRIMUL"] if u2_fixed is None else u2_fixed
            if not u2:
                return stock("u2_off")
            if TB is None:
                return stock("no_provider_word")
            try:
                out = TB.serve(self, z, mask, residual=bool(inplace_safe is True and _add_with_inplace), site="arm_u2")
            except TB.Aside as _a:
                TB.note_aside(_a.reason)
                _bump("trimul_prov_asides", _a.reason)
                if _a.reason == "cell_stock" and inplace_safe is True and _add_with_inplace:
                    return stock("provider_aside:cell_stock", add=False) + z  # Upstream would copy z to add it.
                return stock("provider_aside:" + str(_a.reason)[:80])
            _bump("trimul_prov_calls")
            _bump(
                "trimul_bf16_calls"
                if z.dtype != __import__("torch").float32 or __import__("torch").is_autocast_enabled()
                else "trimul_fast_calls"
            )
            return out
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            raise_if_from_a_signal(e)
            COUNTS["errors"]["trimul_last"] = repr(e)[:300]
            _FAILED["trimul", z.shape, z.dtype] += 1
            if not warn_trimul_exception_once(e) and verbose:
                _log("TriMul kernel failed, falling back to the original op: " + repr(e)[:300])
            return stock("exception")

    forward._odde_arm_t = True
    forward._orig = orig_forward
    return forward


def make_zt_block_forward(orig_forward, scope_ids, source=False):
    """Return PairformerBlock.forward without the two `z = z.transpose(-2, -3).contiguous()` copies
    around tri_att_end, for `inplace_safe` calls only.

    The body follows OpenDDE's pairformer.py:325-415. Strided inputs can change cuBLAS kernel
    choice, so bit-identical output is not guaranteed.
    """
    import torch

    def forward(
        self,
        s,
        z,
        pair_mask,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
        extra_attn_bias=None,
    ):
        _bump("zt_block_reached")
        if (
            not inplace_safe
            or id(self) not in scope_ids
            or (STATE["n_token"] is not None and STATE["n_token"] < CFG["MIN_TOKENS"] and CFG.get("ZT_GATED", True))
        ):
            return orig_forward(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
                extra_attn_bias=extra_attn_bias,
            )
        if not source:  # Upstream runs the Fold-CP hook in `forward`, not in `forward_source`.
            fr = self._maybe_forward_foldcp_pair_only(s, z, pair_mask, chunk_size)
            if fr is not None:
                return fr
        z = self.tri_mul_out(
            z,
            mask=pair_mask,
            inplace_safe=inplace_safe,
            _add_with_inplace=True,
            triangle_multiplicative=triangle_multiplicative,
        )
        z = self.tri_mul_in(
            z,
            mask=pair_mask,
            inplace_safe=inplace_safe,
            _add_with_inplace=True,
            triangle_multiplicative=triangle_multiplicative,
        )
        z += self.tri_att_start(
            z, mask=pair_mask, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size
        )
        zt = z.transpose(-2, -3)
        upd = self.tri_att_end(
            zt,
            mask=pair_mask.transpose(-1, -2) if pair_mask is not None else None,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        zt += upd  # Updates z in place through its transposed view.
        del upd, zt
        z += self.pair_transition(z)
        _bump("zt_block_calls")
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z, extra_attn_bias=extra_attn_bias)
            s = s + self.single_transition(s)
        return s, z

    forward._odde_arm_t = True
    forward._orig = orig_forward
    return forward


def _transition_bind():
    try:
        import odde_transition_bind as _tb
    except Exception as e:  # noqa: BLE001
        COUNTS["errors"]["transition_bind_import"] = repr(e)[:200]
        return None
    return _tb if _tb.active() else None


def _load_fpf_transition():
    d = _TP
    if d not in sys.path:
        sys.path.insert(0, d)
    try:
        import importlib

        return importlib.import_module("fpf_transition_odde")
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        COUNTS["errors"]["fpf_transition_import"] = repr(e)[:200]
        return None


def make_castonce_ta_forward(orig_forward):
    """Adapt TriangleAttention.forward to cast the LayerNorm output to bf16 once under autocast.

    For fp32 x under bf16 autocast, upstream computes x32 = LN(x) in fp32, and autocast casts it to
    bf16 separately for each Linear. Other calls fall back to upstream's forward.

    Here: x16 = x32.to(bfloat16) once; every Linear then receives a bf16 input -> upstream's Linear
    bf16 branch runs F.linear(x16, W.to(bf16)) with autocast disabled == exactly the call autocast
    makes (same cast op on the same tensors, same cuBLAS GEMM arguments) => byte-identical outputs
    by construction.
    """
    import torch
    from opendde.model.utils import permute_final_dims

    def forward(self, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
        if not (
            torch.is_autocast_enabled()
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.is_cuda
            and x.dtype == torch.float32
            and getattr(self.linear, "precision", None) is None
            and STATE["in_scope"] > 0
        ):
            _bump("castonce_stock_calls")
            return orig_forward(
                self,
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
        if mask is None:
            mask = x.new_ones(x.shape[:-1])
        if not self.starting:
            x = x.transpose(-2, -3)
            mask = mask.transpose(-1, -2)
        x = self.layer_norm(x)
        x = x.to(torch.bfloat16)  # Cast once instead of once per Linear under autocast.
        mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]
        triangle_bias = permute_final_dims(self.linear(x), (2, 0, 1)).unsqueeze(-4)
        biases = [mask_bias, triangle_bias]
        if chunk_size is not None:
            x = self._chunk(x, biases, chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe)
        else:
            x = self.mha(q_x=x, kv_x=x, biases=biases, triangle_attention=triangle_attention)
        if not self.starting:
            x = x.transpose(-2, -3)
        _bump("castonce_calls")
        return x

    forward._odde_arm_t = True
    forward._orig = orig_forward
    return forward


_SCOPE_EXT = {
    "trunk": (),
    "all": ("refiner", "confidence"),
    "trunk+refiner": ("refiner",),
    "trunk+confidence": ("confidence",),
    "trunk+refiner+confidence": ("refiner", "confidence"),
}


def _scope_ext(scope=None):
    """Return the names of the non-trunk modules selected by ODDE_ARM_T_SCOPE."""
    s = (SCOPE if scope is None else scope).strip().lower()
    if s not in _SCOPE_EXT:
        raise ValueError("[odde_arm_t] invalid ODDE_ARM_T_SCOPE=%r, expected one of %s" % (s, "|".join(_SCOPE_EXT)))
    return _SCOPE_EXT[s]


def _scope_modules(model):
    """Return (name, module) for each pair stack selected by ODDE_ARM_T_SCOPE."""
    mods = []
    ps = getattr(model, "pairformer_stack", None)
    if ps is not None:
        mods.append(("pairformer_stack", ps))
    mm = getattr(model, "msa_module", None)
    if mm is not None:
        for i, b in enumerate(getattr(mm, "blocks", [])):
            if hasattr(b, "pair_stack"):
                mods.append((f"msa_module.blocks.{i}.pair_stack", b.pair_stack))
    te = getattr(model, "template_embedder", None)
    if te is not None and getattr(te, "n_blocks", 0) > 0:
        for name in ("pairformer_stack", "pairformer"):
            if hasattr(te, name):
                mods.append((f"template_embedder.{name}", getattr(te, name)))
    ext = _scope_ext()
    if "refiner" in ext:
        r = getattr(model, "structural_token_refiner", None)
        if r is None or not hasattr(r, "blocks"):
            raise RuntimeError(
                "[odde_arm_t] ODDE_ARM_T_SCOPE=%s includes the structural refiner, but "
                "model.structural_token_refiner is missing or has no blocks" % SCOPE
            )
        mods.append(("structural_token_refiner", r))
    if "confidence" in ext:
        ch = getattr(model, "confidence_head", None)
        ps = getattr(ch, "pairformer_stack", None) if ch is not None else None
        if ps is None or not hasattr(ps, "blocks"):
            raise RuntimeError(
                "[odde_arm_t] ODDE_ARM_T_SCOPE=%s includes the confidence head, but "
                "model.confidence_head.pairformer_stack is missing or has no blocks" % SCOPE
            )
        mods.append(("confidence_head.pairformer_stack", ps))
    return mods


_HOOKS = []
_MODELS = weakref.WeakSet()


def _enter_conf(mod, args, kwargs=None):
    STATE["in_conf"] += 1


def _exit_conf(mod, args, output):
    STATE["in_conf"] -= 1


def _enter_scope(mod, args, kwargs=None):
    STATE["in_scope"] += 1


def _exit_scope(mod, args, output):
    STATE["in_scope"] -= 1


def bind(model, arm=None):
    """Register hooks and patches on this model's pair stacks."""
    import torch

    arm = (arm or COUNTS.get("arm") or "U").upper()
    if any(m is model for m in _MODELS):
        return
    # An instance-level get_pairformer_output would shadow the class wrapper that records the token count.
    shadow = [
        n
        for n in ("get_pairformer_output",)
        if n in getattr(model, "__dict__", {}) and not getattr(model.__dict__[n], "_resolves_class_attr_at_call", False)
    ]
    if shadow:
        msg = (
            f"install/bind: model instance attributes {shadow} shadow the odde_arm_t class wrapper, so the "
            "optimized triangle kernels may be skipped. Patch the class instead, or have your wrapper look up "
            "type(model).get_pairformer_output at call time and set `wrapper._resolves_class_attr_at_call = "
            "True`. To continue anyway, set ODDE_ARM_T_ALLOW_SHADOW=1 and check that att_prov_calls > 0 for "
            "inputs above the size threshold."
        )
        COUNTS["errors"]["instance_shadow"] = shadow
        if os.environ.get("ODDE_ARM_T_ALLOW_SHADOW", "0") in ("", "0"):
            raise RuntimeError("[odde_arm_t] " + msg)
        _log("WARNING " + msg)
    _cps = getattr(getattr(model, "confidence_head", None), "pairformer_stack", None)
    if _cps is not None and _triattn_bind() is not None:
        _HOOKS.append(_cps.register_forward_pre_hook(_enter_conf))
        _HOOKS.append(_cps.register_forward_hook(_exit_conf, always_call=True))
        try:
            from . import odde_conf_chunk as _CC

            COUNTS["conf_chunk"] = _CC.bind(model)
        except Exception as e:  # noqa: BLE001
            COUNTS["errors"]["conf_chunk_bind"] = repr(e)[:200]
    for name, m in _scope_modules(model):
        _HOOKS.append(m.register_forward_pre_hook(_enter_scope))
        _HOOKS.append(m.register_forward_hook(_exit_scope, always_call=True))
        if arm == "U":

            def _pre(mod, args, kwargs):
                if _below_floor():
                    return
                outer = torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.bfloat16
                ctx = torch.autocast("cuda", dtype=torch.bfloat16)
                ctx.__enter__()
                mod._odde_arm_u_ctx = getattr(mod, "_odde_arm_u_ctx", []) + [(ctx, outer)]

            def _post(mod, args, output):
                if _below_floor():
                    return output
                ctxs = getattr(mod, "_odde_arm_u_ctx", [])
                outer = False
                if ctxs:
                    ctx, outer = ctxs.pop()
                    ctx.__exit__(None, None, None)
                _bump("bf16_stack_calls")
                if outer:  # Skip the fp32 upcast under an outer bf16 autocast, where upstream expects bf16 outputs.
                    return output
                if isinstance(output, tuple):
                    return tuple(
                        o.float() if torch.is_tensor(o) and o.is_floating_point() and o.dtype != torch.float32 else o
                        for o in output
                    )
                if torch.is_tensor(output) and output.is_floating_point() and output.dtype != torch.float32:
                    return output.float()
                return output

            _HOOKS.append(m.register_forward_pre_hook(_pre, with_kwargs=True))
            _HOOKS.append(m.register_forward_hook(_post, always_call=True))
    if arm == "U" and CFG["U3"]:
        import opendde.model.triangular.triangular as TT

        cls = TT.TriangleAttention
        if not getattr(cls.forward, "_odde_arm_t", False):
            _ORIG["u3@TriangleAttention"] = (cls, "forward", cls.forward)
            cls.forward = make_castonce_ta_forward(cls.forward)
    TB = _transition_bind()
    if TB is not None and (arm == "Z" or (CFG["U3"] and CFG["U_TRANSITION"])):
        FT = _load_fpf_transition()
        if FT is None:
            _log(
                "failed to import fpf_transition_odde, falling back to the original OpenDDE pair transition ("
                + COUNTS["errors"].get("fpf_transition_import", "")
                + ")"
            )
        else:
            n = 0
            for name, m in _scope_modules(model):
                for sub in m.modules():
                    pt = getattr(sub, "pair_transition", None)
                    if pt is not None and not getattr(pt, "_fpf_odde_applied", False):
                        FT.apply(pt)
                        _U3_TR.add(pt)
                        n += 1
                        pt.forward = lambda x, ours=pt.forward, theirs=pt._fpf_odde_orig_forward: (
                            theirs if _below_floor() else ours
                        )(x)
            COUNTS["fpf_transition"] = {
                "version": getattr(FT, "__version__", "?"),
                "applied_modules": n,
                "variant": getattr(FT, "VARIANT", "?"),
                "word": TB.WORD,
            }
            COUNTS["transition_bind"] = TB.WORD
    if CFG["ZT"] or arm == "Z":
        import opendde.model.modules.pairformer as PF

        ids = set()
        for name, m in _scope_modules(model):
            for sub in m.modules():
                if isinstance(sub, PF.PairformerBlock):
                    ids.add(id(sub))
        _ZT_IDS.update(ids)
        weakref.finalize(model, _ZT_IDS.difference_update, ids)  # Another model's blocks may get these ids.
        cls = PF.PairformerBlock
        attr = "forward_source" if hasattr(cls, "forward_source") else "forward"
        if not getattr(getattr(cls, attr), "_odde_arm_t", False):
            _ORIG["zt@PairformerBlock"] = (cls, attr, getattr(cls, attr))
            setattr(cls, attr, make_zt_block_forward(getattr(cls, attr), _ZT_IDS, source=(attr == "forward_source")))
        COUNTS["zt_blocks"] = len(_ZT_IDS)
        COUNTS["zt_bind"] = attr
    _MODELS.add(model)
    COUNTS["bound_modules"] = [n for n, _ in _scope_modules(model)]


def stock_knobs(environ=None):
    """Parse the user's --triatt_kernel and --trimul_kernel overrides from ODDE_STOCK_KNOBS."""
    env = os.environ if environ is None else environ
    out = {}
    for tok in (env.get("ODDE_STOCK_KNOBS") or "").split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def install(arm=None, verbose=True, min_tokens=None, att_mode=None, trimul_mode=None, model=None):
    """Install the U (bf16 trunk) or Z (transpose-free update) patches and return COUNTS."""
    try:
        import opt_core as _oc

        # Import torch first so that cuEquivariance can find NVRTC.
        COUNTS["warm_imports"] = dict(
            _oc.warm_imports(
                libraries=("torch", "cuequivariance_ops_torch", "cuequivariance_torch"), origin="opendde:odde_arm_t"
            )
            or {}
        )
    except Exception as _e:  # noqa: BLE001
        COUNTS["warm_imports"] = {"error": repr(_e)[:120]}
    import torch

    arm = (arm or ("U" if os.environ.get("ODDE_ARM_U", "0") not in ("", "0") else "Z")).upper()
    assert arm in ("U", "Z"), arm
    att_mode = att_mode or "stock"
    trimul_mode = trimul_mode or CFG["TRIMUL_MODE"]
    if arm == "Z":
        att_mode = "stock"
        trimul_mode = "stock"
    if _triattn_bind() is not None:
        att_mode = "core_" + str(_triattn_bind().WORD)
    kn = stock_knobs()
    COUNTS["stock_knobs"] = dict(kn)
    if kn.get("triatt_kernel"):
        att_mode = "stock:stock_knob"
        COUNTS["att_aside"] = f"stock_knob:triatt_kernel={kn['triatt_kernel']}"
    if kn.get("trimul_kernel"):
        trimul_mode = "stock:stock_knob"
        COUNTS["trimul_aside"] = f"stock_knob:trimul_kernel={kn['trimul_kernel']}"
        CFG["U2_TRIMUL"] = False
        COUNTS["u2_trimul"] = False
    min_tokens = CFG["MIN_TOKENS"] if min_tokens is None else int(min_tokens)
    if COUNTS["installed"]:
        if COUNTS["arm"] == arm:
            return COUNTS
        remove()
    import opendde.model.triangular.layers as L
    import opendde.model.triangular.triangular as T
    import opendde.model.modules.pairformer as PF

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    cc = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else (0, 0)
    COUNTS.update(device=dev, cc=list(cc), min_tokens=min_tokens, att_mode=att_mode, trimul_mode=trimul_mode)
    if cc[0] < 8:
        _log(f"device {dev} cc {cc} is not supported (requires sm80 or newer). Using the original OpenDDE code.")
        return COUNTS
    if cc not in TESTED_CC:
        _log(
            f"WARNING device {dev} cc {cc} has not been tested. Tested GPUs: "
            f"{', '.join('sm%d%d (%s)' % (k[0], k[1], v) for k, v in sorted(TESTED_CC.items()))}."
        )
    if att_mode.startswith("core_"):
        orig = L.cuequivariance_triangular_attn
        if getattr(orig, "_odde_arm_t", False):
            orig = orig._orig
        new = make_attn(orig, min_tokens=min_tokens, att_mode=att_mode)
        _ORIG["att"] = (L, "cuequivariance_triangular_attn", orig)
        L.cuequivariance_triangular_attn = new
        for mn, m in list(sys.modules.items()):  # Also patch opendde modules that imported the function by value.
            if (
                mn
                and mn.startswith("opendde")
                and m is not L
                and getattr(m, "cuequivariance_triangular_attn", None) is orig
            ):
                setattr(m, "cuequivariance_triangular_attn", new)
                _ORIG[f"att@{mn}"] = (m, "cuequivariance_triangular_attn", orig)
    if trimul_mode == "fast":
        cls = T.TriangleMultiplicativeUpdate
        orig_f = cls.forward
        if getattr(orig_f, "_odde_arm_t", False):
            orig_f = orig_f._orig
        _ORIG["trimul"] = (cls, "forward", orig_f)
        cls.forward = make_trimul_forward(orig_f, min_tokens=min_tokens)
    import opendde.model.opendde as OM

    cls = OM.OpenDDE
    og = cls.get_pairformer_output
    if getattr(og, "_odde_arm_t", False):
        og = og._orig

    def get_pairformer_output(self, *a, _og=og, **kw):
        ifd = kw.get("input_feature_dict", a[0] if a else None)
        try:
            nt = None
            if isinstance(ifd, dict):
                for key in ("residue_index", "token_index", "asym_id"):
                    if key in ifd and hasattr(ifd[key], "shape"):
                        nt = int(ifd[key].shape[-1])
                        break
            STATE["n_token"] = 0 if _below_floor() else nt  # Zero selects the upstream kernels.
        except Exception:  # noqa: BLE001
            STATE["n_token"] = None
        _bump("inputs_seen", f"n_token={STATE['n_token']}")
        bind(self, COUNTS.get("arm"))
        return _og(self, *a, **kw)

    get_pairformer_output._odde_arm_t = True
    get_pairformer_output._orig = og
    _ORIG["gate@OpenDDE.get_pairformer_output"] = (cls, "get_pairformer_output", og)
    cls.get_pairformer_output = get_pairformer_output
    COUNTS["arm"] = arm
    if model is not None:
        bind(model, arm)
    COUNTS["installed"] = True
    COUNTS["arm"] = arm
    COUNTS["installed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if verbose:
        comp = []
        if arm == "U":
            comp.append(
                ("triattn:" + att_mode[5:] if att_mode.startswith("core_") else "attention=stock")
                + ("+TriMul:" + str(COUNTS.get("trimul_bind")) if COUNTS.get("trimul_bind") else "+TriMul:stock")
            )
        if arm == "Z" and att_mode.startswith("core_"):
            comp.append("triattn:" + att_mode[5:] + " (triangle attention through the exact opt_core kernels)")
        if arm == "U":
            comp += (
                ["bf16 pair stacks"]
                + (["cast-once+sep16-transition(U3)"] if CFG["U3"] else ["(U3 disabled)"])
                + (["TriMul through opt_core (U2)"] if CFG["U2_TRIMUL"] else [])
            )
        if CFG["ZT"] or arm == "Z":
            comp.append("Z transpose-free update (exact)")
        lab = (
            {
                "U": "bf16 trunk (Protenix default numerics), deterministic from run to run",
                "Z": "exact: transpose-free pair update only, output unchanged in deterministic runs",
            }[arm]
            + "; composition="
            + "+".join(comp)
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"ACTIVE v{__version__} ARM {arm} ({lab}{'' if arm == 'Z' else '; not exact'}): "
                f"attention={att_mode} trimul={trimul_mode} gate={min_tokens} tokens (smaller inputs use the "
                f"original kernels) device='{dev}' cc={cc}"
            )
    return COUNTS


def remove(verbose=True):
    """Restore patched attributes, remove hooks and print the counters."""
    n = 0
    if verbose and COUNTS.get("installed"):
        _report(prefix="COUNTS@remove ")
    for key, (owner, attr, orig) in list(_ORIG.items()):
        setattr(owner, attr, orig)
        _ORIG.pop(key, None)
        n += 1
    for h in _HOOKS:
        try:
            h.remove()
            n += 1
        except Exception:
            pass  # noqa: BLE001
    _HOOKS.clear()
    _MODELS.clear()
    STATE["in_scope"] = 0
    _ZT_IDS.clear()
    for pt in _U3_TR:
        try:
            if getattr(pt, "_fpf_odde_applied", False):
                orig = pt.__dict__.pop("_fpf_odde_orig_forward", None)
                pt.__dict__.pop("forward", None)
                pt._fpf_odde_applied = False
                n += 1
        except Exception:
            pass  # noqa: BLE001
    _U3_TR.clear()
    try:
        tb = _TMB["mod"]
        if tb:
            tb._PROV.clear()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass  # noqa: BLE001
    was = COUNTS.get("arm")
    COUNTS["installed"] = False
    COUNTS["arm"] = None
    if verbose and n:
        _log(f"REMOVED optimization {was}: {n} attributes restored to the original code")
    return COUNTS


def stats():
    out = json.loads(json.dumps(COUNTS, default=str))
    if _TMB["mod"]:
        try:
            out["trimul_prov"] = json.loads(json.dumps(_TMB["mod"].describe(), default=str))
        except Exception as e:  # noqa: BLE001
            out["trimul_prov"] = {"error": repr(e)[:200]}
    if _TB["mod"]:
        try:
            out["triattn"] = json.loads(json.dumps(_TB["mod"].describe(), default=str))
        except Exception as e:  # noqa: BLE001
            out["triattn"] = {"error": repr(e)[:200]}
    try:
        if "fpf_transition_odde" in sys.modules:
            out["fpf_transition_stats"] = json.loads(
                json.dumps(sys.modules["fpf_transition_odde"].describe(), default=str)
            )
    except Exception:
        pass  # noqa: BLE001
    return out


def reset_counts():
    for k in ("att_prov_calls", "att_stock_calls", "trimul_fast_calls", "trimul_stock_calls", "bf16_stack_calls"):
        COUNTS[k] = 0
    if _TB["mod"]:
        _TB["mod"].reset_counts()
    for k in ("att_stock_reasons", "trimul_stock_reasons", "att_dtypes", "errors", "inputs_seen"):
        COUNTS[k] = {}
    COUNTS["trimul_admission"] = {"checked": 0, "refused": 0, "first_refusal": None, "max_needed_gib": 0.0}


def _report(prefix="COUNTS "):
    try:
        line = json.dumps(stats(), default=str, sort_keys=True)
        if "att_last" in COUNTS["errors"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(prefix + line)
    except Exception:  # noqa: BLE001
        pass


atexit.register(lambda: _report("COUNTS@exit "))


def install_from_env(verbose=True):
    """Call install() for ODDE_ARM_U or ODDE_ARM_Z, if either is set."""
    if os.environ.get("ODDE_ARM_U", "0") not in ("", "0"):
        return install("U", verbose=verbose)
    if CFG["Z_ALONE"]:
        return install("Z", verbose=verbose)
    return COUNTS
