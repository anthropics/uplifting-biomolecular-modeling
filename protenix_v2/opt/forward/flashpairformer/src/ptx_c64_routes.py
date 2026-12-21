"""Run Protenix-v2's c = 64 template TriMul and triangle attention on opt_core kernels.

The TemplateEmbedder runs its own 2-block pairformer at c = 64. Calls from the other pair stacks,
which are c = 256, pass through to the previous implementation unchanged.

A call on a module with c_z == c_hidden == 64 on the library branch (triangle_multiplicative ==
'cuequivariance') goes through ONE `opt_core.trimul.Lever` (mode 'exact', provider
`by_word(weights_of, 'exact')`, min_tokens 101): the cell table's exact row for (cc, bf16, C64, H64,
N) — `native_exact` or the library's own op (opt_core.kernels.trimul TRIMUL_CELLS.json; the
residual `z + update` added like the library branch returns it) — bitwise == the stock op. This
holds only in exact mode, where calls with N <= 100 use the previous implementation, and is not
claimed here for N > 1200, or another precision or GPU.
"""

from __future__ import annotations

import functools
import importlib
import os
import sys
import threading

TAG = "ptx_c64_routes"
C64 = 64  # TemplateEmbedder TriMul: c_z == c_hidden == 64.
TRIATT_H, TRIATT_D = 2, 32  # Template triangle attention: 2 heads of dim 32.
TRIMUL_ENV, TRIATT_ENV = "PTX_TEMPL_TRIMUL", "PTX_TEMPL_TRIATT"
TRIMUL_WORDS = {"tmk3": ("exact", "templ_trimul_tmk3"), "esm": ("fast", "templ_trimul_esm")}
MODE_ENV = "PROTENIX_OPT"  # Kit mode, exported before this module is imported.
ARM_T_TIERS = ("fast", "big")
TIER_CORE = (0, 5, 86)  # Below this opt_core version, PTX_TEMPL_TRIMUL=esm falls back to ESM_KERNEL.
ESM_KERNEL = "opt_core.kernels.trimul_esm_shapes"
TRIATT_TIER = "fast"
TRIATT_BIND = "tier:" + TRIATT_TIER
TRIATT_CORE_PREFER = None
# Preferred kernels for each PTX_TEMPL_TRIATT value. None lets opt_core choose.
TRIATT_WORDS = {
    "core": TRIATT_CORE_PREFER,
    "native": ("triattn_native@v11",),
    "sm90a": ("cuda_sm90a",),
    "k2b": ("k2b",),
}
TRIATT_PREFER = TRIATT_WORDS["core"]
TRIATT_GATE_ENV = "PTX_T_MIN_TOKENS"  # Template attention calls below this token count keep the original op.
TRIMUL_MIN_TOKENS = 101  # cuEquivariance runs N <= 100 on its own torch code path.
MIN_CORE = (0, 5, 47)  # Oldest opt_core with the required TriMul and triangle-attention kernels.
OPS = ("trimul_out", "trimul_in")
STOCK_ROWS = ("cueq", "stock", "ds4sci", "sdpa")
_LOCK = threading.Lock()
STATE = {
    "applied": False,
    "trimul": "off",
    "trimul_lever": None,
    "trimul_bind": "none",
    "triatt": "off",
    "opt_core": None,
    "inner": {},
    "first": {},
    "trimul_passthrough": 0,
    "trimul_target": 0,
    "esm_rerouted": {},
    "triatt_served": {},
    "triatt_below_gate": 0,
    "triatt_min_tokens": 0,
    "triatt_prefer": TRIATT_PREFER,
    "triatt_stock_by_name": 0,
    "triatt_passthrough": 0,
    "triatt_rerouted": {},
    "triatt_errors": {},
    "triatt_shapes": {},
    "triatt_route": None,
    "triatt_bind": "none",
    "wrapped_over": None,
}
_TRIMUL_LEVER = None  # None when TriMul routing is off, so calls pass through unchanged.
_ESM_CACHE = {}
_INNER = {}  # Cache for _resolve_inner.
_INNER_SPEC = {}
_PRINTED = set()


def _say(msg: str) -> None:
    print(f"[{TAG}] {msg}", file=sys.stderr, flush=True)


def _bump(d: dict, k, n: int = 1) -> int:
    with _LOCK:
        d[k] = d.get(k, 0) + n
        return d[k]


def _tok(x) -> str:
    return str(x).replace(" ", "_").replace("\n", "_")[:160] or "none"


def prefer_token(prefer) -> str:
    return "+".join(prefer) if prefer else "none"


def version_tuple(v) -> tuple:
    """Parse the leading integer parts of a version string."""
    out = []
    for p in str(v or "").split("."):
        if not p.isdigit():
            break
        out.append(int(p))
    return tuple(out)


def core_ok(version) -> bool:
    return version_tuple(version)[: len(MIN_CORE)] >= MIN_CORE


def core_at(version, floor: tuple) -> bool:
    return version is not None and version_tuple(version)[: len(floor)] >= tuple(floor)


def tier_word(environ=None) -> str:
    """Return the kit mode if it is `fast` or `big`, else `fast`."""
    environ = os.environ if environ is None else environ
    m = str(environ.get(MODE_ENV, "") or "").strip().lower()
    return m if m in ARM_T_TIERS else "fast"


def arm_t_binding(core_version, environ=None) -> tuple:
    """Choose the TriMul implementation for PTX_TEMPL_TRIMUL=esm based on the opt_core version."""
    if core_at(core_version, TIER_CORE):
        return "tier", tier_word(environ)
    return "package", "trimul_esm_shapes(opt_core%s<%s:tier_rows_without_native)" % (
        core_version,
        ".".join(map(str, TIER_CORE)),
    )


def parse_inner(fpf_ops: str, me: str = __name__.rsplit(".", 1)[-1]) -> dict:
    """Map each TriMul op to its last FPF_OPS target other than this module."""
    inner = {op: "stock" for op in OPS}
    for item in (fpf_ops or "").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        name, target = item.split("=", 1)
        name, target = name.strip(), target.strip()
        if name in OPS and target.split(":", 1)[0].strip() not in (me, "ptx_c64_routes"):
            inner[name] = target
    return inner


def is_template_trimul(module, triangle_multiplicative) -> bool:
    """Return whether a TriMul module is a c = 64 template layer on the cuEquivariance branch."""
    return (
        getattr(module, "c_z", None) == C64
        and getattr(module, "c_hidden", None) == C64
        and triangle_multiplicative == "cuequivariance"
    )


def is_template_triatt(heads: int, head_dim: int) -> bool:
    """Return whether an attention call has the template shape, 2 heads x 32."""
    return int(heads) == TRIATT_H and int(head_dim) == TRIATT_D


def weights_of(m):
    return dict(
        ln_in_w=m.layer_norm_in.weight,
        ln_in_b=m.layer_norm_in.bias,
        w_ag=m.linear_a_g.weight,
        w_ap=m.linear_a_p.weight,
        w_bg=m.linear_b_g.weight,
        w_bp=m.linear_b_p.weight,
        ln_out_w=m.layer_norm_out.weight,
        ln_out_b=m.layer_norm_out.bias,
        w_o=m.linear_z.weight,
        w_og=m.linear_g.weight,
    )


_TRIATT_FAILED = set()  # Shapes whose attention kernel raised.


def _capturing() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _resolve_inner(op: str):
    """Return the wrapped FPF_OPS implementation for `op`, or None for the original forward."""
    if op in _INNER:
        return _INNER[op]
    spec = _INNER_SPEC.get(op, "stock")
    fn = None
    if spec != "stock":
        import importlib

        modpath, _, attr = spec.partition(":")
        fn = getattr(importlib.import_module(modpath.strip()), (attr or "fn").strip())
    _INNER[op] = fn
    return fn


def _stock(op: str):
    import fpf

    return fpf.original(op)


def _trimul_args(
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
    **rest,
):
    return z, mask, inplace_safe, _add_with_inplace, triangle_multiplicative, rest


def torch_cc(t):
    """Return the compute capability of a tensor's device, or (0, 0) off CUDA."""
    import torch

    return tuple(torch.cuda.get_device_capability(t.device)) if getattr(t, "is_cuda", False) else (0, 0)


def _esm_provider(weights_of):
    """Build the `esm` TriMul implementation.

    Calls that trimul_esm_shapes does not support fall back to the `exact` kernel.
    """
    import torch
    from opt_core import trimul as T

    KE = importlib.import_module(ESM_KERNEL)
    tmk3 = T.by_word(weights_of, "exact", name="trimul:exact")

    def _facts(call):
        z = call.z
        zz = z[0] if (z.dim() == 4 and int(z.shape[0]) == 1) else z
        w = weights_of(call.module)
        return (
            zz,
            tuple(torch.cuda.get_device_capability(z.device)) if z.is_cuda else (0, 0),
            str(zz.dtype).replace("torch.", ""),
            int(zz.shape[-1]),
            int(w["w_ap"].shape[0]),
            int(zz.shape[-2]),
        )

    def eligible(call):
        if not getattr(call.z, "is_cuda", False):
            raise T.Refused("device:%s" % getattr(getattr(call.z, "device", None), "type", "unknown"))
        zz, cc, dt, C, H, N = _facts(call)
        why = None
        if zz.dim() != 3:
            why = "batch:%s" % (tuple(call.z.shape)[:-3],)
        elif torch.is_grad_enabled() and call.z.requires_grad:
            why = "backward:forward_only"
        else:
            ok, word = KE.supported(cc, dt, C, H, N, batch=1)
            why = None if ok else str(word)
        if why is None:
            call.extra["c64_route"] = "esm"
            if prov.version is None:
                prov.version = str(getattr(KE, "__version__", None) or STATE["opt_core"].get("version"))
                prov.resolved_from = "core"
            return
        _bump(STATE["esm_rerouted"], _tok(why)[:60])
        n = sum(STATE["esm_rerouted"].values())
        if n == 1:
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say(
                    f"REROUTE trimul esm:{_tok(why)[:60]}, falling back to the exact kernel "
                    "(counted in esm_rerouted)"
                )
        tmk3.eligible(call)
        call.extra["c64_route"] = "tmk3"

    def fn(call):
        if call.extra.get("c64_route") == "tmk3":
            return tmk3.fn(call)
        z, mask = call.z, call.mask
        zz = z[0] if (z.dim() == 4 and int(z.shape[0]) == 1) else z
        N = int(zz.shape[-2])
        mm = mask
        if mm is not None and mm.dim() != 2 and mm.numel() == N * N:
            mm = mm.reshape(N, N)
        cache = _ESM_CACHE.setdefault((id(call.module), call.direction), {})
        try:
            out = KE.triangle_multiplication(
                zz,
                mm,
                direction=call.direction,
                weights=weights_of(call.module),
                residual=call.residual,
                levers=None,
                cache=cache,
            )
        except KE.Unsupported as e:
            raise T.Refused(("esm:%s" % getattr(e, "word", e)).replace(" ", "_")[:120]) from None
        return out if out.shape == z.shape else out.reshape(z.shape)

    prov = T.Provider("trimul_esm_shapes", fn, eligible, kernel="trimul_esm_shapes")
    return prov


def _make_trimul(op: str):
    direction = "outgoing" if op == "trimul_out" else "incoming"

    def provider(module, *a, **kw):
        inner = _resolve_inner(op)

        def found():
            f = inner if inner is not None else _stock(op)
            return f(module, *a, **kw)

        if _TRIMUL_LEVER is None:
            return found()
        try:
            z, mask, inplace_safe, add_inplace, tm, rest = _trimul_args(*a, **kw)
        except TypeError:
            _bump(STATE, "trimul_passthrough")
            return found()
        if rest or not is_template_trimul(module, tm):
            _bump(STATE, "trimul_passthrough")
            return found()
        from opt_core.kernels.trimul import call_precision

        # Under bf16 autocast some kernels would round z itself, so run upstream.
        if str(z.dtype) == "torch.float32" and call_precision(z)[0] == "f32z_bf16":
            return _stock(op)(module, *a, **kw)
        _bump(STATE, "trimul_target")
        from opt_core import trimul as T

        # True when inplace_safe and add_inplace are set, because the library branch returns z +
        # update exactly then, else the bare update: the row fuses the same add.
        residual = bool(inplace_safe is True and add_inplace)
        call = T.Call(module, z, mask, direction, residual=residual, orig=found)
        out = _TRIMUL_LEVER.serve(call)
        if direction not in STATE["first"] and not _capturing():
            with _LOCK:
                if direction not in STATE["first"]:
                    try:
                        from opt_core.kernels import trimul as KT

                        sel = call.extra.get("trimul_selection")
                        if call.extra.get("c64_route") == "esm":
                            KE = importlib.import_module(ESM_KERNEL)
                            ec = KE.select_cell(
                                tuple(torch_cc(z)),
                                str(z.dtype).replace("torch.", ""),
                                int(z.shape[-1]),
                                int(weights_of(module)["w_ap"].shape[0]),
                                int(z.shape[-2]),
                                direction,
                            )
                            row, cell, desc = (
                                "trimul_esm_shapes",
                                ec.get("key"),
                                "trimul_esm_shapes "
                                + (KE.describe_cell(ec) if hasattr(KE, "describe_cell") else str(ec.get("key"))),
                            )
                        else:
                            row, cell, desc = (
                                getattr(sel, "row", None),
                                getattr(sel, "cell", None),
                                (
                                    KT.describe(sel)
                                    if sel is not None
                                    else "none(the arm's forward served: see fallback_by)"
                                ),
                            )
                        STATE["first"][direction] = f = {
                            "N": int(z.shape[-2]),
                            "C": int(z.shape[-1]),
                            "dtype": str(z.dtype).replace("torch.", ""),
                            "residual": residual,
                            "mask": None if mask is None else list(mask.shape),
                            "row": row,
                            "cell": cell,
                            "selection": desc,
                        }
                        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                            _say(
                                f"FIRST trimul {direction} N={f['N']} C={f['C']} dtype={f['dtype']} "
                                f"residual={residual} mask={f['mask']} selection=[{f['selection']}]"
                            )
                    except Exception as e:  # noqa: BLE001
                        STATE["first"][direction] = {"error": repr(e)}
                        _say(f"FIRST trimul {direction} details unavailable: {e!r}")
        return out

    provider.__name__ = provider.__qualname__ = op
    provider._ptx_c64 = True
    return provider


trimul_out = _make_trimul("trimul_out")
trimul_in = _make_trimul("trimul_in")


def _trimul_line() -> str:
    from opt_core import report as R

    lever_name = STATE.get("trimul_lever") or "templ_trimul_tmk3"
    if _TRIMUL_LEVER is None:
        why = STATE["trimul"] if str(STATE["trimul"]).startswith("aside:") else f"word:{STATE['trimul']}"
        return R.lever_line(
            TAG,
            "F2.trimul",
            "skipped",
            reason=_tok(why),
            impl="none",
            origin="core",
            bind=STATE.get("trimul_bind", "none"),
            lever=lever_name,
            c256_inner=STATE["trimul_passthrough"],
        )
    rr = ",".join(f"{k}:{v}" for k, v in sorted(STATE["esm_rerouted"].items())) or "none"
    return (
        _TRIMUL_LEVER.line()
        + " "
        + R.kv(
            ("word", STATE["trimul"]),
            ("bind", STATE.get("trimul_bind", "none")),
            ("esm_rerouted", rr),
            ("lever", lever_name),
            ("c256_inner", STATE["trimul_passthrough"]),
        )
    )


def _install_triatt(word: str, prefer, min_tokens: int) -> str:
    """Wrap Protenix's cuEquivariance triangle attention to run template calls on opt_core."""
    import torch
    from opt_core.kernels import triattn as KA
    import protenix.model.triangular.layers as TL

    tier = tier_word()
    STATE["triatt_tier"] = tier
    prev = TL.cuequivariance_triangular_attn
    if getattr(prev, "_ptx_c64", None):
        return word
    STATE["wrapped_over"] = (
        f"{getattr(prev, '__module__', '?')}:{getattr(prev, '__qualname__', getattr(prev, '__name__', '?'))}"
    )

    def stock(q, k, v, bias, mask=None, scale=None):
        return prev(q, k, v, bias, mask, scale)

    def _shape_out(out, q, v):
        """Return five axes, as the library does.

        Upstream drops the first axis, so with four axes it would take pair row 0 for every row.
        """
        return out.reshape(-1, *q.shape[-4:-1], v.shape[-1])

    def serve(q, k, v, bias, mask, scale):
        """Run attention on opt_core, switching kernels for this process if one rejects a call."""
        route = STATE["triatt_route"] or {"word": tier, "prefer": prefer}
        for _ in range(6):
            if route["word"] in STOCK_ROWS:
                _bump(STATE, "triatt_stock_by_name")
                return stock(q, k, v, bias, mask, scale), route["word"]
            try:
                out = KA.triangle_attention(
                    q, k, v, bias, mask=mask, scale=scale, word=route["word"], prefer=route["prefer"], stock=stock
                )
                return _shape_out(out, q, v), None
            except KA.Refusal as r:
                nxt = str(getattr(r, "fallback", None) or "cueq")
                key = f"{getattr(r, 'row', '?')}:{_tok(getattr(r, 'kind', '?'))}->{nxt}"
                if _bump(STATE["triatt_rerouted"], key) == 1 and not _capturing():
                    _say(
                        f"REROUTE triatt {key} ({_tok(getattr(r, 'detail', '') or r)[:200]}). Using the fallback for "
                        "the rest of this process."
                    )
                route = {"word": nxt, "prefer": None}
                STATE["triatt_route"] = route
        _bump(STATE, "triatt_stock_by_name")
        return stock(q, k, v, bias, mask, scale), "reroute_chain"

    @functools.wraps(prev)  # Copy prev's attributes, which other patches check to avoid wrapping twice.
    def site(q, k, v, bias, mask=None, scale=None, *a, **kw):
        if a or kw:
            _bump(STATE, "triatt_passthrough")
            return prev(q, k, v, bias, mask, scale, *a, **kw)
        try:
            H, S, D = int(q.shape[-3]), int(q.shape[-2]), int(q.shape[-1])
        except Exception:  # noqa: BLE001
            _bump(STATE, "triatt_passthrough")
            return prev(q, k, v, bias, mask, scale)
        if not is_template_triatt(H, D):
            _bump(STATE, "triatt_passthrough")
            return prev(q, k, v, bias, mask, scale)
        if S < min_tokens:
            _bump(STATE, "triatt_below_gate")
            return prev(q, k, v, bias, mask, scale)
        _bump(STATE["triatt_shapes"], shape := f"{S}x{H}x{D}/{str(q.dtype).replace('torch.', '')}")
        if shape in _TRIATT_FAILED:
            return prev(q, k, v, bias, mask, scale)
        try:
            out, stock_row = serve(q, k, v, bias, mask, scale)
        except Exception as e:  # noqa: BLE001  # Fall back to the original on error, but let out-of-memory propagate.
            from opt_core import lost
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            lost.raise_if_from_a_signal(e)
            _bump(STATE["triatt_errors"], type(e).__name__)
            # Ignore errors during graph capture. A broken kernel already failed in the run before it.
            if not _capturing():
                if "out of memory" not in str(e).lower().replace("_", " "):  # Memory may be free next time.
                    _TRIATT_FAILED.add(shape)
                lost.go_on("[protenix-opt]", tier, {"templ_triatt_core": e})
            return prev(q, k, v, bias, mask, scale)
        if stock_row is not None:
            return out
        _bump(STATE["triatt_served"], label(q, D, H, S, bias, mask))
        return out

    _SEL = {}

    def label(q, D, H, S, bias, mask) -> str:
        """Return the kernel that opt_core selects for this call."""
        route = STATE["triatt_route"] or {"word": tier, "prefer": prefer}
        key = (S, str(q.dtype), route["word"], route["prefer"])
        row = _SEL.get(key)
        if row is None:
            try:
                sel = KA.select(
                    torch.cuda.get_device_capability(q.device),
                    q.dtype,
                    D,
                    H,
                    S,
                    word=route["word"],
                    prefer=route["prefer"],
                )
                row = _SEL[key] = str(sel.row)
                if STATE["first"].get("triatt") is None and not _capturing():
                    STATE["first"]["triatt"] = f = {
                        "S": S,
                        "H": H,
                        "D": D,
                        "q": str(q.dtype).replace("torch.", ""),
                        "bias": str(bias.dtype).replace("torch.", ""),
                        "mask": None if mask is None else list(mask.shape),
                        "q_shape": list(q.shape),
                        "row": sel.row,
                        "cell": sel.cell,
                        "selection": KA.describe(sel),
                    }
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _say(
                            f"FIRST triatt S={S} H={H} D={D} q={f['q']} bias={f['bias']} mask={f['mask']} "
                            f"row={sel.row} selection=[{f['selection']}]"
                        )
            except Exception as e:  # noqa: BLE001
                row = _SEL[key] = _tok(f"{route['word']}?{type(e).__name__}")
                if STATE["first"].get("triatt") is None and not _capturing():
                    STATE["first"]["triatt"] = {"error": repr(e), "row": None}
                    _say(f"FIRST triatt details unavailable: {e!r}")
        return row

    site._ptx_c64 = True
    site.__wrapped__ = prev
    TL.cuequivariance_triangular_attn = site
    return word


def _triatt_line() -> str:
    from opt_core import report as R

    st = STATE["triatt"]
    served = sum(STATE["triatt_served"].values())
    errs = sum(STATE["triatt_errors"].values())
    pairs = [
        ("served", served),
        ("stock_by_name", STATE["triatt_stock_by_name"]),
        ("rerouted", ",".join(f"{k}:{v}" for k, v in sorted(STATE["triatt_rerouted"].items())) or "none"),
        ("errors", ",".join(f"{k}:{v}" for k, v in sorted(STATE["triatt_errors"].items())) or "none"),
        ("passthrough", STATE["triatt_passthrough"]),
        ("min_tokens", STATE["triatt_min_tokens"]),
        ("below_min_tokens", STATE["triatt_below_gate"]),
        ("shapes", ",".join(f"{k}:{v}" for k, v in sorted(STATE["triatt_shapes"].items())) or "none"),
        ("word", st if st in TRIATT_WORDS else "none"),
        ("prefer", prefer_token(STATE["triatt_prefer"])),
        ("bind", STATE.get("triatt_bind", "none")),
        ("gate", "refused" if errs else "ok"),
        ("lever", "templ_triatt_core"),
    ]
    impl = (
        "triattn:" + ("+".join(sorted(STATE["triatt_served"])) or "none") + "@" + STATE.get("triatt_tier", TRIATT_TIER)
    )
    if st in TRIATT_WORDS:
        return R.lever_line(TAG, "F1.flash_triatt", "on", *pairs, impl=impl, origin="core")
    why = st if str(st).startswith("aside:") else f"word:{st}"
    return R.lever_line(TAG, "F1.flash_triatt", "skipped", *pairs, reason=_tok(why), impl=impl, origin="core")


def apply(environ=None) -> dict:
    """Enable template TriMul and triangle-attention kernels from environment settings.

    Idempotent.
    """
    global _TRIMUL_LEVER
    environ = os.environ if environ is None else environ
    if STATE.get("applied"):
        return STATE
    STATE["applied"] = True
    _INNER_SPEC.update(parse_inner(environ.get("FPF_OPS", "")))
    STATE["inner"] = dict(_INNER_SPEC)
    w_tm, w_ta = environ.get(TRIMUL_ENV, ""), environ.get(TRIATT_ENV, "")
    core_v, core_f = None, None
    try:
        import opt_core

        core_v, core_f = getattr(opt_core, "__version__", "0"), getattr(opt_core, "__file__", "?")
    except Exception as e:  # noqa: BLE001
        core_v, core_f = None, f"import-failed:{e!r}"
    STATE["opt_core"] = {"version": core_v, "file": core_f, "min": ".".join(map(str, MIN_CORE))}
    aside = (
        None if (core_v is not None and core_ok(core_v)) else f"aside:opt_core{core_v}<{'.'.join(map(str, MIN_CORE))}"
    )
    if not w_tm:
        STATE["trimul"] = "off"
    elif w_tm not in TRIMUL_WORDS:
        STATE["trimul"] = f"aside:unknown_word:{_tok(w_tm)}"
    elif aside:
        STATE["trimul"] = aside
    else:
        try:
            from opt_core import trimul as T

            mode_w, lever_name = TRIMUL_WORDS[w_tm]
            if w_tm == "esm":
                kind, word = arm_t_binding(core_v, environ)
                if kind == "tier":
                    prov = T.by_word(weights_of, word, name=f"trimul:{word}")
                    STATE["trimul_bind"] = f"tier:{word}"
                else:
                    prov = _esm_provider(weights_of)
                    STATE["trimul_bind"] = "package:trimul_esm_shapes"
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        _say(
                            f"templ_trimul_esm is using the {ESM_KERNEL} package directly: {word} (kernel selection "
                            f"by mode requires opt_core {'.'.join(map(str, TIER_CORE))} or later)"
                        )
            else:
                prov = T.by_word(weights_of, mode_w, name=f"trimul:{mode_w}")
                STATE["trimul_bind"] = f"tier:{mode_w}"
            _TRIMUL_LEVER = T.Lever(
                TAG, mode_w, provider=prov, min_tokens=TRIMUL_MIN_TOKENS, expected=("mode_stock", "below_min_tokens")
            )
            STATE["trimul"], STATE["trimul_lever"] = w_tm, lever_name
        except Exception as e:  # noqa: BLE001
            STATE["trimul"] = f"aside:{type(e).__name__}:{_tok(e)[:80]}"
    if not w_ta:
        STATE["triatt"] = "off"
    elif w_ta not in TRIATT_WORDS:
        STATE["triatt"] = f"aside:unknown_word:{_tok(w_ta)}"
    elif aside:
        STATE["triatt"] = aside
    else:
        try:
            STATE["triatt_prefer"] = TRIATT_WORDS[w_ta]
            try:
                STATE["triatt_min_tokens"] = max(0, int(environ.get(TRIATT_GATE_ENV, "") or 0))
            except ValueError:
                STATE["triatt_min_tokens"] = 0
            STATE["triatt"] = _install_triatt(w_ta, TRIATT_WORDS[w_ta], STATE["triatt_min_tokens"])
            STATE["triatt_bind"] = "tier:" + STATE.get("triatt_tier", TRIATT_TIER)
        except Exception as e:  # noqa: BLE001
            STATE["triatt"] = f"aside:{type(e).__name__}:{_tok(e)[:80]}"
    for k in ("trimul", "triatt"):
        if str(STATE[k]).startswith("aside:"):
            _say(
                f"{'templ_trimul_tmk3' if k == 'trimul' else 'templ_triatt_core'} skipped: {STATE[k][6:]}. "
                "Falling back to this mode's default implementation."
            )
    try:
        from opt_core import report as R

        if w_tm:
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                R.register_exit_tally(TAG + "/F2.trimul", _trimul_line)
        if w_ta:
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                R.register_exit_tally(TAG + "/F1.flash_triatt", _triatt_line)
    except Exception:  # noqa: BLE001
        pass
    try:
        LEV = sys.modules.get("ptx_trunk2_levers")
        if LEV is not None and isinstance(getattr(LEV, "_STATS", None), dict):
            LEV._STATS["c64_routes"] = STATE
    except Exception:  # noqa: BLE001
        pass
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _say(
            f"APPLIED trimul={STATE['trimul']} bind={STATE['trimul_bind']} triatt={STATE['triatt']} "
            f"inner_out={_INNER_SPEC.get('trimul_out')} inner_in={_INNER_SPEC.get('trimul_in')} "
            f"trimul_min_tokens={TRIMUL_MIN_TOKENS} triatt_min_tokens={STATE['triatt_min_tokens']} "
            f"prefer={prefer_token(STATE['triatt_prefer'])} triatt_bind={STATE['triatt_bind']} "
            f"opt_core={core_v}@{core_f} wrapped_over={STATE['wrapped_over']}"
        )
    return STATE


def report() -> dict:
    """Return routing state and counters as plain data."""
    out = {k: v for k, v in STATE.items()}
    out["trimul_census"] = _TRIMUL_LEVER.census() if _TRIMUL_LEVER is not None else None
    return out


# Apply at import, since the kit loads this module through FPF_OPS.
if os.environ.get("PTX_C64_ROUTES_NO_AUTOAPPLY", "") != "1":
    apply()
