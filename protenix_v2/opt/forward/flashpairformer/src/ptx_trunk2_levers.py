# Parts are from several files in Protenix's protenix/model/.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): the trunk's layers can call faster
# kernels.
"""Optional trunk optimizations for Protenix v2, applied by monkeypatching.

All are off by default. Call apply_from_env() before the model runs. Options include:

    PTX_T1_TRANS=fused  Fuse SiLU and multiply in the eval Transition into one Triton kernel with upstream's rounding. The exp implementation may differ (libdevice's vs. ATen's, both CUDA expf). Follows primitives.Transition.forward.
    PTX_TRANSITION=exact|fast|big  Send eval Transition calls and the in-block pair transition to opt_core.kernels.transition.
    PTX_T2_NOCOPY=fused  Patch triangular.layers.Attention._prep_qkv to compute q, k and v for cuEquivariance triangle attention with one concatenated GEMM and one head-major copy.
    PTX_T2_NOCOPY=samegemm  Keep upstream's three GEMMs, so q, k and v match bitwise, and make one head-major copy of each. cuEquivariance makes these copies anyway, so this is only a control. Output bits and speed should not change.
"""

from opt_core.oom import is_oom
import os, sys, ast, math
import torch
import torch.nn.functional as F
import ptx_transition_core as _TRC

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _ld
    except Exception:
        try:
            from triton.language.extra.cuda import libdevice as _ld
        except Exception:
            _ld = None
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False

if _HAS_TRITON:
    _HAS_LD = tl.constexpr(_ld is not None)

    @triton.jit
    def _silu_mul_kernel(A, B, OUT, n_elem, BLOCK: tl.constexpr, ROUND_SILU: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elem
        a = tl.load(A + offs, mask=m, other=0.0)
        b = tl.load(B + offs, mask=m, other=0.0)
        af = a.to(tl.float32)
        # ATen's SiLU on reduced-precision input computes x / (1 + exp(-x)) in fp32, as in ActivationSiluKernel.cu.
        if _HAS_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        sv = af / (1.0 + e)
        if ROUND_SILU:
            sv = sv.to(a.dtype).to(tl.float32)  # Round to the input dtype, as upstream's in-place F.silu does.
        h = b.to(tl.float32) * sv  # Multiply in fp32 and round once, as ATen's bf16 mul does.
        tl.store(OUT + offs, h.to(a.dtype), mask=m)

    @triton.jit
    def _silu_mul_2d_kernel(A, B, OUT, NC, sa, sb, so, BLOCK_N: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        cols = cb * BLOCK_N + tl.arange(0, BLOCK_N)
        m = cols < NC
        a = tl.load(A + row * sa + cols, mask=m, other=0.0)
        b = tl.load(B + row * sb + cols, mask=m, other=0.0)
        af = a.to(tl.float32)
        if _HAS_LD:
            e = _ld.exp(-af)
        else:
            e = tl.exp(-af)
        sv = af / (1.0 + e)
        sv = sv.to(a.dtype).to(tl.float32)
        h = b.to(tl.float32) * sv
        tl.store(OUT + row * so + cols, h.to(a.dtype), mask=m)

    @triton.jit
    def _gate_out_kernel(
        O, G, OUT, J, H, D: tl.constexpr, so_i, so_h, so_j, sg_i, sg_j, BLOCK_J: tl.constexpr, HD_P2: tl.constexpr
    ):
        # O is [I, H, J, D] and G is [I, J, H*D].
        #     OUT[i, j, h*D + d] = O[i, h, j, d] * sigmoid(G[i, j, h*D + d])
        # The sigmoid is rounded to G's dtype, as upstream does.
        i = tl.program_id(0).to(tl.int64)
        jb = tl.program_id(1)
        js = jb * BLOCK_J + tl.arange(0, BLOCK_J).to(tl.int64)
        c = tl.arange(0, HD_P2)
        h = c // D
        d = c - h * D
        jm = js < J
        cm = c < H * D
        m2 = jm[:, None] & cm[None, :]
        o_off = i * so_i + h[None, :].to(tl.int64) * so_h + js[:, None] * so_j + d[None, :]
        g_off = i * sg_i + js[:, None] * sg_j + c[None, :]
        o = tl.load(O + o_off, mask=m2, other=0.0)
        g = tl.load(G + g_off, mask=m2, other=0.0)
        gf = g.to(tl.float32)
        if _HAS_LD:
            e = _ld.exp(-gf)
        else:
            e = tl.exp(-gf)
        # Follows ATen's sigmoid: 1 / (1 + exp(-x)) in fp32, rounded to bf16.
        sg = (1.0 / (1.0 + e)).to(g.dtype).to(tl.float32)
        r = o.to(tl.float32) * sg
        out_off = (i * J + js[:, None]) * (H * D) + c[None, :]
        tl.store(OUT + out_off, r.to(o.dtype), mask=m2)

    @triton.jit
    def _gate_out_kernel2(
        O, G, OUT, J, so_i, so_h, so_j, sg_i, sg_j, H: tl.constexpr, D: tl.constexpr, BLOCK_J: tl.constexpr
    ):
        i = tl.program_id(0).to(tl.int64)
        jb = tl.program_id(1)
        js = jb * BLOCK_J + tl.arange(0, BLOCK_J).to(tl.int64)
        d = tl.arange(0, D)
        jm = js < J
        for h in tl.static_range(H):
            o = tl.load(O + i * so_i + h * so_h + js[:, None] * so_j + d[None, :], mask=jm[:, None], other=0.0)
            g = tl.load(G + i * sg_i + js[:, None] * sg_j + h * D + d[None, :], mask=jm[:, None], other=0.0)
            gf = g.to(tl.float32)
            if _HAS_LD:
                e = _ld.exp(-gf)
            else:
                e = tl.exp(-gf)
            sg = (1.0 / (1.0 + e)).to(g.dtype).to(tl.float32)
            r = o.to(tl.float32) * sg
            tl.store(OUT + (i * J + js[:, None]) * (H * D) + h * D + d[None, :], r.to(o.dtype), mask=jm[:, None])

    @triton.jit
    def _swap_mid_copy(X, Y, I, J, C, sxb, sxi, sxj, syb, syi, syj, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        pid = tl.program_id(0)
        b = tl.program_id(1)
        r = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        n_rows = I.to(tl.int64) * J
        rm = r < n_rows
        j = r // I
        i = r - j * I
        xoff = b.to(tl.int64) * sxb + i * sxi + j * sxj
        yoff = b.to(tl.int64) * syb + i * syi + j * syj
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            cm = cc < C
            m2 = rm[:, None] & cm[None, :]
            v = tl.load(X + xoff[:, None] + cc[None, :], mask=m2)
            tl.store(Y + yoff[:, None] + cc[None, :], v, mask=m2)


_STATS = {"t1_calls": 0, "t1_fallback": 0, "t2_calls": 0, "t2_mode": None, "t1_mode": None, "applied": []}

_ARCH = {}


def gpu_arch(device=None) -> str:
    idx = (
        torch.device(device).index
        if device is not None and torch.device(device).index is not None
        else torch.cuda.current_device()
    )
    a = _ARCH.get(idx)
    if a is None:
        mj, mn = torch.cuda.get_device_capability(idx)
        a = {(8, 0): "sm80", (8, 6): "sm86", (8, 9): "sm89", (9, 0): "sm90", (10, 0): "sm100", (12, 0): "sm120"}.get(
            (mj, mn), f"sm{mj}{mn}"
        )
        _ARCH[idx] = a
    return a


_ARCH_VERIFIED_BLK2 = {"sm90"}  # GPU architectures that may use the PTX_BLK=2 path.
# Load per-arch settings from CELLS.json, if it exists.
_TRIATT_MIN_TOKENS = {}
try:
    _cells_path = os.environ.get("FPF_CELLS_JSON") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CELLS.json"
    )
    if os.path.exists(_cells_path):
        import json as _json

        with open(_cells_path) as _fh:
            _CELLS = _json.load(_fh)
        try:
            import triton as _tr

            _tv = ".".join(_tr.__version__.split(".")[:2])
            _ov = (_CELLS.get("by_triton") or {}).get(_tv)
            if _ov:
                if "blk2_arch" in _ov:
                    _CELLS["blk2_arch"] = list(_ov["blk2_arch"])
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    print(
                        f"[FPF] CELLS.json: triton {_tv} overlay applied ({sorted(k for k in _ov)})",
                        file=sys.stderr,
                        flush=True,
                    )
        except Exception as _e:
            print(f"[FPF] CELLS.json: triton overlay skipped: {_e!r}", file=sys.stderr, flush=True)
        _ARCH_VERIFIED_BLK2 |= set(_CELLS.get("blk2_arch", []))
        _TRIATT_MIN_TOKENS.update(
            {str(_a): int(_v) for _a, _v in (_CELLS.get("blk2_triatt_min_tokens") or {}).items() if int(_v) > 0}
        )
        # Use opt_core.attn.pair_fused's per-arch prologue and epilogue configs, not its defaults.
        try:
            from opt_core.attn import pair_fused as _PFC

            try:
                import triton as _trc

                _tvc = ".".join(_trc.__version__.split(".")[:2])
            except Exception:
                _tvc = "*"
            _ARCHW = {"8.0": "sm80", "9.0": "sm90", "10.0": "sm100", "10.3": "sm103", "12.0": "sm120"}
            for _sec, _var, _kf in (
                ("prologue", "v3", lambda a: (256, 256, a)),
                ("epilogue", "v2", lambda a: (256, 8, 32, a)),
            ):
                _rows = {}
                for _ccw, _aw in _ARCHW.items():
                    _dc = _PFC.lookup_cell("fpf", _sec, (256, 8, 32), variant=_var, stack=(_ccw, _tvc))
                    if (
                        _dc.row is not None
                        and str(_dc.served_by).startswith(_ccw + "|")
                        and isinstance(_dc.row.get("cfg"), dict)
                    ):
                        _rows[str(_kf(_aw))] = dict(_dc.row["cfg"])
                if _rows:
                    _CELLS[_sec] = {**_rows, **(_CELLS.get(_sec) or {})}
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    "[FPF] CELLS: loaded tuned prologue/epilogue configurations from opt_core.attn.pair_fused "
                    f"(triton {_tvc}): prologue={sorted(_CELLS.get('prologue', {}))} "
                    f"epilogue={sorted(_CELLS.get('epilogue', {}))}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as _e:
            print(
                f"[FPF] CELLS: could not read the tuned prologue/epilogue configurations ({_e!r}). The bundled "
                "kernels will use their built-in configurations.",
                file=sys.stderr,
                flush=True,
            )
        for _mod, _attr in (("fpf_triatt_pro.prologue", "PINNED_CONFIG"), ("fpf_triatt_epi.epilogue", "PINNED_CONFIG")):
            _tab = _CELLS.get(_mod.split(".")[-1].replace("prologue", "prologue").split("_")[-1], None) or _CELLS.get(
                _mod, None
            )
            if _tab:
                try:
                    import importlib as _il

                    _m = _il.import_module(_mod)
                    _T = getattr(_m, _attr)
                    for _k, _cfg in _tab.items():
                        _key = tuple(ast.literal_eval(_k)) if isinstance(_k, str) else tuple(_k)
                        _T[_key] = _cfg
                except Exception as _e:
                    print(
                        f"[FPF] CELLS.json: could not merge tuned configurations for {_mod}: {_e!r}",
                        file=sys.stderr,
                        flush=True,
                    )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[FPF] CELLS.json loaded: blk2_arch={sorted(_ARCH_VERIFIED_BLK2)}"
                + (f" blk2_triatt_min_tokens={dict(sorted(_TRIATT_MIN_TOKENS.items()))}" if _TRIATT_MIN_TOKENS else ""),
                file=sys.stderr,
                flush=True,
            )
except Exception as _e:
    print(f"[FPF] CELLS.json ignored: {_e!r}", file=sys.stderr, flush=True)
_ONCE = set()


def _say_once(key, line):
    if key not in _ONCE:
        _ONCE.add(key)
        print(line, flush=True)
        _STATS.setdefault("portability_lines", []).append(line)


def _triatt_below_floor(z):
    """Return True if z has fewer tokens than this arch's minimum for fused triangle attention."""
    if not _TRIATT_MIN_TOKENS:
        return False
    arch = gpu_arch(z.device)
    floor = _TRIATT_MIN_TOKENS.get(arch, 0)
    if not floor:
        return False
    _STATS["blk2_triatt_min_tokens"] = floor
    _STATS.setdefault("blk_triatt_below_tokens", 0)
    n = int(z.shape[-2])
    if n >= floor:
        return False
    _STATS["blk_triatt_below_tokens"] += 1
    if ("triatt_floor", arch) not in _ONCE:
        _ONCE.add(("triatt_floor", arch))
        line = (
            f"[FPF] BLK: using the original triangle attention below {floor} tokens on gpu_arch={arch} (first seen at "
            f"N_token={n}). On this GPU, the fused version is not known to give identical output below that size "
            "(blk2_triatt_min_tokens in CELLS.json)."
        )
        _STATS.setdefault("triatt_floor_lines", []).append(line)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(line, flush=True)
    return True


def report():
    try:
        import sys as _s

        _lnc = _s.modules.get("protenix_ptx_ln_core")
        if _lnc is not None and _lnc.report()["installed"]:
            _STATS["ln_core"] = _lnc.report()
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(_lnc.summary_line(), file=sys.stderr, flush=True)
    except Exception as _e:
        _STATS["ln_core_err"] = repr(_e)
    try:
        _STATS["xl"] = _xl_ledger()
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print("[FPF] XLMEM " + " ".join(f"{k}={v}" for k, v in _STATS["xl"].items()), file=sys.stderr, flush=True)
    except Exception as _e:
        _STATS["xl_err"] = repr(_e)
    try:
        import sys as _s

        m = _s.modules.get("ptx_trimul_routes")
        if m is not None:
            _STATS["trimul_routes"] = m.report()
        e = _s.modules.get("fpf_triatt_epi.epilogue")
        if e is not None:
            _STATS["fpf_epi_stats"] = dict(getattr(e, "_STATS", {}))
        p = _s.modules.get("fpf_triatt_pro.prologue")
        if p is not None:
            _STATS["fpf_pro_stats"] = dict(getattr(p, "STATS", getattr(p, "_STATS", {})) or {})
    except Exception as _e:
        _STATS["report_err"] = repr(_e)
    try:
        _SN = sys.modules.get("fpf_smalln")  # Don't import fpf_smalln here, since report() may run at exit.
        if _SN is None:
            raise LookupError("fpf_smalln not loaded")
        _c = getattr(_SN, "COUNTS", {}) or {}
        _STATS["blk_att_served"] = {
            "k2b": _c.get("att_k2b_calls"),
            "cueq": _c.get("att_cueq_calls"),
            "routed_to_tier2_branch": _STATS.get("blk_att_k2b_routed", 0),
        }
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[FPF] attention core: routed_to_tier2_branch={_STATS.get('blk_att_k2b_routed', 0)} (calls "
                f"sent to the fast code path), k2b={_c.get('att_k2b_calls')} cueq={_c.get('att_cueq_calls')} "
                "(calls run by each kernel)",
                file=sys.stderr,
                flush=True,
            )
    except Exception:
        if _STATS.get("blk_att_k2b_routed"):
            _STATS["blk_att_served"] = {
                "k2b": _STATS.get("blk_att_k2b_routed"),
                "cueq": None,
                "routed_to_tier2_branch": _STATS.get("blk_att_k2b_routed"),
                "note": "fpf_smalln not loaded, so all calls sent to the fast code path are counted as k2b",
            }
    try:
        if _DXA_REPORT is not None:
            _STATS["dit_attn_exact"] = _DXA_REPORT()
    except Exception as _e:
        _STATS["dit_attn_exact"] = {"report_error": repr(_e)}
    try:
        if _TXA_REPORT is not None:
            _STATS["triatt_exact"] = _TXA_REPORT()
    except Exception as _e:  # noqa: BLE001
        _STATS["triatt_exact"] = {"report_error": repr(_e)}
    try:
        _STATS["transition_core"] = _TRC.report()
    except Exception as _e:  # noqa: BLE001
        _STATS["transition_core"] = {"report_error": repr(_e)}
    return dict(_STATS)


# Guard for replacing several GEMMs with one GEMM on concatenated weights.
#
# Each output element is the same dot product. Its fp32 accumulation is bitwise identical if cuBLAS
# uses the same kernel and K split for N=sum(N_i) as for N=N_i. Whether it does depends on its
# heuristics for this GPU and library version.
#
# The first call for each (module class, M, K, N_parts, dtype) computes both results and compares
# them with torch.equal. If they differ, that shape falls back to upstream's separate GEMMs for the
# rest of the process and is counted in the report.
_CAT_OK = {}


def catgemm_exact(key, fused_parts, stock_fn):
    """Return whether the fused GEMM outputs may be used for `key`."""
    ok = _CAT_OK.get(key)
    if ok is None:
        if os.environ.get("PTX_CATGEMM_GUARD", "1") == "0":
            ok = True
        else:
            ref = stock_fn()
            ok = all(torch.equal(f, r) for f, r in zip(fused_parts, ref))
            _CAT_LAST[key] = ref
            _STATS.setdefault("catgemm_guard", {})[str(key)] = bool(ok)
        _CAT_OK[key] = ok
    return ok


_CAT_LAST = {}
_T1_KERNEL = None


def _build_t1_kernel():
    global _T1_KERNEL
    assert _HAS_TRITON, "triton not available"
    _T1_KERNEL = _silu_mul_kernel


def silu_mul_(a, b):
    """Compute a = silu(a) * b in place, with upstream's rounding of silu(a)."""
    assert a.is_contiguous() and b.is_contiguous() and a.shape == b.shape and a.dtype == b.dtype
    if a.dtype == torch.float16 and os.environ.get("PROTENIX_OPT") not in ("fast", "big"):
        # The Triton kernel rounds some fp16 values differently, so `exact` uses PyTorch.
        return F.silu(a, True).mul_(b)
    n = a.numel()
    BLOCK = 2048
    grid = ((n + BLOCK - 1) // BLOCK,)
    _T1_KERNEL[grid](a, b, a, n, BLOCK=BLOCK, ROUND_SILU=True, num_warps=8)
    return a


def _apply_t1(mode):
    import protenix.model.modules.primitives as PR

    _build_t1_kernel()
    _orig_forward = PR.Transition.forward

    def forward(self, x):
        if self.training:
            return _orig_forward(self, x)
        # _t1_forward_body is meant to replicate upstream's eval path verbatim except the silu/mul pair.
        if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)):
            _STATS["t1_fallback"] += 1
            return _orig_forward(self, x)
        _STATS["t1_calls"] += 1
        return _t1_forward_body(self, x)

    PR.Transition.forward = forward
    _STATS["t1_mode"] = mode
    _STATS["applied"].append(f"T1:{mode}")


def _t1_forward_body(self, x):
    """Run the Transition eval branch with the fused SiLU-multiply.

    Copy of primitives.Transition.forward eval branch (v2.0.0), with upstream's chunking.
    """
    other_dims = x.shape[:-1]
    dim_size = x.shape[-1]
    size = x.shape[-2]
    x = x.reshape(-1, dim_size)
    chunk_num = 1 if size < 3200 else 8
    chunks = torch.chunk(x, chunk_num, dim=-2)
    outputs = torch.empty((x.shape[0], self.c_in), dtype=x.dtype, device=x.device)
    start = 0
    mode = _STATS.get("t1_mode")
    for chunk in chunks:
        y = self.layernorm1(chunk)
        if mode == "fused" and _HAS_TRITON:
            a = self.linear_no_bias_a(y)
            b = self.linear_no_bias_b(y)
            del y
            if a.dtype not in (torch.bfloat16, torch.float16) or not a.is_contiguous() or not b.is_contiguous():
                a = F.silu(a, True)
                b *= a
                h = b
            else:
                h = silu_mul_(a, b)
            del b
            h = self.linear_no_bias(h)
            outputs[start : start + h.shape[0]] = h
            start += h.shape[0]
            del a, h
            continue
        if mode == "dual":
            # One GEMM on cat(Wa, Wb), with a and b as column views of the result.
            W = _t1_cat_weight(self)
            ab = F.linear(y, W)
            nc = W.shape[0] // 2
            a = ab[:, :nc]
            b = ab[:, nc:]
            key = ("T1", y.shape[0], y.shape[1], nc, str(ab.dtype))
            if not catgemm_exact(key, (a, b), lambda: (self.linear_no_bias_a(y), self.linear_no_bias_b(y))):
                _STATS["t1_dual_fallback"] = _STATS.get("t1_dual_fallback", 0) + 1
                a = self.linear_no_bias_a(y) if key not in _CAT_LAST else _CAT_LAST[key][0]
                b = self.linear_no_bias_b(y) if key not in _CAT_LAST else _CAT_LAST[key][1]
                _CAT_LAST.pop(key, None)
                del y, ab
                if a.dtype not in (torch.bfloat16, torch.float16):
                    a = F.silu(a, True)
                    b *= a
                    h = b
                else:
                    h = silu_mul_(a, b)
            else:
                _CAT_LAST.pop(key, None)
                del y
                if ab.dtype in (torch.bfloat16, torch.float16):
                    h = torch.empty((ab.shape[0], nc), dtype=ab.dtype, device=ab.device)
                    silu_mul_strided(a, b, h)
                else:
                    h = F.silu(a) * b
                del ab
            del a, b
        else:
            a = self.linear_no_bias_a(y)
            b = self.linear_no_bias_b(y)
            del y
            if a.dtype not in (torch.bfloat16, torch.float16) or not a.is_contiguous() or not b.is_contiguous():
                # For fp32 or non-contiguous inputs, use upstream's path verbatim.
                a = F.silu(a, True)
                b *= a
                h = b
            else:
                h = silu_mul_(a, b)
            del a, b
        h = self.linear_no_bias(h)
        outputs[start : start + h.shape[0]] = h
        start += h.shape[0]
        del h
    outputs = outputs.reshape(*other_dims, self.c_in)
    return outputs


_T1_WCACHE = {}


def _t1_cat_weight(self):
    key = id(self)
    W = _T1_WCACHE.get(key)
    wa = self.linear_no_bias_a.weight
    if W is None or W.device != wa.device or W.dtype != wa.dtype:
        W = torch.cat([wa, self.linear_no_bias_b.weight], 0).detach().contiguous()
        _T1_WCACHE[key] = W
    return W


def silu_mul_strided(a, b, out):
    """Compute out = silu(a) * b for row-strided 2-D a and b, with upstream's rounding."""
    M, NC = out.shape
    assert a.stride(1) == 1 and b.stride(1) == 1 and out.is_contiguous()
    BLOCK_N = triton_next_pow2(NC) if NC <= 2048 else 1024
    grid = (M, (NC + BLOCK_N - 1) // BLOCK_N)
    _silu_mul_2d_kernel[grid](a, b, out, NC, a.stride(0), b.stride(0), out.stride(0), BLOCK_N=BLOCK_N, num_warps=4)
    return out


def _apply_t2(mode):
    import protenix.model.triangular.layers as TL

    _orig_prep = TL.Attention._prep_qkv
    _cache = {}

    def _prep_qkv(self, q_x, kv_x, apply_scale=True):
        if apply_scale or (q_x is not kv_x) or mode == "view":
            if mode == "view":
                _STATS["t2_calls"] += 1
            return _orig_prep(self, q_x, kv_x, apply_scale=apply_scale)
        H, D = self.no_heads, self.c_hidden
        _STATS["t2_calls"] += 1
        if mode == "samegemm":
            q = self.linear_q(q_x)
            k = self.linear_k(kv_x)
            v = self.linear_v(kv_x)
            q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
            return q, k, v
        if mode in ("fused", "fusedg"):
            gmode = mode == "fusedg" and self.linear_g is not None
            key = id(self)
            W = _cache.get(key)
            if W is None or W.device != q_x.device:
                ws = [self.linear_q.weight, self.linear_k.weight, self.linear_v.weight] + (
                    [self.linear_g.weight] if gmode else []
                )
                W = torch.cat(ws, 0).detach()
                _cache[key] = W
            y = F.linear(q_x, W)
            HD = H * D
            if gmode:
                key = ("T2g", tuple(q_x.shape), HD, str(y.dtype))
                if not catgemm_exact(
                    key,
                    (y[..., :HD], y[..., HD : 2 * HD], y[..., 2 * HD : 3 * HD], y[..., 3 * HD :]),
                    lambda: (self.linear_q(q_x), self.linear_k(kv_x), self.linear_v(kv_x), self.linear_g(q_x)),
                ):
                    _STATS["t2_fused_fallback"] = _STATS.get("t2_fused_fallback", 0) + 1
                    _CAT_LAST.pop(key, None)
                    del y
                    q = self.linear_q(q_x)
                    k = self.linear_k(kv_x)
                    v = self.linear_v(kv_x)
                    q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                    return q, k, v
                _CAT_LAST.pop(key, None)
                self._t2g_gate = y[..., 3 * HD :]  # Gate projection, reused by _wrap_up when PTX_OG is set.
                y3 = y[..., : 3 * HD].unflatten(-1, (3, H, D))
                nd = y3.dim()
                perm = [nd - 3] + list(range(nd - 4)) + [nd - 2, nd - 4, nd - 1]
                y3 = y3.permute(*perm).contiguous()
                return y3[0], y3[1], y3[2]
            key = ("T2", tuple(q_x.shape), HD, str(y.dtype))
            if not catgemm_exact(
                key,
                (y[..., :HD], y[..., HD : 2 * HD], y[..., 2 * HD :]),
                lambda: (self.linear_q(q_x), self.linear_k(kv_x), self.linear_v(kv_x)),
            ):
                _STATS["t2_fused_fallback"] = _STATS.get("t2_fused_fallback", 0) + 1
                _CAT_LAST.pop(key, None)
                del y
                q = self.linear_q(q_x)
                k = self.linear_k(kv_x)
                v = self.linear_v(kv_x)
                q = q.view(q.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                k = k.view(k.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3).contiguous()
                return q, k, v
            _CAT_LAST.pop(key, None)
            # Permute to [3, *, H, Q, D] in one copy so q, k, v are each contiguous.
            y = y.view(y.shape[:-1] + (3, H, D))
            nd = y.dim()
            perm = [nd - 3] + list(range(nd - 4)) + [nd - 2, nd - 4, nd - 1]
            y = y.permute(*perm).contiguous()
            q, k, v = y[0], y[1], y[2]
            return q, k, v
        raise ValueError(mode)

    TL.Attention._prep_qkv = _prep_qkv
    _STATS["t2_mode"] = mode
    _STATS["applied"].append(f"T2:{mode}")


# Tiled Triton kernel for z.transpose(-2, -3).contiguous(), faster than ATen's copy. The result is bitwise identical.
_T2B_KERNEL = None


def _build_t2b_kernel():
    global _T2B_KERNEL
    assert _HAS_TRITON, "triton not available"
    _T2B_KERNEL = _swap_mid_copy


def swap_mid_contiguous(x):
    """Return x.transpose(-2, -3).contiguous() for x [..., I, J, C] using the tiled kernel."""
    if _T2B_KERNEL is None or not x.is_cuda or x.dim() < 3 or x.stride(-1) != 1:
        return x.transpose(-2, -3).contiguous()
    lead = x.shape[:-3]
    I, J, C = x.shape[-3], x.shape[-2], x.shape[-1]
    xb = x.reshape((-1, I, J, C)) if len(lead) != 1 else x
    if xb.dim() == 3:
        xb = xb.unsqueeze(0)
    if xb.data_ptr() != x.data_ptr() and len(lead) > 1:
        return x.transpose(-2, -3).contiguous()
    B = xb.shape[0]
    y = torch.empty((B, J, I, C), dtype=x.dtype, device=x.device)
    BLOCK_R = 16
    BLOCK_C = min(256, triton_next_pow2(C))
    grid = ((I * J + BLOCK_R - 1) // BLOCK_R, B)
    _T2B_KERNEL[grid](
        xb, y, I, J, C, xb.stride(0), xb.stride(1), xb.stride(2), y.stride(0), y.stride(2), y.stride(1),
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return y.reshape(tuple(lead) + (J, I, C))


def triton_next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _apply_t2b(mode):
    """Replace the two z transposes in PairformerBlock.forward with swap_mid_contiguous."""
    import protenix.model.modules.pairformer as PF

    _build_t2b_kernel()
    _orig = PF.PairformerBlock.forward
    import types
    from protenix.model.modules.fused_ops import dropout_add_rowwise

    def forward(self, s, z, pair_mask, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None):
        if not inplace_safe:
            return _orig(
                self,
                s,
                z,
                pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        _STATS["zt_calls"] = _STATS.get("zt_calls", 0) + 1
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
        z = swap_mid_contiguous(z)
        z += self.tri_att_end(
            z,
            mask=pair_mask.transpose(-1, -2) if pair_mask is not None else None,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        z = swap_mid_contiguous(z)
        z += self.pair_transition(z)
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return s, z

    PF.PairformerBlock.forward = forward
    _STATS["zt_mode"] = mode
    _STATS["applied"].append(f"ZT:{mode}")


# Fused triangle-attention output gating with upstream's bf16 rounding.
def _apply_og(mode):
    import protenix.model.triangular.layers as TL
    from protenix.model.utils import flatten_final_dims

    _orig_wrap = TL.Attention._wrap_up

    def _wrap_up(self, o, q_x):
        # The fast path needs o to be the transpose of a contiguous [I, H, J, D] tensor.
        if (
            self.linear_g is None
            or o.dim() != 4
            or o.dtype not in (torch.bfloat16, torch.float16)
            or not o.transpose(-2, -3).is_contiguous()
            or q_x.dim() != 3
        ):
            _STATS["og_fallback"] = _STATS.get("og_fallback", 0) + 1
            return _orig_wrap(self, o, q_x)
        _STATS["og_calls"] = _STATS.get("og_calls", 0) + 1
        I, J, H, D = o.shape
        g_pre = getattr(self, "_t2g_gate", None)
        if (
            g_pre is not None
            and g_pre.shape[-1] == H * D
            and tuple(g_pre.shape[:-1]) == tuple(q_x.shape[:-1])
            and g_pre.dtype == o.dtype
        ):
            g_lin = g_pre
            self._t2g_gate = None
            _STATS["og_gate_from_t2g"] = _STATS.get("og_gate_from_t2g", 0) + 1
        else:
            g_lin = self.linear_g(q_x)  # [I, J, H*D]
        if g_lin.dtype != o.dtype or g_lin.stride(-1) != 1:
            _STATS["og_fallback"] = _STATS.get("og_fallback", 0) + 1
            return _orig_wrap(self, o, q_x)
        ob = o.transpose(-2, -3)
        out = torch.empty((I, J, H * D), dtype=o.dtype, device=o.device)
        BLOCK_J = 8
        grid = (I, (J + BLOCK_J - 1) // BLOCK_J)
        if mode == "fuse2":
            BJ2 = 64 if J >= 512 else 32
            _gate_out_kernel2[(I, (J + BJ2 - 1) // BJ2)](
                ob, g_lin, out, J, ob.stride(0), ob.stride(1), ob.stride(2), g_lin.stride(0), g_lin.stride(1),
                H=H,
                D=D,
                BLOCK_J=BJ2,
                num_warps=4,
            )
        else:
            _gate_out_kernel[grid](
                ob, g_lin, out, J, H, D, ob.stride(0), ob.stride(1), ob.stride(2), g_lin.stride(0), g_lin.stride(1),
                BLOCK_J=BLOCK_J,
                HD_P2=triton_next_pow2(H * D),
                num_warps=4,
            )
        return self.linear_o(out)

    TL.Attention._wrap_up = _wrap_up
    _STATS["og_mode"] = mode
    _STATS["applied"].append(f"OG:{mode}")


# NM: triangle attention without the all-ones mask (exact)
#
# EXACTNESS GUARD: on cu13 cuEquivariance builds, compute capability 10.x, a triangle_attention call
# with mask=None at N % 8 == 0 is dispatched by cuEq itself to its Blackwell 'sm100f' kernel
# (results differ element-wise from the masked sm80 path the STOCK Protenix call always takes,
# because stock passes a dense bool mask). Several exact code paths that pass mask=None (NOMASK,
# BLK2, chunked, ptx_fpf_v02 and fpf_smalln) check _cueq_sm100f_exposed. If it returns True, they
# pass upstream's all-True bool mask instead.
_SM100F_STATE = {"decided": False, "build_exposed": False, "why": "", "printed": False}


def _cueq_build_has_sm100f() -> bool:
    """Return whether cuEq may send mask=None calls to its sm100f kernel."""
    st = _SM100F_STATE
    if st["decided"]:
        return st["build_exposed"]
    st["decided"] = True
    ovr = os.environ.get("PTX_SM100F_GUARD", "")
    try:
        cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    except Exception:
        cc = (0, 0)
    if ovr == "0":
        st.update(build_exposed=False, why="PTX_SM100F_GUARD=0 (guard disabled by user)")
        return False
    if ovr == "1":
        st.update(build_exposed=True, why="PTX_SM100F_GUARD=1 (forced)")
        return True
    if cc[0] != 10:
        st.update(build_exposed=False, why=f"cc={tuple(cc)} (not 10.x)")
        return False
    why = []
    exposed = None
    try:
        import importlib.metadata as _md

        names = [
            d.metadata["Name"]
            for d in _md.distributions()
            if (d.metadata["Name"] or "").lower().startswith("cuequivariance")
        ]
        why.append("dists=" + ",".join(sorted(set(names)))[:120])
        if any("cu13" in n.lower() for n in names):
            exposed = True
        elif any("cu12" in n.lower() or "cu11" in n.lower() for n in names):
            exposed = False
    except Exception as e:
        why.append(f"dist-probe:{e!r}"[:80])
    if exposed is None:
        try:
            import cuequivariance_ops_torch as _cot  # noqa

            syms = [a for a in dir(_cot) if "sm100" in a.lower()]
            try:
                import cuequivariance_ops as _co

                syms += [a for a in dir(_co) if "sm100" in a.lower()]
            except Exception:
                pass
            if syms:
                exposed = True
                why.append("symbols=" + ",".join(syms)[:80])
        except Exception as e:
            why.append(f"ops-probe:{e!r}"[:60])
    if exposed is None:
        exposed = True
        why.append(
            "could not identify the build on compute capability 10.x, assuming it includes sm100f "
            "and using the original mask"
        )
    st.update(build_exposed=bool(exposed), why="; ".join(why))
    return st["build_exposed"]


def _cueq_sm100f_exposed(n_kv: int) -> bool:
    """Return whether this call should pass upstream's all-True mask instead of None."""
    ex = _cueq_build_has_sm100f() and (int(n_kv) % 8 == 0)
    st = _SM100F_STATE
    if not st["printed"] and (ex or (st["build_exposed"] and not st["printed"])):
        st["printed"] = True
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                "[FPF] NOMASK exactness check: this cuEquivariance build may use the sm100f kernel on "
                f"compute capability 10.x ({st['why']}). The original boolean mask will be passed when N is a "
                f"multiple of 8 (mask argument for the first call, at N={int(n_kv)}: {'MASK' if ex else 'None'}).",
                flush=True,
            )
        _STATS["sm100f_guard"] = dict(st)
    if ex:
        _STATS["sm100f_guard_masked_calls"] = _STATS.get("sm100f_guard_masked_calls", 0) + 1
    return ex


def _stock_true_mask(q, n_q_rows: int, n_kv: int):
    """Build the all-True bool mask [*, I, 1, 1, J] that upstream passes to cuEq."""
    lead = q.shape[:-4]
    return torch.ones(tuple(lead) + (int(n_q_rows), 1, 1, int(n_kv)), dtype=torch.bool, device=q.device)


def _apply_nomask():
    """Patch triangle attention to call cuEq with mask=None instead of an all-True mask.

    cuEq triangle_attention(mask=None) is bitwise identical to mask=all-True and cheaper per call.
    See `_cueq_sm100f_exposed` for the exception.
    """
    import math as _math
    import protenix.model.triangular.triangular as TT
    import protenix.model.triangular.layers as TL
    from protenix.model.utils import permute_final_dims

    _orig_tt = TT.TriangleAttention.forward
    _orig_att = TL.Attention.forward

    def tt_forward(self, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
        if mask is not None or triangle_attention != "cuequivariance" or chunk_size is not None or x.shape[-2] <= 16:
            return _orig_tt(
                self,
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
        _STATS["nm_calls"] = _STATS.get("nm_calls", 0) + 1
        if not self.starting:
            x = x.transpose(-2, -3)
        x = self.layer_norm(x)
        triangle_bias = permute_final_dims(self.linear(x), (2, 0, 1)).unsqueeze(-4)
        x = self.mha(q_x=x, kv_x=x, biases=[None, triangle_bias], triangle_attention=triangle_attention)
        if not self.starting:
            x = x.transpose(-2, -3)
        return x

    def att_forward(self, q_x, kv_x, biases=None, triangle_attention="torch"):
        if triangle_attention == "cuequivariance" and biases is not None and len(biases) == 2 and biases[0] is None:
            q, k, v = self._prep_qkv(q_x, kv_x, apply_scale=False)
            scale = 1.0 / _math.sqrt(self.c_hidden)
            # On sm100f builds, pass upstream's all-True mask when omitting it could change results.
            o = TL.cuequivariance_triangular_attn(
                q,
                k,
                v,
                biases[1].float(),
                (_stock_true_mask(q, q.shape[-4], k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None),
                scale,
            )[0]
            o = o.transpose(-2, -3)
            return self._wrap_up(o, q_x)
        return _orig_att(self, q_x, kv_x, biases=biases, triangle_attention=triangle_attention)

    TT.TriangleAttention.forward = tt_forward
    TL.Attention.forward = att_forward
    _STATS.setdefault("nm_calls", 0)
    _STATS["applied"].append("NM:1")


# PTX_BLK=1: PairformerBlock whose triangle attention uses fused epilogues that update z in place,
# without transposed copies. The single track repeats upstream's statements unchanged.
def _apply_blk():
    import protenix.model.modules.pairformer as PF

    try:
        from fpf_triatt_epi.epilogue import fn_block_residual as _epi_block
    except Exception as e:
        _STATS["applied"].append(f"BLK:unavailable({e!r})")
        return
    _orig = PF.PairformerBlock.forward

    def blk_forward(
        self,
        s,
        z,
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        if (
            (not inplace_safe)
            or triangle_attention != "cuequivariance"
            or pair_mask is not None
            or chunk_size is not None
            or z.dtype != torch.bfloat16
            or z.shape[-2] <= 16
            or self.training
        ):
            _STATS["blk_fallback"] = _STATS.get("blk_fallback", 0) + 1
            return _orig(
                self,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        # Fall back to upstream for unsupported shapes (e.g., the template stack).
        if int(self.tri_att_start.c_in) != 256 or int(self.tri_att_start.mha.no_heads) != 8:
            _STATS["blk_fallback_c"] = _STATS.get("blk_fallback_c", 0) + 1
            return _orig(
                self,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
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
        _epi_block(self.tri_att_start, z, ending=False, mask=None, triangle_attention=triangle_attention)
        _epi_block(self.tri_att_end, z, ending=True, mask=None, triangle_attention=triangle_attention)
        if os.environ.get("PTX_BLK_TRANS", "fusion") == "fusion":
            z = _TRC.block_pair_transition(self.pair_transition, z)
        else:
            z += self.pair_transition(z)
        _STATS["blk_calls"] = _STATS.get("blk_calls", 0) + 1
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
            return s, z
        return s, z

    PF.PairformerBlock.forward = blk_forward
    _STATS["applied"].append("BLK:1" + "+transition_core")


# PTX_BLK=2: fused prologue and epilogue around triangle attention.
_BLK_ATT = {}
_T_MIN_TOK = (
    0 if os.environ.get("FPF_SMALLN", "0") not in ("", "0") else int(os.environ.get("PTX_T_MIN_TOKENS", "0") or 0)
)
_BLK_ATT_MIN_TOK = int(os.environ.get("PTX_BLK_ATT_MIN_TOKENS", "0") or 0) or _T_MIN_TOK
_T_CERT_MAX = 1775  # Warn once when custom attention runs above this many tokens.
# Above this many tokens, custom attention falls back to cuEq. 0 disables.
_T_MAX_TOK = int(os.environ.get("PTX_T_MAX_TOKENS", "0") or 0)


def _t_ceiling(n, what):
    """Return True if kernel `what` must not run at n tokens."""
    if _T_MAX_TOK and n > _T_MAX_TOK:
        _STATS["t_gated_large_" + what] = _STATS.get("t_gated_large_" + what, 0) + 1
        _say_once(
            "tmax_" + what,
            f"[FPF] ARM=T: N={n} > PTX_T_MAX_TOKENS={_T_MAX_TOK} tokens. Falling back from {what} to "
            "the exact implementation.",
        )
        return True
    # Only `exact` mode sets this marker, and it never uses the fast kernel.
    if n > _T_CERT_MAX and not getattr(_BLK_ATT.get("fn"), "_fpf_pad8_marker", False):
        _STATS["t_unverified_at_n_" + what] = _STATS.get("t_unverified_at_n_" + what, 0) + 1
        _say_once(
            "tcert_" + what,
            f"[FPF] NOTE: the fast triangle attention kernel is untested above {_T_CERT_MAX} tokens, and this input "
            f"has {n}. Set PTX_T_MAX_TOKENS={_T_CERT_MAX} to use the original kernel above that size.",
        )
    return False


def _blk_core_att(n):
    """Return the custom attention kernel for n keys, or None to use cuEq."""
    att = _BLK_ATT.get("fn")
    if att is not None and (n < _BLK_ATT_MIN_TOK or _t_ceiling(int(n), "K2B")):
        _STATS["blk_att_gated_small"] = _STATS.get("blk_att_gated_small", 0) + 1
        return None
    if getattr(att, "_fpf_pad8_marker", False):
        return None
    return att


_BLK_CHUNKED = os.environ.get("PTX_BLK_CHUNKED", "0")
# Peak-memory model for picking the token threshold above which memory-saving paths turn on.
_XL_MODEL = {"base_gb": 4.0, "full_gb_at_ref": 45.0, "ref_ntok": 1981, "headroom": 0.85}


def _xl_auto(name, default="0"):
    """Parse a token threshold: 0/off, an integer, or `auto`."""
    v = (os.environ.get(name, default) or "0").strip().lower()
    if v in ("0", "off", ""):
        return 0
    if v != "auto":
        return int(v)
    try:
        tot = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
        n = _XL_MODEL["ref_ntok"] * math.sqrt(
            max(0.0, _XL_MODEL["headroom"] * tot - _XL_MODEL["base_gb"]) / _XL_MODEL["full_gb_at_ref"]
        )
        n = max(1024, int(n // 128) * 128)
        if tot <= 90.0:
            n = min(n, 2299)  # Cap the threshold to avoid running out of memory on 80 GB GPUs.
        return n
    except Exception:
        return 0


_XL_CHUNK_TOK = _xl_auto("PTX_FPF_CHUNK_TOK")
_XL_PAD8_MAX = _xl_auto("PTX_XL_PAD8_MAX_TOK")
_XL_CHUNK_MODE = (os.environ.get("PTX_FPF_CHUNK_MODE", "stock") or "stock").strip().lower()
_XL_MEM = {
    "lean_k2b_chunks": 0,
    "lean_cueq_chunks": 0,
    "max_ntok": 0,
    "lean_triatt_stmts": 0,
    "lean_prologue_calls": 0,
    "pad8_skipped_gt_max": 0,
    "chunk_mode": _XL_CHUNK_MODE,
}


def _xl_lean(z):
    """Return True if this block's triangle attention runs upstream's chunked path."""
    n = int(z.shape[-2])
    if n > _XL_MEM["max_ntok"]:
        _XL_MEM["max_ntok"] = n
    return _XL_CHUNK_TOK > 0 and n > _XL_CHUNK_TOK and _XL_CHUNK_MODE != "prologue"


def _xl_lean_prologue(n):
    return _XL_CHUNK_TOK > 0 and int(n) > _XL_CHUNK_TOK and _XL_CHUNK_MODE == "prologue"


def _xl_ledger():
    n = _XL_MEM["max_ntok"]
    gb = 2**30
    d = dict(
        _XL_MEM,
        chunk_tok=_XL_CHUNK_TOK,
        pad8_max_tok=_XL_PAD8_MAX,
        alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        est_fused_prologue_transient_gb=round(4 * n * n * 256 * 2 / gb, 2),
        est_pad8_copies_gb=round((3 * ((n + 7) // 8 * 8) ** 2 * 128 * 2 + 4 * ((n + 7) // 8 * 8) ** 2 * 4) / gb, 2)
        if n % 8
        else 0.0,
        lean_active=bool(_XL_CHUNK_TOK and n > _XL_CHUNK_TOK),
        pad8_off_by_max=bool(_XL_PAD8_MAX and n > _XL_PAD8_MAX),
    )
    try:
        d["torch_max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / gb, 2)
        d["torch_max_reserved_gb"] = round(torch.cuda.max_memory_reserved() / gb, 2)
        fr, tot = torch.cuda.mem_get_info()
        d["device_total_gb"] = round(tot / gb, 1)
    except Exception:
        pass
    return d


_BLK_LN = os.environ.get("PTX_BLK_LN", "stock")  # LayerNorm variant for the PTX_BLK=2 prologue. The default is exact.
# PTX_BLK_LN values:
#     'stock' runs upstream's LayerNorm, where fast_layernorm copies the z^T view.
#     'welford' emulates fast_layernorm's Welford/butterfly reduction in the prologue for C==256.
#     'fused' runs two-pass fp32 LayerNorm in the prologue and is not bitwise identical.
#
# 'welford' reads z^T without copying and is exact only if verified bitwise.
if _BLK_LN not in ("stock", "welford", "fused"):
    _BLK_LN = "stock"
_BLK_LN_SCOPE = os.environ.get("PTX_BLK_LN_SCOPE", "both")


def _blk_ln_mode(module, x, ending):
    """Return (ln_mode, x_ln), with x_ln set only if upstream LayerNorm ran."""
    if (
        _BLK_LN == "stock"
        or (_BLK_LN_SCOPE == "ending" and not ending)
        or (_BLK_LN == "welford" and x.shape[-1] != 256)
    ):
        return "stock", module.layer_norm(x)
    _STATS["blk_ln_" + _BLK_LN] = _STATS.get("blk_ln_" + _BLK_LN, 0) + 1
    return _BLK_LN, None


_BLK_PADDED = int(os.environ.get("PTX_BLK_PADDED", "0") or 0)
_BLK_PADDED_ASSERT = os.environ.get("PTX_BLK_PADDED_ASSERT", "0") == "1"
_BLK_ATT_META = {
    "kv_pad": 1,
    "bias_pad_fill": None,
    "wants_kv_len": False,
    "name": "cueq",
    "label": "EXACT",
    "refused_exc": (),
    "raw": None,
    "min_tokens": 512,
}
_PAD_BUFS = {}
_PAD_STATS_KEYS = ("blk_att_padded_calls", "blk_att_padded_provider_refused", "blk_att_padded_bufs")


def _pad8_marker(*a, **k):
    raise RuntimeError("_pad8_marker is a placeholder and must not be called")


_pad8_marker._fpf_pad8_marker = True


@torch.inference_mode(False)  # Create normal tensors so later calls can write them in or out of inference mode.
def _padded_bufs(module, N: int, H: int, D: int, HD: int, dev, fill):
    P = ((N + _BLK_PADDED - 1) // _BLK_PADDED) * _BLK_PADDED
    key = (P, int(H), int(D), int(HD), str(dev))
    b = _PAD_BUFS.get(key)
    _capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    # During graph capture, always re-zero and refill so replays stay correct.
    if b is None or b["N"] != N or b["fill"] != fill or _capturing or b.get("graph"):
        if b is None:
            # Free the buffers of other input sizes, unless a CUDA graph uses them.
            for old in [k for k, x in _PAD_BUFS.items() if k[0] != P and not x.get("graph")]:
                _STATS["blk_att_padded_buf_bytes"] -= _PAD_BUFS.pop(old)["bytes"]
            # These buffers are shared across modules, which run sequentially on one stream.
            if _capturing:
                _STATS["blk_att_padded_alloc_during_capture"] = _STATS.get("blk_att_padded_alloc_during_capture", 0) + 1
            b = {
                "q": torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev),
                "k": torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev),
                "v": torch.zeros((P, H, P, D), dtype=torch.bfloat16, device=dev),
                "bias": torch.zeros((1, H, P, P), dtype=torch.float32, device=dev),
                "g": torch.zeros((P, P, HD), dtype=torch.bfloat16, device=dev),
                "P": P,
                "N": None,
                "fill": None,
            }
            b["bytes"] = sum(t.numel() * t.element_size() for t in (b["q"], b["k"], b["v"], b["bias"], b["g"]))
            _STATS["blk_att_padded_bufs"] = _STATS.get("blk_att_padded_bufs", 0) + 1
            _STATS["blk_att_padded_buf_bytes"] = _STATS.get("blk_att_padded_buf_bytes", 0) + b["bytes"]
            if (_STATS["blk_att_padded_bufs"] <= 3 and os.environ.get("MODEL_OPT_VERBOSE") == "1") or os.environ.get("FPF_VERBOSE"):
                print(
                    f"[FPF] padded buffers: new shared set P={P} (H={H},D={D}) {b['bytes'] / 2**20:.0f} MiB; "
                    f"sets={_STATS['blk_att_padded_bufs']} total={_STATS['blk_att_padded_buf_bytes'] / 2**30:.2f} GiB",
                    flush=True,
                )
        else:  # The q/k/v padding must be zero, so clear data from earlier calls.
            b["N"] = None  # If this call is interrupted, the next one must refill the buffers.
            for t in (b["q"], b["k"], b["v"], b["g"]):
                t.zero_()
            b["bias"].zero_()
            _STATS["blk_att_padded_rezero"] = _STATS.get("blk_att_padded_rezero", 0) + 1
        if fill is not None and N < P:
            b["bias"][..., N:] = float(fill)
        b["bias"]._fpf_padfilled = True
        b["bias"]._fpf_zeroed = True
        for t in (b["q"], b["k"], b["v"]):
            t._fpf_zeroed = True
        b["N"] = N
        b["fill"] = fill
        if _capturing:
            b["graph"] = True  # Graph replays write into these buffers, so re-zero them on every later call.
        _PAD_BUFS[key] = b
    return b


def _triatt_block_pro_epi(module, z, ending, epi_block_kernel, prologue, get_cache, chunk_size=None):
    import protenix.model.triangular.layers as TL

    x = z.transpose(-2, -3) if ending else z
    # `module.layer_norm` is row-wise, so on the z^T view it matches upstream bitwise.
    _lnm, x_ln = _blk_ln_mode(module, x, ending)
    att = _BLK_ATT.get("fn")
    if att is not None and (x.shape[-2] < _BLK_ATT_MIN_TOK or _t_ceiling(int(x.shape[-2]), "K2B")):
        att = None
        _STATS["blk_att_gated_small"] = _STATS.get("blk_att_gated_small", 0) + 1
    _rawp = _BLK_ATT_META.get("raw")
    _att_is_marker = getattr(att, "_fpf_pad8_marker", False)
    if (
        _rawp is not None
        and _XL_PAD8_MAX > 0
        and _BLK_ATT_META.get("only_unaligned")
        and int(x.shape[-2]) > _XL_PAD8_MAX
    ):
        _rawp = None
        _XL_MEM["pad8_skipped_gt_max"] += 1
    if (
        att is not None
        and _rawp is not None
        and _BLK_PADDED > 1
        and _BLK_ATT_META.get("kv_pad", 1) > 1
        and x.dim() == 3
        and not (_BLK_ATT_META.get("only_unaligned") and int(x.shape[-2]) % 8 == 0)
        and int(x.shape[-2])
        >= max(
            int(_BLK_ATT_META.get("min_tokens", 0) or 0),
            int(_BLK_ATT_MIN_TOK or 0),
            int(os.environ.get("FPF_SMALLN_K2B_MIN_TOKENS", "0") or 0),
        )
    ):
        from fpf_triatt_pro.prologue import triatt_prologue_padded as _pro_pad

        if torch.cuda.is_current_stream_capturing() and _BLK_ATT_META.get("only_unaligned"):
            _pw = getattr(_rawp, "__self__", None)
            _STATS["blk_att_padded_calls_in_capture"] = _STATS.get("blk_att_padded_calls_in_capture", 0) + 1
        N = int(x.shape[-2])
        Hh = (
            module.mha.num_heads
            if hasattr(module.mha, "num_heads")
            else module.mha.linear_q.weight.shape[0] // module.mha.c_hidden
        )
        Dd = module.mha.c_hidden
        bufs = _padded_bufs(module, N, Hh, Dd, Hh * Dd, z.device, _BLK_ATT_META.get("bias_pad_fill"))
        qP, kP, vP, gv, bP = _pro_pad(module, (x if x_ln is None else x_ln), bufs, ending=False, ln_mode=_lnm, x_ln=x_ln)
        scale = 1.0 / math.sqrt(module.mha.c_hidden)
        cch = getattr(module, "_fpf_cache", None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault("trunk2", {})
        wo16 = ns.get("wo16")
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns["wo16"] = wo16
        cch.setdefault("wo16", wo16)
        P = bufs["P"]
        rngs = (
            [(0, N)]
            if chunk_size is None or _BLK_CHUNKED == "unchunked"
            else [(i0, min(N, i0 + int(chunk_size))) for i0 in range(0, N, int(chunk_size))]
        )
        try:
            for i0, i1 in rngs:
                full = i0 == 0 and i1 == N and len(rngs) == 1
                q5 = (qP if full else qP[i0:i1]).unsqueeze(0)
                k5 = (kP if full else kP[i0:i1]).unsqueeze(0)
                v5 = (vP if full else vP[i0:i1]).unsqueeze(0)
                if _BLK_PADDED_ASSERT and P > N:  # NaN in K/V pads corrupts every valid output.
                    assert (
                        bool(torch.isfinite(kP[:, :, N:]).all())
                        and bool(torch.isfinite(vP[:, :, N:]).all())
                        and bool(torch.isfinite(kP[N:]).all())
                        and bool(torch.isfinite(vP[N:]).all())
                    ), "padded K/V pad slice not finite"
                    assert float(kP[:, :, N:].abs().max()) == 0.0 and float(vP[:, :, N:].abs().max()) == 0.0, (
                        "padded K/V pad columns not zero"
                    )
                    _STATS["blk_att_padded_assert_checks"] = _STATS.get("blk_att_padded_assert_checks", 0) + 1
                o = _rawp(q5, k5, v5, bP, mask=None, scale=scale, kv_len=N, q_len=(N if full else (i1 - i0)))
                o = o[0] if isinstance(o, (tuple, list)) else o
                if o.dim() == 5:
                    assert o.shape[0] == 1, (
                        f"attention output must have a leading dimension of 1, got shape {tuple(o.shape)}"
                    )
                    o = o[0]
                ov = o[: (N if full else (i1 - i0)), :, :N, :]
                assert ov.stride(-1) == 1, "attention output must have stride 1 in the last dimension"
                zr = (z[:, i0:i1] if ending else z[i0:i1]) if not full else z
                epi_block_kernel(ov, gv[i0:i1] if not full else gv, wo16, zr, ending=bool(ending), residual=True)
                del o, ov
            _STATS["blk_att_padded_calls"] = _STATS.get("blk_att_padded_calls", 0) + 1
            return z
        except _BLK_ATT_META.get("refused_exc", ()) as _e:
            # The attention kernel rejected the call, so fall back to the unpadded path.
            _STATS["blk_att_padded_provider_refused"] = _STATS.get("blk_att_padded_provider_refused", 0) + 1
            rs = _STATS.setdefault("blk_att_padded_refusals", {})
            k_ = repr(_e)[:60]
            rs[k_] = rs.get(k_, 0) + 1
            pass
    if _att_is_marker:
        att = None
    if chunk_size is not None and _xl_lean_prologue(x.shape[-2]):
        att_lean = None if _att_is_marker else att
        xin = x if x_ln is None else x_ln
        NI = int(x.shape[-3]) if x.dim() == 3 else int(x.shape[0])
        NI = int(xin.shape[0])
        rngs = [(i0, min(NI, i0 + int(chunk_size))) for i0 in range(0, NI, int(chunk_size))]
        parts = []
        for i0, i1 in rngs:  # Pass 1: build the whole pair bias, which every chunk needs.
            _o = prologue(module, xin[i0:i1], ending=False, ln_mode=_lnm, x_ln=(x_ln[i0:i1] if x_ln is not None else None)); parts.append(_o[4]); del _o
        bias = torch.cat(parts, dim=1).contiguous()
        del parts
        b4 = bias.unsqueeze(0)
        scale = 1.0 / math.sqrt(module.mha.c_hidden)
        cch = getattr(module, "_fpf_cache", None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault("trunk2", {})
        wo16 = ns.get("wo16")
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns["wo16"] = wo16
        cch.setdefault("wo16", wo16)
        for i0, i1 in rngs:  # Pass 2: prologue, attention and in-place epilogue for each chunk.
            q, k, v, g, _b = prologue(module, xin[i0:i1], ending=False, ln_mode=_lnm, x_ln=(x_ln[i0:i1] if x_ln is not None else None)); del _b
            if att_lean is None:
                o_r = TL.cuequivariance_triangular_attn(
                    q,
                    k,
                    v,
                    b4,
                    (_stock_true_mask(q, i1 - i0, k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None),
                    scale,
                )
                _XL_MEM["lean_cueq_chunks"] += 1
            else:  # With the K2B kernel, each chunk matches the unchunked call bitwise.
                o_r = att_lean(*(t if t.dim() == 5 else t.unsqueeze(0) for t in (q, k, v)), b4, mask=None, scale=scale)
                _XL_MEM["lean_k2b_chunks"] += 1
                _STATS["blk_att_k2b_routed"] = _STATS.get("blk_att_k2b_routed", 0) + 1
                _STATS["blk_att_k2b_calls"] = _STATS["blk_att_k2b_routed"]
            o_r = o_r[0] if isinstance(o_r, (tuple, list)) else o_r
            if o_r.dim() == 5:
                assert o_r.shape[0] == 1, f"attention output must have a leading dimension of 1, got shape {o_r.shape}"
                o_r = o_r[0]
            assert o_r.dim() == 4 and o_r.shape[0] == (i1 - i0) and o_r.shape[1] == q.shape[-3], (
                f"unexpected attention output shape {tuple(o_r.shape)} for rows {i0}:{i1} with the chunked prologue"
            )
            zr = z[:, i0:i1] if ending else z[i0:i1]
            epi_block_kernel(o_r, g, wo16, zr, ending=bool(ending), residual=True)
            del o_r, q, k, v, g
        del bias, b4
        _XL_MEM["lean_prologue_calls"] += 1
        _STATS["blk2_tri_chunked_calls"] = _STATS.get("blk2_tri_chunked_calls", 0) + 1
        _STATS["blk2_tri_chunks"] = _STATS.get("blk2_tri_chunks", 0) + len(rngs)
        return z
    q, k, v, g, bias = prologue(module, (x if x_ln is None else x_ln), ending=False, ln_mode=_lnm, x_ln=x_ln)
    scale = 1.0 / math.sqrt(module.mha.c_hidden)
    # With chunking, use cuEquivariance attention unless PTX_BLK_CHUNKED=k2b and `att` is set.
    if chunk_size is not None and not (_BLK_CHUNKED == "k2b" and att is not None):
        if att is not None:
            _STATS["blk_att_chunked_cueq_instead_of_k2b"] = _STATS.get("blk_att_chunked_cueq_instead_of_k2b", 0) + 1
        cch = getattr(module, "_fpf_cache", None)
        if cch is None:
            cch = {}
            module._fpf_cache = cch
        ns = cch.setdefault("trunk2", {})
        wo16 = ns.get("wo16")
        if wo16 is None or wo16.device != z.device:
            wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
            ns["wo16"] = wo16
        cch.setdefault("wo16", wo16)
        NI = q.shape[0]
        b4 = bias.unsqueeze(0)
        if _BLK_CHUNKED == "unchunked":
            rngs = [(0, NI)]
        else:
            rngs = [(i0, min(NI, i0 + int(chunk_size))) for i0 in range(0, NI, int(chunk_size))]
        for i0, i1 in rngs:
            o_r = TL.cuequivariance_triangular_attn(
                q[i0:i1],
                k[i0:i1],
                v[i0:i1],
                b4,
                (_stock_true_mask(q[i0:i1], i1 - i0, k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None),
                scale,
            )
            o_r = o_r[0] if isinstance(o_r, (tuple, list)) else o_r
            if o_r.dim() == 5:
                assert o_r.shape[0] == 1, f"attention output must have a leading dimension of 1, got shape {o_r.shape}"
                o_r = o_r[0]
            assert o_r.dim() == 4 and o_r.shape[0] == (i1 - i0) and o_r.shape[1] == q.shape[-3], (
                f"unexpected chunked attention output shape {tuple(o_r.shape)} for rows {i0}:{i1}"
            )
            # For the ending node, x rows are z columns, so zr is a strided view.
            zr = z[:, i0:i1] if ending else z[i0:i1]
            epi_block_kernel(o_r, g[i0:i1], wo16, zr, ending=bool(ending), residual=True)
            del o_r
        _STATS["blk2_tri_chunked_calls"] = _STATS.get("blk2_tri_chunked_calls", 0) + 1
        _STATS["blk2_tri_chunks"] = _STATS.get("blk2_tri_chunks", 0) + len(rngs)
        return z
    if att is None:
        o = TL.cuequivariance_triangular_attn(
            q,
            k,
            v,
            bias.unsqueeze(0),
            (_stock_true_mask(q, q.shape[-4], k.shape[-2]) if _cueq_sm100f_exposed(k.shape[-2]) else None),
            scale,
        )
    else:
        q5, k5, v5 = (t if t.dim() == 5 else t.unsqueeze(0) for t in (q, k, v))
        o = att(q5, k5, v5, bias.unsqueeze(0) if bias.dim() == 3 else bias, mask=None, scale=scale)
        _STATS["blk_att_k2b_routed"] = _STATS.get("blk_att_k2b_routed", 0) + 1
        _STATS["blk_att_k2b_calls"] = _STATS["blk_att_k2b_routed"]
    o = o[0] if isinstance(o, (tuple, list)) else o
    if o.dim() == 5:
        assert o.shape[0] == 1, f"attention output must have a leading dimension of 1, got shape {o.shape}"
        o = o[0]
    assert o.dim() == 4 and o.shape[0] == q.shape[-4] and o.shape[1] == q.shape[-3], (
        f"attention output shape {tuple(o.shape)} does not match q shape {tuple(q.shape)}"
    )
    # Other packages share module._fpf_cache, so add a namespaced key rather than replace it.
    cch = getattr(module, "_fpf_cache", None)
    if cch is None:
        cch = {}
        module._fpf_cache = cch
    ns = cch.setdefault("trunk2", {})
    wo16 = ns.get("wo16")
    if wo16 is None or wo16.device != z.device:
        wo16 = module.mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
        ns["wo16"] = wo16
    cch.setdefault("wo16", wo16)
    epi_block_kernel(o, g, wo16, z, ending=bool(ending), residual=True)
    return z


_BLK2_TRI_OK = {"v": True}


def _blk2_triatt_or_stock(module, z, ending, epi_k, pro, gc, triangle_attention, inplace_safe, chunk_size):
    """Apply triangle attention to z in place with fused kernels, or fall back to upstream.

    Errors raised after z has been partly written are re-raised rather than falling back.
    """
    written = []

    def epi(*a, **kw):
        epi_k(*a, **kw)
        written.append(True)

    try:
        _triatt_block_pro_epi(
            module, z, ending, epi, pro, gc, chunk_size=(chunk_size if _BLK_CHUNKED not in ("", "0") else None)
        )
        return
    except Exception as e:  # Triton's OutOfResources and CompilationError aren't RuntimeErrors.
        if written or is_oom(e):
            raise
        from opt_core import lost
        from opt_core.kernels.safe_settings import is_build_failure

        lost.raise_if_from_a_signal(e)
        # A new input size can need a kernel that fails to compile. Some kernels wrap that error.
        not_built = is_build_failure(e) or is_build_failure(e.__cause__ or e)
        if _STATS.get("blk2_tri_calls", 0) > 0 and not (not_built or isinstance(e, (KeyError, NotImplementedError))):
            raise  # A failure after earlier successful calls is a real error.
        _BLK2_TRI_OK["v"] = False
        _STATS["blk2_tri_stock_fallback"] = repr(e)[:200]
        lost.go_on("[protenix-opt]", os.environ.get("PROTENIX_OPT", "this"), {"the triangle attention kernels": e})
    x = z.transpose(-2, -3) if ending else z
    u = module(x, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size)
    z += u.transpose(-2, -3) if ending else u


def _apply_blk2():
    # fpf_glue_v2 must patch its targets before the from-imports below bind them.
    if os.environ.get("PTX_GLUE_V2", "0") not in ("", "0"):
        try:
            import fpf_glue_v2 as _GL2

            _GL2.install(verbose=True)
            _st = _GL2.stats() if hasattr(_GL2, "stats") else {}
            _STATS["applied"].append(
                "GLUE_V2:"
                + (
                    "on(" + ",".join(sorted(_st.get("patched", []) or [])) + ")"
                    if (_st.get("installed") if isinstance(_st, dict) else True)
                    else f"refused({_st.get('why', '')})"
                )
            )
            _STATS["glue_v2"] = _GL2._STATE.get("calls") if hasattr(_GL2, "_STATE") else _st
        except Exception as _e:
            _STATS["applied"].append(f"GLUE_V2:unavailable({_e!r})"[:160])
            print(
                f"[FPF] WARNING: PTX_GLUE_V2 unavailable, falling back to the default kernels: {_e!r}",
                file=sys.stderr,
                flush=True,
            )
    # Install fpf_mkpf after fpf_glue_v2 and before the imports below bind triatt_prologue.
    _mk_tokens = [x.strip() for x in os.environ.get("PTX_MK_PF", "").split(",") if x.strip()]
    _mk_for_mkpf = list(_mk_tokens)
    if _mk_for_mkpf and ",".join(_mk_for_mkpf) not in ("", "0"):
        try:
            import fpf_mkpf as _MK

            _mk_env_saved = os.environ.get("PTX_MK_PF")
            os.environ["PTX_MK_PF"] = ",".join(_mk_for_mkpf)
            try:
                _mkst = _MK.install(verbose=True) or {}
            finally:
                os.environ["PTX_MK_PF"] = _mk_env_saved
            _mkst = _MK.stats() if hasattr(_MK, "stats") else _mkst
            _mkS = getattr(_MK, "_STATE", {}) or {}
            _mkc = _mkS.get("cells") or {}
            _STATS["applied"].append(
                "MK_PF:on("
                + ",".join(sorted((_mkst.get("levers") or _mkst.get("patched") or [])))
                + f",arith={os.environ.get('FPF_MKPF_LN') or _mkc.get('ln_arith')},class="
                f"{str(_mkc.get('class', '?')).split(' ')[0]},cells={_mkS.get('why')},rebound="
                f"{_mkS.get('rebound_closure_cells')})"
            )
            _STATS["mkpf"] = getattr(_MK, "_STATE", {}).get("calls")
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"[FPF] PTX_MK_PF={os.environ.get('PTX_MK_PF')} is set, fpf_mkpf installed: "
                    f"{_mkst.get('levers') or _mkst.get('patched')} arith={_mkc.get('ln_arith')} "
                    f"class={_mkc.get('class')} cells={_mkS.get('why')} (only welford configurations give identical "
                    "output, while two-pass configurations are opt-in and require at least PTX_T_MIN_TOKENS tokens)",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as _e:
            _STATS["applied"].append(f"MK_PF:refused({_e!r})"[:200])
            print(
                f"[FPF] WARNING: PTX_MK_PF unavailable, falling back to the default code path: {_e!r}",
                file=sys.stderr,
                flush=True,
            )
    if os.environ.get("PTX_TRIATT_PROCUDA", "0") not in ("", "0"):
        try:
            import protenix_fpf_triatt_procuda as _PC
            from protenix_fpf_triatt_procuda import binding as _PCB

            # Check the prebuilt library against its SHA256SUMS before loading it.
            from protenix_opt.binary_sums import binary_refusal as _binary_refusal

            _so = os.path.join(_PCB.PREBUILT_DIR, _PCB.SO_NAME)
            _held = _binary_refusal(_so) if os.path.isfile(_so) else None
            if _held is not None:
                raise RuntimeError(f"protenix_fpf_triatt_procuda: cannot use prebuilt binary {_PCB.SO_NAME}: {_held}")
            _PC.install(verbose=True)
        except Exception as _e:
            _STATS["applied"].append(f"PROCUDA:unavailable({_e!r})"[:200])
            print(f"[FPF] PTX_TRIATT_PROCUDA unavailable: {_e!r}", file=sys.stderr, flush=True)
    import protenix.model.modules.pairformer as PF

    try:
        from fpf_triatt_epi.epilogue import triatt_epilogue as _epi_k, fn_block_residual as _epi_block
        from fpf_triatt_pro.prologue import triatt_prologue as _pro, get_cache as _gc, PINNED_CONFIG as _PC
    except Exception as e:
        _STATS["applied"].append(f"BLK2:unavailable({e!r})")
        return
    _orig = PF.PairformerBlock.forward
    _VERIFIED = {(256, 256)}  # (C, H*D) shapes that match upstream bitwise on sm_90.

    def supported(module, z):
        try:
            if gpu_arch(z.device) not in _ARCH_VERIFIED_BLK2:
                _say_once(
                    ("blk2arch", gpu_arch(z.device)),
                    f"BLK2: no cells for gpu_arch={gpu_arch(z.device)}: this GPU has no tuned configurations for the "
                    "triangle attention prologue/epilogue or the fused transition. Falling back to the original "
                    "Pairformer block (identical output).",
                )
                return False
            return (int(module.c_in), int(module.mha.no_heads * module.mha.c_hidden)) in _VERIFIED and z.shape[
                -1
            ] == 256
        except Exception:
            return False

    def blk_forward(
        self,
        s,
        z,
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        if (
            (not inplace_safe)
            or triangle_attention != "cuequivariance"
            or pair_mask is not None
            or (chunk_size is not None and _BLK_CHUNKED in ("", "0"))
            or z.dtype != torch.bfloat16
            or z.shape[-2] <= 16
            or self.training
            or z.dim() != 3
        ):
            _STATS["blk_fallback"] = _STATS.get("blk_fallback", 0) + 1
            return _orig(
                self,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        if not supported(self.tri_att_start, z):
            _STATS["blk_fallback_c"] = _STATS.get("blk_fallback_c", 0) + 1
            return _orig(
                self,
                s,
                z,
                pair_mask=pair_mask,
                triangle_multiplicative=triangle_multiplicative,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        shape0 = tuple(z.shape)
        if getattr(self.tri_mul_out, "_deadskip", False):
            _STATS["blk_deadskip_stmts"] = _STATS.get("blk_deadskip_stmts", 0) + 1
        else:
            z = self.tri_mul_out(
                z,
                mask=pair_mask,
                inplace_safe=inplace_safe,
                _add_with_inplace=True,
                triangle_multiplicative=triangle_multiplicative,
            )
        if getattr(self.tri_mul_in, "_deadskip", False):
            _STATS["blk_deadskip_stmts"] = _STATS.get("blk_deadskip_stmts", 0) + 1
        else:
            z = self.tri_mul_in(
                z,
                mask=pair_mask,
                inplace_safe=inplace_safe,
                _add_with_inplace=True,
                triangle_multiplicative=triangle_multiplicative,
            )
        ptr0 = z.data_ptr()
        # Modules marked `_deadskip` output zeros, so skipping them is exact.
        if getattr(self.tri_att_start, "_deadskip", False):
            _STATS["blk_deadskip_stmts"] = _STATS.get("blk_deadskip_stmts", 0) + 1
        elif _xl_lean(z):
            z += self.tri_att_start(
                z, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size
            )
            _XL_MEM["lean_triatt_stmts"] += 1
        elif _BLK2_TRI_OK.get("v", True) and not _triatt_below_floor(z):
            _blk2_triatt_or_stock(
                self.tri_att_start, z, False, _epi_k, _pro, _gc, triangle_attention, inplace_safe, chunk_size
            )
        else:
            z += self.tri_att_start(
                z, mask=None, triangle_attention=triangle_attention, inplace_safe=inplace_safe, chunk_size=chunk_size
            )
        if getattr(self.tri_att_end, "_deadskip", False):
            _STATS["blk_deadskip_stmts"] = _STATS.get("blk_deadskip_stmts", 0) + 1
        elif _xl_lean(z):
            z += self.tri_att_end(
                z.transpose(-2, -3),
                mask=None,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            ).transpose(-2, -3)
            _XL_MEM["lean_triatt_stmts"] += 1
        elif _BLK2_TRI_OK.get("v", True) and not _triatt_below_floor(z):
            _blk2_triatt_or_stock(
                self.tri_att_end, z, True, _epi_k, _pro, _gc, triangle_attention, inplace_safe, chunk_size
            )
        else:
            z += self.tri_att_end(
                z.transpose(-2, -3),
                mask=None,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            ).transpose(-2, -3)
        assert tuple(z.shape) == shape0 and z.data_ptr() == ptr0, (
            f"BLK2: z changed shape or storage during triangle attention (shape before: {shape0}, "
            f"after: {tuple(z.shape)})"
        )
        _STATS["blk2_tri_calls"] = _STATS.get("blk2_tri_calls", 0) + 2
        if getattr(self.pair_transition, "_deadskip", False):
            _STATS["blk_deadskip_stmts"] = _STATS.get("blk_deadskip_stmts", 0) + 1
        elif os.environ.get("PTX_BLK_TRANS", "fusion") == "fusion":
            z = _TRC.block_pair_transition(self.pair_transition, z)
        else:
            z += self.pair_transition(z)
        _STATS["blk_calls"] = _STATS.get("blk_calls", 0) + 1
        if chunk_size is not None:
            _STATS["blk_calls_chunked"] = _STATS.get("blk_calls_chunked", 0) + 1
        assert tuple(z.shape) == shape0, f"BLK2: z changed shape from {shape0} to {tuple(z.shape)} within the block"
        if self.c_s > 0:
            s = s + self.attention_pair_bias(a=s, s=None, z=z)
            s = s + self.single_transition(s)
        return s, z

    attname = "cueq"
    sel = os.environ.get("PTX_BLK_ATT", "")
    if ":" in sel:  # Custom attention kernel given as "module:attr", used at N >= PTX_BLK_ATT_PROVIDER_MIN_TOKENS.
        try:
            import importlib

            _modp, _attr = sel.split(":", 1)
            _prov = getattr(importlib.import_module(_modp.strip()), _attr.strip())
            _pmin = int(os.environ.get("PTX_BLK_ATT_PROVIDER_MIN_TOKENS", "512") or 0)
            _below = None
            try:
                if not os.environ.get("PF_TRIATTN_TABLE"):
                    _kc = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party",
                        "fpf_triatt_k2b",
                        "K2B_CELLS.json",
                    )
                    if os.path.exists(_kc):
                        os.environ["PF_TRIATTN_TABLE"] = _kc
                import fpf_triatt_k2b as _K

                _below = _K.attn_k2b
            except Exception as _e:
                _below = None

            def _routed(q5, k5, v5, bias, mask=None, scale=None, _p=_prov, _b=_below, _pmin=_pmin):
                n = int(q5.shape[-2])
                if n >= _pmin:
                    _STATS["blk_att_provider_calls"] = _STATS.get("blk_att_provider_calls", 0) + 1
                    return _p(q5, k5, v5, bias, mask=mask, scale=scale)
                if _b is not None:
                    _STATS["blk_att_k2b_calls_below_provider_min"] = (
                        _STATS.get("blk_att_k2b_calls_below_provider_min", 0) + 1
                    )
                    return _b(q5, k5, v5, bias, mask=mask, scale=scale)
                import protenix.model.triangular.layers as TL

                q, k, v = (t[0] if t.dim() == 5 and t.shape[0] == 1 else t for t in (q5, k5, v5))
                return TL.cuequivariance_triangular_attn(
                    q, k, v, bias if bias.dim() == 4 else bias.unsqueeze(0), None, scale
                )

            _routed.__name__ = f"provider[{sel}]"
            _routed.__module__ = "ptx_trunk2_levers"
            _BLK_ATT["fn"] = _routed
            try:
                _pm = importlib.import_module(_modp.strip())
                _meta = dict(getattr(_pm, "PROVIDER", {}) or {})
                _BLK_ATT_META.update(
                    kv_pad=int(_meta.get("kv_pad", 1) or 1),
                    bias_pad_fill=_meta.get("bias_pad_fill"),
                    wants_kv_len=bool(_meta.get("wants_kv_len", False)),
                    name=str(_meta.get("name", sel)),
                    label=str(_meta.get("label", "TIER2")),
                    refused_exc=((getattr(_pm, "Refused"),) if hasattr(_pm, "Refused") else ()),
                    raw=_prov,
                    min_tokens=_pmin,
                )
                if _BLK_PADDED > 1 and _BLK_ATT_META["kv_pad"] > 1:
                    # The padded path calls the custom kernel directly, not through `_routed`.
                    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                        print(
                            f"[FPF] ARM=T padded layout ACTIVE: PTX_BLK_PADDED={_BLK_PADDED}, kernel "
                            f"{_BLK_ATT_META['name']} kv_pad={_BLK_ATT_META['kv_pad']} "
                            f"bias_pad_fill={_BLK_ATT_META['bias_pad_fill']} (output may differ from the "
                            "original implementation)",
                            flush=True,
                        )
                    attname += f",padded={_BLK_PADDED}"
                elif _BLK_PADDED > 1:
                    print(
                        f"[FPF] ARM=T padded layout requested (PTX_BLK_PADDED={_BLK_PADDED}), but an "
                        f"attention kernel with kv_pad={_BLK_ATT_META['kv_pad']} does not support it. "
                        "Falling back to the unpadded layout.",
                        flush=True,
                    )
            except Exception as _e:
                _STATS["applied"].append(f"BLK_ATT:provider meta unavailable({_e!r})")
            attname = f"PROVIDER({sel},tier2,min_tokens={_pmin},below={'k2b' if _below is not None else 'cueq'})"
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"[FPF] ARM=T attention kernel: {sel} for N>={_pmin} ({'K2B' if _below is not None else 'cuEq'} "
                    "for smaller inputs). Output may differ from the original implementation.",
                    flush=True,
                )
        except Exception as e:
            _STATS["applied"].append(f"BLK_ATT:provider {sel} unavailable({e!r}) -> cueq")
            attname = "cueq"
    elif sel in ("k2b", "k2"):
        try:
            if not os.environ.get("PF_TRIATTN_TABLE"):
                _kc = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "third_party",
                    "fpf_triatt_k2b",
                    "K2B_CELLS.json",
                )
                if os.path.exists(os.environ.get("FPF_K2B_CELLS_JSON", _kc)):
                    os.environ["PF_TRIATTN_TABLE"] = os.environ.get("FPF_K2B_CELLS_JSON", _kc)
            import fpf_triatt_k2b as _K

            _BLK_ATT["fn"] = _K.attn_k2b if sel == "k2b" else _K.attn_k2
            attname = (
                sel.upper()
                + "(tier2)"
                + (f",min_tokens={_BLK_ATT_MIN_TOK}" if _BLK_ATT_MIN_TOK else ",min_tokens=0(off)")
            )
            try:
                import triatt_k2b as _TK

                _eff = dict((_TK._CONFIG_TABLE.get(32) or [(None, {})])[-1][1])
                _key = getattr(_TK, "_PF_TABLE_KEY", None)
                _src = f"K2B_CELLS[{_key}]" if _key else "package default"
                if _key and str(_key).upper().find("UNTESTED") >= 0:
                    _src += " (in use, but its outputs are untested on this compute capability)"
                    print(f"[FPF] ARM=T K2B launch configuration: {_src}", flush=True)
                if os.environ.get("PTX_K2B_MAXNREG", ""):
                    _mx = int(os.environ["PTX_K2B_MAXNREG"])
                    for _D in (16, 32):
                        _TK._CONFIG_TABLE[_D] = [(ms, dict(c, MAXNREG=_mx)) for (ms, c) in _TK._CONFIG_TABLE[_D]]
                    _eff = dict(_TK._CONFIG_TABLE[32][-1][1])
                    _src += " + PTX_K2B_MAXNREG"
                _STATS["k2b_cells"] = {
                    "key": _key,
                    "source": _src,
                    "effective_D32": _eff,
                    "table": os.environ.get("PF_TRIATTN_TABLE", ""),
                }
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    print(f"[FPF] ARM=T K2B launch configuration from {_src} for head dimension 32: {_eff}", flush=True)
                attname += f",cells={'package' if _src.startswith('package') else _key},maxnreg={_eff.get('MAXNREG')}"
            except Exception as _e:
                _STATS["k2b_cells"] = {"error": repr(_e)[:160]}
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    (
                        (
                            "[FPF] ARM=T size threshold set by fpf_smalln: exact TriMul and cuEquivariance attention "
                            f"below {os.environ.get('FPF_SMALLN_K2B_MIN_TOKENS')} tokens, K2B and Triton TriMul "
                            f"otherwise (PTX_T_MIN_TOKENS={os.environ.get('PTX_T_MIN_TOKENS')})"
                        )
                        if os.environ.get("FPF_SMALLN", "0") not in ("", "0")
                        else (
                            "[FPF] ARM=T size thresholds (fpf_smalln not enabled): K2B "
                            f"min_tokens={_BLK_ATT_MIN_TOK}, TriMul min_tokens={_T_MIN_TOK} (0=off). Smaller inputs "
                            "use the exact implementation."
                        )
                    ),
                    flush=True,
                )
        except Exception as e:
            _STATS["applied"].append(f"BLK_ATT:{sel} unavailable({e!r}) -> cueq")
    PF.PairformerBlock.forward = blk_forward
    _STATS["applied"].append(
        f"BLK:2(pro+{attname}+epi"
        + "+transition_core"
        + (f",chunked={_BLK_CHUNKED}" if _BLK_CHUNKED not in ("", "0") else "")
        + ")"
    )


_DXA_REPORT = None
_TXA_REPORT = None


def apply_from_env():
    t1 = os.environ.get("PTX_T1_TRANS", "")
    if t1:
        _apply_t1(t1)
    trw = os.environ.get("PTX_TRANSITION", "")
    if trw:  # Install after the PTX_T1_TRANS patch so unhandled calls fall back to it.
        _STATS["applied"].append(_TRC.apply(trw))
    t2 = os.environ.get("PTX_T2_NOCOPY", "")
    if t2:
        _apply_t2(t2)
    zt = os.environ.get("PTX_ZT", "")
    if zt:
        _apply_t2b(zt)
    og = os.environ.get("PTX_OG", "")
    if og:
        _apply_og(og)
    if os.environ.get("PTX_BLK", "") == "1":
        _apply_blk()
    elif os.environ.get("PTX_BLK", "") == "2":
        _apply_blk2()
    if os.environ.get("PTX_DEADSKIP", ""):
        _apply_deadskip(os.environ["PTX_DEADSKIP"])
    if os.environ.get("PTX_PWA_ZCACHE", "") == "1":
        try:
            from ptx_msa_adapt import pwa_zcache as _PZ

            _STATS["applied"].append("PWAZ:" + str(_PZ.install()))
        except Exception as e:
            _STATS["applied"].append(f"PWAZ:unavailable({e!r})")
    if os.environ.get("PTX_NOMASK", "") == "1":
        _apply_nomask()
    if os.environ.get("PTX_LN_TIER", ""):
        try:
            import protenix_ptx_ln_core as _lnc

            _st = _lnc.install()
            _STATS["applied"].append(f"LNCORE:on(word={_st['word']},core={_st['opt_core']})")
        except Exception as _e:
            _STATS["applied"].append(f"LNCORE:unavailable({_e})"[:200])
            print(
                f"[FPF] LNCORE unavailable, falling back to the original LayerNorm implementation: {_e}",
                file=sys.stderr,
                flush=True,
            )
    # PAD8-EXACT: stock cuEq tri-attention on ceil8-padded q/k/v views + -1e9 bias columns runs the
    # SAME sm80 kernel and is BITWISE == the stock call (probed), at lower cost per call. This path
    # shares zeroed buffers per padded size. It requires mode `exact` and compute capability 8.x or
    # 9.x (cc 10.x excluded: aligned unmasked calls reach cudnn_sm100 there). Calls stay unpadded
    # unless N % 8 != 0 and N >= PTX_E_PAD8_MIN_TOKENS.
    #
    # Padding is labeled 'EXACT-candidate' until checked end to end.
    if os.environ.get("PTX_E_PAD8", "") not in ("", "0"):
        try:
            _cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
            if _cc[0] not in (8, 9):
                _STATS["applied"].append(f"E_PAD8:refused(cc={_cc})")
                print(
                    f"[FPF] PTX_E_PAD8 is not supported on cc={_cc} (requires compute capability 8.x or 9.x). "
                    "Falling back to the unpadded exact implementation.",
                    file=sys.stderr,
                    flush=True,
                )
            elif (
                _BLK_ATT_META.get("raw") is not None
                or _BLK_ATT.get("fn") is not None
                or os.environ.get("PTX_BLK_ATT", "")
            ):
                _STATS["applied"].append("E_PAD8:refused(PTX_BLK_ATT set: Tier-2 attention owns the slot)")
                print(
                    "[FPF] PTX_E_PAD8 applies only to exact (cuEquivariance) attention and is ignored because "
                    "PTX_BLK_ATT is set. Falling back to the configured attention kernel.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                try:
                    import fpf_cueq_pad8exact as _P8  # provider (cc gate {8,9}, kv_len>=104)
                except ImportError:
                    import fpf_pad8exact as _P8
                global _BLK_PADDED
                _BLK_PADDED = 8
                _pmin = int(os.environ.get("PTX_E_PAD8_MIN_TOKENS", "256") or 0)
                _BLK_ATT["fn"] = _pad8_marker  # Sentinel that enables the padded path in `_triatt_block_pro_epi`.
                _BLK_ATT_META.update(
                    kv_pad=8,
                    bias_pad_fill=-1e9,
                    wants_kv_len=True,
                    name="pad8exact(stock cuEq on padded views)",
                    label="EXACT-candidate",
                    refused_exc=((_P8.Refused,)),
                    raw=_P8.attn,
                    min_tokens=max(_pmin, int((getattr(_P8, "PROVIDER", {}) or {}).get("min_tokens", 0) or 0)),
                    only_unaligned=True,
                    provider_module=_P8.__name__,
                )
                _STATS["applied"].append(
                    f"E_PAD8:on({_P8.__name__},min_tokens={_BLK_ATT_META['min_tokens']},cc={_cc[0]}.{_cc[1]})"
                )
                _STATS["pad8"] = getattr(_P8, "STATS", None) or getattr(_P8, "_STATE", None) or {}
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    print(
                        f"[FPF] PTX_E_PAD8 ON via {_P8.__name__}: stock cuEq on ceil8-padded views for N%8!=0, "
                        f"N>={_BLK_ATT_META['min_tokens']} (cc {_cc[0]}.{_cc[1]}); EXACT-candidate until CLI DET "
                        "certifies; counters _STATS['pad8'] + provider report()",
                        file=sys.stderr,
                        flush=True,
                    )
        except Exception as _e:
            _STATS["applied"].append(f"E_PAD8:unavailable({_e!r})"[:160])
            print(
                f"[FPF] WARNING: PTX_E_PAD8 unavailable, falling back to unpadded attention: {_e!r}",
                file=sys.stderr,
                flush=True,
            )
    import protenix_ptx_keep_pool as _kp, protenix_ptx_summary_host as _sh

    if _kp.enabled():
        _STATS["applied"].append(_kp.MARK + ":" + _kp.install())
    if _sh.enabled():
        try:
            _STATS["applied"].append(_sh.MARK + ":" + _sh.install())
        except Exception as _e:
            _STATS["applied"].append(f"{_sh.MARK}:unavailable({_e!r})"[:200])
            print(f"[FPF] PTX_SUMMARY_HOST unavailable: {_e!r}", file=sys.stderr, flush=True)
    if os.environ.get("PTX_DIT_ATTN_EXACT", "0") not in ("", "0"):
        try:
            from protenix_opt import apb_core as _dx

            _STATS["applied"].append(_dx.apply())
            global _DXA_REPORT
            _DXA_REPORT = _dx.report
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(f"[FPF] dit_attn_exact: {_STATS['applied'][-1]}", file=sys.stderr, flush=True)
        except Exception as _e:
            _STATS["applied"].append(f"DITATTN:unavailable({_e!r})"[:200])
            print(f"[FPF] PTX_DIT_ATTN_EXACT unavailable: {_e!r}", file=sys.stderr, flush=True)

    if os.environ.get("PTX_TRIATT_EXACT", "0") not in ("", "0"):
        try:
            from fpf import triatt_exact as _tx

            _STATS["applied"].append(_tx.apply())
            global _TXA_REPORT
            _TXA_REPORT = _tx.report
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(f"[FPF] triatt_exact: {_STATS['applied'][-1]}", file=sys.stderr, flush=True)
        except Exception as _e:  # noqa: BLE001
            _STATS["applied"].append(f"TRIATT_EXACT:unavailable({_e!r})"[:200])
            print(f"[FPF] PTX_TRIATT_EXACT unavailable: {_e!r}", file=sys.stderr, flush=True)

    return report()


def triatt_pro_exactln_c256(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    """Run triangle attention, using the fused prologue only for 256-channel modules."""
    import fpf

    if int(module.c_in) == 256 and int(module.mha.no_heads * module.mha.c_hidden) == 256 and x.shape[-1] == 256:
        from fpf_triatt_pro.triatt import fn_exactln

        _STATS["pro_calls"] = _STATS.get("pro_calls", 0) + 1
        return fn_exactln(
            module,
            x,
            mask=mask,
            chunk_size=chunk_size,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
        )
    _STATS["pro_fallback_c"] = _STATS.get("pro_fallback_c", 0) + 1
    return fpf.original("triatt")(
        module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe
    )


# Skip modules whose near-zero weights make their output exactly 0 (PTX_DEADSKIP).
def _apply_deadskip(manifest_path):
    import json

    try:
        import deadskip as _DS
        import runner.inference as RI
    except Exception as e:
        _STATS["applied"].append(f"DEADSKIP:unavailable({e!r})")
        return
    with open(manifest_path) as _fh:
        man = json.load(_fh)
    # Wrap load_checkpoint so the near-zero check sees the loaded weights.
    _orig_load = RI.InferenceRunner.load_checkpoint

    def init_model(self):
        _orig_load(self)
        ckpt = os.path.join(self.configs.load_checkpoint_dir, f"{self.configs.model_name}.pt")
        if not os.path.exists(ckpt):
            ckpt = man.get("checkpoint_path")
        skipped = _DS.install(self.model, man, ckpt, reprobe=True)
        mods = dict(self.model.named_modules())
        n_tm = 0
        for pth in skipped:
            mod = mods[pth]
            mod._deadskip = True
            # Upstream's in-place path returns z plus the update, so return z, not zeros.
            if type(mod).__name__.startswith("TriangleMultiplication") or "tri_mul" in pth.split(".")[-1]:

                def _tm_fwd(
                    z,
                    mask=None,
                    inplace_safe=False,
                    _add_with_inplace=False,
                    _inplace_chunk_size=256,
                    triangle_multiplicative="torch",
                    **kw,
                ):
                    if inplace_safe and _add_with_inplace:
                        return z
                    dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else z.dtype
                    # Upstream's out-of-place path returns the update, which is exactly 0.
                    return torch.zeros(z.shape, device=z.device, dtype=dt)

                mod.forward = _tm_fwd
                n_tm += 1
        expected = [m["path"] for m in man["modules"] if m.get("probe_pass")]
        on_stock = sorted(set(expected) - set(skipped))
        _rep = getattr(_DS.install, "last_report", None) or []
        reasons = {r["path"]: r.get("reason", "?").split(" ")[0] for r in _rep if r.get("action") == "STOCK"} or {
            p: "?" for p in on_stock
        }
        msg = (
            f"deadskip: {len(skipped)}/{len(expected)} modules skipped (all skipped modules output exactly 0 in this "
            f"process{', including %d TriMul modules' % n_tm}). Modules still running the original code: "
            f"{reasons if on_stock else 'none'}"
        )
        _STATS["deadskip"] = {
            "n": len(skipped),
            "n_expected": len(expected),
            "on_stock": on_stock,
            "n_trimul_inplace_safe": n_tm,
            "manifest_n": len(man["modules"]),
            "msg": msg,
            "gpu_arch": gpu_arch(),
        }
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(msg, flush=True)

    RI.InferenceRunner.load_checkpoint = init_model
    _STATS["applied"].append("DEADSKIP:hooked(load_checkpoint)")


# Optional BlockFuse kernel for the chunked-prologue path, enabled by PTX_BLOCKFUSE_XL=1.
_BLOCKFUSE_STATE = {
    "requested": os.environ.get("PTX_BLOCKFUSE_XL", "0") == "1",
    "installed": False,
    "why": "not requested",
}


def _blockfuse_hook():
    if not _BLOCKFUSE_STATE["requested"]:
        return
    if _XL_CHUNK_MODE != "prologue" or not _XL_CHUNK_TOK:
        _BLOCKFUSE_STATE["why"] = f"inert: chunk_mode={_XL_CHUNK_MODE} chunk_tok={_XL_CHUNK_TOK}"
        return
    try:
        import blockfuse_xl as _bf

        _bf.install(L=sys.modules[__name__], verbose=True)
        _BLOCKFUSE_STATE.update(installed=True, why=_bf._STATE.get("why", "installed"), stats=_bf.stats)
    except Exception as e:
        _BLOCKFUSE_STATE["why"] = f"unavailable: {e!r}"[:400]
        print(
            f"[FPF] blockfuse_xl not installed ({_BLOCKFUSE_STATE['why']}). Falling back to the built-in chunked "
            "prologue for large inputs.",
            file=sys.stderr,
            flush=True,
        )


_blockfuse_hook()


def _blockfuse_report():
    st = dict(_BLOCKFUSE_STATE)
    f = st.pop("stats", None)
    if f is not None:
        try:
            st["stats"] = f()
        except Exception as e:
            st["stats"] = repr(e)
    return st


import atexit as _bf_atexit

if os.environ.get("MODEL_OPT_VERBOSE") == "1":
    _bf_atexit.register(lambda: print(f"[FPF] BLOCKFUSE {_blockfuse_report()}", file=sys.stderr, flush=True))
