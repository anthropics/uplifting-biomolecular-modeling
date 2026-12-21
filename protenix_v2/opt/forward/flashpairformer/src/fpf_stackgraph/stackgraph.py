"""CUDA-graph capture and replay of Protenix's PairformerStack for small inputs.

A captured graph is kept only if its replay bitwise matches an eager run on the same inputs. The
fast LayerNorm, if enabled, must launch on the current stream.
"""

from __future__ import annotations
from opt_core import lost
from opt_core.oom import is_oom
import os, sys, time, json, atexit, collections, contextlib, functools
import torch

ST = {
    "installed": False, "why": None, "ln": None, "captures": 0, "replays": 0, "eager": 0, "eager_ineligible": 0,
    "refused": 0, "check_fail_maxabs": [], "evicted": 0, "oom_skips": 0, "sigs": 0, "capture_s": 0.0, "check_s": 0.0,
    "max_tok": None, "max_sig": None, "noclone": None, "by_ntok": {},
}
_MAX_RAW = os.environ.get("PTX_BLK_GRAPH_MAX", "8").strip().lower()
_AUTO = _MAX_RAW in ("auto", "mem", "budget")  # Limit live graphs by memory instead of by count.
_MAX_SIG = (1 << 30) if _AUTO else int(_MAX_RAW)
_MAX_TOK = int(os.environ.get("PTX_BLK_GRAPH_MAXTOK", "448"))
_MEM_GB_ENV = os.environ.get("PTX_BLK_GRAPH_MEM_GB", "").strip()  # Memory budget in GB for all graph pools combined.
_MEM_FRAC = float(os.environ.get("PTX_BLK_GRAPH_MEM_FRAC", "0.25"))


def _parse_mem_gb(v: str):
    """Parse PTX_BLK_GRAPH_MEM_GB into (budget, source label)."""
    v = (v or "").strip().lower()
    if v in ("", "0", "off", "none"):
        return None, None
    if v == "auto":
        return "auto", "auto(0.30*total)"
    try:
        return float(v) * 2**30, "env"
    except Exception:
        return None, None


_MEM_BYTES0, _MEM_SRC0 = _parse_mem_gb(_MEM_GB_ENV)
_BUDGET = {
    "bytes": (None if _MEM_BYTES0 in (None, "auto") else _MEM_BYTES0),
    "src": _MEM_SRC0,
    "pool_total": 0,
    "per_tok2_max": 0.0,
    "overshoot": 0,
    "lazy_auto": _MEM_BYTES0 == "auto",
    "explicit": _MEM_BYTES0 is not None,
}
_MIN_TOK = int(os.environ.get("PTX_BLK_GRAPH_MINTOK", "17"))
_NOCLONE = os.environ.get("PTX_BLK_GRAPH_NOCLONE", "0") == "1"
_VERBOSE = os.environ.get("PTX_BLK_GRAPH_VERBOSE", "0") == "1"
_TEMPL = os.environ.get("PTX_BLK_GRAPH_TEMPL", "0") == "1"  # Opt-in: also capture the TemplateEmbedder's 2-block stack.
ST["max_tok"], ST["max_sig"], ST["noclone"] = _MAX_TOK, ("auto" if _AUTO else _MAX_SIG), _NOCLONE
ST["mode"] = "auto" if _AUTO else "fixed"
ST["budget_eager"] = 0
ST["pool_bytes_by_ntok"] = {}
ST["templ"] = {"enabled": _TEMPL, "captures": 0, "replays": 0, "eager": 0, "refused": 0}

ST["planned_refs"] = 0
_PLAN = {"sig": None}


def planning() -> bool:
    """Return True while the stack runs an input that qualifies for a CUDA graph, captured or not.

    Some dispatchers check this so the eager run and the graph use the same kernels.
    """
    return _PLAN["sig"] is not None


class _planning:
    __slots__ = ("sig",)

    def __init__(self, sig):
        self.sig = sig

    def __enter__(self):
        _PLAN["sig"] = self.sig if self.sig is not None else "anon"
        ST["planned_refs"] = ST.get("planned_refs", 0) + 1
        return self

    def __exit__(self, *exc):
        _PLAN["sig"] = None
        return False


def report() -> dict:
    d = dict(ST)
    d["check_fail_maxabs"] = list(ST["check_fail_maxabs"])[:8]
    return d


def _log(msg):
    if _VERBOSE:
        print(f"[fpf_stackgraph] {msg}", file=sys.stderr, flush=True)


# Caches keyed by data_ptr, cleared around capture so graphs don't depend on entries that may be evicted.
_GLOBAL_PTR_CACHES = (("fpf_triatt_epi.epilogue", "_WT_CACHE"),)


def _clear_global_ptr_caches():
    n = 0
    for modname, attr in _GLOBAL_PTR_CACHES:
        try:
            mod = sys.modules.get(modname)
            if mod is None:
                continue
            c = getattr(mod, attr, None)
            if isinstance(c, dict) and c:
                n += len(c)
                c.clear()
        except Exception:
            pass
    ST["ptr_cache_clears"] = ST.get("ptr_cache_clears", 0) + n
    return n


def _copy_in(ent, s, z, m):
    if ent.s_in is not None and s is not None:
        ent.s_in.copy_(s)
    ent.z_in.copy_(z)
    if getattr(ent, "m_in", None) is not None and m is not None:
        ent.m_in.copy_(m)


def _eq_opt(a, b):
    if a is None or b is None:
        return (a is None) and (b is None)
    return bool(torch.equal(a, b))


def _maxabs_opt(a, b):
    if a is None or b is None:
        return None
    return float((a.float() - b.float()).abs().max())


class _Entry:
    __slots__ = ("graph", "s_in", "z_in", "m_in", "s_out", "z_out", "armed", "n_tok", "uses", "pool_bytes")


_CACHE: "collections.OrderedDict[tuple, _Entry]" = collections.OrderedDict()


def _tdesc(t):
    return None if t is None else (tuple(t.shape), t.dtype, t.stride(), t.device.index)


def _sig(stack, s, z, kw):
    return (
        id(stack),
        _tdesc(s),
        _tdesc(z),
        _tdesc(kw.get("pair_mask")),
        torch.is_autocast_enabled(),
        torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None,
        kw.get("triangle_multiplicative"),
        kw.get("triangle_attention"),
        bool(kw.get("inplace_safe")),
        kw.get("chunk_size"),
        torch.is_inference_mode_enabled(),
        getattr(torch.backends.cuda.matmul, "fp32_precision", None) or torch.backends.cuda.matmul.allow_tf32,
    )


def _publish_ln_report(LN, r) -> None:
    """Share the fast LayerNorm install report with other modules in this process."""
    try:
        if r.get("bitwise") and not getattr(LN, "_infopt_fastln_report", None):
            LN._infopt_fastln_report = dict(r)
    except Exception:
        pass
    try:
        mod = sys.modules.get("infopt_graphs.protenix")
        if mod is None:
            import importlib

            mod = importlib.import_module("infopt_graphs.protenix")
        FR = getattr(mod, "FASTLN_REPORT", None)
        if isinstance(FR, dict) and not FR.get("bitwise") and r.get("bitwise"):
            FR.update(
                {
                    k: v
                    for k, v in r.items()
                    if k
                    in (
                        "installed", "build_s", "patched_launches", "source_sha256", "patched_source_sha256",
                        "side_stream", "bitwise", "reason", "load_s",
                    )
                }
            )
    except Exception:
        pass


def ensure_stream_ln() -> bool:
    """Ensure LayerNorm launches on the current stream, returning False on failure."""
    if os.environ.get("LAYERNORM_TYPE", "") != "fast_layernorm":
        ST["ln"] = "torch_layernorm(no patch needed)"
        return True
    try:
        import protenix.model.layer_norm.layer_norm as LN

        if getattr(LN, "_infopt_stream_patched", False):
            ST["ln"] = "prebuilt(already)"
            return True
    except Exception as e:
        ST["why"] = f"protenix LN import: {e!r}"
        return False
    pre = os.environ.get("INFOPT_FASTLN_PREBUILT", "")
    if pre:
        try:
            import fastln_prebuilt as FP

            # Check the prebuilt library against its checksums before loading it.
            from protenix_opt.binary_sums import manifest_binary_refusal

            held = manifest_binary_refusal(pre)
            r = (
                FP.install_prebuilt_fastln(pre, require_bitwise=True)
                if held is None
                else {"installed": False, "reason": f"{os.path.basename(pre.rstrip('/'))}: {held}"}
            )
            if r.get("installed"):
                _publish_ln_report(LN, r)
                ST["ln"] = "prebuilt:" + os.path.basename(pre.rstrip("/"))
                return True
            ST["why"] = f"prebuilt refused: {r.get('reason')}"[:300]
        except Exception as e:
            ST["why"] = f"prebuilt import/install: {e!r}"[:300]
    try:
        from infopt_graphs.protenix.fastln_stream import install_stream_correct_fastln

        try:
            import infopt_graphs as _ig

            ST["infopt_graphs"] = f"{getattr(_ig, '__version__', '?')}@{os.path.dirname(getattr(_ig, '__file__', '?'))}"
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(f"[fpf_stackgraph] infopt_graphs {ST['infopt_graphs']}", file=sys.stderr, flush=True)
        except Exception:
            pass
        r = install_stream_correct_fastln(require_bitwise=True)
        if r.get("installed", r.get("ok", False)):
            _publish_ln_report(LN, r)
            ST["ln"] = "rebuilt"
            return True
        ST["why"] = (ST["why"] or "") + f" | fastln_stream refused: {str(r.get('reason', r))[:200]}"
    except Exception as e:
        ST["why"] = (ST["why"] or "") + f" | fastln_stream: {e!r}"[:200]
    return False


def _capture_ctx():
    """Return an autocast context with the weight-cast cache disabled.

    Cached casts would bake in bf16 weight copies that are freed when the outer autocast exits.
    """
    if torch.is_autocast_enabled():
        return torch.autocast("cuda", dtype=torch.get_autocast_gpu_dtype(), cache_enabled=False)
    import contextlib

    return contextlib.nullcontext()


def _unpoison(device_index: int, pool, failed_graph, why: str) -> dict:
    """Restore CUDA allocator and RNG state after a failed capture.

    Raise if the state is still unhealthy.
    """
    from fpf_trunkgraph.recovery import recover_after_failed_capture as _rec

    via = "fpf_trunkgraph.recovery"
    ended = False
    with contextlib.suppress(RuntimeError):
        if torch.cuda.is_current_stream_capturing():  # An interrupt can leave the capture open.
            failed_graph.capture_end()
        # pool() raises unless the capture ended, in which case the graph releases its pool itself.
        ended = failed_graph.pool() is not None
    rep = _rec(
        graph=failed_graph,
        pool=pool,
        device=device_index,
        capture_began=True,
        capture_ended=ended,
        raise_if_unhealthy=True,
    )
    out = {"via": via, "why": why[:160]}
    try:
        out.update(dict(rep))
    except Exception:
        out["result"] = str(rep)[:300]
    return out


_FAILED_GRAPHS = []


@functools.cache
def _capture_stream():
    """Return a high-priority capture stream that the sampler's graphs don't share.

    PyTorch reuses streams of the same priority, and dropping a graph frees the workspace of the
    stream it was captured on.
    """
    return torch.cuda.Stream(priority=-1)


def _live_graphs() -> int:
    return sum(1 for x in _CACHE.values() if x.graph is not None)


def _evict_lru():
    """Trim old graph-less cache entries.

    Graphs are never evicted one at a time, since another graph may hold an address in their pool.
    """
    dead = [k for k, x in _CACHE.items() if x.graph is None]
    while len(_CACHE) > (256 if _AUTO else 4 * _MAX_SIG) and dead:
        _CACHE.pop(dead.pop(0), None)


def _init_budget():
    """Resolve the memory budget on first use."""
    if _BUDGET["bytes"] is None:
        free, total = torch.cuda.mem_get_info()
        if _BUDGET.get("lazy_auto"):
            _BUDGET["bytes"] = 0.30 * float(total)
            _BUDGET["src"] = f"auto=0.30*total({total / 2**30:.0f}GB)"
        else:
            _BUDGET["bytes"] = float(_MEM_FRAC) * float(free)
            _BUDGET["src"] = f"{_MEM_FRAC:.2f}*free({free / 2**30:.1f}GB of {total / 2**30:.0f}GB)"
        ST["budget_gb"] = round(_BUDGET["bytes"] / 2**30, 2)
        ST["budget_src"] = _BUDGET["src"]
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[fpf_stackgraph] CUDA graph memory budget: {ST['budget_gb']} GB ({_BUDGET['src']}). New "
                "input shapes are captured if they fit in the budget, and otherwise use eager execution. "
                "Captured graphs stay in memory.",
                file=sys.stderr,
                flush=True,
            )
    elif "budget_gb" not in ST:
        ST["budget_gb"] = round(_BUDGET["bytes"] / 2**30, 2)
        ST["budget_src"] = _BUDGET["src"]


def _estimate_pool(ntok: int) -> float:
    """Predict the next capture's pool size, scaling with N_token^2."""
    if _BUDGET["per_tok2_max"] > 0:
        return _BUDGET["per_tok2_max"] * ntok * ntok
    return max(0.25 * 2**30, 0.75 * 2**30 * (ntok / 256.0) ** 2)


def _admit(ntok: int):
    """Check whether there is room for another graph, returning (ok, reason)."""
    if not _AUTO:
        lg = _live_graphs()
        if lg >= _MAX_SIG:
            return False, f"{lg}/{_MAX_SIG} live graphs"
        if not _BUDGET.get("explicit"):
            return True, f"{lg}/{_MAX_SIG} live graphs"
    _init_budget()
    est = _estimate_pool(ntok)
    left = _BUDGET["bytes"] - _BUDGET["pool_total"]
    try:
        free_now = torch.cuda.mem_get_info()[0] + (torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    except Exception:
        free_now = float("inf")
    ok = (est <= left) and (est * 1.5 <= free_now)
    why = (
        f"budget {_BUDGET['bytes'] / 2**30:.2f} GB, {_BUDGET['pool_total'] / 2**30:.2f} GB used by {_live_graphs()} "
        f"graphs, N_tok={ntok} needs about {est / 2**30:.2f} GB, {left / 2**30:.2f} GB left in the budget, "
        f"{free_now / 2**30:.1f} GB free on the GPU"
    )
    return ok, why


def _account_pool(ent, pool_bytes: int):
    ntok = int(ent.n_tok)
    pool_bytes = max(int(pool_bytes), 0)
    ent.pool_bytes = pool_bytes
    _BUDGET["pool_total"] += pool_bytes
    if ntok > 0 and pool_bytes > 0:
        _BUDGET["per_tok2_max"] = max(_BUDGET["per_tok2_max"], pool_bytes / float(ntok * ntok))
    ST["pool_bytes_by_ntok"][ntok] = pool_bytes
    ST["pool_gb"] = round(_BUDGET["pool_total"] / 2**30, 3)
    if _AUTO and _BUDGET["bytes"] is not None and _BUDGET["pool_total"] > _BUDGET["bytes"]:
        _BUDGET["overshoot"] += 1
        ST["budget_overshoot"] = _BUDGET["overshoot"]
        print(
            f"[fpf_stackgraph] NOTE: CUDA graph memory use ({_BUDGET['pool_total'] / 2**30:.2f} GB) exceeds the "
            f"budget ({_BUDGET['bytes'] / 2**30:.2f} GB) after N_tok={ntok} was captured. No more graphs will be "
            "captured. Existing graphs stay in memory.",
            file=sys.stderr,
            flush=True,
        )


def _replay(ent, where: str):
    """Replay a graph, exiting the process on failure.

    CUDA errors are sticky, so the remaining inputs would also fail.
    """
    try:
        ent.graph.replay()
    except RuntimeError as ex:
        lost.raise_if_from_a_signal(ex)
        ST["replay_fail"] = ST.get("replay_fail", 0) + 1
        ST["disabled"] = True
        msg = (
            f"[fpf_stackgraph] FATAL: graph replay failed at N_tok={getattr(ent, 'n_tok', '?')} ({where}): {ex!r}. "
            f"Exiting with code 70. Set PTX_BLK_GRAPH=0 to work around this. Statistics: live_graphs={_live_graphs()} "
            f"captures={ST.get('captures')} replays={ST.get('replays')} evicted={ST.get('evicted')} "
            f"full_eager={ST.get('full_eager', 0)}"
        )
        print(msg, file=sys.stderr, flush=True)
        print(msg, flush=True)
        try:
            _write_report_line({"stackgraph_fatal": msg})
        except Exception:
            pass
        os._exit(70)


def _write_report_line(d: dict) -> None:
    p = os.environ.get("PTX_LEVER_REPORT")
    if p:
        import json as _json

        with open(p, "a") as fh:
            fh.write(_json.dumps(d, default=str) + "\n")


def install(model=None) -> str:
    """Patch PairformerStack.forward with the capture and replay wrapper."""
    import protenix.model.modules.pairformer as PF

    if getattr(PF.PairformerStack, "_fpf_stackgraph", False):
        return "already"
    if not torch.cuda.is_available():
        ST["why"] = "no cuda"
        return "off(no cuda)"
    if not ensure_stream_ln():
        ST["installed"] = False
        return "off(no stream-safe LN: " + str(ST["why"])[:200] + ")"
    _orig = PF.PairformerStack.forward

    def forward(self, s, z, pair_mask=None, triangle_multiplicative="torch", triangle_attention="torch", inplace_safe=False, chunk_size=None):
        kw = dict(
            pair_mask=pair_mask,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        base = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and chunk_size is None
            and isinstance(z, torch.Tensor)
            and z.is_cuda
            and z.dim() == 3
            and _MIN_TOK <= z.shape[-2] <= _MAX_TOK
            and inplace_safe
        )
        main_region = (
            base
            and pair_mask is None
            and isinstance(s, torch.Tensor)
            and s.dim() == 2
            and len(self.blocks) >= 8
            and getattr(self.blocks[0], "c_s", 0) > 0
        )
        templ_region = (
            base
            and _TEMPL
            and (s is None)
            and getattr(self.blocks[0], "c_s", -1) == 0
            and isinstance(pair_mask, torch.Tensor)
            and pair_mask.is_cuda
            and len(self.blocks) <= 4
        )
        elig = main_region or templ_region
        region = "templ" if (templ_region and not main_region) else "main"
        if not elig:
            ST["eager_ineligible"] += 1
            return _orig(self, s, z, **kw)
        sig = _sig(self, s, z, kw)
        ent = _CACHE.get(sig)
        if ent is not None and ent.armed and not ST.get("disabled"):
            _CACHE.move_to_end(sig)
            _copy_in(ent, s, z, pair_mask)
            _replay(ent, "armed")
            ent.uses += 1
            ST["replays"] += 1
            if region == "templ":
                ST["templ"]["replays"] += 1
            d = ST["by_ntok"].setdefault(int(z.shape[-2]), {"replays": 0, "captures": 0})
            d["replays"] += 1
            if _NOCLONE:
                return ent.s_out, ent.z_out
            return (None if ent.s_out is None else ent.s_out.clone()), ent.z_out.clone()
        if ent is not None or ST.get("disabled"):
            ST["eager"] += 1
            with _planning(sig):  # Use the same kernels as a graph would, so that the results match.
                return _orig(self, s, z, **kw)
        # Cache full: run new signatures eagerly rather than evict a graph.
        _adm_ok, _adm_why = _admit(int(z.shape[-2]))
        if not _adm_ok:
            ST["full_eager"] = ST.get("full_eager", 0) + 1
            if _AUTO or _BUDGET.get("explicit"):
                ST["budget_eager"] = ST.get("budget_eager", 0) + 1
            fe = ST.setdefault("full_eager_by_ntok", {})
            nt = int(z.shape[-2])
            fe[nt] = fe.get(nt, 0) + 1
            if fe[nt] == 1:
                print(
                    f"[fpf_stackgraph] CUDA graph cache is full ({_adm_why}). Falling back to eager execution "
                    f"(identical output, slower) at N_tok={nt} for the rest of this process. If memory allows, "
                    f"{'raise PTX_BLK_GRAPH_MEM_GB' if _AUTO else 'raise PTX_BLK_GRAPH_MAX (or set it to auto)'}.",
                    file=sys.stderr,
                    flush=True,
                )
            e = _Entry()
            e.armed = False
            e.graph = None
            e.m_in = None
            e.s_in = e.z_in = e.s_out = e.z_out = None
            e.n_tok = nt
            e.uses = 0
            e.pool_bytes = 0
            _CACHE[sig] = e
            _evict_lru()
            ST["eager"] += 1
            with _planning(sig):
                return _orig(self, s, z, **kw)
        # ---- first sighting of this signature: run eagerly, then capture and check.
        with _planning(sig):
            s0 = None if s is None else s.clone()
            z0 = z.clone()
            m0 = None if pair_mask is None else pair_mask.clone()
            torch.cuda.synchronize()
            free0, total = torch.cuda.mem_get_info()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            s_ref, z_ref = _orig(self, s, z, **kw)
            ST["eager"] += 1
            if region == "templ":
                ST["templ"]["eager"] += 1
            torch.cuda.synchronize()
            peak_extra = torch.cuda.max_memory_allocated() - base_alloc
            e = _Entry()
            e.armed = False
            e.graph = None
            e.m_in = None
            e.s_in = e.z_in = e.s_out = e.z_out = None
            e.n_tok = int(z.shape[-2])
            e.uses = 0
            e.pool_bytes = 0
            try:
                free1, _ = torch.cuda.mem_get_info()
                need = 2 * peak_extra + 4 * (
                    z0.numel() * z0.element_size() + (0 if s0 is None else s0.numel() * s0.element_size())
                )
                if free1 + (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) < need:
                    ST["oom_skips"] += 1
                    ST["why"] = (
                        f"CUDA graph capture skipped ({free1 / 2**30:.1f} GB of GPU memory free, "
                        f"{need / 2**30:.1f} GB needed)"
                    )
                    # Warn once per token count.
                    _sk = ST.setdefault("oom_skips_by_ntok", {})
                    _sk[e.n_tok] = _sk.get(e.n_tok, 0) + 1
                    if _sk[e.n_tok] == 1:
                        print(
                            f"[fpf_stackgraph] WARNING: {ST['why']} at N_tok={e.n_tok} (region={region}). Falling "
                            "back to eager execution (identical output, slower) for this input shape. "
                            f"oom_skips={ST['oom_skips']}.",
                            file=sys.stderr,
                            flush=True,
                        )
                    _CACHE[sig] = e
                    _evict_lru()
                    return s_ref, z_ref
                t0 = time.perf_counter()
                e.s_in = None if s0 is None else s0.clone()
                e.z_in = z0.clone()
                e.m_in = None if m0 is None else m0.clone()
                kw_st = dict(kw)
                if e.m_in is not None:
                    kw_st["pair_mask"] = e.m_in
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                # Warm up on a side stream, as in the torch.cuda.graphs docs.
                with contextlib.ExitStack() as after, torch.cuda.stream(side), _capture_ctx():
                    after.callback(torch.cuda.synchronize)  # Sync even on error, before memory is reused.
                    _orig(self, None if e.s_in is None else e.s_in.clone(), e.z_in.clone(), **kw_st)
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                # Free cached blocks so the free-memory delta measures the graph pool.
                torch.cuda.empty_cache()
                _free_c0 = torch.cuda.mem_get_info()[0]
                g = torch.cuda.CUDAGraph()
                pool = torch.cuda.graph_pool_handle()
                dev_idx = z0.device.index if z0.device.index is not None else torch.cuda.current_device()
                _copy_in(e, s0, z0, m0)
                captured, home = False, torch.cuda.current_stream()
                _clear_global_ptr_caches()  # Make the graph compute cached tensors itself, not reuse eager ones.
                try:
                    with _capture_ctx(), torch.cuda.graph(g, pool=pool, stream=_capture_stream(), capture_error_mode="thread_local"):
                        e.s_out, e.z_out = _orig(self, e.s_in, e.z_in, **kw_st)
                    captured = True
                    _clear_global_ptr_caches()  # Keep eager code from reusing tensors in the graph's private pool.
                finally:
                    if not captured:
                        # Drop cache entries made during the failed capture, since their values were never computed.
                        _clear_global_ptr_caches()
                        # Use a new capture stream so later graphs don't share the failed graph's workspace.
                        _capture_stream.cache_clear()
                        try:
                            ST["unpoison"] = _unpoison(dev_idx, pool, g, "capture failed")
                        finally:
                            torch.cuda.set_stream(home)
                        print(
                            f"[fpf_stackgraph] CUDA graph capture failed. Restored the CUDA state: {ST['unpoison']}",
                            file=sys.stderr,
                            flush=True,
                        )
                e.graph = g
                torch.cuda.synchronize()
                try:
                    torch.cuda.empty_cache()
                    _account_pool(e, _free_c0 - torch.cuda.mem_get_info()[0])
                except Exception as _ex:
                    _log(f"pool accounting failed: {_ex!r}")
                ST["capture_s"] += time.perf_counter() - t0
                # Replay on the same inputs and compare bitwise with the eager result.
                t1 = time.perf_counter()
                _copy_in(e, s0, z0, m0)
                _replay(e, "check")
                torch.cuda.synchronize()
                ok = bool(torch.equal(e.z_out, z_ref)) and _eq_opt(e.s_out, s_ref)
                ST["check_s"] += time.perf_counter() - t1
                ST["captures"] += 1
                if region == "templ":
                    ST["templ"]["captures"] += 1
                d = ST["by_ntok"].setdefault(e.n_tok, {"replays": 0, "captures": 0})
                d["captures"] += 1
                if ok:
                    e.armed = True
                    _log(
                        f"CUDA graph enabled for N_tok={e.n_tok} (total capture time {ST['capture_s']:.2f}s) "
                        f"peak_extra={peak_extra / 2**30:.2f}GB"
                    )
                else:
                    ST["refused"] += 1
                    ST["check_fail_maxabs"].append(
                        [
                            e.n_tok,
                            float((e.z_out.float() - z_ref.float()).abs().max()),
                            _maxabs_opt(e.s_out, s_ref),
                            region,
                        ]
                    )
                    if region == "templ":
                        ST["templ"]["refused"] += 1
                    e.graph = None
                    e.s_out = e.z_out = e.s_in = e.z_in = None
                    print(
                        "[fpf_stackgraph] WARNING: CUDA graph replay does not match the eager output at "
                        f"N_tok={e.n_tok} (max absolute difference: {ST['check_fail_maxabs'][-1]}). Falling "
                        "back to eager execution.",
                        file=sys.stderr,
                        flush=True,
                    )
                _CACHE[sig] = e
                ST["sigs"] = len(_CACHE)
                _evict_lru()
            except Exception as ex:
                if is_oom(ex):
                    raise
                # A failed capture can leave CUDA capture state inconsistent, so disable graphs for
                # the process. This call still returns the eager result.
                ST["refused"] += 1
                ST["why"] = f"CUDA graph capture failed (optimization disabled for this process): {ex!r}"[:400]
                ST["disabled"] = True
                e.armed = False
                e.graph = None
                e.s_out = e.z_out = e.s_in = e.z_in = None
                try:
                    _CACHE[sig] = e
                    torch.cuda.synchronize()
                except Exception:
                    pass
                try:
                    import gc

                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                print(f"[fpf_stackgraph] WARNING: {ST['why']}", file=sys.stderr, flush=True)
                lost.raise_if_from_a_signal(ex)
            except BaseException:
                _capture_stream.cache_clear()  # Later graphs must not share this graph's workspace.
                with contextlib.suppress(RuntimeError):
                    torch.cuda.synchronize()  # Let a replay finish before its memory is freed.
                raise
            return s_ref, z_ref

    PF.PairformerStack.forward = forward
    PF.PairformerStack._fpf_stackgraph = True
    PF.PairformerStack._fpf_stackgraph_orig = _orig
    ST["installed"] = True
    _bd = (
        f"{_BUDGET['bytes'] / 2**30:g}GB"
        if _BUDGET["bytes"]
        else ("0.30*total" if _BUDGET.get("lazy_auto") else f"{_MEM_FRAC:.0%} of free at 1st call")
    )
    _ms = f"auto(mem {_bd})" if _AUTO else (f"{_MAX_SIG}" + (f"+mem {_bd}" if _BUDGET.get("explicit") else ""))
    ST["mode_desc"] = _ms
    return (
        f"on(PairformerStack.forward; ln={ST['ln']}; max_sig={_ms}; tok {_MIN_TOK}..{_MAX_TOK}; "
        f"noclone={_NOCLONE}; templ={_TEMPL})"
    )


def uninstall():
    import protenix.model.modules.pairformer as PF

    if getattr(PF.PairformerStack, "_fpf_stackgraph", False):
        PF.PairformerStack.forward = PF.PairformerStack._fpf_stackgraph_orig
        PF.PairformerStack._fpf_stackgraph = False
    _CACHE.clear()
    torch.cuda.empty_cache()


def reset_cache():
    torch.cuda.synchronize()
    _CACHE.clear()
    ST["sigs"] = ST["pool_gb"] = _BUDGET["pool_total"] = 0
    torch.cuda.empty_cache()


def _atexit():
    p = os.environ.get("PTX_LEVER_REPORT", "")
    if p and ST["installed"]:
        try:
            with open(p, "a") as f:
                f.write(json.dumps({"stackgraph": report(), "pid": os.getpid()}, default=str) + "\n")
        except Exception:
            pass


atexit.register(_atexit)


def _fpf_atexit_summary():  # Print a summary line at exit if MODEL_OPT_VERBOSE=1.
    try:
        if ST.get("installed") or ST.get("captures") or ST.get("eager") or ST.get("oom_skips"):
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(f"[fpf_stackgraph] SUMMARY full_eager={ST.get('full_eager', 0)} live_graphs={_live_graphs()} replay_fail={ST.get('replay_fail', 0)} captures={ST.get('captures')} replays={ST.get('replays')} eager={ST.get('eager')} refused={ST.get('refused')} oom_skips={ST.get('oom_skips')} oom_skips_by_ntok={ST.get('oom_skips_by_ntok', {})} evicted={ST.get('evicted')} disabled={ST.get('disabled')} mode={ST.get('mode')} budget_gb={ST.get('budget_gb')} pool_gb={round(_BUDGET['pool_total']/2**30, 3)} distinct_ntok={len(set(int(getattr(x, 'n_tok', 0)) for x in _CACHE.values()))} budget_eager={ST.get('budget_eager', 0)} pool_bytes_by_ntok={ST.get('pool_bytes_by_ntok', {})} max_sig_desc={ST.get('mode_desc', ST.get('max_sig'))} budget_src={ST.get('budget_src')} planned_refs={ST.get('planned_refs', 0)}", file=sys.stderr, flush=True)
    except Exception:
        pass


try:
    import atexit as _atexit

    _atexit.register(_fpf_atexit_summary)
except Exception:
    pass
