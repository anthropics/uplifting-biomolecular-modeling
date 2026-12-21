# Parts are from modeling_esmfold2.py and modeling_esmfold2_common.py in Biohub's fork of transformers.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): adds CUDA graphs and caches, and
# makes fewer host syncs.
"""CUDA graph and host-sync optimizations for ESMFold2 inference.

Trunk calls are captured as CUDA graphs and replayed. A reimplementation of
DiffusionStructureHead.sample keeps upstream's tensor ops unchanged, reduces per-step host syncs,
replays steps after the first from a graph, and draws random numbers in upstream's order. With
`loop_static`, the model runs the kit's re-issue of ESMFold2Model._run_one_loop (the trunk recycling
loop), statement by statement, which uses the graphs' static buffers in place. The optional fused
MSA TriMul changes numerics.
"""

import collections, contextlib, math, os, sys, time, types, weakref
import torch
import torch.nn.functional as F

STATS = collections.Counter()
VERIFY_LOG = []


class _Cfg:
    enabled = True
    lru_trunk = int(os.environ.get("EF2_GRAPH_LRU_TRUNK", "1"))
    # Maximum cached sampler step graphs before all are dropped.
    lru_sampler = int(os.environ.get("EF2_GRAPH_LRU_SAMPLER", "8"))
    warmup = 1
    probe = False
    graph_lm_encoder = False
    esmc_cache_ok = True
    lru_generic = int(os.environ.get("EF2_GRAPH_LRU_GENERIC", "3"))
    lru_pair_bias = int(os.environ.get("EF2_PAIR_BIAS_LRU", "1"))
    # Above this many tokens, graphed regions run eagerly to save memory. 0 means no cap.
    graph_budget_tokens = int(os.environ.get("EF2_GRAPH_BUDGET_TOKENS", "0"))
    # If true, free all graphs before running an over-budget batch, even when memory is available.
    batched_release = bool(int(os.environ.get("EF2_GRAPH_BATCHED_RELEASE", "0")))
    batched_keep_factor = 4.0  # Estimated eager working set, as a multiple of the batched pair tensor's bytes.
    batched_keep_margin_gib = 2.0  # Extra free GiB required beyond the estimated eager working set.
    # Keep an fp32 copy of each cached pair-bias buffer to skip per-step casts.
    bias_f32 = False
    # Per-site budgets: -1 inherits `graph_budget_tokens`, 0 means no cap.
    graph_budget_tokens_trunk = int(os.environ.get("EF2_GRAPH_BUDGET_TOKENS_TRUNK", "-1"))
    graph_budget_tokens_encoder = int(os.environ.get("EF2_GRAPH_BUDGET_TOKENS_ENCODER", "-1"))
    graph_budget_tokens_sampler = int(os.environ.get("EF2_GRAPH_BUDGET_TOKENS_SAMPLER", "-1"))
    # Replace ESMFold2Model._run_one_loop with a version that uses graph static buffers in place.
    loop_static = False
    # Capture the deterministic body of a recycle as one CUDA graph, for up to `recycle_graph_max_tokens` tokens.
    recycle_graph = False
    recycle_graph_max_tokens = int(os.environ.get("EF2_RECYCLE_GRAPH_MAX_TOKENS", "512"))
    # EF2_GRAPH_CAPTURE=0 runs every site eagerly with the same kernels.
    graph_capture = os.environ.get("EF2_GRAPH_CAPTURE", "1").strip().lower() not in ("0", "off", "no", "false", "eager")
    _body_eager = False  # Set inside the recycle-graph body so module wrappers run eagerly.


CFG = _Cfg()
_POOL = {"handle": None}
_BUDGET_SEEN = set()


def _capture_off(where):
    """Return True when graph capture is disabled."""
    if CFG.graph_capture:
        return False
    STATS["graph_capture_off_" + where] += 1
    if ("capture_off", where) not in _BUDGET_SEEN:
        _BUDGET_SEEN.add(("capture_off", where))
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[ef2_opt] graph capture: off (EF2_GRAPH_CAPTURE=0), so {where} runs eagerly without a CUDA graph",
                flush=True,
            )
    return True


def plane_tokens(tokens, batch=1):
    """Return L such that an L x L matrix is as large as a [batch, tokens, tokens] tensor."""
    batch = max(1, int(batch))
    return int(tokens) if batch == 1 else int(math.ceil(int(tokens) * math.sqrt(batch)))


def _over_graph_budget(where, tokens, batch=1, plane_bytes=None):
    """Return True if graph capture is disabled or the input exceeds the token budget.

    May free all graphs to make room for an over-budget batch.
    """
    if _capture_off(where):
        return True
    b = _site_budget(where)
    if tokens is None or not b:
        return False
    from opt_core.mem.graph_gate import decide

    eff = plane_tokens(tokens, batch)
    gate = decide(int(eff), int(b), name=where)
    if gate.capture:
        return False
    STATS["graph_budget_eager_" + where] += 1
    released = ""
    if int(batch) > 1 and (_POOL["handle"] is not None or _SAMPLER_POOL["handle"] is not None):
        keep, why = _batched_region_keeps_generation(plane_bytes, int(batch))
        if keep:
            STATS["graph_budget_batched_kept_" + where] += 1
            released = f" generation=kept({why})"
        else:
            clear_graphs(reason="budget_" + where)
            released = f" pools=released({why})"
    cat = released.split("(")[0] + ("" if "avail=" in released else released)
    if (where, eff, cat) not in _BUDGET_SEEN:
        _BUDGET_SEEN.add((where, eff, cat))
        more = "" if int(batch) <= 1 else f" batch={int(batch)} pair_tokens={int(tokens)}{released}"
        print(
            f"[ef2_opt] graph budget: {where} tokens={eff} > EF2_GRAPH_BUDGET_TOKENS={b}, running eagerly (no "
            f"capture) gate={gate.reason}{more}",
            flush=True,
        )
    return True


def _batched_region_keeps_generation(plane_bytes, batch):
    """Return (keep, reason) for keeping the captured graphs while a batch runs eagerly."""
    if CFG.batched_release:
        return False, "EF2_GRAPH_BATCHED_RELEASE=1"
    if plane_bytes is None:
        return False, "plane_bytes=unknown"
    try:
        free, _total = torch.cuda.mem_get_info()
        reserve = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
    except Exception:
        return False, "mem_get_info=unavailable"
    avail = int(free) + max(0, reserve)
    need = int(CFG.batched_keep_factor * int(plane_bytes) + CFG.batched_keep_margin_gib * 2**30)
    word = f"avail={avail / 2**30:.1f}GiB,need={need / 2**30:.1f}GiB,batch={int(batch)}"
    return (avail >= need), word


def _site_budget(where):
    """Return a site's own graph budget if set, else the global one."""
    if where.startswith("trunk_") or where.startswith("recycle"):
        own = CFG.graph_budget_tokens_trunk
    elif where.startswith("generic_"):
        own = CFG.graph_budget_tokens_encoder
    elif where.startswith("sampler"):
        own = CFG.graph_budget_tokens_sampler
    else:
        own = -1
    return CFG.graph_budget_tokens if own is None or int(own) < 0 else int(own)


def _pair_tokens(args, kwargs):
    """Return the pair token count for the graph budget, or None without 4-D inputs."""
    tensors = [t for t in list(args) + list(kwargs.values()) if torch.is_tensor(t) and t.dim() == 4]
    for t in tensors:
        if t.shape[1] == t.shape[2]:
            return int(t.shape[1])
    if tensors:
        return int(max(max(t.shape[1], t.shape[2]) for t in tensors))
    return None


# Destroying a graph can free the cuBLAS workspace of its capture stream, so graph groups destroyed
# separately use separate streams.
_CAPTURE_STREAMS = {}  # Keyed by (group, device).


def capture_stream(group):
    dev = torch.cuda.current_device()
    st = _CAPTURE_STREAMS.get((group, dev))
    if st is not None:
        return st
    taken = {int(x.cuda_stream) for (g, d), x in _CAPTURE_STREAMS.items() if d == dev}
    dflt = getattr(torch.cuda.graph, "default_capture_stream", None)
    if dflt is not None:
        taken.add(int(dflt.cuda_stream))
    for _ in range(72):
        cand = torch.cuda.Stream()
        if int(cand.cuda_stream) not in taken:
            _CAPTURE_STREAMS[(group, dev)] = cand
            return cand
    raise RuntimeError(
        f"ef2_opt.capture_stream({group!r}): no free pooled CUDA stream found (other capture groups "
        f"use {len(taken)} streams)"
    )


@contextlib.contextmanager
def capture(graph, pool, group):
    """Capture into `graph`.

    If capture fails, the next fold drops all other graphs too.
    """
    stream, _MODE["graph"] = torch.cuda.current_stream(), weakref.ref(graph)
    try:
        with torch.cuda.graph(graph, pool=pool, stream=capture_stream(group), capture_error_mode="thread_local"):
            yield
    except BaseException:
        _MODE["capture_failed"] = True
        if torch.cuda.current_stream() != stream:  # CUDA rejected the capture, so PyTorch left it unfinished.
            from opt_core.capture.graphs import recover_after_failed_capture

            recover_after_failed_capture(graph, pool, raise_if_unhealthy=False)
            torch.cuda.set_stream(stream)
        with contextlib.suppress(Exception):
            graph.reset()  # Reset the failed graph now, or the traceback may keep it alive until new graphs exist.
        raise
    finally:
        _MODE["graph"] = lambda: None


def _pool():
    if _POOL["handle"] is None:
        _POOL["handle"] = torch.cuda.graph_pool_handle()
    return _POOL["handle"]


# Diffusion step graphs use their own pool, so they can be dropped without the trunk graphs.
_SAMPLER_POOL = {"handle": None}


def _sampler_pool():
    if _SAMPLER_POOL["handle"] is None:
        _SAMPLER_POOL["handle"] = torch.cuda.graph_pool_handle()
    return _SAMPLER_POOL["handle"]


def drop_unread_atom_buffers():
    """Drop earlier folds' atom buffers, unless a sampler graph that may read them is left."""
    heads = [vars(head) for head in (*_GRAPHED_SAMPLERS, *(m.structure_head for m in _MODE["models"]))]
    atom = sys.modules.get("ef2_atom")
    if atom and not any(head.get("_ef2opt_step_graphs") or head.get("_dit_rolls") for head in heads):
        for key in [key for key, fold in atom._FILLED.items() if fold != atom._FOLD["n"]]:
            del atom._STATIC[key], atom._FILLED[key]


def clear_sampler_graphs(reason="lru"):
    """Drop all diffusion step graphs and the sampler pool, keeping other graphs."""
    import gc

    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    for sh in list(_GRAPHED_SAMPLERS):
        sh._ef2opt_step_graphs.clear()
    drop_unread_atom_buffers()
    gc.collect()
    _SAMPLER_POOL["handle"] = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    STATS["sampler_graph_clears_" + reason] += 1
    STATS["sampler_generations"] += 1


def drop_graphs_before_a_configure():
    """Drop all graphs, since configuring another model can free cached tensors they read."""
    if _MODE["models"]:
        for m in _MODE["models"]:
            m.__dict__.pop("_ef2opt_warm", None)
        clear_graphs(reason="configure")


def clear_graphs(model=None, reason="shape"):
    """Drop all graphs and the static buffers they read, then start a fresh pool.

    Graphs sharing a pool are freed together after a synchronize.
    """
    import gc

    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    for m in list(_GRAPHED_MODULES):
        m._ef2opt_graphs.clear()
    for sh in list(_GRAPHED_SAMPLERS):
        sh._ef2opt_step_graphs.clear()
    for blk in list(_PB_BLOCKS):
        blk._ef2opt_pb.clear()
    _SWA_STATIC.clear()
    gc.collect()
    _POOL["handle"] = None
    _SAMPLER_POOL["handle"] = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    STATS["graph_clears_" + reason] += 1
    STATS["graph_generations"] += 1


def invariant_report():
    """Return a summary of the graph cache counters."""
    pops = (
        int(STATS.get("individual_graph_pops", 0))
        + int(STATS.get("sampler_graph_evict", 0))
        + int(STATS.get("trunk_graph_evict", 0))
        + int(STATS.get("generic_graph_evict", 0))
        + int(STATS.get("pair_bias_evict", 0))
    )
    return dict(
        individual_graph_pops=pops,
        graph_generations=int(STATS.get("graph_generations", 0)),
        clears={k: int(v) for k, v in STATS.items() if k.startswith("graph_clears_")},
        sampler_generations=int(STATS.get("sampler_generations", 0)),
        unexpected_sampler_miss=int(STATS.get("sampler_graph_unexpected_miss", 0)),
        reset_after_error=int(STATS.get("reset_after_error", 0)),
        ok=(pops == 0),
    )


def reset_after_error():
    """Drop all graphs after an error. Return False if the CUDA context is unusable."""
    STATS["reset_after_error"] += 1
    try:
        torch.cuda.synchronize()
        healthy = True
    except Exception:
        healthy = False
    if healthy:
        try:
            clear_graphs(reason="error")
        except Exception:
            healthy = False
    return healthy


# Graphs and caches are valid only in the numerics mode they were made in, so a mode change drops them all.
_MODE = {"sig": None, "models": [], "graph": lambda: None}


def numerics_mode_signature():
    """Return a signature of kernel backends, chunk sizes, dtype and numerics flags."""
    kb = []
    for m in _MODE["models"]:
        mods = m.__dict__.get("_ef2opt_scan")
        if mods is None:
            mods = [
                (n, sub)
                for n, sub in m.named_modules()
                if hasattr(sub, "_kernel_backend") or hasattr(sub, "_chunk_size")
            ]
            m.__dict__["_ef2opt_scan"] = mods
        kb.append(
            tuple(
                (n, str(getattr(sub, "_kernel_backend", "-")), str(getattr(sub, "_chunk_size", "-"))) for n, sub in mods
            )
        )
        try:
            kb.append(("param_dtype", str(next(m.parameters()).dtype)))
        except Exception:
            pass
    return (
        hash(tuple(kb)),
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        torch.get_float32_matmul_precision(),
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.backends.cudnn.deterministic),
        bool(torch.backends.cudnn.benchmark),
        os.environ.get("NVIDIA_TF32_OVERRIDE"),
    )


def numerics_mode_guard():
    """Drop all graphs and caches if the numerics mode changed. Return True if it did.

    Call this at the start of every graphed forward and cache lookup.
    """
    if _MODE.pop("capture_failed", False):
        drop_graphs_before_a_configure()
    if not int(os.environ.get("EF2_NUMERICS_GUARD", "1")):
        return False
    sig = numerics_mode_signature()
    if _MODE["sig"] is None:
        _MODE["sig"] = sig
        return False
    if sig == _MODE["sig"]:
        return False
    STATS["numerics_mode_changes"] += 1
    try:
        diff = [(a, b) for a, b in zip(_MODE["sig"], sig) if a != b]
    except Exception:
        diff = (_MODE["sig"], sig)
    print(
        "[ef2_opt] numerics mode changed since the last capture, dropping all CUDA graphs and exact "
        f"caches. Changed fields: {diff}",
        flush=True,
    )
    try:
        clear_graphs(reason="numerics_mode")
    except Exception:
        pass
    for cache in (_FEATURE_CACHE_REF, _ESMC_CACHE_REF):
        c = cache.get("obj")
        if c is not None:
            try:
                c.clear()
            except Exception:
                pass
    _MODE["sig"] = sig
    return True


_FEATURE_CACHE_REF = {"obj": None}
_ESMC_CACHE_REF = {"obj": None}

_GRAPHED_MODULES = []
_GRAPHED_SAMPLERS = []
_PB_BLOCKS = []
_SWA_STATIC = {}  # Static sliding-window attention masks, keyed by (B, N, half_window, device).
_FOLD = {"n": 0}


def _tkey(t):
    return None if t is None else (tuple(t.shape), t.dtype)


# CUDA graph capture and replay of FoldingTrunk calls.
def _graphed_trunk_forward(self, pair, pair_attention_mask=None):
    eager = self._ef2opt_eager_forward
    if CFG._body_eager:  # Inside the recycle-graph body, run eagerly without nested graphs.
        return eager(pair, pair_attention_mask=pair_attention_mask)
    numerics_mode_guard()
    if (not CFG.enabled) or torch.is_grad_enabled() or (not pair.is_cuda) or len(self.blocks) == 0:
        return eager(pair, pair_attention_mask=pair_attention_mask)
    if _over_graph_budget(
        "trunk_" + self._ef2opt_name,
        int(pair.shape[1]),
        batch=int(pair.shape[0]),
        plane_bytes=pair.numel() * pair.element_size(),
    ):
        return eager(pair, pair_attention_mask=pair_attention_mask)
    key = (_tkey(pair), _tkey(pair_attention_mask))
    cache = self._ef2opt_graphs
    ent = cache.get(key)
    if ent is None:
        if len(cache) >= CFG.lru_trunk:
            # Never free a single graph from a shared pool. Reset them all.
            clear_graphs(reason="new_shape_" + self._ef2opt_name)
        t0 = time.perf_counter()
        static_in = pair.clone()
        static_mask = pair_attention_mask.clone() if pair_attention_mask is not None else None
        rng_before = torch.cuda.get_rng_state(pair.device)
        n_warm = CFG.warmup
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(n_warm):
                eager(static_in, pair_attention_mask=static_mask)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with capture(g, _pool(), "generation"):
            static_out = eager(static_in, pair_attention_mask=static_mask)
        torch.cuda.synchronize()
        rng_after = torch.cuda.get_rng_state(pair.device)
        if not torch.equal(rng_before, rng_after):
            # The module consumed RNG, so graph replay would change its results. Run it eagerly.
            STATS["trunk_graph_rng_refused_" + self._ef2opt_name] += 1
            torch.cuda.set_rng_state(rng_before, pair.device)
            self.forward = self._ef2opt_eager_forward
            del g
            return eager(pair, pair_attention_mask=pair_attention_mask)
        ent = (g, static_in, static_mask, static_out)
        cache[key] = ent
        STATS["trunk_graph_captures"] += 1
        STATS["trunk_graph_capture_s"] += time.perf_counter() - t0
    else:
        cache.move_to_end(key)
    g, static_in, static_mask, static_out = ent
    if static_in.data_ptr() != pair.data_ptr():  # Skip the copy if `loop_static` already staged the input.
        static_in.copy_(pair)
    else:
        STATS["trunk_copy_in_elided"] += 1
    if static_mask is not None and static_mask.data_ptr() != pair_attention_mask.data_ptr():
        static_mask.copy_(pair_attention_mask)
    g.replay()
    if getattr(self, "_ef2opt_out_alias", False) and static_out.data_ptr() != static_in.data_ptr():
        out = static_out  # The caller consumes this output before the next replay.
        STATS["trunk_clone_out_elided"] += 1
    else:
        out = static_out.clone()
    STATS["trunk_graph_replays"] += 1
    if CFG.probe:
        ref = eager(pair, pair_attention_mask=pair_attention_mask)
        d = (ref.float() - out.float()).abs().max().item()
        VERIFY_LOG.append(("trunk", self._ef2opt_name, tuple(pair.shape), d))
    return out


def install_trunk_graphs(model):
    names = []
    cands = [
        ("folding_trunk", getattr(model, "folding_trunk", None)),
        ("lm_encoder", getattr(model, "lm_encoder", None)),
        ("parcae_coda", getattr(model, "parcae_coda", None)),
    ]
    ch = getattr(model, "confidence_head", None)
    if ch is not None and getattr(ch, "folding_trunk", None) is not None:
        cands.append(("confidence_head.folding_trunk", ch.folding_trunk))
    for name, mod in cands:
        if mod is None or getattr(mod, "_ef2opt_graphed", False):
            continue
        if name == "lm_encoder" and not CFG.graph_lm_encoder:
            continue
        mod._ef2opt_eager_forward = mod.forward
        mod._ef2opt_graphs = collections.OrderedDict()
        mod._ef2opt_name = name
        mod.forward = types.MethodType(_graphed_trunk_forward, mod)
        mod._ef2opt_graphed = True
        _GRAPHED_MODULES.append(mod)
        names.append(name)
    return names


# Diffusion sampler with graphed steps and fewer host syncs.
def sampler_fold_prologue(pair_bias_epoch):
    """Invalidate the cached attention masks and check the numerics mode.

    Samplers must call this before their first step. Pass pair_bias_epoch=True to also invalidate
    the cached pair bias, unless `sample_with_epoch` already did.
    """
    _FOLD["n"] += 1
    if pair_bias_epoch:
        _PB_EPOCH["n"] += 1
    numerics_mode_guard()
    cast = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda")
    if _MODE.setdefault("autocast", cast) != cast:  # Autocast changes dtypes of buffers the sampler graphs read.
        _MODE["autocast"] = cast
        clear_graphs(reason="autocast")
    return _FOLD["n"], _PB_EPOCH["n"]


def pair_bias_cache_blocks():
    """Return the number of attention blocks using the cached pair bias."""
    return len(_PB_BLOCKS)


_DM_TENSOR_KEYS = [
    "x_noisy", "t_hat", "ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "ref_space_uid",
    "tok_idx", "s_inputs", "s_trunk", "z_trunk", "relative_position_encoding", "asym_id", "residue_index", "entity_id",
    "token_index", "sym_id", "token_attention_mask",
]


def _tree_sig(obj):
    if torch.is_tensor(obj):
        return ("T", tuple(obj.shape), obj.dtype)
    if isinstance(obj, dict):
        return ("D", tuple((k, _tree_sig(v)) for k, v in obj.items()))
    if isinstance(obj, (tuple, list)):
        return ("L", tuple(_tree_sig(v) for v in obj))
    return ("V", obj)


def _tree_clone(obj):
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _tree_clone(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_tree_clone(v) for v in obj)
    if isinstance(obj, list):
        return [_tree_clone(v) for v in obj]
    return obj


def _tree_copy_(dst, src):
    if torch.is_tensor(dst):
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
        return
    if isinstance(dst, dict):
        for k in dst:
            _tree_copy_(dst[k], src[k])
        return
    if isinstance(dst, (tuple, list)):
        for a, b in zip(dst, src):
            _tree_copy_(a, b)
        return
    assert dst == src, f"static non-tensor value changed: {dst!r} vs {src!r}"


class _GraphedDiffusionStep:
    """A captured DiffusionModule forward, replayed for steps after the first."""

    def __init__(self, dm, kwargs, cache, num_diffusion_samples):
        self.dm = dm
        self.static_kwargs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        self.static_cache = _tree_clone(cache)
        self.nds = num_diffusion_samples
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(CFG.warmup):
                self._call()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with capture(self.graph, _sampler_pool(), "sampler"):
            out = self._call()
        torch.cuda.synchronize()
        self.static_x_denoised = out["x_denoised"]
        self.static_token_repr = out["token_repr"]

    def _call(self):
        return self.dm(
            **self.static_kwargs,
            num_diffusion_samples=self.nds,
            return_token_repr=True,
            return_atom_repr=False,
            inference_cache=self.static_cache,
        )

    def run(self, kwargs, cache):
        for k, v in kwargs.items():
            sv = self.static_kwargs[k]
            if torch.is_tensor(sv):
                if sv.data_ptr() != v.data_ptr():
                    sv.copy_(v)
            else:
                assert sv == v
        _tree_copy_(self.static_cache, cache)
        self.graph.replay()
        return self.static_x_denoised.clone(), (
            self.static_token_repr.clone() if torch.is_tensor(self.static_token_repr) else self.static_token_repr
        )


def _sample_v2(
    self, z_trunk, s_inputs, s_trunk, relative_position_encoding, ref_pos, ref_charge, ref_mask, ref_element,
    ref_atom_name_chars, ref_space_uid, tok_idx, asym_id, residue_index, entity_id, token_index, sym_id,
    token_attention_mask=None,
    num_diffusion_samples=1,
    num_sampling_steps=None,
    max_inference_sigma=256.0,
    noise_scale=None,
    step_scale=None,
    return_atom_repr=False,
    use_inference_cache=True,
    denoising_early_exit_rmsd=None,
):
    sampler_fold_prologue(pair_bias_epoch=False)
    if (
        (not CFG.enabled)
        or return_atom_repr
        or (denoising_early_exit_rmsd is not None)
        or (not use_inference_cache)
        or (not s_inputs.is_cuda)
        or _over_graph_budget("sampler", int(z_trunk.shape[1]))
    ):
        STATS["sampler_fallback"] += 1
        return self._ef2opt_eager_sample(
            z_trunk=z_trunk,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            relative_position_encoding=relative_position_encoding,
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=ref_mask,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            ref_space_uid=ref_space_uid,
            tok_idx=tok_idx,
            asym_id=asym_id,
            residue_index=residue_index,
            entity_id=entity_id,
            token_index=token_index,
            sym_id=sym_id,
            token_attention_mask=token_attention_mask,
            num_diffusion_samples=num_diffusion_samples,
            num_sampling_steps=num_sampling_steps,
            max_inference_sigma=max_inference_sigma,
            noise_scale=noise_scale,
            step_scale=step_scale,
            return_atom_repr=return_atom_repr,
            use_inference_cache=use_inference_cache,
            denoising_early_exit_rmsd=denoising_early_exit_rmsd,
        )
    with torch.inference_mode():
        n_atoms = tok_idx.shape[1]
        device = s_inputs.device
        target_batch = s_inputs.shape[0] * num_diffusion_samples
        inference_cache = {}
        steps = self.inference_num_steps if num_sampling_steps is None else int(num_sampling_steps)
        schedule = self.inference_noise_schedule(steps, device)
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))
        lam = self.noise_scale if noise_scale is None else float(noise_scale)
        eta = self.step_scale if step_scale is None else float(step_scale)
        # Same RNG draw order as upstream.
        x = schedule[0] * torch.randn(target_batch, n_atoms, 3, device=device, dtype=torch.float32)
        atom_mask = ref_mask.repeat_interleave(num_diffusion_samples, 0).float()
        gammas = torch.where(
            schedule > self.gamma_min, torch.full_like(schedule, self.gamma_0), torch.zeros_like(schedule)
        )
        # Copy the schedules to the host once, not on every step.
        sched_list = schedule.tolist()
        gam_list = gammas.tolist()
        num_steps = len(sched_list) - 1
        x_denoised_prev = None
        token_repr = None
        dm = self.diffusion_module
        base_kwargs = dict(
            ref_pos=ref_pos,
            ref_charge=ref_charge,
            ref_mask=ref_mask,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            ref_space_uid=ref_space_uid,
            tok_idx=tok_idx,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=relative_position_encoding,
            asym_id=asym_id,
            residue_index=residue_index,
            entity_id=entity_id,
            token_index=token_index,
            sym_id=sym_id,
            token_attention_mask=token_attention_mask,
        )
        gstep = None
        # Step 0 runs eagerly and fills the inference cache. Later steps replay a graph.
        for step_idx in range(num_steps):
            sigma_tm_val = float(sched_list[step_idx])
            sigma_t_val = float(sched_list[step_idx + 1])
            gamma_val = float(gam_list[step_idx + 1])
            x, x_denoised_prev = self._center_random_augmentation(x, atom_mask, second_coords=x_denoised_prev)
            t_hat_val = sigma_tm_val * (1.0 + gamma_val)
            eps_std = lam * max(t_hat_val**2 - sigma_tm_val**2, 0.0) ** 0.5
            x_noisy = x + eps_std * torch.randn_like(x)
            t_hat = torch.full((target_batch,), t_hat_val, device=device, dtype=torch.float32)
            kwargs = dict(base_kwargs, x_noisy=x_noisy, t_hat=t_hat)
            if step_idx == 0:
                dm_out = dm(
                    **kwargs,
                    num_diffusion_samples=num_diffusion_samples,
                    return_token_repr=True,
                    return_atom_repr=False,
                    inference_cache=inference_cache,
                )
                x_denoised = dm_out["x_denoised"]
                token_repr = dm_out["token_repr"]
                STATS["sampler_eager_steps"] += 1
            else:
                if gstep is None:
                    sig = (_tree_sig(kwargs), _tree_sig(inference_cache), num_diffusion_samples)
                    gcache = self._ef2opt_step_graphs
                    gstep = gcache.get(sig)
                    if gstep is None:
                        if len(gcache) >= CFG.lru_sampler:
                            clear_sampler_graphs(reason="lru")
                            gcache = self._ef2opt_step_graphs
                        if False:
                            gstep = "eager"
                        else:
                            t0 = time.perf_counter()
                            # Preserve the RNG state across graph capture.
                            rng_state = torch.cuda.get_rng_state(device)
                            gstep = _GraphedDiffusionStep(dm, kwargs, inference_cache, num_diffusion_samples)
                            if not torch.equal(rng_state, torch.cuda.get_rng_state(device)):
                                STATS["sampler_graph_rng_advanced"] += 1
                            torch.cuda.set_rng_state(rng_state, device)
                            gcache[sig] = gstep
                            STATS["sampler_graph_captures"] += 1
                            STATS["sampler_graph_capture_s"] += time.perf_counter() - t0
                    elif gstep is not None:
                        gcache.move_to_end(sig)
                if gstep == "eager":
                    dm_out = dm(
                        **kwargs,
                        num_diffusion_samples=num_diffusion_samples,
                        return_token_repr=True,
                        return_atom_repr=False,
                        inference_cache=inference_cache,
                    )
                    x_denoised = dm_out["x_denoised"]
                    token_repr = dm_out["token_repr"]
                else:
                    x_denoised, token_repr = gstep.run(kwargs, inference_cache)
                    STATS["sampler_graph_replays"] += 1
                if CFG.probe and gstep != "eager":
                    _en = CFG.enabled
                    CFG.enabled = False
                    try:
                        ref_out = dm(
                            **kwargs,
                            num_diffusion_samples=num_diffusion_samples,
                            return_token_repr=True,
                            return_atom_repr=False,
                            inference_cache=inference_cache,
                        )
                    finally:
                        CFG.enabled = _en
                    d = (ref_out["x_denoised"].float() - x_denoised.float()).abs().max().item()
                    VERIFY_LOG.append(("sampler_step", step_idx, tuple(x_noisy.shape), d))
            with torch.autocast(device_type="cuda", enabled=False):
                x_noisy = self._weighted_rigid_align(x_noisy.float(), x_denoised.float(), atom_mask, atom_mask)
            x_noisy = x_noisy.to(dtype=x_denoised.dtype)
            denoised_over_sigma = (x_noisy - x_denoised) / t_hat_val
            x = x_noisy + eta * (sigma_t_val - t_hat_val) * denoised_over_sigma
            x_denoised_prev = x_denoised
        result = {"sample_atom_coords": x, "diff_token_repr": token_repr}
        return result


def install_sampler_graphs(model):
    sh = model.structure_head
    if getattr(sh, "_ef2opt_graphed", False):
        return False
    sh._ef2opt_eager_sample = sh.sample
    sh._ef2opt_step_graphs = collections.OrderedDict()
    sh.sample = types.MethodType(_sample_v2, sh)
    sh._ef2opt_graphed = True
    _GRAPHED_SAMPLERS.append(sh)
    return True


# Optional fused TriMul for the MSA encoder. Changes numerics.
def _msa_trimul_call(C, blk, pb, direction, maskf):
    """Apply one fused TriMul update, with residual, to an MSA block's pair tensor.

    Uses the bf16 weights cached by `ef2_w4` when available, since casting them on every call can
    grow memory.
    """
    W4 = sys.modules.get("ef2_w4")
    st = getattr(W4, "_STATE", None) if W4 is not None else None
    if st and st.get("enabled") and (st.get("weight_cache") or st.get("tx")) and hasattr(W4, "_pub_fused_trimul_w4"):
        return W4._pub_fused_trimul_w4(blk, pb, direction, maskf, wide_ln=True)
    eng = (blk.tri_mul_out if direction == "outgoing" else blk.tri_mul_in)._engine
    p_in_w, g_in_w = eng.split_kernel_weights()
    bf = lambda t: t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)  # noqa: E731
    return C._fused_trimul_with_residual(
        pb,
        direction,
        residual=pb,
        drop_mask=None,
        norm_in_weight=bf(eng.norm_start.weight),
        norm_in_bias=bf(eng.norm_start.bias),
        p_in_weight=bf(p_in_w),
        g_in_weight=bf(g_in_w),
        norm_out_weight=bf(eng.norm_mix.weight),
        norm_out_bias=bf(eng.norm_mix.bias),
        p_out_weight=bf(eng.proj_emit.weight),
        g_out_weight=bf(eng.proj_gate.weight),
        mask=maskf,
        eps=C._EPS,
    )


def _msa_block_forward_fused(self, m, pair, msa_attention_mask, pair_attention_mask):
    import transformers.models.esmfold2.modeling_esmfold2_common as C

    pair = pair + self.outer_product_mean(m, msa_attention_mask)
    if not self.is_final_block:
        m = m + self.msa_pair_weighted_averaging(m, pair, pair_attention_mask)
        m = m + self.msa_transition(m)
    _kb = getattr(self, '_ef2opt_backend_owner', None)
    _fused_mode = (getattr(_kb, '_kernel_backend', 'fused') == 'fused') if _kb is not None else True
    if CFG.enabled and _fused_mode and (not torch.is_grad_enabled()) and pair.is_cuda and C.TRITON_KERNELS_AVAILABLE:
        orig_dtype = pair.dtype
        pb = pair.to(torch.bfloat16)
        maskf = pair_attention_mask.to(pb.dtype) if pair_attention_mask is not None else None
        for direction in ("outgoing", "incoming"):
            pb = _msa_trimul_call(C, self, pb, direction, maskf)
        pair = pb.to(orig_dtype)
        STATS["msa_fused_trimul_calls"] += 2
    else:
        pair = pair + self.tri_mul_out(pair, mask=pair_attention_mask)
        pair = pair + self.tri_mul_in(pair, mask=pair_attention_mask)
    pair = pair + self.pair_transition(pair)
    return m, pair


def install_msa_fused_trimul(model):
    enc = getattr(model, "msa_encoder", None)
    if enc is None:
        return 0
    n = 0
    for blk in enc.blocks:
        if getattr(blk, "_ef2opt_fused", False):
            continue
        blk.forward = types.MethodType(_msa_block_forward_fused, blk)
        blk._ef2opt_fused = True
        # Plain attribute, so the trunk is not registered as a submodule of this block.
        object.__setattr__(blk, "_ef2opt_backend_owner", getattr(model, "folding_trunk", None))
        n += 1
    return n


# Cached SDPA fallback masks for SWA3DRoPEAttention, used when flash-attn is absent.
def _swa_idx_sig(attention_params):
    if len(attention_params) > 2 and torch.is_tensor(attention_params[2]):
        idx = attention_params[2]
        return ("idx", idx.data_ptr(), tuple(idx.shape), idx.dtype)
    return ("none",)


def _swa_build_mask(attention_params, B, N, half_window, device):
    """Build the same boolean mask as upstream's SDPA fallback in SWA3DRoPEAttention.forward."""
    if len(attention_params) > 2 and torch.is_tensor(attention_params[2]):
        idx = attention_params[2]
        valid = torch.zeros(B * N, dtype=torch.bool, device=device)
        valid[idx] = True
        valid = valid.view(B, N)
    else:
        valid = torch.ones(B, N, dtype=torch.bool, device=device)
    rank = torch.cumsum(valid, dim=1) - 1
    within = (rank.unsqueeze(2) - rank.unsqueeze(1)).abs() <= half_window
    allowed = within & valid.unsqueeze(1) & valid.unsqueeze(2)
    allowed |= torch.eye(N, dtype=torch.bool, device=device)
    return allowed.unsqueeze(1), valid


def _swa_allowed_mask(attention_params, B, N, half_window, device):
    """Return static (allowed, valid) SWA masks per (B, N, half_window).

    Captured graphs read these buffers, so they are refreshed in place, never replaced.
    """
    key = (B, N, half_window, str(device))
    ent = _SWA_STATIC.get(key)
    sig = (_FOLD["n"], _swa_idx_sig(attention_params))
    capturing = torch.cuda.is_current_stream_capturing()
    if ent is None:
        if capturing:
            raise RuntimeError("SWA static mask missing during graph capture (step 0 must run eagerly first)")
        # Drop masks from earlier folds that no captured graph reads.
        for old in [k for k, e in _SWA_STATIC.items() if e["sig"][0] != _FOLD["n"] and not e["graphs"]]:
            del _SWA_STATIC[old]
        allowed, valid = _swa_build_mask(attention_params, B, N, half_window, device)
        ent = dict(allowed=allowed, valid=valid, sig=sig, graphs=weakref.WeakSet())
        _SWA_STATIC[key] = ent
        STATS["swa_mask_builds"] += 1
        return ent["allowed"], ent["valid"]
    if capturing:
        ent["graphs"].add(_MODE["graph"]() or capture)  # `capture` stands in for a script's own graph.
    if ent["sig"] != sig:
        if capturing:
            raise RuntimeError("SWA static mask stale during graph capture")
        allowed, valid = _swa_build_mask(attention_params, B, N, half_window, device)
        if CFG.probe:
            VERIFY_LOG.append(("swa_mask_refresh_changed", key[1], 0, float((allowed != ent["allowed"]).any().item())))
        ent["allowed"].copy_(allowed)
        ent["valid"].copy_(valid)
        ent["sig"] = sig
        STATS["swa_mask_refresh"] += 1
    else:
        STATS["swa_mask_hits"] += 1
    return ent["allowed"], ent["valid"]


def _swa_forward_cached(self, x, attention_params):
    C = _common()
    if C.FLASH_ATTN_AVAILABLE or not CFG.enabled:
        return self._ef2opt_eager_forward(x, attention_params)
    B, N = x.shape[:2]
    cos, sin = attention_params[0], attention_params[1]
    x_input = x
    qkv = self.Wqkv(x)
    qkv = qkv.view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 1, 3, 4)
    q, k, v = qkv.unbind(0)
    q, k = C.qk_norm(q), C.qk_norm(k)
    q = C.apply_rotary_emb_3d(q, cos, sin)
    k = C.apply_rotary_emb_3d(k, cos, sin)
    input_dtype = q.dtype
    if q.dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    allowed, valid = _swa_allowed_mask(attention_params, B, N, self.half_window, q.device)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed, scale=self.scale
    ).transpose(1, 2)
    out = out * valid.unsqueeze(-1).unsqueeze(-1)
    out = out.to(input_dtype).reshape(B, N, -1)
    out = out * torch.sigmoid(self.gate_proj(x_input))
    return self.out_proj(out)


def _common():
    import transformers.models.esmfold2.modeling_esmfold2_common as C

    return C


def install_swa_mask_cache(model):
    C = _common()
    n = 0
    for m in model.modules():
        if isinstance(m, C.SWA3DRoPEAttention) and not getattr(m, "_ef2opt_swa", False):
            m._ef2opt_eager_forward = m.forward
            m.forward = types.MethodType(_swa_forward_cached, m)
            m._ef2opt_swa = True
            n += 1
    return n


# CUDA-graph wrapper for the RNG-free lm_encoder and msa_encoder.
def _sig_args(args, kwargs):
    return (tuple(_tree_sig(a) for a in args), tuple((k, _tree_sig(v)) for k, v in sorted(kwargs.items())))


def _graphed_generic_forward(self, *args, **kwargs):
    eager = self._ef2opt_eager_forward
    if CFG._body_eager:
        return eager(*args, **kwargs)
    numerics_mode_guard()
    dev_t = next((a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)), None)
    if (not CFG.enabled) or torch.is_grad_enabled() or dev_t is None or (not dev_t.is_cuda):
        return eager(*args, **kwargs)
    if _over_graph_budget("generic_" + self._ef2opt_name, _pair_tokens(args, kwargs)):
        return eager(*args, **kwargs)
    key = _sig_args(args, kwargs)
    cache = self._ef2opt_graphs
    ent = cache.get(key)
    if ent is None:
        if len(cache) >= max(1, CFG.lru_generic):
            clear_graphs(reason="new_shape_" + self._ef2opt_name)
        t0 = time.perf_counter()
        s_args = [_tree_clone(a) for a in args]
        s_kwargs = {k: _tree_clone(v) for k, v in kwargs.items()}
        dev = dev_t.device
        rng_before = torch.cuda.get_rng_state(dev)
        n_warm = CFG.warmup
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(n_warm):
                eager(*s_args, **s_kwargs)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with capture(g, _pool(), "generation"):
            s_out = eager(*s_args, **s_kwargs)
        torch.cuda.synchronize()
        if not torch.equal(rng_before, torch.cuda.get_rng_state(dev)):
            STATS["generic_graph_rng_refused_" + self._ef2opt_name] += 1
            torch.cuda.set_rng_state(rng_before, dev)
            self.forward = self._ef2opt_eager_forward
            del g
            return eager(*args, **kwargs)
        ent = (g, s_args, s_kwargs, s_out)
        cache[key] = ent
        STATS["generic_graph_captures_" + self._ef2opt_name] += 1
        STATS["generic_graph_capture_s"] += time.perf_counter() - t0
    else:
        cache.move_to_end(key)
    g, s_args, s_kwargs, s_out = ent
    for d_, s_ in zip(s_args, args):
        _tree_copy_(d_, s_)
    for k in s_kwargs:
        _tree_copy_(s_kwargs[k], kwargs[k])
    g.replay()
    STATS["generic_graph_replays"] += 1
    if getattr(self, "_ef2opt_out_alias", False):
        out = s_out  # The caller consumes this output before any graph in the pool replays.
        STATS["generic_clone_out_elided"] += 1
    else:
        out = _tree_clone(s_out)
    if CFG.probe:
        ref = eager(*args, **kwargs)
        rt = ref if torch.is_tensor(ref) else ref[0]
        ot = out if torch.is_tensor(out) else out[0]
        VERIFY_LOG.append(("generic", self._ef2opt_name, tuple(rt.shape), (rt.float() - ot.float()).abs().max().item()))
    return out


def generic_static_entry_sig(mod, arg_sigs, kwargs):
    cache = getattr(mod, "_ef2opt_graphs", None)
    if not cache:
        return None
    return cache.get((tuple(arg_sigs), tuple((k, _tree_sig(v)) for k, v in sorted(kwargs.items()))))


def generic_static_entry(mod, args, kwargs):
    """Return (graph, static_args, static_kwargs, static_out) for these arguments, or None."""
    cache = getattr(mod, "_ef2opt_graphs", None)
    if not cache:
        return None
    return cache.get(_sig_args(args, kwargs))


def install_generic_graphs(model, names=("lm_encoder", "msa_encoder")):
    done = []
    for name in names:
        mod = getattr(model, name, None)
        if mod is None or getattr(mod, "_ef2opt_graphed", False):
            continue
        mod._ef2opt_eager_forward = mod.forward
        mod._ef2opt_graphs = collections.OrderedDict()
        mod._ef2opt_name = name
        mod.forward = types.MethodType(_graphed_generic_forward, mod)
        mod._ef2opt_graphed = True
        _GRAPHED_MODULES.append(mod)
        done.append(name)
    return done


# Trunk recycling loop (ESMFold2Model._run_one_loop re-issued by the kit). Upstream's loop,
# statement by statement, is kept, but it uses the graphs' static buffers in place. The arithmetic
# is unchanged.
def _modeling():
    import transformers.models.esmfold2.modeling_esmfold2 as MOD

    return MOD


def _run_one_loop_v2(self, z, z_init, lm_z, _msa_inputs, pair_mask, a, b_mat, tok_mask, total_steps):
    eager_loop = self._ef2opt_eager_run_one_loop
    ft = getattr(self, "folding_trunk", None)
    if (
        (not CFG.enabled)
        or (not CFG.loop_static)
        or torch.is_grad_enabled()
        or (not torch.is_tensor(z))
        or (not z.is_cuda)
        or ft is None
        or not getattr(ft, "_ef2opt_graphed", False)
    ):
        STATS["loop_static_eager"] += 1
        return eager_loop(
            z=z,
            z_init=z_init,
            lm_z=lm_z,
            _msa_inputs=_msa_inputs,
            pair_mask=pair_mask,
            a=a,
            b_mat=b_mat,
            tok_mask=tok_mask,
            total_steps=total_steps,
        )
    MOD = _modeling()
    F = MOD.F
    numerics_mode_guard()
    if CFG.recycle_graph and total_steps >= 1:
        out = _run_one_loop_g5(self, z, z_init, lm_z, _msa_inputs, pair_mask, a, b_mat, tok_mask, total_steps, MOD)
        if out is not None:
            STATS["recycle_graph_loops"] += 1
            return out
    STATS["loop_static_calls"] += 1
    lm_cfg = self.config.lm_encoder
    _per_loop_lm_dropout = (
        lm_z is not None and getattr(lm_cfg, "per_loop_lm_dropout", False) and getattr(lm_cfg, "lm_dropout", 0.0) > 0.0
    )
    _lm_dropout_p = getattr(lm_cfg, "lm_dropout", 0.0)
    lm_enc = self.lm_encoder
    msa_enc = self.msa_encoder
    msa_runs = msa_enc is not None and _msa_inputs is not None
    # Skip cloning an output only if it is consumed before another graph in the shared pool can overwrite it.
    alias_mods = [
        m
        for m, ok in ((ft, True), (msa_enc, True), (lm_enc, not msa_runs))
        if ok and m is not None and getattr(m, "_ef2opt_graphed", False)
    ]
    staged = {"ent": None, "x_pair_src": None, "x_inputs_src": None}
    az_next = None
    try:
        for m in alias_mods:
            m._ef2opt_out_alias = True
        for it in range(total_steps):
            if _per_loop_lm_dropout:
                assert lm_z is not None
                lm_z_i = F.dropout(lm_z, p=_lm_dropout_p, training=True)
            else:
                lm_z_i = lm_z

            refined_lm_z = None
            if lm_z_i is not None and lm_enc is not None:
                x_arg = None
                if lm_z_i.dtype != z_init.dtype and getattr(lm_enc, "_ef2opt_graphed", False):
                    # Write the dtype cast straight into the LM-encoder graph's static input.
                    ent_l = generic_static_entry_sig(
                        lm_enc, (("T", tuple(lm_z_i.shape), z_init.dtype),), {"pair_attention_mask": pair_mask}
                    )
                    if ent_l is not None:
                        x_arg = ent_l[1][0]
                        x_arg.copy_(lm_z_i)
                        STATS["loop_static_lm_staged"] += 1
                if x_arg is None:
                    x_arg = lm_z_i.to(z_init.dtype)
                lm_z_i = None  # Free intermediates after their last use to lower peak memory.
                refined_lm_z = lm_enc(x_arg, pair_attention_mask=pair_mask)
                x_arg = ent_l = None  # Drop `ent_l` so it can't keep its graph alive past `clear_graphs`.
                has_lm_pair = False
            else:
                has_lm_pair = lm_z_i is not None

            z_inject_pair = z_init
            if has_lm_pair and lm_enc is None:
                z_inject_pair = z_inject_pair + lm_z_i.to(z_inject_pair.dtype)
            lm_z_i = None

            if msa_runs:
                msa_i, mask_i, hd_i, dv_i = MOD.maybe_subsample_msa(
                    _msa_inputs["msa"],
                    _msa_inputs["msa_attention_mask"],
                    _msa_inputs["has_deletion"],
                    _msa_inputs["deletion_value"],
                    max_depth=_msa_inputs["max_depth"],
                    enabled=_msa_inputs["subsample_enabled"],
                )
                B_msa, M, L_msa = msa_i.shape
                msa_oh = F.one_hot(msa_i.permute(0, 2, 1).long(), num_classes=MOD.NUM_RES_TYPES).float()
                msa_attn = (
                    mask_i.permute(0, 2, 1).float()
                    if mask_i is not None
                    else tok_mask[:, :, None].expand(-1, -1, M).float()
                )
                msa_oh = msa_oh * msa_attn.unsqueeze(-1)
                hd = (
                    hd_i.permute(0, 2, 1).float()
                    if hd_i is not None
                    else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
                )
                dv = (
                    dv_i.permute(0, 2, 1).float()
                    if dv_i is not None
                    else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
                )
                x_pair_arg = z_inject_pair
                x_inputs_arg = _msa_inputs["x_inputs"]
                if getattr(msa_enc, "_ef2opt_graphed", False):
                    kw = dict(
                        x_pair=z_inject_pair,
                        x_inputs=_msa_inputs["x_inputs"],
                        msa_oh=msa_oh,
                        has_deletion=hd,
                        deletion_value=dv,
                        msa_attention_mask=msa_attn,
                    )
                    ent = generic_static_entry(msa_enc, (), kw)
                    if ent is not None and z_inject_pair is z_init:
                        s_kwargs = ent[2]
                        if (
                            staged["ent"] is not ent
                            or staged["x_pair_src"] != z_init.data_ptr()
                            or staged["x_inputs_src"] != _msa_inputs["x_inputs"].data_ptr()
                        ):
                            _tree_copy_(s_kwargs["x_pair"], z_inject_pair)
                            _tree_copy_(s_kwargs["x_inputs"], _msa_inputs["x_inputs"])
                            staged["ent"] = ent
                            staged["x_pair_src"] = z_init.data_ptr()
                            staged["x_inputs_src"] = _msa_inputs["x_inputs"].data_ptr()
                            STATS["loop_static_msa_staged"] += 1
                        else:
                            STATS["loop_static_msa_copy_elided"] += 1
                        x_pair_arg = s_kwargs["x_pair"]
                        x_inputs_arg = s_kwargs["x_inputs"]
                msa_pair = msa_enc(
                    x_pair=x_pair_arg,
                    x_inputs=x_inputs_arg,
                    msa_oh=msa_oh,
                    has_deletion=hd,
                    deletion_value=dv,
                    msa_attention_mask=msa_attn,
                ).to(z_inject_pair.dtype)
                msa_oh = msa_attn = hd = dv = x_pair_arg = x_inputs_arg = None
                z_inject_pair = msa_pair if self.config.msa_encoder_overwrite else (z_inject_pair + msa_pair)
                msa_pair = None

            if refined_lm_z is not None:
                z_inject_pair = z_inject_pair + refined_lm_z.to(z_inject_pair.dtype)
            refined_lm_z = None

            injected_pair = self.parcae_input_norm(z_inject_pair)
            z_inject_pair = None
            az = az_next if az_next is not None else a * z
            az_next = None
            z_dtype = z.dtype
            z = None
            lin = F.linear(injected_pair.to(z_dtype), b_mat)
            del injected_pair
            ent_t = ft._ef2opt_graphs.get(
                ((tuple(torch.broadcast_shapes(az.shape, lin.shape)), torch.result_type(az, lin)), _tkey(pair_mask))
            )
            if ent_t is not None:
                z_arg = ent_t[1]
                torch.add(az, lin, out=z_arg)
                STATS["loop_static_trunk_staged"] += 1
            else:
                z_arg = az + lin
            del az, lin
            STATS["loop_static_released"] += 1
            z = ft(z_arg, pair_attention_mask=pair_mask)
            z_arg = None
            if it + 1 < total_steps and _is_static_out(ft, z):
                az_next = a * z  # Use the aliased trunk output before another graph in the pool replays.
    finally:
        for m in alias_mods:
            m._ef2opt_out_alias = False
    if _is_static_out(ft, z):
        z = z.clone()
    return z


def _is_static_out(mod, t):
    """Return whether `t` is one of the graphed module's static output buffers."""
    cache = getattr(mod, "_ef2opt_graphs", None)
    if not cache or not torch.is_tensor(t):
        return False
    return any(torch.is_tensor(e[3]) and e[3].data_ptr() == t.data_ptr() for e in cache.values())


# CUDA graph for a whole recycle.
# Random ops run eagerly in upstream's order, and the deterministic body is captured once per
# shape signature.
def _recycle_body(model, S, MOD):
    """Run one recycle's deterministic body on the tensors in `S` and return the new z."""
    F = MOD.F
    lm_enc = model.lm_encoder
    msa_enc = model.msa_encoder
    z = S["z"]
    z_init = S["z_init"]
    pair_mask = S["pair_mask"]
    refined_lm_z = None
    if S["lm_x"] is not None and lm_enc is not None:
        refined_lm_z = lm_enc(S["lm_x"], pair_attention_mask=pair_mask)
    z_inject_pair = z_init
    if S["lm_x"] is not None and lm_enc is None:
        z_inject_pair = z_inject_pair + S["lm_x"]
    if S["msa"] is not None:
        msa_i, mask_i, hd_i, dv_i = S["msa"]
        B_msa, M, L_msa = msa_i.shape
        msa_oh = F.one_hot(msa_i.permute(0, 2, 1).long(), num_classes=MOD.NUM_RES_TYPES).float()
        msa_attn = (
            mask_i.permute(0, 2, 1).float()
            if mask_i is not None
            else S["tok_mask"][:, :, None].expand(-1, -1, M).float()
        )
        msa_oh = msa_oh * msa_attn.unsqueeze(-1)
        hd = hd_i.permute(0, 2, 1).float() if hd_i is not None else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
        dv = dv_i.permute(0, 2, 1).float() if dv_i is not None else torch.zeros(B_msa, L_msa, M, device=msa_i.device)
        msa_pair = msa_enc(
            x_pair=z_inject_pair,
            x_inputs=S["x_inputs"],
            msa_oh=msa_oh,
            has_deletion=hd,
            deletion_value=dv,
            msa_attention_mask=msa_attn,
        ).to(z_inject_pair.dtype)
        z_inject_pair = msa_pair if model.config.msa_encoder_overwrite else (z_inject_pair + msa_pair)
    if refined_lm_z is not None:
        z_inject_pair = z_inject_pair + refined_lm_z.to(z_inject_pair.dtype)
    injected_pair = model.parcae_input_norm(z_inject_pair)
    z = S["a"] * z + F.linear(injected_pair.to(z.dtype), S["b_mat"])
    return model.folding_trunk(z, pair_attention_mask=pair_mask)


class _RecycleGraph:
    def __init__(self, eager_left):
        self.graph = None
        self.S = None
        self.eager_left = eager_left

    def capture(self, model, live, MOD):
        """Capture the recycle body on static copies of the inputs, then replay it for this recycle."""
        t0 = time.perf_counter()
        S = {k: _tree_clone(v) for k, v in live.items()}
        dev = S["z"].device
        rng_before = torch.cuda.get_rng_state(dev)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with capture(g, _pool(), "generation"):
            z_new = _recycle_body(model, S, MOD)
            S["z"].copy_(z_new)
        torch.cuda.synchronize()
        if not torch.equal(rng_before, torch.cuda.get_rng_state(dev)):
            torch.cuda.set_rng_state(rng_before, dev)
            del g
            raise RuntimeError(
                "ef2_opt G5: cannot capture the recycling step as a CUDA graph because it uses random numbers "
                "(dropout is active in the encoders or trunk)"
            )
        self.graph = g
        self.S = S
        STATS["recycle_graph_captures"] += 1
        STATS["recycle_graph_capture_s"] += time.perf_counter() - t0
        g.replay()
        STATS["recycle_graph_replays"] += 1


def _run_one_loop_g5(self, z, z_init, lm_z, _msa_inputs, pair_mask, a, b_mat, tok_mask, total_steps, MOD):
    """Run the recycling loop with its deterministic body captured as one CUDA graph.

    Returns None, before any RNG draw, if the input is too large or capture is disabled.
    """
    B, N = int(z.shape[0]), int(z.shape[1])
    if plane_tokens(N, B) > CFG.recycle_graph_max_tokens or _over_graph_budget(
        "recycle", N, batch=B, plane_bytes=z.numel() * z.element_size()
    ):
        return None
    F = MOD.F
    lm_cfg = self.config.lm_encoder
    _per_loop_lm_dropout = (
        lm_z is not None and getattr(lm_cfg, "per_loop_lm_dropout", False) and getattr(lm_cfg, "lm_dropout", 0.0) > 0.0
    )
    _lm_dropout_p = getattr(lm_cfg, "lm_dropout", 0.0)
    msa_runs = self.msa_encoder is not None and _msa_inputs is not None
    x_inputs = _msa_inputs["x_inputs"] if msa_runs else None
    tmask = tok_mask if msa_runs else None
    cache = self._ef2opt_graphs
    rg = None
    CFG._body_eager = True
    try:
        for it in range(total_steps):
            if _per_loop_lm_dropout:
                lm_z_i = F.dropout(lm_z, p=_lm_dropout_p, training=True)
            else:
                lm_z_i = lm_z
            msa_draw = None
            if msa_runs:
                msa_draw = tuple(
                    MOD.maybe_subsample_msa(
                        _msa_inputs["msa"],
                        _msa_inputs["msa_attention_mask"],
                        _msa_inputs["has_deletion"],
                        _msa_inputs["deletion_value"],
                        max_depth=_msa_inputs["max_depth"],
                        enabled=_msa_inputs["subsample_enabled"],
                    )
                )
            if it == 0:
                lm_sig = None if lm_z_i is None else ("T", tuple(lm_z_i.shape), z_init.dtype)
                sig = (
                    tuple(_tree_sig(t) for t in (z, z_init, msa_draw, x_inputs, pair_mask, a, b_mat, tmask)),
                    lm_sig,
                    (
                        "g5",
                        bool(_per_loop_lm_dropout),
                        bool(msa_runs),
                        bool(self.config.msa_encoder_overwrite) if msa_runs else None,
                        self.lm_encoder is None,
                    ),
                )
                rg = cache.get(sig)
                if rg is None:
                    if len(cache) >= 1:
                        clear_graphs(reason="new_shape_recycle")  # Keep one recycle signature at a time.
                    warm = self.__dict__.setdefault("_ef2opt_warm", set())
                    rg = _RecycleGraph(eager_left=0 if sig in warm else 1)
                    cache[sig] = rg
                else:
                    cache.move_to_end(sig)
                    if rg.graph is not None:
                        for k, v in (
                            ("z", z),
                            ("z_init", z_init),
                            ("x_inputs", x_inputs),
                            ("pair_mask", pair_mask),
                            ("a", a),
                            ("b_mat", b_mat),
                            ("tok_mask", tmask),
                        ):
                            if v is not None:
                                _tree_copy_(rg.S[k], v)
                        STATS["recycle_fold_staged"] += 1
            resident = rg.graph is not None
            if lm_z_i is None:
                lm_x = None
            elif resident:
                if _per_loop_lm_dropout or it == 0:
                    rg.S["lm_x"].copy_(lm_z_i)
                    STATS["recycle_lm_staged"] += 1
                lm_x = rg.S["lm_x"]
            else:
                lm_x = lm_z_i.to(z_init.dtype)
            if msa_draw is not None and resident:
                _tree_copy_(rg.S["msa"], msa_draw)
            live = {
                "z": (rg.S["z"] if resident else z),
                "z_init": z_init,
                "lm_x": lm_x,
                "msa": msa_draw,
                "x_inputs": x_inputs,
                "pair_mask": pair_mask,
                "a": a,
                "b_mat": b_mat,
                "tok_mask": tmask,
            }
            if not resident:
                if rg.eager_left > 0:
                    z = _recycle_body(self, live, MOD)
                    rg.eager_left -= 1  # Decrement after success so that a failed warm-up repeats.
                    self.__dict__.setdefault("_ef2opt_warm", set()).add(sig)
                    STATS["recycle_eager"] += 1
                else:
                    rg.capture(self, live, MOD)
                    z = rg.S["z"]
                continue
            rg.graph.replay()
            STATS["recycle_graph_replays"] += 1
            z = rg.S["z"]
    finally:
        CFG._body_eager = False
    if rg is not None and rg.graph is not None and z.data_ptr() == rg.S["z"].data_ptr():
        z = z.clone()
    return z


def install_recycle_graph(model):
    """Enable CUDA graph capture of whole recycles.

    Call install_loop_static first.
    """
    if not getattr(model, "_ef2opt_loop_static", False):
        return False
    if not hasattr(model, "_ef2opt_graphs"):
        model._ef2opt_graphs = collections.OrderedDict()
        model._ef2opt_name = "recycle"
        _GRAPHED_MODULES.append(model)
    CFG.recycle_graph = True
    return True


def install_loop_static(model):
    if getattr(model, "_ef2opt_loop_static", False):
        return True
    if not callable(getattr(model, "_run_one_loop", None)) or getattr(model, "folding_trunk", None) is None:
        return False
    model._ef2opt_eager_run_one_loop = model._run_one_loop
    model._run_one_loop = types.MethodType(_run_one_loop_v2, model)
    model._ef2opt_loop_static = True
    CFG.loop_static = True
    return True


# The fused pair-bias kernel uses 32-bit offsets, so large pair tensors are processed in row blocks.
PAIR_BIAS_OFFSET_MAX = 2**31 - 1


def pair_bias_launch_rows(B, Q, K, dim_z, num_heads, bound=PAIR_BIAS_OFFSET_MAX):
    """Return the number of rows of z per pair-bias launch that keeps offsets within `bound`.

    Returns Q if one launch fits, or 0 if a single row exceeds `bound`.
    """
    per_row = int(B) * int(K) * max(int(dim_z), int(num_heads))
    if per_row <= 0 or int(B) * int(Q) * int(K) * max(int(dim_z), int(num_heads)) <= bound:
        return int(Q)
    return min(int(Q), bound // per_row)


def fused_pair_bias_rows(
    fused, z, mask, w_proj_z, pair_norm_w=None, pair_norm_b=None, *, num_heads, bound=PAIR_BIAS_OFFSET_MAX, **kw
):
    """Run upstream's fused pair bias, in row blocks if offsets would exceed `bound`."""
    B, Q, K, D = z.shape
    if pair_bias_launch_rows(B, Q, K, D, num_heads, bound) >= Q:
        return fused(z, mask, w_proj_z, pair_norm_w, pair_norm_b, num_heads=num_heads, **kw)
    # Launch one sample at a time so each row block is a contiguous view of z.
    rows = pair_bias_launch_rows(1, Q, K, D, num_heads, bound)
    if rows < 1:
        raise RuntimeError(
            f"ef2_opt: pair-bias input [B={B}, K={K}, DIM_Z={D}, heads={num_heads}] is too large for the fused "
            f"pair-bias kernel: one row of z exceeds the 32-bit offset limit ({bound})"
        )
    out = None
    for b in range(B):
        zb = z[b : b + 1]
        mb = None if mask is None else mask[b : b + 1]
        for s in range(0, Q, rows):
            e = min(s + rows, Q)
            blk = fused(zb[:, s:e], mb, w_proj_z, pair_norm_w, pair_norm_b, num_heads=num_heads, **kw)
            if out is None:
                out = torch.empty((B, blk.shape[1], Q, K), dtype=blk.dtype, device=blk.device)
            out[b : b + 1, :, s:e].copy_(blk)
            del blk
            STATS["pair_bias_row_launches"] += 1
    return out


def install_pair_bias_rows():
    """Replace upstream's `_fused_pair_bias` with a wrapper that calls fused_pair_bias_rows.

    Returns False if upstream lacks the fused kernel.
    """
    C = _common()
    inner = getattr(C, "_fused_pair_bias", None)
    if inner is None:
        return False
    if getattr(inner, "_ef2opt_rows", False):
        return True

    def _fused_pair_bias_in_bound(z, mask, w_proj_z, pair_norm_w=None, pair_norm_b=None, *, num_heads, **kw):
        return fused_pair_bias_rows(inner, z, mask, w_proj_z, pair_norm_w, pair_norm_b, num_heads=num_heads, **kw)

    _fused_pair_bias_in_bound._ef2opt_rows = True
    _fused_pair_bias_in_bound._ef2opt_inner = inner
    _fused_pair_bias_in_bound.__wrapped__ = inner
    C._fused_pair_bias = _fused_pair_bias_in_bound
    return True


# The diffusion transformer's pair bias is fixed during sampling, so it is cached until the epoch `n` changes.
_PB_EPOCH = {"n": 0, "uncached": False, "fills": 0, "filling": False, "inference": False}


def _apb_forward_cached(self, a, s, z, beta=0.0, attention_mask=None, num_diffusion_samples=1, **kw):
    C = _common()
    eager = self._ef2opt_eager_forward
    if (
        kw
        or (not CFG.enabled)
        or _PB_EPOCH["uncached"]
        or torch.is_grad_enabled()
        or z is None
        or z.dim() != 4
        or not a.is_cuda
    ):
        return eager(
            a, s, z, beta=beta, attention_mask=attention_mask, num_diffusion_samples=num_diffusion_samples, **kw
        )
    bsz, n_queries, d_model = a.shape
    if s is not None:
        x = self.adaln(a, s)
    else:
        x = self.pre_norm(a)
    n_keys = x.shape[1]
    q = self.q_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim)
    kv = self.kv_proj(x)
    k, v = kv.chunk(2, dim=-1)
    k = k.view(bsz, n_keys, self.num_heads, self.head_dim)
    v = v.view(bsz, n_keys, self.num_heads, self.head_dim)
    if z.shape[0] != bsz and num_diffusion_samples > 1:
        z = z.repeat_interleave(num_diffusion_samples, dim=0)
    if attention_mask is not None and attention_mask.shape[0] != bsz and num_diffusion_samples > 1:
        attention_mask = attention_mask.repeat_interleave(num_diffusion_samples, dim=0)
    use_fused = self._can_use_fused_pair_bias(z, n_queries, beta)
    if (not use_fused) and self._can_use_cueq_pair_bias(z, n_queries, beta):
        return eager(a, s, z, beta=beta, attention_mask=attention_mask, num_diffusion_samples=num_diffusion_samples)
    key = (
        "fused" if use_fused else "ref",
        tuple(z.shape),
        z.dtype,
        None if attention_mask is None else tuple(attention_mask.shape),
    )
    ent = self._ef2opt_pb.get(key)

    def compute_bias():
        if use_fused:
            kernel_mask = (
                attention_mask
                if attention_mask is not None
                else torch.ones(bsz, n_queries, device=a.device, dtype=torch.bool)
            )
            pair_norm_w = self.pair_norm.weight
            pair_norm_b = self.pair_norm.bias if self.pair_norm.bias is not None else torch.zeros_like(pair_norm_w)
            z_bf = z if z.dtype == torch.bfloat16 else z.to(torch.bfloat16)
            return C._fused_pair_bias(
                z_bf,
                kernel_mask,
                self.pair_bias_proj.weight,
                num_heads=self.num_heads,
                pair_norm_w=pair_norm_w,
                pair_norm_b=pair_norm_b,
            )
        return self.pair_bias_proj(self.pair_norm(z))

    if ent is None or ent[1] != _PB_EPOCH["n"]:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pair-bias cache miss during graph capture (step 0 must run eagerly first)")
        bias_new = compute_bias()
        if ent is None:
            # Sampler graphs read cached bias buffers by address, so existing buffers are refilled
            # in place. A full cache triggers clear_graphs rather than evicting one entry.
            if len(self._ef2opt_pb) >= CFG.lru_pair_bias:
                clear_graphs(reason="pair_bias_new_key")
            buf = bias_new.clone()
            STATS["pair_bias_new_buffer"] += 1
        else:
            buf = ent[0]
            buf.copy_(bias_new)
        buf32 = None
        if CFG.bias_f32 and use_fused and buf.dtype != torch.float32:
            buf32 = (
                ent[2]
                if (ent is not None and len(ent) > 2 and torch.is_tensor(ent[2]) and ent[2].shape == buf.shape)
                else None
            )
            if buf32 is None:
                buf32 = buf.to(torch.float32)
                STATS["pair_bias_f32_new_buffer"] += 1
            else:
                buf32.copy_(buf)
            STATS["pair_bias_f32_refresh"] += 1
        ent = (buf, _PB_EPOCH["n"], buf32)
        self._ef2opt_pb[key] = ent
        STATS["pair_bias_computes"] += 1
    else:
        STATS["pair_bias_cache_hits"] += 1
        if CFG.probe and not torch.cuda.is_current_stream_capturing():
            VERIFY_LOG.append(
                ("pair_bias", "apb", tuple(ent[0].shape), (compute_bias().float() - ent[0].float()).abs().max().item())
            )
    bias = ent[0]
    if use_fused:
        q_bhqd = q.transpose(1, 2)
        k_bhqd = k.transpose(1, 2)
        v_bhqd = v.transpose(1, 2)
        bias32 = ent[2] if (len(ent) > 2 and ent[2] is not None and q_bhqd.dtype == torch.float32) else None
        if bias32 is not None:
            STATS["pair_bias_f32_served"] += 1
        attn_out = F.scaled_dot_product_attention(
            q_bhqd, k_bhqd, v_bhqd, attn_mask=(bias32 if bias32 is not None else bias.to(q_bhqd.dtype))
        )
        g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
        ctx = g * attn_out.transpose(1, 2)
        out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
        if s is not None:
            out = torch.sigmoid(self.out_gate(s)) * out
        return out
    g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
    logits = torch.einsum("... i h d, ... j h d -> ... i j h", q, k) * self.scale
    logits = logits + bias.to(dtype=logits.dtype)
    if attention_mask is not None:
        min_val = torch.finfo(logits.dtype).min
        mask_bias = torch.where(attention_mask.bool()[:, None, :, None], 0.0, min_val)
        logits = logits + mask_bias.to(dtype=logits.dtype)
    attn = torch.softmax(logits, dim=-2).to(dtype=v.dtype)
    ctx = torch.einsum("... i j h, ... j h d -> ... i h d", attn, v)
    ctx = g * ctx
    out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
    if s is not None:
        out = torch.sigmoid(self.out_gate(s)) * out
    return out


def _called_by_a_script():
    """Return whether user code, not a sampler, called the denoiser.

    Call this only from a denoiser forward hook.
    """
    caller = sys._getframe(2)
    while caller.f_back and caller.f_globals.get("__name__", "").startswith("torch."):
        caller = caller.f_back
    ours = os.path.dirname(caller.f_code.co_filename) == os.path.dirname(__file__)
    return not (ours or caller.f_globals.get("__name__", "").startswith(("esmfold2_opt.", "transformers.")))


def _before_denoiser(dm, args, kwargs):
    """Reuse the pair bias only where upstream reuses its own cache.

    User code may call the denoiser without sample().
    """
    cache = kwargs.get("inference_cache")
    _PB_EPOCH["vetted"] = not (cache and cache.get("_ef2opt_z", 0) is not cache.get("z") and _called_by_a_script())
    if not _PB_EPOCH["vetted"] and "_kit_guarded" in vars(dm):  # A script filled it, so watch.py runs upstream's code.
        _PB_EPOCH["filling"] = False
        return
    if cache and cache.get("_ef2opt_fill") == -1 and not torch.is_grad_enabled():
        # Ignore a cache filled with grad enabled, since that fill skipped the pair-bias buffers.
        cache = kwargs["inference_cache"] = None
    _PB_EPOCH["uncached"] = cache is None
    if cache and not torch.is_grad_enabled() and cache.get("_ef2opt_fill", _PB_EPOCH["fills"]) != _PB_EPOCH["fills"]:
        cache.clear()  # Clear this cache for a refill, since a later fill overwrote the pair-bias buffers.
    _PB_EPOCH["filling"] = cache == {}
    _PB_EPOCH["fills"] += cache == {}
    if cache == {} and torch.is_inference_mode_enabled():
        _PB_EPOCH["inference"] = True
    elif cache == {} and _PB_EPOCH["inference"] and not torch.is_grad_enabled() and _called_by_a_script():
        # Drop all graphs, since buffers made in inference mode can't be refilled outside it.
        clear_graphs(reason="no_grad")
        _PB_EPOCH["inference"] = False
    if cache == {} and any(
        ent[1] == _PB_EPOCH["n"]
        for m in dm.token_transformer.attn_blocks
        for ent in getattr(m, "_ef2opt_pb", {}).values()
    ):
        sampler_fold_prologue(pair_bias_epoch=True)


def _after_denoiser(dm, args, kwargs, result):
    if _PB_EPOCH["filling"] and _called_by_a_script():
        cache = kwargs["inference_cache"]
        cache.update(_ef2opt_fill=-1 if torch.is_grad_enabled() else _PB_EPOCH["fills"], _ef2opt_z=cache.get("z"))


def install_pair_bias_cache(model):
    C = _common()
    sh = model.structure_head
    dm = sh.diffusion_module if hasattr(sh, "diffusion_module") else None
    tt = None
    for m in sh.modules():
        if isinstance(m, C.DiffusionTransformer):
            tt = m
            break
    n = 0
    if tt is None:
        return 0
    for blk in tt.attn_blocks:
        if (
            isinstance(blk, C.AttentionPairBias)
            and hasattr(blk, "pair_norm")
            and not getattr(blk, "_ef2opt_pb_installed", False)
        ):
            blk._ef2opt_eager_forward = blk.forward
            blk._ef2opt_pb = collections.OrderedDict()
            blk.forward = types.MethodType(_apb_forward_cached, blk)
            blk._ef2opt_pb_installed = True
            _PB_BLOCKS.append(blk)
            n += 1
    if not getattr(sh, "_ef2opt_pb_epoch_wrapped", False):
        inner = sh.sample

        def sample_with_epoch(*a, **k):
            _PB_EPOCH["n"] += 1
            return inner(*a, **k)

        sh.sample = sample_with_epoch
        dm.register_forward_pre_hook(_before_denoiser, with_kwargs=True)
        dm.register_forward_hook(_after_denoiser, with_kwargs=True)
        sh._ef2opt_pb_epoch_wrapped = True
    return n


# Caches for seed-independent work, used only after a second call gives a bit-identical result.
class _VerifiedCache:
    def __init__(self, name, max_entries=4):
        self.name, self.max_entries = name, max_entries
        self.d = collections.OrderedDict()

    def clear(self):
        self.d.clear()
        STATS[f"{self.name}_clears"] += 1

    def get(self, key, compute, equal):
        numerics_mode_guard()
        ent = self.d.get(key)
        if ent is not None and ent["state"] == "confirmed":
            self.d.move_to_end(key)
            STATS[f"{self.name}_hits"] += 1
            return ent["value"]
        if ent is not None and ent["state"] == "disabled":
            STATS[f"{self.name}_disabled_calls"] += 1
            return compute()
        val = compute()
        if ent is None:
            while len(self.d) >= self.max_entries:
                self.d.pop(next(iter(self.d)))
            self.d[key] = dict(state="new", value=val)
            STATS[f"{self.name}_stores"] += 1
            return val
        try:
            same = equal(ent["value"], val)
        except Exception as e:
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            same = False
        if same:
            ent["state"] = "confirmed"
            STATS[f"{self.name}_confirmed"] += 1
        else:
            ent["state"] = "disabled"
            ent["value"] = None
            STATS[f"{self.name}_MISMATCH_disabled"] += 1
        return val


def _tensors_equal_tree(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_tensors_equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple)) and len(a) == len(b) and all(_tensors_equal_tree(x, y) for x, y in zip(a, b))
        )
    try:
        return bool(a == b) or repr(a) == repr(b)
    except Exception:
        return repr(a) == repr(b)


_FEATURE_CACHE = _VerifiedCache("feature_cache", max_entries=int(os.environ.get("EF2_FEATURE_CACHE_N", "4")))
_ESMC_CACHE = _VerifiedCache("esmc_cache", max_entries=int(os.environ.get("EF2_ESMC_CACHE_N", "2")))
_FEATURE_CACHE_REF["obj"] = _FEATURE_CACHE
_ESMC_CACHE_REF["obj"] = _ESMC_CACHE


def ensure_cache_capacity(n_items):
    for c in (_FEATURE_CACHE, _ESMC_CACHE):
        if c.max_entries < n_items:
            c.max_entries = int(n_items)
            STATS[f"{c.name}_capacity"] = int(n_items)


def _spi_content_key(input):
    """Return a content-based cache key for a StructurePredictionInput."""
    import hashlib
    import zlib

    parts = [type(input).__name__]
    seqs = getattr(input, "sequences", None)
    if seqs is None:
        return ("repr", repr(input))
    for ch in seqs:
        h = hashlib.sha1()
        msa = getattr(ch, "msa", None)
        depth = -1
        if msa is not None:
            try:
                entries = getattr(msa, "entries", None) or getattr(msa, "sequences", None) or []
                depth = 0
                for e in entries:
                    sq = getattr(e, "sequence", e)
                    h.update(str(sq).encode())
                    h.update(b"|")
                    depth += 1
                h.update("\n".join([getattr(e, "header", None) or "" for e in entries]).encode())
                if getattr(msa, "deletions", None) is not None:
                    h.update(b"%d" % zlib.crc32(msa.deletions.ravel()))
            except Exception:
                h.update(repr(msa).encode())
        parts.append(
            (
                type(ch).__name__, getattr(ch, "id", None), getattr(ch, "sequence", None), getattr(ch, "smiles", None),
                getattr(ch, "ccd", None), repr(getattr(ch, "modifications", None)), depth, h.hexdigest(),
            )
        )
    for extra in ("pocket", "distogram_conditioning", "covalent_bonds"):
        parts.append(repr(getattr(input, extra, None)))
    return hashlib.sha1(repr(parts).encode()).hexdigest()


def install_feature_cache(builder):
    """Cache prepare_input across seeds by input content and device."""
    if getattr(builder, "_ef2opt_fc", False):
        return False
    orig = builder.prepare_input
    pins = collections.OrderedDict()

    def prepare_input_cached(input, seed=None, device=None):
        if not CFG.enabled:
            return orig(input, seed=seed, device=device)
        key = (_spi_content_key(input), str(device))  # Key by content, since a freed input's id() can be reused.
        pins[key] = input
        while len(pins) > _FEATURE_CACHE.max_entries:
            pins.pop(next(iter(pins)))
        grad = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad):  # Inference tensors don't record edits.
            val = _FEATURE_CACHE.get(key, lambda: orig(input, seed=seed, device=device), _tensors_equal_tree)
        feats, cinfos = val
        return dict(feats), cinfos  # Return a new dict. The cached tensors are shared, so callers must not modify them.

    builder.prepare_input = prepare_input_cached
    builder._ef2opt_fc = True
    return True


def install_esmc_cache(model):
    """Cache ESMC hidden states when `lm_mask_pct` is zero."""
    if getattr(model, "_ef2opt_ec", False):
        return False
    orig = model._compute_lm_hidden_states

    def lm_cached(input_ids, asym_id, residue_index, mol_type, tok_mask, lm_mask_pct=0.0):
        if (not CFG.enabled) or (lm_mask_pct or 0.0) > 0.0 or not input_ids.is_cuda:
            return orig(input_ids, asym_id, residue_index, mol_type, tok_mask, lm_mask_pct=lm_mask_pct)
        key = (
            id(model._esmc),
            bool(getattr(model, "_esmc_fp8", False)),
            tuple(input_ids.shape),
            tuple(input_ids.flatten().tolist()),
            tuple(asym_id.flatten().tolist()),
            tuple(residue_index.flatten().tolist()),
            tuple(mol_type.flatten().tolist()),
            tuple(tok_mask.flatten().to(torch.int8).tolist()),
        )
        dev = input_ids.device

        def compute():
            rng = torch.cuda.get_rng_state(dev)
            out = orig(input_ids, asym_id, residue_index, mol_type, tok_mask, lm_mask_pct=lm_mask_pct)
            if not torch.equal(rng, torch.cuda.get_rng_state(dev)):
                STATS["esmc_cache_rng_advanced_DISABLED"] += 1
                CFG.esmc_cache_ok = False
            return out

        if not CFG.esmc_cache_ok:
            return compute()
        return _ESMC_CACHE.get(key, compute, _tensors_equal_tree)

    model._compute_lm_hidden_states = lm_cached
    model._ef2opt_ec = True
    return True


def install(
    model,
    trunk_graphs=True,
    sampler_graphs=True,
    fuse_msa_trimul=False,
    probe=False,
    swa_mask_cache=True,
    encoder_graphs=False,
    pair_bias_cache=False,
    esmc_cache=False,
    builder=None,
    loop_static=False,
    recycle_graph=False,
):
    if model not in _MODE["models"]:
        _MODE["models"].append(model)
    _MODE["sig"] = None
    CFG.probe = bool(probe)
    out = {}
    out["pair_bias_rows"] = install_pair_bias_rows()
    if swa_mask_cache or sampler_graphs:
        out["swa_mask_cache_modules"] = install_swa_mask_cache(model)
    if trunk_graphs:
        out["trunk_graphs"] = install_trunk_graphs(model)
    if sampler_graphs:
        out["sampler_graphs"] = install_sampler_graphs(model)
    if fuse_msa_trimul:
        out["msa_fused_trimul_blocks"] = install_msa_fused_trimul(model)
    if encoder_graphs:
        out["encoder_graphs"] = install_generic_graphs(model)
    if loop_static and trunk_graphs:
        import ef2_srcguard

        # Fail if upstream's source differs from the version `loop_static` expects.
        # `loop_static` repeats ESMFold2Model._run_one_loop statement by statement.
        ef2_srcguard.check("ls")
        out["loop_static"] = install_loop_static(model)
    if recycle_graph and loop_static and trunk_graphs:
        # Reject optimizations that make per-call host-side decisions, which the recycle graph would freeze.
        enc = getattr(model, "msa_encoder", None)
        for m_, what in (
            (enc, "msa_encoder"),
            (getattr(model, "lm_encoder", None), "lm_encoder"),
            (getattr(model, "folding_trunk", None), "folding_trunk"),
        ):
            if m_ is not None and (
                getattr(m_, "_ef2msa2_inner_forward", None) is not None or getattr(m_, "_host_decision_lever", None)
            ):
                raise RuntimeError(
                    "ef2_opt G5 recycle_graph: cannot be combined with optimization "
                    f"{getattr(m_, '_host_decision_lever', 'mh')} on {what}. That optimization makes a decision on "
                    "the CPU at each call, which would be frozen into the CUDA graph."
                )
        out["recycle_graph"] = install_recycle_graph(model)
    if pair_bias_cache:
        # Install after the sampler graphs so `sample_with_epoch` wraps the graphed sampler.
        out["pair_bias_cache_blocks"] = install_pair_bias_cache(model)
    if esmc_cache:
        out["esmc_cache"] = install_esmc_cache(model)
    if builder is not None:
        out["feature_cache"] = install_feature_cache(builder)
    return out


def stats():
    d = dict(STATS)
    if VERIFY_LOG:
        d["verify_n"] = len(VERIFY_LOG)
        d["verify_max_abs_diff_trunk"] = max([v[3] for v in VERIFY_LOG if v[0] == "trunk"] or [0.0])
        d["verify_max_abs_diff_sampler"] = max([v[3] for v in VERIFY_LOG if v[0] == "sampler_step"] or [0.0])
        d["verify_max_abs_diff_generic"] = max([v[3] for v in VERIFY_LOG if v[0] == "generic"] or [0.0])
        d["verify_max_abs_diff_pair_bias"] = max([v[3] for v in VERIFY_LOG if v[0] == "pair_bias"] or [0.0])
        d["verify_n_pair_bias"] = len([v for v in VERIFY_LOG if v[0] == "pair_bias"])
    return d
