# CUDA graph capture of the BoltzGen 0.3.2 design diffusion denoiser step, patched into
# AtomDiffusion.sample.
#
# The loop's random numbers are pre-drawn in upstream's order, and the noise variance uses the same
# two fp32 ops as upstream. The rigid alignment and Euler update stay eager, written as the literal
# upstream expressions with upstream's 0-d step-scale tensor views and Python floats. Outputs match
# upstream's seeded sampler bit for bit on the same GPU.
#
# BG_GRAPH selects `graph`, `predraw` (eager network) or `off`. A failed capture falls back to `predraw`.
import gc, os, sys, time, functools, traceback
from math import sqrt
import torch
from opt_core.lost import raise_if_from_a_signal
from opt_core.oom import is_oom
from boltzgen_opt import print_if_shown as print
from boltzgen_opt.changed_model import foreign

PREDRAW_CHUNK = 32  # Sampling steps whose random numbers are drawn at once.
TRAJ_DEVICE = "cpu"  # Device that holds the returned trajectory tensors.
STATS = {
    "mode": "off",
    "captures": 0,
    "replays": 0,
    "graph_calls": 0,
    "predraw_calls": 0,
    "stock_calls": 0,
    "capture_error": None,
    "capture_s": [],
    "capture_pool_gb": [],
    "sampler_s": [],
    "last": None,
    "cache_hits": 0,
    "predraw_chunk": PREDRAW_CHUNK,
    "predraw_chunks": 0,
    "traj_device": TRAJ_DEVICE,
}
_MAX_GRAPHS = 16  # Maximum cached graphs per diffusion module, evicting the least recently used.
_STEPS = {"design"}


def _log(msg):
    print("[bg_graph_patch] " + msg, file=sys.stderr, flush=True)


def _sig(t):
    return (tuple(t.shape), str(t.dtype), t.device.index, tuple(t.stride()))


class _RecordingDict(dict):
    def __init__(self, d):
        super().__init__(d)
        self.accessed = set()

    def __getitem__(self, k):
        self.accessed.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.accessed.add(k)
        return super().get(k, default)

    def __contains__(self, k):
        self.accessed.add(k)
        return super().__contains__(k)


class _StepGraph:
    """Static buffers and captured CUDA graph of one denoiser step."""

    def __init__(self, diff, key):
        self.diff = diff
        self.key = key
        self.graph = None
        self.static = {}
        self.feats_keys = None
        self.capture_s = None
        self.pool_gb = None
        self.last_used = 0

    def cond_kwargs(self):
        S = self.static
        return dict(s_trunk=S["s_trunk"], s_inputs=S["s_inputs"], feats=S["feats"], diffusion_conditioning=S["dc"])

    def body(self):
        """Run one step from center() to the network call using the static buffers.

        Follows AtomDiffusion.sample loop lines (a3149cf diffusion.py 572-599).
        """
        from boltzgen.model.modules.utils import center

        S = self.static
        diff = self.diff
        atom_coords = center(S["x"], S["atom_mask"])
        if diff.coordinate_augmentation_inference:
            atom_coords = torch.einsum("bmd,bds->bms", atom_coords, S["R"]) + S["tr"]
        eps = S["ns"] * S["sqrt_nv"]
        eps = eps * S["eps"]
        atom_coords_noisy = atom_coords + eps
        # Equivalent to `torch.full((batch,), t_hat)` in upstream's diffusion.py, line 390.
        sigma = S["sigma"]
        sigma.copy_(S["that"].expand(sigma.shape[0]))
        with torch.no_grad():
            den, _net_out = diff.preconditioned_network_forward(
                atom_coords_noisy,
                sigma,
                training=False,
                network_condition_kwargs=dict(multiplicity=S["multiplicity"], **self.cond_kwargs()),
            )
        S["noisy"].copy_(atom_coords_noisy)
        S["den"].copy_(den)


def _clear_cublas_workspaces_now():
    f = _APPLIED["clear_ws_orig"] or getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if f is not None:
        f()


def forget(sampler):
    """Free a sampler's cached step graphs."""
    if vars(sampler).pop("_bg_graphs", None):
        torch.cuda.synchronize()
        _clear_cublas_workspaces_now()


def _get_step_graph(self, x, R, tr, eps, atom_mask, multiplicity, nck):
    dc = nck["diffusion_conditioning"]
    feats = nck["feats"]
    param_key = hash(tuple(p.data_ptr() for p in self.score_model.parameters()))
    key = (
        _sig(x), _sig(R), _sig(tr), _sig(eps), _sig(atom_mask), int(multiplicity), _sig(nck["s_trunk"]),
        _sig(nck["s_inputs"]), tuple((k, _sig(v)) for k, v in sorted(dc.items()) if torch.is_tensor(v)), param_key,
        torch.is_autocast_enabled(), torch.get_float32_matmul_precision(),
    )
    cache = getattr(self, "_bg_graphs", None)
    if cache is None:
        cache = self._bg_graphs = {}
    G = cache.get(key)
    if G is not None and any(
        (k not in feats) or (tuple(feats[k].shape) != tuple(G.static["feats"][k].shape)) for k in G.feats_keys
    ):
        _log("cache key hit but feats shapes differ, capturing again")
        del cache[key]
        torch.cuda.synchronize()
        G = None
    if G is not None:
        st = G.static
        st["s_trunk"].copy_(nck["s_trunk"])
        st["s_inputs"].copy_(nck["s_inputs"])
        st["atom_mask"].copy_(atom_mask)
        for k, v in dc.items():
            if torch.is_tensor(v):
                st["dc"][k].copy_(v)
            elif isinstance(v, functools.partial) and "indexing_matrix" in v.keywords:
                st["dc"][k].keywords["indexing_matrix"].copy_(v.keywords["indexing_matrix"])
        for k in feats:
            if k in G.feats_keys:
                st["feats"][k].copy_(feats[k])
            else:
                st["feats"][k] = feats[k]
        STATS["cache_hits"] += 1
        G.last_used = time.time()
        return G
    if len(cache) >= _MAX_GRAPHS:
        old_key = min(cache, key=lambda k: cache[k].last_used)
        del cache[old_key]
        torch.cuda.synchronize()
        _clear_cublas_workspaces_now()
    G = _StepGraph(self, key)
    try:
        t0 = time.time()
        st = G.static
        st["x"] = x.clone()
        st["R"] = R.clone()
        st["tr"] = tr.clone()
        st["eps"] = eps.clone()
        st["atom_mask"] = atom_mask.clone()
        st["noisy"] = torch.empty_like(x)
        st["den"] = torch.empty_like(x)
        st["multiplicity"] = int(multiplicity)
        st["that"] = torch.zeros((), dtype=torch.float32, device=x.device)
        st["sqrt_nv"] = torch.zeros((), dtype=torch.float32, device=x.device)
        st["ns"] = torch.zeros((), dtype=torch.float32, device=x.device)
        st["sigma"] = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
        st["s_trunk"] = nck["s_trunk"].clone()
        st["s_inputs"] = nck["s_inputs"].clone()
        st["dc"] = {}
        for k, v in dc.items():
            if torch.is_tensor(v):
                st["dc"][k] = v.clone()
            elif isinstance(v, functools.partial) and "indexing_matrix" in v.keywords:
                st["dc"][k] = functools.partial(
                    v.func, *v.args, **{**v.keywords, "indexing_matrix": v.keywords["indexing_matrix"].clone()}
                )
            else:
                st["dc"][k] = v
        rec = _RecordingDict(feats)
        st["feats"] = rec
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        n_warm = 3 if STATS["captures"] == 0 else 1
        with torch.cuda.stream(s):
            for _ in range(n_warm):
                G.body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        # Clear cuBLAS workspaces so the first captured GEMM allocates its own from the graph pool.
        _clear_cublas_workspaces_now()
        torch.cuda.empty_cache()  # Release the warmup's cached blocks before capture.
        G.feats_keys = sorted(k for k in rec.accessed if k in feats and torch.is_tensor(feats[k]))
        st["feats"] = {k: (feats[k].clone() if k in G.feats_keys else feats[k]) for k in feats}
        g = torch.cuda.CUDAGraph()
        mem0 = torch.cuda.memory_reserved()
        with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
            G.body()
        torch.cuda.synchronize()
        G.graph = g
        G.capture_s = round(time.time() - t0, 3)
        G.pool_gb = round((torch.cuda.memory_reserved() - mem0) / 1e9, 3)
        G.last_used = time.time()
        STATS["captures"] += 1
        STATS["capture_s"].append(G.capture_s)
        STATS["capture_pool_gb"].append(G.pool_gb)
        _log(
            f"captured step graph #{STATS['captures']} in {G.capture_s}s (+{G.pool_gb} GB reserved; x "
            f"{tuple(x.shape)}; feats {G.feats_keys})"
        )
        cache[key] = G
        return G
    except Exception as e:
        if is_oom(e):
            raise
        torch.cuda.synchronize()  # The warmup may still be writing to buffers that are about to be freed.
        raise_if_from_a_signal(e)
        # Ending a failed capture raises a second error.
        first = e.__context__ if e.__context__ and "previous error" in str(e) else e
        cause = f"{type(first).__name__}: {first}".splitlines()[0]
        STATS["capture_error"] = traceback.format_exc()[-4000:] + cause
        print(
            f"[bg_graph_patch] CAPTURE FAILED, so the sampler runs without a CUDA graph: {cause}\n"
            + STATS["capture_error"],
            file=sys.stderr,
            flush=True,
        )
        return None


def sample_patched(
    self,
    atom_mask,
    num_sampling_steps=None,
    multiplicity=1,
    step_scale=None,
    noise_scale=None,
    inference_logging=False,
    **network_condition_kwargs,
):
    """Sample atom coordinates at inference.

    Replaces AtomDiffusion.sample (boltzgen's diffusion.py).
    """
    from boltzgen.model.modules.utils import center, compute_random_augmentation, default
    from boltzgen.model.loss.diffusion import weighted_rigid_align
    from boltzgen.model.modules import diffusion
    import numpy as np

    mode = STATS["mode"]
    applies = mode != "off" and not self.training and os.environ.get("BOLTZGEN_PIPELINE_STEP", "design") in _STEPS
    if not applies or self.noise_scale_function == "beta":
        if applies and "beta" not in STATS:
            STATS["beta"] = True
            print(file=sys.stderr)
            _log("WARNING: with noise_scale_function=beta, the sampler runs without a CUDA graph, which is slower.")
        STATS["stock_calls"] += 1
        return self._bg_stock_sample(
            atom_mask,
            num_sampling_steps=num_sampling_steps,
            multiplicity=multiplicity,
            step_scale=step_scale,
            noise_scale=noise_scale,
            inference_logging=inference_logging,
            **network_condition_kwargs,
        )
    t_s0 = time.time()
    rep0, cap0 = STATS["replays"], STATS["captures"]
    if self.training and self.step_scale_random is not None:
        step_scales = np.random.choice(self.step_scale_random) * torch.ones(
            num_sampling_steps, device=self.device, dtype=torch.float32
        )
    elif self.step_scale_function == "beta":
        step_scales = self.beta_step_scale_schedule(num_sampling_steps)
    else:
        step_scales = default(step_scale, self.step_scale) * torch.ones(
            num_sampling_steps, device=self.device, dtype=torch.float32
        )
    if self.noise_scale_function == "constant":
        noise_scales = default(noise_scale, self.noise_scale) * torch.ones(
            num_sampling_steps, device=self.device, dtype=torch.float32
        )
    elif self.noise_scale_function == "beta":
        noise_scales = self.beta_noise_scale_schedule(num_sampling_steps)
    else:
        raise ValueError(f"Invalid noise scale schedule: {self.noise_scale_function}")
    num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
    atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
    shape = (*atom_mask.shape, 3)
    if self.sampling_schedule == "af3":
        sigmas = self.sample_schedule_af3(num_sampling_steps)
    elif self.sampling_schedule == "dilated":
        sigmas = self.sample_schedule_dilated(num_sampling_steps)
    gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
    S = num_sampling_steps
    sig = sigmas.tolist()
    gam = gammas.tolist()
    t_hats = [sig[i] * (1 + gam[i + 1]) for i in range(S)]
    d_py = [t_hats[i] ** 2 - sig[i] ** 2 for i in range(S)]
    # Same arithmetic order as upstream, for bit-identical output.
    noise_var_all = noise_scales**2 * torch.tensor(d_py, dtype=torch.float32, device=self.device)
    sqrt_nvs = [sqrt(v) for v in noise_var_all.tolist()]
    init_sigma = sigmas[0]
    atom_coords = init_sigma * torch.randn(shape, device=self.device)
    feats = network_condition_kwargs["feats"]
    # Pre-draw loop random numbers in upstream's order, one chunk at a time. Nothing else may draw
    # from the CUDA generator in between.
    aug_dtype, aug_device = atom_coords.dtype, atom_coords.device

    def draw_chunk(i0):
        k = min(PREDRAW_CHUNK, S - i0)
        Rs, trs, epss = [], [], []
        for _ in range(k):
            if self.coordinate_augmentation_inference:
                R, tr = compute_random_augmentation(multiplicity, device=aug_device, dtype=aug_dtype)
                Rs.append(R)
                trs.append(tr)
            epss.append(torch.randn(shape, device=self.device))
        eps_c = torch.stack(epss)
        del epss
        if self.coordinate_augmentation_inference:
            R_c = torch.stack(Rs)
            tr_c = torch.stack(trs)
            del Rs, trs
        else:
            R_c = (
                torch.eye(3, device=self.device, dtype=aug_dtype)[None]
                .repeat(multiplicity, 1, 1)[None]
                .repeat(k, 1, 1, 1)
            )
            tr_c = torch.zeros((k, multiplicity, 1, 3), device=self.device, dtype=aug_dtype)
        STATS["predraw_chunks"] += 1
        return R_c, tr_c, eps_c

    torch.cuda.empty_cache()
    R_c, tr_c, eps_c = draw_chunk(0)
    schedule = range(S)
    if foreign(diffusion.optionally_tqdm):  # A user's own progress helper may read upstream's items.
        schedule = zip(sigmas[:-1], sigmas[1:], gammas[1:], step_scales, noise_scales)
    steps = diffusion.optionally_tqdm(enumerate(schedule), use_tqdm=inference_logging, desc="Denoising steps.")
    nck = network_condition_kwargs
    keep = lambda t: t.to(TRAJ_DEVICE)
    coords_traj = [keep(atom_coords)]
    x0_coords_traj = []

    def align_and_euler(noisy, den, i):
        """Apply the rigid alignment and Euler update (upstream's lines 601-615, verbatim)."""
        t_hat = t_hats[i]
        sigma_t = sig[i + 1]
        step_scale_i = step_scales[i]
        if self.alignment_reverse_diff:
            with torch.autocast("cuda", enabled=False):
                noisy = weighted_rigid_align(noisy.float(), den.float(), atom_mask.float(), atom_mask.float())
            noisy = noisy.to(den)
        denoised_over_sigma = (noisy - den) / t_hat
        return noisy + step_scale_i * (sigma_t - t_hat) * denoised_over_sigma

    use_graph = (mode == "graph") and STATS["capture_error"] is None
    G = None
    if use_graph:
        G = _get_step_graph(self, atom_coords, R_c[0], tr_c[0], eps_c[0], atom_mask, multiplicity, nck)
        use_graph = G is not None
    if use_graph:
        STATS["graph_calls"] += 1
        st = G.static
        # Upload the per-step scalars in one copy.
        sc = torch.tensor([[t_hats[i], sqrt_nvs[i]] for i in range(S)], dtype=torch.float32, device=self.device)
        for n, (i, _) in enumerate(steps):
            j = n % PREDRAW_CHUNK
            if j == 0 and n:
                R_c, tr_c, eps_c = draw_chunk(n)
            st["x"].copy_(atom_coords)
            st["R"].copy_(R_c[j])
            st["tr"].copy_(tr_c[j])
            st["eps"].copy_(eps_c[j])
            st["that"].copy_(sc[i, 0])
            st["sqrt_nv"].copy_(sc[i, 1])
            st["ns"].copy_(noise_scales[i])
            G.graph.replay()
            STATS["replays"] += 1
            den = st["den"].clone()
            atom_coords = align_and_euler(st["noisy"].clone(), den, i)
            coords_traj.append(keep(atom_coords))
            x0_coords_traj.append(keep(den))
    else:
        STATS["predraw_calls"] += 1
        for n, (i, _) in enumerate(steps):
            j = n % PREDRAW_CHUNK
            if j == 0 and n:
                R_c, tr_c, eps_c = draw_chunk(n)
            t_hat = t_hats[i]
            atom_coords = center(atom_coords, atom_mask)
            if self.coordinate_augmentation_inference:
                atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R_c[j]) + tr_c[j]
            eps = noise_scales[i] * sqrt_nvs[i] * eps_c[j]
            atom_coords_noisy = atom_coords + eps
            with torch.no_grad():
                atom_coords_denoised, _net_out = self.preconditioned_network_forward(
                    atom_coords_noisy,
                    t_hat,
                    training=False,
                    network_condition_kwargs=dict(multiplicity=multiplicity, **nck),
                )
            atom_coords = align_and_euler(atom_coords_noisy, atom_coords_denoised, i)
            coords_traj.append(keep(atom_coords))
            x0_coords_traj.append(keep(atom_coords_denoised))
    coords_traj.append(keep(atom_coords))
    STATS["sampler_s"].append(round(time.time() - t_s0, 4))
    STATS["last"] = {
        "sampler_mode": "graph" if use_graph else "predraw",
        "steps": S,
        "multiplicity": multiplicity,
        "n_atoms": int(shape[1]),
        "n_replay": STATS["replays"] - rep0,
        "n_capture": STATS["captures"] - cap0,
        "sampler_loop_s": STATS["sampler_s"][-1],
        "captures_total": STATS["captures"],
        "cache_hits": STATS["cache_hits"],
        "predraw_chunk": PREDRAW_CHUNK,
        "traj_device": TRAJ_DEVICE,
    }
    return dict(sample_atom_coords=atom_coords, coords_traj=coords_traj, x0_coords_traj=x0_coords_traj)


sample_patched._bg_patched = True
_APPLIED = {"done": False, "clear_ws_orig": None, "pool": None}


def _forward_once_more(inner):
    """Wrap Boltz.forward to retry an OOM pass without CUDA graphs, from the same RNG state."""

    @functools.wraps(inner)
    def forward(self, *args, **kwargs):
        sampler = getattr(self, "structure_module", None)
        if (
            sampler is None
            or self.training
            or self.device.type != "cuda"
            or os.environ.get("BOLTZGEN_PIPELINE_STEP", "design") not in _STEPS
        ):
            return inner(self, *args, **kwargs)
        on_cpu, on_gpu, mode = torch.get_rng_state(), torch.cuda.get_rng_state(self.device), STATS["mode"]
        try:
            return inner(self, *args, **kwargs)
        except RuntimeError as e:
            if not is_oom(e):
                raise
            _log(
                "WARNING: GPU memory exhausted during a design batch. Freeing cached CUDA graphs and "
                "retrying the batch without them."
            )
        forget(sampler)
        gc.collect()
        torch.cuda.empty_cache()
        torch.set_rng_state(on_cpu)
        torch.cuda.set_rng_state(on_gpu, self.device)
        STATS["mode"] = "predraw"
        try:
            return inner(self, *args, **kwargs)
        finally:
            STATS["mode"] = mode

    return forward


def _guard_cublas_workspaces(enable):
    """Make torch's cuBLAS workspace clearing a no-op while graphs are live.

    pytorch_lightning clears the workspaces after each predict, and captured GEMMs point into them.
    """
    C = torch._C
    if enable and _APPLIED["clear_ws_orig"] is None and hasattr(C, "_cuda_clearCublasWorkspaces"):
        _APPLIED["clear_ws_orig"] = C._cuda_clearCublasWorkspaces
        C._cuda_clearCublasWorkspaces = lambda: None
    elif not enable and _APPLIED["clear_ws_orig"] is not None:
        C._cuda_clearCublasWorkspaces = _APPLIED["clear_ws_orig"]
        _APPLIED["clear_ws_orig"] = None


def release(model=None):
    """Free the model's captured graphs and restore torch's cuBLAS workspace clearing."""
    n = 0
    from boltzgen.model.modules.diffusion import AtomDiffusion

    objs = [model.structure_module] if model is not None and hasattr(model, "structure_module") else []
    for sm in objs:
        cache = getattr(sm, "_bg_graphs", None)
        if cache:
            n += len(cache)
            cache.clear()
    torch.cuda.synchronize()
    _guard_cublas_workspaces(False)
    _clear_cublas_workspaces_now()
    torch.cuda.empty_cache()
    _log(f"released {n} graph(s)")
    return n


def apply(mode=None):
    from boltzgen.model.modules.diffusion import AtomDiffusion

    if mode is None:
        mode = os.environ.get("BG_GRAPH", "off")
    mode = {"1": "graph", "graph": "graph", "predraw": "predraw", "0": "off", "off": "off"}.get(
        str(mode).lower(), "off"
    )
    STATS["mode"] = mode
    if mode != "off" and not getattr(AtomDiffusion.sample, "_bg_patched", False):
        AtomDiffusion._bg_stock_sample = AtomDiffusion.sample
        AtomDiffusion.sample = sample_patched
        from boltzgen.model.models.boltz import Boltz

        Boltz.forward = _forward_once_more(Boltz.forward)
        _APPLIED["done"] = True
    elif mode != "off" and not hasattr(AtomDiffusion, "_bg_stock_sample"):
        raise RuntimeError("bg_graph_patch: AtomDiffusion.sample is patched but the original function was not saved")
    if mode == "graph":
        _guard_cublas_workspaces(True)
    _log(f"mode={mode}")
    return mode
