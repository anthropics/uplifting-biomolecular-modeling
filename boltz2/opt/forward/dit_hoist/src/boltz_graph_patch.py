"""CUDA-graph capture of the Boltz-2 diffusion sampling step, for inference.

Replaces `AtomDiffusion.sample` (boltz/model/modules/diffusionv2.py) with `sample_graphed`, which
pre-draws all random tensors in upstream's order and, in `graph` mode, replays one captured denoiser
step for steps 1 onward.

The capture error mode defaults to `thread_local` because the DataLoader pin-memory thread may use CUDA.
"""

from __future__ import annotations

import functools
import os
import sys
import time
import traceback
from math import sqrt

import torch
from opt_core.oom import is_oom

STATS = {
    "mode": "off",
    "captures": 0,
    "capture_s": [],
    "capture_pool_gb": [],
    "replays": 0,
    "predraw_calls": 0,
    "graph_calls": 0,
    "stock_calls": 0,
    "capture_error": None,
    "sampler_s": [],
    "releases": 0,
    "headroom_gated": 0,
    "last": {},
}
_DEBUG = os.environ.get("BOLTZ_GRAPH_DEBUG", "0") == "1"
RELEASE_MIN_TOKENS = int(os.environ.get("BOLTZ_GRAPH_RELEASE_MIN_TOKENS", "1024") or 0)


HEADROOM_MARGIN_FRAC = float(os.environ.get("BOLTZ_GRAPH_HEADROOM_MARGIN", "0.12"))
GIB = float(2**30)


def step_transient_bytes(nck, multiplicity, heads=16) -> int:
    """Estimate a denoiser step's peak temporary memory as three fp32 attention matrices."""
    s_trunk = nck["s_trunk"]
    b, n = int(s_trunk.shape[0]), int(s_trunk.shape[1])
    return 3 * b * int(multiplicity) * int(heads) * n * n * 4


def projected_static_bytes(nck, multiplicity, n_atoms) -> int:
    dc = nck["diffusion_conditioning"]
    b = int(nck["s_trunk"].shape[0])
    n = sum(int(v.numel()) * int(v.element_size()) for v in (nck["s_trunk"], nck["s_inputs"]))
    n += sum(int(v.numel()) * int(v.element_size()) for v in dc.values() if torch.is_tensor(v))
    return n + 5 * b * int(multiplicity) * int(n_atoms) * 3 * 4


def headroom(projected_bytes, transient_bytes) -> dict:
    """Decide whether the sampler's extra memory fits in currently free GPU memory."""
    free_b, total_b = torch.cuda.mem_get_info()
    reusable = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
    free = int(free_b) + reusable
    margin = HEADROOM_MARGIN_FRAC * float(total_b)
    need = float(projected_bytes) + 2.0 * float(transient_bytes) + margin
    r = lambda x: round(float(x) / GIB, 2)  # noqa: E731
    return {
        "gated": need > free,
        "projected_gib": r(projected_bytes),
        "transient_gib": r(transient_bytes),
        "margin_gib": r(margin),
        "need_gib": r(need),
        "free_gib": r(free),
        "total_gib": r(total_b),
    }


def note_headroom_gated(gate: dict, n_tokens, multiplicity, steps=None) -> None:
    STATS["headroom_gated"] += 1
    STATS["stock_calls"] += 1
    STATS["last"] = {
        "sampler_mode": "eager_headroom",
        "steps": steps,
        "multiplicity": multiplicity,
        "n_tokens": int(n_tokens),
        "n_replay": 0,
        "n_capture": 0,
        "captures_total": STATS["captures"],
        "capture_s_last": None,
        "capture_pool_gb_last": None,
        "release_min_tokens": RELEASE_MIN_TOKENS,
        "released": False,
        "headroom_gated": True,
        **{k: gate.get(k) for k in ("projected_gib", "transient_gib", "margin_gib", "need_gib", "free_gib")},
    }
    _log(
        "Not enough GPU memory: need %.1f GiB (optimizations %.1f + temporaries 2x%.1f + margin %.1f), %.1f GiB "
        "free. Using the original sampler for this prediction."
        % (
            gate.get("need_gib") or 0,
            gate.get("projected_gib") or 0,
            gate.get("transient_gib") or 0,
            gate.get("margin_gib") or 0,
            gate.get("free_gib") or 0,
        )
    )


def release_due(n_tokens) -> bool:
    return RELEASE_MIN_TOKENS > 0 and int(n_tokens) >= RELEASE_MIN_TOKENS


def release_step_graph(diff) -> bool:
    """Free `diff`'s captured step graph and memory pool, and return whether one existed.

    Also clears cuBLAS workspaces, since they may point into the freed pool.
    """
    G = getattr(diff, "_step_graph", None)
    if G is None:
        return False
    diff._step_graph = None
    del G
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        _clear_cublas_workspaces_now()
        torch.cuda.empty_cache()
    STATS["releases"] += 1
    _log("released the step graph (input at or above BOLTZ_GRAPH_RELEASE_MIN_TOKENS=%d)" % RELEASE_MIN_TOKENS)
    return True


def _log(*a):
    if _DEBUG:
        print("[boltz_graph_patch]", *a, file=sys.stderr, flush=True)


class _RecordingDict(dict):
    """Dict that records which keys the network reads."""

    def __init__(self, d):
        super().__init__(d)
        self.accessed = set()

    def __getitem__(self, k):
        self.accessed.add(k)
        return super().__getitem__(k)

    def get(self, k, default=None):
        self.accessed.add(k)
        return super().get(k, default)


def _sig(t):
    return (tuple(t.shape), str(t.dtype), t.device.index, tuple(t.stride()))


def _stock_precond_forward(self, noised_atom_coords, sigma, network_condition_kwargs):
    """Run AtomDiffusion.preconditioned_network_forward with `sigma` as a [batch] tensor.

    Apart from `sigma`, every other line is upstream's code.
    """
    from einops import rearrange

    padded_sigma = rearrange(sigma, "b -> b 1 1")
    r_update = self.score_model(
        r_noisy=self.c_in(padded_sigma) * noised_atom_coords, times=self.c_noise(sigma), **network_condition_kwargs
    )
    return self.c_skip(padded_sigma) * noised_atom_coords + self.c_out(padded_sigma) * r_update


class _StepGraph:
    """Static buffers and the captured CUDA graph of one denoiser step."""

    def __init__(self, diff, key):
        self.diff = diff
        self.key = key
        self.graph = None
        self.static = {}
        self.feats_keys = None
        self.capture_s = None
        self.pool_gb = None

    def cond_kwargs(self):
        S = self.static
        return dict(s_trunk=S["s_trunk"], s_inputs=S["s_inputs"], feats=S["feats"], diffusion_conditioning=S["dc"])

    def body(self):
        """Run one denoiser step on the static buffers.

        Follows lines 351-396 of AtomDiffusion.sample.
        """
        S = self.static
        x, den_prev, R, tr, eps, that = S["x"], S["den_prev"], S["R"], S["tr"], S["eps"], S["that"]
        atom_coords = x - x.mean(dim=-2, keepdims=True)
        atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R) + tr
        atom_coords_denoised = den_prev - den_prev.mean(dim=-2, keepdims=True)
        atom_coords_denoised = torch.einsum("bmd,bds->bms", atom_coords_denoised, R) + tr
        S["den_aug"].copy_(atom_coords_denoised)
        if S["sgu"] is not None:
            S["sgu"].copy_(torch.einsum("bmd,bds->bms", S["sgu"], R))
        atom_coords_noisy = atom_coords + S["sqrt_nv"] * eps
        atom_coords_denoised = torch.zeros_like(atom_coords_noisy)
        for ids in S["chunks"]:
            sigma = S["sigma_%d" % ids.numel()]
            sigma.copy_(that.expand(ids.numel()))
            chunk = self.diff._graph_precond_forward(
                atom_coords_noisy[ids], sigma, dict(multiplicity=ids.numel(), **self.cond_kwargs())
            )
            atom_coords_denoised[ids] = chunk
        S["noisy"].copy_(atom_coords_noisy)
        S["den"].copy_(atom_coords_denoised)


def _get_step_graph(self, x, den_prev, R, tr, eps, chunks, nck, sgu=None):
    """Return a step graph for these inputs, capturing if needed, or None on a non-OOM failure."""
    dc = nck["diffusion_conditioning"]
    feats = nck["feats"]
    param_key = hash(tuple(p.data_ptr() for p in self.score_model.parameters()))
    key = (
        _sig(x), _sig(den_prev), _sig(R), _sig(tr), _sig(eps), tuple(int(c.numel()) for c in chunks),
        _sig(nck["s_trunk"]), (sgu is not None), _sig(nck["s_inputs"]),
        tuple((k, _sig(v)) for k, v in sorted(dc.items()) if torch.is_tensor(v)), param_key,
        torch.is_autocast_enabled(), torch.get_float32_matmul_precision(),
    )
    G = getattr(self, "_step_graph", None)
    if G is not None and G.key == key:
        st = G.static
        st["s_trunk"].copy_(nck["s_trunk"])
        st["s_inputs"].copy_(nck["s_inputs"])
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
        return G
    if G is not None:
        _log("CUDA graph cache miss, recapturing")
        self._step_graph = None
        del G
        torch.cuda.synchronize()
        _clear_cublas_workspaces_now()  # Drop workspace entries that point into the deleted graph's pool.
    G = _StepGraph(self, key)
    try:
        t0 = time.time()
        st = G.static
        st["x"] = x.clone()
        st["den_prev"] = den_prev.clone()
        st["den_aug"] = torch.empty_like(den_prev)
        st["noisy"] = torch.empty_like(x)
        st["den"] = torch.empty_like(x)
        st["R"] = R.clone()
        st["tr"] = tr.clone()
        st["eps"] = eps.clone()
        st["sgu"] = sgu.clone() if sgu is not None else None
        st["that"] = torch.zeros((), dtype=torch.float32, device=x.device)
        st["sqrt_nv"] = torch.zeros((), dtype=torch.float32, device=x.device)
        st["chunks"] = [c.clone() for c in chunks]
        for c in chunks:
            st["sigma_%d" % c.numel()] = torch.empty((c.numel(),), dtype=torch.float32, device=x.device)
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
        mode_env = os.environ.get("BOLTZ_GRAPH_CAPTURE_MODE", "thread_local")
        # Warm up on a side stream before capture, as in the torch.cuda.graphs docs.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                G.body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        # Clear cuBLAS workspaces so the capture allocates one in the graph's private pool.
        # Otherwise Lightning's teardown could free a workspace the graph still uses.
        if os.environ.get("BOLTZ_GRAPH_WS_IN_POOL", "1") == "1":
            _clear_cublas_workspaces_now()
        G.feats_keys = sorted(k for k in rec.accessed if k in feats and torch.is_tensor(feats[k]))
        # Keep every feats key, not just those read, so `key in feats` checks behave as upstream.
        st["feats"] = {k: (feats[k].clone() if k in G.feats_keys else feats[k]) for k in feats}
        g = torch.cuda.CUDAGraph()
        mem0 = torch.cuda.memory_reserved()
        with torch.cuda.graph(g, stream=s, capture_error_mode=mode_env):
            G.body()
        torch.cuda.synchronize()
        G.graph = g
        G.capture_s = round(time.time() - t0, 3)
        G.pool_gb = round((torch.cuda.memory_reserved() - mem0) / 1e9, 3)
        STATS["captures"] += 1
        STATS["capture_s"].append(G.capture_s)
        STATS["capture_pool_gb"].append(G.pool_gb)
        _log(f"captured step graph in {G.capture_s}s, reserved +{G.pool_gb} GB, feats keys {G.feats_keys}")
        self._step_graph = G
        return G
    except Exception as e:
        if is_oom(e): raise
        STATS["capture_error"] = traceback.format_exc()[-4000:]
        print(
            "[boltz_graph_patch] CAPTURE FAILED, using predraw mode for the rest of the process:\n"
            + STATS["capture_error"],
            file=sys.stderr,
            flush=True,
        )
        self._step_graph = None
        torch.cuda.synchronize()
        return None


def sample_graphed(
    self,
    atom_mask,
    num_sampling_steps=None,
    multiplicity=1,
    max_parallel_samples=None,
    steering_args=None,
    **network_condition_kwargs,
):
    """Sample with an optional CUDA-graph denoiser step, using upstream's sampler for unsupported settings."""
    from boltz.model.loss.diffusionv2 import weighted_rigid_align
    from boltz.model.modules.utils import compute_random_augmentation, default

    mode = STATS["mode"]
    if (
        mode == "off"
        or self.training
        or steering_args is None
        or steering_args["fk_steering"]
        or steering_args["physical_guidance_update"]
    ):
        STATS["stock_calls"] += 1
        return self._stock_sample(
            atom_mask,
            num_sampling_steps=num_sampling_steps,
            multiplicity=multiplicity,
            max_parallel_samples=max_parallel_samples,
            steering_args=steering_args,
            **network_condition_kwargs,
        )
    t_s0 = time.time()
    rep0, cap0 = STATS["replays"], STATS["captures"]
    from boltz.model.potentials.potentials import get_potentials

    guided = bool(steering_args["contact_guidance_update"])
    # Follows line 309 of AtomDiffusion.sample.
    potentials = get_potentials(steering_args, boltz2=True) if guided else None
    if max_parallel_samples is None:
        max_parallel_samples = multiplicity
    num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
    atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
    shape = (*atom_mask.shape, 3)
    device = self.device

    sigmas = self.sample_schedule(num_sampling_steps)
    gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
    sig = sigmas.tolist()
    gam = gammas.tolist()
    step_scale = self.step_scale
    S = num_sampling_steps
    coefs = []
    for i in range(S):
        sigma_tm, sigma_t, gamma = sig[i], sig[i + 1], gam[i + 1]
        t_hat = sigma_tm * (1 + gamma)
        noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
        coefs.append((t_hat, sqrt(noise_var), step_scale * (sigma_t - t_hat), sigma_t))

    # Initial noise, as in upstream lines 344-345.
    init_sigma = sigmas[0]
    atom_coords = init_sigma * torch.randn(shape, device=device)

    # Pre-draw all random tensors in upstream's order so the RNG state matches.
    Rs, trs, epss = [], [], []
    for _ in range(S):
        R, tr = compute_random_augmentation(multiplicity, device=atom_coords.device, dtype=atom_coords.dtype)
        Rs.append(R)
        trs.append(tr)
        epss.append(torch.randn(shape, device=device))
    R_all = torch.stack(Rs)
    tr_all = torch.stack(trs)
    eps_all = torch.stack(epss)
    del Rs, trs, epss

    # Guidance accumulator, as in upstream lines 317-325.
    scaled_guidance_update = (
        torch.zeros((multiplicity, *atom_mask.shape[1:], 3), dtype=torch.float32, device=device) if guided else None
    )

    sample_ids = torch.arange(multiplicity).to(device)
    chunks = list(sample_ids.chunk(multiplicity % max_parallel_samples + 1))

    def guidance(atom_coords_denoised, step_idx, sigma_t, t_hat):
        """Apply guidance potentials in place and return the scaled guidance update.

        Follows upstream lines 443-473 verbatim.
        """
        steering_t = 1.0 - (step_idx / num_sampling_steps)
        if guided and step_idx < num_sampling_steps - 1:
            guidance_update = torch.zeros_like(atom_coords_denoised)
            for guidance_step in range(steering_args["num_gd_steps"]):
                energy_gradient = torch.zeros_like(atom_coords_denoised)
                for potential in potentials:
                    parameters = potential.compute_parameters(steering_t)
                    if parameters["guidance_weight"] > 0 and (guidance_step) % parameters["guidance_interval"] == 0:
                        energy_gradient += parameters["guidance_weight"] * potential.compute_gradient(
                            atom_coords_denoised + guidance_update, network_condition_kwargs["feats"], parameters
                        )
                guidance_update -= energy_gradient
            atom_coords_denoised += guidance_update
            return guidance_update * -1 * self.step_scale * (sigma_t - t_hat) / t_hat
        return None

    def network(noisy, t_hat):
        den = torch.zeros_like(noisy)
        for ids in chunks:
            sigma = torch.full((ids.numel(),), t_hat, device=device)
            den[ids] = self._graph_precond_forward(
                noisy[ids], sigma, dict(multiplicity=ids.numel(), **network_condition_kwargs)
            )
        return den

    def align(noisy, den):
        if self.alignment_reverse_diff:  # As in upstream lines 512-521.
            with torch.autocast("cuda", enabled=False):
                noisy = weighted_rigid_align(noisy.float(), den.float(), atom_mask.float(), atom_mask.float())
            noisy = noisy.to(den)
        return noisy

    def euler(noisy, den, i):
        # Euler update, the literal expression from upstream lines 523-528. Keep Python-float
        # scalars here, as upstream does.
        t_hat, _, coef, _ = coefs[i]
        denoised_over_sigma = (noisy - den) / t_hat
        return noisy + coef * denoised_over_sigma

    # Step 0 runs eagerly because there are no previous denoised coordinates to augment.
    t_hat, sqrt_nv, _, sigma_t = coefs[0]
    atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
    atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R_all[0]) + tr_all[0]
    if guided:
        scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, R_all[0])
    atom_coords_noisy = atom_coords + sqrt_nv * eps_all[0]
    atom_coords_denoised = network(atom_coords_noisy, t_hat)
    sgu = guidance(atom_coords_denoised, 0, sigma_t, t_hat)
    if guided:
        scaled_guidance_update = sgu
    atom_coords_noisy = align(atom_coords_noisy, atom_coords_denoised)
    atom_coords = euler(atom_coords_noisy, atom_coords_denoised, 0)

    use_graph = (mode == "graph") and STATS["capture_error"] is None
    G = None
    if use_graph and S > 1:
        G = self._get_step_graph(
            atom_coords, atom_coords_denoised, R_all[1], tr_all[1], eps_all[1], chunks, network_condition_kwargs,
            scaled_guidance_update,
        )
        use_graph = G is not None
    if use_graph:
        STATS["graph_calls"] += 1
        st = G.static
        sc_host = torch.tensor([[c[0], c[1]] for c in coefs], dtype=torch.float32)
        sc_dev = sc_host.to(device)
        st["x"].copy_(atom_coords)
        st["den_prev"].copy_(atom_coords_denoised)
        if guided:
            st["sgu"].copy_(scaled_guidance_update)
        for i in range(1, S):
            st["R"].copy_(R_all[i])
            st["tr"].copy_(tr_all[i])
            st["eps"].copy_(eps_all[i])
            st["that"].copy_(sc_dev[i, 0])
            st["sqrt_nv"].copy_(sc_dev[i, 1])
            G.graph.replay()
            STATS["replays"] += 1
            # Guidance runs eagerly because its operations change from step to step.
            sgu = guidance(st["den"], i, coefs[i][3], coefs[i][0])
            if guided and sgu is not None:
                st["sgu"].copy_(sgu)
            noisy = align(st["noisy"], st["den"])
            atom_coords = euler(noisy, st["den"], i)
            if i + 1 < S:
                st["x"].copy_(atom_coords)
                st["den_prev"].copy_(st["den"])
    else:
        STATS["predraw_calls"] += 1
        for i in range(1, S):
            t_hat, sqrt_nv, _, sigma_t = coefs[i]
            R, tr = R_all[i], tr_all[i]
            atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
            atom_coords = torch.einsum("bmd,bds->bms", atom_coords, R) + tr
            atom_coords_denoised -= atom_coords_denoised.mean(dim=-2, keepdims=True)
            atom_coords_denoised = torch.einsum("bmd,bds->bms", atom_coords_denoised, R) + tr
            if guided:
                scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, R)
            atom_coords_noisy = atom_coords + sqrt_nv * eps_all[i]
            atom_coords_denoised = network(atom_coords_noisy, t_hat)
            sgu = guidance(atom_coords_denoised, i, sigma_t, t_hat)
            if guided and sgu is not None:
                scaled_guidance_update = sgu
            atom_coords_noisy = align(atom_coords_noisy, atom_coords_denoised)
            atom_coords = euler(atom_coords_noisy, atom_coords_denoised, i)
    STATS["sampler_s"].append(round(time.time() - t_s0, 4))
    n_tokens = int(network_condition_kwargs["s_trunk"].shape[1])
    released = release_step_graph(self) if release_due(n_tokens) else False
    STATS["last"] = {"sampler_mode": "graph" if use_graph else "predraw", "steps": S, "multiplicity": multiplicity, "n_atoms": int(shape[1]),
                     "n_tokens": n_tokens, "n_replay": STATS["replays"] - rep0, "n_capture": STATS["captures"] - cap0, "guided": guided,
                     "sampler_loop_s": STATS["sampler_s"][-1], "captures_total": STATS["captures"], "capture_s_last": (STATS["capture_s"] or [None])[-1],
                     "capture_pool_gb_last": (STATS["capture_pool_gb"] or [None])[-1], "release_min_tokens": RELEASE_MIN_TOKENS, "released": released,
                     "headroom_gated": False}
    return dict(sample_atom_coords=atom_coords, diff_token_repr=None)


_APPLIED = {"done": False, "clear_ws_orig": None}
sample_graphed._bgp_patched = True


def _clear_cublas_workspaces_now():
    """Clear cuBLAS workspaces, even while torch's clear function is patched to a no-op."""
    f = _APPLIED["clear_ws_orig"] or getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if f is not None:
        f()


def _guard_cublas_workspaces(enable):
    """Make torch's cuBLAS workspace clearing a no-op if `enable`, else restore it.

    Captured GEMMs keep their workspace pointer, and Lightning clears workspaces after each
    `trainer.predict` call.
    """
    C = torch._C
    if enable and _APPLIED["clear_ws_orig"] is None and hasattr(C, "_cuda_clearCublasWorkspaces"):
        _APPLIED["clear_ws_orig"] = C._cuda_clearCublasWorkspaces
        C._cuda_clearCublasWorkspaces = lambda: None
    elif not enable and _APPLIED["clear_ws_orig"] is not None:
        C._cuda_clearCublasWorkspaces = _APPLIED["clear_ws_orig"]
        _APPLIED["clear_ws_orig"] = None


def apply(mode=None):
    from boltz.model.modules.diffusionv2 import AtomDiffusion

    if mode is None:
        mode = os.environ.get("BOLTZ_GRAPH_DIFFUSION", "0")
    mode = {"1": "graph", "graph": "graph", "predraw": "predraw", "0": "off", "off": "off", "": "off"}[
        str(mode).lower()
    ]
    if not getattr(AtomDiffusion.sample, "_bgp_patched", False):
        AtomDiffusion._stock_sample = AtomDiffusion.sample
    AtomDiffusion.sample = sample_graphed
    AtomDiffusion._graph_precond_forward = _stock_precond_forward
    AtomDiffusion._get_step_graph = _get_step_graph
    _APPLIED["done"] = True
    STATS["mode"] = mode
    _guard_cublas_workspaces(mode == "graph" and os.environ.get("BOLTZ_GRAPH_KEEP_CUBLAS_WS", "1") == "1")
    _log("mode =", mode, "| cuBLAS workspace clearing disabled:", _APPLIED["clear_ws_orig"] is not None)
    return mode


if os.environ.get("BOLTZ_GRAPH_DIFFUSION", "0") not in ("0", "off", ""):
    try:
        apply()
    except Exception as e:
        print("[boltz_graph_patch] not applied:", e, file=sys.stderr)
