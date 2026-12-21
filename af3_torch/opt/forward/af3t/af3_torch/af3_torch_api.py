"""Entry points for the PyTorch AlphaFold3 port (xfold @22bdeed + OF3-layout patches).

Weights are the sokrypton/alphafold3 OF3-ported haiku records. Do not use DeepMind's af3.bin.zst
layout with this port.

Run model calls inside `inference()`, which enables inference mode and bf16 autocast.

    import sys; sys.path += ["<af3t>/af3_torch", "<af3t>/kernels", "<af3t>/kernels/third_party"]
    import af3_torch_api as A
"""

import os, sys, contextlib, importlib.util, warnings
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "kernels"), os.path.join(HERE, "..", "kernels", "third_party")):
    if p not in sys.path:
        sys.path.insert(0, p)
from xfold import of3

of3.OF3 = True  # Select the OF3 weight layout before constructing the model.
from xfold.alphafold3 import AlphaFold3
from xfold import params as xparams, feat_batch
from xfold.nn import diffusion_head as dh
from xfold.nn.utils import mask_mean

LEVER_SETS = {
    "eager": (),  # No optimizations: fp32 weights under bf16 autocast.
    # Outputs may differ slightly from `eager`, and each new token count triggers a slow compile.
    "fastest": ("bf16w", "trimul", "triattn", "transition", "apb", "resid_fold", "attn_epi", "tmpl_trimul", "pwa_lnl", "opm", "pwa_msa", "stepgraph", "compile", "sbatch", "atom_window", "token_agg", "atom_rows", "prologue", "glu_proj", "trimul_exact"),
}
_KERNEL_LEVERS = ("trimul", "triattn", "transition", "apb", "resid_fold", "attn_epi", "tmpl_trimul", "pwa_lnl", "glu_proj", "pwa_msa", "trimul_exact")
_MSA_LEVERS = ("opm",)
_ANY_GPU_LEVERS = {"bf16w", "hoist", "sbatch", "prologue", "compile"}  # The others run only on the current GPU.
SAMPLE_BATCH_ALL = 1 << 16


# Dot precision, one of opt_core.kernels.atom_window.PRECISIONS. tf32rn is numerically comparable to cuBLAS TF32.
ATOM_WINDOW_PRECISION = "tf32rn"
# ln_qkvg tile per compute capability, sized to fit shared memory.
ATOM_WINDOW_CELLS = {(9, 0): {}, (8, 0): {"BLOCK_R": 32}}


def _atom_window_warmup(AW, C, H, has_bias, precision, ln_kw, device="cuda"):
    """Compile the opt_core library's two window kernels on dummy inputs.

    This is the library's warmup at its default tile, restated to use this GPU's tile instead.
    """
    S, A_ = 1, 64
    g = torch.Generator(device=device).manual_seed(0)
    a = torch.randn((S, A_, C), device=device, generator=g)
    cond = [torch.rand((A_, C), device=device, generator=g) for _ in range(5)]
    lin = [torch.nn.Linear(C, C, bias=b).to(device) for b in has_bias[:4]]
    qkvg = AW.ln_qkvg(a, cond[0], cond[1], cond[2], cond[3], *lin, 1e-5, 1.0, precision=precision, **ln_kw)
    NB = A_ // 32
    bias = torch.zeros((NB, H, 32, 128), device=device)
    ks = torch.zeros((NB,), dtype=torch.int32, device=device)
    n_real = torch.full((1,), A_, dtype=torch.int32, device=device)
    wo = torch.nn.Linear(C, C, bias=has_bias[4]).to(device)
    AW.window_attn(
        qkvg, a, bias, ks, n_real, torch.ones((1, A_), device=device), cond[4], wo.weight, wo.bias, H, 32, 128, 1e9,
        precision=precision,
    )
    torch.cuda.synchronize()


def enable_atom_window(model) -> str:
    """Use the window kernels for atom-transformer attention.

    Return "on", or why it was not enabled.
    """
    from xfold.nn import diffusion_transformer as DT

    dh = model.diffusion_head
    if not getattr(dh, "use_hoist", False):
        return "needs_hoist"
    try:
        import atom_window as AW
    except Exception as e:  # noqa: BLE001
        return "kernel_import:%s" % type(e).__name__
    tf = dh.atom_cross_att_encoder.atom_transformer_encoder
    C = int(tf.c_query)
    H = int(tf.num_head)
    ca = tf.cross_attention[0]
    has_bias = tuple(
        l.bias is not None
        for l in (ca.q_projection, ca.k_projection, ca.v_projection, ca.gating_query, ca.adaptive_zero_init.transition2)
    )
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None
    ln_kw = dict(ATOM_WINDOW_CELLS.get(cc, ATOM_WINDOW_CELLS[(8, 0)] if cc is not None and cc[0] == 8 else {}))
    try:
        if cc is not None:
            with torch.no_grad():
                _atom_window_warmup(AW, C, H, has_bias, ATOM_WINDOW_PRECISION, ln_kw)
    except Exception as e:  # noqa: BLE001
        return "warmup:%s:%s" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else "")
    DT.DiffusionCrossAttTransformer.WINDOW_KERNEL = AW
    DT.DiffusionCrossAttTransformer.WINDOW_PRECISION = ATOM_WINDOW_PRECISION
    DT.DiffusionCrossAttTransformer.WINDOW_LN_KW = ln_kw
    DT.DiffusionCrossAttTransformer.WINDOW_COUNTS["cell"] = "cc%s:%s" % (
        "%d.%d" % cc if cc else "-",
        ",".join("%s=%s" % kv for kv in sorted(ln_kw.items())) or "default",
    )
    dh.use_atom_window = True
    return "on"


def enable_token_agg(model) -> str:
    from xfold.nn import atom_cross_attention as ACA

    try:
        import af3t_token_agg as TA
    except Exception as e:  # noqa: BLE001
        return "kernel_import:%s" % type(e).__name__
    enc = model.diffusion_head.atom_cross_att_encoder
    try:
        if torch.cuda.is_available():
            with torch.no_grad():
                TA.warmup(int(enc.project_atom_features_for_aggr.out_features))
    except Exception as e:  # noqa: BLE001
        return "warmup:%s:%s" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else "")
    ACA.AtomCrossAttEncoder.TOKEN_AGG = TA
    return "on"


def enable_atom_rows(model, levers) -> str:
    """Run atom-transformer blocks on unpadded query rows only.

    Needs `atom_window`. Return "on", or why it was not enabled.
    """
    from xfold.nn import diffusion_transformer as DT

    if getattr(model, "_atom_window_state", None) != "on":
        return "needs_atom_window"
    dh = model.diffusion_head
    for tname, tr in (
        ("enc", dh.atom_cross_att_encoder.atom_transformer_encoder),
        ("dec", dh.atom_cross_att_decoder.atom_transformer_decoder),
    ):
        for i, blk in enumerate(tr.transition_block):
            base = getattr(blk, "_forward_eager", blk.forward)
            blk.forward_rows = (
                _guarded("%s.rows.%d" % (tname, i), base, torch.compile(base, dynamic=True))
                if "compile" in levers
                else base
            )
    DT.DiffusionCrossAttTransformer.WINDOW_ROWS_ONLY = True
    return "on"


def set_provider_tier(word):
    """Set the mode ("exact", "fast" or "big") used by kernel optimizations.

    Call before build_model. The default is "fast".
    """
    _find_kernels()
    import af3_kernels as K

    return K.set_tier(word)


def provider_tier():
    """Return the mode used by kernel optimizations."""
    _find_kernels()
    import af3_kernels as K

    return K.provider_tier() if hasattr(K, "provider_tier") else "fast"


_BUILT = set()  # The sets of optimizations that this process has built.


def _find_kernels():
    """Make opt_core's kernels importable, unless the command line already has."""
    if importlib.util.find_spec("flash_triattn") is None:
        sys.path += [os.path.realpath(os.path.join(HERE, p)) for p in ("../../dtk", "../../../../../common/opt_core")]
        from opt_core import kernels

        for name in "flash_triattn", "fpf_triatt_k2b", "fpf_triatt_epi", "dtk_kernels", "apb_attn", "atom_window":
            kernels.route(name)


def build_model(
    params_dir, levers="eager", num_recycles=None, num_samples=1, diffusion_steps=None, device="cuda", compile=False
):
    """Build the model, load OF3-layout params and enable optimizations.

    `levers` is a LEVER_SETS key or an iterable of optimization names.
    """
    levers = tuple(LEVER_SETS[levers]) if isinstance(levers, str) else tuple(levers)
    _BUILT.add(levers)
    if len(_BUILT) > 1:
        warnings.warn(
            "Optimizations patch xfold's classes, so models in one process can change each other's results. "
            "Build models with different optimizations in separate processes."
        )
        if "af3_kernels" in sys.modules:
            sys.modules["af3_kernels"].enable([])
        sys.modules["xfold.nn.atom_cross_attention"].AtomCrossAttEncoder.TOKEN_AGG = None
    if levers:
        _find_kernels()
    settings = dict(num_recycles=num_recycles, num_samples=num_samples, diffusion_steps=diffusion_steps)
    model = AlphaFold3(**{k: v for k, v in settings.items() if v is not None})
    info = xparams.import_jax_weights_(model, params_dir)
    model = model.to(device).eval()
    model._af3t_load_info = info
    if "bf16w" in levers:
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.data = mod.weight.data.to(torch.bfloat16)
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data.to(torch.bfloat16)
    model.diffusion_head.use_hoist = bool({"hoist", "stepgraph"} & set(levers))
    model.diffusion_head.use_step_graph = "stepgraph" in levers
    if "stepgraph" in levers and torch.cuda.get_allocator_backend() != "native":
        model.diffusion_head.use_step_graph, model.diffusion_head.graph_failures = (
            False,
            ["its CUDA graph needs PyTorch's default allocator, not backend:cudaMallocAsync"],
        )
    model.sample_batch = SAMPLE_BATCH_ALL if "sbatch" in levers else 0
    model._atom_window_state = enable_atom_window(model) if "atom_window" in levers else None
    model._token_agg_state = enable_token_agg(model) if "token_agg" in levers else None
    model._atom_rows_state = enable_atom_rows(model, levers) if "atom_rows" in levers else None
    model.batched_prologue = "prologue" in levers and bool(getattr(model, "sample_batch", 0))
    model._prologue_state = ("on" if model.batched_prologue else "needs_sbatch") if "prologue" in levers else None
    model._sbatch_counts = (
        {"batched_calls": 0, "single_calls": 0, "trajectories": 0, "chunk": None, "rng": None}
        if "sbatch" in levers
        else None
    )
    if "compile" in levers or compile:
        enable_compile(model, mode=compile if isinstance(compile, str) else "max-autotune-no-cudagraphs")
    kl = [l for l in levers if l in _KERNEL_LEVERS]
    ml = [l for l in levers if l in _MSA_LEVERS]
    if kl or ml:
        import af3_kernels as K

        K.enable(kl)
        if hasattr(K, "set_graph_cells"):  # Tell pair-bias attention whether diffusion steps run in a CUDA graph.
            K.set_graph_cells("stepgraph" in levers)
        model._af3t_kernels = K
    if ml or "af3t_msa" in sys.modules:  # Enable MSA optimizations, or undo an earlier model's MSA patches.
        import af3t_msa as M

        M.enable(ml)
        model._af3t_msa = M if ml else None
    for name in "atom_window", "token_agg", "atom_rows":
        if (state := getattr(model, f"_{name}_state")) not in (None, "on"):
            warnings.warn(f"{name} couldn't start, so slower code runs in its place: {state}")
    model._af3t_levers = levers
    return model


COMPILE_FALLBACKS = {}


def _is_oom(e):
    types_ = tuple(
        t
        for t in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
        if isinstance(t, type)
    )
    return (bool(types_) and isinstance(e, types_)) or "CUDA out of memory" in str(e)


def _guarded(name, eager, compiled):
    """Wrap a compiled callable to permanently fall back to `eager` on error.

    Out-of-memory errors propagate.
    """
    state = [compiled]

    def call(*args, **kwargs):
        f = state[0]
        if f is eager:
            return eager(*args, **kwargs)
        try:
            return f(*args, **kwargs)
        except Exception as e:
            if _is_oom(e):
                raise
            state[0] = eager
            COMPILE_FALLBACKS[name] = "%s: %s" % (type(e).__name__, (str(e).splitlines() or [""])[0][:160])
            print(
                "[af3_torch_api] compile: %s raised %s. It will run without torch.compile from now on."
                % (name, COMPILE_FALLBACKS[name]),
                file=sys.stderr,
                flush=True,
            )
            return eager(*args, **kwargs)

    return call


def enable_compile(model, mode="max-autotune-no-cudagraphs"):
    """Apply torch.compile to some per-step blocks of the diffusion module.

    Blocks that fail fall back to eager and are recorded in COMPILE_FALLBACKS.
    """
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = 64
    DHc = model.diffusion_head
    n = 0
    for tname, tr in (
        ("enc", DHc.atom_cross_att_encoder.atom_transformer_encoder),
        ("dec", DHc.atom_cross_att_decoder.atom_transformer_decoder),
    ):
        for i, blk in enumerate(list(tr.cross_attention) + list(tr.transition_block)):
            blk._forward_eager = blk.forward
            blk.forward = _guarded(
                "%s.%d" % (tname, i), blk.forward, torch.compile(blk.forward, mode=mode, dynamic=False)
            )
            n += 1
    for i, blk in enumerate(DHc.transformer.transition_block):
        blk.forward = _guarded(
            "dit_transition.%d" % i, blk.forward, torch.compile(blk.forward, mode=mode, dynamic=False)
        )
        n += 1
    DHc._single_conditioning = _guarded(
        "single_conditioning",
        DHc._single_conditioning,
        torch.compile(DHc._single_conditioning, mode=mode, dynamic=False),
    )
    n += 1
    model._af3t_compiled = (mode, n)
    model._af3t_compile_fallbacks = COMPILE_FALLBACKS
    return n


@contextlib.contextmanager
def inference(dtype=torch.bfloat16):
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        yield


def batch_from_features(feats: dict, device="cuda"):
    out = {}
    for k, v in feats.items():
        if isinstance(v, np.ndarray):
            if v.dtype.kind not in "fiub":
                continue
            t = torch.as_tensor(v)
        elif torch.is_tensor(v):
            t = v
        else:
            continue
        if t.dtype == torch.float64:
            t = t.float()
        out[k] = t.to(device)
    return out


def batch_from_npz(path, device="cuda"):
    return batch_from_features(dict(np.load(path)), device)


def _B(model, batch):
    """Convert a feature dict to an xfold Batch once, caching it on the dict."""
    device, levers = next(model.parameters()).device, set(getattr(model, "_af3t_levers", ()))
    if levers - _ANY_GPU_LEVERS and device.type == "cuda" and device.index != torch.cuda.current_device():
        raise RuntimeError(f"The optimized model is on {device}, so call torch.cuda.set_device({device.index}) first.")
    if isinstance(batch, feat_batch.Batch):
        return batch
    b = batch.get("_af3t_batch_obj")
    if b is None:
        b = model.prep_batch({k: v for k, v in batch.items() if not k.startswith("_af3t")})
        batch["_af3t_batch_obj"] = b
    return b


def run_target_feat(model, batch):
    return model.create_target_feat_embedding(_B(model, batch)).float()


def run_trunk(model, batch, num_recycles=None, target_feat=None, return_all=False):
    """Run num_recycles + 1 trunk passes from zero embeddings.

    Embeddings are fp32 'single' [N, 384], 'pair' [N, N, 128] and 'target_feat' [N, 447].
    """
    b = _B(model, batch)
    n_iter = (model.num_recycles if num_recycles is None else num_recycles) + 1
    tf = run_target_feat(model, b) if target_feat is None else target_feat
    N = tf.shape[0]
    emb = {
        "pair": torch.zeros(N, N, model.evoformer.pair_channel, device=tf.device),
        "single": torch.zeros(N, model.evoformer.seq_channel, device=tf.device),
        "target_feat": tf,
    }
    traj = []
    for _ in range(n_iter):
        e = model.evoformer(batch=b, prev=emb, target_feat=tf)
        emb = {"pair": e["pair"].float(), "single": e["single"].float(), "target_feat": tf}
        if return_all:
            traj.append(emb)
    return traj if return_all else emb


def run_distogram(model, batch, embeddings):
    return model.distogram_head(_B(model, batch), embeddings)


def _forward_graphed(
    head, positions_noisy, noise_level, batch, *args, _graphed=dh.DiffusionHead.forward_graphed, **kwargs
):
    """Discard the cached CUDA graph when the batch or input shape changes.

    The graph cache key uses id(batch), which a new batch can reuse.
    """
    static = head._static or {}
    if static.get("batch") is not batch or static["shape"] != positions_noisy.shape:
        static.pop("graph", None)
        static.update(batch=batch, shape=positions_noisy.shape)
    return _graphed(head, positions_noisy, noise_level, batch, *args, **kwargs)


dh.DiffusionHead.forward_graphed = _forward_graphed


def denoise(model, batch, embeddings, positions_noisy, noise_level):
    """Run one denoiser step, through the CUDA graph if `stepgraph` is on.

    Call prime_diffusion first whenever the embeddings change.
    """
    DHm = model.diffusion_head
    b = _B(model, batch)
    if getattr(DHm, "use_step_graph", False):
        return DHm.forward_graphed(positions_noisy, noise_level, b, embeddings, True).clone()  # The graph reuses it.
    return DHm(
        positions_noisy=positions_noisy, noise_level=noise_level, batch=b, embeddings=embeddings, use_conditioning=True
    )


def prime_diffusion(model, batch, embeddings):
    DHm = model.diffusion_head
    if getattr(DHm, "use_hoist", False) or getattr(DHm, "use_step_graph", False):
        DHm.prime_static(_B(model, batch), embeddings)


def run_diffusion(model, batch, embeddings, seed=None, ext=None, steps=None, num_samples=None):
    """Run AF3's diffusion sampler and return positions [num_samples, N, 24, 3].

    `ext` supplies the random inputs (init_pos, noise, rot, trans) for a single sample.
    """
    b = _B(model, batch)
    steps = steps or model.diffusion_steps
    if ext is None:
        if seed is not None:
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
        old = (model.diffusion_steps, model.num_samples)
        model.diffusion_steps = steps
        model.num_samples = num_samples or model.num_samples
        try:
            return model._sample_diffusion(b, embeddings)["atom_positions"].float()
        finally:
            model.diffusion_steps, model.num_samples = old
    mask = b.predicted_structure_info.atom_mask
    dev = mask.device
    nl = dh.noise_schedule(torch.linspace(0, 1, steps + 1, device=dev, dtype=torch.float32))
    prime_diffusion(model, b, embeddings)
    pos = ext["init_pos"].to(dev) * nl[0]
    for s in range(steps):
        noise_level_prev, noise_level = nl[s], nl[s + 1]
        center = mask_mean(mask[..., None], pos, dim=(-2, -3), keepdim=True, eps=1e-6)
        # Keep the rigid transform of absolute coordinates in fp32, as random_augmentation does.
        with torch.autocast(device_type=pos.device.type, enabled=False):
            pos = (
                torch.einsum('...i,ij->...j', (pos - center).float(), ext["rot"][s].to(dev, torch.float32))
                + ext["trans"][s].to(dev, torch.float32)
            ) * mask[..., None]
        gamma = 0.8 * (noise_level > 1.0)
        t_hat = noise_level_prev * (1 + gamma)
        noise_scale = 1.003 * torch.sqrt(torch.clamp(t_hat**2 - noise_level_prev**2, min=0.0))
        pos_noisy = pos + noise_scale * ext["noise"][s].to(dev)
        den = denoise(model, b, embeddings, pos_noisy, t_hat)
        pos = pos_noisy + 1.5 * (noise_level - t_hat) * ((pos_noisy - den) / t_hat)
    return pos[None].float()


def run_confidence(model, batch, embeddings, positions):
    b = _B(model, batch)
    out = model.confidence_head(
        dense_atom_positions=positions,
        embeddings=embeddings,
        seq_mask=b.token_features.mask,
        token_atoms_to_pseudo_beta=b.pseudo_beta_info.token_atoms_to_pseudo_beta,
        asym_id=b.token_features.asym_id,
    )
    return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}


def forward(model, batch, seed=1):
    """Run the full model, computing confidence for the first sample."""
    b = _B(model, batch)
    if seed is not None:  # Seed before the trunk, which shuffles the MSA.
        torch.manual_seed(int(seed))
    emb = run_trunk(model, b)
    xyz = run_diffusion(model, b, emb)
    conf = run_confidence(model, b, emb, xyz[0])
    dg = run_distogram(model, b, emb)
    return dict(embeddings=emb, atom_positions=xyz, confidence=conf, distogram=dg)
