# Restates code from Genie 3's ddim.py, sampler.py, workflow.py, runner.py and implementation/v1.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): builds the step schedule once, and
# replays the denoiser's core from a CUDA graph.
"""Library for fast Genie 3 backbone generation with a CUDA-graph denoiser core.

It keeps the determinism plumbing copied from upstream's CLI.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import hashlib
import os
import sys
import time
from collections import OrderedDict
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict

import torch


# Setup follows genie3.generation.workflow._run_sample_main + GenieRunner.setup.
def lightning_equivalent_determinism():
    """Apply the determinism settings of upstream's Trainer(deterministic=True)."""
    torch.use_deterministic_algorithms(True)
    os.environ["HOROVOD_FUSION_THRESHOLD"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# For each file under genie3/generation: the functions and classes that the kit replaces, and the
# start of their sha256 at the pinned commit.
REPLACED_CODE = {
    "../cli.py": ("main _add_generate_command _handle_generate _resolve_shard_args", "d7b375c6"),
    "workflow.py": ("run_generation _run_sample_main _build_sample_config_from_dict", "7251cf02"),
    "runner/runner.py": (
        (
            "setup test_step on_test_* _prepare_test_batch _maybe_pad_batch_for_model *_fixed_* "
            "_crop_sample_outputs _load_checkpoint"
        ),
        "2e25ea43",
    ),
    "data/data_module.py": ("test_dataloader GenieTestSampler", "704034a4"),
    "diffusion/ddpm.py": ("p_sample", "81db6a9c"),
    "diffusion/sampler/sampler.py": ("sample", "40f80293"),
    "diffusion/sampler/ddim.py": ("sample _step", "f93fa2df"),
    "model/implementation/v1.py": ("forward", "ab2c26f8"),
    "model/embedder/pair/v1.py": ("forward", "cf2b666a"),
    "model/latent/transformer.py": ("forward", "c6ff7a54"),
    "model/module/triangular_multiplicative_update.py": ("TriangleMultiplicativeUpdate", "20c6e897"),
    "utils/affine_utils.py": ("quat_to_rot", "940e1bcf"),
    "utils/encode_utils.py": ("sinusoidal_encoding", "1b688e0e"),
    "utils/geo_utils.py": ("_compute_frenet_frames", "2e096fd4"),
    "utils/tensor_utils.py": ("batched_gather", "456f4ef7"),
}


def code_digest(file: str, names: str) -> str:
    import genie3.generation

    text = Path(next(iter(genie3.generation.__path__)), file).read_text(encoding="utf-8")
    lines, top = [line.split("#")[0].rstrip() for line in text.split("\n")], ast.parse(text).body
    nodes = [
        n
        for n in top + [m for c in top if isinstance(c, ast.ClassDef) for m in c.body]
        if any(fnmatch(str(getattr(n, "name", "")), x) for x in names.split())
    ]
    code = [line for n in nodes for line in lines[(n.decorator_list + [n])[0].lineno - 1 : n.end_lineno] if line]
    return hashlib.sha256("\n".join(code).encode()).hexdigest()


def refusals(model, sampler) -> list:
    """Return reasons the kit can't reproduce upstream's outputs."""
    return [
        type(x).__name__ for x, name in ((model, "V1Denoiser"), (sampler, "DDIMSampler")) if type(x).__name__ != name
    ]


def _is_foreign(function) -> bool:
    """Return whether a callable was defined outside Genie 3 and torch.nn."""
    code = getattr(getattr(function, "__func__", function), "__code__", None)
    if code is None:
        return callable(function) or isinstance(function, functools.partialmethod)
    return not code.co_filename.startswith((*sys.modules["genie3"].__path__, *torch.nn.__path__))


def patches() -> list:
    """List functions in REPLACED_CODE that other code has patched. Call this before the kit's own patches."""
    found = []
    for file, (names, _) in REPLACED_CODE.items():
        module = sys.modules.get(os.path.normpath("genie3/generation/" + file[:-3]).replace("/", "."))
        for name, value in vars(module).items() if module else ():
            is_own_class = isinstance(value, type) and value.__module__ == module.__name__
            for member, function in vars(value).items() if is_own_class else [(name, value)]:
                if any(fnmatch(x, wanted) for x in (name, member) for wanted in names.split()):
                    found += [f"the patch to {name}"] * _is_foreign(function)
    return found


def _is_customized(layer) -> bool:
    return bool(layer._forward_hooks or layer._forward_pre_hooks or _is_foreign(layer.forward))


def hooked(model) -> bool:
    """Return whether any layer has a forward hook or pre-hook, or a patched forward.

    These do not run when a CUDA graph is replayed.
    """
    nn = torch.nn.modules.module
    return bool(nn._global_forward_hooks or nn._global_forward_pre_hooks or any(map(_is_customized, model.modules())))


def edits() -> list:
    """List upstream files whose replaced code differs from the pinned commit."""
    return [
        f"the edit to {os.path.normpath('genie3/generation/' + file)}"
        for file, (names, pinned) in REPLACED_CODE.items()
        if not code_digest(file, names).startswith(pinned)
    ]


def build_everything(
    config_path: str, device: torch.device, seed_override=None, outdir=None, shard_id: int = 0, num_shards: int = 1
):
    """Build upstream's model, diffusion, sampler and data module.

    Sharding follows config.loader.to_generation_config.
    """
    lightning_equivalent_determinism()
    from genie3.config import load_experiment_config, to_generation_config
    from genie3.generation.config.registry import build_sample_config_from_dict
    from genie3.generation.model.registry import get_model
    from genie3.generation.diffusion.registry import get_diffusion
    from genie3.generation.diffusion.sampler.registry import get_diffusion_sampler
    from genie3.generation.data.data_module import GenieDataModule

    exp = load_experiment_config(config_path)
    gen_dict = to_generation_config(exp, shard_id=int(shard_id), num_shards=int(num_shards))
    if outdir is not None:
        gen_dict.setdefault("io", {})["outdir"] = outdir
    config = build_sample_config_from_dict(gen_dict)
    seed = exp.experiment.seed if seed_override is None else seed_override

    # Keep upstream's order of RNG use, from seeding through sampling.
    if seed is not None:
        from lightning import seed_everything

        seed_everything(seed, workers=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

    t0 = time.perf_counter()
    mcfg = config.model
    model = get_model(mcfg.model)
    diffusion = get_diffusion(mcfg.diffusion)
    ck = torch.load(config.base.checkpoint, map_location="cpu")["state_dict"]
    sd = OrderedDict()
    for k, v in ck.items():
        k2 = k.replace("_orig_mod.", "").replace(".linear_motif_template.", ".linear_cond_template.")
        if k2.startswith("model."):
            sd[k2[len("model.") :]] = v
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    # Parameters keep requires_grad=True as in upstream, since at::matmul's kernel choice depends on it.
    diffusion.setup(device)
    sampler = get_diffusion_sampler(config.inference.sampler)
    sampler.set_n_timestep(diffusion.n_timestep)
    sampler.set_betas(diffusion.betas)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t0

    dm = GenieDataModule(config.dataset)
    dm.setup("test")
    return exp, config, model, diffusion, sampler, dm, setup_s, seed


# DDIM step tables, as in genie3/generation/diffusion/sampler/ddim.py::_step.
class StepTables:
    def __init__(self, sampler, device):
        self.n_timestep = int(sampler.n_timestep)
        self.n_sample_step = int(sampler.n_sample_step)
        self.step_size = self.n_timestep // self.n_sample_step
        self.steps = [int(v) for v in reversed(torch.arange(1, self.n_timestep + 1, self.step_size).tolist())]
        self.is_last = [(s - self.step_size) <= 0 for s in self.steps]
        # Build the step tensors once, using exactly upstream's construction.
        self.S = [torch.Tensor([s]).int().to(device) for s in self.steps]
        self.direction_scale = sampler.direction_scale
        self.noise_scale = sampler.noise_scale
        self.eta = sampler.eta
        self.sampler = sampler


def ddim_math(tab: StepTables, k: int, s_vec: torch.Tensor, xs, out_xl, gt_atom_mask, noise):
    """Compute a DDIM step in the same op order as upstream's _step, for identical outputs."""
    sp = tab.sampler
    zs_out = xs - out_xl
    xs_out = (
        (xs - sp.sqrt_one_minus_alphas_cumprod[s_vec].view(-1, 1, 1) * zs_out)
        / sp.sqrt_alphas_cumprod[s_vec].view(-1, 1, 1)
    ) * gt_atom_mask.unsqueeze(-1)
    if tab.is_last[k]:
        return xs_out
    t = s_vec - tab.step_size
    sigma = (
        torch.sqrt(
            (sp.one_minus_alphas_cumprod[t] / sp.one_minus_alphas_cumprod[s_vec])
            * (1.0 - sp.alphas_cumprod[s_vec] / sp.alphas_cumprod[t])
        )
        * sp.eta
    )
    direction = torch.sqrt(1 - sp.alphas_cumprod[t] - sigma**2).view(-1, 1, 1) * zs_out
    xt = (
        sp.sqrt_alphas_cumprod[t].view(-1, 1, 1) * xs_out
        + sp.direction_scale * direction
        + sp.noise_scale * sigma.view(-1, 1, 1) * noise
    )
    return xt


@functools.lru_cache(maxsize=None)
def _side_stream():
    """Return the shared warm-up stream.

    Reuse one stream, since torch keeps a cuBLAS workspace for each stream.
    """
    return torch.cuda.Stream()


class GraphedDenoiser:
    """Run the denoiser, replaying its core from a CUDA graph."""

    def __init__(
        self,
        model,
        batch: Dict[str, torch.Tensor],
        n_timestep: int,
        pool=None,
        warmup=2,
        compile: str = None,
        wide: bool = False,
    ):
        """Capture the denoiser core for one batch shape.

        Args:
            compile: None or "inductor". Compiled results are not bit-identical to eager.
            wide: Also build the pair features inside the graph.
        """
        from genie3.generation.utils.affine_utils import T as _T

        self._T = _T
        self.model = model
        self.batch = batch
        self.n_timestep = n_timestep
        B, N = int(batch["gt_atom_positions"].shape[0]), int(batch["gt_atom_positions"].shape[1])
        dev = batch["gt_atom_positions"].device
        ptn = model.pair_transform_net
        self._ckpt = getattr(ptn, "enable_activation_checkpointing", False)
        # A graph freezes kernel choices, so these settings must not change after capture.
        self._mode_at_capture = global_numerics_state()
        self.compile = compile
        self.wide = bool(wide)
        self._st_dirty = False
        math = self._core_math_wide if self.wide else self._core_math
        self._core_fn = self._compiled_core(compile, math) if compile else math
        with torch.inference_mode():
            x0 = torch.zeros((B, N, 3), device=dev)
            t0 = torch.ones((B,), dtype=torch.int32, device=dev)
            if self.wide:
                import g3lean

                if not g3lean.lt_release_installed():
                    raise RuntimeError(
                        "GraphedDenoiser(wide=True) needs g3lean.install_lt_release() to be called first (--lean-pair)"
                    )
                self.st = g3lean.wide_static_terms(model.pair_feature_net, batch)
                batch["_g3cap_static"] = self.st
                fi, si_init, q = self._pre_head(x0, t0)
                self.rots = fi.rots.clone()
                self.trans = fi.trans.clone()
                self.si_init = si_init.clone()
                self.q = q.clone()
                self.zij_init = None
                del fi, si_init, q
            else:
                fi, si_init, zij_init = self._pre(x0, t0)
                self.rots = fi.rots.clone()
                self.trans = fi.trans.clone()
                self.si_init = si_init.clone()
                self.zij_init = zij_init.clone()
            ptn.enable_activation_checkpointing = False
            try:
                self.graph = torch.cuda.CUDAGraph()
                s = _side_stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(warmup):
                        self._core()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                # Give each graph its own cuBLAS workspace, since in some torch versions freeing a
                # graph can free a shared one.
                if not torch.__version__.startswith("2.7."):
                    torch._C._cuda_clearCublasWorkspaces()
                stance = torch.compiler.set_stance("fail_on_recompile") if compile else contextlib.nullcontext()
                with stance, torch.cuda.graph(self.graph, pool=pool):
                    self.out_xl = self._core()
            finally:
                ptn.enable_activation_checkpointing = self._ckpt

    def _pre(self, xl, t_int):
        from genie3.generation.utils import geo_utils

        fi = geo_utils.compute_noisy_structure_frames(batch=self.batch, xl=xl)
        si_init = self.model.single_feature_net(batch=self.batch, t=t_int / self.n_timestep)
        zij_init = self.model.pair_feature_net(batch=self.batch, fi=fi, si=si_init)
        return fi, si_init, zij_init

    def _compiled_core(self, backend: str, math):
        if backend != "inductor":
            raise ValueError(f"GraphedDenoiser(compile={backend!r}): only 'inductor' is supported")
        import torch._dynamo
        from genie3.generation.model.module.triangular_multiplicative_update import TriangleMultiplicativeUpdate as _TMU

        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        # Run TriMul eagerly, since the call counters in its patched forward would trigger recompiles.
        if not getattr(_TMU.forward, "_g3fast_dynamo_disabled", False):
            _TMU.forward = torch._dynamo.disable(_TMU.forward)
            _TMU.forward._g3fast_dynamo_disabled = True
        # Inductor picks these by timing, which would make results vary between runs.
        untimed = {"dynamic_scale_rblock": False, "shape_padding": False}
        if torch.__version__ >= "2.8":  # There, a pointwise kernel's rounding can depend on its block size too.
            untimed["triton.autotune_pointwise"] = False
        return torch.compile(math, options=untimed, dynamic=False, fullgraph=False)

    def _core_math(self, rots, trans, si_init, zij_init):
        fi = self._T(rots, trans)
        si, zij = self.model.pair_transform_net(si=si_init, zij=zij_init, mask=self.batch["token_mask"])
        self.model.sequence_net(si=si)  # Run sequence_net as upstream's forward does, even though its output is unused.
        return self.model.structure_net(batch=self.batch, fi=fi, si_init=si_init, si=si, zij=zij)

    def _core_math_wide(self, rots, trans, si_init, q):
        import g3lean

        fi = self._T(rots, trans)
        ptn = self.model.pair_transform_net
        zij_in = [g3lean.wide_tail(self.model.pair_feature_net, self.st, si_init, trans, q, ptn.n_global_token), True]
        # Pass the pair tensor only inside `zij_in` so that the pair transform can free it.
        si, zij = ptn(si=si_init, zij=zij_in, mask=self.batch["token_mask"])
        del zij_in
        self.model.sequence_net(si=si)  # Run sequence_net as upstream's forward does, even though its output is unused.
        return self.model.structure_net(batch=self.batch, fi=fi, si_init=si_init, si=si, zij=zij)

    def _pre_head(self, xl, t_int):
        """Compute the eager inputs to the graph: noisy frames, single features, quaternions."""
        from genie3.generation.utils import geo_utils

        fi = geo_utils.compute_noisy_structure_frames(batch=self.batch, xl=xl)
        si_init = self.model.single_feature_net(batch=self.batch, t=t_int / self.n_timestep)
        q = self.model.pair_feature_net._encode_orientations(fi.rots)
        return fi, si_init, q

    def _core(self):
        if self.wide:
            return self._core_fn(self.rots, self.trans, self.si_init, self.q)
        return self._core_fn(self.rots, self.trans, self.si_init, self.zij_init)

    def __call__(self, xl, t_int):
        assert_global_state(self._mode_at_capture, "before replaying a CUDA graph")
        if self.wide:
            if self._st_dirty:  # Recompute loop-invariant terms in place, since the graph holds their addresses.
                import g3lean

                g3lean.wide_static_terms(self.model.pair_feature_net, self.batch, out=self.st)
                self.batch["_g3cap_static"] = self.st
                self._st_dirty = False
            fi, si_init, q = self._pre_head(xl, t_int)
            self.rots.copy_(fi.rots)
            self.trans.copy_(fi.trans)
            self.si_init.copy_(si_init)
            self.q.copy_(q)
            del fi, si_init, q
            self.graph.replay()
            return self.out_xl
        fi, si_init, zij_init = self._pre(xl, t_int)
        self.rots.copy_(fi.rots)
        self.trans.copy_(fi.trans)
        self.si_init.copy_(si_init)
        self.zij_init.copy_(zij_init)
        self.graph.replay()
        return self.out_xl


def global_numerics_state() -> dict:
    """Snapshot process-global settings that affect kernel selection or rounding."""
    st = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cuda.matmul.allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "autocast_gpu_enabled": torch.is_autocast_enabled("cuda")
        if callable(getattr(torch, "is_autocast_enabled", None))
        else None,
        "autocast_cpu_enabled": torch.is_autocast_enabled("cpu")
        if callable(getattr(torch, "is_autocast_enabled", None))
        else None,
        "grad_enabled": torch.is_grad_enabled(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
    }
    return st


def assert_global_state(ref: dict, where: str):
    cur = global_numerics_state()
    diff = {k: (ref[k], cur[k]) for k in ref if ref[k] != cur[k]}
    if diff:
        raise RuntimeError(
            f"PyTorch's global settings changed during the run (detected {where}): {diff}. If your code "
            "changes them, use --mode off."
        )
