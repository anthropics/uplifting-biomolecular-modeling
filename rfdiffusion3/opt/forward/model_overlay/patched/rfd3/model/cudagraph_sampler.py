"""CUDA-graph rollout for the RFD3 default inference sampler, enabled by RFD3_CUDAGRAPH=1.

`SampleDiffusionWithMotifGraph` follows SampleDiffusionWithMotif.sample_diffusion_like_af3 but
replays one captured CUDA graph per input signature in place of the denoiser call. Host syncs inside
the denoiser are replaced by values memoized during eager warm-up. The graph key hashes non-float
inputs, since memoized values depend on them.

Everything the original loop does outside the denoiser call is taken from upstream.
"""
import ast
import contextlib
import dis
import functools
import gc
import hashlib
import inspect
import itertools
import logging
import math
import os
import sys
import threading
import time
import types
import warnings

import torch

from rfd3.model import hoist
from rfd3.model.hoist import COMPILE, compile_install, hoist_begin, hoist_end, nodynamo, stepped_aside
from opt_core.oom import is_oom

logger = logging.getLogger(__name__)

_STATE = {"mode": None, "phase": None, "entry": None}
# `fallbacks` counts failed captures, and `declined` counts rollouts sent to upstream's sampler.
GRAPH_STATS = {"installs": 0, "captures": 0, "hits": 0, "fallbacks": 0, "declined": 0, "declined_by": "none"}
# Expected `loop_digest()` of the pinned upstream's default sampler, whose loop is restated below.
LOOP = "ddaf5cdbe307"
REPLACED = False  # Set by the kit while a user's replacement function must run at every step.
# Code outside these packages counts as user-defined.
KNOWN = ("rfd3.", "foundry.", "torch.", "apex.", "rfdiffusion3_opt.")
# Attributes that a user-defined layer may use in a CUDA graph, besides those of `self`.
ARITHMETIC = "forward weight bias nn functional Linear linear matmul einsum norm sqrt T mT t transpose view reshape unsqueeze shape dtype device to type_as float".split()


def enabled() -> bool:
    return os.environ.get("RFD3_CUDAGRAPH", "0") == "1"


TURN = threading.RLock()  # Held by a roll-out, so that other threads' calls of the network can't share its caches.


def graph_mode():
    """Return "graph" during a graph rollout's warm-up or capture, else None."""
    return _STATE["mode"]


def graph_phase():
    return _STATE["phase"]


def _set_phase(phase):
    _STATE["phase"] = phase
    _STATE["mode"] = None if phase is None else "graph"


class _Entry:
    def __init__(self):
        self.memo, self.short_of_memory = {}, False
        self.graph = None
        self.dup_acc = None
        self.static_f = None
        self.static_io = None
        self.x_in = self.t_in = self.x_out = self.logits_out = self.idx_out = None
        self.key = None


def _entry():
    e = _STATE["entry"]
    assert e is not None, "A CUDA graph helper was called while no graph was being recorded"
    return e


def _memo(key, compute, src=None):
    e = _entry()
    mode = _STATE["phase"]
    if key in e.memo:
        val, src_ref = e.memo[key]
        if mode == "record" and src_ref is not None and src is not None:
            assert src_ref.shape == src.shape and torch.equal(src_ref, src), f"Two different tensors have the same CUDA graph cache key: {key}"
        return val
    assert mode == "record", f"{key} was not cached during the CUDA graph's warm-up (phase: {mode})"
    val = compute()
    e.memo[key] = (val, src.detach().clone() if (src is not None and src.numel() <= 1 << 22) else None)
    return val


class Unsupported(RuntimeError):
    """Raised during warm-up by code that cannot be captured, forcing eager execution."""


def _tkey(name, t):
    # Key by name, shape and dtype, not by data pointer, since some callers rebuild tensors each call.
    return (name, tuple(t.shape), str(t.dtype))


@nodynamo
def cg_int_max_plus_1(t):
    return _memo(_tkey("imax1", t), lambda: int(t.max().item()) + 1, src=t)


@nodynamo
def cg_nonzero_1d(mask, name="nz"):
    return _memo(_tkey(name, mask), lambda: mask.nonzero(as_tuple=False).squeeze(-1).contiguous(), src=mask)


@nodynamo
def cg_const(value, dtype, device, shape=()):
    """Return a cached device constant, avoiding a host-to-device copy during capture."""
    key = ("const", float(value), str(dtype), str(device), tuple(shape))
    return _memo(key, lambda: torch.full(shape, float(value), dtype=dtype, device=device) if shape else torch.tensor(value, dtype=dtype, device=device))


@nodynamo
def cg_valid_mask(tok_idx, n_atoms_per_tok_max, compute):
    return _memo(_tkey(("vmask", n_atoms_per_tok_max), tok_idx), compute, src=tok_idx)


@nodynamo
def cg_flat_idx(valid_mask):
    return _memo(_tkey("flat", valid_mask), lambda: valid_mask.flatten().nonzero(as_tuple=False).squeeze(1).contiguous(), src=valid_mask)


@nodynamo
def cg_bool(key, compute):
    return _memo(key, compute)


@nodynamo
def cg_dense_decision(D, L, k, H, full, compute):
    dense = _memo(("dense", D, L, k, H, bool(full)), compute)
    if not (dense or full or L <= k):
        _entry().short_of_memory = True
    return dense


@nodynamo
def cg_dup_accumulate(flag):
    """Defer the duplicate-index assertion by OR-ing `flag` into the accumulator."""
    e = _entry()
    e.dup_acc.logical_or_(flag)


@nodynamo
def cg_index_select_mask(x, mask, dim=-2, name="isel"):
    return x.index_select(dim, cg_nonzero_1d(mask, name=name))


def _signature(f, io, D, n_recycle):
    h = hashlib.sha256()
    h.update(f"D={D};n_recycle={n_recycle};dense={os.environ.get('RFD3_DENSE_SDPA_ATTENTION', '1')};lowmem={os.environ.get('RFD3_LOW_MEMORY_MODE', '0')};".encode())
    from rfd3.model import hoist as _hoist

    h.update(_hoist.signature_token().encode())
    h.update(f"compile={int(bool(_hoist.COMPILE))};token_sdpa={int(bool(_hoist.TOKEN_SDPA))};".encode())
    for dname, d in (("f", f), ("io", io)):
        for k in sorted(d.keys()):
            v = d[k]
            if torch.is_tensor(v):
                h.update(f"{dname}.{k}:{tuple(v.shape)}:{v.dtype};".encode())
                if not v.is_floating_point():
                    h.update(v.detach().cpu().contiguous().numpy().tobytes())
            else:
                h.update(f"{dname}.{k}:{type(v).__name__}:{v!r};".encode())
    return h.hexdigest()


def _syntax(node):
    """Return a node's structure without comments, docstrings, formatting or f-string contents."""
    if not isinstance(node, ast.JoinedStr):
        values = [value for _, value in ast.iter_fields(node) if isinstance(value, (str, int, float))]
        children = [x for x in ast.iter_child_nodes(node) if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
        return type(node).__name__, values, [_syntax(child) for child in children]


@functools.cache
def _digest(code):
    return hashlib.sha256(repr(_syntax(ast.parse("class _:\n" + inspect.getsource(code)))).encode()).hexdigest()[:12]


def loop_digest(sampler):
    loop = sampler.sample_diffusion_like_af3
    with contextlib.suppress(AttributeError, OSError, SyntaxError):
        # Reject wrapped loops, since some wrappers forward `__code__` to the wrapped function.
        if not hasattr(loop, "__wrapped__"):
            return _digest(loop.__code__)


def _home(function):
    return getattr(getattr(function, "func", function), "__globals__", {}).get("__name__", "")


def _foreign(function):
    return not _home(function).startswith(KNOWN) or (hasattr(function, "__wrapped__") and _foreign(function.__wrapped__))


def _replaced(m, name, method):
    if _home(method).startswith("rfdiffusion3_opt."):
        return hasattr(method, "__wrapped__") and _replaced(m, name, method.__wrapped__)
    return method != types.MethodType(getattr(type(m), name), m)


@functools.cache
def _reads(code):
    names, attributes, borrowed = set(), set(), set(code.co_varnames[: code.co_argcount])
    for before, op in itertools.pairwise(dis.get_instructions(code)):
        if isinstance(op.argval, types.CodeType):
            if (inner := _reads(op.argval)) is None:
                return None
            names, attributes = names | inner[0], attributes | inner[1]
        elif op.opname == "LOAD_GLOBAL":
            names.add(op.argval)
        elif op.opname == "LOAD_ATTR" and before.argval == "self":
            attributes.add(op.argval)
        elif op.opname == "STORE_FAST" and before.opname not in ("CALL", "BINARY_OP"):
            borrowed.add(op.argval)
        elif op.opname == "STORE_FAST":
            if before.argrepr.endswith("=") and op.argval in borrowed:
                return None
        elif op.opname.startswith(("STORE", "DELETE", "IMPORT")) or op.opcode in dis.hasname and op.argval not in ARITHMETIC:
            return None
    return names, attributes


def _uses(m, used):
    """Return m and all that the given functions use, or False if they do more than arithmetic."""
    nn, unknown, codes = torch.nn, object(), []
    for v in used:
        v = v.fget if isinstance(v, property) else v.__func__ if isinstance(v, types.MethodType) and v.__self__ is m else v
        if isinstance(v, types.FunctionType) and _reads(v.__code__) and not v.__kwdefaults__ and types.CellType() not in (v.__closure__ or ()):
            codes.append(v.__code__)
            names, attributes = _reads(v.__code__)
            read = [v.__globals__.get(name, unknown) for name in names - {"super"}]
            read += [inspect.getattr_static(m, name, unknown) for name in attributes - {*m._parameters, *m._buffers, *m._modules}]
            read += [cell.cell_contents for name, cell in zip(v.__code__.co_freevars, v.__closure__ or ()) if name != "__class__"] + [*(v.__defaults__ or ())]
            used += [value for value in read if not callable(value) and not isinstance(value, property) or id(value) not in map(id, used)]
        elif not isinstance(v, (int, float, str, type(None), torch.Tensor, torch.dtype, torch.device)) and id(v) not in map(id, (torch, nn, nn.functional, math)):
            return False
    return [m, *used, *codes]


def _hook_uses(m):
    return _uses(m, [*m._forward_hooks.values()])


def _only_computes(m):
    """If m only does arithmetic that a CUDA graph can replay, return m and all that it uses."""
    nn = torch.nn
    classes = [cls for cls in type(m).__mro__ if cls not in nn.Linear.__mro__]
    if any(cls.__module__.startswith(KNOWN) for cls in classes):
        return False
    if any(type(part).__module__.startswith(("rfd3.", "foundry.")) and not isinstance(part, nn.Linear) for part in m.modules()):
        return False  # Wrappers of upstream blocks could vary inputs that the graph treats as constant.
    used = [v for owner in (m, *classes) for name, v in vars(owner).items()
            if name in ARITHMETIC or callable(v) and name.endswith(("__", "call_impl")) and name not in ("__init__", "__repr__")]
    return _uses(m, used)


@functools.cache
def _tell_of_own_layers():
    print("\n[RFD3_CUDAGRAPH] NOTE: your custom layers or hooks will run in a CUDA graph, which is only correct if they don't change during a batch. If they do, "
          "register any forward pre-hook in the denoiser to turn the graph off.", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _no_host_syncs():
    """Raise Unsupported instead of a host sync, which would invalidate the capture."""
    before = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings(action="ignore"):
        torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    except RuntimeError as error:
        if is_oom(error):
            raise
        raise Unsupported("a custom layer or hook can't be recorded, as when it moves data between the CPU and GPU") from error
    finally:
        torch.cuda.set_sync_debug_mode(before)


def _own_torch_mode():
    modes = torch.overrides._get_current_function_mode_stack() + torch.utils._python_dispatch._get_current_dispatch_mode_stack()
    return not all(type(mode).__module__.startswith("torch.") for mode in modes)


def _hooked(modules):
    everywhere = torch.nn.modules.module
    return _own_torch_mode() or everywhere._global_forward_hooks or everywhere._global_forward_pre_hooks or any(m._forward_hooks or m._forward_pre_hooks for m in modules)


def altered(network, added_layers=False):
    if not isinstance(network, torch.nn.Module):
        return _foreign(network)
    modules = list(network.modules())
    # Compiled blocks share code, so a hook on just one block could be skipped.
    plain_hooks = added_layers and not COMPILE
    if _hooked(m for m in modules if not (plain_hooks and m._forward_hooks and not m._forward_pre_hooks and _hook_uses(m))):
        return True
    others = [m for m in modules if not added_layers or type(m).__module__.startswith(KNOWN) or not _only_computes(m)]
    modeless = (torch.nn.Linear, torch.nn.Identity, torch.nn.Sequential, torch.nn.ModuleList, torch.nn.ModuleDict)
    if any(m.training and not (added_layers and (isinstance(m, modeless) or type(m) is torch.nn.Dropout and m.p == 0)) for m in others):
        return True
    for cls in set(map(type, others)):
        names = [name for name, v in vars(cls).items() if callable(v) and not name.startswith("__")] if cls.__module__.startswith("rfd3.") else []
        if not cls.__module__.startswith(KNOWN) or any(_foreign(getattr(cls, name, None)) for name in ("forward", *names)):
            return True
    return any(_replaced(m, name, v) for m in modules for name, v in vars(m).items() if callable(v) and callable(getattr(type(m), name, None)))


def settings(network):
    return [(m, getattr(type(m), "forward", None), {k: v if isinstance(v, (int, float, str)) else (id(v), v) for k, v in vars(m).items() if k[0] != "_" and k != "use_checkpointing"}) for m in network.modules()]


def declined_options(s, network, initializer_outputs, ref_initializer_outputs, coords):
    """Return the reasons this sampler cannot handle the rollout, or [] if none."""
    checks = (("use_classifier_free_guidance", bool(getattr(s, "use_classifier_free_guidance", False)) or ref_initializer_outputs is not None),
              ("chunked_pairwise_embedder", "chunked_pairwise_embedder" in initializer_outputs), ("replaced_function", REPLACED),
              ("cpu", not coords.is_cuda), ("other_sampler_loop", loop_digest(s) != LOOP), ("altered_network", altered(network, added_layers=True)))
    return [name for name, hit in checks if hit]


class SampleDiffusionWithMotifGraph:
    def __init__(self, stock_sampler):
        self.stock = stock_sampler
        self.entry = None
        self.own_code = []
        self.stats = {"captures": 0, "hits": 0, "capture_s": [], "fallbacks": 0, "declined": 0}

    def __getstate__(self):
        return dict(vars(self), entry=None, own_code=[])

    def _capture(self, f, diffusion_module, io, D, L, x_probe, t_probe):
        s = self.stock
        if self.entry is not None:
            self.entry = None
            gc.collect()
            torch.cuda.synchronize()
        e = _Entry()
        dev = x_probe.device
        e.static_f = {k: (v.detach().clone().contiguous() if torch.is_tensor(v) else v) for k, v in f.items()}
        e.static_io = {k: (v.detach().clone().contiguous() if torch.is_tensor(v) else v) for k, v in io.items()}
        e.x_in = x_probe.detach().clone().contiguous()
        e.t_in = t_probe.detach().clone().contiguous()
        e.dup_acc = torch.zeros((), dtype=torch.bool, device=dev)
        ac_on = torch.is_autocast_enabled("cuda") if hasattr(torch, "is_autocast_enabled") else False
        try:
            ac_dtype = torch.get_autocast_dtype("cuda")
        except Exception:
            ac_dtype = torch.bfloat16
        e.autocast = (bool(ac_on), str(ac_dtype))
        e.autocast_on = bool(ac_on)  # Read by hoist.hoist_refresh when an entry is reused.
        e.autocast_dtype = ac_dtype

        def fwd():
            with torch.autocast("cuda", enabled=bool(ac_on), dtype=ac_dtype, cache_enabled=False):
                return diffusion_module(X_noisy_L=e.x_in, t=e.t_in, f=e.static_f, n_recycle=s.n_recycle, **e.static_io)

        _STATE["entry"] = e
        t0 = time.time()
        frames = torch._dynamo.utils.counters["frames"] if COMPILE else {}
        compiled = frames.get("total")
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            _set_phase("record")
            try:
                with torch.cuda.stream(side):
                    for _ in range(2):
                        out = fwd()
            finally:
                # Wait for the side stream even on failure, since the eager fallback may reuse its memory.
                torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            _set_phase("capture")
            torch._C._cuda_clearCublasWorkspaces()  # Clear cuBLAS workspaces so the captured graph allocates its own.
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.Stream(), capture_error_mode="thread_local"), _no_host_syncs() if self.own_code or getattr(self, "edited", False) else contextlib.nullcontext():
                out = fwd()
            torch.cuda.synchronize()
        finally:
            _set_phase(None)
            _STATE["entry"] = None
        e.graph = g
        e.x_out = out["X_L"]
        e.logits_out = out["sequence_logits_I"]
        e.idx_out = out["sequence_indices_I"]
        e.n_recycle = s.n_recycle
        self.entry = e
        if frames.get("total") != compiled and torch.cuda.memory_reserved() > torch.cuda.mem_get_info()[0]:
            gc.collect()  # Compiling leaves tensors in reference cycles, and memory is short.
        self.stats["captures"] += 1
        GRAPH_STATS["captures"] += 1
        self.stats["capture_s"].append(round(time.time() - t0, 3))
        logger.info(f"[RFD3_CUDAGRAPH] Recorded a CUDA graph for {D} designs of {L} atoms in {time.time() - t0:.2f}s")
        return e

    def _get_entry(self, f, diffusion_module, io, D, L, x_probe, t_probe):
        key = [_signature(f, io, D, self.stock.n_recycle), torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"), torch.is_inference_mode_enabled()]
        if isinstance(diffusion_module, torch.nn.Module):
            key += settings(diffusion_module)
            # Keep duplicates to detect swaps between shared layers.
            members = [v for m in diffusion_module.modules() for group in (m._modules, m._parameters, m._buffers) for v in group.values()]
            used = [v for m in diffusion_module.modules() if not type(m).__module__.startswith(KNOWN) for v in _only_computes(m)]
            used += [v for m in diffusion_module.modules() if m._forward_hooks for v in _hook_uses(m)]
            key += [(v.data_ptr(), v.shape, v.stride()) if torch.is_tensor(v) and v.is_cuda else v.tolist() if torch.is_tensor(v) else v for v in members + used]
            own_code = [v for v in used if isinstance(v, (types.FunctionType, types.CodeType))]
            if any("parametrizations" in m._modules for m in diffusion_module.modules()):
                # Track scalar values too, or parametrized layers hit the recompile limit.
                own_code += [v for v in used if isinstance(v, (int, float, str))]
            if COMPILE and own_code != self.own_code:
                torch.compiler.reset()  # Reset so compiled code picks up edits to user-defined layers.
            self.own_code = own_code
            if used:
                _tell_of_own_layers()
        e = self.entry
        if e is not None and e.key == key:
            for k, v in f.items():
                if torch.is_tensor(v):
                    e.static_f[k].copy_(v)
            for k, v in io.items():
                if torch.is_tensor(v):
                    e.static_io[k].copy_(v)
            e.dup_acc.zero_()
            # Recompute hoisted tensors in the entry's buffers for these inputs.
            from rfd3.model import hoist as _hoist

            e.hoist_refreshed = _hoist.hoist_refresh(e)
            self.stats["hits"] += 1
            GRAPH_STATS["hits"] += 1
            return e
        e = None  # Release the old graph before capturing a new one.
        e = self._capture(f, diffusion_module, io, D, L, x_probe, t_probe)
        e.key = None if e.short_of_memory else key  # Recapture next time, since a memory shortage may be temporary.
        return e

    def sample_diffusion_like_af3(self, *, f, diffusion_module, diffusion_batch_size, coord_atom_lvl_to_be_noised,
                                  initializer_outputs, ref_initializer_outputs, f_ref, **more):
        s = self.stock
        declined = declined_options(s, diffusion_module, initializer_outputs, ref_initializer_outputs, coord_atom_lvl_to_be_noised)
        if declined:
            self.stats["declined"] += 1
            GRAPH_STATS["declined"] += 1
            GRAPH_STATS["declined_by"] = ",".join(sorted(set([w for w in GRAPH_STATS["declined_by"].split(",") if w and w != "none"] + declined)))
            self.entry = None
            print(f"[RFD3_CUDAGRAPH] WARNING: Cannot use a CUDA graph ({','.join(declined)}), so this batch will be slower.", file=sys.stderr)
            with stepped_aside():
                return s.sample_diffusion_like_af3(f=f, diffusion_module=diffusion_module, diffusion_batch_size=diffusion_batch_size,
                                                   coord_atom_lvl_to_be_noised=coord_atom_lvl_to_be_noised, initializer_outputs=initializer_outputs,
                                                   ref_initializer_outputs=ref_initializer_outputs, f_ref=f_ref, **more)
        with TURN:
            hoist_begin()
            capacity = hoist.DEDUP_CAPACITY
            try:
                return self._roll_out(f, diffusion_module, diffusion_batch_size, coord_atom_lvl_to_be_noised, initializer_outputs)
            finally:
                hoist_end()
                hoist.DEDUP_CAPACITY = capacity

    def _roll_out(self, f, diffusion_module, diffusion_batch_size, coord_atom_lvl_to_be_noised, initializer_outputs):
        s = self.stock
        compile_install(diffusion_module)
        use_graph, failed = True, False
        is_motif_atom_with_fixed_coord = f["is_motif_atom_with_fixed_coord"]
        dev = coord_atom_lvl_to_be_noised.device
        # Partial diffusion schedule follows upstream's inference_sampler.py:164-167.
        noise_schedule = s._construct_inference_noise_schedule(device=dev, partial_t=f.get("partial_t", None))
        # Compare as tensors in the schedule's dtype, as upstream does.
        above_gamma_min = (noise_schedule > s.gamma_min).tolist()
        L = f["ref_element"].shape[0]
        D = diffusion_batch_size
        T = len(noise_schedule)
        if T < 2:
            raise ValueError("The noise schedule has no denoising steps. Increase partial_t or inference_sampler.num_timesteps.")
        fixed_idx = is_motif_atom_with_fixed_coord.nonzero(as_tuple=False).squeeze(-1)
        realign = bool(s.allow_realignment)
        # The threshold step for fixing the motif follows upstream's inference_sampler.py:193, 210, 213.
        threshold_step = (T - 1) * s.fraction_of_steps_to_fix_motif
        if realign:
            from rfd3.model.inference_sampler import centre_random_augment_around_motif, weighted_rigid_align

        X_L = s._get_initial_structure(c0=noise_schedule[0], D=D, L=L, coord_atom_lvl_to_be_noised=coord_atom_lvl_to_be_noised.clone(),
                                       is_motif_atom_with_fixed_coord=is_motif_atom_with_fixed_coord)
        if s.s_jitter_origin > 0.0:  # Origin jitter follows upstream's inference_sampler.py:180-186.
            X_L[:, is_motif_atom_with_fixed_coord, :] += torch.normal(mean=0.0, std=s.s_jitter_origin, size=(D, 1, 3), device=X_L.device)

        X_noisy_L_traj, X_denoised_L_traj, sequence_entropy_traj, t_hats = [], [], [], []
        p_store = []
        entry = None
        outs_logits = outs_idx = None
        for step_num in range(T - 1):
            c_t_minus_1 = noise_schedule[step_num]
            c_t = noise_schedule[step_num + 1]
            assert not torch.is_grad_enabled(), "Computation graph should not be active"
            if realign:  # Re-center and randomly augment around the motif, as in upstream's inference_sampler.py:203-214.
                X_L, _ = centre_random_augment_around_motif(X_L, coord_atom_lvl_to_be_noised, is_motif_atom_with_fixed_coord, center_option=s.center_option,
                                                            centering_affects_motif=(max(step_num - 1, 0)) >= threshold_step,
                                                            s_trans=s.s_trans if step_num >= threshold_step else 0.0)
            gamma = s.gamma_0 if above_gamma_min[step_num + 1] else 0
            step_scale = s.step_scale
            t_hat = c_t_minus_1 * (gamma + 1)
            epsilon_L = (s.noise_scale * torch.sqrt(torch.square(t_hat) - torch.square(c_t_minus_1)) * torch.normal(mean=0.0, std=1.0, size=(D, L, 3), device=dev))
            epsilon_L[:, fixed_idx, :] = 0
            X_noisy_L = X_L + epsilon_L

            t_D = t_hat.tile(D)
            if use_graph and entry is None:
                try:
                    if X_noisy_L.is_cuda and torch.cuda.get_allocator_backend() != "native":
                        raise RuntimeError(f"recording needs PyTorch's default GPU allocator, not {torch.cuda.get_allocator_backend()} (see PYTORCH_CUDA_ALLOC_CONF)")
                    entry = self._get_entry(f, diffusion_module, initializer_outputs, D, L, X_noisy_L, t_D)
                except Unsupported as ex:  # Fall back to eager without counting it as a failed capture.
                    use_graph = False
                    GRAPH_STATS["unsupported"] = GRAPH_STATS.get("unsupported", 0) + 1
                    print(f"[RFD3_CUDAGRAPH] WARNING: Cannot use a CUDA graph ({ex}), so this batch will be slower.", file=sys.stderr)
                except Exception as ex:
                    if is_oom(ex):  # Go on without the caches too, since upstream's steps may still fit.
                        hoist_end()
                        hoist.DEDUP_CAPACITY = 0
                    use_graph, failed = False, True
                    self.stats["fallbacks"] += 1
                    GRAPH_STATS["fallbacks"] += 1
                    self.stats.setdefault("fallback_errors", []).append(f"{type(ex).__name__}: {str(ex)[:300]}")
                    print(f"[RFD3_CUDAGRAPH] WARNING: Could not record a CUDA graph, so this batch will run without one. {type(ex).__name__}: {ex}", file=sys.stderr)
                    self.entry = None
                    _set_phase(None)
                    _STATE["entry"] = None
                if failed:
                    gc.collect()
            if use_graph:
                entry.x_in.copy_(X_noisy_L)
                entry.t_in.copy_(t_D)
                entry.graph.replay()
                X_denoised_L = entry.x_out.clone()
                outs_logits = entry.logits_out.clone()
                outs_idx = entry.idx_out.clone()
            else:
                def denoise():
                    # Skip torch.compile after a failure, since it may be the cause.
                    with torch.compiler.set_stance("force_eager") if failed and COMPILE else contextlib.nullcontext():
                        return diffusion_module(X_noisy_L=X_noisy_L, t=t_D, f=f, n_recycle=s.n_recycle, **initializer_outputs)

                try:
                    outs = denoise()
                except Exception as ex:
                    if failed or not COMPILE or is_oom(ex) or not isinstance(ex, torch._dynamo.exc.TorchDynamoException):
                        raise
                    failed = True
                    print(f"[RFD3_COMPILE] WARNING: torch.compile failed, so this batch will run without it. {type(ex).__name__}: {ex}", file=sys.stderr)
                    outs = denoise()
                X_denoised_L = outs["X_L"]
                outs_logits = outs["sequence_logits_I"]
                outs_idx = outs["sequence_indices_I"]

            delta_L = (X_noisy_L - X_denoised_L) / t_hat
            d_t = c_t - t_hat
            p_store.append(torch.softmax(outs_logits, dim=-1))
            X_L = X_noisy_L + step_scale * d_t * delta_L
            X_noisy_L_scaled = s.sigma_data * X_noisy_L / torch.sqrt(t_hat**2 + s.sigma_data**2)
            X_noisy_L_traj.append(X_noisy_L_scaled)
            X_denoised_L_traj.append(X_denoised_L)
            t_hats.append(t_hat)

        if entry is not None and bool(entry.dup_acc.item()):
            raise AssertionError("Tensor has duplicate elements along the last dimension (attention indices).")
        # Final motif reinsertion and alignment follow upstream's inference_sampler.py:337-351.
        if realign and torch.any(is_motif_atom_with_fixed_coord):
            X_L, _ = centre_random_augment_around_motif(X_L, coord_atom_lvl_to_be_noised, is_motif_atom_with_fixed_coord, reinsert_motif=s.insert_motif_at_end)
            X_L = weighted_rigid_align(coord_atom_lvl_to_be_noised, X_L, X_exists_L=is_motif_atom_with_fixed_coord)
        for p in p_store:
            p = p.cpu()
            sequence_entropy_traj.append(-torch.sum(p * torch.log(p + 1e-10), dim=-1))
        if entry is not None and entry.static_f is not None and "attn_indices" in entry.static_f:
            f["attn_indices"] = entry.static_f["attn_indices"]
        return dict(X_L=X_L, X_noisy_L_traj=X_noisy_L_traj, X_denoised_L_traj=X_denoised_L_traj, t_hats=t_hats,
                    sequence_logits_I=outs_logits, sequence_indices_I=outs_idx, sequence_entropy_traj=sequence_entropy_traj)


def install(conditional_sampler):
    conditional_sampler.graph_sampler = SampleDiffusionWithMotifGraph(conditional_sampler.sampler)
    GRAPH_STATS["installs"] += 1
    return conditional_sampler
