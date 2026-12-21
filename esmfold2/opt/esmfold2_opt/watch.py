# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fall back to upstream's code when user code has changed the model.

The optimizations can miss such changes.
"""

import contextlib
import functools
import gc
import inspect
import operator
import os
import sys
import threading
import traceback
import types
import weakref

from opt_core import gates, lost, model_changes
from opt_core.oom import is_oom

from . import report

UPSTREAM = ("transformers.models.esmfold2.", "transformers.models.esmc.")
KNOWN_CODE = ("transformers.", "transformer_engine.", "esmfold2_opt.", "ef2_")
TABLES = ("__dict__", "_forward_pre_hooks", "_forward_hooks")
# Patches that stay in place when upstream's code runs.
# One fetches weights that `big` mode keeps on the host, and two fix upstream issues.
KEPT = ("_compute_lm_hidden_states", "_fused_pair_bias", "maybe_apply_msa_column_masking")
# The kit's kernels stand in for these functions of `torch` and of `torch.nn.functional`.
TORCH_OPS = ("einsum", "matmul", "bmm", "softmax", "sigmoid", "rand", "rand_like", "randn", "randn_like")
LAYER_OPS = (
    "linear", "silu", "gelu", "relu", "layer_norm", "rms_norm", "softmax", "dropout", "scaled_dot_product_attention",
)
# Prefixes of the kit's own attributes on a layer.
OWN_NAMES = (
    "_kit_", "_opt_core_", "_ef2opt_", "_ef2msa", "_dit_", "_katom_", "_mk_", "_pair_v2_", "_transition_cute_", "_w4_",
)
ABSENT = ...  # Unlike object(), Ellipsis keeps its identity under deepcopy.
_SHARED = []  # (owner, name, upstream's value, kit's value), oldest first.
_MODELS = weakref.WeakSet()
_TURN = threading.RLock()
_STATE = {"original": False, "owners": (), "code": [], "users_code": False}
# A forked process can't use CUDA, so it must not free a model that the script has dropped.
os.register_at_fork(after_in_child=lambda: _STATE.update(inherited=[*_MODELS]))


@functools.cache
def _say(what: str) -> None:
    print(
        f"[esmfold2-opt] WARNING: running the original ESMFold2 code because {what}. This is slower, may need "
        "more memory and may give different results than usual.",
        file=sys.stderr,
        flush=True,
    )


def _differences(before: dict, after) -> list:
    pairs = ((name, before.get(name, ABSENT), after.get(name, ABSENT)) for name in {**before, **after})
    return [(name, theirs, ours) for name, theirs, ours in pairs if theirs is not ours]


def _replace(owner, name, old, new) -> bool:
    if (owner if isinstance(owner, dict) else vars(owner)).get(name, ABSENT) is not old:
        return False
    if isinstance(owner, dict):
        owner.pop(name) if new is ABSENT else owner.update({name: new})
    else:
        delattr(owner, name) if new is ABSENT else setattr(owner, name, new)
    return True


@contextlib.contextmanager
def _original(model):
    """Temporarily undo the kit's patches."""
    own = [
        (getattr(layer, table), *patch)
        for layer in model.modules()
        for table, *patch in vars(layer).get("_kit_patches", ())
    ]
    with contextlib.ExitStack() as undo:
        for owner, name, theirs, ours in reversed(_SHARED + own):
            if _replace(owner, name, ours, theirs):
                undo.callback(_replace, owner, name, theirs, ours)
        undo.callback(_STATE.update, original=False)
        _STATE["original"] = True
        yield


def _in_first_step() -> bool:
    """Return whether the kit's sampler is filling the buffers that its later steps read."""
    callers = {frame.f_code.co_name for frame, _ in traceback.walk_stack(sys._getframe(1))}
    return sys.modules["ef2_opt"]._PB_EPOCH["filling"] and bool(callers & {"_sample_dit", "_sample_v2"})


def _stepping_aside(model, layer, name, theirs, ours):
    """Wrap the kit's method to run upstream's code while the kit's patches are undone.

    This also handles user wrappers that still call the kit's method.
    """
    is_bound, torch = getattr(ours, "__self__", None) is layer, sys.modules["torch"]
    handles, capturing = torch.utils.hooks.RemovableHandle, torch.cuda.is_current_stream_capturing

    @functools.wraps(getattr(ours, "__func__", ours))
    def method(self, *args, **kwargs):
        if model._kit_checked != handles.next_id and self is layer and not _STATE["original"]:
            # A hook was added since the last check, as during a fold.
            # With gradients, backward would rerun these two with the kit on, so they stay as they are.
            recomputed = name in ("forward", "_run_one_loop") and torch.is_grad_enabled()
            busy = recomputed or model.device.type == "cuda" and capturing() or _in_first_step()
            if not busy and (found := model._kit_changes(model)):
                _say(found[0])
                sys.modules["ef2_opt"]._PB_EPOCH["filling"] = False  # A cache that upstream fills isn't the kit's.
                with _original(model):
                    return method(self, *args, **kwargs)
        if not _STATE["original"]:
            return ours.__func__(self, *args, **kwargs) if is_bound else ours(*args, **kwargs)
        if theirs is ABSENT:  # Unlike passing `self`, this also works for a static method.
            return inspect.getattr_static(type(self), name).__get__(self, type(self))(*args, **kwargs)
        return theirs(*args, **kwargs)

    return types.MethodType(method, layer)


def _state_for_a_copy(layer: weakref.ref, patches: list) -> dict:
    """Return a layer's state without the kit's patches, graphs and caches. A copy gets its own at its first fold."""
    state = type(layer()).__getstate__(layer())
    if (streamer := state.get("_ef2xl_streamer")) and streamer.where != "cuda":
        streamer.reload_to_device()  # `big` mode had moved the language model to the host.
        layer()._ef2xl_streamer = None  # Its host copies would miss later edits.
    state |= {table: state[table].copy() for table, *_ in patches if table in state}
    for table, name, theirs, ours in patches:
        if ours is not ABSENT:  # Don't restore an attribute that has become a submodule, as `_fused_swiglu` does.
            _replace(state.get(table, state), name, ours, theirs)
    return {name: value for name, value in state.items() if not name.startswith(("__getstate__", *OWN_NAMES))}


def begin(model):
    """Call before installing optimizations, and call the returned function after."""
    free_deleted()
    modules = [module for name, module in list(sys.modules.items()) if name.startswith(UPSTREAM)]
    classes = {
        x
        for module in modules
        for x in vars(module).values()
        if isinstance(x, type) and x.__module__.startswith(UPSTREAM)
    }
    _STATE["owners"] = *modules, *classes
    shared = [(owner, dict(vars(owner))) for owner in _STATE["owners"]]
    layers = [(layer, table, dict(getattr(layer, table))) for layer in model.modules() for table in TABLES]

    def finish(*failures: str) -> None:
        replaced = []
        for owner, before in shared:
            for name, theirs, ours in _differences(before, vars(owner)):
                if name not in KEPT and (theirs is not ABSENT or isinstance(owner, type)):
                    if failures and any(patch[0] is owner and patch[1] == name for patch in _SHARED):
                        _replace(owner, name, ours, theirs)  # A failed setup must not change an earlier model's patch.
                    else:
                        _SHARED.append((owner, name, theirs, ours))
        patches = [
            (layer, table, *patch)
            for layer, table, before in layers
            for patch in _differences(before, getattr(layer, table))
        ]
        for layer, table, name, theirs, ours in patches:
            if table == "__dict__" and callable(ours) and hasattr(type(layer), name):
                if (layer, name) != (model, "forward"):  # The float16 wrapper still calls this forward.
                    replaced += theirs, getattr(type(layer), name)
                ours = vars(layer)[name] = _stepping_aside(model, layer, name, theirs, ours)
            vars(layer).setdefault("_kit_patches", []).append((table, name, theirs, ours))
        homes = {
            f.__globals__.get("__name__", "")
            for f in (*replaced, *(patch[2] for patch in _SHARED))
            if isinstance(f, (types.FunctionType, types.MethodType))
        }
        known = all(home.startswith(("torch.", "opt_core.", *KNOWN_CODE)) for home in homes)
        _guard(model, not known or any(isinstance(f, functools.partial) for f in replaced), [*failures])
        denoiser = model.structure_head.diffusion_module
        if getattr(model.structure_head, "_ef2opt_pb_epoch_wrapped", False) and _is_known(denoiser.forward):
            _guard_denoiser(model, denoiser)
        for cls in classes:
            if "load_esmc" in vars(cls):
                _guard_others(cls)
        made = {layer: [] for layer, _, _ in layers}  # Unlike `patches`, this includes the guards.
        for layer, table, before in layers:
            made[layer] += [(table, *patch) for patch in _differences(before, getattr(layer, table))]
        for layer, own in made.items():
            layer.__getstate__ = functools.partial(_state_for_a_copy, weakref.ref(layer), own)
        _hold_weakly(model)

    return finish


def free_deleted() -> None:
    """Free the models that a script has deleted, which reference cycles keep until Python's collector runs."""
    if _MODELS:
        gc.collect()
        gc.collect()  # In `big` mode, the language model is released only once its model has been freed.


def _hold_weakly(model) -> None:
    """Let a script free `model`, by making the kit's lists of its layers weak."""
    from .stack import _CONFIGURED

    layers = {*map(id, model.modules())}
    tables = [vars(module) for name, module in list(sys.modules.items()) if name.startswith("ef2_")]
    tables = [table for table in tables if "/opt/forward/" in (table.get("__file__") or "")]
    tables += [table[name] for table in tables for name in ("_STATE", "_MODE") if name in table]

    def forget(held: list, gone) -> None:
        held[:] = [x for x in held if x is not gone]

    def release() -> None:
        table = lambda module, name: getattr(sys.modules.get(module), name, {})
        # A pool can't be reused after its last graph, and other models' graphs may share it.
        table("ef2_opt", "_POOL")["handle"] = table("ef2_opt", "_SAMPLER_POOL")["handle"] = None
        table("ef2_dit", "_CFG")["_pool"] = None
        table("ef2_opt", "_MODE").update(capture_failed=True, sig=None)
        table("ef2_xl", "_X4_STATE")["streamer"] = None
        packed = table("ef2_w4", "_TX").get("wcache", {})
        for key in [key for key in packed if key[0] in layers]:
            del packed[key]
        report.cache_clear()

    for held in (x for table in tables for x in table.values() if type(x) is list):
        held[:] = [
            weakref.proxy(x, functools.partial(forget, held)) if id(x) in layers else x
            for x in held
            if not (type(x) is tuple and x and id(x[0]) in layers)  # These records serve only to uninstall.
        ]
    _MODELS.update([model, *model.children()])  # The language model can outlive the model.
    weakref.finalize(model, _CONFIGURED.pop, id(model), None).atexit = False
    weakref.finalize(model, release).atexit = False


def _is_known(function) -> bool:
    return getattr(function, "__globals__", {}).get("__name__", "").startswith(KNOWN_CODE)


def _guard_denoiser(model, denoiser) -> None:
    """Run upstream's code for a call that skipped the denoiser's hooks, or whose cache a script filled."""
    own = vars(denoiser).get("forward")

    def ours(self, *args, **kwargs):
        if getattr(own, "__self__", None) is denoiser:
            return own.__func__(self, *args, **kwargs)
        return own(*args, **kwargs) if own else type(self).forward(self, *args, **kwargs)

    @functools.wraps(type(denoiser).forward)
    def forward(self, *args, **kwargs):
        if sys.modules["ef2_opt"]._PB_EPOCH.pop("vetted", False) or _STATE["original"] or self is not denoiser:
            return ours(self, *args, **kwargs)
        _say("a script called the denoiser's forward() directly, or filled its cache")
        with gates.wait_for(_TURN), _original(model):
            return ours(self, *args, **kwargs)

    denoiser.forward, denoiser._kit_guarded = types.MethodType(forward, denoiser), True


@functools.cache
def _guard_others(cls) -> None:
    """Run upstream's code for a model that the kit hasn't set up, as the patches of classes would reach it too."""
    from .stack import _CONFIGURED

    def call(self, *args, **kwargs):
        with gates.wait_for(_TURN), contextlib.ExitStack() as stack:
            if not (_STATE["original"] or "_kit_patches" in vars(self) or id(self) in _CONFIGURED):
                _say("this model has not been through fold(), or is not on the first model's GPU")
                stack.enter_context(_original(self))
            return theirs(self, *args, **kwargs)

    theirs, cls.__call__ = cls.__call__, call


def _weights(model) -> list:
    return [weakref.ref(w) for w in model.parameters() if not w.is_inference()]


def _versions(model, weights: list) -> list:
    return [id(model._esmc), *(getattr(w(), "_version", None) for w in weights)]


def _forget_language_model(model) -> None:
    report.cache_clear()
    if (streamer := getattr(model._esmc, "_ef2xl_streamer", None)) and streamer.where == "cuda":
        streamer.unhook()
        model._esmc._ef2xl_streamer = None


def _same_weights(old, new) -> bool:
    if type(new) is not type(old) or any(
        m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m) for m in (old, new)
    ):
        return False
    return all(a.device == b.device and a.equal(b) for a, b in zip(old.parameters(), new.parameters()))


def _by_the_user(value) -> bool:
    """Return whether `value` is a function from outside Python, its installed packages and the kit."""
    if isinstance(value, (staticmethod, classmethod, types.MethodType, functools.partial)):
        return _by_the_user(value.func if isinstance(value, functools.partial) else value.__func__)
    if not isinstance(value, types.FunctionType):
        return False
    home, file = (value.__globals__.get(key) or "" for key in ("__name__", "__file__"))
    libraries = ("torch.", "flash_attn.", "xformers.", "cuequivariance", "opt_core.", "namedtuple_", *KNOWN_CODE)
    known = home.startswith(libraries) or "-packages" in file
    return not (known or home.partition(".")[0] in sys.stdlib_module_names) or _by_the_user(
        vars(value).get("__wrapped__")
    )


def _users_code() -> bool:
    """Return whether user code stands in for one of upstream's functions or methods, or one of PyTorch's."""
    torch = sys.modules["torch"]
    ops = [(torch, name) for name in TORCH_OPS] + [(torch.nn.functional, name) for name in LAYER_OPS]
    code = [getattr(*op) for op in ops] + [value for owner in _STATE["owners"] for value in vars(owner).values()]
    if len(code) != len(_STATE["code"]) or not all(map(operator.is_, code, _STATE["code"])):
        swapped = any(_by_the_user(f) or getattr(f, "__name__", "") != name for f, (_, name) in zip(code, ops))
        replaced = any(
            _by_the_user(value) and f"{name}(" in inspect.getsource(inspect.getmodule(owner))
            for owner in _STATE["owners"]
            for name, value in vars(owner).items()
            if name not in ("__init__", "from_pretrained", "load_esmc")
            and (owner.__name__, name) != ("ESMFold2Model", "forward")
        )
        _STATE.update(code=code, users_code=swapped or replaced)
    return _STATE["users_code"]


def _changed(tables=(), names=(), values=()) -> bool:
    now = [*map(dict.get, tables, names)]
    return any(map(operator.is_not, now, values)) and any(type(a) is not type(b) or a != b for a, b in zip(now, values))


def kernel_failed(error: Exception, allow_fault: bool = False) -> bool:
    """Return whether `error` came from one of the kit's kernels or CUDA graphs, and left the GPU usable.

    With `allow_fault`, an error in Triton counts even if this process can no longer use the GPU.
    """
    from opt_core.lost import raise_if_from_a_signal

    try:
        raise_if_from_a_signal(error)
    except BaseException:
        error = None  # Break a cycle that would keep the interrupted fold's tensors alive.
        raise
    homes = [frame.f_globals.get("__name__", "") for frame, _ in traceback.walk_tb(error.__traceback__)]
    ours = ("triton.", "opt_core.kernels.", "opt_core.mem.rowpair.trimul_fused", "ef2_nvjit", "torch.cuda.graphs")
    if is_oom(error) or not any(home.startswith(ours) for home in homes):
        return False
    with contextlib.suppress(Exception):
        sys.modules["torch"].cuda.synchronize()  # Raises after a GPU fault.
        return True
    return allow_fault and any(home.startswith("triton.") for home in homes)


def _guard(model, hides_code: bool, failures: list) -> None:
    own_forward, device, weights = vars(model).get("forward"), model.device, _weights(model)
    versions = _versions(model, weights)
    copies = [
        (layer._modules, layer._fused_swiglu)
        for layer in model.modules()
        if layer._modules.get("_fused_swiglu") is not None
    ]
    settings = [
        (vars(layer), name, value)
        for path, layer in model.named_modules()
        if path not in ("", "structure_head") and not path.startswith("_esmc")  # No kernel or graph holds theirs.
        for name, value in vars(layer).items()
        if type(value) in (bool, int, float, str) and not name.startswith(("_", "training"))
    ]
    settings = [*zip(*settings)]

    def changes(self) -> list:
        # Restore the original `_fused_swiglu` modules after `set_kernel_backend("fused")`, since
        # existing graphs still use them.
        for children, old in copies:
            if (new := children.get("_fused_swiglu")) is not old and _same_weights(old, new):
                children["_fused_swiglu"] = old
        found = [
            what
            for what, _ in model_changes.found(self, KNOWN_CODE, unwatched=("_esmc.",), suspect=("torch.nn.utils.",))
        ]
        denoiser = getattr(self.structure_head, "diffusion_module", self)
        swapped = "_kit_guarded" in vars(denoiser) and not _is_known(type(denoiser).forward)
        found += ["a layer uses custom code"] * (hides_code or swapped or _users_code())
        found += ["a layer's setting was changed"] * _changed(*settings)
        found += ["the model was moved to another device"] * (self.device != device) + failures
        self._kit_checked = None if found else sys.modules["torch"].utils.hooks.RemovableHandle.next_id
        return found

    def run(self, args, kwargs):
        # Call with `self` so deep copies use their own weights.
        if getattr(own_forward, "__self__", None) is model:
            return own_forward.__func__(self, *args, **kwargs)
        return own_forward(*args, **kwargs) if own_forward else type(self).forward(self, *args, **kwargs)

    def run_or_fall_back(self, args, kwargs):
        from .stack import status, warn_of_refusals

        torch = sys.modules["torch"]
        host_draws, device_draws = torch.get_rng_state(), torch.cuda.get_rng_state()
        try:
            output = run(self, args, kwargs)
        except Exception as error:
            if not kernel_failed(error):
                raise
            why = f"one of the kit's kernels failed ({type(error).__name__}: {str(error).strip()[:200]})"
        else:
            warn_of_refusals(status().get("mode"))
            return output
        _say(why)
        sys.modules["ef2_opt"].drop_graphs_before_a_configure()
        torch.set_rng_state(host_draws)
        torch.cuda.set_rng_state(device_draws)
        with _original(self):
            output = run(self, args, kwargs)
        failures.append(why)  # Give up on the kit only now that upstream's code has succeeded.
        return output

    @functools.wraps(type(model).forward)
    def forward(self, *args, **kwargs):
        with gates.wait_for(_TURN), contextlib.ExitStack() as stack:
            stack.callback(len, [*_MODELS])  # Keep all models during a fold, as freeing a graph spoils a capture.
            if self.device.type == "cuda":  # Kernels and CUDA graphs use the current GPU, so select the model's.
                stack.enter_context(sys.modules["torch"].cuda.device(self.device))
            found = not _STATE["original"] and changes(self)
            written = _versions(self, weights) != versions
            # Weights written in place are repacked even if unchanged, freeing buffers that captured graphs read.
            if written and (graphs := sys.modules.get("ef2_opt")):
                graphs.drop_graphs_before_a_configure()
            if found or written:
                _forget_language_model(self)
                weights[:] = _weights(self)
                versions[:] = _versions(self, weights)
            if found:
                _say(found[0])
                stack.enter_context(_original(self))
            if _STATE["original"] or self.device.type != "cuda":
                return run(self, args, kwargs)
            return lost.interruptible(run_or_fall_back)(self, args, kwargs)

    changes(model)  # Called for its side effect of recording the weights.
    model.forward, model._kit_changes = types.MethodType(forward, model), changes
