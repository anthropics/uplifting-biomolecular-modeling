"""Hook the optimization kit into the cookbook's binder design module.

The hooks are installed after the module is imported, for every mode but `off`. No cookbook file
is edited.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import operator
import os
import textwrap
import types
import warnings
import weakref
from pathlib import Path
from typing import List, Optional

BIG_CHUNK_SIZE = 64  # Pair-stack chunk size for the inversion models in `fast` and `big`.
POOL_MAX_TOKENS = 256  # Max tokens for the trunk CUDA-graph pool.
TRUNK_POOL_SLOTS = 2  # One slot per grad-enabled trunk pass of a design step.
TRUNK_PASSES = 2  # Grad-enabled trunk passes per design step.
FEATURE_CACHE_MAX = 4096  # Max feature cache entries. The cache is cleared when exceeded.
GUARD_VAR, PPPL_VAR = "EF2_FAST_KIT_GUARD", "EF2_FAST_KIT_PPPL"
HOOKS = (
    "prepare_esmfold2_tensors",
    "ESMFold2Design._enable_fast_kit",
    "ESMFold2Design.design",
    "fold_and_get_distogram",
    "compute_esmc_pseudoperplexity_nll",
    "build_gradient_mask",
)
NAME = "design_kit"
SOURCE = "opt/ef2inv_opt/fastkit.py: applies the kit's optimizations to the original script at run time"
KIT_SWITCHES = ("exact", "agk3", "big")  # Accepted `kit_switch` values. `agk3` is the `fast` mode.
CHUNK_PINNED = "pinned"  # Sentinel for keeping the chunk size chosen at load time.
LEVERS_OFF_VAR = "MODEL_OPT_LEVERS_OFF"  # Comma-separated names of optimizations to disable.

# Allowed values of a mode's `ckpt` setting.
CKPT_RULES = ("budget", "floor")
# Optimizations that a mode may list in `mode_off`.
MODE_OFF_LEVERS = (
    "ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph", "ef2_sampler_graph", "ef2_pairbias_attn",
    "ef2_esmc_overlap", "ef2_loop_pppl", "ef2_loop_prep", "ef2_lazy_structure", "ef2_fused_ln", "ef2_esmc_rope",
)
COMPOSITION = {
    "exact": {
        "trimul": "stock",
        "transition": None,
        "transition_fwd": None,
        "chunk": CHUNK_PINNED,
        "ckpt": "budget",
        "pool": True,
        "mode_off": (),
        "bf16_confidence": False,
        "nosave_fwd": None,
    },
    # The `fast` mode.
    "agk3": {
        "trimul": "fused",
        "transition": "refround_lean",
        "transition_fwd": "t16",
        "chunk": BIG_CHUNK_SIZE,
        "ckpt": "budget",
        "pool": True,
        "mode_off": (),
        "bf16_confidence": True,
        "nosave_fwd": "fast",
    },
}
BIG_MODE_OFF: tuple = (
    "ef2_esmc_overlap",
    "ef2_pairbias_attn",
    "ef2_sampler_graph",
    "ef2_esmc_graph",
    "ef2_esmc_hoist",
    "ef2_pppl_graph",
)
# `big` is `fast` with full checkpointing, no trunk graph pool and fewer optimizations.
COMPOSITION["big"] = {**COMPOSITION["agk3"], "ckpt": "floor", "pool": False, "mode_off": BIG_MODE_OFF}
TRANSITION_FWD_KERNELS = (None, "t16")
KD3_GEMMSWIGLU = "ef2_kd3_gemmswiglu"
TRIMUL_KERNELS = ("stock", "bmm2", "fused")
# Maps an optimization to the ones it depends on.
REQUIRES = {
    "ef2_loop_pppl": ("ef2_loop_prep",),
    "ef2_esmc_overlap": ("ef2_loop_pppl",),
    "ef2_fused_ln": ("agk_transition",),
    "ef2_t16_transition": ("agk_transition",),
    "ef2_kd3_gemmswiglu": ("agk_transition",),
}
CRITIC_LEVER = "critic_switches"
COMPILE_LEVER = "compile"  # Accepted in `MODEL_OPT_LEVERS_OFF` but ignored, since the kit adds no torch.compile.


def compile_word(asked: bool = False) -> str:
    """Return the `compile=` value to report."""
    return "stock:not_kit_added" if asked else "stock"


class LeversOffError(ValueError):
    """Raised when `MODEL_OPT_LEVERS_OFF` names an unknown optimization or one this mode does not enable."""


def levers_of(mode_or_kit) -> List[str]:
    """Return the optimization names that a mode or `kit_switch` value enables."""
    kit = getattr(mode_or_kit, "kit_switch", mode_or_kit)
    if kit not in COMPOSITION:
        return []
    c = COMPOSITION[kit]
    names = ["ef2_loop_prep", "ef2_loop_pppl", "ef2_esmc_overlap"]
    names += ["ef2_fused_ln"] if c["transition"] else []
    names += ["cueq_tiles", "ef2_esmc_rope"]
    names += ["chunk"] if c["chunk"] != CHUNK_PINNED else []
    names += ["agk_transition"] if c["transition"] else []
    names += ["ef2_t16_transition"] if c.get("transition_fwd") else []
    names += [KD3_GEMMSWIGLU] if c["transition"] == "refround_lean" else []
    names += ["trimul"] if c["trimul"] in ("fused", "bmm2") else []
    names += ["ef2_trimul_nosave"] if c["nosave_fwd"] else []
    names += ["skip_unused_confidence", "ef2_lazy_structure"]
    names += ["ef2_bf16_confidence"] if c["bf16_confidence"] else []
    names += ["ef2_pairbias_attn", "ef2_sampler_graph", "ef2_bwd_ckpt"]
    names += ["ef2_stepgraph"] if c["pool"] else []
    names += ["ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph", "featurisation_cache"]
    if any(getattr(mode_or_kit, a, "shipped") != "shipped" for a in ("critic_chunk_size", "critic_kernel_backend")):
        names += [CRITIC_LEVER]
    return [n for n in names if n not in c["mode_off"]]


def mode_off(kit: str) -> tuple:
    """Validate and return the optimizations that `kit` turns off."""
    names = tuple(COMPOSITION[kit]["mode_off"]) if kit in COMPOSITION else ()
    unknown = [n for n in names if n not in MODE_OFF_LEVERS]
    if unknown:
        raise ValueError(
            f"fastkit.COMPOSITION[{kit!r}]['mode_off'] includes {unknown}, but a mode can only "
            f"turn off {MODE_OFF_LEVERS}"
        )
    orphans = [n for n, needs in REQUIRES.items() if n not in names and any(d in names for d in needs)]
    if orphans:
        raise ValueError(
            f"fastkit.COMPOSITION[{kit!r}]['mode_off'] must also include {orphans}, because it turns off a "
            f"prerequisite (REQUIRES {REQUIRES})"
        )
    return names


def resolve_levers_off(value: Optional[str], mode_or_kit) -> dict:
    """Resolve `MODEL_OPT_LEVERS_OFF` into the optimizations to disable, with their dependents."""
    asked = [w.strip() for w in (value or "").split(",") if w.strip()]
    composed = levers_of(mode_or_kit)
    out = {"asked": asked, "off": [], "chained": {}}
    if COMPILE_LEVER in asked:
        asked[:] = [n for n in asked if n != COMPILE_LEVER]
        out["compile"] = compile_word(True)
    if not asked:
        return out
    vocabulary = set().union(*(levers_of(k) for k in KIT_SWITCHES)) | {CRITIC_LEVER}
    unknown = [n for n in asked if n not in vocabulary]
    if unknown:
        raise LeversOffError(
            f"{LEVERS_OFF_VAR}: unknown optimization(s) {','.join(unknown)}. This mode has {','.join(composed)}"
        )
    foreign = [n for n in asked if n not in composed]
    if foreign:
        raise LeversOffError(
            f"{LEVERS_OFF_VAR}: this mode does not use {','.join(foreign)}. It has {','.join(composed)}"
        )
    off = set(asked)
    grew = True
    while grew:
        grew = False
        for name, needs in REQUIRES.items():
            if name in composed and name not in off and any(d in off for d in needs):
                off.add(name)
                out["chained"][name] = next(d for d in needs if d in off)
                grew = True
    out["off"] = [n for n in composed if n in off]
    return out


def user_switches_of(BD) -> dict:
    return dict(getattr(BD, "_USER_SWITCHES", None) or {})


def _switch_word(v) -> str:
    return "none" if v is None else str(v)


def ablated(BD, name: str) -> bool:
    return name in (getattr(BD, "_LEVERS_OFF", None) or ())


def _arguments(sig: inspect.Signature, args: tuple, kw: dict) -> dict:
    b = sig.bind(*args, **kw)
    b.apply_defaults()
    out = dict(b.arguments)
    for prm in sig.parameters.values():
        if prm.kind is inspect.Parameter.VAR_KEYWORD:
            out.update(out.pop(prm.name, {}) or {})
    return out


def is_design_fold(kw: dict) -> bool:
    """Return True unless this is a critic fold that computes confidence."""
    return not (bool(kw.get("calculate_confidence", False)) and kw.get("num_loops", 0) == 3)


def complex_tokens(
    BD,
    *,
    target_name: str,
    target_sequence: Optional[str],
    binder_name: Optional[str],
    binder_sequence: Optional[str],
    seed: int,
) -> int:
    """Return the token count of the target and binder complex."""
    tseq = target_sequence if target_sequence is not None else BD.TARGET_SEQUENCES[target_name]
    blen = (
        len(binder_sequence)
        if binder_sequence is not None
        else len(BD.BINDER_PROMPT_FACTORIES[binder_name].sample(seed=seed))
    )
    return len(tseq.replace("|", "")) + blen


def fold_models(app) -> List[object]:
    """Return each distinct ESMFold2 model held by the app, critics included."""
    out, seen = [], set()
    for attr in sorted(vars(app)) if app is not None else []:
        d = getattr(app, attr)
        if (
            not isinstance(d, dict)
            or not d
            or not all(hasattr(m, "set_kernel_backend") and hasattr(m, "set_chunk_size") for m in d.values())
        ):
            continue
        for name in sorted(d):
            if id(d[name]) not in seen:
                seen.add(id(d[name]))
                out.append(d[name])
    return out


def esmc_trunks(app) -> List[object]:
    out, seen = [], set()
    for holder in fold_models(app) + [getattr(app, "esmc_model", None)]:
        e = getattr(holder, "_esmc", None) or getattr(holder, "esmc", None)
        if e is not None and id(e) not in seen:
            seen.add(id(e))
            out.append(holder)
    return out


def trunk_pool_wanted(kit: str, n_tokens: int) -> bool:
    """Return True if the trunk graph pool applies at this size."""
    return bool(COMPOSITION[kit]["pool"]) and int(n_tokens) <= POOL_MAX_TOKENS


def pool_word(kit: str, n_tokens: int, is_ablated: bool = False) -> str:
    if is_ablated and COMPOSITION[kit]["pool"]:
        return "none (ablated)"
    if trunk_pool_wanted(kit, n_tokens):
        return f"{TRUNK_POOL_SLOTS} slots"
    return "none" if not COMPOSITION[kit]["pool"] else f"none above {POOL_MAX_TOKENS} tokens"


def ckpt_floor(kit: str) -> bool:
    """Return True if the mode always checkpoints every pair block."""
    rule = COMPOSITION[kit]["ckpt"]
    if rule not in CKPT_RULES:
        raise ValueError(f"fastkit.COMPOSITION[{kit!r}]['ckpt'] = {rule!r} is not one of {CKPT_RULES}")
    return rule == "floor"


def _install_fold_guard(BD) -> None:
    """Wrap `fold_and_get_distogram` to check global numeric state between steps, and ESMC outside a design."""
    if getattr(BD.fold_and_get_distogram, "_ef2_fold_guard", False):
        return
    inner = BD.fold_and_get_distogram

    @functools.wraps(inner)
    def fold_and_get_distogram(model, *args, **kw):
        if BD._STATE_GUARD is not None and is_design_fold(kw):
            if BD._design_folds > 0:
                BD._STATE_GUARD.check(f"end of design step {BD._design_folds - 1}")
            BD._design_folds += 1
        if not all(watch.check() for watch in _watches(BD)):
            _drop_esmc_results(BD)
        return inner(model, *args, **kw)

    fold_and_get_distogram._ef2_fold_guard = True
    BD.fold_and_get_distogram = fold_and_get_distogram


def _copy_states(module, args, out):
    """Give a script copies of ESMC's outputs, since the next call overwrites the kit's buffers."""
    if isinstance(out, dict) and not getattr(out.get("hidden_states"), "requires_grad", True):
        return type(out)(**{name: value.clone() if hasattr(value, "clone") else value for name, value in out.items()})


def _lm_pools_resident(model, esmc_model) -> bool:
    import ef2_pppl_graph

    eeg = getattr(getattr(model, "_esmc", None), "_eeg", None)
    st = ef2_pppl_graph.stats(esmc_model)
    return bool(eeg is not None and getattr(eeg, "entries", None)) and bool(st and st.get("entries"))


def _hoist_resident(model) -> bool:
    import ef2_esmc_hoist

    st = ef2_esmc_hoist.stats(model)
    return bool(st and st.get("entries"))


def hoist_word() -> str:
    import ef2_esmc_hoist

    proven, sm = ef2_esmc_hoist.cc_route()
    return "on" if proven or sm is None else f"stepped_aside(cc_unproven:{sm})"


def _pool_extra_bytes(n_models: int, n_tokens: int, kernels: str) -> float:
    """Estimate the extra bytes held by the trunk graph pools."""
    import ef2_bwd_ckpt as bc

    transient = (
        bc.TRANSIENT_KEPT_EQUIV * bc.KEPT_BYTES_PER_POS[kernels] * float(n_tokens) ** 2 + bc.TRANSIENT_CONST_BYTES
    )
    return float(n_models * TRUNK_PASSES - 1) * transient


# Maps these upstream functions to the optimization that replaces them.
OWN_VERSIONS = {"fold_and_get_distogram": "ef2_loop_prep", "compute_esmc_pseudoperplexity_nll": "ef2_loop_pppl"}


def _modified(BD, name: str) -> bool:
    """Return whether a function differs from the pinned original."""
    if getattr(BD, "_FROM_COMMAND", False):
        return False
    code = getattr(getattr(BD, name), "__code__", None)
    if code is None or code.co_name != name:
        return True
    try:
        source = textwrap.dedent(inspect.getsource(code))
        pinned = (Path(__file__).parents[2] / "stock/src/cookbook/tutorials/binder_design.py").read_bytes()
    except OSError:  # Without both sources, go by the file that defines it.
        return code.co_filename != inspect.unwrap(BD.ESMFold2Design.design).__code__.co_filename
    return ast.dump(ast.parse(source).body[0]) not in map(ast.dump, ast.parse(pinned).body)


def _fall_back_if_modified(BD, kit: str) -> None:
    """Turn the optimizations off if they would ignore a change to one of these functions."""
    for name, found in BD._AS_FOUND.items():
        if not ablated(BD, OWN_VERSIONS[name]) and (getattr(BD, name, None) is not found or _modified(BD, name)):
            BD._LEVERS_OFF += tuple(lever for lever in levers_of(kit) if lever != "chunk")  # The original chunks too.
            warnings.warn(f"{name} was modified, so the kit runs without its optimizations", RuntimeWarning)
    BD._AS_FOUND = {}  # Check only once, since the kit replaces these functions next.


def enable(self, n_tokens: int, *, BD, kit: str) -> None:
    """Enable the kit on the loaded models for a complex of `n_tokens` tokens."""
    import ef2_autograd_kernels as agk, ef2_state_guard, ef2_trimul, ef2_fused_ln, ef2_bwd_ckpt, ef2_stepgraph, ef2_esmc_graph, ef2_pppl_graph, ef2_kd3_gemmswiglu, ef2_esmc_rope, ef2_esmc_overlap, ef2_loop_prep, ef2_loop_pppl, ef2_lazy_structure, ef2_pairbias_attn, ef2_sampler_graph, ef2_bf16_confidence, ef2_esmc_hoist, ef2_t16_transition, ef2_trimul_nosave

    comp = COMPOSITION[kit]
    _fall_back_if_modified(BD, kit)
    changed = not getattr(BD, "_FROM_COMMAND", False) and _watch_models(BD, self)
    off = tuple(getattr(BD, "_LEVERS_OFF", None) or ())
    if not all(watch.hooks for watch in _watches(BD)):
        off += ("ef2_esmc_graph", "ef2_esmc_hoist", "ef2_pppl_graph")
    moff = mode_off(kit)

    def on(name: str) -> bool:
        return name not in off and name not in moff

    prev = getattr(self, "_fast_kit_tokens", None)
    if prev == n_tokens and not changed:
        BD.logger.info(f'fast kit: {kit} already enabled for {n_tokens} tokens')
        return
    models = list(self.inversion_models.values())
    supported = [m for m in models if all(watch.hooks for watch in _watches(m))]  # The rest keep the original trunk.
    if prev is not None:
        for m in models:
            ef2_stepgraph.disable(m)
        ef2_esmc_graph.release(models[0])
        ef2_esmc_hoist.release(models[0])
        ef2_pppl_graph.release(self.esmc_model)
        ef2_loop_prep.release(BD)
    self._fast_kit_tokens = n_tokens
    if BD._STATE_GUARD is None:  # Snapshot global numeric state before the kit changes anything.
        BD._STATE_GUARD = ef2_state_guard.StateGuard(
            mode=os.environ.get(GUARD_VAR, "assert"), label='after loading the models'
        )
    if on("ef2_loop_prep"):
        ef2_loop_prep.enable(BD)
    if on("ef2_loop_pppl"):
        ef2_loop_pppl.enable(BD)
    if on("ef2_esmc_overlap"):
        ef2_esmc_overlap.enable(BD, esmc_model=self.esmc_model)
    _install_fold_guard(BD)
    esmc = models[0]._esmc
    if not getattr(BD, "_FROM_COMMAND", False) and esmc is not None and not hasattr(esmc, "_ef2_copy_states"):
        esmc._ef2_copy_states = esmc.register_forward_hook(_copy_states)
    # Enable process-wide optimizations before any CUDA graph capture.
    transition = comp["transition"] if on("agk_transition") else None
    trimul = comp["trimul"] if on("trimul") else None
    if transition and on("ef2_fused_ln"):
        ef2_fused_ln.enable()  # agk's frozen-LayerNorm backward helper (row-major operands: tensor-equal to the vendored kernel)
    transition_fwd = comp["transition_fwd"] if (transition and on("ef2_t16_transition")) else None
    if transition_fwd == "t16":
        t16 = ef2_t16_transition.engage()
        if t16["state"] != "on":
            BD._KIT_ASIDE["ef2_t16_transition"] = f"{t16['reason']}"
        BD.logger.info(
            f"fast kit: ef2_t16_transition {t16['state']}"
            + (
                f" ({t16['reason']}: {t16['reason_text']}); using the Triton transition forward instead"
                if t16["state"] != "on"
                else f" (cubin {t16['kernel'].get('cubin')}, canary {t16['kernel'].get('canary')})"
            )
        )
    if transition == "refround_lean" and on(KD3_GEMMSWIGLU):
        if transition_fwd == "t16" and ef2_t16_transition.live():
            BD._KIT_ASIDE[KD3_GEMMSWIGLU] = "t16_serves"
            BD.logger.info(
                f'fast kit: {KD3_GEMMSWIGLU} is not needed on this GPU, because ef2_t16_transition '
                'runs the transition forward'
            )
        else:
            gsw = ef2_kd3_gemmswiglu.engage()
            if gsw["state"] != "on":
                BD._KIT_ASIDE[KD3_GEMMSWIGLU] = f"{gsw['reason']}"
            BD.logger.info(
                f"fast kit: {KD3_GEMMSWIGLU} {gsw['state']}"
                + (
                    f" ({gsw['reason']}: {gsw['reason_text']}); using separate cuBLAS and SwiGLU kernels instead"
                    if gsw["state"] != "on"
                    else f" (tile {gsw['tile']} on {gsw['cc']}); the W12 projection and SwiGLU run as one kernel"
                )
            )
    layers = (layer for m in fold_models(self) for layer in m.modules())
    if any(vars(layer).get("_kernel_backend") == "cuequivariance" for layer in layers):
        import cuequivariance_ops_torch  # noqa: F401  # If its install is broken, fail before the design starts.
    if on("ef2_esmc_rope"):
        for holder in esmc_trunks(self):
            ef2_esmc_rope.enable(holder)
    user_chunk = "chunk_size" in user_switches_of(BD)
    if user_chunk and comp["chunk"] != CHUNK_PINNED and on("chunk"):
        BD._KIT_ASIDE["chunk"] = f"user_chunk_size:{_switch_word(user_switches_of(BD)['chunk_size'])}"
        BD.logger.info(
            f"fast kit: using --chunk-size {_switch_word(user_switches_of(BD)['chunk_size'])} for every model instead "
            f"of this mode's {comp['chunk']}"
        )
    for m in models:
        if comp["chunk"] != CHUNK_PINNED and not user_chunk:
            m.set_chunk_size(comp["chunk"] if on("chunk") else None)
    for m in supported:
        agk.enable(
            m,
            trimul=("bmm2" if trimul == "bmm2" else None),
            transition=transition,
            checkpoint="block",
            transition_fwd=transition_fwd,
        )
        if trimul == "fused" and m.__dict__.get("_ef2_trimul_handle") is None:
            ef2_trimul.enable(m, variant="fused")
        if comp["nosave_fwd"] and on("ef2_trimul_nosave") and m.__dict__.get("_ef2_nosave_handle") is None:
            BD.logger.info(
                ef2_trimul_nosave.describe(ef2_trimul_nosave.enable(m, word=comp["nosave_fwd"], n_tokens=n_tokens))
            )
    for m in models:
        if on("skip_unused_confidence"):
            agk.enable_skip_unused_confidence(m)
        if on("ef2_lazy_structure"):
            ef2_lazy_structure.enable(m)
        if comp["bf16_confidence"] and on("ef2_bf16_confidence"):
            ef2_bf16_confidence.enable(m)
    for m in fold_models(self):
        if on("ef2_pairbias_attn"):
            ef2_pairbias_attn.enable(m, variant="hoist")
        if on("ef2_sampler_graph"):
            ef2_sampler_graph.enable(m)
    pool = trunk_pool_wanted(kit, n_tokens) and on("ef2_stepgraph") and bool(supported)
    lm_graphs = on("ef2_esmc_graph") or (on("ef2_pppl_graph") and os.environ.get(PPPL_VAR, "1") == "1")
    kern = ef2_bwd_ckpt.kernels_of(supported[0]) if pool else None
    binder_len = getattr(BD, "_BINDER_LEN", None)
    binder_kw = (
        {"binder_bytes": binder_len * ef2_bwd_ckpt.BINDER_BYTES_PER_RESIDUE}
        if binder_len and on("ef2_pppl_graph")
        else {}
    )
    extra = (
        (ef2_bwd_ckpt.LM_GRAPH_POOL_BYTES if lm_graphs and not _lm_pools_resident(models[0], self.esmc_model) else 0.0)
        + (_pool_extra_bytes(len(models), n_tokens, kern) if pool else 0.0)
        + (
            ef2_esmc_hoist.POOL_BYTES
            if on("ef2_esmc_hoist") and ef2_esmc_hoist.cc_route()[0] and not _hoist_resident(models[0])
            else 0.0
        )
        + getattr(BD, "_FIX_BYTES", 0)
        + ef2_trimul_nosave.extra_bytes(models[0], n_tokens)
    )
    if on("ef2_bwd_ckpt"):
        for m in supported:
            ef2_bwd_ckpt.enable(
                m,
                n_tokens,
                num_passes=TRUNK_PASSES,
                copies=(len(models) if pool else 1),
                extra_reserved_bytes=extra,
                floor=ckpt_floor(kit),
                verbose=False,
                **binder_kw,
            )
            BD.logger.info(ef2_bwd_ckpt.describe(m))
    else:
        BD.logger.info(
            'fast kit: ef2_bwd_ckpt is turned off, so every pair block is checkpointed (least '
            'memory, most recomputation)'
        )
    if pool:
        for m in supported:
            ef2_stepgraph.enable(m, n_slots=TRUNK_POOL_SLOTS)
    if on("ef2_esmc_graph"):
        ef2_esmc_graph.enable(models[0])
    if on("ef2_esmc_hoist"):
        # Reuse the target's ESMC hidden states. Enable after `ef2_esmc_graph`, which this wraps.
        ef2_esmc_hoist.enable(models[0])
    if os.environ.get(PPPL_VAR, "1") == "1" and on("ef2_pppl_graph"):
        ef2_pppl_graph.enable(self.esmc_model)
    ck = getattr(models[0], "_bwd_ckpt", None)
    ck = ck.get("policy", "block") if ck else "block"
    BD.logger.info(
        f"fast kit: {kit}, checkpoint policy {ck} for {n_tokens} tokens, trunk graph pool "
        f"{pool_word(kit, n_tokens, 'ef2_stepgraph' in off)}, esmc hoist "
        f"{hoist_word() if on('ef2_esmc_hoist') else ('off' if 'ef2_esmc_hoist' in moff else 'ablated')}"
        + (f", off by mode {','.join(moff)}" if moff else "")
        + (f", ablated {','.join(off)}" if off else "")
    )


class _Watch:
    """Turns off a part's optimizations when a user's script changes it, or may need its weights' gradients."""

    in_design = False  # A design needs no gradients for the weights, and is checked only at its start and end.

    def __init__(self, layers, entry_points, disable, supported: bool):
        self.entry_points, self.disable, self.supported = entry_points, disable, supported
        self.layers = list(dict.fromkeys(layers))
        self.parts = [parts for layer in self.layers for parts in (layer._modules, layer._parameters)]
        self.weights = [p for layer in self.layers for p in layer.parameters(recurse=False)]
        self.versioned = [p for p in self.weights if not p.is_inference()]
        self.frozen = not any(p.requires_grad for p in self.weights)
        self.seen = self.state(), self.contents(), supported
        self.hooks = []  # Empty while the optimizations are off.

    def state(self) -> tuple:
        return (
            [id(part) for parts in filter(None, self.parts) for part in parts.values()],
            list(map(operator.attrgetter("_version"), self.versioned)),
            list(map(operator.attrgetter("requires_grad"), self.weights)),
        )

    def contents(self) -> list:
        """Return values that also show edits through `.data`, but take too long to check at every call."""
        import torch

        return [(p.data_ptr(), p.sum(dtype=torch.float32).item()) for p in self.weights]

    def start(self) -> None:
        if not self.supported:
            return self._warn()
        self.hooks = [m.register_forward_pre_hook(self._before_call) for m in self.entry_points]
        if not self.frozen:
            warnings.warn("during a design, the kit treats weights as frozen, so many get no gradient", RuntimeWarning)

    def stop(self) -> None:
        while self.hooks:
            self.hooks.pop().remove()
        self.disable()

    def check(self) -> bool:
        """Return whether the optimizations are still on."""
        if self.hooks and not self.in_design and not (self.frozen and self.state() == self.seen[0]):
            self.stop()
            self._warn()
        return bool(self.hooks)

    def _before_call(self, module, args) -> None:
        self.check()

    def _warn(self) -> None:
        warnings.warn("a model was changed or isn't frozen, so part of it runs without optimizations", RuntimeWarning)


def _layout(block) -> set:
    """Return the name, type, number of weights and dropout rate of each layer that every backend has."""
    layers = [(name, m) for name, m in block.named_modules() if not name.endswith(("._impl", "._fused_swiglu"))]
    return {(name, type(m), len(list(m.parameters(recurse=False))), getattr(m, "_r", 0)) for name, m in layers}


def _watch_trunks(model) -> _Watch:
    import ef2_autograd_kernels as agk, ef2_bwd_ckpt, ef2_stepgraph, ef2_trimul, ef2_trimul_nosave, torch

    trunks = [m for m in model.modules() if isinstance(m, agk.C.FoldingTrunk)]
    layers = [m for trunk in trunks for m in trunk.modules()]

    def disable():
        everything = torch.nn.ModuleList([model, *layers])  # Layers may have been wrapped or taken out since.
        ef2_stepgraph.disable(model)
        ef2_bwd_ckpt.disable(model)
        ef2_trimul_nosave.disable(model)
        ef2_trimul_nosave.disable(everything)
        if getattr(vars(model).get("_ef2_trimul_handle"), "variant", None) == "fused":
            ef2_trimul.disable(model)
        for m in everything.modules():
            vars(m).pop("_agk_cfg", None)
            if "_ef2_trimul_orig_forward" in vars(m):
                m.forward = vars(m).pop("_ef2_trimul_orig_forward")

    with torch.device("meta"):
        original = _layout(agk.C.PairUpdateBlock())
    supported = all(type(t) is agk.C.FoldingTrunk and all(_layout(b) == original for b in t.blocks) for t in trunks)
    return _Watch(layers, trunks, disable, supported)


def _watch_esmc(BD, esmc, lm) -> _Watch:
    import ef2_esmc_graph, ef2_esmc_hoist, ef2_pppl_graph, torch

    def disable():
        model = types.SimpleNamespace(_esmc=esmc)  # Holding the real model would keep its GPU memory from being freed.
        _drop_esmc_results(BD)
        ef2_pppl_graph.disable(lm)
        ef2_esmc_hoist.disable(model)
        ef2_esmc_graph.release(model)
        ef2_esmc_graph.disable(model)

    graphed = [m for m in (ef2_pppl_graph._stack_of(lm), esmc) if m is not None]
    # Graphs would read freed autocast copies of float32 weights that aren't frozen.
    supported = not any(p.requires_grad and p.dtype == torch.float32 for m in graphed for p in m.parameters())
    return _Watch(torch.nn.ModuleList([lm, esmc]).modules(), graphed, disable, supported)


def _drop_esmc_results(BD) -> None:
    """Forget the last fold's ESMC features, and stop computing the ESMC loss ahead of its call."""
    import ef2_loop_prep

    ef2_loop_prep.release(BD)
    if overlap := getattr(BD, "_ef2_esmc_overlap", None):
        overlap._drop_pending()
        overlap.paused = True


def _watches(*owners) -> List[_Watch]:
    """Return the owners' watches. Each model owns its trunk's, and the cookbook module owns ESMC's."""
    return [owner._ef2_watch for owner in owners if hasattr(owner, "_ef2_watch")]


def _watch_models(BD, app) -> bool:
    """Watch a script's models, and return whether their optimizations must be enabled again."""
    from torch._dynamo import config

    # With these shortcuts, the original's compiled code doesn't notice weights being unfrozen.
    for shortcut in ("use_recursive_dict_tags_for_guards", "skip_tensor_guards_with_matching_dict_tags"):
        if hasattr(config, shortcut):
            setattr(config, shortcut, False)
    models = list(app.inversion_models.values())
    new = {BD: _watch_esmc(BD, models[0]._esmc or app.esmc_model, app.esmc_model)}
    new.update((m, _watch_trunks(m)) for m in models)
    for owner, watch in new.items():
        if old := getattr(owner, "_ef2_watch", None):
            if old.hooks and old.seen == watch.seen:
                continue
            old.stop()
        owner._ef2_watch = watch
        watch.start()
    last = getattr(app, "_fast_kit_seen", None)
    pointers = [p.data_ptr() for m in models for p in m.parameters()]  # Through a hook, a graph may read any of them.
    app._fast_kit_seen = [weakref.ref(watch) for watch in _watches(*new)], pointers
    return app._fast_kit_seen != last


def new_design(BD) -> None:
    """Reset per-design state."""
    if overlap := getattr(BD, "_ef2_esmc_overlap", None):
        overlap._drop_pending()
        overlap.ref, overlap.paused = None, False
    if splice := getattr(getattr(BD, "_ef2_loop_prep", None), "splice", None):
        splice.designs.clear()
    if BD._FEATURE_CACHE:
        BD._FEATURE_CACHE.clear()


def install(BD, kit, environ=None, user_switches=None) -> dict:
    """Install the featurization cache, `_enable_fast_kit` and `design` on the cookbook module."""
    mode, kit = (kit, kit.kit_switch) if hasattr(kit, "kit_switch") else (kit, kit)
    if kit not in KIT_SWITCHES:
        raise ValueError(f"fastkit.install: kit {kit!r} is not one of {KIT_SWITCHES}")
    levers_off = resolve_levers_off((os.environ if environ is None else environ).get(LEVERS_OFF_VAR), mode)
    user_switches = {k: v for k, v in dict(user_switches or {}).items() if k in ("chunk_size", "kernel_backend")}
    rec = {
        "name": NAME,
        "applied": True,
        "kit": kit,
        "hooks": list(HOOKS),
        "module": BD.__name__,
        "source": SOURCE,
        "levers_off": list(levers_off["off"]),
        "user_switches": dict(user_switches),
        "function_sha256": hashlib.sha256(enable.__code__.co_code).hexdigest(),
    }
    if getattr(BD, "FAST_KIT", None) is not None:
        if BD.FAST_KIT != kit:
            raise RuntimeError(f'fastkit.install: cannot install {kit!r}, because {BD.FAST_KIT!r} is already installed')
        return rec
    BD.FAST_KIT = kit
    BD._STATE_GUARD = None
    BD._FEATURE_CACHE = {}
    BD._design_folds = 0
    BD._AS_FOUND = {name: getattr(BD, name, None) for name in OWN_VERSIONS}
    BD._LEVERS_OFF = tuple(levers_off["off"])
    BD._KIT_ASIDE = {}
    BD._USER_SWITCHES = user_switches
    cls = BD.ESMFold2Design

    # Cache features for inputs with string sequences and no MSAs or modifications.
    orig_prep = BD.prepare_esmfold2_tensors
    prep_sig = inspect.signature(orig_prep)

    @functools.wraps(orig_prep)
    def prepare_esmfold2_tensors(*args, **kw):
        p = _arguments(prep_sig, args, kw)
        inp, max_atoms = p["input"], p.get("max_atoms")
        cacheable = all(
            getattr(p, "msa", None) is None
            and not getattr(p, "modifications", None)
            and isinstance(getattr(p, "sequence", None), str)
            for p in inp.sequences
        )
        if not cacheable or ablated(BD, "featurisation_cache"):
            return orig_prep(*args, **kw)
        key = (tuple((str(p.id), type(p).__name__, p.sequence) for p in inp.sequences), max_atoms)
        hit = BD._FEATURE_CACHE.get(key)
        if hit is None:
            hit = orig_prep(*args, **kw)
            if len(BD._FEATURE_CACHE) > FEATURE_CACHE_MAX:
                BD._FEATURE_CACHE.clear()
            BD._FEATURE_CACHE[key] = hit
        return {k: (v.clone() if BD.torch.is_tensor(v) else v) for k, v in hit.items()}

    if "featurisation_cache" not in BD._LEVERS_OFF:
        BD.prepare_esmfold2_tensors = prepare_esmfold2_tensors
    else:
        BD._FEATURE_CACHE = None

    def _enable_fast_kit(self, n_tokens: int) -> None:
        enable(self, n_tokens, BD=BD, kit=kit)

    cls._enable_fast_kit = _enable_fast_kit

    orig_design = cls.design
    design_sig = inspect.signature(orig_design)

    @functools.wraps(orig_design)
    def design(self, *args, **kw):
        p = _arguments(design_sig, (self, *args), kw)
        self._enable_fast_kit(
            complex_tokens(
                BD,
                target_name=p["target_name"],
                target_sequence=p.get("target_sequence"),
                binder_name=p.get("binder_name"),
                binder_sequence=p.get("binder_sequence"),
                seed=p["seed"],
            )
        )
        BD._design_folds = 0
        new_design(BD)
        _Watch.in_design = True
        try:
            out = orig_design(self, *args, **kw)
        finally:
            _Watch.in_design = False
        watches = _watches(BD, *self.inversion_models.values())
        if any(watch.hooks and (watch.state(), watch.contents()) != watch.seen[:2] for watch in watches):
            warnings.warn("weights changed during this design, which may have gone on using old ones", RuntimeWarning)
        if BD._STATE_GUARD is not None:
            BD._STATE_GUARD.check(f"end of design step {max(BD._design_folds - 1, 0)}")
        return out

    cls.design = design
    return rec


def record_off() -> dict:
    """Return the install record for `off`, where nothing is installed."""
    return {
        "name": NAME,
        "applied": False,
        "kit": None,
        "hooks": [],
        "module": None,
        "source": SOURCE,
        "levers_off": [],
        "user_switches": {},
    }
