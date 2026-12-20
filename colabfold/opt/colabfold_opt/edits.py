# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect edits to AlphaFold or ColabFold code that the optimizations would bypass."""

import atexit
import contextlib
import functools
import hashlib
import importlib
import importlib.machinery
import sys
import tokenize
import types
from pathlib import Path

from . import report

# SHA-256 prefixes of upstream's files, with and without comments.
ORIGINAL_MODULES = {
    "alphafold.common.confidence": "36b4b6df 89240ba8",
    "alphafold.model.common_modules": "bd4ed661 f8bb1319",
    "alphafold.model.folding": "85295f2c f692e222",
    "alphafold.model.folding_multimer": "6eb571fb 6d05e978",
    "alphafold.model.layer_stack": "0fd88636 7255d9e1",
    "alphafold.model.mapping": "fc8f544a eb56eb8f",
    "alphafold.model.model": "8ef0da1e 34aba6c5",
    "alphafold.model.modules": "fec9f121 3b8bc945",
    "alphafold.model.modules_multimer": "d07d0a4e 92736791",
    "alphafold.model.prng": "eaaadcdd 32167cce",
    "alphafold.model.utils": "5ab8c59f 414968d5",
    "colabfold.batch": "bf442703 c3102614",
}


def _file(module: str) -> Path:
    top, *below = module.split(".")
    return Path(*list(importlib.import_module(top).__path__)[:1], *below).with_suffix(".py")


def _without_comments(file: Path) -> bytes:
    with tokenize.open(file) as source:
        lines = source.readlines()
    for token in tokenize.generate_tokens(iter(lines[:]).__next__):
        if token.type == tokenize.COMMENT:
            lines[token.start[0] - 1] = lines[token.start[0] - 1][: token.start[1]]
    return "\n".join(filter(None, map(str.rstrip, lines))).encode()


@functools.cache
def edited_on_disk() -> list:
    return [
        module
        for module, starts in ORIGINAL_MODULES.items()
        if (file := _file(module)).is_file()
        and not any(
            hashlib.sha256(read(file)).hexdigest()[:8] in starts.split()
            for read in (Path.read_bytes, _without_comments)
        )
    ]


@functools.cache
def _code_in(module: str) -> set:
    within = lambda code: {code}.union(*(within(x) for x in code.co_consts if isinstance(x, types.CodeType)))
    return within(importlib.machinery.SourceFileLoader(module, str(_file(module))).get_code(module))


def is_stocks(code, names: dict) -> bool:
    """Return whether `code` is upstream's and unedited on disk and in memory."""
    module = names.get("__name__")
    return module in ORIGINAL_MODULES and module not in edited_on_disk() and code in _code_in(module)


def replaced(*functions) -> bool:
    return not all(isinstance(f, types.FunctionType) and is_stocks(f.__code__, f.__globals__) for f in functions)


def _foreign(part) -> bool:
    if isinstance(part, type):
        return any(
            _foreign(f)
            for cls in part.__mro__[:-1]
            for f in vars(cls).values()
            if isinstance(f, functools.partialmethod) or callable(f) and not isinstance(f, type)
        )
    package = getattr(part, "__globals__", {}).get("__name__", "").partition(".")[0]
    return (
        package not in ("haiku", "af2_pallas_attn", "contextlib", "opt_core", __package__)
        and replaced(part)
        or hasattr(part, "__wrapped__")
        and _foreign(part.__wrapped__)
    )


@functools.cache
def _note_own_network(what: str) -> None:
    report.emit(
        f"{report.PREFIX} NOTE {what} was modified, so slower code is used, which may need more GPU memory. Until "
        "that code is compiled, --mode off may be faster"
    )


def _edited_beneath() -> bool:
    import haiku
    import jax
    from alphafold.model import prng, utils
    from haiku._src.module import interceptor_stack

    return (
        any(not getattr(f, "__module__", "").startswith("opt_core.") for f in interceptor_stack)
        or any(
            map(
                _foreign,
                (haiku.get_parameter, prng.SafeKey, utils.mask_mean, utils.bfloat16_context, utils.bfloat16_getter),
            )
        )
        or any(getattr(jax.nn, f) is not getattr(jax._src.nn.functions, f) for f in ("relu", "sigmoid", "softmax"))
    )


def _edited_jax(*also: str) -> bool:
    """Return whether a JAX or Haiku function that the replaced layers call was swapped in memory."""
    import haiku
    import jax

    def swapped(f) -> bool:
        home = f.__globals__.get("__name__", "") if isinstance(f, types.FunctionType) else type(f).__module__
        return home.partition(".")[0] not in ("jax", "jaxlib") or hasattr(f, "__wrapped__") and swapped(f.__wrapped__)

    names = "einsum", "expand_dims", "swapaxes", "broadcast_to", "mean", "var", "square", *also
    return _foreign(haiku.Sequential) or any(map(swapped, (jax.lax.rsqrt, *(getattr(jax.numpy, n) for n in names))))


@functools.cache
def _warn_of_edited_jax() -> None:
    report.emit(
        f"{report.PREFIX} WARNING: a JAX or Haiku function was replaced, but the GPU kernels may skip it. If the "
        "replacement is meant to change results, use mode exact"
    )


_KERNELS = {"removable": False, "failed": False}


@contextlib.contextmanager
def _original_subbatch(config, batch):
    """Once the kernels have failed, undo the larger sub-batch for a long input that may not fit JAX's memory pool."""
    subbatch = sys.modules.get(f"{__package__}.subbatch")
    long = subbatch and _KERNELS["removable"] and config is not None and (n := batch["aatype"].shape[-1]) > 800
    stats = long and _KERNELS["failed"] and sys.modules["jax"].local_devices()[0].memory_stats()
    tight = stats and 0 < stats.get("bytes_limit", 0) < 3 * 2**30 + 8000 * n**2  # Measured peak, plus a margin.
    settings = config.model.global_config if tight else None
    ours = settings is not None and settings.subbatch_size == (chosen := subbatch._STATE["value"])
    if ours:
        settings.subbatch_size = subbatch.STOCK_VALUE
    try:
        yield
    finally:
        if ours:
            settings.subbatch_size = chosen


def retrying_without_kernels(apply, *args, config=None):
    """Call `apply`, retrying once without kernels on failure."""
    try:
        with _original_subbatch(config, args[-1]):
            return apply(*args)
    except Exception as error:
        from opt_core.lost import _one_line, from_a_signal
        from opt_core.oom import is_oom

        # Shared-memory errors reflect a kernel's limits, not the input size.
        too_large = is_oom(error) and "Shared memory" not in str(error)
        if (
            too_large
            or isinstance(error, TimeoutError)
            or from_a_signal(error)
            or (type(error).__module__ != "builtins" and not str(error))  # Another thread's time limit has no message.
            or "NCCL" in str(error)  # The link between GPUs failed, not a kernel.
            or _KERNELS["failed"]
            or not _KERNELS["removable"]
        ):
            raise
        clear_cache = getattr(apply, "clear_cache", None) or sys.modules["jax"].clear_caches  # Sharding has none.
        _KERNELS["failed"], out = True, None
        try:
            clear_cache()
            with contextlib.suppress(Exception), _original_subbatch(config, args[-1]):
                out = apply(*args)
        finally:
            if out is None:
                _KERNELS["failed"] = False
                clear_cache()
        if out is None:
            raise
        cause = _one_line(f"{type(error).__name__}: {error}".splitlines()[0])
        warning = (
            f"{report.PREFIX} WARNING: the GPU kernels failed, so this run goes on without them, which is slower and "
            f"needs more GPU memory: {cause}"
        )
        report.emit(warning)
        atexit.register(report.emit, warning)
        return out


def _unless_edited(owner, name: str, beneath, parts) -> None:
    top = getattr(owner, name)

    def __call__(self, *args, **kwargs):
        sharded = (big := sys.modules.get(f"{__package__}.big")) and big._STATE["enabled"]
        if edited := _edited_beneath() or any(map(_foreign, (type(self), *parts()))) or not sharded and _edited_jax():
            _note_own_network(f"AlphaFold's {name} or related code")
        elif not _KERNELS["failed"] and _edited_jax("clip"):  # A replaced `clip` is usually a harmless shim.
            _warn_of_edited_jax()
        return (beneath if edited or _KERNELS["failed"] else top).__call__(self, *args, **kwargs)

    if top is not beneath:
        _KERNELS["removable"] = True
        setattr(owner, name, guarded := type(top)(name, (top,), {}))
        guarded.__call__ = __call__  # Set after class creation, or Haiku runs user interceptors twice.


@contextlib.contextmanager
def sparing_edited_layers():
    """Make kernels installed in this context fall back if their layer has been edited."""
    from alphafold.model import modules, modules_multimer

    linear = lambda: (modules.common_modules.Linear, modules.common_modules.LayerNorm, modules._layer_norm)
    name = "alphafold.model.modules_multimer"  # Upstream modules_multimer never calls Attention directly.
    own_callers = (
        [modules_multimer.AlphaFold]
        if name in edited_on_disk() and any("Attention" in code.co_names for code in _code_in(name))
        else []
    )
    # The attention kernels assume these callers use `bias` as a mask.
    callers = lambda: (
        modules.MSAColumnAttention,
        modules.MSARowAttentionWithPairBias,
        modules.TriangleAttention,
        *own_callers,
    )
    with contextlib.ExitStack() as after:
        for owner, name, parts in (
            (modules, "Attention", callers),
            (modules, "TriangleMultiplication", linear),
            (modules, "Transition", linear),
            (modules_multimer, "TemplateEmbedding", linear),
        ):
            after.callback(_unless_edited, owner, name, getattr(owner, name), parts)
        yield


def _edited(module: str) -> bool:
    if (on_disk := module in edited_on_disk()) or not _file(module).is_file():
        return on_disk
    names = vars(importlib.import_module(module))
    return any(_foreign(names[code.co_name]) for code in _code_in(module) if code.co_name in names)


def own_loop(cls) -> bool:
    """Return whether the class has a custom `predict` that calls `apply` itself."""
    calls = lambda code: "apply" in getattr(code, "co_names", ()) or any(map(calls, getattr(code, "co_consts", ())))
    return any(calls(getattr(f := vars(base).get("predict"), "__code__", None)) and _foreign(f) for base in cls.__mro__)


def half_masked(feat, axes) -> bool:
    """Return whether a residue masked in `seq_mask` is unmasked in an MSA row or template."""
    masked = (feat["seq_mask"].reshape(-1, feat["aatype"].shape[-1]) == 0).any(0)
    return any(
        feat[name].compress(masked, axes[name].index("N")).any()
        for name in feat.keys()
        & axes.keys()
        & {"msa_mask", "extra_msa_mask", "template_all_atom_mask", "template_all_atom_masks"}
    )
