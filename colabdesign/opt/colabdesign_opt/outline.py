# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fingerprint traced jax functions for caching and detect user patches to the AlphaFold network."""

from __future__ import annotations

import enum
import functools
import gc
import hashlib
import inspect
import pickle
import operator
import random
import re
import sys
import types
from pathlib import Path

NETWORK_MODULES = re.compile(r"colabdesign\.af\.alphafold\.(model\.(?!data|config)|common\.residue_constants)")
LIBRARIES = ("haiku", "jax.lax", "jax.nn", "jax.numpy", "jax.random")
PRIVATE_MODULES = re.compile(r"haiku\._src\.|jax\._src\.(lax|nn|numpy|random)")
KNOWN_CODE = {
    "colabdesign", "colabdesign_opt", "opt_core", "haiku", "jax", "jaxlib", "ml_dtypes", "numpy",
    *sys.stdlib_module_names,
}
# For these primitives, fingerprint only the inner jaxprs. Their other parameters have no stable
# text, and a gradient's trace has already applied their derivative rules.
ONLY_BODY_COUNTS = (
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
    "pjit",
    "jit",
    "random_seed",
    "random_wrap",
)
# Don't fingerprint `jax.checkpoint` policies, since the gradient's jaxpr already reflects them.
POLICY = (("remat2", "policy"), ("checkpoint", "policy"))
AT_INSTALL: dict = {}
_READ: dict = {}
AS_INSTALLED: list = []
PATCHED_BEFORE: set = set()
# Pinned `code_hash` prefixes of alphafold/model files whose code the optimizations replace.
LAYERS = {"modules": "370855a9", "common_modules": "f8bb1319", "mapping": "eb56eb8f", "utils": "ad481ee4"}
# For optimizations that don't call patches(): the functions that each replaces, relative to colabdesign.af.
REPLACES = {
    "hoist_prev": ("design._af_design.run", "design._af_design._recycle"),
    **dict.fromkeys(("nosub", "nosub_fn"), ("prep._af_prep._prep_model",)),
    **dict.fromkeys(("pallas", "triatt"), ("alphafold.model.modules.Attention.__call__",)),
    "opm_fold": ("alphafold.model.modules.OuterProductMean.__call__",),
    "ln": ("alphafold.model.common_modules.LayerNorm.__call__",),
}
SOURCES = {"_prep_model": "1ccca79f"}  # Pinned `code_hash` prefix of each function's source.


class Unrepeatable(RuntimeError):
    """A loss or callback behaved differently on its second call."""


class NoKey(Exception):
    """Raised when a program has no reliable cache key, so it must not be cached."""


def network_parts() -> list:
    owners = [module for name, module in list(sys.modules.items()) if NETWORK_MODULES.match(name)]
    owners += [
        x
        for owner in owners
        for x in vars(owner).values()
        if isinstance(x, types.SimpleNamespace) or isinstance(x, type) and not issubclass(x, tuple)
    ]
    owners += [
        base
        for x in owners
        if isinstance(x, type)
        for base in x.__mro__[1:]
        if base.__module__.startswith(("colabdesign.", "haiku."))
    ]
    return [(owner, name, x) for owner in owners for name, x in vars(owner).items()]


def foreign(x) -> bool:
    x = x.func if isinstance(x, functools.partial) else x
    return any(
        home and home.partition(".")[0] not in KNOWN_CODE
        for home in (getattr(x, "__globals__", {}).get("__name__"), getattr(x, "__module__", None))
    )


def holds_foreign(function) -> bool:
    return foreign(inspect.unwrap(function, stop=foreign))


def code_hash(text: str) -> str:
    return hashlib.sha256(
        "\n".join(filter(None, (line.partition("#")[0].rstrip() for line in text.split("\n")))).encode()
    ).hexdigest()


def _differs(text: str, digest: str) -> bool:
    return not code_hash(text).startswith(digest)


def edited(name: str, digest: str) -> bool:
    """Return whether colabdesign/af/<name>.py differs from its pinned hash.

    The result is cached until the module is reloaded.
    """
    from colabdesign import af

    spec = getattr(sys.modules.get("colabdesign.af." + name.replace("/", ".")), "__spec__", None)
    if digest not in _READ or _READ[digest][0] is not spec:
        with open(f"{af.__path__[0]}/{name}.py", encoding="utf-8", errors="replace") as source:
            _READ[digest] = spec, _differs(source.read(), digest)
    return _READ[digest][1]


def ignored_change(lever: str, exact: bool):
    if exact and lever not in REPLACES:
        return None
    try:
        layers = [name for name, digest in LAYERS.items() if edited(f"alphafold/model/{name}", digest)]
    except ImportError:
        return None
    except OSError as error:
        # Treat an unreadable file as edited, unless `exact` is set or ColabDesign was installed without sources.
        return (
            error.filename
            if not exact
            and any(
                Path(sys.modules["colabdesign.af"].__path__[0], f"alphafold/model/{name}.py").exists()
                for name in ("folding", "r3")
            )
            else None
        )
    if layers and not exact:
        return f"af/alphafold/model/{layers[0]}.py"
    for path in REPLACES.get(lever, ()):
        try:
            x, digest = operator.attrgetter(path)(sys.modules["colabdesign.af"]), SOURCES.get(path.rpartition(".")[2])
            if (
                holds_foreign(x)
                or digest
                and not x.__module__.startswith(__package__)
                and _differs(inspect.getsource(x), digest)
            ):
                return f"af.{path}"
        except (AttributeError, OSError, TypeError):
            return f"af.{path}"


def library_parts() -> dict:
    return {
        f"{library}.{name}": x
        for library in LIBRARIES
        if library in sys.modules
        for name, x in vars(sys.modules[library]).items()
        if callable(x)
    }


def _private_patches() -> set:
    """Return the functions in jax's and haiku's private modules that come from the user's own files."""
    return {
        f"{name}.{key}"
        for name in filter(PRIVATE_MODULES.match, list(sys.modules))
        for key, x in vars(sys.modules[name]).items()
        if type(x) is types.FunctionType and "-packages/" not in x.__code__.co_filename and foreign(x)
    }


@functools.lru_cache(maxsize=None)
def _only_clips(clip) -> bool:
    """Return whether a replacement of jnp.clip does what the original does."""
    import jax
    import numpy as np

    by_hand = lambda x, low, high: jax.numpy.minimum(jax.numpy.maximum(x, low), high)
    trace = lambda f: str(jax.make_jaxpr(lambda x: f(x, 0, 1))(np.ones(2, "float32")))
    try:
        with jax.disable_jit():
            return trace(clip) in (trace(sys.modules["jax._src.numpy.lax_numpy"].clip), trace(by_hand))
    except Exception:  # noqa: BLE001
        return False


def library_patches() -> set:
    found = {name for name, x in library_parts().items() if foreign(x) or AT_INSTALL.get(name, x) is not x}
    # Users often patch jnp.clip only to restore old keyword arguments.
    if "jax.numpy.clip" in found and _only_clips(sys.modules["jax.numpy"].clip):
        found.remove("jax.numpy.clip")
    return found | _private_patches()


def tables() -> str:
    """Return a hash of the residue_constants tables.

    User code can edit these tables in place, so hash their contents on every call.
    """
    found = getattr(sys.modules.get("colabdesign.af.alphafold.common.residue_constants"), "__dict__", {})
    return hashlib.sha256(
        b"".join(
            repr(x).encode() if isinstance(x, (list, dict)) else x.tobytes()
            for name, x in found.items()
            if name[0] != "_" and (isinstance(x, (list, dict)) or hasattr(x, "tobytes"))
        )
    ).hexdigest()


def patches(*more_parts) -> list:
    """Return the names of what user code has patched in the network or its libraries."""
    found = {name for _, name, x in (*network_parts(), *more_parts) if callable(x) and foreign(x)} | library_patches()
    if AT_INSTALL and AT_INSTALL["tables"] != tables():
        found.add("residue_constants")
    if getattr(sys.modules.get("haiku._src.module"), "interceptor_stack", None):
        found.add("hk.intercept_methods")
    return sorted(
        found
        | PATCHED_BEFORE
        | {name for owner, name, x in (*AS_INSTALLED, *more_parts) if vars(owner).get(name) is not x}
    )


def follow_patches() -> None:
    """Make optimized layers fall back to upstream when jax, haiku or upstream's `__call__` is patched."""

    def follow(ours, stock):
        call, as_found = ours.__call__, stock.__call__
        base_patched = lambda: any(foreign(vars(base).get("__call__")) for base in stock.__mro__[1:])
        ours.__call__ = lambda *arguments, **keywords: (
            stock.__call__ if library_patches() or stock.__call__ is not as_found or base_patched() else call
        )(*arguments, **keywords)

    for _, name, x in network_parts():
        if name in (
            "Attention",
            "LayerNorm",
            "OuterProductMean",
            "Transition",
            "TriangleMultiplication",
        ) and isinstance(x, type):
            chain = [c for c in x.__mro__ if c.__name__ == name and c.__module__.startswith("colabdesign")]
            if chain[1:] and not any(map(foreign, x.__mro__)):
                follow(x, chain[-1])


def watch(runner):
    """Return a function that gives the network config as text.

    That function raises NoKey if the network is patched or has changed since tracing, because jax
    would reuse the old trace.
    """
    traced, apply_fn = set(), getattr(runner, "apply_fn", None)
    state = lambda: (
        str(runner.config.to_dict()) + tables(),
        *patches((runner, "apply_fn", noting), (runner, "apply", runner.apply)),
    )

    def noting(*arguments):
        traced.add(state())
        return apply_fn(*arguments)

    def config():
        text, *patched = now = state()
        if patched or traced - {now}:
            raise NoKey(
                f"its network is patched ({', '.join(patched)})"
                if patched
                else "its network was changed after its first call"
            )
        return text

    runner.apply_fn = noting
    return config


def generators(function) -> list:
    """Return the global random generators and those reachable from the function."""
    import numpy as np

    holders = (
        dict, list, tuple, functools.partial, types.CellType, types.MethodType, types.BuiltinMethodType,
        types.SimpleNamespace, np.random.Generator,
    )
    names = lambda code: set(code.co_names).union(*map(names, filter(inspect.iscode, code.co_consts)))
    seen, left = {}, [function, random.getstate, np.random.get_state]
    while left:
        if id(x := left.pop()) in seen:
            continue
        seen[id(x)], kind = x, x if issubclass(type(x), type) else type(x)
        if type(x) is types.FunctionType:
            used = names(x.__code__) if foreign(x) else ()
            modules = [vars(y) for y in map(x.__globals__.get, used) if type(y) is types.ModuleType]
            left += (
                x.__closure__,
                x.__defaults__,
                x.__kwdefaults__,
                *(space.get(name) for space in (x.__globals__, *modules) for name in used),
            )
        elif (
            issubclass(type(x), holders)
            or hasattr(kind, "_get_model")
            or str(getattr(kind, "__module__", "")).partition(".")[0] not in KNOWN_CODE
        ):
            left += filter(gc.is_tracked, gc.get_referents(x))
    return [
        x
        for x in seen.values()
        if type(x) is random.Random or issubclass(type(x), (np.random.RandomState, np.random.BitGenerator))
    ]


def described(function, arguments) -> tuple:
    """Trace the function and return its fingerprint and any reasons not to cache it."""
    import jax
    import numpy as np
    from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Primitive

    doubts = []

    def text(x):
        if isinstance(x, (type(None), int, float, complex, str, np.dtype, enum.Enum, Primitive)):
            return repr(x)
        if isinstance(x, (list, tuple)):
            return f"({','.join(map(text, x))})"
        if isinstance(x, ClosedJaxpr):
            return text((x.jaxpr, x.consts))
        if isinstance(x, Jaxpr):
            numbers = {v: i for i, v in enumerate([*x.constvars, *x.invars, *(v for e in x.eqns for v in e.outvars)])}
            read = lambda variables: [
                f"{v.aval}={text(v.val)}" if isinstance(v, Literal) else numbers[v] for v in variables
            ]
            settings = lambda e: sorted(
                (k, v)
                for k, v in e.params.items()
                if isinstance(v, ClosedJaxpr)
                or e.primitive.name not in ONLY_BODY_COUNTS
                and (e.primitive.name, k) not in POLICY
            )
            operations = [
                (e.primitive, read(e.invars), text(settings(e)), e.ctx.threefry_partitionable) for e in x.eqns
            ]
            return hashlib.sha256(f"{[v.aval for v in numbers]}{operations}{read(x.outvars)}".encode()).hexdigest()
        if isinstance(x, (np.ndarray, np.generic, jax.Array)):
            return (
                f"{x.dtype}{x.shape}"
                f"{hashlib.sha256(np.asarray(x if isinstance(x.dtype, np.dtype) else jax.random.key_data(x)).tobytes()).hexdigest()}"
            )
        doubts.append(f"it contains a Python object ({type(x).__name__})")
        return "?"

    before = {x: x.__getstate__() for x in generators(function)}
    try:
        # Wrap in a new function so that jax traces it again.
        jaxpr, outputs = jax.make_jaxpr(lambda *a: function(*a), return_shape=True)(*arguments)
    finally:
        for x, state in before.items():
            if pickle.dumps(state) != pickle.dumps(x.__getstate__()):
                x.__setstate__(state), doubts.append("a callback draws random numbers outside jax")
    return f"{outputs}{text(jaxpr)}", doubts
