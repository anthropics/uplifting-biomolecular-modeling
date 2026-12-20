"""Define each optimization mode's directories, environment variables and imports.

Environment defaults are parsed from the runner script, xa_run.py.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

ENV = "BOLTZGEN_OPT"
MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
DEFAULT_MODE = "fast"
FAST_MODE: Optional[str] = "fast"

KIT_STEP_RUNNER = os.path.join("forward", "step_runner")
KIT_INFERENCE = os.path.join("forward", "fast_inference")
KIT_SIZE_LEVERS = os.path.join("forward", "size_levers")
KIT_FAST_LEVERS = os.path.join("forward", "fast_levers")
KIT_HOST_LEVERS = os.path.join("host", "writer_levers")
KITS: Tuple[str, ...] = (KIT_STEP_RUNNER, KIT_INFERENCE, KIT_SIZE_LEVERS, KIT_FAST_LEVERS, KIT_HOST_LEVERS)

RUNNER = os.path.join("src", "xa_run.py")
SITECUSTOMIZE = os.path.join("src", "sitecustomize.py")

# Caller-set environment variables with these prefixes are dropped.
KIT_SWITCH_PREFIXES: Tuple[str, ...] = ("BG_", "XA_", "SZ_", "FL_", "HL_")
OBSERVABILITY_SWITCHES: Tuple[str, ...] = ("BG_TIMING_FILE",)  # Timing-file path, exempt from the prefix filter.
# BG_GRAPH values that the runner must not default to.
EXCLUDED_VALUES: Dict[str, Tuple[str, ...]] = {"BG_GRAPH": ("predraw", "off")}


@dataclass(frozen=True)
class KitMode:
    """Kit directories, environment settings and imports for one mode."""

    kits: Tuple[str, ...]
    exports_defaults: bool
    levers: Tuple[str, ...]
    env_overrides: Dict[str, str] = field(default_factory=dict)
    extra_kits: Tuple[str, ...] = ()
    own_imports: Tuple[str, ...] = ()
    kernels: Tuple[str, ...] = ()
    kernels_replaced: Dict[str, str] = field(default_factory=dict)


UPSTREAM_ACCELERATORS: Tuple[str, ...] = ("cueq_triatt", "cueq_trimul")

KIT_MODES: Dict[str, KitMode] = {
    "exact": KitMode(
        kits=(KIT_STEP_RUNNER, KIT_INFERENCE),
        exports_defaults=True,
        levers=("inproc", "graph_sampler", "fastinit", "hoist", "async_writer"),
        env_overrides={"HL_ASYNC_WRITER": "1"},
        extra_kits=(KIT_SIZE_LEVERS, KIT_HOST_LEVERS),
        own_imports=("sz_levers", "hl_levers"),
        kernels=UPSTREAM_ACCELERATORS,
    ),
    "big": KitMode(
        kits=(KIT_STEP_RUNNER, KIT_INFERENCE),
        exports_defaults=True,
        levers=("inproc", "fastinit", "td_chunk", "async_writer"),
        env_overrides={
            "BG_GRAPH": "off",
            "XA_HOIST": "0",
            "SZ_TD_CHUNK": "64",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HL_ASYNC_WRITER": "1",
        },
        extra_kits=(KIT_SIZE_LEVERS, KIT_HOST_LEVERS),
        own_imports=("sz_levers", "hl_levers"),
        kernels=UPSTREAM_ACCELERATORS,
    ),
    "fast": KitMode(
        kits=(KIT_STEP_RUNNER, KIT_INFERENCE),
        exports_defaults=True,
        levers=(
            "inproc", "graph_sampler", "fastinit", "hoist", "async_writer", "cond_dedup", "attn_bf16",
            "attn_cudnn", "dit_fused",
        ),
        env_overrides={
            "HL_ASYNC_WRITER": "1",
            "FL_COND_DEDUP": "1",
            "FL_ATTN_BF16": "1",
            "FL_ATTN_BACKEND": "cudnn",
            "FL_DIT_FUSED": "1",
        },
        extra_kits=(KIT_FAST_LEVERS, KIT_SIZE_LEVERS, KIT_HOST_LEVERS),
        own_imports=("fl_levers", "sz_levers", "hl_levers"),
        kernels=UPSTREAM_ACCELERATORS,
    ),
}


def kernels_of(mode: str) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Return the upstream accelerator kernels that a mode keeps and those it replaces."""
    mode = check_mode(mode)
    if mode == "off":
        return UPSTREAM_ACCELERATORS, {}
    km = KIT_MODES[mode]
    return tuple(km.kernels), dict(km.kernels_replaced)


@dataclass
class Resolution:
    mode: str
    kits: Tuple[str, ...]  # Kit directories relative to opt/, in PYTHONPATH order.
    env: Dict[str, str]
    imports: Tuple[str, ...]
    levers: Tuple[str, ...]
    runner: Optional[str]
    notes: list = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.mode != "off"


def check_mode(mode: Optional[str]) -> str:
    """Validate a mode name, mapping None or empty to DEFAULT_MODE."""
    if mode is None or mode == "":
        return DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected one of {'|'.join(MODES)}")
    return mode


def mode_from_env(environ=None) -> Optional[str]:
    """Return the unvalidated BOLTZGEN_OPT value, or None if unset or empty."""
    environ = os.environ if environ is None else environ
    v = environ.get(ENV)
    return v if v else None


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def kit_defaults(runner_path: str) -> Dict[str, str]:
    """Return the defaults that the runner sets with `os.environ.setdefault`."""
    tree = ast.parse(_read(runner_path))
    out: Dict[str, str] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setdefault"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "environ"
            and len(node.args) == 2
            and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args)
        ):
            out[node.args[0].value] = node.args[1].value
    if not out:
        raise ValueError(
            f"no os.environ.setdefault(<name>, <value>) call found in {runner_path}. This is not the "
            "expected runner version."
        )
    return out


def _top_level_imports(path: str, prefixes: Tuple[str, ...]) -> Tuple[str, ...]:
    tree = ast.parse(_read(path))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(prefixes) and alias.name not in names:
                    names.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith(prefixes)
            and node.module not in names
        ):
            names.append(node.module)
    return tuple(names)


def runner_imports(runner_path: str) -> Tuple[str, ...]:
    """Return the `xa_*` modules the runner imports, in order."""
    names = _top_level_imports(runner_path, ("xa_",))
    if not names:
        raise ValueError(f"no `import xa_*` found in {runner_path}: not the expected runner script")
    return names


def hook_imports(sitecustomize_path: str) -> Tuple[str, ...]:
    names = _top_level_imports(sitecustomize_path, ("bg_",))
    if not names:
        raise ValueError(f"no `import bg_*` found in {sitecustomize_path}: not the kit's sitecustomize.py")
    return names


def resolve(mode: Optional[str], opt_home: str) -> Resolution:
    """Resolve a mode to its kit directories, environment and imports under `opt_home`."""
    mode = check_mode(mode)
    if mode == "off":
        return Resolution(
            mode="off",
            kits=(),
            env={},
            imports=(),
            levers=(),
            runner=None,
            notes=["original BoltzGen only: no kit variables, modules or directories on sys.path"],
        )
    km = KIT_MODES[mode]
    runner = os.path.join(KIT_STEP_RUNNER, RUNNER)
    env = kit_defaults(os.path.join(opt_home, runner)) if km.exports_defaults else {}
    for k, v in env.items():
        if v in EXCLUDED_VALUES.get(k, ()):
            raise ValueError(
                f"the runner's default {k}={v} is not supported by the kit modes (modes.EXCLUDED_VALUES). This is not "
                "the expected runner version."
            )
    from opt_core.mem.torch_alloc import with_callers

    # Apply overrides after the check so `big` can set BG_GRAPH=off.
    env.update(with_callers(km.env_overrides, os.environ, "boltzgen-opt"))
    imports = (
        hook_imports(os.path.join(opt_home, KIT_INFERENCE, SITECUSTOMIZE))
        + runner_imports(os.path.join(opt_home, runner))
        + km.own_imports
    )
    return Resolution(
        mode=mode, kits=km.kits + km.extra_kits, env=env, imports=imports, levers=km.levers, runner=runner
    )


def describe_line(res: Resolution) -> str:
    """Format the mode's environment settings for the status line."""
    if not res.active:
        return "stock"
    return ",".join(f"{k}={v}" for k, v in res.env.items()) or "no-switch"
