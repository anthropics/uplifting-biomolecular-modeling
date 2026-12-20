"""Check that the installed opt_core provides every module this package imports.

Uses only the standard library, so it can be imported without opt_core.
"""

from __future__ import annotations

import importlib.util
import os

MIN_CORE = "0.4.3"
REQUIRED_PRODUCERS = (
    "opt_core",
    "opt_core.autoload",
    "opt_core.servers",
    "opt_core.lost",
    "opt_core.det",
    "opt_core.gates",
    "opt_core.home",
    "opt_core.instances",
    "opt_core.jit_cache",
    "opt_core.kernels",
    "opt_core.manifest",
    "opt_core.mem",
    "opt_core.mem.allocator",
    "opt_core.mem.budget",
    "opt_core.mem.torch_alloc",
    "opt_core.like_ions",
    "opt_core.clashes",
    "opt_core.changes",
    "opt_core.stray_atoms",
    "opt_core.process",
    "opt_core.precision",
    "opt_core.precision.policy",
    "opt_core.precision.recipe",
    "opt_core.report",
    "opt_core.stock_proof",
    "opt_core.mem.ngpu",
    "opt_core.mem.rowpair",
    "opt_core.mem.rowpair.census",
    "opt_core.mem.rowpair.confidence",
    "opt_core.mem.rowpair.diffusion",
    "opt_core.mem.rowpair.dist",
    "opt_core.mem.rowpair.restart",
    "opt_core.mem.rowpair.evidence",
    "opt_core.mem.rowpair.launch",
    "opt_core.mem.rowpair.msa",
    "opt_core.mem.rowpair.pairstack",
    "opt_core.mem.rowpair.rankdata",
    "opt_core.mem.rowpair.shard",
    "opt_core.mem.rowpair.transition",
    "opt_core.mem.rowpair.triatt",
    "opt_core.mem.rowpair.trimul",
    "opt_core.mem.rowpair.trunk",
    "opt_core.mem.rowpair.template",
    "opt_core.mem.registry",
    "opt_core.oom",
    "opt_core.capture",
    "opt_core.capture.graphs",
    "opt_core.weights_folder",
    "opt_core.kernels.ln",
    "opt_core.kernels.apb_attn",
    "opt_core.mem.rowpair.trimul_fused",
    "opt_core.host.outputs",
)
PREFIX = "[opendde-opt]"
EXIT_NOT_ACTIVE = 3


def _core_dir() -> str | None:
    try:
        spec = importlib.util.find_spec("opt_core")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def _present(core_dir: str, name: str) -> bool:
    """Return whether an opt_core module exists on disk, without importing it."""
    rel = name.split(".")[1:]
    if not rel:
        return True
    base = os.path.join(core_dir, *rel)
    return os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py"))


def missing_producers() -> list[str]:
    d = _core_dir()
    if d is None:
        return ["opt_core"]
    return [m for m in REQUIRED_PRODUCERS if not _present(d, m)]


def refusal() -> str | None:
    """Return the NOT ACTIVE message if opt_core is missing or lacks modules, else None."""
    miss = missing_producers()
    if not miss:
        return None
    if miss == ["opt_core"]:
        return (
            f"{PREFIX} NOT ACTIVE reason=core_missing:opt_core (opt_core cannot be imported. Run: pip install -e "
            "common/opt_core -e opendde/opt)"
        )
    return (
        f"{PREFIX} NOT ACTIVE reason=producer_missing:{','.join(miss)} (opt_core >= {MIN_CORE} is required, and the "
        "installed opt_core is missing these modules. Run pip install -e common/opt_core -e opendde/opt from this "
        "checkout)"
    )
