"""Names, version labels and paths of the kits under opt/forward/."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import _core  # noqa: F401
from opt_core import kernels as _core_kernels

FORWARD_DIRNAME = "forward"
# Kernel modules imported by top-level name from opt_core/kernels.
CORE_SERVED_KERNELS = (
    "fpf_triatt_pro",
    "fpf_triatt_epi",
    "fpf_transition",
    "fpf_glue_v2",
    "fpf_mkpf",
    "fpf_triatt_k2b",
)
CORE_KERNELS_DIR = os.path.dirname(os.path.abspath(_core_kernels.__file__))
CORE_RELEASED_KERNELS: Dict[str, Tuple[str, ...]] = {}


@dataclass(frozen=True)
class Kit:
    name: str
    label: str  # Keep FlashPairformer's label in sync with `kit=` in its env.sh.


KITS: Dict[str, Kit] = {
    "flashpairformer": Kit("flashpairformer", "FLASHPAIRFORMER_v0.6.3"),
    "PTX_TP": Kit("PTX_TP", "PTX_TP_ADDON_v0.1.13"),
    "DIT_FUSE": Kit("DIT_FUSE", "DIT_FUSE_ADDON_v0"),
}


def labels() -> Dict[str, str]:
    return {name: k.label for name, k in KITS.items()}


def opt_dir() -> str:
    from . import stack

    return stack.opt_home()


def forward_dir() -> str:
    return os.path.join(opt_dir(), FORWARD_DIRNAME)


def kit_dir(name: str) -> str:
    return os.path.join(forward_dir(), KITS[name].name)


def kit_rel(name: str, path: str = "") -> str:
    rel = f"{FORWARD_DIRNAME}/{KITS[name].name}"
    return f"{rel}/{path}" if path else rel


BYTECODE_DIRNAME = "__pycache__"


def tree_files(root: str) -> List[str]:
    """Return sorted '/'-separated paths of files under `root`, skipping __pycache__."""
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d != BYTECODE_DIRNAME)
        for f in fns:
            out.append(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))
    return sorted(out)


def missing_kit_files(rels: Optional[List[str]] = None) -> List[str]:
    """Return an error message for each path that is missing or outside opt/forward/."""
    if rels is None:
        rels = [f"{FORWARD_DIRNAME}/{p}" for p in tree_files(forward_dir())]
    problems: List[str] = []
    for rel in rels:
        p = os.path.join(opt_dir(), rel)
        if not rel.startswith(FORWARD_DIRNAME + "/"):
            problems.append(f"{rel}: outside opt/{FORWARD_DIRNAME}/")
        if not os.path.isfile(p):
            problems.append(f"{rel}: missing")
    return problems
