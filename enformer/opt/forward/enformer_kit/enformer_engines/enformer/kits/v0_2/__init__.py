"""Enformer `exact` kit, including fused kernels and CUDA-graph replay of the trunk.

Compiled extensions are checked against SHA256SUMS before loading.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys

from .. import class_pins
from ..v0 import KitV0, free_gib, sha256_file, method_snapshot  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "[enformer-opt]"
SUMS = "SHA256SUMS"
FORWARD_DIR = os.path.dirname(class_pins.CLASSES_DIR)
_VERDICTS = {}
HELD = []
KIT_PINS = {
    "version": "v0.2",
    "module": "enformer_fastkit.py",
    "xattn_module": "enformer_xattn.py",
    "fused_so": "enformer_fastkit_fused.so",
    "xattn_so": "enformer_xattn_ext.so",
    "build": "nvcc 13.0.88 + torch 2.13.0+cu130 headers, load_inline -O3 (BUILD.json)",
    "runtime_key": {"torch": "2.13.0+cu130", "cuda": "13.0", "cudnn": 92000},
    "sm": (9, 0),
    "ptx": (9, 0),  # The binaries include compute_90 PTX, so newer GPUs can run them.
    "levers": ("poscache", "fused", "graph", "xattn"),
    "graph_scope": "trunk (model(x, return_only_embeddings=True)) + eager heads (kits.v0.KitV0)",
}
BINARIES = ("fused_so", "xattn_so")


def _sums_line(sums_path: str, name: str):
    want = None
    with open(sums_path, encoding="utf-8") as f:
        for ln in f:
            parts = ln.split(None, 1) if ln.strip() and not ln.startswith("#") else []
            if len(parts) == 2 and parts[1].strip() == name:
                want = parts[0].lower()
    return want


def sums_refusal(path: str, data: bytes | None = None):
    """Return None if the file matches its SHA256SUMS entry, else the reason."""
    p = os.path.abspath(path)
    if p in _VERDICTS:
        return _VERDICTS[p]
    inside = p.startswith(FORWARD_DIR + os.sep)
    rel = os.path.relpath(p, FORWARD_DIR).replace(os.sep, "/") if inside else p
    sums_path = os.path.join(os.path.dirname(p), SUMS)
    srel = os.path.relpath(sums_path, FORWARD_DIR).replace(os.sep, "/") if inside else sums_path
    reason = digest = None
    if not os.path.isfile(sums_path):
        reason = f"no {SUMS} file in its directory"
    else:
        try:
            want = _sums_line(sums_path, os.path.basename(p))
        except (OSError, ValueError):
            want = None
        if want is None:
            reason = f"not listed in {srel}"
        else:
            try:
                digest = hashlib.sha256(data).hexdigest() if data is not None else sha256_file(p)
            except OSError as e:
                reason = f"cannot be read ({type(e).__name__})"
            else:
                if digest != want:
                    reason = f"its checksum is {digest[:16]}, but {srel} lists {want[:16]}"
    _VERDICTS[p] = reason
    if reason is None:
        HELD.append((rel, digest[:16]))
    else:
        print(f"{PREFIX} {SUMS}: refused to load {rel}: {reason}", file=sys.stderr, flush=True)
    return reason


def check_files(so_paths: dict) -> dict:
    """Check the kit's module and extension files, and return metadata on them."""
    out = {}
    for key in ("module", "xattn_module"):
        path = os.path.join(HERE, KIT_PINS[key])
        if not os.path.exists(path):
            raise FileNotFoundError(f"required file {path} is missing")
    cp = class_pins.active(KIT_PINS, "v0_2")
    out.update(class_pins.stamp(cp))
    for key in BINARIES:
        rb = class_pins.resolve_binary(cp, KIT_PINS[key])
        path = rb["path"] if rb else (so_paths or {}).get(key)
        if not path:
            raise RuntimeError(f"no path given for kernel library {key} ({KIT_PINS[key]})")
        if not os.path.exists(path):
            raise FileNotFoundError(f"required file {path} is missing")
        why = sums_refusal(path)
        if why is not None:
            raise FileNotFoundError(
                f"could not verify {path} ({why}). Restore the file, or rebuild it and update its {SUMS} entry"
            )
        out[f"{key}_sha256"] = sha256_file(path)
        out[f"{key}_path"] = path
    return out


def load(so_paths: dict):
    """Load both extensions and return (enformer_fastkit module, file metadata)."""
    import torch

    stamp = check_files(so_paths)
    sm = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    if sm != KIT_PINS["sm"] and not stamp.get("class_pins") and not class_pins.ptx_serves(KIT_PINS, sm):
        raise RuntimeError(
            f"the custom kernels do not support compute capability {sm}: they are built for {KIT_PINS['sm']}, and no "
            "other build is compatible"
        )
    xa = importlib.import_module(".enformer_xattn", __name__)
    # enformer_fastkit imports this module by the top-level name `enformer_xattn`.
    sys.modules.setdefault("enformer_xattn", xa)
    xa.SO_PATH = stamp["xattn_so_path"]
    mod = importlib.import_module(".enformer_fastkit", __name__)
    mod.FUSED_SO = stamp["fused_so_path"]
    missing = [f for f in mod.FUSED_FUNCTIONS if not hasattr(mod.fused_ext(), f)]
    if missing:
        raise RuntimeError(
            f"kernel library {stamp['fused_so_path']} is missing the functions {missing}; rebuild it from the "
            "source in enformer_fastkit.py"
        )
    xa.ext()
    return mod, stamp


def attach(model, so_paths: dict, batch_shapes=(), device: str = "cuda"):
    """Apply the optimizations to a copy of `model`'s trunk and return (KitV0, metadata).

    The model must already be in eval mode and on `device`.
    """
    import torch

    mod, stamp = load(so_paths)
    key = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    if key != KIT_PINS["runtime_key"]:  # Record a version mismatch instead of raising.
        stamp["runtime_key_note"] = f"runtime key {key} != the kit's key {KIT_PINS['runtime_key']}"
    levers = KIT_PINS["levers"]
    model = mod.TrunkCopy(model._trunk)
    pre = method_snapshot(model)
    fk = mod.FastKit(model, levers=tuple(l for l in levers if l != "graph"), device=device)
    kit = KitV0(fk, model, tuple(int(b) for b in batch_shapes), mod.SEQ_LEN, device, pre_snapshot=pre, levers=levers)
    kit.lazy_capture = True
    stamp.update(
        kit="v0.2",
        version=KIT_PINS["version"],
        levers=list(levers),
        batch_shapes=sorted(kit.graphs),
        build=KIT_PINS["build"],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        module_stamp=kit.stamp(),
    )
    return kit, stamp
