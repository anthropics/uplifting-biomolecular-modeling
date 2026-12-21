"""Look up E1 model variants and their pinned checkpoints from the kit's pins module."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from typing import Dict, List, Optional

from ._names import PINS_MODULE_NAME  # noqa: F401

PINS_RELPATH = os.path.join("e1_engines", "e1", "kits", "pins.py")

_LOADED = {}


def load_pins(forward_root: str):
    """Load the kit's pins module by file path, reusing an already imported copy."""
    kp = sys.modules.get("e1_engines.e1.kits.pins")
    if kp is not None and getattr(kp, "WEIGHTS", None):
        return kp
    path = os.path.abspath(os.path.join(forward_root, PINS_RELPATH))
    if path in _LOADED:
        return _LOADED[path]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"pins.py not found at {path}")
    spec = importlib.util.spec_from_file_location(PINS_MODULE_NAME, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PINS_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    _LOADED[path] = mod
    return mod


def variants(pins) -> List[str]:
    return list(pins.WEIGHTS)


def check_variant(variant: Optional[str], pins) -> Optional[str]:
    if variant is None:
        return None
    v = str(variant).strip().lower()
    if v not in pins.WEIGHTS:
        raise ValueError(f"unknown variant {variant!r} (expected {'|'.join(variants(pins))})")
    return v


def checkpoint(variant: str, pins) -> Dict:
    w = pins.WEIGHTS[variant]
    return {
        "variant": variant,
        "repo": w.get("repo"),
        "rev": w.get("rev"),
        "sha256": w.get("sha256"),
        "bytes": w.get("bytes"),
        "hidden_size": w.get("hidden_size"),
        "file": w.get("file"),
    }


def snapshot_dir(variant: str, pins, hf_home: Optional[str] = None) -> str:
    """Return the HF cache snapshot directory for the pinned revision."""
    return pins.weights_snapshot(variant, hf_home)


def cross_check(pins, pins_json_path: str) -> List[str]:
    """Return mismatches between PINS.json and the pins module, or [] if the file is missing."""
    if not os.path.isfile(pins_json_path):
        return []
    try:
        pj = json.load(open(pins_json_path, "r", encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{pins_json_path}: unreadable ({e})"]
    bad = []
    up = (pj.get("upstream") or {}).get(pins.STOCK.get("package", "E1")) or {}
    if up.get("commit") and up["commit"] != pins.STOCK["commit"]:
        bad.append(f"E1 commit: PINS.json has {up['commit']}, but pins.py has {pins.STOCK['commit']}")
    for v, w in (pj.get("weights") or {}).items():
        if not isinstance(w, dict):
            continue  # Metadata, not a variant.
        if v not in pins.WEIGHTS:
            bad.append(f"weights {v}: in PINS.json, but not in pins.py")
            continue
        for k in ("repo", "rev", "sha256"):
            if w.get(k) and w[k] != pins.WEIGHTS[v].get(k):
                bad.append(f"weights {v}.{k}: PINS.json has {w[k]}, but pins.py has {pins.WEIGHTS[v].get(k)}")
    return bad
