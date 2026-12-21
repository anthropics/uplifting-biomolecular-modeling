#!/usr/bin/env python3
"""Helper that reads attributes from a fold result."""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np


def fget(r, name):
    try:
        v = getattr(r, name, None)
    except Exception:
        return None
    if v is None:
        return None
    try:
        if hasattr(v, "numpy"):
            v = v.detach().cpu().numpy() if hasattr(v, "detach") else v.numpy()
        if isinstance(v, np.ndarray):
            return float(v) if v.size == 1 else (v.tolist() if v.size <= 64 else None)
        return float(v)
    except Exception:
        return None
