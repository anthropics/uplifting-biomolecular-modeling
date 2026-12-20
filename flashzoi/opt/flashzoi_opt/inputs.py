"""Load prediction inputs: one-hot DNA windows of shape (4, 524288).

Rows must be in A, C, G, T order, which is not checked.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np

SEQ_LEN = 524288
N_ROWS = 4
NPZ_KEY = "x"


class InputError(ValueError):
    """Raised for an invalid input item."""


def list_items(items_path: str) -> List[Tuple[str, str]]:
    """Return sorted (item_id, path) pairs for the .npy files in a directory."""
    if os.path.isdir(items_path):
        files = set(os.listdir(items_path))
        # Drop small macOS `._` metadata files named after other files.
        files -= {
            f
            for f in files & {"._" + name for name in files}
            if os.path.getsize(os.path.join(items_path, f)) < 4 * SEQ_LEN
        }
        names = sorted(f for f in files if f.endswith(".npy"))
        out = [(os.path.splitext(f)[0], os.path.join(items_path, f)) for f in names]
    else:
        raise InputError(f"{items_path} is not a directory of .npy files")
    ids = [i for i, _ in out]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise InputError(f"duplicate sequence names: {dup}")
    if not out:
        raise InputError(f"{items_path} has no .npy files")
    for i, p in out:
        if not os.path.isfile(p):
            raise InputError(f"sequence {i}: file not found: {p}")
    return out


def load_onehot(path: str) -> np.ndarray:
    if path.endswith(".npz"):
        with np.load(path) as z:
            if NPZ_KEY not in z.files:
                raise InputError(f"{path}: expected an array named {NPZ_KEY!r}, but found {z.files}")
            x = z[NPZ_KEY]
    else:
        x = np.load(path, allow_pickle=False)
    if not isinstance(x, np.ndarray) or x.shape != (N_ROWS, SEQ_LEN):
        raise InputError(f"{path}: shape is {getattr(x, 'shape', None)}, expected ({N_ROWS}, {SEQ_LEN})")
    if x.dtype == np.bool_:
        u = x.astype(np.uint8)
    elif np.issubdtype(x.dtype, np.integer) or np.issubdtype(x.dtype, np.floating):
        if not np.isin(x, (0, 1)).all():
            raise InputError(f"{path}: not one-hot encoded (it has values other than 0 and 1)")
        u = x.astype(np.uint8)
    else:
        raise InputError(f"{path}: dtype is {x.dtype}, expected bool, integer or float")
    if (u.sum(axis=0) > 1).any():
        raise InputError(f"{path}: not one-hot encoded (a position has more than one 1)")
    return np.ascontiguousarray(u)


def to_device_tensor(x: np.ndarray, device: str = "cuda"):
    import torch

    return torch.from_numpy(np.ascontiguousarray(x)).to(device=device).float()
