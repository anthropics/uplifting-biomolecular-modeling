"""Select compiled extension binaries for GPUs other than sm_90 from builds under `classes/`."""

from __future__ import annotations

import json
import os

FILE = "CLASS_PINS.json"
CLASSES_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "classes")
)


def tree_class_dir(sm) -> str | None:
    """Return the build directory under `classes/` that runs on capability `sm`, or None."""
    if sm is None or not os.path.isdir(CLASSES_DIR):
        return None
    sm = tuple(sm)
    found = {}
    for slug in sorted(os.listdir(CLASSES_DIR)):
        try:
            with open(os.path.join(CLASSES_DIR, slug, FILE)) as fh:
                csm = tuple(int(x) for x in (json.load(fh).get("sm") or ()))
        except (OSError, ValueError, TypeError):
            continue
        if len(csm) == 2:
            found.setdefault(csm, os.path.join(CLASSES_DIR, slug))
    if sm in found:
        return found[sm]
    compat = sorted(c for c in found if c[0] == sm[0] and c[1] < sm[1])
    return found[compat[-1]] if compat else None


def runs_on(build_sm, sm) -> bool:
    b, d = tuple(build_sm), tuple(sm)
    return b == d or (b[0] == d[0] and b[1] < d[1])


def ptx_serves(kit_pins: dict, sm) -> bool:
    ptx = kit_pins.get("ptx")
    return bool(ptx) and sm is not None and tuple(sm) > tuple(ptx)


def device_sm():
    try:
        import torch

        return tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    except Exception:  # torch is missing or CUDA failed to initialize.
        return None


def read_dir(d: str, kit_name: str) -> dict:
    """Read and validate the build directory `d` for this kit."""
    cp_path = os.path.join(d, FILE)
    if not os.path.exists(cp_path):
        raise RuntimeError(f"directory {d} has no {FILE}")
    cp = json.load(open(cp_path))
    slug = cp.get("slug") or cp.get("class")
    sm = cp.get("sm")
    if not slug or not isinstance(sm, (list, tuple)) or len(sm) != 2:
        raise RuntimeError(f"file {cp_path} must have valid 'slug' and 'sm' entries")
    bins = cp.get("binaries") or {}
    if (
        not isinstance(bins, dict)
        or not bins
        or any(not isinstance(v, dict) or not v.get("sha256") for v in bins.values())
    ):
        raise RuntimeError(f"file {cp_path} must list its 'binaries', each with a sha256")
    for name in bins:
        if not os.path.exists(os.path.join(d, name)):
            raise RuntimeError(f"kernel library {name} is missing from {d}")
    kit_declared = cp.get("kit")
    if kit_declared and kit_declared != kit_name:
        raise RuntimeError(f"the {slug} kernels were built for version {kit_declared!r}, not {kit_name!r}")
    return {
        "slug": slug,
        "sm": tuple(int(x) for x in sm),
        "dir": d,
        "binaries": {
            n: {"path": os.path.join(d, n), "sha256": b["sha256"], "sass_targets": b.get("sass_targets")}
            for n, b in bins.items()
        },
        "build_image": cp.get("build_image"),
        "driver": cp.get("driver"),
        "device": cp.get("device") or cp.get("device_parts"),
    }


def active(kit_pins: dict, kit_name: str) -> dict | None:
    """Return the `classes/` build for this GPU, or None to use the kit's own binaries."""
    sm = device_sm()
    if sm is None or sm == tuple(kit_pins["sm"]):
        return None
    d = tree_class_dir(sm)
    if not d:
        if ptx_serves(kit_pins, sm):
            return None
        raise RuntimeError(
            f"the custom kernels ({kit_name}) do not support this GPU (sm_{sm[0]}{sm[1]}). They need an A100 or newer"
        )
    cp = read_dir(d, kit_name)
    if not runs_on(cp["sm"], sm):
        raise RuntimeError(
            f"the {cp['slug']} kernels were built for compute capability {cp['sm']}, but this GPU has "
            f"{sm} and cannot run them"
        )
    if cp["sm"] != sm:
        cp["serves"] = f"sm_{sm[0]}{sm[1]} will use the compatible kernels built for sm_{cp['sm'][0]}{cp['sm'][1]}"
    return cp


def resolve_binary(cp: dict | None, filename: str) -> dict | None:
    """Return {path, sha256} for `filename` from build `cp`, or None if `cp` is None."""
    if cp is None:
        return None
    b = cp["binaries"].get(filename) or cp["binaries"].get(os.path.basename(filename))
    if b is None:
        raise RuntimeError(f"cannot load the {cp['slug']} kernels: {filename} is not listed in their CLASS_PINS.json")
    return {"path": b["path"], "sha256": b["sha256"]}


def stamp(cp: dict | None) -> dict:
    if cp is None:
        return {"class_pins": None}
    return {
        "class_pins": {k: v for k, v in cp.items() if k != "binaries"}
        | {"binaries": {n: b["sha256"] for n, b in cp["binaries"].items()}}
    }
