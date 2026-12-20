"""Load ESMC checkpoints directly onto the GPU through pinned host memory.

Everything after reading and casting the tensors runs upstream's own code.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import os
import time

from . import loader

KIT = "boot"
VERSION = "v0.2"
LEVERS = ("U1_device_loader", "U1_skip_meta_init")
KIT_ENV = "ESMC_KIT"  # Set by apply(). Must match `esmc_opt.kits.KIT_ENV`.
ROUTES = ("esm",)

# Upstream esm version and source hashes that this kit expects.
PINS = {
    "esm": {
        "version": "3.4.0",
        "commit": "43ccece2ad485f27db46afdb67da2a9601e8f106",
        "archive_sha256": "ca39c046840473895de0b5ff53130f798b3c0059641aa8aa9c38d2edcff1b4c8",
        "functions": {
            "esm.models.hub:HubPreTrainedModel._load_pretrained": (
                "e3dd0059a4f635a0b3b6c560ccbc68bd8541bca61e267b82fdba271e00c523f0"
            ),
            "esm.models.hub:read_safetensors_dir": "66f80da6344b4e652fd7b83708824c1cfcb718b1085244ff51c82668348816b3",
            "esm.models.esmc.model:EsmcPreTrainedModel.from_pretrained": (
                "7d1a249e7ebd60b867363a9d08e97a27d2b28aa18208c666872686ca32fcc2e9"
            ),
            # Source of the SDK's dtype rule this kit repeats.
            "esm.models.esmc.compatibility:ESMC.from_pretrained": (
                "8f62141103ba7c07c450bfe726d31439c4de79ef3f76547039e7309882525c38"
            ),
        },
    },
}

COUNTERS = {
    "esm_device_loads": 0,
    "tensors_staged": 0,
    "bytes_staged": 0,
    "files_staged": 0,
    "stock_passthroughs": 0,
    "meta_inits_skipped": 0,
    "real_inits_passed": 0,
}
_state = {"applied": None, "last_stats": None, "last_paths": None}


class KitRefused(RuntimeError):
    """Raised when the installed esm differs from PINS, or on an unsupported call."""


def source_sha256(obj) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def _resolve(spec: str):
    import importlib

    mod, _, qual = spec.partition(":")
    obj = importlib.import_module(mod)
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _dist_record(dist_name: str) -> dict:
    """Return the version, commit, archive sha256 and URL of an installed distribution."""
    import importlib.metadata as md
    import json

    d = md.distribution(dist_name)
    rec = {"version": d.version, "commit": None, "archive_sha256": None, "url": None}
    try:
        raw = d.read_text("direct_url.json")
    except Exception:  # noqa: BLE001
        raw = None
    if raw:
        du = json.loads(raw)
        rec["url"] = du.get("url")
        rec["commit"] = (du.get("vcs_info") or {}).get("commit_id")
        if "vcs_info" not in du and "dir_info" not in du:
            rec["archive_sha256"] = ((du.get("archive_info") or {}).get("hashes") or {}).get("sha256")
    return rec


def assert_pins(route: str) -> dict:
    """Raise KitRefused if the installed esm does not match PINS."""
    if route not in ROUTES:
        raise KitRefused(f"route {route!r} is not one of {ROUTES}")
    pin = PINS[route]
    dist = _dist_record("esm")
    rec = {"route": route, "dist": dist, "functions": {}}
    drift = []
    if dist["version"] != pin["version"]:
        drift.append(f"found version {dist['version']}, expected {pin['version']}")
    if pin["commit"] and dist["commit"] != pin["commit"] and dist["archive_sha256"] != pin["archive_sha256"]:
        drift.append(f"found commit {dist['commit']}, expected {pin['commit']}")
    for spec, want in pin["functions"].items():
        got = source_sha256(_resolve(spec))
        rec["functions"][spec] = got
        if got != want:
            drift.append(f"{spec} has changed (sha256 {got[:16]}…, expected {want[:16]}…)")
    if drift:
        raise KitRefused(f"{KIT}: the installed esm differs from the supported version: " + "; ".join(drift))
    return rec


def apply(route: str = "esm") -> dict:
    t0 = time.perf_counter()
    rec = assert_pins(route)
    os.environ[KIT_ENV] = KIT
    _state["applied"] = route
    return {
        "kit": KIT,
        "version": VERSION,
        "levers": list(LEVERS),
        "route": route,
        "pins": rec,
        "loader": {"chunk_bytes": loader.CHUNK_BYTES, "n_slots": loader.N_SLOTS, "n_readers": loader.N_READERS},
        "apply_s": round(time.perf_counter() - t0, 4),
    }


def counters_snapshot() -> dict:
    return dict(COUNTERS)


def counters_delta(before: dict) -> dict:
    return {k: COUNTERS[k] - before.get(k, 0) for k in COUNTERS}


def _stage(paths, device, out_dtype=None) -> dict:
    st = {}
    out = loader.load_files(paths, device, out_dtype=out_dtype, stats=st)
    COUNTERS["tensors_staged"] += st["n_tensors"]
    COUNTERS["bytes_staged"] += st["n_bytes"]
    COUNTERS["files_staged"] += st["n_files"]
    _state["last_stats"] = st
    _state["last_paths"] = list(paths)
    return out


def last_stats() -> dict | None:
    return _state["last_stats"]


@contextlib.contextmanager
def _patched(module, name: str, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield original
    finally:
        setattr(module, name, original)


# torch.nn.init functions to skip on meta tensors, where they do nothing but import torch._dynamo on first call.
INIT_WRITERS = (
    "uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_", "dirac_", "xavier_uniform_",
    "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_", "sparse_",
)


@contextlib.contextmanager
def skip_meta_init():
    import torch.nn.init as init

    originals = {name: getattr(init, name) for name in INIT_WRITERS if hasattr(init, name)}

    def make(name, original):
        def skipping(tensor, *args, **kw):
            if getattr(tensor, "is_meta", False):
                COUNTERS["meta_inits_skipped"] += 1
                return tensor
            COUNTERS["real_inits_passed"] += 1
            return original(tensor, *args, **kw)

        skipping.__name__ = name
        skipping.__wrapped__ = original
        return skipping

    for name, original in originals.items():
        setattr(init, name, make(name, original))
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(init, name, original)


def sdk_dtype(cls, kw: dict, dev):
    """Return the dtype upstream casts the loaded model to, or None.

    Uses the caller's `dtype` if given. The ESMC class in compatibility.py takes no `dtype` and uses
    bf16 on non-CPU devices.
    """
    import torch

    if "dtype" in kw:
        return kw["dtype"]
    try:
        from esm.models.esmc.compatibility import ESMC as _SDK
    except Exception:  # noqa: BLE001
        return None
    if isinstance(cls, type) and issubclass(cls, _SDK):
        return torch.bfloat16 if dev.type != "cpu" else None
    return None


def from_pretrained(name_or_path: str, *, cls=None, load=None, **kw):
    """Run upstream's from_pretrained, reading the checkpoint onto the GPU for CUDA targets."""
    import torch
    import esm.models.hub as hub

    from .. import failure_mark, may_retry
    from ..stock_faults import warn

    if cls is None:
        from esm.models.esmc.model import EsmcForMaskedLM as cls
    if _state["applied"] != "esm":
        raise KitRefused(f"{KIT}: call apply('esm') before from_pretrained (applied: {_state['applied']!r})")
    stock_read = hub.read_safetensors_dir

    def device_read(directory):
        paths = loader.checkpoint_files(str(directory))
        for path in (*paths, *(os.path.join(directory, f) for f in ("config.json", "model.safetensors.index.json"))):
            if os.path.exists(path) and os.path.exists(failure_mark(path)):
                warn(f"{str(path)!a} failed the checksum test in run.sh install. It is being loaded anyway.")
        dev = torch.get_default_device()  # Set by upstream's `with torch.device(device)`.
        if not paths or dev.type != "cuda":
            COUNTERS["stock_passthroughs"] += 1
            return stock_read(directory)
        COUNTERS["esm_device_loads"] += 1
        # Load in the final dtype so the GPU never holds both the fp32 checkpoint and the bf16 model.
        try:
            return _stage(paths, dev, out_dtype=sdk_dtype(cls, kw, dev))
        except Exception as e:
            if isinstance(e, loader.LayoutRefused) or not may_retry(e):
                raise
            torch.cuda.synchronize(dev)  # Finish our copies before their memory is reused.
            warn(f"using the slower original loader. Cause: {type(e).__name__}: {e}")
        gc.collect()  # The error's traceback holds the partly loaded weights.
        return stock_read(directory)

    with _patched(hub, "read_safetensors_dir", device_read), skip_meta_init():
        return (load or cls.from_pretrained)(name_or_path, **kw)
