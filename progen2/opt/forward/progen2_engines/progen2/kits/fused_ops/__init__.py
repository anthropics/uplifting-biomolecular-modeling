"""Exact fused elementwise CUDA kernels for the ProGen2 block.

Each kernel reproduces upstream's per-op rounding chain bit for bit with salesforce/progen @
c27a419c, transformers 4.57.6 and torch 2.8.0+cu128. GPUs without a prebuilt kernel image are
untested.
"""

from __future__ import annotations

import hashlib

from .ext import KitRefused
from .patches import (
    CTR,
    EXACT_LEVERS,
    apply as _apply_patches,
    assert_counts,
    bound,
    counters_snapshot,
    expected_counts,
    stock_source_pins,
    in_force,
    unapply,
)

KIT = "fused_ops"
LEVERS = tuple(EXACT_LEVERS)
STOCK_COMMIT = "c27a419c234a0997923761e1fe7daffcebf0eaf5"
STOCK_ACTIVATIONS_SHA256 = "3dd5a81b1e5e0c5371256f00efec19df52255420318737db1e03430a98cf4264"
STACK = {"torch": "2.8.0+cu128", "transformers": "4.57.6", "python": "3.12.13"}
_state = {"applied": False, "size": None, "record": None, "hook": None, "levers": None, "model_id": None}


def running_stack() -> tuple[dict, list]:
    """Return torch and transformers versions, with a note if they differ from STACK."""
    import torch
    import transformers

    got = {"torch": torch.__version__, "transformers": transformers.__version__}
    diff = [f"{k} {v} (tested with {STACK[k]})" for k, v in got.items() if v != STACK[k]]
    return got, ([f"the custom kernels were tested with other versions: {'; '.join(diff)}"] if diff else [])


def stock_bytes() -> tuple[dict, list]:
    """Hash transformers' activations.py and note if it differs from the expected hash."""
    from models.progen import modeling_progen as mp
    from transformers import activations

    assert mp.__file__
    got = hashlib.sha256(open(activations.__file__, "rb").read()).hexdigest()
    notes = []
    if got != STOCK_ACTIVATIONS_SHA256:
        notes.append(
            f"transformers/activations.py differs from the tested version (sha256 {got[:8]}, expected "
            f"{STOCK_ACTIVATIONS_SHA256[:8]}); using the custom GELU kernel anyway"
        )
    return {"activations.py": got}, notes


def cannot_run(reason: str, levers=None) -> KitRefused:
    """Return a KitRefused error naming the optimizations that cannot run."""
    names = ", ".join(f"ew:{l}" for l in (levers or LEVERS))
    return KitRefused(f"cannot run {names}: {reason}")


def kernel_image(build: dict, device) -> str | None:
    """Check that the kernels can run on `device`, returning a warning or None."""
    import torch
    from . import ext

    cc = tuple(torch.cuda.get_device_capability(device))
    kind, arch = ext.kernel_image(build, cc)
    if kind is None:
        raise cannot_run(arch)
    if kind == "ptx":
        return (
            f"the custom kernels are compiled from PTX (compute_{arch[0]}{arch[1]}) at run time, because this GPU "
            f"(sm_{cc[0]}{cc[1]}) has no prebuilt code in {ext.BINARY}"
        )
    if kind == "unknown":
        return (
            f"BUILD.json does not say which GPUs {ext.BINARY} supports, so it may fail on this one (sm_{cc[0]}{cc[1]})"
        )
    return None


def counters_delta(prev: dict) -> dict:
    now = counters_snapshot()
    return {k: now.get(k, 0) - prev.get(k, 0) for k in set(now) | set(prev)}


def expected_per_forward(model=None, autocast: bool = False) -> dict:
    return expected_counts(model, _state["levers"] if _state["levers"] is not None else LEVERS, autocast=autocast)


def assert_counted_path(delta: dict, n_forwards: int, autocast: bool = False) -> None:
    if not _state["applied"]:
        raise KitRefused("the custom kernels are not applied")
    if n_forwards < 1 or delta.get("forwards", 0) != n_forwards:
        raise KitRefused(f"counted {delta.get('forwards')} forward passes, expected {n_forwards}")
    assert_counts(delta, expected_per_forward(autocast=autocast), n_forwards)


def _count_forward(module, args, kwargs):
    if in_force():
        CTR["forwards"] += 1


def apply(model, *, size: str, levers=LEVERS, shadow: bool = False, require_gpu: bool = True) -> dict:
    """Prepare the fused kernels for use through `bound()` and return a summary.

    Apply before anything else patches the same classes.
    """
    import torch
    from . import ext

    if _state["applied"]:
        raise KitRefused("the custom kernels are already applied in this process")
    if require_gpu and not torch.cuda.is_available():
        raise cannot_run("no GPU found", levers)
    stack, notes = running_stack()
    stock, notes_b = stock_bytes()
    notes += notes_b
    src = stock_source_pins()
    try:
        ext.load()
    except KitRefused as e:
        raise cannot_run(str(e), levers) from None
    except OSError as e:
        raise cannot_run(f"{ext.BINARY} could not be loaded ({type(e).__name__}: {e}); {ext.REBUILD}", levers) from None
    build = ext.record()["build"]
    dev = model.transformer.wte.weight.device
    if dev.type == "cuda":
        note = kernel_image(build, dev)
        if note:
            notes.append(note)
            # Fail now if the kernels cannot be compiled for this GPU.
            ext.gelu_new(torch.zeros(8, device=dev), 0.0, 0.0)
    rec_p = _apply_patches(model, levers=tuple(levers), shadow=shadow)
    _state["hook"] = model.register_forward_pre_hook(_count_forward, with_kwargs=True)
    CTR.clear()
    _state.update(applied=True, size=size, levers=tuple(levers), model_id=id(model))
    rec = {
        "kit": KIT,
        "levers": list(levers),
        "size": size,
        "stack": stack,
        "notes": notes,
        "stock_bytes": stock,
        "stock_commit": STOCK_COMMIT,
        "stock_source_sha256": src,
        "library": {k: v for k, v in ext.record().items() if k != "build"},
        "build": build,
        **rec_p,
    }
    _state["record"] = rec
    return rec


def stamp() -> dict:
    """Return the kit's settings and counters, raising unless it is applied."""
    if not _state["applied"]:
        raise KitRefused("the custom kernels are not applied in this process")
    import torch
    from . import ext
    from . import patches

    return {
        "kit": KIT,
        "levers": list(_state["levers"]),
        "size": _state["size"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "counters": counters_snapshot(),
        "shadow": _state["record"]["shadow"],
        "rotary_tables": patches.table_sha(),
        "aten_cpu_capability": torch.backends.cpu.get_cpu_capability(),
    }


def release(model) -> None:
    if _state["hook"] is not None:
        _state["hook"].remove()
    unapply()
    _state.update(applied=False, size=None, record=None, hook=None, levers=None, model_id=None)
