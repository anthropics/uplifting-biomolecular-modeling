"""Shared helpers for the fused triangle attention and multiplication adapters.

JAX, Haiku and opt_core are imported lazily so the CLI can import the adapters on CPU.
"""

import functools
import operator
import os
import sys
from typing import Callable, Optional

TAG = "af2ig-opt"
_READER = {}


def serve(kind: str):
    """Return opt_core's Pallas kernel module, checking it supports float32 for `kind`."""
    try:
        from opt_core.kernels import fpf_pallas_serve as S
    except ImportError as e:
        raise RuntimeError(f"af2ig_opt: core_missing:opt_core.kernels.fpf_pallas_serve ({e})") from None
    block = {"triattn": "tri_attn_block", "trimul": "trimul_block"}[kind]
    if not hasattr(S, block) or "float32" not in tuple(dict(getattr(S, "SERVED_DTYPES", {})).get(kind, ())):
        raise RuntimeError(
            f"af2ig_opt: core_missing:fpf_pallas_serve float32 {block} (opt_core >= "
            f"{'0.5.3' if kind == 'triattn' else '0.5.4'})"
        )
    return S


F32_DETAIL = "no-f32-tiles"


def refusal_word(S, refusal, kind: str) -> Optional[str]:
    """Return a reason string for why the kernel cannot run, or None if unknown."""
    k = getattr(refusal, "kind", None)
    if not k:
        return None
    if k != S.NO_TILES:
        return f"cannot_run:{k}({kind})"
    try:
        cc = (S.compute_capability() or "unknown").replace(".", "")
    except Exception:  # noqa: BLE001
        cc = "unknown"
    which = "no_f32_tiles" if str(getattr(refusal, "detail", "")).startswith(F32_DETAIL) else "no_tiles"
    return f"cannot_run:{which}_cc{cc}({kind})"


def f32_rows(S, kind: str) -> int:
    return int(S.required_multiple(kind, None, None, dtype=getattr(S, "F32_DTYPE", "float32")))


def _has_gpu() -> bool:
    try:
        import jax

        return jax.default_backend() == "gpu"
    except (ImportError, RuntimeError):
        return False


def refuse(lever: str, flag: str, word: str, refusal, line_text: str):
    """Report that an optimization cannot run, then exit."""
    from opt_core import report
    from . import TAG, modes

    # If `ENV_TIER` is set, `pred` started this process and will start it again.
    if os.environ.get(modes.ENV_TIER) and _has_gpu():
        report.emit(
            f"[{TAG}] WARNING: optimization {lever} ({flag}) is unavailable ({word}): "
            f"{getattr(refusal, 'detail', '') or refusal}. Continuing without the attention and triangle kernels, "
            "which is slower and may need more memory."
        )
        raise SystemExit(modes.EXIT_NO_KERNELS)
    if os.environ.get(modes.ENV_TIER) and not os.environ.get(modes.ENV_NEEDS_GPU):
        report.emit(
            f"[{TAG}] WARNING: no usable GPU was found. Trying the CPU, which can take hours. "
            "Check that a GPU is visible and free."
        )
        raise SystemExit(modes.EXIT_NO_KERNELS)
    report.emit(line_text)
    report.emit(
        f"[{TAG}] NOT ACTIVE: optimization {lever} ({flag}) is unavailable ({word}): "
        f"{getattr(refusal, 'detail', '') or refusal}. "
        + (
            "Check that a GPU is visible and free, or use --mode exact to run on the CPU."
            if "backend_not_gpu" in word
            else "Use --mode exact, which doesn't need it."
        )
    )
    raise SystemExit(report.EXIT_NOT_ACTIVE)


@functools.cache
def exit_if_layers_were_replaced() -> None:
    """If other code has replaced a layer that the kernels bypass, exit so `pred` restarts without them."""
    from . import modes

    layers = {
        "modules": ("Attention", "TriangleAttention", "TriangleMultiplication", "OuterProductMean"),
        "common_modules": ("Linear", "hk.LayerNorm"),
    }
    for file, names in layers.items() if os.environ.get(modes.ENV_TIER) else ():
        module = sys.modules.get(f"alphafold.model.{file}")
        for name in names if hasattr(module, "__file__") else ():
            call = operator.attrgetter(name)(module).__call__
            while getattr(call, "__globals__", {}).get("__name__", "").startswith(("haiku.", module.__name__)):
                call = getattr(call, "__wrapped__", None)
            if call is not None:
                print(
                    f"[{TAG}] WARNING: other code has replaced AlphaFold's {name}. Continuing without the "
                    "optimizations that could ignore it, which is slower and may need more memory.",
                    file=sys.stderr,
                )
                raise SystemExit(modes.EXIT_LAYER_REPLACED)


def param_reader():
    """Return a haiku module class that reads parameters by name.

    Name instances after upstream submodules so checkpoints load unchanged.
    """
    if "cls" not in _READER:
        import haiku as hk

        class ParamReader(hk.Module):
            def __call__(self, specs, dtype):
                return {n: hk.get_parameter(n, shape, dtype, init=init) for n, (shape, init) in specs.items()}

        _READER["cls"] = ParamReader
    return _READER["cls"]


def rebind(state: dict, cls, fn: Callable, lever: str):
    """Rebind `cls.__call__` to `fn`, keeping haiku's name scope. Idempotent."""
    from opt_core.mem.rowpair_jax import haiku as rp_hk

    if state.get("orig") is None:
        state["patches"] = rp_hk.PatchSet(lever)
        state["orig"] = rp_hk.rebind(state["patches"], cls, "__call__", fn, lever=lever)


def unbind(state: dict) -> None:
    if state.get("orig") is not None:
        state["patches"].restore()
        state["orig"] = None
        state["patches"] = None


def ledger(state: dict, name: str, impl: str, expected=()):
    if state.get("ledger") is None:
        from opt_core.counters import Ledger

        state["ledger"] = Ledger(name, impl=impl, origin="core", expected=tuple(expected))
    return state["ledger"]


def census(led, probe: Optional[dict], **facts) -> dict:
    out = dict(led.fields())
    out.pop("facts", None)
    out.pop("min_tokens", None)
    p = probe or {}
    out.update(facts)
    out.update(cc=p.get("cc"), tiles=p.get("tiles"), jax=p.get("jax"))
    return out


def emit(text: str) -> str:
    from opt_core import report

    return report.emit(text)


def provider():
    try:
        from opt_core.kernels import pallas as P  # noqa: WPS433
        from opt_core.kernels.pallas import serve as PS  # noqa: WPS433
    except ImportError as e:
        raise RuntimeError(
            f"af2ig_opt: core_missing:opt_core.kernels.pallas.serve ({e}). Run run.sh install again"
        ) from None
    return P, PS


def served_arms(face: str) -> dict:
    try:
        _, PS = provider()
        counts = dict(PS.report().get("counts") or {})
    except Exception:  # noqa: BLE001
        return {}
    pre = "served:%s:" % face
    return {k[len(pre) :]: int(v) for k, v in counts.items() if k.startswith(pre)}


def refusals(face: str) -> dict:
    try:
        _, PS = provider()
        rep = PS.report()
        counts = dict(rep.get("counts") or {})
    except Exception:  # noqa: BLE001
        return {}
    out = {
        k.split(":", 2)[-1]: int(v)
        for k, v in counts.items()
        if k.startswith("refused:%s:" % face) or (k.startswith("refused:") and face in k)
    }
    return out


def arms_word(d: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(d.items())) or "none"
