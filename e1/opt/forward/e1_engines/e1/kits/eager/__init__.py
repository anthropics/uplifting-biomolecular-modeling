"""Apply the E1 `eager` kit, which aims to match upstream outputs bit for bit.

Call `apply` once, on the fp32 model before its first forward.
"""

from __future__ import annotations

import copy
import functools
import sys
import time

from .. import boundaries, ew1_i64, kvcache, multiseq, pins, tokenmemo, v1, v1_2
from . import anylen, guard

KIT = "v2.0"
MODE = "eager"
LINE_PREFIX = "[e1-opt]"
A3_LEVER = "attn:A3_flex_kernel_options"
MULTISEQ_LEVERS = tuple(f"multiseq:{n}" for n in multiseq.LEVERS)
KVCACHE_LEVERS = tuple(f"kvcache:{n}" for n in kvcache.LEVERS)
TOKENMEMO_LEVERS = ("tokenmemo",)
LEVERS = ("rmsnorm_autotune_pin",) + tuple(v1.LEVERS) + ("ew1_i64_offsets", "anylen_flex") + MULTISEQ_LEVERS + KVCACHE_LEVERS + TOKENMEMO_LEVERS
TESTED_SHAPES = v1_2.TESTED_SHAPES
KitRefused = v1.KitRefused

_BLANK = {"applied": False, "record": None, "model_id": None}
_state = dict(_BLANK)


def kit_files() -> dict:
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    files = {n: os.path.isfile(os.path.join(here, n)) for n in ("__init__.py", "anylen.py", "guard.py")}
    for comp in ("multiseq", "kvcache", "tokenmemo"):
        files[comp + "/__init__.py"] = os.path.isfile(os.path.join(os.path.dirname(here), comp, "__init__.py"))
    return files


def counters_snapshot() -> dict:
    return {
        "v1": v1_2.counters_snapshot(),
        "guard": guard.counters(),
        "anylen": anylen.counters(),
        "multiseq": multiseq.counters(),
        "kvcache": kvcache.counters(),
        "tokenmemo": tokenmemo.counters(),
    }


def counters_delta(prev: dict) -> dict:
    return {
        "v1": v1_2.counters_delta(prev["v1"]),
        "guard": guard.counters(),
        "anylen": anylen.counters(),
        "multiseq": multiseq.counters(),
        "kvcache": kvcache.counters(),
        "tokenmemo": tokenmemo.counters(),
    }


def expected_per_forward(model, B: int, L: int) -> dict:
    return v1_2.expected_per_forward(model, B, L)


def _q(text) -> str:
    return '"' + str(text).replace('"', "'") + '"'


def kit_lines(rec: dict) -> list:
    """Return log lines describing the kit and the state of each optimization."""
    out = [
        (
            f"{LINE_PREFIX} KIT {KIT} mode={MODE} size={rec['size']} gpu_type={rec.get('gpu_class')} "
            f"gpu={_q(rec.get('gpu'))} num_warps={rec.get('num_warps')} optimizations={rec['n_on']}/{len(LEVERS)}"
        )
    ]
    for name in LEVERS:
        st = rec["levers"][name]
        fields = f"name={name}"
        if st.get("note"):
            fields += f" note={_q(st['note'])}"
        if name == "rmsnorm_autotune_pin":
            fields += f" num_warps={rec.get('num_warps')} source={_q(st.get('source', '?'))}"
        if name == "anylen_flex" and st.get("form"):
            fields += f" form={st['form']}"
        out.append(
            f"{LINE_PREFIX} OPTIMIZATION {fields} state={'on' if st['on'] else 'off'}"
            + (f" reason={_q(st['reason'])}" if not st["on"] else "")
        )
    return out


def _limit_batches() -> None:
    """Keep dispatch.py's limit on the batch size when its patches aren't installed."""
    from E1 import modeling

    upstream = modeling.E1Model.forward

    @functools.wraps(upstream)
    def forward(self, input_ids, *args, **kwargs):
        if input_ids.is_cuda and input_ids.numel() * self.config.hidden_size > 2**31:
            raise ValueError(
                f"A batch of {input_ids.numel()} tokens is too large for E1's RMSNorm kernel. Use at most "
                f"{2**31 // self.config.hidden_size}."
            )
        return upstream(self, input_ids, *args, **kwargs)

    if getattr(upstream, "__globals__", None) is vars(modeling):
        modeling.E1Model.forward = forward


def pin_another_size(first: str, size: str) -> None:
    """Give each size of model in this process its own RMSNorm autotune config."""
    import torch
    from E1.modeling import layer_norm

    if layer_norm is None or not torch.cuda.is_available():
        return
    tuner = pins.rmsnorm_autotuner()
    tuners = vars(tuner).setdefault("by_width", {pins.WEIGHTS[first]["hidden_size"]: copy.copy(tuner)})
    if (width := pins.WEIGHTS[size]["hidden_size"]) not in tuners:
        earlier = tuner.configs
        pins.apply_autotune_pin(size)
        tuners[width], tuner.configs = copy.copy(tuner), earlier

    def run(x, *args, **kwargs):
        return type(tuner).run(tuners.get(x.shape[-1], tuner), x, *args, **kwargs)

    tuner.run = run


def declines(model, size: str, det: bool) -> bool:
    """Warn and return True if the kit can't be applied."""
    import torch
    from E1.model import flash_attention, flex_attention
    from E1.modeling import E1ForMaskedLM, layer_norm
    from .. import stand_aside

    slower = "The call runs the original code, which is slower, and its rounding can differ from a normal run's."
    if not torch.cuda.is_available():
        stand_aside("all optimizations", "PyTorch can't use a GPU", slower)
    elif layer_norm is None:
        stand_aside("all optimizations", "E1 couldn't load its RMSNorm kernel", slower)
    elif not flash_attention.is_flash_attention_available():
        stand_aside("all optimizations", "flash-attn is missing or turned off", slower)
    elif not hasattr(flex_attention.flex_attention, "_torchdynamo_orig_callable"):
        stand_aside("all optimizations", "torch.compile is turned off", slower)
    elif not all(
        getattr(module, "__version__", "").startswith("2.8.") for module in (torch, sys.modules.get("flash_attn"))
    ):
        stand_aside("all optimizations", "they need torch 2.8 and flash-attn 2.8", slower)
    elif isinstance(model, E1ForMaskedLM) and all(
        weight.dtype == torch.float32 and weight.is_cuda for weight in model.parameters()
    ):
        config = model.config
        heads = {config.num_attention_heads, config.num_key_value_heads}
        layers = config.gated_mlp and 1 < config.global_attention_every_n_layers <= config.num_hidden_layers
        if (
            layers
            and config.clip_qkv is not None
            and config.hidden_act == "silu"
            and heads == {config.hidden_size / 64}
        ):
            return False
        stand_aside("all optimizations", "the model's attention or MLP differs from the original models'")
    else:
        stand_aside("all optimizations", "the model isn't a plain E1ForMaskedLM in float32 on a GPU")
    boundaries.install()
    if layer_norm is None:
        return True
    _limit_batches()
    if det:  # Clear autotune results cached by earlier calls.
        pins.rmsnorm_autotuner().cache.clear()
    pins.apply_autotune_pin(size)  # Pin the RMSNorm autotune config so runs stay reproducible.
    return True


def apply(model, **options) -> dict:
    """Apply the kit, with the model temporarily in eval mode."""
    training = [module for module in model.modules() if module.training]
    try:
        for module in training:
            module.training = False
        return _apply(model, **options)
    finally:
        for module in training:
            module.training = True


def _apply(model, *, size: str, det: bool = False, require_gpu: bool = True, verbose: bool = True, **_) -> dict:
    """Apply the kit's optimizations, rolling back if any fails."""
    import torch
    from .. import described, stand_aside
    from . import dispatch

    if _state["applied"]:
        raise KitRefused("The optimizations are already applied in this process, and only one model can have them")
    if size not in pins.WEIGHTS:
        raise KitRefused(f"Unknown model size {size!r} (expected one of {', '.join(pins.WEIGHTS)})")
    t0 = time.perf_counter()
    if det:  # Clear autotune results cached by earlier calls.
        pins.rmsnorm_autotuner().cache.clear()
    pin = pins.apply_autotune_pin(size)  # Pin the RMSNorm autotune config before the first forward.
    boundaries.install()
    surveyed = dispatch.survey(model)
    rec12 = v1_2.apply(model, size=size, num_warps=int(pin["num_warps"]), require_gpu=require_gpu, det=det)
    try:
        from ..ew1 import patches as _ew1p

        cfg = model.config
        i64 = ew1_i64.install()
        grec = guard.install(model, _ew1p._state, int(cfg.hidden_size), int(cfg.intermediate_size), bound=guard.INT64_BOUND)
        frec = anylen.install("hybrid")
        mrec = multiseq.install()
        krec = kvcache.install(model)
        trec = tokenmemo.install()
        dispatch.install(model, *surveyed)
    except Exception as e:
        for undo in (
            dispatch.uninstall, tokenmemo.uninstall, kvcache.uninstall, multiseq.uninstall, anylen.uninstall,
            guard.uninstall, ew1_i64.uninstall, v1_2.unapply,
        ):
            try:
                undo()
            except Exception:
                pass
        if dispatch.survey(model) == (surveyed[0], None):  # Everything has been undone.
            stand_aside("all optimizations", f"one couldn't be installed ({described(e)})")
            _limit_batches()
            return {}
        raise KitRefused(f"An optimization couldn't be installed ({type(e).__name__}: {e})") from e
    levers = {name: {"on": True} for name in LEVERS}
    levers["rmsnorm_autotune_pin"]["source"] = (
        "default for an untested GPU" if pin.get("uncensused") else "default for this GPU and model size"
    )
    if not det and pin["num_warps"] in pins._EARLIER_PICKS:
        levers["rmsnorm_autotune_pin"]["source"] = "an earlier call"
    if not rec12["A3"]:
        levers[A3_LEVER] = {"on": False, "reason": f"disabled for {rec12['gpu_class']}: {rec12['A3_cite']}"}
    elif rec12.get("A3_untested"):
        levers[A3_LEVER]["note"] = rec12["A3_cite"]
    if not v1._state["precast_linears"]:
        levers["P1_precast"] = {"on": False, "reason": "these weights must stay in float32"}
    levers["anylen_flex"]["form"] = frec["form"]
    if not rec12["A3"]:
        levers["multiseq:flex_opts"]["note"] = (
            f"using PyTorch's default kernel options on {rec12['gpu_class']}, as the original does"
        )
    rec = {
        "kit": KIT,
        "mode": MODE,
        "size": size,
        "gpu": rec12.get("gpu"),
        "gpu_class": rec12.get("gpu_class"),
        "num_warps": rec12.get("num_warps"),
        "det": bool(det),
        "pin": {k: pin[k] for k in pin if k in ("num_warps", "uncensused", "gpu", "kernel")},
        "levers": levers,
        "n_on": sum(1 for v in levers.values() if v["on"]),
        "v1_2": rec12,
        "ew1_i64": i64,
        "guard": grec,
        "anylen": frec,
        "multiseq": mrec,
        "kvcache": krec,
        "tokenmemo": trec,
        "apply_s": round(time.perf_counter() - t0, 3),
        "torch": torch.__version__,
    }
    rec["lines"] = kit_lines(rec)
    _state.update({"applied": True, "record": rec, "model_id": id(model)})
    if verbose:
        from e1_opt import report

        for ln in filter(report.should_print, rec["lines"]):
            print(ln, flush=True)
    return rec


def unapply() -> None:
    """Undo the optimizations in reverse order.

    The RMSNorm autotune pin and the `boundaries` patch stay in place.
    """
    if not _state["applied"]:
        return
    from . import dispatch

    for undo in (
        dispatch.uninstall, tokenmemo.uninstall, kvcache.uninstall, multiseq.uninstall, anylen.uninstall,
        guard.uninstall, ew1_i64.uninstall, v1_2.unapply,
    ):
        try:
            undo()
        except Exception:
            pass
    _state.clear()
    _state.update(_BLANK)


def applied() -> dict | None:
    return _state["record"] if _state["applied"] else None


def stamp() -> dict:
    if not _state["applied"]:
        raise KitRefused("The optimizations are not applied in this process")
    from . import dispatch

    with dispatch.levers_on():
        return {
            "kit": KIT,
            "mode": MODE,
            "kit_files": kit_files(),
            "levers": LEVERS,
            "v1_2": v1_2.stamp(),
            "guard": guard.counters(),
            "anylen": {"in_force": anylen.in_force(), "counters": anylen.counters()},
            "ew1_i64": ew1_i64.in_force(),
            "multiseq": {"in_force": multiseq.in_force(), "counters": multiseq.counters()},
            "kvcache": {"in_force": kvcache.in_force(), "counters": kvcache.counters()},
            "tokenmemo": {"in_force": tokenmemo.in_force(), "counters": tokenmemo.counters()},
        }
