"""Runtime that hooks Enformer SavedModel loading and rewrites its prediction graph."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
import threading
import time
import weakref

PREFIX = "[enformer-deepmind-opt]"
MODE = "exact"
OPT_HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT_ROOT = os.path.dirname(OPT_HOME)
PINS_PATH = os.path.join(KIT_ROOT, "stock", "PINS.json")
TESTED_TF = "2.17.1"  # The TensorFlow version whose GPU arithmetic the ops reproduce.
TESTED_CARDS = {(9, 0): "H100 / H200", (8, 0): "A100"}
INPUT_LENGTH = 393_216  # Input length in bp. The graph crops to the central 196,608 bp.
HEADS = ("human", "mouse")


class ActivationError(RuntimeError):
    """Raised when enable(strict=True) fails or apply() is called incorrectly."""


class _PendingReport(dict):
    """The report of an enable() that is waiting for a model. Reading it starts the kit."""

    def __bool__(self):
        return True

    def __repr__(self):
        return "<the kit starts when a model is loaded>" if _HOOKS.get("pending") is self else super().__repr__()


def _read_report(report, method, *args):
    if _HOOKS.get("pending") is report:
        enable(trigger="enable()")
    elif dict.__len__(report) == 1:  # disable() was called before the kit started.
        report.update(resolve(dry_run=False), trigger="enable()", visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    return method(report, *args)


for _name in "__getitem__ __contains__ __iter__ __len__ __eq__ __ne__ __str__ get pop items keys values copy".split():
    setattr(_PendingReport, _name, functools.partialmethod(_read_report, getattr(dict, _name)))

_LOCK = threading.RLock()
_REPORT: dict | None = None
_HOOKS = {"replaced": [], "engage": None}
_MODELS = weakref.WeakKeyDictionary()  # Weak keys, so a dropped model's GPU memory is freed.
_COUNTER = {"n": 0}


def log(line: str) -> str:
    print(line, file=sys.stderr, flush=True)
    return line


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def line_of(rep: dict) -> str:
    if not rep.get("active"):
        return f"{PREFIX} NOT ACTIVE mode={MODE} reason={rep.get('reason') or 'unknown'}"
    g = rep.get("gpu") or {}
    gpu = f"{g['name']}(sm{g['sm'][0]}{g['sm'][1]})" if g.get("name") else "none"
    core = f"mode={MODE} gpu={gpu} kit={rep['kit_version']} levers={','.join(rep['levers'])} build={rep['build']}"
    head, tail = ("DRY", "") if rep.get("dry_run") else ("ACTIVE", " applied=deferred")
    notes = f" notes={'; '.join(rep['notes'])}" if rep.get("notes") else ""
    if not verbose():
        return f"{PREFIX} {head} mode={MODE} gpu={gpu}{notes}"
    return f"{PREFIX} {head} {core}{tail}{notes}"


def _device() -> dict:
    """Return GPU 0's name and compute capability, or why there is none."""
    try:
        import tensorflow as tf
    except Exception as e:  # noqa: BLE001
        return {"name": None, "reason": f"cannot import TensorFlow ({type(e).__name__}: {e})"}
    gpus = tf.config.get_visible_devices("GPU")
    if not gpus:
        reason = "no CUDA device visible to TensorFlow. Results on a CPU differ slightly from those on a GPU"
        return {"name": None, "reason": reason, "tensorflow": tf.__version__}
    det = tf.config.experimental.get_device_details(gpus[0])
    cc = det.get("compute_capability") or (0, 0)
    return {
        "name": det.get("device_name") or gpus[0].name,
        "sm": (int(cc[0]), int(cc[1])),
        "tensorflow": tf.__version__,
        "n_gpus": len(gpus),
    }


def _versions() -> dict:
    from importlib import metadata

    out = {}
    for dist in ("tensorflow", "tensorflow-hub", "numpy"):
        try:
            out[dist] = metadata.version(dist)
        except Exception:  # noqa: BLE001
            out[dist] = None
    return out


def pins() -> dict:
    with open(PINS_PATH, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(dry_run: bool) -> dict:
    """Check whether the kit can run here and return the report."""
    from . import _levers, __version__

    rep = {
        "mode": MODE,
        "active": False,
        "dry_run": dry_run,
        "reason": None,
        "notes": [],
        "gpu": None,
        "kit_version": __version__,
        "levers": list(_levers.LEVERS),
        "build": None,
        "stack": None,
        "package": OPT_HOME,
    }
    dev = _device()
    rep["gpu"] = dev
    if not dev.get("name"):
        rep["reason"] = dev["reason"]
        return rep
    sm = tuple(dev["sm"])
    if not os.path.isfile(PINS_PATH):
        rep["reason"] = f"{PINS_PATH} is missing. Run 'bash run.sh install' in the enformer_deepmind directory"
        return rep
    try:
        # Raises if the op library can't be verified or loaded, or doesn't support this GPU.
        rep["build"] = _levers.build_label(sm)
    except Exception as e:  # noqa: BLE001
        rep["reason"] = f"{type(e).__name__}: {e}"
        return rep
    if sm not in TESTED_CARDS:
        rep["notes"].append(
            f"untested GPU with compute capability {sm[0]}.{sm[1]} (tested: "
            f"{', '.join(f'{a}.{b} on {n}' for (a, b), n in TESTED_CARDS.items())})"
        )
    st = _versions()
    rep["stack"] = st
    if st.get("tensorflow") != TESTED_TF:
        rep["notes"].append(
            f"tensorflow {st.get('tensorflow')} differs from the tested {TESTED_TF}, so outputs may not match the "
            "original model's exactly"
        )
    want_hub = pins().get("pins", {}).get("tensorflow-hub")
    if want_hub and st.get("tensorflow-hub") not in (None, want_hub):
        rep["notes"].append(f"tensorflow-hub {st['tensorflow-hub']} differs from the tested {want_hub}")
    rep["active"] = True
    return rep


def check() -> dict:
    """Print whether the kit can run here, without applying it."""
    rep = resolve(dry_run=True)
    log(line_of(rep))
    return rep


def status() -> dict:
    if "pending" in _HOOKS:
        enable(trigger="enable()")
    rep = dict(
        _REPORT
        or {
            "mode": MODE,
            "active": False,
            "reason": "no Enformer has been loaded yet" if _HOOKS["engage"] else "enable() has not been called",
        }
    )
    rep["models"] = [
        {
            "index": r["index"],
            "applied": r["fn"] is not None,
            "stock_reason": r["stock_reason"],
            "calls": r["calls"],
            "stock_calls": r["stock_calls"],
        }
        for r in _MODELS.values()
    ]
    return rep


def enable(*, strict: bool = False, trigger: str | None = None) -> dict:
    """Enable the kit for every Enformer SavedModel in this process, even if already loaded.

    With `strict`, raise ActivationError if the kit cannot run.
    """
    global _REPORT
    with _LOCK:
        if _REPORT is not None and _REPORT.get("active") and not _REPORT.get("dry_run"):
            return _REPORT
        if not (strict or trigger or _REPORT) and _wait_for_model():
            if "pending" not in _HOOKS:
                log(f"{PREFIX} ENABLED mode={MODE} (the GPU is checked when a model is loaded)")
            return _HOOKS.setdefault("pending", _PendingReport(mode=MODE))
        rep = resolve(dry_run=False)
        rep["trigger"] = trigger or "enable()"
        rep["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        if rep["active"]:
            _MODELS.clear()  # Forget models that an earlier failed enable() left unoptimized.
        if rep["active"] or not strict:
            try:
                install_hooks()
            except Exception as e:  # noqa: BLE001
                _remove_hooks()
                reason = f"cannot attach to TensorFlow's model loader ({type(e).__name__}: {e})"
                rep.update(active=False, reason=rep["reason"] or reason)
        _REPORT = rep
        _HOOKS.pop("pending", {}).update(rep)
        log(line_of(rep))
        if not rep["active"]:
            if strict:
                raise ActivationError(rep["reason"])
            fall_back(rep["reason"])
        return rep


def _wait_for_model() -> bool:
    """Hook the loader without starting CUDA, so that the user can still choose a GPU or fork."""
    try:
        from tensorflow.python.eager import context

        if context.context()._physical_devices is not None:  # noqa: SLF001
            return False
        install_hooks(lambda: enable(trigger="enable()"))
    except Exception:  # noqa: BLE001
        _remove_hooks()
        return False
    return True


def apply(obj, batch_sizes=()) -> dict:
    """Rewrite `obj`'s prediction graph now and warm it up at each batch size.

    Requires enable() or ENFORMER_DEEPMIND_OPT=exact.
    """
    if not (_REPORT or _HOOKS["replaced"]):
        raise ActivationError("Call enformer_deepmind_opt.enable() before apply()")
    import numpy as np

    with _LOCK:
        restored = _prediction_function(obj)
        rec = _record(restored)
        if rec is None:
            raise ActivationError(
                "apply() expects the Enformer SavedModel, whose predict_on_batch takes one float32 "
                "tensor of shape (None, 393216, 4)"
            )
        fn = _rewritten(rec) or restored
        t0 = time.perf_counter()
        for b in batch_sizes:
            out = fn(np.zeros((int(b), INPUT_LENGTH, 4), np.float32))
            _ = [v.shape for v in out.values()]
            rec["warmed"].add(int(b))
        _sync()
        return {
            "index": rec["index"],
            "levers": rec["levers"],
            "apply_cost_s": rec["cost_s"],
            "warm_cost_s": round(time.perf_counter() - t0, 2),
            "batch_sizes": sorted(rec["warmed"]),
        }


def disable() -> dict:
    """Remove the hooks so every model runs its original graph."""
    global _REPORT
    with _LOCK:
        removed = []
        for rec in list(_MODELS.values()):
            removed.append(rec["index"])
            if verbose():
                log(f"{PREFIX} REMOVED model#{rec['index']}")
        _MODELS.clear()
        _remove_hooks()
        _HOOKS.pop("pending", None)
        _REPORT = None
        return {"removed": removed}


def install_hooks(engage=None) -> None:
    if _HOOKS["replaced"]:
        return
    from tensorflow.python.saved_model import function_deserialization, load

    cls = function_deserialization.RestoredFunction
    for owner, name, hook in (
        (load, "load_partial", _load),
        (cls, "__call__", _predict),
        (cls, "get_concrete_function", _get_concrete_function),
    ):
        stock = getattr(owner, name)
        _HOOKS["replaced"].append((owner, name, stock))
        setattr(owner, name, _hooked(stock, hook))
    _HOOKS["engage"] = engage


def fall_back(reason: str) -> None:
    """Warn that the original model will run. The hooks then only check the weights and the batch size."""
    _HOOKS["engage"] = None
    lost = "full check of its weights" if _HOOKS["replaced"] else "check of its weights or batch size"
    log(f"{PREFIX} WARNING: running the original model, with no speed-up and no {lost}: {reason}")


def _hooked(stock, hook):
    from tensorflow.python.autograph.impl import api

    api.autograph_artifact(hook)  # Keep AutoGraph from converting the hook inside a tf.function.

    @functools.wraps(stock)
    def hooked(*args, **kwargs):
        return hook(stock, *args, **kwargs)

    return hooked


def _remove_hooks() -> None:
    for owner, name, stock in _HOOKS["replaced"]:
        setattr(owner, name, stock)
    _HOOKS.update(replaced=[], engage=None)


def _prediction_function(obj):
    return getattr(getattr(obj, "model", obj), "predict_on_batch", None)


def is_enformer(fn) -> bool:
    try:
        (cf,) = fn.concrete_functions
        (spec,), kwargs = cf.structured_input_signature
        return (
            not kwargs
            and spec.dtype.name == "float32"
            and spec.shape.as_list()[1:] == [INPUT_LENGTH, 4]
            and cf.structured_outputs.keys() == set(HEADS)
        )
    except Exception:  # noqa: BLE001
        return False


def _load(stock, export_dir, *args, **kwargs):
    loaded = stock(export_dir, *args, **kwargs)
    if rec := _record(_prediction_function(loaded.get("root"))):
        rec["export_dir"] = export_dir
        _say_weights(rec, _weights_note(rec, quick=True))
    return loaded


def _record(fn):
    if not is_enformer(fn):
        return None
    with _LOCK:
        if fn not in _MODELS:
            if _HOOKS["engage"]:
                _HOOKS["engage"]()
            if (
                _REPORT
                and not _COUNTER["n"]
                and _REPORT.get("visible_devices") != os.environ.get("CUDA_VISIBLE_DEVICES")
            ):
                log(
                    f"{PREFIX} WARNING: CUDA_VISIBLE_DEVICES was changed after enable() started CUDA, so this process "
                    "ignores the change. Restart Python and set it before calling enable()."
                )
            _COUNTER["n"] += 1
            _MODELS[fn] = {
                "index": _COUNTER["n"],
                "cf": fn.concrete_functions[0],
                "fn": None,
                "fns": {},
                "levers": [],
                "cost_s": None,
                "stats": None,
                "stock_reason": None,
                "said": set(),
                "calls": 0,
                "stock_calls": 0,
                "warmed": set(),
                "export_dir": None,
            }
            if _REPORT and not _REPORT["active"]:
                _MODELS[fn]["stock_reason"] = _REPORT["reason"]
        return _MODELS[fn]


def _leave_to_stock(rec: dict, why: str) -> None:
    rec["stock_reason"] = f"{why}, so the original code is used"
    log(f"{PREFIX} WARNING: model#{rec['index']} has no speed-up: {rec['stock_reason']}.")


def _build(rec: dict, options: bytes, without: tuple) -> None:
    """Rewrite the prediction graph, or record why the model runs its original graph."""
    from . import _graph, _levers, ops

    t0 = time.perf_counter()
    try:
        ops.load()
        fn, stats = _graph.rewrite(
            rec["cf"], {name: _levers.REWRITES[name] for name in _levers.LEVERS if name not in without}
        )
    except Exception as e:  # noqa: BLE001
        _leave_to_stock(rec, f"the optimizations could not be applied ({type(e).__name__}: {e})")
        return
    if without:
        log(f"{PREFIX} WARNING: model#{rec['index']} is a little slower with TensorFlow's arithmetic optimizer off.")
    rec["fns"][options] = fn
    rec.update(fn=fn, stats=stats, levers=list(stats), cost_s=round(time.perf_counter() - t0, 2))
    note = _weights_note(rec)
    if verbose():
        log(f"{PREFIX} APPLIED model#{rec['index']} levers={','.join(rec['levers'])} cost={rec['cost_s']}s{note}")
    else:
        _say_weights(rec, note)


def _say_weights(rec: dict, note: str) -> None:
    if note != " weights=deepmind/enformer/1" and note not in rec["said"]:
        rec["said"].add(note)
        log(f"{PREFIX} model#{rec['index']}{note}")


def _weights_note(rec: dict, quick: bool = False) -> str:
    """Return a log suffix saying whether the SavedModel files match deepmind/enformer/1.

    `quick` skips the large data file. The index file still has a checksum of each variable.
    """
    d = rec.get("export_dir")
    try:
        want = pins()["weights"]["tfhub:deepmind/enformer/1"]["files"]
        if not d or not os.path.isdir(d := os.path.abspath(d)):
            return " weights=unverified (not checked, because the model's directory is unknown)"
        for rel, meta in want.items():
            if quick and ".data-" in rel:
                continue
            p = os.path.join(d, rel)
            if not os.path.isfile(p) or sha256_file(p) != meta["sha256"]:
                return (
                    f" weights=untested (the files in {d} differ from deepmind/enformer/1; the optimizations "
                    "were not tested with them)"
                )
        return " weights=deepmind/enformer/1"
    except Exception as e:  # noqa: BLE001
        return f" weights=unverified (could not check the model's files: {type(e).__name__})"


def _predict(stock, restored, /, *args, **kwargs):
    import tensorflow as tf

    if rec := _record(restored):
        if _REPORT and not _REPORT["active"]:
            pass
        elif len(args) != 1 or kwargs or not _conforms(args[0]):
            _say_stock_call(
                rec, _why_stock() or f"its input is not a float32 array or tensor of shape (batch, {INPUT_LENGTH}, 4)"
            )
        elif fn := _rewritten(rec):
            rec["calls"] += 1
            try:
                return fn(args[0])
            except tf.errors.ResourceExhaustedError:  # The original needs even more memory.
                raise
            except tf.errors.OpError as e:
                outputs = stock(restored, *args)  # Raises too, unless only the optimizations are at fault.
                _leave_to_stock(rec, f"an optimized call failed ({type(e).__name__}: {e.message.strip()})")
                rec["fns"].clear()
                return outputs
        _check_batch(rec, *args[:1])
        rec["stock_calls"] += 1
    outputs = stock(restored, *args, **kwargs)
    if rec and not _tf32_is_on():
        rec.setdefault("tf32", False)
    return outputs


def _check_batch(rec: dict, x=()) -> None:
    """Raise if `x` has enough sequences to abort the original model."""
    import tensorflow as tf
    from . import _graph

    if tf.__version__ != TESTED_TF or not tf.executing_eagerly():
        return
    size = len(x) if isinstance(x, (list, tuple)) else next(iter(getattr(x, "shape", ())), 0) or 0
    if _graph.MOST_WINDOWS < size < INPUT_LENGTH and tf.config.get_visible_devices("GPU") and not _why_stock():
        if "original" not in rec:
            rec["original"] = _graph.Graph(rec["cf"].graph.as_graph_def(), rec["cf"]).is_original()
        if rec["original"]:
            # On a small GPU the original runs out of memory instead, and scripts may catch that to shrink their batch.
            _graph.check_batch_size(size, functools.partial(tf.errors.ResourceExhaustedError, None, None))


def _get_concrete_function(stock, restored, /, *args, **kwargs):
    if rec := _record(restored):
        _say_stock_call(rec, "it is called through get_concrete_function()")
    return stock(restored, *args, **kwargs)


def _tf32_is_on() -> bool:
    import tensorflow as tf

    return tf.config.experimental.tensor_float_32_execution_enabled() and os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"


def _rewritten(rec: dict):
    from ._graph import as_tensor

    # The pooling op matches upstream only with TF32 on.
    # Upstream keeps the execution plan from its first call, so remember that call's TF32 setting.
    tf32 = _tf32_is_on()
    why = _why_stock()  # Such a call may make no plan, so it only counts with TF32 off.
    if not (why and tf32) and not rec.setdefault("tf32", tf32):
        why = "TF32 was off at its first call"
    if why:
        _say_stock_call(rec, why)
        return None
    # Bypass the restored function so later calls don't reuse a plan built with TF32 off.
    if not tf32 and not rec["stock_reason"]:
        _say_stock_call(
            rec,
            "TF32 is turned off after its first call. Outputs may then differ by rounding from a "
            "run without this package",
        )
        return lambda x: _check_batch(rec, x) or rec["cf"](as_tensor(x))
    passes = _graph_options().rewrite_options
    # `biasres` reproduces the arithmetic optimizer's bias-add order, and `biasgelu` requires `biasres`.
    without = (
        ("biasres", "biasgelu") if passes.arithmetic_optimization == passes.OFF or passes.disable_meta_optimizer else ()
    )
    options = passes.SerializeToString()  # Cache a graph per option set, since the options can change its constants.
    with _LOCK:
        if options not in rec["fns"] and rec["stock_reason"] is None:
            _build(rec, options, without)
    return rec["fns"].get(options)


def _graph_options():
    import tensorflow as tf
    from tensorflow.python.eager import context

    return tf.compat.v1.ConfigProto.FromString(
        context.context().function_call_options.config_proto_serialized
    ).graph_options


def _say_stock_call(rec: dict, why: str) -> None:
    if why not in rec["said"]:
        rec["said"].add(why)
        log(f"{PREFIX} WARNING: model#{rec['index']} runs the original code, with no speed-up, when {why}.")


def _why_stock():
    import tensorflow as tf
    from tensorflow.python.eager import context

    if not tf.executing_eagerly():
        return "it is called inside a tf.function"
    try:
        from tensorflow.python.eager import record  # TensorFlow 2.13+ location.
    except ImportError:
        from tensorflow.python.eager import tape as record  # Older TensorFlow location.
    if record.could_possibly_record():
        return "a tf.GradientTape is recording"
    if context.context().device_spec.device_type == "CPU":
        return "it is called in a CPU device scope"
    if (_REPORT or {}).get("gpu", {}).get("n_gpus") and not tf.config.get_visible_devices("GPU"):
        return "the GPUs are hidden from TensorFlow"
    # The rewritten graph's outputs differ from upstream's under XLA or AMP.
    options = _graph_options()
    passes = options.rewrite_options
    if options.optimizer_options.global_jit_level > 0 or re.search(
        r"--tf_xla_auto_jit=(?!0|-1)", os.environ.get("TF_XLA_FLAGS", "")
    ):
        return "XLA auto-clustering is on"
    if passes.auto_mixed_precision == passes.ON:
        return "automatic mixed precision is on"
    return None


def _conforms(x) -> bool:
    try:
        shape = tuple(int(d) for d in x.shape)
        name = getattr(getattr(x, "dtype", None), "name", str(getattr(x, "dtype", "")))
    except Exception:  # noqa: BLE001
        return False
    return len(shape) == 3 and shape[0] >= 1 and shape[1] == INPUT_LENGTH and shape[2] == 4 and name == "float32"


def _sync():
    try:
        import tensorflow as tf

        tf.test.experimental.sync_devices()
    except Exception:  # noqa: BLE001
        pass
