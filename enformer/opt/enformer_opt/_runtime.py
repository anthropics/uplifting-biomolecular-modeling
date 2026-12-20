"""Runtime that hooks Enformer.forward and applies the kit to each model.

The kit is applied at the first forward it can handle, or through `apply`.
"""

from __future__ import annotations

import functools
import importlib
import os
import re
import sys
import threading
import time
import traceback
import weakref

PREFIX = "[enformer-opt]"
MODE = "exact"
UPSTREAM_DIST, UPSTREAM_VERSION = "enformer-pytorch", "0.8.12"  # Upstream package and version that the kit reproduces.
TESTED_TORCH = "2.13.0+cu130"  # Other builds log a note and may fall back to upstream.
MODEL_MODULE, MODEL_CLASS = "enformer_pytorch.modeling_enformer", "Enformer"
WINDOW = 196_608  # Only this sequence length uses CUDA graphs.
KIT_PACKAGE = "enformer_opt.kits.v0_2"
OPT_HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT_HOME = os.path.join(OPT_HOME, "forward", "enformer_kit")
BIN_DIR = os.path.join(OPT_HOME, "forward", "bin")  # Kit extensions: sm_90 cubin plus compute_90 PTX.
# GPUs the kit was tested on. Other supported GPUs run with a note.
TESTED_CARDS = {(9, 0): "H100 / H200", (8, 0): "A100"}


class ActivationError(RuntimeError):
    """Raised when `enable(strict=True)` fails or `apply` is called while the kit is inactive."""


_LOCK = threading.RLock()
_REPORT: dict | None = None
_HOOK = {"installed": False, "cls": None, "forward": None, "deferred": None}
_MODELS: dict = {}
_GPU = {}  # The kit uses one GPU per process, since the attention extension is set up once per process.
_SAID = set()
_COUNTER = {"n": 0}
_ENABLING = False  # True while enable() imports upstream, so the autoload finder stays inactive.


def log(line: str) -> str:
    print(line, file=sys.stderr, flush=True)
    return line


def _log_verbose(line: str) -> None:
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        log(line)


def _say_once(text: str) -> None:
    if text not in _SAID:
        _SAID.add(text)
        log(f"{PREFIX} {text}")


def _warn_off(reason: str) -> None:
    note = ". Results on a CPU can differ slightly from those on a GPU" if "no CUDA device" in reason else ""
    log(f"{PREFIX} WARNING: running the original model without optimizations: {reason}{note}")


def _gpu_label(rep: dict) -> str:
    g = rep.get("gpu") or {}
    return f"{g['name']}(sm{g['sm'][0]}{g['sm'][1]})" if g.get("name") else "none"


def line_of(rep: dict) -> str:
    if not rep.get("active"):
        return f"{PREFIX} NOT ACTIVE mode={MODE} reason={rep.get('reason') or 'unknown'}"
    core = (
        f"mode={MODE} gpu={_gpu_label(rep)} kit={rep['kit_version']} "
        f"levers={','.join(rep['levers'])} build={rep['build']}"
    )
    head = "DRY" if rep.get("dry_run") else "ACTIVE"
    notes = f" notes={'; '.join(rep['notes'])}" if rep.get("notes") else ""
    return f"{PREFIX} {head} {core}{notes}"


def _device() -> dict:
    """Describe CUDA device 0, or give the reason there is none."""
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {"name": None, "reason": f"cannot import torch ({type(e).__name__}: {e})"}
    if not torch.cuda.is_available():
        return {"name": None, "reason": "no CUDA device visible (torch.cuda.is_available() is False)"}
    p = torch.cuda.get_device_properties(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "sm": (p.major, p.minor),
        "memory_mib": int(p.total_memory // (1 << 20)),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


def _upstream_version() -> str | None:
    try:
        from importlib import metadata

        return metadata.version(UPSTREAM_DIST)
    except Exception:  # noqa: BLE001
        return None


def _kit():
    """Import and return the kit module."""
    from . import __path__

    if not os.path.isdir(os.path.join(KIT_HOME, "enformer_engines", "enformer", "kits", "v0_2")):
        raise FileNotFoundError(
            f"files are missing from {KIT_HOME} (enformer_opt needs an editable install: run 'bash run.sh install')"
        )
    if (folder := os.path.join(KIT_HOME, "enformer_engines", "enformer")) not in __path__:
        __path__.append(folder)
    return importlib.import_module(KIT_PACKAGE)


def _so_paths(kit) -> dict:
    return {key: os.path.join(BIN_DIR, kit.KIT_PINS[key]) for key in kit.BINARIES}


def resolve(dry_run: bool) -> dict:
    """Decide whether and how the kit can run here."""
    rep = {
        "mode": MODE, "active": False, "dry_run": dry_run, "reason": None, "notes": [], "gpu": None,
        "kit_version": None, "levers": [], "build": None, "binaries": {}, "upstream": None, "package": OPT_HOME,
    }
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        _say_once(
            "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with "
            "no error. On those GPUs, request a whole GPU."
        )
    up = _upstream_version()
    rep["upstream"] = up
    if up != UPSTREAM_VERSION:
        rep["reason"] = (
            f"{UPSTREAM_DIST} {up} is installed, but {UPSTREAM_VERSION} is required (run 'bash run.sh install')"
            if up
            else f"{UPSTREAM_DIST} is not installed (run 'bash run.sh install')"
        )
        return rep
    dev = _device()  # Initializes CUDA, so it runs after the version check.
    rep["gpu"] = dev
    if not dev.get("name"):
        rep["reason"] = dev["reason"]
        return rep
    try:
        kit = _kit()
        stamp = kit.check_files(_so_paths(kit))
    except Exception as e:  # noqa: BLE001
        rep["reason"] = f"{type(e).__name__}: {e}"
        return rep
    cp = stamp.get("class_pins")
    sm = tuple(dev["sm"])
    if cp:
        rep["build"] = f"class:{cp['slug']}"
        if cp.get("serves"):
            rep["notes"].append(f"untested GPU: {cp['serves']}")
    elif sm == tuple(kit.KIT_PINS["sm"]):
        rep["build"] = "sm_90"
    else:
        rep["build"] = "sm_90-ptx"
        rep["notes"].append(
            f"untested GPU: the driver will compile the sm_90 kernels for sm_{sm[0]}{sm[1]} when they are loaded"
        )
    if sm not in TESTED_CARDS and not any("untested" in n for n in rep["notes"]):
        rep["notes"].append(
            f"untested GPU: compute capability {sm[0]}.{sm[1]} (tested: "
            f"{', '.join(f'{a}.{b} {n}' for (a, b), n in TESTED_CARDS.items())})"
        )
    if dev.get("torch") != TESTED_TORCH:
        rep["notes"].append(
            f"torch {dev.get('torch')} differs from the tested {TESTED_TORCH} (the optimizations are used if their "
            "kernels can run, but outputs were only verified to match the original with the tested version)"
        )
    rep.update(
        active=True,
        kit_version=kit.KIT_PINS["version"],
        levers=list(kit.KIT_PINS["levers"]),
        binaries={k: {"path": stamp.get(f"{k}_path"), "sha256": stamp.get(f"{k}_sha256")} for k in kit.BINARIES},
    )
    return rep


def check() -> dict:
    """Print whether the kit can run here, without applying it."""
    rep = resolve(dry_run=True)
    if rep["active"]:
        try:
            importlib.import_module(MODEL_MODULE)
        except Exception as e:  # noqa: BLE001
            rep.update(active=False, reason=f"cannot import {MODEL_MODULE} ({type(e).__name__}: {e})")
    log(line_of(rep))
    return rep


def status() -> dict:
    _end_deferral()
    _finish_enable(_HOOK.get("pending"))
    rep = dict(_REPORT or {"mode": MODE, "active": False, "reason": "enable() has not been called"})
    rep["models"] = [
        {
            "index": r["index"],
            "applied": r["handle"] is not None,
            "batch_sizes": sorted(getattr(r["handle"], "graphs", {}) or {}),
            "eager_calls": r["eager_calls"],
            "other_lengths": list(r["other_lengths"]),
        }
        for r in list(_MODELS.values())
    ]
    return rep


class _PendingReport(dict):
    """The report of an enable() that has not yet looked at the GPU. Reading it makes it look, but printing does not."""

    waiting = True

    def __bool__(self):
        return True

    def __repr__(self):
        return f"<mode={MODE}, GPU not checked yet>" if self.waiting else super().__repr__()

    def __reduce__(self):
        return dict, (dict(self),)

    def _read(self, method, *args):
        _finish_enable(self)
        return method(self, *args)


for _name in (
    "__contains__ __delitem__ __eq__ __getitem__ __iter__ __len__ __ne__ __reversed__ "
    "get items keys pop popitem setdefault values"
).split():
    setattr(_PendingReport, _name, functools.partialmethod(_PendingReport._read, getattr(dict, _name)))


def _finish_enable(report) -> None:
    if report and report is _HOOK.get("pending"):
        enable(trigger="enable()")
    elif report and report.waiting:  # disable() came first.
        report.update(resolve(dry_run=False), trigger="enable()")
        report.waiting = False


def _cuda_can_wait() -> bool:
    try:
        importlib.import_module(MODEL_MODULE)
        return not sys.modules["torch"].cuda.is_initialized()
    except Exception:  # noqa: BLE001
        return False  # enable() reports this.


def _enable_or_unhook() -> None:
    global _REPORT
    with _LOCK:
        if not (rep := _REPORT or enable(trigger="enable()"))["active"]:
            disable()
            _REPORT = rep


def enable(*, strict: bool = False, trigger: str | None = None) -> dict:
    """Enable the kit for all Enformer instances from their next forward.

    Idempotent. With `strict`, raise ActivationError if the kit cannot be enabled.
    Without it, CUDA starts only at the first prediction on a GPU, or when the report is read.
    """
    global _REPORT, _ENABLING
    with _LOCK:
        # Under ENFORMER_OPT, the import in _cuda_can_wait() can itself set _REPORT.
        if not (strict or trigger) and _cuda_can_wait() and not _REPORT:
            rep = _HOOK.setdefault("pending", _PendingReport(mode=MODE))
            if not _HOOK["deferred"]:
                defer(_enable_or_unhook)
            if rep.waiting:
                _say_once(f"ENABLED mode={MODE} (the GPU is checked at the first prediction)")
            return rep
        if _REPORT is not None and _REPORT.get("active") and not _REPORT.get("dry_run"):
            return _REPORT
        rep = resolve(dry_run=False)
        rep["trigger"] = trigger or "enable()"
        if rep["active"]:
            _ENABLING = True
            try:
                _install_hook()
            except Exception as e:  # noqa: BLE001
                rep.update(
                    active=False, reason=f"cannot patch {MODEL_MODULE}.{MODEL_CLASS}.forward ({type(e).__name__}: {e})"
                )
            finally:
                _ENABLING = False
        if pending := _HOOK.pop("pending", None):
            pending.update(rep)
            rep, pending.waiting = pending, False
        _REPORT = rep
        log(line_of(rep))
        if not rep["active"] and strict:
            raise ActivationError(rep["reason"])
        if not rep["active"]:
            _warn_off(rep["reason"])
        return rep


def carry_on() -> bool:
    """Unhook the kit if enable() failed because of the GPU or upstream version."""
    global _REPORT
    with _LOCK:
        rep = _REPORT
        if rep["upstream"] == UPSTREAM_VERSION and tuple(rep["gpu"].get("sm", ())) >= (8, 0):
            return False
        disable()
        _REPORT = rep
    _warn_off(rep["reason"])
    return True


def defer(activate) -> None:
    """Defer `activate` to first use if possible, since early CUDA init breaks forked workers."""
    torch = sys.modules.get("torch")
    if (
        torch
        and torch.cuda.device_count()
        and _upstream_version() == UPSTREAM_VERSION
        and hasattr(sys.modules.get(MODEL_MODULE), MODEL_CLASS)
    ):
        _install_hook()
        _HOOK["deferred"] = activate
    else:
        activate()


def _end_deferral() -> None:
    # Don't activate if the user's code has since hidden all GPUs.
    if (activate := _HOOK["deferred"]) and sys.modules["torch"].cuda.device_count():
        activate()
        _HOOK["deferred"] = None


def apply(model, batch_sizes=()) -> dict:
    """Apply the kit to `model` now and capture graphs for `batch_sizes`.

    Call after enable() and before the first forward.
    """
    _end_deferral()
    if _REPORT is None or not _REPORT.get("active") or _REPORT.get("dry_run"):
        raise ActivationError("the optimizations are not active; call enformer_opt.enable() before apply()")
    import torch

    with _LOCK, torch.inference_mode(False), torch.no_grad():
        rec = _record(model)
        if (
            why := _refusal(model)
            or _checks().context_refusal()
            or _fit(model, rec, tuple(int(b) for b in batch_sizes))
        ):
            _say_stock(rec, why)
        return {k: rec[k] for k in ("index", "levers", "apply_cost_s", "eager_calls")} | {
            "batch_sizes": sorted(getattr(rec["handle"], "graphs", ()))
        }


def disable() -> dict:
    """Release each model's kit handle and CUDA graphs, and remove the class hook."""
    global _REPORT
    with _LOCK:
        removed = []
        for rec in list(_MODELS.values()):
            if rec["handle"] is not None:
                try:
                    _close(rec)
                except Exception as e:  # noqa: BLE001
                    log(
                        f"{PREFIX} REMOVED model#{rec['index']} but could not free its CUDA "
                        f"graphs: {type(e).__name__}: {e}"
                    )
                rec["handle"] = None
                removed.append(rec["index"])
                _log_verbose(f"{PREFIX} REMOVED model#{rec['index']}")
        _MODELS.clear()
        _SAID.clear()
        _HOOK.pop("pending", None)
        if _HOOK["installed"]:
            # Restore upstream's forward only if ours is still installed, so a user's later override survives.
            if type(current := _HOOK["cls"].forward) is type(disable) and current.__globals__ is globals():
                _HOOK["cls"].forward = _HOOK["forward"]
            ours, original = _HOOK.pop("trunk", (None, None))
            if ours and vars(_HOOK["cls"]).get("trunk") is ours:
                _HOOK["cls"].trunk = original
            gelu, ours = _HOOK.pop("gelu", (None, None))
            if gelu and vars(gelu).get("__call__") is ours:
                del gelu.__call__
            _HOOK.update(installed=False, cls=None, forward=None, deferred=None)
        _REPORT = None
        return {"removed": removed}


def _install_hook() -> None:
    if _HOOK["installed"]:
        return
    cls = getattr(importlib.import_module(MODEL_MODULE), MODEL_CLASS)
    orig = cls.forward
    compiler = getattr(sys.modules.get("torch"), "compiler", None)
    compiler = compiler if hasattr(compiler, "is_compiling") else None  # Older torch versions lack is_compiling.
    # Makes the message print while torch.compile is tracing.
    say = compiler.assume_constant_result(_say_once) if compiler else _say_once
    release_all = compiler.assume_constant_result(_release_all) if compiler else _release_all
    before_trunk = compiler.assume_constant_result(_before_trunk) if compiler else _before_trunk
    hooked = compiler.disable(_hooked_forward) if compiler else _hooked_forward

    def forward(self, x, *a, **kw):
        if compiler and compiler.is_compiling():
            say("STOCK under torch.compile or torch.export: running the original model without optimizations")
            release_all()
            return orig(self, x, *a, **kw)
        return hooked(orig, self, x, a, kw)

    def trunk(self):
        before_trunk()
        return orig_trunk.fget(self)

    if type(orig_trunk := vars(cls).get("trunk")) is property:
        cls.trunk = orig_trunk.getter(trunk)
        _HOOK["trunk"] = cls.trunk, orig_trunk

    def call_gelu(self, *a, **kw):
        # A direct call of the trunk or its stem skips Enformer.forward, but reaches a GELU before its peak of memory.
        if a and not (compiler and compiler.is_compiling()) and not _LOCK._is_owned():
            _before_gelu(a[0])
        return super(gelu, self).__call__(*a, **kw)

    if isinstance(gelu := getattr(sys.modules[MODEL_MODULE], "GELU", None), type) and "__call__" not in vars(gelu):
        gelu.__call__ = call_gelu
        _HOOK["gelu"] = gelu, call_gelu
    forward.__wrapped__ = orig
    forward.__enformer_opt__ = True
    cls.forward = forward
    _HOOK.update(installed=True, cls=cls, forward=orig)


def _record(model) -> dict:
    with _LOCK:
        for key in [key for key, rec in _MODELS.items() if rec["ref"]() is None]:
            _close(_MODELS.pop(key))
        if id(model) not in _MODELS:
            _COUNTER["n"] += 1
            _MODELS[id(model)] = {
                "index": _COUNTER["n"],
                "ref": weakref.ref(model, functools.partial(_on_deleted, id(model))),
                "handle": None,
                "levers": [],
                "apply_cost_s": None,
                "eager_calls": 0,
                "other_lengths": [],
                "numerics": None,
                "said_eager": False,
                "ungraphed_said": set(),
            }
        return _MODELS[id(model)]


def _on_deleted(key: int, _ref) -> None:
    """Let go of a deleted model's GPU memory. If that is unsafe now, the next call does it."""
    if sys.is_finalizing():
        return
    cuda = sys.modules["torch"].cuda
    if cuda.is_initialized() and not (cuda.is_current_stream_capturing() or _LOCK._is_owned()) and _LOCK.acquire(False):
        try:
            if (rec := _MODELS.pop(key, None)) and rec["handle"]:
                rec["done"].synchronize()
                rec["handle"].kit.close()
                for layer in rec["handle"].model.modules():  # Break the copy's cycles, to spare a garbage collection.
                    vars(layer).pop("forward", None)
                rec.update(handle=None, snapshot=None, last_call=None)
        finally:
            _LOCK.release()


def _close(rec: dict) -> None:
    if handle := rec["handle"]:
        rec["done"].synchronize()
        rec.update(handle=None, snapshot=None, last_call=None)
        handle.close()


def _release_all(need: float | None = None) -> bool:
    with _LOCK:
        handles = [rec["handle"] for rec in _MODELS.values() if rec["handle"] and rec["handle"].graphs]
        if not handles or need and need <= _kit().free_gib(_GPU["device"]):
            return False
        for handle in handles:
            ungraphed = handle.ungraphed | dict.fromkeys(
                handle.graphs, "the CUDA graph was freed to make room in GPU memory"
            )
            handle.release_graphs()
            handle.ungraphed = ungraphed
        return True


def _forget_lengths(rec: dict) -> bool:
    """Free the model's positional features if it holds them for several lengths. No graph may be using them."""
    caches = [vars(m).get("_xattn_relk", {}) for _, m in getattr(rec["handle"], "attentions", ())]
    if not any(len(cache) > 1 for cache in caches):
        return False
    rec["done"].synchronize()
    rec["last_call"] = None
    for cache in caches:
        cache.clear()
    return True


def _before_trunk() -> None:
    """Free CUDA graphs before `model.trunk` runs upstream code, which may need their memory."""
    cuda = sys.modules["torch"].cuda
    if cuda.is_initialized() and not cuda.is_current_stream_capturing():
        _release_all()


def _before_gelu(x) -> None:
    if type(x) is sys.modules["torch"].Tensor and x.device == _GPU.get("device") and not _checks().tracing_refusal():
        _make_room(x.mT if x.ndim == 3 else x, x.requires_grad)


def _make_room(x, gradients: bool = False) -> None:
    """Free CUDA graphs if needed.

    When memory is low, torch may pick convolution algorithms that round differently.
    """
    windows = x.shape[:2].numel() / WINDOW
    # GiB including fragmentation, plus a convolution workspace for larger batches.
    need = 1 + windows * (16 if gradients else 2.5 if windows <= 14 else 4)
    if need > _GPU.get("room", 0):  # `room` is the GiB last checked to be free, reset when a graph takes more memory.
        _release_all(need)
        _GPU["room"] = need


class _StandIn:
    use_checkpointing = False

    def __init__(self, model, trunk):
        self.model, self._trunk = model, trunk

    def __getattr__(self, name):
        return getattr(self.model, name)


def _hooked_forward(orig, model, x, a, kw):
    if orig is not _HOOK["forward"]:  # Run upstream if the caller kept this hook after disable().
        return orig(model, x, *a, **kw)
    if getattr(model, "_is_replica", False):
        _say_once(
            "STOCK under nn.DataParallel: running the original model without optimizations (use one "
            "process per GPU instead)"
        )
        return orig(model, x, *a, **kw)
    rec = _record(model)
    if why := _refusal(model):
        _say_stock(rec, why)
        if rec["handle"] and not sys.modules["torch"].cuda.is_current_stream_capturing():
            with _LOCK:
                _close(rec)  # Free this model's CUDA graph memory before running upstream's forward.
        return orig(model, x, *a, **kw)
    import torch

    stand_in = _StandIn(model, functools.partial(_trunk, model, rec, tuple(kw) or (a and "(positional)")))
    try:
        return orig(stand_in, x, *a, **kw)
    except torch.cuda.OutOfMemoryError:
        with _LOCK:
            if not (_release_all() | _forget_lengths(rec)):
                raise
    _say_once("WARNING: ran out of GPU memory; freed the kit's CUDA graphs and caches, and trying again")
    return orig(stand_in, x, *a, **kw)


def _checks():
    return importlib.import_module("enformer_opt.kits.v0.checks")


def _refusal(model) -> str | None:
    dev = _device_of(model)
    if model.training:
        return "is in training mode (for predictions, call model.eval() first)"
    if dev is None or dev.type != "cuda":
        # CUDA is unavailable although defer() saw a GPU, so run the deferred activation now.
        if _HOOK["deferred"] and not sys.modules["torch"].cuda.is_available():
            _end_deferral()
        return f"is on {dev}, not a CUDA device (call model.cuda() first)"
    import torch

    _end_deferral()
    if not _HOOK["installed"]:
        return "cannot use the optimizations"
    if dev.index and torch.cuda.get_device_capability(dev) != torch.cuda.get_device_capability(0):
        return f"is on {dev}, a different type of GPU from cuda:0 (select it with CUDA_VISIBLE_DEVICES)"
    if dev.index != torch.cuda.current_device():
        return "is not on the current GPU (see torch.cuda.set_device)"
    if _GPU.setdefault("device", dev) != dev:
        return f"is on {dev}, but only one GPU per process can be optimized (currently {_GPU['device']})"
    # Load the kit's extensions last, since loading binds upstream's functions.
    return _checks().code_refusal(_HOOK["forward"]) or _checks().checkpointing_refusal(model) or _load_refusal()


@functools.cache
def _load_refusal() -> str | None:
    import torch

    # Launch errors in the custom kernels are reported only if torch uses the same CUDA runtime.
    if not str(torch.version.cuda).startswith("13."):
        _warn_off(f"the custom kernels need torch built for CUDA 13 (found {torch.__version__})")
        return "cannot use the custom kernels"
    try:
        with _LOCK:
            _kit().load(_so_paths(_kit()))
    except ImportError as e:
        _warn_off(f"cannot load the custom kernels, which were built for Python 3.11 and torch {TESTED_TORCH} ({e})")
        return "cannot use the custom kernels"
    if torch.cuda.get_allocator_backend() == "native":
        torch._C._cuda_attach_out_of_memory_observer(_on_failed_allocation)
    return None


def _on_failed_allocation(*_) -> None:
    # Torch then tries other convolution algorithms, and keeps using them.
    if any(rec["handle"] for rec in list(_MODELS.values())):
        _say_once("WARNING: GPU memory ran short, so results can differ slightly from usual. Use a smaller batch")


def _say_stock(rec: dict, why: str) -> None:
    warning = "" if re.search("training mode|needs gradients|autocast|hook", why) else "WARNING: "  # Those are routine.
    _say_once(f"{warning}STOCK model#{rec['index']} {why}; running the original model without optimizations")


def _device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def _fit(model, rec: dict, batch_sizes: tuple) -> str | None:
    import torch

    if why := _checks().known_refusal(model._trunk):
        return why
    torch.cuda.current_stream().synchronize()  # Synchronize so callers can refill their own pinned input buffers.
    if (
        rec["handle"]
        and rec["snapshot"].trunk is model._trunk
        and rec["snapshot"].in_place()
        and rec["snapshot"].start_check()()
    ):
        return None
    if why := _checks().trunk_refusal(model._trunk, _GPU["device"]):
        return why
    _close(rec)
    _apply(model, rec, batch_sizes)
    return None


def _apply(model, rec: dict, batch_sizes: tuple) -> None:
    import torch

    kit = _kit()
    dev = _device_of(model)
    t0 = time.perf_counter()
    snapshot = _checks().Snapshot(model._trunk)
    handle, stamp = kit.attach(model, _so_paths(kit), batch_shapes=batch_sizes, device=str(dev))
    torch.cuda.synchronize(dev)
    _GPU["room"] = 0
    rec.update(snapshot=snapshot, done=torch.cuda.Event())
    rec.update(
        handle=handle,
        levers=list(stamp["levers"]),
        apply_cost_s=round(time.perf_counter() - t0, 2),
        stamp=stamp,
        numerics=_numerics(),
    )
    what = "one-time setup" + (
        f", including a CUDA graph for batch size {', '.join(map(str, sorted(handle.graphs)))}" if handle.graphs else ""
    )
    _log_verbose(
        f"{PREFIX} APPLIED model#{rec['index']} levers={','.join(rec['levers'])} "
        f"batch={','.join(map(str, sorted(handle.graphs))) or 'none'} cost={rec['apply_cost_s']}s ({what})"
    )
    for b in sorted(handle.ungraphed):
        rec["ungraphed_said"].add(b)
        log(_ungraphed_line(rec, b, handle))


def _numerics() -> tuple:
    """Return torch's current numerics settings.

    Reads fp32_precision, since reading allow_tf32 can raise once fp32_precision is set.
    """
    import torch

    cuda, cudnn = torch.backends.cuda, torch.backends.cudnn
    return (
        cuda.matmul.fp32_precision == "tf32",
        cudnn.conv.fp32_precision == "tf32",
        cudnn.benchmark,
        cudnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        cuda.preferred_blas_library().name,
    )


def _is_own_error(e: Exception) -> bool:
    """Return whether the original model may run after `e`.

    It may not after the user's own exception (from a signal handler, say), or an error about files, the GPU or a
    DataLoader worker.
    """
    places = [type(e).__module__, *(f.f_globals.get("__name__", "") for f, _ in traceback.walk_tb(e.__traceback__))]
    ours = {"enformer_opt", "enformer_pytorch", "torch", "einops", *sys.stdlib_module_names}
    return all(place.split(".")[0] in ours for place in places) and not (
        isinstance(e, OSError) or re.search("cuda|cudnn|cublas|captur|memory|worker", repr(e), re.I)
    )


def _trunk(model, rec: dict, form, x):
    import torch
    from .kits.v0 import gradients

    why = rec.get("failed") or _checks().context_refusal() or _checks().input_refusal(x, _GPU["device"])
    error = None
    if not why and gradients.expected(model, x, rec.get("had_backward")):
        why = "needs gradients (for predictions, use torch.no_grad())"
    if not why:
        # Disable inference mode so the graph buffers stay writable in later calls.
        with _LOCK, torch.inference_mode(False), torch.no_grad():
            try:
                embedding, why = _serve(model, rec, form, x)
            except Exception as e:  # noqa: BLE001
                if not _is_own_error(e):
                    raise
                error, why = f"{type(e).__name__}: {e}", "met an error in the optimizations"
            snapshot = rec.get("snapshot")
        if (
            not why
            and snapshot.has_other_weights
            and not rec.get("had_backward")
            and gradients.expected(model, x, True)
        ):
            # Rerun through upstream's forward, since only it shows which tensors receive gradients.
            rec["had_backward"] = True
            return _trunk(model, rec, form, x)
    if error:
        _make_room(x)
        # If the input is at fault, this raises too, and the optimizations stay on.
        embedding = (model.trunk_checkpointed if model.use_checkpointing else model._trunk)(x)
        with _LOCK:
            rec["failed"] = why
            _close(rec)
        _warn_off(error)
        return embedding
    if why:
        _say_stock(rec, why)
        return (model.trunk_checkpointed if model.use_checkpointing else model._trunk)(x)
    return gradients.attached(
        embedding, x, snapshot, functools.partial(_on_backward, rec, _HOOK["forward"]), _warn_of_gradients
    )


def _on_backward(rec: dict, forward) -> None:
    from .kits.v0 import gradients

    # Raise if the code changed, since rerunning the forward would apply the changes.
    if _checks().patch_refusal() or _checks().code_refusal(forward):
        raise RuntimeError(gradients.CHANGED)
    rec["had_backward"] = True
    with _LOCK:  # Free the CUDA graphs, since upstream's backward pass may need their memory.
        for other in _MODELS.values():
            if other["handle"] and other["handle"].graphs:
                other["handle"].release_graphs()
                other["last_call"] = None


def _warn_of_gradients(what: str) -> None:
    _say_once(f"NUMERICS {what}. For the original's gradients, call enformer_opt.disable() first")


def _serve(model, rec: dict, form, x) -> tuple:
    """Return (the kit's embedding, None), or (None, why the kit cannot run)."""

    def run():
        rec["done"].wait()  # Wait for the previous call, which may be on another stream.
        try:
            embedding, rec["last_call"] = _embed(rec, form, x), call
        finally:
            rec["done"].record()
        return embedding

    call = bool(form), x.shape, _numerics()
    if rec.pop("last_call", None) == call and rec["snapshot"].trunk is model._trunk and rec["snapshot"].in_place():
        # For a repeat of the last call, check the trunk snapshot while the call runs.
        holds = rec["snapshot"].start_check()
        embedding = run()
        if holds():
            return embedding, None
        embedding = rec["last_call"] = None
    if why := _fit(model, rec, () if form or x.shape[1] != WINDOW else (len(x),)):
        _make_room(x)
        return None, why
    return run(), None


def _embed(rec: dict, form, x):
    handle, n = rec["handle"], x.shape[1]
    if form or n != WINDOW or len(x) not in handle.graphs:
        _make_room(x)
    if form or x.shape[1:] != (WINDOW, 4):
        rec["eager_calls"] += 1
        if form and not rec["said_eager"]:
            rec["said_eager"] = True
            log(
                f"{PREFIX} EAGER model#{rec['index']} is called with extra arguments {form}; running the custom "
                "kernels without a CUDA graph (outputs are the same)"
            )
        elif not form and n not in rec["other_lengths"]:
            rec["other_lengths"].append(n)
            log(
                f"{PREFIX} EAGER model#{rec['index']} got sequence length {n:,}, but CUDA graphs are only used at "
                f"length {handle.seq_len:,}; running the custom kernels without one (outputs are the same)"
            )
        return handle.model(x)
    now = _numerics()
    if now != rec["numerics"]:  # Recapture the graphs when numerics settings change.
        log(
            f"{PREFIX} NUMERICS model#{rec['index']} torch settings changed from {rec['numerics']} to {now} (matmul "
            "TF32, cuDNN TF32, cuDNN benchmark, cuDNN deterministic, deterministic, BLAS library); recapturing the "
            "CUDA graphs. Outputs were only verified to match the original with torch's default settings"
        )
        handle.release_graphs()
        rec["numerics"] = now
    emb = _timed(handle, rec, len(x), handle.embed, x)
    # Keep upstream's strides, since they affect the output heads' results.
    return emb.new_empty_strided(emb.shape, emb.stride()).copy_(emb)


def _timed(handle, rec: dict, b: int, fn, x):
    """Run fn(x), logging new graph captures and batch sizes that run without a graph."""
    import torch

    new = b not in handle.graphs and b not in handle.ungraphed
    t0 = time.perf_counter() if new else None
    out = fn(x)
    if new and b in handle.graphs:
        _GPU["room"] = 0
        torch.cuda.synchronize()
        _log_verbose(
            f"{PREFIX} CAPTURED model#{rec['index']} batch={b} "
            f"cost={round(time.perf_counter() - t0, 2)}s (captured a CUDA graph)"
        )
    if b in handle.ungraphed and b not in rec["ungraphed_said"]:
        rec["ungraphed_said"].add(b)
        log(_ungraphed_line(rec, b, handle))
    return out


def _short_of_memory(b: int, why: str) -> bool:
    """Return whether low free memory, not total GPU memory, blocked CUDA graph capture."""
    import torch
    from .kits import v0

    sizes = [b, *(n for rec in _MODELS.values() if rec["handle"] for n in rec["handle"].graphs)]
    # GiB, including weights and CUDA context.
    need = 3 + sum(v0.CAPTURE_GIB_PER_WINDOW * n + v0.CAPTURE_GIB_FIXED for n in sizes)
    return (
        "ran out" in why
        or "is free" in why
        and need * 2**30 < torch.cuda.get_device_properties(_GPU["device"]).total_memory
    )


def _ungraphed_line(rec: dict, b: int, handle=None) -> str:
    why = (getattr(handle, "ungraphed", None) or {}).get(b) if handle is not None else None
    warning = "WARNING: " if why and _short_of_memory(b, why) else ""
    return (
        f"{PREFIX} {warning}UNGRAPHED model#{rec['index']} batch={b}: "
        + (why or "no CUDA graph was captured")
        + "; running this batch size without a CUDA graph (outputs are the same, and the other optimizations stay on)"
    )
