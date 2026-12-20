"""Enable the kit by wrapping `Evo2.__init__` to optimize new models."""

from __future__ import annotations
import contextlib

import os
import re
import sys
from typing import Optional

from evo2_opt import pins as P, stock_faults, without_secrets
from evo2_opt._interrupts import from_signal_handler

PREFIX = "[evo2-opt]"
MODES = ("exact", "fast")
MODE = "exact"
UPSTREAM = ("evo2", "vtx")  # Must match the pinned versions exactly.
NAMED = ("torch", "triton", "flash_attn", "transformer_engine")
_REPORT: Optional[dict] = None
SCORING_ONLY = False  # Set by the score command, which needs no draft model.
_WRAPPED = {"cls": None, "orig_init": None, "instances": 0, "plain": 0}


class Evo2OptRefused(RuntimeError):
    """Raised for an invalid or conflicting mode."""


def gpu_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"count": 0, "devices": [], "torch": False}
    if not torch.cuda.is_available():
        return {"count": 0, "devices": [], "torch": True}
    devs = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        cc = torch.cuda.get_device_capability(i)
        devs.append(
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "mib": int(p.total_memory // (1024 * 1024)),
                "sm": f"sm_{cc[0]}{cc[1]}",
            }
        )
    return {"count": len(devs), "devices": devs, "torch": True}


def listed_word(dev: dict, doc: dict) -> str:
    """Label the GPU `listed` if it matches a known GPU class (memory within 10%)."""
    for cls, spec in (doc.get("gpus") or {}).items():
        if spec.get("sm") == dev["sm"] and abs(dev["mib"] - int(spec["memory_mib"])) <= 0.10 * int(spec["memory_mib"]):
            return f"listed({cls})"
    return f"unlisted({dev['sm']}, {round(dev['mib'] / 1024)} GiB: untested GPU type, continuing anyway)"


def gate(doc: Optional[dict] = None) -> dict:
    """Check the environment and return a report of versions and GPU."""
    doc = doc if doc is not None else P.load()
    out = {"ok": True, "reason": None, "notes": [], "versions": {}, "gpu": None, "te": None, "stack": None}
    for name in UPSTREAM:
        got, want = P.dist_version(name), (doc.get("upstream") or {}).get(name, {}).get("version")
        out["versions"][name] = got
        if got is None:
            return dict(
                out, ok=False, reason=f"{name} is not installed. Install {name} {want}, then run: bash run.sh install"
            )
        if want and got != want:
            return dict(out, ok=False, reason=f"{name} {got} is installed, but only {name} {want} is supported")
    info = gpu_info()
    if not info["torch"]:
        return dict(out, ok=False, reason="PyTorch could not be imported")
    if info["count"] == 0:
        return dict(out, ok=False, reason="no CUDA device is visible. The optimizations require an NVIDIA GPU")
    dev = info["devices"][0]
    out["gpu"] = f"{dev['name']}x{info['count']} {listed_word(dev, doc)}"
    te = P.te_version()
    out["te"] = te
    sid = P.stack_of(doc, te is not None)
    out["stack"] = sid
    spins = ((doc.get("stacks") or {}).get(sid) or {}).get("pins") or {}
    for name in NAMED:
        want = spins.get(name)
        got = te if name == "transformer_engine" else P.dist_version(name)
        out["versions"][name] = got
        if want in (None, "", "absent") or got is None:
            continue
        if str(got).split("+")[0] != str(want).split("+")[0]:
            out["notes"].append(f"{name} {got} is installed, but {want} is recommended")
    if te is None:
        out["notes"].append("without Transformer Engine, input projections use bf16 (evo2_40b requires FP8)")
    return out


def active_line(g: dict, word: str = "ACTIVE", trigger: Optional[str] = None, mode: Optional[str] = None) -> str:
    v = g["versions"]
    te = f"transformer_engine={g['te']}" if g.get("te") else "transformer_engine=absent"
    notes = ("; " + "; ".join(g["notes"])) if g.get("notes") else ""
    trig = f" ({trigger})" if trigger else ""
    return (
        f"{PREFIX} {word} mode={mode or MODE} evo2={v.get('evo2')} vtx={v.get('vtx')} stack={g.get('stack')} {te} "
        f"torch={v.get('torch')} gpu={g.get('gpu')} package={_pkg_version()}{notes}{trig}"
    )


def _pkg_version() -> str:
    import evo2_opt

    return getattr(evo2_opt, "__version__", "?")


def _log():
    return sys.stderr


def warn_off(cause: str) -> str:
    """Print and return a warning that the original code will run."""
    lost = " Fast mode's fix for prompts of under six bases may not apply." if MODE == "fast" else ""
    lost += " If several GPUs are visible, don't pass use_kernels=True, which can give wrong scores in the original."
    lost += " In Python, use batch_size=1 if your sequences differ in length."
    line = f"{PREFIX} WARNING: SPEED-UP OFF: Using the original code: {without_secrets(cause)}.{lost}"
    print(line, file=_log(), flush=True)
    return line


def _on_constructed(inst, model_name, local_path=None) -> None:
    """Apply the scoring and generation optimizations to a new model."""
    from evo2_opt import kit
    from evo2_opt import gen

    if kit.record() is not None:
        raise Evo2OptRefused("the optimizations were already applied to a model in this process")
    owner = inst
    if type(owner) is _WRAPPED["cls"]:
        # The kit holds a twin with the same attributes, so that it never keeps the user's object alive.
        inst = object.__new__(type(owner))
        inst.__dict__ = owner.__dict__
        owner._evo2_kit_twin = inst
    try:
        rec = kit.apply(inst, model_name=model_name, log=_log())
        grec = gen.arm(inst, log=_log(), mode="exact" if SCORING_ONLY else MODE, local_path=local_path)
    except Exception as e:
        kit.undo(inst)
        if from_signal_handler(e):
            raise
        stock_faults.use_each_blocks_gpu(inst)
        warn_off(f"the optimizations could not be applied to {model_name} ({type(e).__name__}: {e})")
        return
    from evo2_opt.kit.guard import Guard

    kit._state["guard"] = Guard(inst, kit._state["before"])
    kit.remove_when_deleted(owner)
    if _REPORT is not None:
        _REPORT.setdefault("models", []).append(
            {"model": rec["model"], "route": rec["route"], "levers": rec["levers"], "generation": grec}
        )


def _keep_fixes(inst) -> None:
    """Apply the fixes that need none of the optimizations."""
    stock_faults.warn_of_padding()
    stock_faults.use_each_blocks_gpu(inst)


def _wrap_class(cls) -> None:
    if _WRAPPED["cls"] is not None:
        return
    orig = cls.__init__

    def __init__(self, model_name="evo2_7b", *args, **kwargs):
        # Keep this signature in sync with upstream's `Evo2.__init__(model_name="evo2_7b", local_path=None, ...)`.
        if not _WRAPPED["plain"] and (kit := sys.modules.get("evo2_opt.kit")):
            kit.remove()
        orig(self, model_name, *args, **kwargs)
        _WRAPPED["instances"] += 1
        stock_faults.warn_of_padding()
        if _WRAPPED["plain"]:  # Skip the kit for models it builds itself, such as the `fast` mode's draft model.
            return
        _on_constructed(self, model_name, local_path=kwargs.get("local_path", args[0] if args else None))

    def construct(self, *args, **kwargs):
        if not _REPORT or _REPORT["active"]:
            return __init__(self, *args, **kwargs)
        orig(self, *args, **kwargs)
        _keep_fixes(self)

    def __setattr__(self, name, value):
        super(cls, self).__setattr__(name, value)
        if name == "__class__" and "_evo2_kit_twin" in vars(self):  # The twin shares everything else.
            object.__setattr__(vars(self)["_evo2_kit_twin"], name, value)

    cls.__setattr__ = __setattr__
    construct.__wrapped__ = orig
    cls.__init__ = construct
    _WRAPPED.update(cls=cls, orig_init=orig)


@contextlib.contextmanager
def plain_construction():
    """Construct `Evo2` models inside this block without the kit."""
    _WRAPPED["plain"] += 1
    try:
        yield
    finally:
        _WRAPPED["plain"] -= 1


class _ModelsFinder:
    """Wrap `Evo2` when `evo2.models` is imported after enable() runs."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "evo2.models":
            return None
        import importlib.util

        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _wrap_class(module.Evo2)

        loader.exec_module = exec_module
        return spec


def _install_wrap() -> str:
    mod = sys.modules.get("evo2.models")
    if mod is not None:
        _wrap_class(mod.Evo2)
        return "evo2.models already imported: Evo2 wrapped now"
    sys.meta_path.insert(0, _ModelsFinder())
    return "Evo2 wrapped at the import of evo2.models"


def _existing_instances() -> list:
    mod = sys.modules.get("evo2.models")
    if mod is None:
        return []
    import gc

    return [o for o in gc.get_objects() if isinstance(o, mod.Evo2)]


def enable(mode: str = "exact", *, trigger: Optional[str] = None) -> dict:
    """Enable the kit for this process in `mode` and return the report."""
    global _REPORT, MODE
    if mode not in (*MODES, "off"):
        raise Evo2OptRefused(f"Invalid mode {mode!r}. Should be one of: {', '.join(MODES)}, off.")
    if _REPORT is not None and _REPORT.get("active"):
        if _REPORT.get("mode") != mode:
            raise Evo2OptRefused(
                f"Cannot call enable({mode!r}) after enable({_REPORT.get('mode')!r}). Only one mode "
                "per process is supported."
            )
        return _REPORT
    env_mode = os.environ.get("EVO2_OPT")
    if env_mode not in (None, "", mode):
        line = (
            f"{PREFIX} NOT ACTIVE: enable({mode!r}) conflicts with EVO2_OPT={env_mode!r}. Only one mode "
            "per process is supported."
        )
        print(line, file=_log(), flush=True)
        raise Evo2OptRefused(line)
    if mode == "off":
        return {"active": False, "mode": "off", "reason": "the mode is off, so the original code runs"}
    MODE = mode
    if _REPORT is None and re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        print(
            f"{PREFIX} WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be "
            "wrong with no error. On those GPUs, request a whole GPU.",
            file=_log(),
            flush=True,
        )
    g = gate()
    loaded = _existing_instances()
    if g["ok"] and (n := len(loaded)):
        g = dict(
            g,
            ok=False,
            reason=(
                f"{n} Evo2 model(s) already loaded. Call enable() or set EVO2_OPT={mode} before loading the first model"
            ),
        )
    if not g["ok"]:
        line = warn_off(g["reason"])
        _REPORT = dict(g, active=False, line=line)
        _install_wrap()
        for inst in loaded:
            _keep_fixes(inst)
        return _REPORT
    how = _install_wrap()
    line = active_line(g, "ACTIVE", trigger)
    print(line, file=_log(), flush=True)
    _REPORT = dict(g, active=True, mode=MODE, line=line, wrap=how, models=[])
    return _REPORT


def check() -> dict:
    """Check the environment and print the result without applying the kit."""
    g = gate()
    mode = os.environ.get("EVO2_OPT") or MODE
    line = active_line(g, "CHECK", mode=mode) if g["ok"] else f"{PREFIX} NOT ACTIVE: {g['reason']} (mode={mode})"
    print(line, file=_log(), flush=True)
    return dict(g, line=line)


def status() -> dict:
    return _REPORT if _REPORT is not None else {"active": False, "reason": "enable() has not run in this process"}
