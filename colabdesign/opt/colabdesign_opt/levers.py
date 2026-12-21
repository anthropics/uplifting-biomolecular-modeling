"""Install a mode's optimizations in this process before any model is built.

Optimizations that cannot run are skipped and logged.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
from typing import Dict, Iterable, Optional

from opt_core import report as _core_report

from . import modes, outline, registry
from .names import (
    LEVER_LOWERCACHE,
    KIT_ROUTE_MODES,
    LEVER_COMPILECACHE,
    LEVER_LN,
    LEVER_OPM_FOLD,
    LEVER_PALLAS,
    LEVER_PROJ,
    LEVER_TRIATT,
    LEVER_TRIMUL,
    TAG,
    LEVER_TXLA,
    LEVER_TRANSITION,
)
from .report import log, status

_STATE: dict = {"mode": None, "installed": [], "skipped": {}, "info": {}}
ABLATED_REASON = "ablated"
REPLACED_REASON = "replaced"
MODE_REASON = "mode"
CANNOT_RUN = "cannot_run"
NO_ATTENTION_KERNEL = "no_attention_kernel"
NO_GPU = "no_gpu"
STEP_ASIDE_REASONS = (CANNOT_RUN, NO_ATTENTION_KERNEL, NO_GPU)
ATTENTION_KERNEL_LEVERS = (LEVER_PALLAS, LEVER_TRIATT)
NEEDS_ATTENTION_KERNEL = (LEVER_PROJ, LEVER_TXLA)
NEEDS_GPU = (
    LEVER_COMPILECACHE, LEVER_LOWERCACHE, LEVER_TRIMUL, LEVER_PALLAS, LEVER_TRIATT, LEVER_OPM_FOLD, LEVER_LN,
    LEVER_PROJ, LEVER_TRANSITION, LEVER_TXLA,
)
ATTENTION_FWD_KERNELS_ATTR = "ATTENTION_FWD_KERNELS"
DETAIL_MAX = 200


class LeverError(RuntimeError):
    """Invalid mode configuration, such as an unknown mode or a second mode in one process."""


def module_of(lever: str):
    return importlib.import_module(registry.LEVERS[lever].module)


def attention_kernel_levers() -> tuple:
    return tuple(l for l in registry.ORDER if l in ATTENTION_KERNEL_LEVERS)


def detail_token(text: str) -> str:
    t = re.sub(r"\s+", "_", str(text).strip()).replace("=", ":")
    return (t[: DETAIL_MAX - 3] + "...") if len(t) > DETAIL_MAX else (t or "none")


def skipped_line(lever: str, reason: str, detail: str) -> str:
    mod = module_of(lever)
    kv = dict(re.findall(r"(\S+?)=(\S+)", mod.off_line(ABLATED_REASON)))
    extra = [("numerics", kv["numerics"])] if "numerics" in kv else []
    return _core_report.lever_line(
        TAG,
        registry.LEVERS[lever].line_name,
        "skipped",
        *extra,
        ("detail", detail_token(detail)),
        ("source", "install"),
        ("pid", os.getpid()),
        reason=reason,
        impl=kv.get("impl") or registry.LEVERS[lever].module.rsplit(".", 1)[-1] + "@kit",
        origin=kv.get("origin") or "kit",
    )


def foretell(levers_of_run: Iterable[str], gpu_visible: bool) -> Dict[str, str]:
    """Predict which optimizations will be skipped for lack of a GPU or attention kernel."""
    run = [l for l in levers_of_run]
    gpu_less = {l for l in run if l in NEEDS_GPU and not gpu_visible}
    kernels = [l for l in attention_kernel_levers() if l in run and l not in gpu_less]
    out: Dict[str, str] = {}
    for l in run:
        if l in gpu_less:
            out[l] = f"{NO_GPU}: no GPU visible (nvidia-smi)"
        elif l in NEEDS_ATTENTION_KERNEL and not kernels:
            out[l] = f"{NO_ATTENTION_KERNEL}: needs {' or '.join(attention_kernel_levers())}, and neither is on"
    return out


class Changed(RuntimeError):
    """Raised when ColabDesign code that an optimization replaces has been modified."""


def keep_stock_flag() -> None:
    """Keep the XLA flag that ColabDesign sets at import, even if a script starts jax first or replaces XLA_FLAGS."""
    with contextlib.suppress(ImportError):
        from jax._src import compiler

        stock = compiler.get_compile_options

        def get_compile_options(*arguments, env_options_overrides=None, **keywords):
            return stock(
                *arguments,
                env_options_overrides={"xla_gpu_enable_triton_gemm": False, **(env_options_overrides or {})},
                **keywords,
            )

        compiler.get_compile_options = get_compile_options


def install(mode: Optional[str]) -> dict:
    """Install the optimizations of `mode` and return what was installed or skipped."""
    try:
        res = modes.resolve(mode)
    except ValueError as e:
        raise LeverError(str(e)) from None
    if res.route != "kit" or (res.base or res.mode) not in KIT_ROUTE_MODES:
        raise LeverError(
            f"mode {res.mode!r} has no optimizations to turn on. Use {'|'.join(KIT_ROUTE_MODES)}, or run the "
            "original with stock_launch.py."
        )
    if _STATE["mode"] is not None:
        if _STATE["mode"] != res.mode:
            raise LeverError(
                f"cannot switch to mode {res.mode!r} because this process already uses mode {_STATE['mode']!r}"
            )
        return dict(_STATE["info"])
    installed, skipped, info = (
        [],
        {},
        {"mode": res.mode, "levers": list(res.levers), **{l: None for l in registry.ORDER}},
    )
    kernel_levers = attention_kernel_levers()
    outline.PATCHED_BEFORE.update(outline.patches())
    for lever in registry.ORDER:
        if lever in res.ablated:
            status(module_of(lever).off_line(ABLATED_REASON))
            continue
        if lever not in res.levers:
            why = REPLACED_REASON if registry.replaced_by(lever, tuple(res.levers)) else MODE_REASON
            status(module_of(lever).off_line(why))
            continue
        mod = module_of(lever)
        # Attention-kernel optimizations come earlier in registry order, so they are already installed or skipped.
        if lever in NEEDS_ATTENTION_KERNEL and not any(k in installed for k in kernel_levers):
            why = f"needs {' or '.join(kernel_levers)}, and neither is on (installed={','.join(installed) or 'none'})"
            log(
                f"WARNING: the speed-up {lever} is off, so this run is slower: it needs the "
                "attention kernels, which are off"
            )
            status(skipped_line(lever, NO_ATTENTION_KERNEL, why))
            skipped[lever] = f"{NO_ATTENTION_KERNEL}: {why}"
            continue
        try:
            if changed := outline.ignored_change(lever, registry.LEVERS[lever].numerics == "exact"):
                raise Changed(
                    f"ColabDesign's {changed} has been changed or is from an unsupported version, and this "
                    "optimization could ignore the difference"
                )
            info[lever] = mod.install()
        except (Changed, *getattr(mod, "REFUSALS", ())) as e:
            why = f"{type(e).__name__}: {e}"
            log(
                f"WARNING: the speed-up {lever} is off, so this run is slower: "
                f"{' '.join(str(e).replace('lever ' + lever, lever).replace(lever + ': ', '').split())}"
            )
            status(skipped_line(lever, CANNOT_RUN, why))
            skipped[lever] = f"{CANNOT_RUN}: {why}"
            continue
        installed.append(lever)
    outline.follow_patches()
    if any(k in installed for k in kernel_levers):
        module_of(LEVER_PALLAS).leave_soft_masks_to_stock()
    outline.AS_INSTALLED[:] = outline.network_parts()
    outline.AT_INSTALL.update(outline.library_parts(), tables=outline.tables())
    keep_stock_flag()
    info["levers_installed"] = installed
    info["skipped"] = dict(skipped)
    if res.ablated:
        info["ablated"] = list(res.ablated)
    if getattr(res, "restored", ()):
        info["restored"] = list(res.restored)
    _STATE.update({"mode": res.mode, "installed": installed, "skipped": dict(skipped), "info": info})
    return dict(info)


def uninstall() -> list:
    """Restore the upstream objects replaced by installed optimizations.

    Rebuild the model afterward, since built models keep their compiled functions.
    """
    done = []
    for lever in reversed(list(_STATE["installed"])):
        module_of(lever).uninstall()
        done.append(lever)
    outline.AS_INSTALLED.clear(), outline.AT_INSTALL.clear(), outline.PATCHED_BEFORE.clear()
    _STATE.update({"mode": None, "installed": [], "skipped": {}, "info": {}})
    return done


def installed() -> list:
    return list(_STATE["installed"])


def skipped() -> dict:
    return dict(_STATE["skipped"])


def evidence() -> dict:
    return {
        "mode": _STATE["mode"],
        "levers_installed": list(_STATE["installed"]),
        "skipped": dict(_STATE["skipped"]),
        **{l: {"installed": module_of(l).installed(), **module_of(l).evidence()} for l in registry.ORDER},
    }


def reset_for_tests() -> None:
    outline.AS_INSTALLED.clear(), outline.AT_INSTALL.clear(), outline.PATCHED_BEFORE.clear()
    _STATE.update({"mode": None, "installed": [], "skipped": {}, "info": {}})
